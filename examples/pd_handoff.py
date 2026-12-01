"""Two Qwen3.5 workers hand a batch-1 text generation request across KVFabric."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import select
import subprocess
import sys
from time import perf_counter
import traceback
import uuid

PAGE = 1 << 20
MAX_PAGES = 256


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def receive(conn, kind):
    require(conn.poll(300), f"timeout waiting for {kind}")
    actual, data = conn.recv()
    if actual == "NACK":
        raise RuntimeError(f"peer aborted: {data}")
    require(actual == kind, f"expected {kind}, got {actual}")
    return data


def schema(config, length):
    shapes = {}
    kd, vd = config.linear_key_head_dim, config.linear_value_head_dim
    kh, vh = config.linear_num_key_heads, config.linear_num_value_heads
    for layer, kind in enumerate(config.layer_types):
        if kind == "full_attention":
            fields = dict.fromkeys(("key_cache", "value_cache"), (1, config.num_key_value_heads, length, config.head_dim))
        else:
            require(kind == "linear_attention", f"unsupported layer {kind}")
            fields = {"conv_states": (1, 2 * kh * kd + vh * vd, config.linear_conv_kernel_dim),
                      "recurrent_states": (1, vh, kd, vd)}
        for name, shape in fields.items():
            shapes[f"{name}.{layer}"] = shape
    return shapes


def pack(cache, shapes):
    from safetensors.torch import save

    tensors = {}
    for key, shape in shapes.items():
        name, layer = key.split(".")
        t = getattr(cache, name)[int(layer)]
        require(tuple(t.shape) == shape, f"unexpected shape of {key}: {t.shape}")
        tensors[key] = t.detach().cpu().contiguous()
    return save(tensors)


def restore(payload, config, shapes, device, model_dtype):
    import torch
    from safetensors.torch import load
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache

    tensors = load(payload)
    require(tensors.keys() == shapes.keys(), "incomplete hybrid tensor set")
    for key, t in tensors.items():
        dtypes = (model_dtype, torch.float32) if key.startswith("recurrent_states.") else (model_dtype,)
        require(t.dtype in dtypes and tuple(t.shape) == shapes[key], f"invalid {key}")
    cache = Qwen3_5DynamicCache(config)
    for key, t in tensors.items():
        field, layer = key.split(".")
        getattr(cache, field)[int(layer)] = t.to(device)
    return cache


def page_keys(rid, length):
    count = math.ceil(length / PAGE)
    require(0 < count <= MAX_PAGES, "handoff exceeds dedicated storage capacity")
    return [f"pd/{rid}/{n}" for n in range(count)]


def publish(client, rid, payload):
    keys = page_keys(rid, len(payload))
    pages = [memoryview(payload)[i:i + PAGE] for i in range(0, len(payload), PAGE)]
    if len(pages[-1]) != PAGE:
        pages[-1] = bytes(pages[-1]).ljust(PAGE, b"\0")
    require(all(client.put_many(keys, pages)), "some request pages failed to publish")
    return {"rid": rid, "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def retrieve(client, manifest, rid):
    require(manifest["rid"] == rid, "request identity mismatch")
    length = manifest["size"]
    keys = page_keys(rid, length)
    buf = bytearray(PAGE * len(keys))
    views = [memoryview(buf)[i:i+PAGE] for i in range(0, len(buf), PAGE)]
    require(all(client.get_into(keys, views)), "missing handoff page")
    payload = bytes(memoryview(buf)[:length])
    require(hashlib.sha256(payload).hexdigest() == manifest["sha256"], "handoff checksum mismatch")
    return payload


def model_identity(path):
    # The two workers open the same immutable local snapshot. Detect replacement on this host.
    digest = hashlib.sha256((path / "config.json").read_bytes())
    for shard in sorted(path.glob("*.safetensors")):
        stat = shard.stat()
        digest.update(f"{shard.name}/{stat.st_dev}/{stat.st_ino}/{stat.st_size}/{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def advance(model, ids, cache=None):
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return int(out.logits[0, -1].argmax().item()), out.past_key_values


def continuation(model, first, cache, n, device):
    import torch

    tokens, timestamps = [first], []
    for _ in range(n - 1):
        token, cache = advance(model, torch.tensor([[tokens[-1]]], device=device), cache)
        timestamps.append(perf_counter())
        tokens.append(token)
    return tokens, timestamps


def worker(role, args, endpoint, rid, conn):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from kvfabric_native import ClusterClient

    try:
        torch.set_num_threads(4)
        device = args.prefill_device if role == "P" else args.decode_device
        if device.startswith("cuda"):
            torch.cuda.set_device(device)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="eager",
            local_files_only=True).to(device).eval()
        config = model.config.text_config
        identity = model_identity(args.model)
        shapes = schema(config, args.prompt_tokens)
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        prompt = "Explain how a distributed cache separates metadata from tensor bytes. "
        seq = tokenizer.encode(prompt, add_special_tokens=False)
        ids = torch.tensor([(seq * math.ceil(args.prompt_tokens / len(seq)))[:args.prompt_tokens]], device=device)
        client = ClusterClient(endpoint)
        with torch.inference_mode():
            warm_id, warm_cache = advance(model, ids)
            continuation(model, warm_id, warm_cache, 2, device)
            del warm_cache
            if role == "P":
                t0 = perf_counter()
                token, cache = advance(model, ids)
                baseline_first = perf_counter()
                reference, times = continuation(model, token, cache, args.new_tokens, device)
                del cache
                conn.send(("LOADED", {"ids": reference, "ttft_ms": 1000*(baseline_first-t0),
                                      "itl_ms": intervals([baseline_first] + times)}))
                require(receive(conn, "START") == rid, "wrong request")
                token, cache = advance(model, ids)
                first_at = perf_counter()
                conn.send(("TOKEN", (token, first_at)))
                payload = pack(cache, shapes)
                copied = perf_counter()
                manifest = publish(client, rid, payload)
                manifest.update(model=identity, first=token, length=args.prompt_tokens, tensors=len(shapes),
                                pack_ms=1000*(copied-first_at), put_ms=1000*(perf_counter()-copied))
                conn.send(("READY", manifest))
                require(conn.poll(300), "timeout waiting for request acknowledgement")
                reply, ack_rid = conn.recv()
                require(reply in ("ACK", "NACK") and ack_rid == rid, "stale acknowledgement")
                del cache, payload
            else:
                conn.send(("LOADED", None))
                manifest = receive(conn, "READY")
                require(manifest["model"] == identity and manifest["length"] == args.prompt_tokens,
                        "incompatible model or sequence length")
                t0 = perf_counter()
                payload = retrieve(client, manifest, rid)
                fetched = perf_counter()
                cache = restore(payload, config, shapes, device, model.dtype)
                if device.startswith("cuda"):
                    torch.cuda.synchronize(device)
                restored = perf_counter()
                conn.send(("ACK", rid))
                tokens, times = continuation(model, manifest["first"], cache, args.new_tokens, device)
                conn.send(("DONE", {"ids": tokens, "times": times, "get_ms": 1000*(fetched-t0),
                                    "restore_ms": 1000*(restored-fetched)}))
    except BaseException:
        conn.send(("NACK", traceback.format_exc()))
    finally:
        conn.close()


def intervals(times):
    return [round(1000*(b-a), 3) for a, b in zip(times, times[1:])]


@contextmanager
def server(command):
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        require(select.select([proc.stdout], [], [], 20)[0], "server startup timed out")
        line = proc.stdout.readline().split()
        require(len(line) == 2 and line[0] == "LISTEN", f"server startup failed: {line}")
        yield f"127.0.0.1:{line[1]}"
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()


def run(args):
    # Only request identity, first token, manifest, ACK and timings cross the pipes.
    ctx = multiprocessing.get_context("spawn")
    rid = uuid.uuid4().hex
    with ExitStack() as stack:
        endpoint = stack.enter_context(server([args.build / "kvfabric_master", "127.0.0.1:0"]))
        for node in ("pd-a", "pd-b"):
            stack.enter_context(server([args.build / "kvfabric_server", "127.0.0.1", "0", str(PAGE),
                                        str(MAX_PAGES//2), "--master", endpoint, "--node", node]))
        peers, jobs = [], []
        try:
            for role in ("P", "D"):
                control, remote = ctx.Pipe()
                proc = ctx.Process(target=worker, args=(role, args, endpoint, rid, remote))
                proc.start()
                remote.close()
                peers.append(control)
                jobs.append(proc)
            prefill, decode = peers
            baseline = receive(prefill, "LOADED")
            receive(decode, "LOADED")
            start = perf_counter()
            prefill.send(("START", rid))
            first, first_at = receive(prefill, "TOKEN")
            manifest = receive(prefill, "READY")
            require(manifest["first"] == first and manifest["rid"] == rid, "stale producer")
            if args.check_incomplete:
                # Announce one extra page under the same UUID; it was never written.
                manifest["size"] += PAGE
                decode.send(("READY", manifest))
                require(decode.poll(300), "timeout waiting for incomplete handoff rejection")
                kind, reason = decode.recv()
                require(kind == "NACK" and "missing handoff page" in reason, "D accepted incomplete state")
                prefill.send(("NACK", rid))
                print(f"Verified NACK for missing page in {rid}; decoder never installed the cache", flush=True)
                return
            decode.send(("READY", manifest))
            ack = receive(decode, "ACK")
            require(ack == rid, "stale acknowledgement")
            prefill.send(("ACK", ack))
            result = receive(decode, "DONE")
            require(baseline["ids"] == result["ids"], "split and monolithic greedy IDs differ")
            elapsed = intervals([first_at] + result.pop("times"))
            print(json.dumps({"model": args.model.name, "devices": [args.prefill_device,args.decode_device],
                              "request": rid, "prompt_tokens": args.prompt_tokens, "new_tokens": args.new_tokens,
                              "state_bytes": manifest["size"], "pages": math.ceil(manifest["size"]/PAGE),
                              "tensors": manifest["tensors"], "baseline": baseline, "ids":result["ids"],
                              "split_ttft_ms": 1000*(first_at-start), "split_itl_ms":elapsed,
                              **{k:manifest[k] for k in ("pack_ms","put_ms")},
                              **{k:result[k] for k in ("get_ms","restore_ms")}}, indent=2),flush=True)
        except BaseException:
            for conn in peers:
                try:
                    conn.send(("NACK", rid))
                except (BrokenPipeError, EOFError, OSError):
                    pass
            raise
        finally:
            for conn in peers:
                conn.close()
            for proc in jobs:
                proc.join(1)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(3)
                if proc.is_alive():
                    proc.kill()
                    proc.join()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--build", type=Path, default=Path("build"))
    ap.add_argument("--prefill-device", default="cuda:0")
    ap.add_argument("--decode-device", default="cuda:1")
    ap.add_argument("--prompt-tokens", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, default=8)
    ap.add_argument("--check-incomplete", action="store_true", help="verify rejection when the last page is missing")
    args = ap.parse_args()
    require(1 <= args.prompt_tokens <= 2048 and 2 <= args.new_tokens <= 128, "token count outside supported range")
    args.build = args.build.resolve()
    args.model = args.model.resolve()
    sys.path.insert(0, str(args.build / "python"))
    run(args)
