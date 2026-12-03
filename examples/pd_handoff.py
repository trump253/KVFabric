"""Run sequential batch-1 text requests through two Qwen3.5 workers and KVFabric."""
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


def restore(tensors, config, shapes, device, model_dtype):
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache

    require(tensors.keys() == shapes.keys(), "incomplete hybrid tensor set")
    for key, t in tensors.items():
        dtypes = (model_dtype, torch.float32) if key.startswith("recurrent_states.") else (model_dtype,)
        require(t.dtype in dtypes and tuple(t.shape) == shapes[key], f"invalid {key}")
    cache = Qwen3_5DynamicCache(config)
    for key, t in tensors.items():
        field, layer = key.split(".")
        getattr(cache, field)[int(layer)] = t.to(device, non_blocking=t.is_pinned())
    return cache


def page_keys(rid, length):
    count = math.ceil(length / PAGE)
    require(0 < count <= MAX_PAGES, "request exceeds supported page limit")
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
    # The receiver may have a separate filesystem; hash the immutable snapshot once at startup.
    digest = hashlib.sha256()
    for part in [path / "config.json", *sorted(path.glob("*.safetensors"))]:
        digest.update(part.name.encode())
        with part.open("rb") as data:
            digest.update(hashlib.file_digest(data, "sha256").digest())
    return digest.hexdigest()


def advance(model, ids, cache=None):
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return int(out.logits[0, -1].argmax().item()), out.past_key_values


def continuation(model, first, cache, n, device, second_ready=None):
    import torch

    tokens, timestamps = [first], []
    for _ in range(n - 1):
        token, cache = advance(model, torch.tensor([[tokens[-1]]], device=device), cache)
        timestamps.append(perf_counter())
        tokens.append(token)
        if second_ready is not None and len(tokens) == 2:
            second_ready(token)
    return tokens, timestamps


def chunked(args):
    return args.transport == "tcp-persistent" or (args.transport == "pool" and args.pipeline)


def prefill_request(conn, rid, ids, model, client, shapes, identity, args, host):
    t0 = perf_counter()
    token, cache = advance(model, ids)
    baseline_first = perf_counter()
    reference, times = continuation(model, token, cache, args.new_tokens, ids.device)
    del cache
    conn.send(("BASELINE", {"ids": reference, "ttft_ms": 1000*(baseline_first-t0),
                            "itl_ms": intervals([baseline_first] + times)}))
    require(receive(conn, "START") == rid, "stale prefill request")
    token, cache = advance(model, ids)
    first_at = perf_counter()
    conn.send(("TOKEN", (token, first_at)))
    with ExitStack() as owned:
        if args.transport == "l3":
            payload = pack(cache, shapes)
            packed = perf_counter()
            manifest = publish(client, rid, payload)
        elif args.transport == "pool" and not args.pipeline:
            manifest = host.stage(cache, rid)
            packed = perf_counter()
        elif chunked(args):
            manifest, sources = host.describe(cache)
            packed = perf_counter()
        else:
            from pd_buffers import shared_write
            manifest = host.stage(cache)
            packed = perf_counter()
            if args.transport == "shm":
                manifest["segment"] = shared_write(host, manifest, owned)
        put_ms = 1000 * (perf_counter() - packed)
        manifest.update(rid=rid, model=identity, first=token, length=ids.size(1), tensors=len(shapes),
                        pack_ms=1000*(packed-first_at))
        conn.send(("READY", manifest))
        send_error = None
        if chunked(args):
            sending = perf_counter()
            try:
                host.transfer(rid, sources, write=True)
            except Exception as error:
                if args.transport == "pool":
                    host.channel.close()
                else:
                    host.disconnect()
                send_error = error
            put_ms = 1000 * (perf_counter() - sending)
        require(conn.poll(300), "timeout waiting for destination")
        kind, reply = conn.recv()
        if kind == "LISTEN":
            from pd_buffers import tcp_write
            peer_rid, address = reply
            require(args.transport == "tcp" and peer_rid == rid, "stale data endpoint")
            sending = perf_counter()
            tcp_write(host, address, rid)
            put_ms = 1000*(perf_counter()-sending)
            require(conn.poll(300), "timeout waiting for transfer acknowledgement")
            kind, reply = conn.recv()
        require(kind in ("ACK", "NACK") and reply == rid, "stale acknowledgement")
        if args.transport == "pool":
            host.finish(kind == "ACK")
        elif args.transport == "tcp-persistent" and kind == "NACK":
            host.disconnect()
        if kind == "ACK" and send_error is not None:
            raise send_error
    # The cache and host buffers stay in this frame until the receiver ACKs or rejects.
    if kind == "ACK":
        conn.send(("RELEASED", (put_ms, host.stats if chunked(args) else {})))


def decode_request(conn, rid, model, client, shapes, identity, device, args, host):
    manifest = receive(conn, "READY")
    if args.transport == "tcp-persistent":
        host.connect()
    require(manifest["rid"] == rid and manifest["model"] == identity
            and manifest["length"] == args.prompt_tokens, "incompatible request, model or sequence length")
    t0 = perf_counter()
    if args.transport == "l3":
        from safetensors.torch import load
        payload = retrieve(client, manifest, rid)
        fetched = perf_counter()
        tensors = load(payload)
    elif args.transport in ("pool", "tcp-persistent"):
        tensors = host.read(manifest, rid)
        fetched = perf_counter()
    else:
        from pd_buffers import direct_read
        tensors = direct_read(host, manifest, rid, conn, args)
        fetched = perf_counter()
    try:
        cache = restore(tensors, model.config.text_config, shapes, device, model.dtype)
    finally:
        # Keep staging valid even if restoring a later layer fails after queued H2D copies.
        if device.startswith("cuda"):
            import torch
            torch.cuda.current_stream(device).synchronize()
    if args.transport == "pool":
        host.finish()
    restored = perf_counter()
    conn.send(("ACK", rid))
    notify = (lambda token: conn.send(("SECOND", (rid, token)))) if args.decode_ssh else None
    tokens, times = continuation(model, manifest["first"], cache, args.new_tokens, device, notify)
    conn.send(("DONE", {"ids": tokens, "times": times, "get_ms": 1000*(fetched-t0),
                        "restore_ms": 1000*(restored-fetched),
                        **({"pool_reader": host.mode} if args.transport == "pool" else {}),
                        **({"reader_stats": host.stats} if chunked(args) else {})}))


def worker(role, args, endpoint, conn):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from kvfabric_native import ClusterClient

    host = None
    try:
        torch.set_num_threads(4)
        device = args.prefill_device if role == "P" else args.decode_device
        if device.startswith("cuda"):
            torch.cuda.set_device(device)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model, dtype=getattr(torch, args.dtype), attn_implementation="eager",
            local_files_only=True).to(device).eval()
        identity = model_identity(args.model)
        shapes = schema(model.config.text_config, args.prompt_tokens)
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        client = ClusterClient(endpoint) if args.transport == "l3" else None
        if args.transport == "pool":
            from pd_shared import SharedState
            state_type = SharedState
            if args.pipeline:
                from pd_shared import ChunkedSharedState
                state_type = ChunkedSharedState
            host = state_type(role, shapes, model.dtype, device, args, MAX_PAGES * PAGE)
        elif args.transport == "tcp-persistent":
            from pd_pipeline import ChunkedTCP
            host = ChunkedTCP(role, shapes, model.dtype, device, args, MAX_PAGES * PAGE)
        elif args.transport != "l3":
            from pd_buffers import HostState
            host = HostState(shapes, model.dtype, device, args.pinned, MAX_PAGES * PAGE)

        def prompt_ids(text):
            seq = tokenizer.encode(text, add_special_tokens=False)
            require(seq, "prompt produced no tokens")
            return torch.tensor([(seq * math.ceil(args.prompt_tokens / len(seq)))[:args.prompt_tokens]], device=device)

        with torch.inference_mode():
            warm_id, warm_cache = advance(model, prompt_ids(args.prompt[0]))
            continuation(model, warm_id, warm_cache, 2, device)
            del warm_cache
            conn.send(("LOADED", host.address if args.transport == "tcp-persistent" else None))
            if args.transport == "tcp-persistent" and role == "P":
                host.address = receive(conn, "ENDPOINT")
            for _ in range(args.requests):
                rid, prompt, *channel = receive(conn, "BEGIN")
                if channel:
                    host.channel = channel[0]
                try:
                    if role == "P":
                        prefill_request(conn, rid, prompt_ids(prompt), model, client, shapes, identity, args, host)
                    else:
                        decode_request(conn, rid, model, client, shapes, identity, device, args, host)
                except Exception:
                    if args.transport == "tcp-persistent":
                        host.disconnect()
                    elif args.transport == "pool":
                        if role == "D":
                            host.finish()
                        else:
                            host.finish(False)
                    conn.send(("NACK", {"rid": rid, "error": traceback.format_exc()}))
                finally:
                    if channel:
                        host.channel.close()
    except (EOFError, BrokenPipeError):
        pass
    except BaseException:
        conn.send(("NACK", traceback.format_exc()))
    finally:
        if host is not None and args.transport in ("tcp-persistent", "pool"):
            host.close()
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


def exchange(args, peers, rid, prompt, inject_failure):
    prefill, decode = peers
    if args.transport == "pool" and args.pipeline:
        # The per-request local pipe carries only descriptors and credits. EOF cancels this batch.
        a, b = multiprocessing.Pipe()
        with a, b:
            prefill.send(("BEGIN", (rid, prompt, a)))
            decode.send(("BEGIN", (rid, prompt, b)))
    else:
        for conn in peers:
            conn.send(("BEGIN", (rid, prompt)))
    baseline = receive(prefill, "BASELINE")
    start = perf_counter()
    prefill.send(("START", rid))
    first, first_at = receive(prefill, "TOKEN")
    first_observed = perf_counter()
    manifest = receive(prefill, "READY")
    require(manifest["first"] == first and manifest["rid"] == rid, "stale producer")
    if inject_failure and args.check_incomplete:
        manifest["size"] += PAGE
    decode.send(("READY", manifest))
    require(decode.poll(300), "timeout waiting for acknowledgement")
    kind, reply = decode.recv()
    if kind == "LISTEN":
        require(args.transport == "tcp" and reply[0] == rid, "unexpected TCP listener")
        prefill.send((kind, reply))
        require(decode.poll(300), "timeout waiting for TCP acknowledgement")
        kind, reply = decode.recv()
    if kind == "NACK":
        require(isinstance(reply, dict) and reply.get("rid") == rid, "stale rejection")
        require(isinstance(reply.get("error"), str) and reply["error"], "invalid rejection reason")
        prefill.send(("NACK", rid))
        if not inject_failure:
            return reply["error"]
        reason = "missing handoff page" if args.transport == "l3" else "incomplete transfer extent"
        if args.check_disconnect:
            reason = "TCP transfer"
        require(reason in reply["error"], reply["error"])
        print(f"Verified NACK for incomplete state in {rid}; decoder never installed the cache", flush=True)
        return
    require(kind == "ACK" and reply == rid and not inject_failure, "invalid handoff acknowledgement")
    prefill.send(("ACK", rid))
    observed_itl = None
    if args.decode_ssh:
        second_rid, second = receive(decode, "SECOND")
        observed_itl = 1000 * (perf_counter() - first_observed)
        require(second_rid == rid and second == baseline["ids"][1], "unexpected remote second token")
    put_ms, send_stats = receive(prefill, "RELEASED")
    result = receive(decode, "DONE")
    require(baseline["ids"] == result["ids"], "split and monolithic greedy IDs differ")
    times = result.pop("times")
    # The SSH decoder has its own monotonic clock. Its later decode intervals are comparable.
    elapsed = ([None] if args.decode_ssh else intervals([first_at, times[0]])) + intervals(times)
    print(json.dumps({"model": args.model.name, "transport": args.transport, "pinned": args.pinned, "devices": [args.prefill_device,args.decode_device],
                      "request": rid, "prompt": prompt, "prompt_tokens": args.prompt_tokens,
                      "new_tokens": args.new_tokens, "state_bytes": manifest["size"],
                      "pages": math.ceil(manifest["size"]/PAGE), "tensors": manifest["tensors"],
                      "baseline": baseline, "ids": result["ids"],
                      "split_ttft_ms": 1000*(first_at-start), "split_itl_ms": elapsed,
                      "remote_observed_first_itl_ms": observed_itl,
                      "pack_ms": manifest["pack_ms"], "put_ms": put_ms,
                      **({"pool_writer": manifest["pool_writer"], "pool_reader": result["pool_reader"]}
                         if args.transport == "pool" else {}),
                      **({f"{args.transport.split('-')[0]}_writer_stats": send_stats,
                          f"{args.transport.split('-')[0]}_reader_stats": result["reader_stats"], "pipeline": args.pipeline}
                         if chunked(args) else {}),
                      **{k:result[k] for k in ("get_ms","restore_ms")}}, indent=2), flush=True)


def run(args):
    # Only control metadata and generated IDs cross the pipes.
    ctx = multiprocessing.get_context("spawn")
    with ExitStack() as stack:
        pool = None
        if args.transport == "pool":
            from pd_shared import create_pool
            pool = stack.enter_context(create_pool(args))
        endpoint = args.master
        if args.transport == "l3" and not endpoint:
            endpoint = stack.enter_context(server([args.build / "kvfabric_master", "127.0.0.1:0"]))
            for node in ("pd-a", "pd-b"):
                stack.enter_context(server([args.build / "kvfabric_server", "127.0.0.1", "0", str(PAGE),
                                            str(MAX_PAGES//2), "--master", endpoint, "--node", node]))
        peers, jobs = [], []
        rid = None
        try:
            for role in ("P", "D"):
                if role == "D" and args.decode_ssh:
                    from pd_remote import start
                    peers.append(stack.enter_context(start(args, endpoint)))
                    continue
                control, remote = ctx.Pipe()
                proc = ctx.Process(target=worker, args=(role, args, endpoint, remote))
                proc.start()
                remote.close()
                peers.append(control)
                jobs.append(proc)
            _, address = [receive(conn, "LOADED") for conn in peers]
            if pool is not None:
                pool.unlink()
            if args.transport == "tcp-persistent":
                peers[0].send(("ENDPOINT", address))
            failures = 0
            for i in range(args.requests):
                rid = uuid.uuid4().hex
                error = exchange(args, peers, rid, args.prompt[i % len(args.prompt)],
                                 (args.check_incomplete or args.check_disconnect) and i == 0)
                if error:
                    failures += 1
                    print(f"Rejected request {rid}\n{error}", file=sys.stderr, flush=True)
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
        require(not failures, f"{failures}/{args.requests} requests rejected")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--build", type=Path, default=Path("build"))
    ap.add_argument("--master", help="existing Master endpoint; requires nodes with 1 MiB pages")
    ap.add_argument("--transport", choices=["l3", "tcp", "shm", "pool", "tcp-persistent"], default="l3")
    ap.add_argument("--data-address", default="127.0.0.1", help="TCP receiver bind and advertised address")
    ap.add_argument("--decode-ssh", help="SSH alias for a TCP decode worker")
    ap.add_argument("--remote-project", type=Path, help="KVFabric checkout on the decode host")
    ap.add_argument("--remote-model", type=Path, help="matching model snapshot on the decode host")
    ap.add_argument("--dtype", choices=["bfloat16","float16"], default="bfloat16")
    ap.add_argument("--pinned", action="store_true", help="reuse page-locked host staging for direct GPU transfers")
    ap.add_argument("--pool-staging", action="store_true", help="use private pinned staging for the shared pool")
    ap.add_argument("--chunk-kib", type=int, default=1024, help="TCP or pooled transfer chunk size in KiB")
    ap.add_argument("--pipeline", action="store_true", help="overlap CUDA copies and transport with two pinned chunks")
    ap.add_argument("--check-disconnect", action="store_true", help="close the data socket after the first chunk")
    ap.add_argument("--requests", type=int, default=1)
    ap.add_argument("--prompt", action="append", help="repeat to cycle through multiple prompt texts")
    ap.add_argument("--prefill-device", default="cuda:0")
    ap.add_argument("--decode-device", default="cuda:1")
    ap.add_argument("--prompt-tokens", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, default=8)
    ap.add_argument("--check-incomplete", action="store_true", help="verify rejection when the last page is missing")
    args = ap.parse_args()
    require(1 <= args.prompt_tokens <= 2048 and 2 <= args.new_tokens <= 128, "token count outside supported range")
    require(not args.decode_ssh or (args.transport in ("tcp", "tcp-persistent") and args.remote_project),
            "remote decode requires TCP and --remote-project")
    require(not args.pinned or args.transport != "l3", "--pinned applies to TCP/SHM")
    require(4 <= args.chunk_kib <= 16384, "TCP chunk must be 4 KiB to 16 MiB")
    require(not args.pipeline or (args.transport in ("tcp-persistent", "pool") and args.pinned and
            all(d.startswith("cuda") for d in (args.prefill_device, args.decode_device))),
            "pipeline requires pinned TCP or pool chunks on two CUDA workers")
    require(not args.pool_staging or (args.transport == "pool" and args.pinned),
            "pool staging requires --transport pool --pinned")
    require(not args.check_disconnect or (args.transport == "tcp-persistent" and not args.check_incomplete),
            "disconnect injection requires tcp-persistent and a single failure mode")
    require(args.requests > 0, "request count must be positive")
    args.prompt = args.prompt or ["Explain how a distributed cache separates metadata from tensor bytes. ",
                                  "List the first ten prime numbers in increasing order. "]
    args.build = args.build.resolve()
    args.model = args.model.resolve()
    sys.path.insert(0, str(args.build / "python"))
    run(args)
