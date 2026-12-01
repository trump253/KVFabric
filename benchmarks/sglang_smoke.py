"""Compare independent SGLang workers using the same deterministic prompts."""
import argparse
import json
from pathlib import Path
from random import Random
import time
from urllib.request import ProxyHandler, Request, build_opener


http = build_opener(ProxyHandler({}))


def generate(url, tokens):
    payload = json.dumps({
        "input_ids": tokens, "stream": True,
        "sampling_params": {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True},
    }).encode()
    req = Request(url + "/generate", payload, {"Content-Type": "application/json"})
    start = time.monotonic()
    ttft = None
    last = None
    with http.open(req, timeout=180) as response:
        for line in response:
            if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(event["error"])
                if event.get("output_ids"):
                    last = event
                    if ttft is None:
                        ttft = 1000 * (time.monotonic() - start)
    if last is None or len(last["output_ids"]) != 8:
        raise RuntimeError(f"incomplete response: {last}")
    meta = last["meta_info"]
    return {"ids": last["output_ids"], "cached": meta["cached_tokens"],
            "sources": meta.get("cached_tokens_details") or {}, "ttft_ms": round(ttft, 3)}


def counter(url, name):
    with http.open(url + "/metrics", timeout=10) as response:
        lines = response.read().decode().splitlines()
    return sum(float(line.split()[-1]) for line in lines if line.startswith(name + "{"))


def prompt(seed, length):
    rng = Random(seed)
    return [rng.randrange(100, 10000) for _ in range(length)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["baseline", "compare"])
    parser.add_argument("--reader", required=True, help="worker B URL")
    parser.add_argument("--producer", help="worker A URL for compare")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1281)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--prefix", type=int, default=512)
    args = parser.parse_args()
    if args.trials < 1 or args.prefix < 64 or args.prefix % 64:
        parser.error("use positive trials and prefix length in multiples of 64")
    if args.mode == "compare" and not args.producer:
        parser.error("compare needs an independent --producer")
    with http.open(args.reader + "/model_info", timeout=10) as response:
        model = json.load(response)["model_path"]
    settings = {"model": model, "trials": args.trials, "prefix": args.prefix, "seed": args.seed}
    baseline = []
    if args.mode == "compare":
        reference = json.loads(args.baseline.read_text())
        if reference["settings"] != settings:
            raise ValueError("baseline settings differ from reader settings")
        baseline = reference["rows"]
    # Distinct prefixes warm kernels of the measured shape without warming the tested cache keys.
    warmup = prompt(args.seed - 1, args.prefix) + [19, 27]
    generate(args.reader, warmup)
    if args.producer:
        generate(args.producer, prompt(args.seed - 2, args.prefix) + [19, 27])
    rows = []
    for i in range(args.trials):
        prefix = prompt(args.seed + i, args.prefix)
        reader_input = prefix + [69, 997]
        if args.mode == "baseline":
            cold = generate(args.reader, reader_input)
            warm = generate(args.reader, reader_input)
            if cold["cached"] or warm["cached"] < args.prefix or cold["ids"] != warm["ids"]:
                raise RuntimeError(f"native cache or token mismatch: {cold=} {warm=}")
            row = {"cold": cold, "warm": warm}
        else:
            written = counter(args.producer, "sglang:backuped_tokens_total")
            generate(args.producer, prefix + [123, 33])
            end = time.monotonic() + 45
            while counter(args.producer, "sglang:backuped_tokens_total") - written < args.prefix:
                if time.monotonic() >= end:
                    raise RuntimeError("producer did not confirm the prompt's L3 backup")
                time.sleep(0.1)
            read_before = counter(args.reader, "sglang:prefetched_tokens_total")
            row = generate(args.reader, reader_input)
            row["loaded_tokens"] = int(counter(args.reader, "sglang:prefetched_tokens_total") - read_before)
            if (row["loaded_tokens"] != args.prefix or row["ids"] != baseline[i]["cold"]["ids"]
                    or row["sources"].get("storage") != args.prefix
                    or row["sources"].get("device", 0) or row["sources"].get("host", 0)):
                raise RuntimeError(f"cross-worker prefix or generated ids mismatch: {row=}")
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.mode == "baseline":
        args.baseline.write_text(json.dumps({"settings": settings, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
