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
            "elapsed_ms": round(1000 * (time.monotonic() - start), 3),
            "sources": meta.get("cached_tokens_details") or {}, "ttft_ms": round(ttft, 3)}


def counter(url, name):
    with http.open(url + "/metrics", timeout=10) as response:
        lines = response.read().decode().splitlines()
    return sum(float(line.split()[-1]) for line in lines if line.startswith(name + "{"))


def prompt(seed, length):
    rng = Random(seed)
    return [rng.randrange(100, 10000) for _ in range(length)]


def inputs(seed, length, tokenizer):
    if tokenizer is None:
        prefix = prompt(seed, length)
        return prefix + [123, 33], prefix + [69, 997]
    city = ("Lima", "Oslo", "Rome", "Tokyo", "Paris")[seed % 5]
    text = f"Record {seed}. The city assigned to this record is {city}.\n"
    text += "Additional records describe the train schedule. " * length
    prefix = tokenizer.encode(text, add_special_tokens=False).ids[:length]
    def suffix(s):
        return tokenizer.encode(s, add_special_tokens=False).ids
    return (prefix + suffix("\nSummarize the train schedule."),
            prefix + suffix("\nWhat city was assigned in the first record? The city is"))


def confirm_backup(url, tokens, length):
    written = counter(url, "sglang:backuped_tokens_total")
    generated = generate(url, tokens)
    end = time.monotonic() + 45
    while counter(url, "sglang:backuped_tokens_total") - written < length:
        if time.monotonic() >= end:
            raise RuntimeError("producer did not confirm the prompt's L3 backup")
        time.sleep(0.1)
    # Drains every pending write-through before the next branch is measured.
    # The global token counter can include a previous warm-up or partial chunk.
    with http.open(url + "/flush_cache?timeout=15", timeout=60) as response:
        response.read()
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["baseline", "produce", "compare"])
    parser.add_argument("--reader", required=True, help="worker URL (writer for produce mode)")
    parser.add_argument("--producer", help="live independent writer, or omit after produce mode")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1281)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--prefix", type=int, default=512)
    parser.add_argument("--prefixes", nargs="+", type=int, help="cycle these lengths across trials")
    parser.add_argument("--workload", choices=["random", "text", "mixed"], default="random")
    parser.add_argument("--expected-storage", nargs="+", type=int, metavar="TOKENS",
                        help="expected L3 tokens per trial (cycled); defaults to the whole prefix")
    args = parser.parse_args()
    lengths = args.prefixes or [args.prefix]
    if args.trials < 1 or any(n < 64 or n % 64 for n in lengths):
        parser.error("use positive trials and prefix length in multiples of 64")
    with http.open(args.reader + "/model_info", timeout=10) as response:
        model = json.load(response)["model_path"]
    tokenizer = None
    if args.workload != "random":
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))
    settings = {"model": model, "trials": args.trials, "prefix": args.prefix,
                "seed": args.seed, "workload": args.workload}
    if args.prefixes:
        settings["prefixes"] = lengths
    if args.mode == "compare":
        reference = json.loads(args.baseline.read_text())
        if reference["settings"] != settings:
            raise ValueError("baseline settings differ from reader settings")
    # Warm up each worker on a disjoint prefix without populating the reader's test keys.
    warmup_seed = args.seed - (2 if args.mode == "produce" else 1)
    # A text-only first forward also warms a fresh server with --skip-server-warmup.
    generate(args.reader, [13, 89, 381, 17])
    generate(args.reader, prompt(warmup_seed, max(lengths)) + [19, 27])
    if args.producer:
        generate(args.producer, [13, 89, 381, 17])
        generate(args.producer, prompt(args.seed - 2, max(lengths)) + [19, 27])
    rows = []
    failures = 0
    for i in range(args.trials):
        seed = args.seed + i
        length = lengths[i % len(lengths)]
        expected = args.expected_storage[i % len(args.expected_storage)] if args.expected_storage else length
        if not 0 <= expected <= length or expected % 64:
            parser.error("expected L3 tokens must be page-aligned and within the prefix")
        text = args.workload == "text" or (args.workload == "mixed" and i % 2 == 1)
        a, b = inputs(seed, length, tokenizer if text else None)
        if args.mode == "baseline":
            cold = generate(args.reader, b)
            warm = generate(args.reader, b)
            # Flush the native worker, then prime it with the exact producer input.
            with http.open(args.reader + "/flush_cache?timeout=10", timeout=15) as response:
                response.read()
            prime = generate(args.reader, a)
            branch = generate(args.reader, b)
            good_cache = (cold["cached"] == prime["cached"] == 0
                          and warm["cached"] == branch["cached"] == length)
            equal = cold["ids"] == warm["ids"]
            row = {"seed": seed, "cold": cold, "warm": warm, "branch": branch,
                   "valid_cache": good_cache, "warm_matches_cold": equal}
            failures += not (good_cache and equal and branch["ids"] == cold["ids"])
        elif args.mode == "produce":
            row = {"seed": seed, "writer": confirm_backup(args.reader, a, length)}
        else:
            if args.producer:
                confirm_backup(args.producer, a, length)
            before = counter(args.reader, "sglang:prefetched_tokens_total")
            result = generate(args.reader, b)
            loaded = int(counter(args.reader, "sglang:prefetched_tokens_total") - before)
            native = reference["rows"][i]
            matches = {k: result["ids"] == native[k]["ids"] for k in ("cold", "warm", "branch")}
            source = result["sources"]
            stored = (loaded == result["cached"] == source.get("storage", 0) == expected
                      and source.get("device", 0) == source.get("host", 0) == 0)
            row = {"seed": seed, "l3": result, "loaded_tokens": loaded,
                   "valid_source": stored, "matches": matches}
            failures += not (stored and all(matches.values()))
        row.update(prefix=length, workload="text" if text else "random")
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.mode == "baseline":
        args.baseline.write_text(json.dumps({"settings": settings, "rows": rows}, indent=2) + "\n")
    if failures:
        raise SystemExit(f"{failures} of {len(rows)} trials differed; all rows are recorded")


if __name__ == "__main__":
    main()
