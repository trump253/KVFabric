"""Optional integration check using vLLM's actual shared-memory primary tier layout."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys
import time
from uuid import uuid4

import numpy as np
from vllm.v1.kv_offload.base import LookupResult, ReqContext, ScheduleEndContext, make_offload_key
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig, OffloadingConfig, OffloadingGroupConfig,
    OffloadingModelConfig, OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.tiering.base import JobMetadata, JobResult
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory

from run_transport_test import listening


def smoke(endpoint, stack):
    spec_options = {"spec_name": "KVFabricOffloadingSpec", "spec_module_path": "kvfabric_vllm",
                    "cpu_bytes_to_use": 4 * 8192}
    config = OffloadingConfig(
        (OffloadingGroupConfig(16, ("testing.layer.0",)),), 8192, False, spec_options, uuid4().hex,
        OffloadingModelConfig("cpu-tier-fixture", "float16"), OffloadingCacheConfig(16, 1),
        OffloadingParallelConfig(0, 1, 1, 1, 1, 1, 0, True),
    )
    spec = OffloadingSpecFactory.create_spec(config)
    tiers, raw = [], []
    for _ in range(2):
        region = SharedOffloadRegion(uuid4().hex, 4, None, 8192, 8192)
        stack.callback(region.cleanup)
        view = region.create_kv_memoryview()
        stack.callback(view.release)
        tier = SecondaryTierFactory.create_secondary_tier(
            {"type": "kvfabric", "master_endpoint": endpoint, "namespace": "smoke"},
            view, spec)
        stack.callback(tier.shutdown)
        tiers.append(tier)
        raw.append(np.asarray(view))

    keys = [make_offload_key(b"same-token-hash", group) for group in (0, 1)]
    context = ReqContext("smoke")
    rng = np.random.default_rng(42)
    values = rng.integers(-128, 128, (2, 8192), dtype=np.int8)
    raw[0][[2, 1]] = values
    tiers[0].submit_store(JobMetadata(1, keys, np.array([2, 1]), False, context))
    tiers[0].drain_jobs()
    assert tiers[0].get_finished_jobs() == [JobResult(1, True)]
    reader = tiers[1]
    result = [reader.lookup(key, context) for key in keys]
    assert result == [LookupResult.RETRY] * 2
    deadline = time.monotonic() + 5
    while LookupResult.RETRY in result and time.monotonic() < deadline:
        reader.on_schedule_end(ScheduleEndContext([], []))
        time.sleep(0.005)
        result = [reader.lookup(key, context) for key in keys]
    assert result == [LookupResult.HIT] * 2
    reader.submit_load(JobMetadata(2, keys, np.array([0, 3]), True, context))
    reader.drain_jobs()
    assert reader.get_finished_jobs() == [JobResult(2, True)]
    assert np.array_equal(raw[1][[0, 3]], values)
    reader.on_request_finished(context)
    print("vLLM secondary tier: restored 2 distinct 8192-byte blocks through 2 nodes")


def generate(endpoint, model, output):
    from vllm import LLM, SamplingParams

    options = {
        "spec_name": "KVFabricOffloadingSpec", "spec_module_path": "kvfabric_vllm",
        "cpu_bytes_to_use": 256 << 20,
        "secondary_tiers": [{"type": "kvfabric", "master_endpoint": endpoint,
                             "namespace": model, "page_bytes": 4096}],
    }
    engine = LLM(model=model, tensor_parallel_size=1, dtype="float16", enforce_eager=True,
                 enable_prefix_caching=True, language_model_only=True,
                 max_model_len=4096, max_num_seqs=1, max_num_batched_tokens=2048,
                 gpu_memory_utilization=float(os.environ.get("VLLM_SMOKE_MEMORY", "0.32")),
                 kv_transfer_config={"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
                                     "kv_connector_extra_config": options})
    tokens = ([101, 903, 421, 21] * 448) + [508]
    result = engine.generate([{"prompt_token_ids": tokens}],
                             SamplingParams(max_tokens=8, temperature=0), use_tqdm=False)[0]
    # Continuing engine steps lets outstanding stores finish before process exit.
    while engine.llm_engine.has_unfinished_requests():
        engine.llm_engine.step()
    Path(output).write_text(json.dumps([result.num_cached_tokens, result.outputs[0].token_ids]))


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        generate(*sys.argv[2:])
        sys.exit(0)
    build = Path(sys.argv[1])
    with ExitStack() as stack:
        _, port = stack.enter_context(listening([str(build / "kvfabric_master"), "127.0.0.1:0"]))
        endpoint = f"127.0.0.1:{port}"
        for name in ("a", "b"):
            stack.enter_context(listening([str(build / "kvfabric_server"), "127.0.0.1", "0",
                                          "4096", "32768" if len(sys.argv) > 2 else "8", "--master", endpoint, "--node", name]))
        if len(sys.argv) == 2:
            smoke(endpoint, stack)
        else:
            with tempfile.TemporaryDirectory() as temp:
                results = []
                for i in range(2):
                    output = Path(temp) / str(i)
                    subprocess.run([sys.executable, __file__, "--worker", endpoint, sys.argv[2], output],
                                   env=dict(os.environ, PYTHONHASHSEED="0"), check=True, timeout=600)
                    results.append(json.loads(output.read_text()))
            print("Two independent engines [cached tokens, generated token IDs]:", results, flush=True)
            assert results[0][0] == 0 and results[1][0] > 0
            assert results[0][1] == results[1][1]
