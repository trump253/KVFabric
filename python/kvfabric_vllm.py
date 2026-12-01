"""vLLM OffloadingConnector secondary tier backed by the KVFabric cluster SDK."""

import errno
from functools import partial
from hashlib import sha256
import json
import mmap
from types import SimpleNamespace

import kvfabric_native
import vllm
from vllm.v1.kv_offload.base import LookupResult, RequestOffloadingContext
from vllm.v1.kv_offload.cpu import shared_offload_region
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.tiering.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.tiering.base import JobResult, SecondaryTierManager
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec as KVFabricOffloadingSpec


class _Lookup(AsyncLookupManager):
    def __init__(self, tier):
        self.tier = tier
        super().__init__(tier.tier_type)

    def batch_lookup(self, keys, req_context):
        names = [name for key in keys for name in self.tier.page_names(key)]
        hits = self.tier.client.exists_many(names)
        count = self.tier.pages_per_block
        return [all(hits[i : i + count]) for i in range(0, len(hits), count)]


class KVFabricTier(SecondaryTierManager):
    def __init__(self, offloading_spec, primary_kv_view, tier_type, master_endpoint,
                 namespace, page_bytes=4096):
        super().__init__(offloading_spec, primary_kv_view, tier_type)
        if (not namespace or page_bytes < 1 or primary_kv_view.ndim != 2
                or not primary_kv_view.c_contiguous or primary_kv_view.readonly):
            raise ValueError("A namespace, positive page_bytes and contiguous writable host rows are required")
        self.block_bytes = primary_kv_view.strides[0]
        if self.block_bytes % page_bytes:
            raise ValueError(f"page_bytes {page_bytes} must divide host row size {self.block_bytes}")
        self.pages_per_block = self.block_bytes // page_bytes
        self.page_bytes = page_bytes
        self.raw = primary_kv_view.cast("B")
        mapper = FileMapper.from_offloading_spec("", offloading_spec, offloading_spec.blocks_per_chunk)
        identity = [vllm.__version__, namespace, mapper.get_run_config(), mapper.rank,
                    self.block_bytes, page_bytes]
        self.prefix = "vllm-" + sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.client = kvfabric_native.ClusterClient(master_endpoint)
        self.lookups = _Lookup(self)
        self.jobs = DualQueueThreadPool(1, 1, "kvfabric_vllm")

    def page_names(self, key):
        return [f"{self.prefix}/{key.hex()}/{i}" for i in range(self.pages_per_block)]

    def lookup(self, key, req_context):
        hit = self.lookups.lookup(key, req_context)
        if hit is None:
            return LookupResult.RETRY
        return LookupResult.HIT if hit else LookupResult.MISS

    def on_new_request(self, req_context):
        return RequestOffloadingContext()

    def on_request_finished(self, req_context):
        self.lookups.cleanup(req_context.req_id)

    def on_schedule_end(self, context):
        self.lookups.flush()

    def transfer(self, job, write):
        for key, index in zip(job.keys, job.block_ids, strict=True):
            start = int(index) * self.block_bytes
            if index < 0 or start + self.block_bytes > self.raw.nbytes:
                raise ValueError("KVFabric job refers to a host slot outside the primary view")
            keys = self.page_names(key)
            for offset in range(0, len(keys), 64):
                batch = keys[offset : offset + 64]
                begin = start + offset * self.page_bytes
                buffers = [self.raw[i : i + self.page_bytes]
                           for i in range(begin, begin + len(batch) * self.page_bytes, self.page_bytes)]
                status = self.client.put_many(batch, buffers) if write else self.client.get_into(batch, buffers)
                if not all(status):
                    raise IOError("KVFabric secondary tier transfer incomplete")

    def submit_store(self, job_metadata):
        self.jobs.enqueue_store(job_metadata.job_id, 1, [partial(self.transfer, job_metadata, True)])

    def submit_load(self, job_metadata):
        self.jobs.enqueue_load(job_metadata.job_id, 1, [partial(self.transfer, job_metadata, False)])

    def get_finished_jobs(self):
        return [JobResult(job_id, success) for job_id, success in self.jobs.get_finished()]

    def drain_jobs(self):
        self.jobs.wait_idle()

    def shutdown(self):
        self.lookups.shutdown()
        self.drain_jobs()
        self.jobs.shutdown()
        self.raw.release()


# This vLLM revision always requests MADV_POPULATE_WRITE for /dev/shm.
# On older kernels, use the supported prefetch hint in the region module.
with mmap.mmap(-1, mmap.PAGESIZE) as probe:
    try:
        probe.madvise(getattr(mmap, "MADV_POPULATE_WRITE", 23))
    except OSError as exc:
        if exc.errno != errno.EINVAL:
            raise
        shared_offload_region.mmap = SimpleNamespace(
            **(vars(mmap) | {"MADV_POPULATE_WRITE": mmap.MADV_WILLNEED})
        )

# OffloadingSpecFactory imports this module via spec_module_path in each process.
SecondaryTierFactory.register_tier("kvfabric", __name__, "KVFabricTier")
