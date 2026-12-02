"""KVFabric backend for SGLang 0.5.10 hybrid HiCache, TP=PP=1."""

import hashlib
import json
import logging
import math
from collections import OrderedDict
from threading import Lock

import torch
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage, PoolHitPolicy, PoolName, PoolTransfer, PoolTransferResult,
)

from kvfabric_native import ClusterClient


logger = logging.getLogger(__name__)


class PrefixCost:
    """Deployment-specific estimates for the incremental prefix beyond L1/L2."""

    def __init__(self, config):
        self.prefill_ms = float(config["prefill_ms_per_token"])
        self.bandwidth = float(config["load_mib_per_second"])
        self.fixed_ms = float(config["load_fixed_ms"])
        self.margin_ms = float(config.get("margin_ms", 0))
        values = (self.prefill_ms, self.bandwidth, self.fixed_ms, self.margin_ms)
        if (not all(math.isfinite(v) for v in values) or min(values) < 0
                or min(self.prefill_ms, self.bandwidth) == 0):
            raise ValueError("invalid prefill or transfer cost calibration")
        self.admit_checkpoints = config.get("admit_checkpoints", False)
        if not isinstance(self.admit_checkpoints, bool):
            raise ValueError("admit_checkpoints must be boolean")
        # Lookup and write-through run on different SGLang threads.
        self.skipped = OrderedDict()
        self.lock = Lock()

    def estimate(self, tokens, nbytes):
        return tokens * self.prefill_ms, self.fixed_ms + nbytes / 2**20 * 1000 / self.bandwidth

    def remember(self, key, saved, load):
        with self.lock:
            self.skipped.pop(key, None)
            if saved <= load + self.margin_ms:
                self.skipped[key] = None
                if len(self.skipped) > 1024:
                    self.skipped.popitem(last=False)

    def skip_checkpoint(self, key):
        with self.lock:
            return key in self.skipped


class KVFabricStorage(HiCacheStorage):
    def __init__(self, storage_config, _factory_options=None):
        extra = storage_config.extra_config
        if (storage_config.tp_size, storage_config.pp_size) != (1, 1):
            raise ValueError("KVFabric HiCache requires TP=PP=1")
        if not extra.get("interface_v1"):
            raise ValueError("Set interface_v1=true for whole-batch hybrid publication")
        self.client = ClusterClient(extra["master_endpoint"])
        self.model = storage_config.model_name
        self.revision = extra["model_revision"]
        self.block_bytes = int(extra["block_bytes"])
        if not self.revision or not 0 < self.block_bytes < 16 * 1024**2 - 1024:
            raise ValueError("provide a checkpoint revision and a valid storage block size")
        self.namespaces = {}
        self.sizes = {}
        self.cost = PrefixCost(extra["cost_model"]) if "cost_model" in extra else None

    def register_mem_pool_host(self, pool):
        super().register_mem_pool_host(pool)
        anchor = getattr(pool, "anchor_entry", None)
        self.register_mem_host_pool_v2(anchor.host_pool if anchor else pool, PoolName.KV)

    def register_mem_host_pool_v2(self, pool, name):
        super().register_mem_host_pool_v2(pool, name)
        if name == PoolName.KV:
            geometry = [str(pool.dtype), pool.layer_num, pool.head_num, pool.head_dim]
        elif name == PoolName.MAMBA:
            geometry = [pool.num_mamba_layers, str(pool.temporal_dtype), str(pool.conv_dtype),
                        list(pool.temporal_state_shape), [list(s) for s in pool.conv_state_shapes]]
        else:
            raise ValueError(f"unsupported HiCache pool: {name}")
        record = ["kvfabric-sglang-0.5.10-v1", self.model, self.revision, "tp1-pp1", name,
                  pool.layout, pool.page_size, geometry, self.block_bytes]
        self.namespaces[name] = hashlib.sha256(json.dumps(record).encode()).hexdigest()
        self.sizes[name] = pool.page_size * pool.get_size_per_token()

    def _blocks_per_page(self, name):
        return (self.sizes[name] + self.block_bytes - 1) // self.block_bytes

    def _chunks(self, name, keys):
        count = self._blocks_per_page(name)
        prefix = self.namespaces[name]
        return [f"{prefix}/{key}/{i}" for key in keys for i in range(count)], count

    def _request(self, name, keys, pages=None, write=False):
        chunk_keys, count = self._chunks(name, keys)
        buffers = []
        tails = []
        if pages is not None:
            if len(pages) != len(keys):
                raise ValueError("one host page per key is required")
            for page in pages:
                if page.device.type != "cpu" or not page.is_contiguous() or page.nbytes != self.sizes[name]:
                    raise ValueError(f"unexpected host page shape, size or device for {name}")
                view = memoryview(page.detach().view(torch.uint8).reshape(-1).numpy())
                for start in range(0, len(view), self.block_bytes):
                    chunk = view[start:start + self.block_bytes]
                    if len(chunk) == self.block_bytes:
                        buffers.append(chunk)
                    else:
                        # Storage slots have a fixed size. Only the final short slice needs padding.
                        padded = bytearray(self.block_bytes)
                        if write:
                            padded[:len(chunk)] = chunk
                        else:
                            tails.append((len(buffers), chunk, padded))
                        buffers.append(padded)
        try:
            if pages is None:
                status = self.client.exists_many(chunk_keys)
            elif write:
                status = self.client.put_many(chunk_keys, buffers)
            else:
                status = self.client.get_into(chunk_keys, buffers)
        except (RuntimeError, OSError) as exc:
            logger.warning("KVFabric %s operation failed: %s", name, exc)
            return [False] * len(keys)
        if len(status) != len(chunk_keys):
            raise RuntimeError("invalid native result count")
        for index, chunk, padded in tails:
            if status[index]:
                chunk[:] = memoryview(padded)[:len(chunk)]
        return [all(status[i:i + count]) for i in range(0, len(status), count)]

    def batch_exists(self, keys, extra_info=None):
        found = self._request(PoolName.KV, keys)
        return next((i for i, present in enumerate(found) if not present), len(found))

    def exists(self, key):
        return self.batch_exists([key]) == 1

    def _prefix_cost(self, pages, transfers):
        blocks = pages * self._blocks_per_page(PoolName.KV)
        for transfer in transfers:
            count = (min(pages, max(1, len(transfer.keys or [])))
                     if transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES else pages)
            blocks += count * self._blocks_per_page(transfer.name)
        nbytes = blocks * self.block_bytes
        tokens = pages * self.registered_pools[PoolName.KV].page_size
        saved, load = self.cost.estimate(tokens, nbytes)
        return tokens, nbytes, saved, load

    def batch_exists_v2(self, keys, pool_transfers=None, extra_info=None):
        # SGLang 0.5.10 loads the trailing GDN state before fetching KV in
        # groups of 128. Return at most one group so v1 can publish all KV in
        # one increment, at the precise boundary to which that state belongs.
        transfers = pool_transfers or []
        if (self.cost and self.cost.admit_checkpoints and 0 < len(keys) <= 128
                and any(t.name == PoolName.MAMBA for t in transfers)):
            _, _, saved, load = self._prefix_cost(len(keys), transfers)
            self.cost.remember(keys[-1], saved, load)
        keys = keys[:128]
        boundary = self.batch_exists(keys)
        for transfer in transfers:
            found = self._request(transfer.name, keys[:boundary])
            if transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                # A GDN checkpoint belongs to the last usable prompt page.
                tail = max(1, len(transfer.keys or []))
                while boundary and not all(found[max(0, boundary - tail):boundary]):
                    boundary -= 1
            else:
                boundary = next((i for i, present in enumerate(found) if not present), boundary)
        if self.cost and boundary:
            tokens, size, saved, load = self._prefix_cost(boundary, transfers)
            read = saved > load + self.cost.margin_ms
            logger.info("KVFabric cost tokens=%d bytes=%d saved_ms=%.2f load_ms=%.2f read=%s",
                        tokens, size, saved, load, read)
            if not read:
                boundary = 0
        counts = {t.name: boundary for t in transfers}
        counts[PoolName.KV] = boundary
        return PoolTransferResult(boundary, counts)

    def batch_get(self, keys, target_locations=None, target_sizes=None):
        pool = self.registered_pools[PoolName.KV]
        targets = target_locations if target_locations is not None else [
            pool.get_dummy_flat_data_page() for _ in keys
        ]
        found = self._request(PoolName.KV, keys, targets)
        return [page if hit else None for page, hit in zip(targets, found, strict=True)]

    def get(self, key, target_location=None, target_sizes=None):
        return self.batch_get([key], [target_location] if target_location is not None else None)[0]

    def batch_set(self, keys, values=None, target_locations=None, target_sizes=None):
        if values is None:
            raise ValueError("missing source pages")
        return all(self._request(PoolName.KV, keys, values, write=True))

    def set(self, key, value=None, target_location=None, target_sizes=None):
        return self.batch_set([key], [value])

    def _transfer_pools(self, transfers, write):
        results = {}
        for transfer in transfers:
            pool = self.registered_pools[transfer.name]
            keys = transfer.keys or []
            if (write and self.cost and self.cost.admit_checkpoints and transfer.name == PoolName.MAMBA
                    and len(keys) == 1 and self.cost.skip_checkpoint(keys[0])):
                logger.info("KVFabric declined GDN checkpoint %s", keys[0])
                results[transfer.name] = [False]
                continue
            indices = transfer.host_indices
            if indices is None or indices.numel() != len(keys) * pool.page_size:
                results[transfer.name] = [False] * len(keys)
                continue
            offsets = indices[::pool.page_size].tolist()
            pages = ([pool.get_data_page(i) for i in offsets] if write else
                     [pool.get_dummy_flat_data_page() for _ in offsets])
            complete = self._request(transfer.name, keys, pages, write)
            if not write and transfer.name == PoolName.KV and not all(complete):
                complete = [False] * len(keys)
            if not write:
                for index, page, ok in zip(offsets, pages, complete, strict=True):
                    if ok:
                        pool.set_from_flat_data_page(index, page)
            results[transfer.name] = complete
            logger.debug("KVFabric %s %s completed %d of %d pages",
                         "put" if write else "get", transfer.name, sum(complete), len(keys))
        return results

    def batch_get_v1(self, keys, host_indices, extra_info=None):
        transfer = PoolTransfer(PoolName.KV, host_indices=host_indices, keys=keys)
        return self._transfer_pools([transfer], False)[PoolName.KV]

    def batch_set_v1(self, keys, host_indices, extra_info=None):
        transfer = PoolTransfer(PoolName.KV, host_indices=host_indices, keys=keys)
        return self._transfer_pools([transfer], True)[PoolName.KV]

    def batch_get_v2(self, transfers, extra_info=None):
        return self._transfer_pools(transfers, False)

    def batch_set_v2(self, transfers, extra_info=None):
        return self._transfer_pools(transfers, True)
