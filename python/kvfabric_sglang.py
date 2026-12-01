"""KVFabric backend for SGLang 0.5.10 hybrid HiCache, TP=PP=1."""

import hashlib
import json
import logging

import torch
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage, PoolHitPolicy, PoolName, PoolTransfer, PoolTransferResult,
)

from kvfabric_native import ClusterClient


logger = logging.getLogger(__name__)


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

    def _chunks(self, name, keys):
        count = (self.sizes[name] + self.block_bytes - 1) // self.block_bytes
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

    def batch_exists_v2(self, keys, pool_transfers=None, extra_info=None):
        # SGLang 0.5.10 loads the trailing GDN state before fetching KV in
        # groups of 128. Return at most one group so v1 can publish all KV in
        # one increment, at the precise boundary to which that state belongs.
        keys = keys[:128]
        boundary = self.batch_exists(keys)
        counts = {PoolName.KV: boundary}
        for transfer in pool_transfers or []:
            found = self._request(transfer.name, keys[:boundary])
            if transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                # A GDN checkpoint belongs to the last usable prompt page.
                tail = max(1, len(transfer.keys or []))
                while boundary and not all(found[max(0, boundary - tail):boundary]):
                    boundary -= 1
            else:
                boundary = next((i for i, present in enumerate(found) if not present), boundary)
            counts[transfer.name] = boundary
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
