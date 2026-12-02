"""Regression for eviction between hybrid prefix lookup and payload transfer."""
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from kvfabric_sglang import KVFabricStorage, PrefixCost
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController, PrefetchOperation,
)


def main():
    # Native storage is the only injected fault: lookup sees all pages, then
    # the middle KV page disappears. Use the installed controller's real code.
    backend = KVFabricStorage.__new__(KVFabricStorage)
    backend.cost = None
    backend.block_bytes = 4
    backend.sizes = {PoolName.KV: 4, PoolName.MAMBA: 4}
    backend.namespaces = {PoolName.KV: "kv", PoolName.MAMBA: "gdn"}
    backend.client = Mock()
    backend.client.exists_many.side_effect = lambda keys: [True] * len(keys)
    missing = set()

    def get_into(keys, buffers):
        for key, buf in zip(keys, buffers, strict=True):
            if key not in missing:
                buf[:] = b"abcd"
        return [key not in missing for key in keys]

    backend.client.get_into.side_effect = get_into
    applied = {PoolName.KV: [], PoolName.MAMBA: []}
    backend.registered_pools = {
        name: SimpleNamespace(
            page_size=1, get_dummy_flat_data_page=lambda: torch.zeros(4, dtype=torch.uint8),
            set_from_flat_data_page=lambda i, page, kind=name: applied[kind].append(i),
        ) for name in applied
    }
    hashes = ["first", "middle", "last"]
    transfer = PoolTransfer(PoolName.MAMBA, host_indices=torch.tensor([0]),
                            keys=["last"], hit_policy=PoolHitPolicy.TRAILING_PAGES)
    assert backend.batch_exists_v2(hashes, [transfer]).kv_hit_pages == 3
    assert backend.batch_exists_v2(["x"] * 140, [transfer]).kv_hit_pages == 128
    # Only the second KV page has a checkpoint: score two pages, even if all
    # three KV pages are present. One early GDN miss still permits the later hit.
    backend.client.exists_many.side_effect = lambda keys: [
        not key.startswith("gdn/") or key == "gdn/middle/0" for key in keys
    ]
    backend.cost = PrefixCost(dict(prefill_ms_per_token=1, load_mib_per_second=1000,
                                   load_fixed_ms=2.5, admit_checkpoints=True))
    assert backend.batch_exists_v2(hashes, [transfer]).kv_hit_pages == 0
    assert not backend.cost.skip_checkpoint("last")
    backend.batch_exists_v2(["first"], [transfer])
    assert backend.batch_set_v2([PoolTransfer(PoolName.MAMBA, keys=["first"])]) == {PoolName.MAMBA: [False]}
    backend.cost.fixed_ms = 1
    assert backend.batch_exists_v2(hashes, [transfer]).kv_hit_pages == 2
    backend.cost = None
    backend.client.exists_many.side_effect = lambda keys: [True] * len(keys)
    missing.add("kv/middle/0")
    op = PrefetchOperation("read", torch.arange(3), [1, 2, 3], pool_transfers=[transfer])
    op.hash_value = hashes
    controller = HybridCacheController.__new__(HybridCacheController)
    controller.page_size = 1
    controller.storage_batch_size = 128
    controller.storage_backend = backend
    controller.page_get_func = controller._page_get_zero_copy
    controller._page_transfer(op)
    assert applied[PoolName.MAMBA] == [0] and applied[PoolName.KV] == []
    assert op.is_terminated() and op.completed_tokens == 0
    print("GDN fetched, middle KV evicted: 0 KV slots published, 0 tokens eligible")


if __name__ == "__main__":
    main()
