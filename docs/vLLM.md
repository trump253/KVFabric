# vLLM Secondary Tier

此分支通过本机 vLLM 的 `OffloadingConnector → TieringOffloadingSpec → SecondaryTierManager` 接入 KVFabric。Scheduler 负责 CPU 槽位的 pin 和释放，Adapter 向两个 C++ Storage Server 所在的集群提交批量读写。真实源码基准为 vLLM `568afb3a13806beb53bb2e6bd518269357b237c0`。[vLLM tier 接口](https://github.com/vllm-project/vllm/blob/568afb3a13806beb53bb2e6bd518269357b237c0/vllm/v1/kv_offload/tiering/base.py) · [适配器](../python/kvfabric_vllm.py)

一次写入从 Scheduler 的 `submit_store` 排到工作线程；每个 CPU 块按相同字节长度切成可直接导出的 memoryview，整个 job 的数据传输结束后才返回完成状态。读取同理，遇到部分命中时整个加载 job 失败，由 vLLM 的 `complete_write(..., success=False)` 释放目的槽位。前缀探测复用 vLLM 的 AsyncLookupManager，首次返回 RETRY，同一块的全部分页命中才返回 HIT。框架为每个 cache group 生成独立的原始块标识，远端 key 还纳入版本、部署方提供的模型修订命名空间、FileMapper 布局配置、rank、行宽和页长。[vLLM 调度完成处理](https://github.com/vllm-project/vllm/blob/568afb3a13806beb53bb2e6bd518269357b237c0/vllm/v1/kv_offload/tiering/manager.py#L244-L276)

本机的 vLLM 安装在系统 Python 3.12 中。以下命令从仓库根目录显式调用 `/usr/bin/python3`，即使终端已激活 SGLang 的 `.venv` 也能运行。CPU smoke 会拉起一个 Master 和两个 Storage Server。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DKVFABRIC_BUILD_PYTHON=ON
cmake --build build
export PYTHONPATH="$PWD/python:$PWD/build/python${PYTHONPATH:+:$PYTHONPATH}"
/usr/bin/python3 tests/vllm_tier_smoke.py "$PWD/build"
```

生产启动参数由 `kv_connector_extra_config` 指定，所有实例需使用一致的 `PYTHONHASHSEED`、模型文件与格式配置。存储节点的页长应等于 `page_bytes`，且该值能整除 vLLM 分配的 CPU 行宽。检测到 Linux 5.4 对 `MADV_POPULATE_WRITE` 返回 EINVAL 时，Adapter 仅在当前进程的 vLLM 共享内存分配模块使用 `MADV_WILLNEED`；共享内存文件、地址映射与数据布局继续由 vLLM 管理。

```json
{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "spec_name": "KVFabricOffloadingSpec",
    "spec_module_path": "kvfabric_vllm",
    "cpu_bytes_to_use": 268435456,
    "secondary_tiers": [{
      "type": "kvfabric", "master_endpoint": "127.0.0.1:7401",
      "namespace": "model-revision-and-layout-v1", "page_bytes": 4096
    }]
  }
}
```

CPU 实测使用两个独立的 vLLM SharedOffloadRegion，以相同哈希、不同 group ID 写入两行随机数据。另一个实例查询均经历 RETRY→HIT，两行分别恢复到新的槽位，全部 16,384 字节与原数据一致。这项用例覆盖外部存储通路。GPU 验证入口加上本地模型路径，依次拉起两个全新 engine，要求第二次的 cached token 数量大于零且两次输出的 token IDs 一致。[复现入口](../tests/vllm_tier_smoke.py)

- 主 CPU 槽在 job 完成前由谁保证有效？
- 一个混合模型的两个组有相同前缀哈希时如何区分数据？
- 远端存在查询与真实读取之间发生淘汰时，哪一步拒绝发布不完整槽？

### Qwen3.5-0.8B 跨进程 GPU 运行

```sh
CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0 /usr/bin/python3 tests/vllm_tier_smoke.py \
  "$PWD/build" /opt/data/private/models/Qwen3.5-0.8B
```

2026-12-02，单 RTX 3090，TP=1、FP16、eager、输入 1,793 token、贪心生成 8 token。两个 vLLM Engine 顺序启动，每次创建新的 GPU cache 和 CPU mmap，外部集群保留。首个 Engine 记录 0 个 cached tokens，第二个记录 1,632 个，对应 3 个 544-token 对齐块。两次输出 ID 均为 `[271, 760, 2614, 369, 264, 1103, 314, 279]`。

### Qwen3.5-9B 跨进程 GPU 运行

```sh
CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0 VLLM_SMOKE_MEMORY=0.94 \
  /usr/bin/python3 tests/vllm_tier_smoke.py "$PWD/build" /opt/data/private/models/Qwen3.5-9B
```

2026-12-02，同一张 RTX 3090 顺序加载官方 9B 权重。两个全新的 Engine 各自创建 GPU cache 和 256 MiB 的 CPU mmap，共用一个 Master 与两个 Storage Server。TP=1、FP16、纯文本、eager，输入 1,793 token，贪心生成 8 token。首个 Engine 记录 0 个 cached tokens，第二个记录 1,584 个（3 × 528）。输出 ID 均为 `[86, 271, 760, 1414, 488, 3766, 7701, 310]`。首次 Engine 退出时 vLLM 进程管理器报告强制回收一个剩余进程，Python resource tracker 报告回收信号量；两个共享 KV 文件均由 vLLM 删除，实验完成后 GPU0 占用为 0 MiB。
