# Qwen3.5 Prefill/Decode 分离

两个独立的 Transformers 进程各加载同一份本地 Qwen3.5 权重。P 在 GPU 0 完成文本 prefill 并给出首 token，D 在 GPU 1 从交接的状态继续 greedy decode。驱动默认启动一个 Master 和两个 Storage 进程，也可通过 `--master` 连接常驻集群。两个模型进程各加载、预热一次，依次交接 `--requests` 指定数量的独立请求。状态页走原生 Python 绑定与 TCP，父进程通过 Pipe 转发控制消息与采样结果。目前支持 TP=1、batch=1、纯文本与 Transformers 5.3.0 的 Qwen3_5DynamicCache 布局。[实验入口](../examples/pd_handoff.py)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DKVFABRIC_BUILD_PYTHON=ON
cmake --build build -j4
.venv/bin/python examples/pd_handoff.py \
  --build build --model /opt/data/private/models/Qwen3.5-0.8B --prompt-tokens 64 --new-tokens 8
```

直接 TCP、同机 SHM 和对应的端到端实测见 [M10](M10.md)。

## 交接协议

P 在发送第一 token 后，收集全部 full-attention 层的 K/V、全部 linear-attention 层的卷积及递归状态，序列化为 safetensors，切为 1 MiB 页。每次请求使用新的 UUID，每页有独立序号。各页写完且全部获得成功状态，P 才发出 READY，保留 GPU 缓存直至应答。READY 包含 UUID、序列长度、首 token、模型文件标识、有效字节数和 SHA-256。两个 worker 使用同一主机单调时钟计时。

D 核对请求与本机权重身份，全量回读并校验 SHA-256，按模型配置验证每层名称、形状和 dtype。仅在整套状态通过且目标卡搬运完成后，D 安装缓存、返回 ACK 并开始计算第二 token。D 发现缺页、摘要错误或权重身份不符时，拒绝该请求。P 收到对应 UUID 的 ACK 或 NACK 后释放本次请求的本地状态。模型进程处理完指定的请求后退出，驱动仅停止自己启动的集群。外部集群中的请求页可由节点按 LRU 淘汰，单次交接需要有足够槽位在 D 取完前容纳所有页。控制连接目前限于同机，按请求串行执行。

```bash
# 常驻集群示例，在独立终端分别启动三个服务，保留它们供后续请求复用。
build/kvfabric_master 127.0.0.1:50051
build/kvfabric_server 127.0.0.1 0 1048576 12 --master 127.0.0.1:50051 --node pd-a
build/kvfabric_server 127.0.0.1 0 1048576 12 --master 127.0.0.1:50051 --node pd-b

CUDA_VISIBLE_DEVICES='' .venv/bin/python examples/pd_handoff.py \
  --build build --model /opt/data/private/models/Qwen3.5-0.8B --prefill-device cpu --decode-device cpu \
  --master 127.0.0.1:50051 --prompt-tokens 16 --new-tokens 4 --requests 2
```

默认两段输入分别询问分布式缓存与质数。可重复传入 `--prompt` 更换输入，程序会将各输入重复或截到指定的 token 数。向上面的命令追加 `--check-incomplete`，第一条请求的 READY 会多声明一页。D 报告缺页并发出 NACK，随后同一对 worker 处理第二条请求。

## 验证与计时口径

模型、内核预热和单进程对照均在 split 计时开始前完成。TTFT 从提交请求至 P 的首 token 就绪。首个 ITL 含缓存序列化、写入、读回、校验、恢复和 D 的一次 decode。后续 ITL 来自 D 连续解码。pack 包含 D2H 和 safetensors 序列化，put 包含页面传输和摘要，get 包含回读、拼接和校验，restore 包含反序列化、schema 校验、H2D 和同步。打印完整 token IDs 与区间数组，以同一模型同一设备的连续执行为对照。

CPU 验证使用官方 Qwen3.5-0.8B 权重，16 个输入 token、4 个输出 token。常驻 Master 与两个各 12 槽的节点合计可存 24 页。一对 worker 连续处理两段不同输入，每条有独立 UUID、48 个张量、19,960,056 B，均占 20 页。输出分别为 `[264, 4098, 6297, 59666]` 和 `[4947, 303, 7459, 1906]`，与各自单进程基线一致。在同一集群再跑缺页注入，第一条收到 NACK，第二条仍给出正确结果。两次 worker 退出后，探针均确认原有三个服务进程存活，并通过原生 SDK 另写入、读回和逐字节核对一个 1 MiB 对象。[模型快照](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)

双 RTX 3090 各 24 GiB，Torch 2.9.1、Transformers 5.3.0、BF16、eager attention、Gated DeltaNet 的 Torch 实现。真实 0.8B 权重、64 入 8 出、预热后单请求，48 个张量共 20,549,880 B，分为 20 页。单进程和 P/D 都得到 `[271, 248068, 271, 248069, 271, 1206, 3418, 1204]`。

| 指标 | 连续执行 | 分离进程 |
| --- | ---: | ---: |
| TTFT（ms） | 108.64 | 112.56 |
| 首个 ITL（ms） | 27.66 | 576.51 |
| 第二至第七个 ITL 中位数（ms） | 26.43 | 27.72 |

本次 pack、put、get、restore 分别是 34.95、300.77、197.32、13.66 ms。两次模型 forward 之间经 Host 和本机 TCP 缓存中转约 20 MB，额外等待主要集中在第一到第二个 token。

### Qwen3.5-9B 双卡连续请求

```bash
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python examples/pd_handoff.py \
  --build build --model /opt/data/private/models/Qwen3.5-9B --prompt-tokens 64 --new-tokens 8 --requests 2
```

双 RTX 3090，BF16、eager attention、同机 TCP。两条请求使用同一对 worker 与默认专用集群，每条的 64 个张量共 54,007,480 B，占 52 页。每条 split 输出的 8 个 token ID 均与单进程贪心基线一致。[模型快照](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)

| 输入 | 输出 token IDs | 连续 / 分离 TTFT（ms） | 连续 / 分离首个 ITL（ms） | pack / put / get / restore（ms） |
| --- | --- | ---: | ---: | --- |
| 分布式缓存 | `220, 79091, 1204, 264, 4098, 6297, 59666, 10836` | 179.86 / 160.08 | 38.69 / 618.37 | 90.12 / 223.96 / 225.14 / 37.83 |
| 质数 | `13, 220, 1697, 279, 1118, 5600, 9944, 4947` | 186.24 / 186.21 | 39.99 / 494.92 | 87.44 / 163.30 / 162.85 / 38.62 |

这两条请求用于验证状态交接和估算其开销。第二个 token 均承担约 54 MB 状态的主机序列化和来回 TCP 传输，第 3–8 个 token 的分离 ITL 分布在 37.85–41.02 ms。

## 参考实现

SGLang 的 prefill 侧轮询传输状态，在成功或失败的终止分支分别释放请求资源。decode 侧校验 bootstrap room，在身份匹配且元数据就绪时提交请求。这里借鉴请求身份和完成时序，控制消息使用同机 Pipe。Qwen3.5 实际保存的四类状态来自 Transformers 5.3.0 的模型实现，读回后恢复对应 cache slot。SGLang 和 Transformers 源码均为 Apache-2.0，本实验独立实现。[SGLang prefill](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/disaggregation/prefill.py#L597-L645) · [SGLang decode](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/disaggregation/decode.py#L963-L1005) · [Qwen3.5 cache](https://github.com/huggingface/transformers/blob/aad13b87ed59f2afcfaebc985f403301887a35fc/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L69-L156)
