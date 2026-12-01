# Qwen3.5 Prefill/Decode 分离

两个独立的 Transformers 进程各加载同一份本地 Qwen3.5 权重。P 在 GPU 0 完成文本 prefill 并给出首 token，D 在 GPU 1 从交接的状态继续 greedy decode。驱动会额外启动专用 Master 与两个有界 Storage 进程，用原生 Python 绑定传输所有状态页，父进程只转发控制消息与采样结果。目前支持 TP=1、batch=1、纯文本与 Transformers 5.3.0 的 Qwen3_5DynamicCache 布局。[实验入口](../examples/pd_handoff.py)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DKVFABRIC_BUILD_PYTHON=ON
cmake --build build -j4
/root/.venvs/kvfabric-sglang/bin/python examples/pd_handoff.py \
  --build build --model /root/models/Qwen3.5-0.8B --prompt-tokens 64 --new-tokens 8
```

## 交接协议

P 在发送第一 token 后，收集全部 full-attention 层的 K/V、全部 linear-attention 层的卷积及递归状态，序列化为 safetensors，切为 1 MiB 页。每次请求使用新的 UUID，每页有独立序号。各页写完且全部获得成功状态，P 才发出 READY，保留 GPU 缓存直至应答。READY 包含 UUID、序列长度、首 token、模型文件标识、有效字节数和 SHA-256。两个 worker 使用同一主机单调时钟计时。

D 核对请求与本机权重身份，全量回读并校验 SHA-256，按模型配置验证每层名称、形状和 dtype。仅在整套状态通过且目标卡搬运完成后，D 安装缓存、返回 ACK 并开始计算第二 token。缺页、摘要错误、模型身份不符或对端超时会中止该请求。正常和失败路径都会回收本次实验的 worker、专用缓存进程及其全部槽位。该一请求一集群的生命周期适用于复现实验，尚未提供多请求常驻 PD 调度器和跨机器控制连接。

```bash
CUDA_VISIBLE_DEVICES='' /root/.venvs/kvfabric-sglang/bin/python examples/pd_handoff.py \
  --build build --model /root/models/Qwen3.5-0.8B --prefill-device cpu --decode-device cpu \
  --prompt-tokens 8 --new-tokens 2 --check-incomplete
```

## 验证与计时口径

模型、内核预热和单进程对照均在 split 计时开始前完成。TTFT 从提交请求至 P 的首 token 就绪。首个 ITL 含缓存序列化、写入、读回、校验、恢复和 D 的一次 decode。后续 ITL 来自 D 连续解码。pack 包含 D2H 和 safetensors 序列化，put 包含页面传输和摘要，get 包含回读、拼接和校验，restore 包含反序列化、schema 校验、H2D 和同步。打印完整 token IDs 与区间数组，以同一模型同一设备的连续执行为对照。

CPU 验证使用官方 Qwen3.5-0.8B 权重，16 个输入 token、4 个输出 token。P/D 与单进程输出同为 `[264, 4098, 6297, 59666]`，48 个张量共 19,960,056 字节，分为 20 页。另一次实际双进程运行在 READY 中多声明一页，D 因缺页发出 NACK，解码未开始。[模型快照](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)

双 RTX 3090 各 24 GiB，Torch 2.9.1、Transformers 5.3.0、BF16、eager attention、Gated DeltaNet 的 Torch 实现。真实 0.8B 权重、64 入 8 出、预热后单请求，48 个张量共 20,549,880 B，分为 20 页。单进程和 P/D 都得到 `[271, 248068, 271, 248069, 271, 1206, 3418, 1204]`。

| 指标 | 连续执行 | 分离进程 |
| --- | ---: | ---: |
| TTFT（ms） | 108.64 | 112.56 |
| 首个 ITL（ms） | 27.66 | 576.51 |
| 第二至第七个 ITL 中位数（ms） | 26.43 | 27.72 |

本次 pack、put、get、restore 分别是 34.95、300.77、197.32、13.66 ms。两次模型 forward 之间经 Host 和本机 TCP 缓存中转约 20 MB，额外等待主要集中在第一到第二个 token。本次只测单请求的生成等价性和交接开销。

## 参考实现

SGLang 的 prefill 侧轮询传输状态，在成功或失败的终止分支分别释放请求资源。decode 侧校验 bootstrap room，在身份匹配且元数据就绪时提交请求。这里借鉴请求身份和完成时序，控制消息使用同机 Pipe。Qwen3.5 实际保存的四类状态来自 Transformers 5.3.0 的模型实现，读回后恢复对应 cache slot。SGLang 和 Transformers 源码均为 Apache-2.0，本实验独立实现。[SGLang prefill](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/disaggregation/prefill.py#L597-L645) · [SGLang decode](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/disaggregation/decode.py#L963-L1005) · [Qwen3.5 cache](https://github.com/huggingface/transformers/blob/aad13b87ed59f2afcfaebc985f403301887a35fc/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L69-L156)
