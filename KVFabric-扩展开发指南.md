# KVFabric 扩展开发指南 — M7～M10

版本 v1.0 / 2026-12-02

本文件承接仓库现有《KVFabric 开发指南》、README 与各阶段源码导读。M0～M6 已形成缓存中间件主线，本轮在原有实现基础上完成跨机验证、高并发优化、成本感知缓存调度和高性能传输。开发依据以 Git 同步后的实际版本、代码及实验结果为准。

## 1. 扩展定位与目标

KVFabric 是同时面向传统 C++ 系统开发和 AI Infra 的学习型高性能分布式 KV Cache 存储与传输项目。本轮的重心是提高现有模块的实现深度、性能和可扩展性，形成类似 nano-vLLM 的完整、紧凑、可读、可维护的工程。

| 阶段 | 核心内容 | 预估投入 |
|---|---|---:|
| M7 | qwen38-vllm 与 moss-qwen 双机器真实跨机部署、性能基线与瓶颈定位 | 2～4 天 |
| M8 | 高并发 C++ 服务端优化、多线程 Reactor、分片缓存、连接池及背压 | 5～8 天 |
| M9 | 成本感知 KV Cache 调度、预取决策、准入与驱逐策略 | 4～7 天 |
| M10 | 轻量级多后端 Transfer Engine、Shared Memory 与 PD 直接传输优化 | 7～12 天 |

以上时间为预估，依据实测瓶颈、硬件资源和个人学习进度调整。io_uring SSD 优化和 Desktop/Laptop 容器化多节点部署属于后续扩展。

### 1.1 开发协作

- Agent 主导源码调研与提炼、工程设计、开发、构建、调试、必要验证和性能优化；用户主导路线、理解、消化、审查设计与关键实现，在 Agent 指导下进一步优化并准备面试。
- 每个里程碑结束时提供可复现命令、实际使用的源码路径、核心调用链、并发或资源生命周期、优化前后结果和 3～5 个与当前实现紧密相关的学习问题。持续更新 README 或现有阶段文档，保持材料集中。
- 优先从成熟参考项目中阅读真实实现、接口、调用顺序和关键不变量。提炼最贴近本项目需求的设计，遵守源码许可证，记录参考 commit 和已有代码的复用与改进。
- 常规实现与可恢复的调试由 Agent 自主推进。涉及总体架构、关键语义、硬件环境、运行服务或开发范围的实质变更，应及时和用户沟通。
- 简历使用经过验证且能够解释的个人项目成果，性能数字注明硬件、负载、测量范围和对照版本。

### 1.2 已有学习基础

| 项目或经历 | 本轮可直接复用的基础 |
|---|---|
| KVFabric M0～M6 | C++20 Coroutine、Boost.Asio、gRPC/Protobuf、固定块池、RAII、LRU、Master 目录、两阶段提交、节点心跳、TCP Batch、SGLang HiCache |
| KVFabric 已完成的扩展 | 热点双副本与轮转读取、vLLM Secondary Tier、Transformers PD Handoff |
| CUDALM-Core | C++17/CUDA 推理引擎、Paged KV、BlockManager、Attention、Continuous Batching、性能分析 |
| NibbleLinear | W4A16、GEMV/GEMM、CUDA 内存访问优化、PyTorch Extension、性能验证 |
| llfcchat | C++ 网络服务端、Asio 会话、异步回调、线程及 RPC 的已有学习基础 |
| AI 编译器方向（并行） | PyTorch 计算图与编译优化、Triton/MLIR 为后续学习方向 |

针对实际代码补充多核并发、线程安全、网络测量、缓存策略、跨进程共享内存、GPU/Host 数据生命周期等知识。回顾已有 CUDA、C++ 与推理知识时直接结合当前模块。

## 2. 当前代码与性能基线

主仓库为 https://github.com/trump253/KVFabric.git 。2026-12-02 已核对 GitHub main 提交 ba1a830b1e801fc96d862c8d43260ed9701e5be7，此提交主要调整工作区 Python 环境和模型目录说明。之前的核心验收版本 6bebde55098c823021f57756251c655c218ff39b 已独立重新构建成功，CTest 的 storage、transport、cluster 全部通过，另有 SGLang 部分命中回归与 vLLM CPU 集成通过。开展 M7 时重新同步主仓库并记录实际基线。

| 现有模块 | 关键源码 | 现有实现 |
|---|---|---|
| 内存池与缓存 | src/memory/block_pool.cpp、src/storage/cache_manager.cpp | 固定槽位、空闲栈、读句柄保活、全局缓存锁、DRAM/冷层 LRU |
| 数据平面 | src/server/storage_server.cpp、src/client/tcp_client.cpp、src/transport/protocol.cpp | Asio Coroutine、持久 TCP 连接、批量帧、Request ID、超时、TCP_NODELAY |
| 集群 SDK | src/client/cluster_client.cpp | Master 查找、按节点分组、多节点并发、顺序聚合、失败回退 |
| 控制平面 | src/master/master.cpp、src/server/node_control.cpp、proto/directory.proto | gRPC、节点注册、租约、容量感知放置、对象预留/发布、热点副本 |
| 冷数据层 | src/storage/cold_store.cpp | 固定槽位文件、pread/pwrite、工作线程、降级/提升 |
| 推理适配 | python/bindings.cpp、python/kvfabric_sglang.py、python/kvfabric_vllm.py | Host Buffer、GIL 释放、分片与缓存复用 |
| PD 原型 | examples/pd_handoff.py | Qwen3.5 混合缓存序列化、L3 中转、READY/ACK、独立 P/D 进程 |
| 验证与实验 | tests/、benchmarks/transfer_bench.cpp、benchmarks/sglang_smoke.py | 现有核心验证、回环传输与真实模型实验 |

现有实验为后续优化提供了明确的问题。

- M6 已通过接收缓冲复用、减少中间数据复制，在 4×2 MiB 的特定单机回环读取实验将有效吞吐从 0.718 提升至 2.265 GiB/s，客户端单位数据量 CPU 开销约降低 75%。
- 双端 TCP_NODELAY 已显著改善特定批量回环读取的 P99。后续应保留该实现。
- SGLang 0.5.10 双 3090、同机 TCP、并发 1 的 Qwen3.5-9B 随机前缀实验中，512 tokens 的 L3 TTFT 高于重算，而 8192 tokens 的 L3 TTFT 低于重算。
- PD 原型的 Qwen3.5-0.8B 交接实验包含约 20 MB 缓存，主要等待集中在首 token 到第二 token 之间的序列化、PUT、GET 和恢复路径。
- 当前这些性能数据来自各自固定版本和特定条件。以 M7 新建立的统一基线为后续对照，按原始口径理解历史数据。

参考现有 [README](https://github.com/trump253/KVFabric/blob/ba1a830b1e801fc96d862c8d43260ed9701e5be7/README.md)、[M3](https://github.com/trump253/KVFabric/blob/ba1a830b1e801fc96d862c8d43260ed9701e5be7/docs/M3.md)、[M4](https://github.com/trump253/KVFabric/blob/ba1a830b1e801fc96d862c8d43260ed9701e5be7/docs/M4.md)、[M6 性能记录](https://github.com/trump253/KVFabric/blob/ba1a830b1e801fc96d862c8d43260ed9701e5be7/docs/performance.md) 和 [PD Handoff](https://github.com/trump253/KVFabric/blob/ba1a830b1e801fc96d862c8d43260ed9701e5be7/docs/pd-handoff.md)。

## 3. M7 — qwen38-vllm 与 moss-qwen 双机器真实跨机部署与性能基线

### 3.1 部署架构

主开发环境继续使用 qwen38-vllm（2×RTX 3090）。moss-qwen（2×RTX 2080 Ti）是第二台物理机器的完整 SSH 别名，直接使用 ssh moss-qwen 进入该环境，部署独立的 Storage Server。

~~~mermaid
flowchart TB
    subgraph Q["qwen38-vllm · 2×RTX 3090"]
        M["Master"]
        C["C++ Benchmark / ClusterClient"]
        A["SGLang Worker A · GPU 0"]
        B["SGLang Worker B · GPU 1"]
        S1["Storage Server 1 · DRAM"]
        C & A & B <-->|"gRPC"| M
        C & A & B <-->|"TCP"| S1
        S1 <-->|"心跳与元数据"| M
    end
    subgraph R["moss-qwen · 2×RTX 2080 Ti"]
        S2["Storage Server 2 · DRAM"]
    end
    S2 <-->|"跨机 gRPC 控制"| M
    C & A & B <-->|"跨机 TCP 数据"| S2
    S1 <-->|"可选热点副本复制"| S2
~~~

| 设备 | M7 部署任务 |
|---|---|
| qwen38-vllm | Master、Storage Server 1、C++ Benchmark 客户端、现有 SGLang TP=1 Worker，可使用两张 GPU |
| moss-qwen | 独立 Storage Server 2、辅助网络测量和必要的客户端验证，使用 CPU/RAM |
| Desktop / Laptop | 保留为后续扩展设备，待建立可达网络及 Docker 部署支持时接入 |

两台服务器优先直接在现有 Linux 环境编译运行，复用 Git 与原有 CMake 工程。若 moss-qwen 的编译依赖或环境限制影响部署，依据实际条件采用兼容的独立工具链或轻量 CPU 容器。M7 的正式性能记录以真实 qwen38-vllm 与 moss-qwen 数据链路为主。

### 3.2 启动检查与部署任务

1. 在 qwen38-vllm 核对仓库路径、Git 状态、当前版本和已有部署。通过 ssh moss-qwen 连接双 2080 Ti 服务器，确认两台实际环境，核对 CPU、内存、操作系统、编译依赖、可持久化目录与网络接口。
2. 确认 moss-qwen 能调用 qwen38-vllm 上的 Master 服务，qwen38-vllm 的 SDK 能访问 moss-qwen 的 Storage Server 服务。使用实际私有网络地址和专用测试端口，确认同机节点及跨机节点的连接路径。节点注册地址必须对消费者可达。热点副本实验还需要节点之间直接通信。
3. 检查当前 storage_server.cpp 的 bind 地址与 NodeControl 上报地址耦合方式。直接网络场景优先采用已有参数。若监听地址、容器或平台映射端点与对外地址存在区别，增加最小的 advertise 地址/端口配置。
4. 在两端同步同一 Git commit，按原有指引构建 Release 版本。使用相同的逻辑页长、协议及兼容版本，合理设定每台的 DRAM 槽数。
5. 启动一个 Master 与两个 Storage Server，确认节点注册、状态查询、实际路由位置、两阶段提交、远端回读和正常停止。使用进程输出或轻量统计确认有效负载真正进入 moss-qwen。
6. 在 qwen38-vllm 继续使用已有 SGLang 环境，先使用小模型和适当的 KV Page 数量进行端到端复用验证，再根据资源扩展到 9B。

启动指令按照仓库现有 CLI。以下为填写真实可达地址后的示意。

~~~bash
# qwen38-vllm
build/kvfabric_master <3090-master-ip>:7500
build/kvfabric_server <3090-storage-ip> 7401 1048576 256 \
  --master <3090-master-ip>:7500 --node qwen38-vllm

# moss-qwen
build/kvfabric_server <2080ti-storage-ip> 7402 1048576 256 \
  --master <3090-master-ip>:7500 --node moss-qwen
~~~

实际命令、地址及分配容量以环境核验为准。使用现有可信私有网络和明确的服务端点。保留现有部署，测试服务使用独立端口及目录。

### 3.3 性能基线设计

现有 transfer_bench.cpp 主要针对同机单节点直接 TCP 读取。优先扩展同一 Benchmark，使其支持目标地址、Master endpoint、集群 SDK、客户端并发及读写比例。沿用原有逐字节校验、warmup、计时和 CSV 输出方式，减少额外脚本。

| 对照组 | 布局 | 主要用途 |
|---|---|---|
| A | qwen38-vllm 单 Storage | 同机单节点基线 |
| B | qwen38-vllm 同机两个 Storage | 观察多进程与节点扩展 |
| C | moss-qwen 单 Storage，客户端在 qwen38-vllm | 隔离真实跨机读取成本 |
| D | qwen38-vllm + moss-qwen 各一个 Storage | 验证跨机集群读写、资源分配和并发扩展 |

优先采用少量代表性组合。

- 页大小可选 4 KiB 与 1 MiB，另按现有模型页长及协议容量选择有意义的较大传输。
- Batch Size 从 1、4、8 等代表值开始，保证帧长在当前协议及服务配置范围内。
- 并发客户端或工作线程从 1、2、4、8 等少量组合开始，根据资源和瓶颈补充一个较高并发点。
- 负载包含纯读、纯写及读多写少的混合场景，正式测量前明确填充量、访问分布、命中率及 LRU 条件。
- 单节点与双节点实验记录固定总缓存容量的对照，以及按固定单节点容量增加节点时的扩展效果。跨机节点与 qwen38-vllm 节点 CPU、内存和网络规格可能不同，实际容量比例及流量分布要一并记录。

按可用条件使用 iperf3、perf、CPU/线程采样、系统网络统计等工具，记录链路带宽、RTT、CPU 利用率、用户态/内核态开销、锁等待及队列等待。Profiler 不可用时采用可复现的轻量替代方法。

### 3.4 真实推理与验收

- 确认一条 cache put/get 真实跨越 qwen38-vllm 与 moss-qwen，验证写完提交、读回字节、节点分配与多节点读写。
- 使用原生 C++ ClusterClient 验证跨机集群，记录传输时延 P50/P99、有效载荷吞吐、成功率及 CPU 开销。
- SGLang A/B 实例先继续同机独占两张 3090，通过 moss-qwen 中的远端缓存复用共同前缀。可配置只使用 moss-qwen Storage 作为清晰的 L3 跨机对照，再验证双节点。确认读取的前缀来自 L3、L1/L2 冷状态、输出与原生对照一致，同时记录 TTFT。
- 最少保留一套统一可复现的基线配置、数据和源码版本，说明现有瓶颈，为 M8/M9 提供相同工作负载。
- 使用实际两台设备完成服务生命周期验证。节点下线后读取失败或缓存回退应符合现有契约。

M7 学习重点为跨机服务端点、控制/数据面路由、TCP 性能测量、并发压测设计、物理网络与同机回环的差异。

## 4. M8 — 高并发 C++ 服务端优化

### 4.1 优化顺序

当前 Storage Server 的网络 I/O 主路径较集中，CacheManager 用单锁保护索引与 LRU，ClusterClient 已有跨节点并行，但是单 TCP 连接上的请求主要串行完成。

~~~mermaid
flowchart TD
    A["多个 TCP Sessions"] --> B["Asio 多线程 io_context"]
    B --> S["会话内顺序与生命周期"]
    S --> Q["有界请求/处理队列"]
    Q --> R["存储工作线程与控制 RPC"]
    R --> X["Shard 0"]
    R --> Y["Shard 1"]
    R --> Z["Shard 2 …"]
    X --> P1["HashMap / LRU / Block Slots"]
    Y --> P2["HashMap / LRU / Block Slots"]
    Z --> P3["HashMap / LRU / Block Slots"]
~~~

建议逐层建立可复现对照。

| 子阶段 | 核心工作 | 关注的问题 |
|---|---|---|
| M8.1 | 使用现有 Asio io_context 多线程执行，明确各连接的顺序及生命周期 | 单核 I/O、accept、异步 handler 及线程安全 |
| M8.2 | Sharded CacheManager 与分片锁、分片 LRU | CacheManager 全局锁、热点倾斜、局部容量 |
| M8.3 | 每节点小型有界连接池、请求背压、读写调度 | 单连接串行等待、多客户端并发、在途内存 |
| M8.4 | 根据 Profiling 深入实测瓶颈 | 控制 RPC 阻塞、锁内复制、批量/流水线 |

### 4.2 多线程 Reactor

复用 Boost.Asio C++20 Coroutine 与现有 wire 协议。初期可让多个线程共同运行同一个 io_context，必要时使用按会话的 strand 与有界存储任务队列。根据实测确定网络与存储工作的线程分工。

- 保持同一连接上的请求顺序、帧完整性、读写与超时处理一致。
- 当前活跃连接计数、acceptor/共享状态、取消、回调与关闭路径需要在多线程条件下复核。确保所有异步 Buffer 和 ReadHandle 的所有者跨任务保持有效。
- 节点控制请求触发同步 gRPC 调用、CacheManager 操作或冷文件 I/O 时，依据采样结果移到合适的工作线程。
- 在途任务、帧数据、借用的缓存页和连接池必须具备明确的有界资源预算与清理时机。
- 将线程数作为配置项，单线程配置可作为基线。采用明确的停止、取消与任务收尾顺序。

### 4.3 分片 CacheManager

按 key 的确定性哈希选择 shard，各 shard 独立管理索引、LRU、互斥锁和必要的块分配状态。复用现有 BlockPool、ReadHandle 以及冷热层语义。

- 可采用每 shard 固定容量；分片数配置为 1、2、4、8 等少量代表值，观察均匀和热点负载下的容量利用率、吞吐与尾延迟。
- 分片会改变由全局 LRU 表达的淘汰关系。记录热点倾斜、局部满载和实际容量约束。
- 若锁内整页复制成为实测热点，可采用预留槽位、锁外填充、成功后发布的方式优化。确保重复 key、写失败、读句柄保活、版本化提交和淘汰之间的状态正确。
- 现有冷层可以继续采用简洁的工作线程和明确的槽位所有权，为后续 io_uring 扩展保留稳定接口。
- 优先使用直观的锁与 RAII，结合实际数据判断是否需要更细粒度优化。

### 4.4 TCP 连接池和流水线

现有 ClusterClient 已按节点分组并发传输。继续利用该机制，在每个节点的连接资源上增加小型有界连接池。

- 多连接并行批次应按原始请求顺序聚合结果，限制任务队列和在途字节，处理断连与超时。
- 前台 GET 与后台 PUT 可通过简单优先级或并发配额降低互相阻塞，实验同时记录写入吞吐。
- 当前 Request ID 可支持进一步研究同一 TCP 连接的多个在途请求。只有在单连接等待仍是瓶颈时再引入流水线，定义明确的 response matching、写队列顺序及失败处理。
- scatter/gather I/O 复用现有帧与 ReadHandle 发送路径，基于采样减少不必要的分配和复制。

### 4.5 参考与验收

优先阅读以下实现：

- KVFabric 本身的 storage_server.cpp、tcp_client.cpp、cluster_client.cpp、cache_manager.cpp、block_pool.cpp 和既有 M3/M6 导读。
- llfcchat CSession/Asio 会话、异步发送队列与回调时序，参照用户已学习过的网络代码。[llfcchat](https://github.com/secondtonone1/llfcchat)
- Boost.Asio 的线程模型与 strand，用当前安装版本的 API 进行最小实验。[Threads](https://www.boost.org/doc/libs/latest/doc/html/boost_asio/overview/core/threads.html)、[Strands](https://www.boost.org/doc/libs/latest/doc/html/boost_asio/overview/core/strands.html)
- Mooncake 连接复用、批量传输、Store 线程与生命周期管理，重点跟读实际使用的 TCP 相关模块。[TCP Transport](https://github.com/kvcache-ai/Mooncake/tree/c93b759f0534edc30709057a63e573245e3cdf62/mooncake-transfer-engine/src/transport/tcp_transport)、[Store](https://github.com/kvcache-ai/Mooncake/tree/c93b759f0534edc30709057a63e573245e3cdf62/mooncake-store/src)
- InfiniStore、CacheLib 的缓冲区与数据所有权、索引和淘汰策略。[InfiniStore](https://github.com/bytedance/InfiniStore)、[CacheLib](https://github.com/facebook/CacheLib)

M8 验收：

- 多线程服务端及可配置分片缓存通过现有 storage、transport、cluster 的关键正确性验证。
- 复用原有测试入口覆盖跨线程连接关闭、并发写同 key、读时驱逐、资源回收及必要的失败路径。
- 使用 M7 同一负载对比单线程/多线程、单 shard/多 shard、现有连接策略/连接池。
- 分别记录吞吐、P50/P99、CPU 利用率、每次传输 CPU 开销、锁等待、队列峰值和实际成功率。解释扩展效率及热点负载下的取舍。
- 至少保留一项具有可追溯瓶颈和实际测量结果的优化。未达到预期时记录实验原因，再寻找更有效的路径。

## 5. M9 — 成本感知 KV Cache 调度

### 5.1 优化动机

现有 Qwen3.5-9B 随机前缀历史实验，SGLang 0.5.10、双 RTX 3090、同机 TCP、并发 1：

| 可复用前缀 | 原生冷计算 TTFT（ms） | L3 TTFT（ms） |
|---|---:|---:|
| 512 tokens | 201.59 | 349.56 |
| 2048 tokens | 688.14 | 613.45 |
| 4096 tokens | 1312.48 | 1153.28 |
| 8192 tokens | 2668.20 | 1432.89 |

数据来自现有 docs/M4.md 记录的对应版本和测试配置。M9 需要用 M7/M8 新基线重新校准。

Qwen3.5 前缀恢复包含 Full-Attention KV 和 Gated DeltaNet（GDN）的卷积/递归状态。短前缀仍可能承担较大的 GDN checkpoint 以及网络和恢复固定开销。KVFabric 应依据预期收益调度 L3 复用。

### 5.2 成本模型与决策

~~~mermaid
flowchart TD
    A["SGLang 已知的 L1/L2 缓存"] --> B["查询可完整恢复的 L3 前缀"]
    B --> C["估计实际增量加载成本"]
    B --> D["估计可节省的 Prefill 计算"]
    C & D --> E{"加载有预期收益？"}
    E -->|是| F["按合法边界预取与恢复"]
    E -->|否| G["正常 Prefill 计算"]
    F & G --> H["统计真实延迟与回退"]
    H -.-> C
    H -.-> D
~~~

初版使用简单且易解释的成本模型。

~~~text
T_load = T_lookup + T_queue + S_cache / B_eff + T_restore
Benefit = T_prefill_saved - T_load
~~~

这里 T_prefill_saved 为在已有本地缓存命中及合法恢复边界条件下可以节省的 Prefill 计算时间。已经发生的查询成本按实际决策点计入或作为共同开销处理。S_cache 包含远端所需 KV Page、GDN checkpoint、分片及填充开销，B_eff 为可观测的有效数据带宽。

- 为相同模型、dtype、硬件和框架配置建立小型 Prefill 耗时表或简单分段模型。根据实测更新带宽和实际加载耗时，可使用轻量移动平均与合理最小收益阈值。
- 通过 SGLang 官方可扩展接口及实际 controller 路径接入决策，研究当前 prefetch_threshold、batch_exists_v2、prefetch policy 和调度入口的作用。
- 在真实可恢复的边界上选择读取或跳过。必要时选择一个较短且完整的合法前缀。
- 给定传输和计算实际有重叠的情况，可在后续根据测量改进成本估算。
- 保留原有 L3 配置作为基线，成本策略可配置启用，初始化样本不足时使用简单已验证的阈值或合理保守策略。
- 复用运行过程中的少量指标，保持调度逻辑易于理解。

### 5.3 缓存准入和驱逐

在成本感知读取决策建立后，尝试使缓存容量优先保留更有概率带来实际收益的前缀数据。

- 初版从有明确语义的写回准入入手，根据前缀类型、实际请求复用情况和已估算的收益决定是否值得占用 L3。
- 保留 LRU 基线。可选择频次、最近访问时间或估算单位容量收益等简单维度，基于代表性混合负载研究价值感知驱逐。
- 可考虑价值估计 V = P_reuse × max(T_prefill_saved − T_load, 0) / S_cache。需明确候选对象、访问概率估计和实际保存粒度。
- 当前 C++ Storage Server 使用固定大小物理页和 Master ticket；完整逻辑 KV Page 可能由多个分片组成。若在存储层实现前缀价值策略，需要让评分与真实逻辑对象或分组对应，减少无法形成完整前缀的碎片。优先选择最小可行元数据设计。
- GDN checkpoint 与对应 KV 边界必须匹配，恢复前检查需要的分片，读取阶段出现缺页时遵循现有安全回退及原子发布约定。
- 根据实际数据决定更复杂的驱逐策略和异步预取是否值得扩展。优先完成依赖清晰、容易验证的主流程。

### 5.4 性能实验

固定 SGLang 版本、模型、dtype、设备、缓存容量、前缀与输出长度、并发度和请求种子。

| 比较策略 | 用途 |
|---|---|
| 原生 SGLang L1/L2 | 冷、热和本地前缀对照 |
| 现有 KVFabric L3 + 默认预取 | 直接验证已有缓存行为 |
| 固定阈值 | 简单、可解释的成本策略基线 |
| 成本感知 L3 调度 | 测量自适应决策的实际收益 |
| 准入/价值感知策略（启用时） | 观察容量受限条件下的缓存收益变化 |

建议使用随机和真实自然语言中短、中、长前缀混合负载，包含不同复用率或热点分布。输出实际命中、选择读取/重算的次数、TTFT P50/P99、Tokens/s、有效可复用前缀和传输字节数。成本预测记录实际误差和命中但收益为负的情况。用现有 sglang_smoke.py 或一个可复用统一入口扩充必要场景。

### 5.5 参考与验收

- KVFabric python/kvfabric_sglang.py、python/bindings.cpp、docs/M4.md，先追踪查询、Host Buffer、GDN/KV 装载与发布。
- 已固定的 SGLang 0.5.10 控制器及前缀树实现，核对真实 API 与现有 stream fence 补丁。[Hybrid Cache Controller](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/mem_cache/hybrid_cache/hybrid_cache_controller.py)、[HiMambaRadixCache](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/mem_cache/hi_mamba_radix_cache.py)
- LMCache 缓存管理、预取及不同后端的实际实现。[LMCache](https://github.com/LMCache/LMCache/tree/dev/lmcache/v1)
- Mooncake Store 淘汰与热点副本实现。[Eviction](https://github.com/kvcache-ai/Mooncake/tree/c93b759f0534edc30709057a63e573245e3cdf62/mooncake-store/src/eviction)、[Mooncake Store](https://github.com/kvcache-ai/Mooncake/tree/c93b759f0534edc30709057a63e573245e3cdf62/mooncake-store)
- CUDALM-Core 的 Paged KV 和 Scheduler，复用对前缀复用、批处理和性能测量的已有理解。[CUDALM-Core](https://github.com/trump253/cudalm-core)

验收应包含成本策略的真实 SGLang 接入、决策日志、输出 token 验证、同口径性能表以及对短前缀、长前缀和混合负载的分析。准入/驱逐策略以其具体实现和实测效果记录。在用户学习时能够讲清楚 L3 加载成本、可节省计算成本和 GDN 边界对决策的影响。

## 6. M10 — 高性能传输引擎与 PD 优化

### 6.1 多后端传输架构

现有 TcpClient、ClusterClient、Buffer 接口和 PD Handoff 已具备传输、按页拆分及完成状态的基础。本阶段提炼一个可由存储和 PD 路径实际复用的精简传输接口。

~~~mermaid
flowchart TD
    A["ClusterClient / L3 Storage"] --> T["Transfer Engine"]
    B["Prefill / Decode Handoff"] --> T
    T --> C["TCP Backend · 跨机及同机"]
    T --> S["Shared Memory Backend · 同机"]
    C --> R["远端 Buffer"]
    S --> R2["同机共享 Buffer"]
~~~

| 组件 | 作用 |
|---|---|
| Transfer Engine 接口 | 描述源/目的缓冲区、批量操作、资源生命周期、超时与逐项完成状态 |
| TCP Backend | 复用现有 Asio 网络及协议中的有效数据传输机制，成为通用连接与传输路径 |
| Shared Memory Backend | 同一物理机器上独立进程通过共享内存传输，进行真实 Buffer 生命周期和性能验证 |
| Storage Adapter | 复用上述 Backend 传输 L3 存储页及对应业务状态 |
| PD Adapter | 传递模型 cache 的实际 Tensor 数据与必要元数据，复用传输层 |

优先依据两种实际使用场景提炼共同部分，统一传输中的 Buffer 和完成状态。Storage 的票据、对象提交和 LRU 等业务语义仍由存储层处理。PD 的 READY/ACK 和请求身份仍由交接层处理。

### 6.2 Shared Memory 与 Host Buffer

- 同机先使用 Linux POSIX shared memory 或等价的 mmap 共享区域。对共享段大小、偏移、所有者、创建/释放和读写完成建立清晰的轻量机制。
- 跨进程传递可验证的映射或段标识和偏移，按进程的本地映射地址访问数据。
- 根据实际工作流使用共享 Buffer、固定槽位或有界池，保留控制消息和完成同步。
- 使用独立进程验证真实传输，逐字节对照 TCP 与 SHM，比较单机带宽、延迟和 CPU 开销。
- 在 GPU Worker 的确需要 GPU/CPU 搬运时，复用合适的 Pinned Host Buffer 和双缓冲，明确异步 memcpy、event、stream 与数据生命周期。SGLang 现有 Host Pool 优先复用。
- 分块预取、H2D 与可独立执行的计算重叠属于实际性能优化候选，依据框架依赖及 Nsight/KV 传输时序选择。保持完整 KV/GDN 状态的发布条件。

### 6.3 优化既有 PD Handoff

目前 examples/pd_handoff.py 通过 safetensors 序列化整套状态，再经 KVFabric L3 PUT/GET 转发。在同机转发及真实模型实验中已有可用基线。

~~~mermaid
sequenceDiagram
    participant P as Prefill Worker
    participant E as Transfer Engine
    participant D as Decode Worker
    P->>P: 完成 Prefill，首 token 与状态准备
    P->>D: 准备交接 manifest / request ID
    D-->>P: 返回可用目标或准备状态
    P->>E: 分块提交 Tensor Buffer
    E->>D: TCP 或同机 Shared Memory 传输
    D->>D: 完整性与布局验证，恢复缓存
    D-->>P: ACK 或 NACK
    D->>D: 继续 Decode
    P->>P: 释放交接资源
~~~

1. 阅读现有 PD 原型的 schema、pack、publish/retrieve、restore 及 request worker 生命周期。记录原来的 pack、put、get、restore 与首个 ITL。
2. 以最小 manifest 描述 request ID、模型身份、逻辑序列长度及各 Tensor 的 dtype、shape、偏移和字节数。逐步复用实际 Tensor Buffer 与分块传输。
3. 使用 Transfer Engine 让源 P 与目标 D 直接传输，减少完整状态序列化和经 L3 中转的额外开销。继续保留原 L3 Handoff 作为对照。
4. 在同机双卡先走通 TCP 与 Shared Memory，按时序复用 Host Buffer，研究 D2H、网络、H2D 的可重叠环节。
5. 若当前环境能够支持相同模型、dtype 与版本，可使用 qwen38-vllm 与 moss-qwen 继续验证跨物理机 TCP PD 交接。RTX 2080 Ti 与 RTX 3090 的硬件能力和实际框架 Kernel 支持不同，优先核对兼容性并选择经过验证的模型和共同 dtype。
6. 校验实际模型输出、缓存 schema、字节完整性与请求身份，完整交接后才能发布 Decode 状态并确认 ACK。失败时保持现有回退及资源释放语义。
7. 第一版优先 TP=1、batch=1、独立 P/D 进程，能够在同一对 Worker 上连续处理多个请求；多请求并发、同机 GPU P2P、完整 SGLang PD Worker 集成依据时间和硬件条件推进。

对照口径至少包含原有 L3 中转 PD、TCP 直连 PD、同机 SHM PD。记录各路径实际可复用的 Tensor 数据、Pack/D2H、传输、Restore/H2D、TTFT、首个 ITL、后续 ITL 以及输出一致性。跨机结果独立注明网络和设备。

### 6.4 参考与验收

- [Mooncake Transfer Engine 架构](https://github.com/kvcache-ai/Mooncake/blob/c93b759f0534edc30709057a63e573245e3cdf62/docs/source/design/architecture.md)、[TCP Transport](https://github.com/kvcache-ai/Mooncake/tree/c93b759f0534edc30709057a63e573245e3cdf62/mooncake-transfer-engine/src/transport/tcp_transport)、[Shared Memory Transport](https://github.com/kvcache-ai/Mooncake/tree/c93b759f0534edc30709057a63e573245e3cdf62/mooncake-transfer-engine/src/transport/shm_transport)
- [nano-mooncake TransferEngine](https://github.com/chenwenxiaolive/nano-mooncake/blob/master/transfer_engine.py)，重点看 BatchDesc 和完成状态管理。
- [SGLang Prefill/Decode 分离](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx)，以及当前项目 PD 导读中固定版本的真实状态交接代码。
- [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/) 中 Host Memory、Async Copy 和 Stream/Event。
- [CUDALM-Core](https://github.com/trump253/cudalm-core) 的 Paged KV 与 GPU 数据搬运实现，以及 [KVFabric 自身 PD Handoff](https://github.com/trump253/KVFabric/blob/ba1a830b1e801fc96d862c8d43260ed9701e5be7/examples/pd_handoff.py)。

M10 的正式验收包括可运行的轻量 Transfer Engine、两个真实 Backend、共享接口的实际调用、同机跨进程字节正确性、真实模型的直接 PD 交接和对照实验。可选跨机 PD 需实际验证。让用户能够顺着请求追踪 Tensor、Host Buffer、传输完成、接收映射和 GPU 恢复的完整生命周期。

## 7. 后续扩展

完成 M7～M10 主线后优先考虑以下两个方向，根据实际使用需要深化。

| 方向 | 内容 |
|---|---|
| io_uring 异步 SSD 存储 | 在确认真实 SSD 介质后，比较 buffered pread/pwrite、Direct I/O 与 io_uring 的实际读写性能，考虑批量 I/O、队列深度、后台冷热迁移与资源保活 |
| Desktop/Laptop 多节点容器化部署 | 使用统一 CPU Docker 镜像与简洁 Docker Compose，在两台 Windows 设备上用 Docker Desktop 启动 Storage Server。支持监听地址与对外注册地址配置、容量、挂载目录及明确的网络端点 |

Windows 设备此前的 EasyTier 网络可以作为增量接入方案，但远端网络访问 Desktop/Laptop 尚需另外解决并验证。M7 先完成 qwen38-vllm 与 moss-qwen 的实际直接网络实验，多节点扩展根据具体链路使用可达私有网络或经授权的端口转发。不同网络路径的性能单独记录。

io_uring 参考 [liburing](https://github.com/axboe/liburing) 及 [Mooncake Storage](https://github.com/kvcache-ai/Mooncake/tree/c93b759f0534edc30709057a63e573245e3cdf62/mooncake-store/src/local_ssd) 的实际实现。Docker 参考 [Docker Desktop WSL 2](https://docs.docker.com/desktop/features/wsl/) 和 [Docker Networking](https://docs.docker.com/desktop/features/networking/)。

长期还可考虑 Cache-Aware Routing（参考 [Mooncake Conductor](https://github.com/kvcache-ai/Mooncake/tree/main/mooncake-conductor)）、相同 TP 布局的多 Rank 缓存复用、完整框架 PD 分离与 RDMA。RDMA/GPUDirect 须待实际可用网络及设备支持确认后制定实验方案。长期扩展按明确的岗位和性能需求选择。

## 8. 工程组织、规模控制与测试约定

保持原有目录及模块边界，尽量沿用 Storage、Transport、Control、Client、Python Adapter 的已有实现。随着实际需求逐步引入 shard、连接池、成本策略和共享内存后端。把控制面、数据面、缓存策略和推理/PD 交接职责保持清楚。

- 代码以完整正确、易读、可学习和可维护为目标。行数仅作观察指标，按实际技术功能决定必要增量，禁止为了压缩行数而使用难以理解的密集实现。
- 严格避免过度抽象、过度架构、无关功能、重复实现与不必要的依赖。统一命名，接口精简，强调类型、资源所有权、并发生命周期与关键不变量。参考 nano-vLLM 的学习体验。
- 优先用现有库解决成熟基础设施需求，关注 KVFabric 自身需要实现和理解的核心机制。
- 保留已有可用入口和已验证的功能。优化模式提供必要的配置及原基线对照，便于学习与比较。
- 与原《开发指南》一致，严格限制测试膨胀。优先扩充 tests/storage_test.cpp、transport_test.cpp、cluster_test.cpp、现有 SGLang/vLLM 验证及 Benchmark。根据新的并发和缓存策略设计必要的最小边界覆盖。
- 必要时运行 ASan/UBSan/TSan 辅助定位真实问题，用少量高价值测试检验队列、读写、资源生命周期、故障回退和模型输出。
- 复用 transfer_bench.cpp、sglang_smoke.py 和 pd_handoff.py，保持数据记录可复现。根据实际需要增加极少数实验入口，集中记录结果，不生成大量重复报告、长 Fixture 和测试编排。
- Git 继续使用现有仓库和开发流程。开始前检查工作区、remote 和分支，固定 M7 基线 commit。各里程碑小步提交和同步，必要时使用短期分支管理独立优化。
- 预训练权重、依赖环境、生成物、大量采样输出和临时缓存放在合理的本地或持久目录，Git 中保留核心源码、必要配置、紧凑的数据摘要与复现说明。

## 9. 验收与简历证据

所有主要优化都采用实际性能瓶颈定位、优化开关、可重复对照及正确性证据。

| 里程碑 | 可展示的成果 | 学习与面试重点 |
|---|---|---|
| M7 | 两物理主机上的 Master、存储节点与真实跨机数据、原生 SDK 和 SGLang 复用实验 | 集群部署、节点端点、TCP 测量、分布式故障语义 |
| M8 | 多线程 Reactor、Sharded CacheManager、有界连接池及实际可量化性能改进 | C++ Coroutine、多线程、锁粒度、连接生命周期、背压、RAII |
| M9 | 成本感知 L3 读取策略，必要的准入/驱逐优化及 TTFT、吞吐对照 | KV Cache、前缀和混合模型依赖、Prefill 成本、调度策略 |
| M10 | TCP/SHM Transfer Engine 与 PD Tensor 直接交接，对照既有 L3 中转 | 跨进程共享内存、传输生命周期、Pinned Memory、计算/传输时序、PD 分离 |

建议后续根据已验证结果整理简历表述：

- C++ 系统方向突出多线程异步服务、分片缓存、连接池、并发与内存管理、分布式控制和数据面分离、跨机性能及实测优化。
- AI Infra 方向突出 SGLang/vLLM L3 缓存、成本感知 KV Cache 调度、分层存储、多后端 Transfer Engine 和 Prefill/Decode 交接优化。

每项指标根据实际实验填入对应硬件、页长、Batch、并发度、模型及版本条件。避免将同机回环带宽当成跨机带宽，将微基准当成推理吞吐，或将小样本延迟对照推广为所有负载。

## 10. 启动 Prompt

另存于同目录的 KVFabric-扩展启动Prompt.txt。新开发会话同时提供本指南及原《KVFabric 开发指南》，以本次确认的里程碑顺序推进扩展。

~~~text
请在当前 qwen38-vllm（2×RTX 3090）的 KVFabric 既有仓库中继续开发 M7～M10。先完整阅读随消息附件的《KVFabric 扩展开发指南》、仓库现有《KVFabric 开发指南》、AGENTS.md、README 和 M3/M4/M6、性能及 PD Handoff 文档，核对实际 Git 状态和当前实现。

我已经完成 CUDALM-Core（C++/CUDA 原生推理引擎）、NibbleLinear（W4A16 CUDA 算子），学习过 llfcchat，现有 KVFabric 已完成 M0～M6、热点副本、vLLM 接入和 PD Handoff 原型。项目同时面向传统 C++ 开发、AI Infra、推理优化与高性能计算求职，目标保持类似 nano-vLLM 的完整、紧凑、简单易读、可学习、可维护的工程。

你负责参考项目具体源码阅读与提炼、开发实现、构建、调试、必要验证和性能优化。我负责理解消化、审查和把控路线。每个阶段收尾时给我可复现的命令、核心调用链、关键源码、资源生命周期及真实实验结果，附少量面试学习问题。复用已有实现，记录外部源码的出处、commit、许可和具体改动。严格控制不必要的架构、抽象、代码、辅助脚本、测试和报告规模，采用少量关键正确性检查及真实 Benchmark，保持组织、变量命名、所有权和并发边界清晰。

已确认扩展顺序：
M7：qwen38-vllm 与 moss-qwen 两台机器的真实跨机部署及性能基线。qwen38-vllm（2×3090）运行单 Master、一个 Storage Server、客户端及现有 SGLang Workers；moss-qwen（2×2080 Ti）运行另一个 Storage Server。优先使用两端已有 Linux 环境，直接编译部署，确认两端实际可达网络地址及服务端点。利用现有代码验证远端读写、提交和缓存恢复，扩展原 Benchmark 支持可配置的远程地址和 ClusterClient，并记录单机单节点、同机双节点、远端单节点、跨机双节点的代表性数据及 CPU/网络瓶颈。同时使用 qwen38-vllm 的兼容 SGLang 环境完成实际远端 L3 缓存复用验证。Desktop、Laptop 多节点与 Docker 容器化作为后续扩展。
M8：高并发 C++ 服务端优化。逐步实现多线程 Asio Reactor、Sharded CacheManager、分片锁和 LRU、连接池与有界队列，依据 M7 Profiling 深入控制 RPC、读写调度、流水线、复制等实际瓶颈。保留可对照的原有配置，验证多核扩展、并发正确性和尾延迟。
M9：成本感知 KV Cache 调度。基于真实 Prefill 节省时间与 L3 读取/恢复成本，估计是否有收益并决定是否读取缓存。注意 Qwen3.5 的 KV 与 GDN checkpoint 边界，验证正确性、准入及价值感知的简单缓存策略，在 SGLang 中测量混合前缀负载的 TTFT 和吞吐，保留原生及默认 L3 的对照。
M10：提炼实际复用的 Transfer Engine，复用 TCP Backend，并实现同机 Shared Memory Backend；优化现有 PD Handoff 的状态序列化、中间存储转发及 Buffer 生命周期，支持小规模真实 Tensor 直接交接、完成确认及结果验证。按实际 CUDA 环境研究 Pinned Host Buffer 及分块传输，具备条件时验证 qwen38-vllm 与 moss-qwen 的跨机 PD。io_uring、Desktop/Laptop Docker 多节点、完整框架 PD、RDMA 等后续根据实际情况扩展。

请直接从 M7 开始。以 qwen38-vllm 当前工作区为主，通过 ssh moss-qwen 连接双 2080 Ti 服务器，核对两端实际网络地址及可用资源、构建依赖、Git 版本、当前部署和现有文档；选择独立测试端口与目录，建立可复现的两机直接连接集群并完成真实有效负载验证。优先复用已有 CMake、ClusterClient、Python Binding 和 Benchmark，记录实际基线结果与观察到的瓶颈，然后依照指南推进。每项优化必须有明确的真实问题和可验证的实验，结合测试结果调整实现顺序，在重大架构/语义选择、环境限制或性能结果需要改变方向时及时与我沟通。
~~~
