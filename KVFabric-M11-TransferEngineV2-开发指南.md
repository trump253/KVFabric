# KVFabric M11 — 高性能 KV Transfer Engine V2 开发指南

版本 v1.0 / 2026-12-03

本指南承接 KVFabric 已完成的 M0～M10 以及原《KVFabric 开发指南》和《KVFabric 扩展开发指南》。以现有 C++20 Transfer Engine、跨机 Storage、SGLang/vLLM 适配和 Transformers PD Handoff 为基础，继续深化高性能数据传输能力。

## 1. 项目定位与开发协作

M11 的目标是优化同机和跨机 KV Cache 数据路径，重点学习进程间共享内存、缓冲区管理、异步网络传输、GPU 数据搬运及其流水线协作。最终形成完整可运行、可测量、可阅读的 Transfer Engine V2。

开发延续 nano-vLLM 式学习工程定位。

- Agent 负责真实参考源码阅读与提炼、工程设计、实现、构建、调试、必要验证和性能测量。
- 用户负责理解、消化、审核实现和把控方向，在 Agent 指导下修改关键代码并准备面试。
- 根据实际性能瓶颈选择优化，记录源码版本、参考实现、主要设计取舍、可复现命令和真实前后对照。
- 每个里程碑提供简洁源码导读，包括主调用链、资源生命周期、CUDA 与 CPU 的同步关系、关键状态和 3～5 个值得理解的问题。
- 严格控制工程、测试、脚本和文档复杂度。优先复用现有模块，代码量作为观察指标，以完整性、正确性、可读性和可维护性为主。
- 参考或复用外部代码时，保留所需许可、版权及出处，记录参考 commit 和对本项目的实际贡献。

## 2. 已有基础和当前实现

用户已经完成 CUDALM-Core（C++17/CUDA 推理引擎）、NibbleLinear（W4A16 CUDA 量化算子），学习过 llfcchat。已经具备 C++、CUDA、Paged KV、模型推理、PyTorch Extension 及性能分析基础。KVFabric 已具备多节点 Master/Storage、C++20 Coroutine、Asio/gRPC、分片内存池、连接池、DRAM/SSD、SGLang、vLLM、成本感知缓存和真实 PD 交接。

优先结合上述已有代码补足 POSIX SHM、mmap、CUDA Host Memory 注册、独立 Copy Stream、CUDA Event、分块传输和 NUMA 等知识。

截至 2026-12-03，GitHub 主分支已核对至 c86150dd9a79dcf2cfbd4a9345e2d5aba76ce0d6。正式开发开始时同步实际仓库版本，以当前工作区和已保存的实验为准。

| 已有文件 | 重点跟读内容 |
|---|---|
| src/transport/transfer_engine.h、transfer_engine.cpp | TCP 与映射内存的 scatter/gather 接口、传输进度与错误状态 |
| src/client/tcp_client.cpp | 持久 TCP、请求/响应整帧、Scratch Buffer、get_into |
| src/client/cluster_client.cpp | 集群路由、连接池、并发额度与任务生命周期 |
| src/server/storage_server.cpp | 会话、ReadHandle、批量处理及写入临时正文 |
| src/storage/cache_manager.cpp、src/memory/block_pool.cpp | 固定槽位、读句柄、分片缓存、写完发布 |
| python/bindings.cpp | PyBuffer 生命周期、GIL 释放、Transfer Engine 绑定 |
| examples/pd_buffers.py | HostState、Pinned Tensor、SHM、PD TCP 连接、摘要校验 |
| examples/pd_handoff.py、examples/pd_remote.py | P/D 控制协议、模型状态、READY/ACK/NACK、跨机真实 PD |
| benchmarks/host_transfer.py、benchmarks/transfer_bench.cpp | 同机 Host Buffer 与实际 Storage 性能测量 |
| docs/M7.md、M8.md、M10.md | 双机环境、跨机网络、连接池及现有数据路径 |

相关代码与实验记录见 [KVFabric M10](https://github.com/trump253/KVFabric/blob/c86150dd9a79dcf2cfbd4a9345e2d5aba76ce0d6/docs/M10.md) 和 [KVFabric M8](https://github.com/trump253/KVFabric/blob/c86150dd9a79dcf2cfbd4a9345e2d5aba76ce0d6/docs/M8.md)。

### 2.1 当前待优化的问题

现有 SHM 传输将 GPU 中的 Tensor 搬入生产者 Host Tensor，经 memmove 写入共享区域，再复制到消费者自己的 Host Tensor，最终搬入目标 GPU。每个 PD 请求还会创建、映射并释放共享内存段。

~~~mermaid
flowchart LR
    P["源 GPU KV/GDN"] -->|"D2H"| H1["Pinned Host Tensor A"]
    H1 -->|"memmove"| S["临时 SHM"]
    S -->|"memmove"| H2["Pinned Host Tensor B"]
    H2 -->|"H2D"| D["目标 GPU KV/GDN"]
~~~

PD 的 TCP 路径同样先完整 stage 所有 Tensor，等待 D2H Stream 完成并计算摘要，然后为请求建立 TCP 连接并发送整个状态，接收端完整接收、校验后才进入 H2D 恢复。已有 Storage SDK 的 TCP 连接池和持久连接能够作为复用基础。

现有 Storage PUT 路径先接收整个请求正文，然后复制至 DRAM 固定块。GET 路径通过可复用的 Scratch Buffer 接收和验证整帧，再复制到调用方 Buffer。两处现有复制分别承担对象完整发布和目标缓冲区保护，优化时需保持对应正确性契约。

### 2.2 M10 已有实验基线

| 同机 CPU Buffer 传输（4 × 1 MiB） | 三轮吞吐中位数 | 批 P50 | 批 P99 |
|---|---:|---:|---:|
| TCP | 4.071 GiB/s | 927.7 μs | 1630.1 μs |
| SHM | 2.287 GiB/s | 1744.3 μs | 1902.7 μs |

现有 SHM 两端均使用私有 Buffer，复制及控制确认串行进行。同机 TCP 发送和接收可同时推进。上表为 M10 在固定绑核、三轮交替配置下测得的历史数据。

| Qwen3.5-0.8B，同机双 3090 PD | 首个 ITL 中位数 |
|---|---:|
| 原 L3 中转 | 164.44 ms |
| 直接 TCP | 102.92 ms |
| SHM | 108.85 ms |
| TCP + Pinned | 96.19 ms |
| SHM + Pinned | 105.53 ms |

真实模型交接采用 48 个 Tensor、约 20 MiB 状态、TP=1、batch=1。M10 还验证了 3090 Prefill 到 2080 Ti Decode 的跨机直接 TCP。新开发应在相同条件下重建性能基线，分别测量 Host Buffer 微基准与真实 PD 交接。

## 3. 环境与 Git 工作流

| 服务器 | SSH 别名与职责 |
|---|---|
| 双 RTX 3090 | qwen38-vllm，主开发与同机双 GPU PD、Storage Master、CPU Benchmark |
| 双 RTX 2080 Ti | moss-qwen，直接执行 ssh moss-qwen 进入，运行跨机 Storage 或 Decode Worker |
| Desktop、Laptop | 后续扩展设备 |

2026-12-03 的只读检查及实际探测显示：

- 当前 qwen38-vllm 容器使用 Linux 5.4 内核，Ubuntu 24.04 用户态。
- 双 3090 均位于 NUMA Node 1，GPU 间显示 PXB，P2P 读取和写入均由驱动报告 CNS（Chipset Not Supported），未见 NVLink。
- 两个服务器容器均未发现暴露的 RDMA 设备。
- 当前进程 memlock 软硬限制均为 64 KiB，io_uring 初始化返回 ENOMEM。已有 M10 PyTorch Pinned Tensor 路径曾实测成功，V2 中对 mmap 共享地址进行 CUDA 注册仍需真实能力探测。
- 容器磁盘与网络权限以实际环境为准，M11 重点使用 CPU 共享内存和 TCP 数据路径，并复用原有模型及独立 Python 环境。

开发前复核 Git 版本、GPU 与 NUMA 拓扑、可用 /dev/shm 容量、cgroup 内存限制、CUDA Host Memory 注册与 DMA 能力。保护现有 vLLM 和其他任务的运行环境。

以当前 KVFabric 仓库和 AGENTS.md 为开发依据，按现有流程进行小步 Git 提交。记录 M11 的基线 commit 与每项有效优化的对应 commit。两台服务器的源码和构建版本保持可追溯，参考项目放到独立目录。

## 4. V2 架构

~~~mermaid
flowchart TD
    PD["Prefill / Decode Worker"] --> T["Transfer Engine V2"]
    ST["KVFabric Store / SDK"] --> T
    T --> Q["有界传输任务与完成状态"]
    Q --> SH["持久 Shared Buffer Pool"]
    Q --> HB["Pinned Host Buffer Pool"]
    Q --> TC["持久 TCP 连接"]
    SH --> M["同机 SHM Backend"]
    HB --> CB["CUDA D2H / H2D Pipeline"]
    TC --> N["TCP Backend"]
    CB --> G["GPU 状态恢复"]
    M --> G
    N --> G
~~~

轻量化的设计重点是可复用 Buffer、任务提交及完成、数据与控制的职责边界、真实使用方式和资源生命周期。

- Transfer Engine 继续负责底层 Buffer 数据传输；PD 协议负责状态 manifest、模型身份、完整性验证和 ACK；Storage 负责对象目录、预留、缓存发布及淘汰。
- 优先保留现有 TCP/SHM 接口并逐步引入共享区域及 chunk 级传输能力，使用原有代码作为可复现基线。
- 每种传输资源均应有明确的所有者与容量上限，能追溯到一个具体请求或 Transfer Batch。
- 同机 Shared Memory、跨机 TCP 都是正式支持路径。GPU Peer Access 与 RDMA 在具备可验证条件时再深入。

## 5. M11.0 — 性能基线与瓶颈核对（约 1 天）

1. 阅读第 2 节列出的源码并跟踪一次 PD 传输及 Storage PUT/GET。
2. 复现现有 CTest 和最小 Host Buffer Benchmark，使用同机 TCP、SHM 与真实模型的直接 TCP/SHM 路径建立基线。
3. 记录每个阶段的数据量、对齐情况、Buffer 次数、CPU 开销、耗时及 GPU/网络同步点。使用 Nsight Systems、CUDA Event 或轻量计时，明确计时范围。
4. 检查直接共享映射能否被两个独立进程访问、是否能够由当前 CUDA Runtime 注册为 Pinned Memory，以及异步 D2H/H2D 是否具备实际执行条件。
5. 记录同机两 GPU 和 moss-qwen 跨机的现有可用路径，根据真实瓶颈确定具体实现先后。

验收为能够复现的现有性能和正确性基线，以及一张依据实测时序绘制的 D2H、网络/SHM、H2D 数据路径图。

## 6. M11.1 — 持久化 SHM 共享缓冲池（约 2～3 天）

### 6.1 核心目标

当前两次私有 Host Buffer 与 SHM 之间的 CPU 复制以及每请求建段开销，都是明确的优化机会。

~~~mermaid
flowchart LR
    P["源 GPU"] -->|"D2H"| S["持久共享 Host Buffer"]
    S -->|"H2D"| D["目标 GPU"]
~~~

以 POSIX Shared Memory 与 mmap 实现有界且持久的 SharedBufferPool。两个独立进程建立各自的映射，使用同一个共享区域和可验证的 Offset/Length 引用。优先复用已存在的 Transfer Engine、Buffer 接口和 PD 控制机制。

### 6.2 Buffer 管理和状态

~~~mermaid
stateDiagram-v2
    [*] --> Free
    Free --> Writing
    Writing --> Ready
    Ready --> Reading
    Reading --> Free
~~~

- 在 Worker 初始化时创建共享映射并划分固定大小槽位，消费者在合适时间建立并复用映射。
- 使用 slot ID、offset、length、request ID、generation 等必要元数据描述 Buffer，明确请求与槽位的对应关系。跨进程通过共享区域控制信息或现有控制消息同步状态。
- Writing 阶段持有生产者使用权，D2H 和其他写入完成后发布 Ready；读取者完成使用（含 H2D）后归还槽位。采用明确的同步机制保证发布顺序。
- 使用 RAII 和有界空闲槽管理。池满时通过等待、背压或明确失败处理，避免无限增长。
- 超时、NACK、进程退出和在途 DMA 应按照现有 PD 协议管理。槽位回收须等待实际使用结束，generation 防止旧完成消息影响新的请求。

### 6.3 直接使用共享缓冲区

首先使两个 CPU 进程可直接使用映射数据；通过现有 Python Buffer 接口或紧凑 Native API 复用视图。随后尝试 GPU 直接 D2H 至可共享映射，消费者直接由相应视图执行 H2D。

如当前 CUDA Runtime 支持，使用 cudaHostRegister 在进程合法的本地映射上注册页锁定内存，并根据实际 API 语义处理 register/unregister。控制注册规模，确保所有异步操作结束后释放。若注册受到环境、驱动或资源限制，保留普通共享映射及现有 Pinned Host staging 作为运行路径，记录实际复制次数。

实际测量共享 Buffer Mapping、数据校验和 CPU/H2D 使用情况。本阶段的微基准统一测量从生产者交付到消费者数据可用的完成时点，并比较两次额外复制是否减少。

### 6.4 验收

- 两个独立进程能够长时间复用同一共享缓冲池。
- 多请求使用不同 slot，正确回收并保持明确的所有权。
- 验证完整数据、资源上界、失败处理和旧 generation 的无害拒绝。
- 使用同口径 CPU 基准比较原临时 SHM、新共享池与 TCP，报告吞吐、延迟、CPU 开销以及复制次数。
- 使用双 3090 真实 PD 交接验证可用的共享 Buffer 实现、实际注册状态和模型输出。

重点理解 POSIX SHM、mmap、虚拟地址与共享物理页、跨进程同步、CUDA Host Memory 和资源生命周期。

## 7. M11.2 — PD 持久 TCP 连接与分块传输（约 2～3 天）

### 7.1 问题

当前 examples/pd_buffers.py 中 TCP Handoff 为每个请求创建连接。D 启动监听后通过控制信道通知 P，P 连接并传输整组 Tensor。跨机时连接建立、控制往返和串行等待会进一步增加延迟。

### 7.2 实现方向

复用现有 Transfer Engine 的 TCP scatter/gather 与异步读写能力，以及 Storage 端已建立的持久连接管理经验。为一对 P/D Worker 建立可复用的 TCP 数据连接，支持多个顺序请求的状态交接。

~~~mermaid
sequenceDiagram
    participant P as Prefill Worker
    participant T as Persistent TCP Transport
    participant D as Decode Worker
    P->>D: 请求 manifest / chunk 布局
    P->>T: 发送 chunk 0
    T->>D: 接收 chunk 0
    P->>T: 发送 chunk 1
    T->>D: 接收 chunk 1
    D->>D: 校验全部状态并恢复
    D-->>P: ACK / NACK
~~~

- 维护合法的请求、序号、块长度和完成信息。沿用 model identity、request ID、Tensor schema 和数据完整性校验。
- 按逻辑 Tensor、Layer 或工程中合适的 chunk size 进行切分，保持切分后的偏移与原始布局一致。
- 单连接允许顺序完成明确的 chunk 数据传输，逐步研究持久连接、异步批量提交和有界在途缓冲。
- 按既有 TCP 协议处理超时、断连、失败后的重连和资源回收。
- 接入现有同机 PD 入口与 examples/pd_remote.py 的跨机控制信道，复用实际跨机状态交接逻辑。

验收为同一对 Worker 复用连接和分块传输，验证不同请求和多个 chunk 的数据正确性、故障后恢复、同机与跨机的真实测量结果。

## 8. M11.3 — Pinned Memory 与 CUDA 传输流水线（约 3～5 天）

### 8.1 从整批等待切换为 chunk 级流水线

目前 CPU 须等待 HostState.stage 中整批 D2H 及摘要完成，然后开始发送。目标端等待完整接收后才执行 H2D。每阶段具有明确的前后依赖，但不同 chunk 之间可以并行推进。

~~~text
当前：
D2H    [-----------完整状态-----------]
TCP                                  [-----------完整状态-----------]
H2D                                                                [-----完整状态-----]

流水线示意：
D2H    [C0] [C1] [C2] [C3]
TCP         [C0] [C1] [C2] [C3]
H2D              [C0] [C1] [C2] [C3]
~~~

这仅表示允许的阶段重叠，实际收益由 Nsight Systems 或阶段计时确认。

### 8.2 实现方式

- 使用两槽或少量有界 Pinned Host Buffer Pool，根据状态大小选择适合的 chunk size。
- 独立 CUDA Copy Stream 执行异步 D2H/H2D。源数据在 relevant Forward 完成后进入 D2H，使用 Event 或明确的 Stream 依赖保证 GPU 写入已经完成。
- 对每个 chunk 使用事件标记 D2H 就绪；传输线程在对应就绪之后处理该块，同时允许 GPU 继续搬运后续块。
- 接收端按合法 chunk 完成检查后提交相应 H2D，并使用 Event 标记读取完成。发送 Buffer 在网络 I/O 完成及协议约定的使用边界前保活，接收 Buffer 在 H2D 完成之前保活。
- 整批状态通过 manifest、请求身份、Tensor shape、dtype、总长度和摘要检查后才发布给 Decode；ACK 必须表达完成语义。可采用临时不可见的目标 Tensor，失败时撤销本次交接。
- 初版用 completion queue、条件变量或现有 Asio 协程组织有界进度，优先保持清晰控制流。

当前 Qwen3.5 同时需要 Full Attention KV 与 GDN 递归/卷积状态。PD 交接仍须完整恢复有效状态后才执行该请求的 Decode。不同 chunk 的搬运与传输可以先实现重叠，模型 Forward 与预取重叠可基于后续 SGLang 调度接口和实际依赖关系进一步研究。

### 8.3 实验及验收

- 在双 3090 中建立串行与流水线配置，用相同模型、数据类型、请求长度和正确性校验进行对照。
- 同机 TCP 和 SHM 路径分别记录适用的流水线策略。跨机 moss-qwen TCP 在共同模型及 dtype 可用时进行实际验证。
- 对比 2 个 Buffer、少量 chunk size 和必要的其他配置，记录吞吐、CPU 开销、峰值内存、首个 ITL 和实际重叠比例。
- 使用 Nsight Systems 或 CUDA Event 与网络阶段记录形成能够解释的时序证据。
- 校验每次交接的模型输出与单进程/原 PD 基线。不同硬件可能产生浮点差异，记录实际模型比较条件和结果。
- 遇到实际无法使用 CUDA 注册共享映射的限制时，仍可通过现有可用的 Pinned Tensor 实现 TCP 搬运和网络流水线，保存相应证据。

## 9. M11.4 — Storage TCP 与 NUMA 优化（约 2～4 天，依据 Profiling 深入）

### 9.1 Storage 数据路径

根据 M7/M8 与新基线，选择有明确收益的 Storage Buffer 优化，优先研究 PUT。

现有 PUT 整帧接收至临时数据缓冲区，然后在 CacheManager 中复制至固定块。可研究将合法请求的有效载荷直接接收至预留的存储槽位。

- 保持版本票据、长度及身份校验，预留但尚未完成的槽位不能成为可读对象。
- 网络收到完整合法数据后才完成节点内部发布和 Master 提交；中断时回收预留资源。
- 保持读句柄、分片缓存、DRAM/SSD、重复 key 及其他既有语义。
- 如优化 GET，复用现有 Scratch Buffer 及 get_into 路径，逐步研究更直接的目标接收。现有接口保证完整帧校验后填写目标，选择保留可撤销的 staging 或经过调用方明确授权的预留目标，以维持失败处理契约。
- 以真实数据路径、复制次数及 CPU 采样解释优化结果。

稳定的原有 ClusterClient/TCP 数据通路可作为基线，重点保留少量、可深入理解的改动。

### 9.2 NUMA

双 3090 当前位于 NUMA Node 1，可以在核对宿主/容器允许使用的 CPU 与内存集合后，通过普通线程绑核、首次访问分配及可用的 NUMA 策略研究内存局部性。

- 对比亲和配置、共享/页锁定缓冲的分配与访问方式。
- 实际观察 CPU/GPU 位置和内存访问开销，记录 CPU 线程、NUMA、数据大小和测量条件。
- 优先用明确的配置和基准验证收益，按实际需要将有效策略加入工程。

## 10. 统一性能验证与验收

以下是要形成的最小实验组合，优先使用现有 benchmark 和 PD Handoff 入口，针对新增能力扩充。

| 实验 | 对照 | 指标 |
|---|---|---|
| 同机 CPU Buffer | TCP、原 SHM、持久 Shared Buffer Pool | 有效吞吐、P50/P99、CPU、复制次数 |
| 同机 PD | 原 TCP/SHM、持久/分块方式、流水线开关 | 首个 ITL、TTFT、后续 ITL、D2H/网络/H2D、输出一致性 |
| 跨机 PD | 原直接 TCP、新持久 TCP 与分块流水线 | 实际网络带宽、首个 ITL、传输完成、正确性 |
| Storage TCP（实施时） | 原 PUT/GET 与优化数据路径 | 不同并发下吞吐、P99、CPU、资源占用 |
| NUMA（实施时） | 默认与亲和配置 | 数据搬运、CPU 利用及吞吐差异 |

建议先以 M10 已测的 4×1 MiB Host Benchmark、Qwen3.5-0.8B 的约 20 MiB 状态建立对照，再验证一个较大状态和必要的并发/多请求场景。交替运行各组，预热并重复测量，保存代表性原始数据和摘要。记录实际成功率、模型版本、dtype、状态大小、物理网络、CPU/GPU 绑定、Pinned 状态及源码 commit。

核心验收应达到：

1. 有持久且有界的 SHM 共享缓冲池，并验证实际的复制减少或建段开销变化。
2. 有可复用的 PD TCP 数据连接与分块机制，同机及可用跨机传输通过正确性检查。
3. 有真正执行的 GPU/Host/网络流水线，并有可观察的时序及性能对照。
4. 原有 KVFabric 的主要 Storage、Cluster 和框架接口通过关键回归验证。
5. 针对实测问题完成必要的 TCP/NUMA 优化或记录实验不足。
6. README 及一份 M11 导读记录实际功能、运行方式、主要调用链、问题及结果，用户能够独立解释实现。

工程上的成功以功能正确、资源有界和实测分析为准。性能目标由基线决定，实际加速比须来自可复现的测量。

## 11. 优先参考的项目与实际源码

| 参考来源 | 学习重点 |
|---|---|
| [Mooncake Transfer Engine](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/index.md) | Segment、Buffer、BatchTransfer、传输与完成信息 |
| [Mooncake TCP Transport](https://github.com/kvcache-ai/Mooncake/tree/c93b759f0534edc30709057a63e573245e3cdf62/mooncake-transfer-engine/src/transport/tcp_transport) | TCP 连接、批量请求与 Buffer 元数据 |
| [Mooncake SHM Transport](https://github.com/kvcache-ai/Mooncake/tree/c93b759f0534edc30709057a63e573245e3cdf62/mooncake-transfer-engine/src/transport/shm_transport) | 共享段映射、范围、批传输与生命周期 |
| [nano-mooncake](https://github.com/chenwenxiaolive/nano-mooncake/blob/master/transfer_engine.py) | 精简的批传输描述、任务与完成状态 |
| [DeepInfer 部署问答](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md) | 异步存储读取至 Host SHM、GPU 搬运与 Forward 重叠的生产思想 |
| [LMCache 配置与 Layerwise Pipelining](https://docs.lmcache.ai/api_reference/configurations.html) | 逐层缓存恢复和流水线的概念与接口 |
| [SGLang PD Disaggregation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx) | P/D 交接的实际框架职责 |
| [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) | Pinned Host Memory、cudaMemcpyAsync 与传输/计算重叠 |
| [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/) | cudaHostRegister、Stream/Event、Memory Copy 及其生命周期 |
| [Python SharedMemory](https://docs.python.org/3/library/multiprocessing.shared_memory.html) | 共享内存映射和 close/unlink 的生命周期 |
| [Boost.Asio Threads](https://www.boost.org/doc/libs/latest/doc/html/boost_asio/overview/core/threads.html) | Runtime 中线程与异步回调 |
| [llfcchat](https://github.com/secondtonone1/llfcchat) | 会话、异步发送队列及连接生命周期 |
| [CUDALM-Core](https://github.com/trump253/cudalm-core) | 现有 CUDA Paged KV、数据搬运与 GPU 时序 |
| [NibbleLinear](https://github.com/trump253/NibbleLinear) | PyTorch Extension、GPU 性能定位与验证 |

开发时优先对照固定版本，确认实际源码和许可证。Mooncake 的接口设计作为学习来源，按 KVFabric 当前轻量架构提炼必要机制。

## 12. 工程约定与学习成果

遵循现有仓库结构，根据实际模块职责增加必要的共享 Buffer 管理与传输流水线代码，优先复用 TransferEngine、TcpClient、ClusterClient、BlockPool、PD Handoff、Python 绑定和 Benchmark。

- 文件组织、命名、接口与所有权清晰，避免过度设计、庞大的多 transport 框架或重复的线程/Buffer 管理。
- 保持实现完整，不以固定行数限制必要代码。每阶段检查重复逻辑与复杂度，优先采用直接、可读的实现。
- 严格控制测试规模，复用现有 CTest、host_transfer.py、transfer_bench.cpp 和 pd_handoff.py。仅补充必要的共享槽生命周期、分块数据、异步完成、失败回收等核心回归。
- 文档集中于 README、docs/M11.md 和必要性能记录，保留关键源码导读与简历证据。
- 用户重点掌握 SHM 与虚拟地址、Pinned Memory、CUDA Stream/Event、TCP 和批量传输、Buffer lease、背压、完成状态及端到端性能分析。

预期开发周期约 10～16 天，随真实硬件条件和性能定位调整。M11.1 与 M11.3 为主线重点，M11.4 按瓶颈及可复现价值实施。

简历可在实际完成后突出高性能 TCP/SHM Transfer Engine、跨进程共享缓冲池、CUDA 异步传输流水线和真实 PD 性能优化。

## 13. 启动 Prompt

同目录同时保存独立启动 Prompt，附给开发 Agent 时与本指南一起提供。

~~~text
请在 qwen38-vllm（双 RTX 3090）的现有 KVFabric 仓库中开展 M11：高性能 KV Transfer Engine V2。先阅读随附的《KVFabric M11 Transfer Engine V2 开发指南》、仓库现有 AGENTS.md、原开发及扩展指南、README、M7/M8/M10 与 PD Handoff 实现。

我已有 CUDALM-Core（C++/CUDA 推理引擎）、NibbleLinear（W4A16 CUDA 算子）、llfcchat 学习实践，以及 KVFabric M0～M10 的项目基础。我负责理解、消化、审查和把控方向，你负责参考源码阅读与提炼、开发、构建、调试、必要验证及性能优化。目标是类似 nano-vLLM 的完整、紧凑、可学习的 C++ 与 AI Infra 高性能传输工程。请控制不必要的架构、抽象、源码、脚本、测试和文档规模，优先复用现有模块，保持接口、文件、命名、资源所有权及并发边界清晰。

M11 的设计已确定。首先复现已有 M10 的同机 TCP/SHM、Pinned Tensor 与 PD 实验基线，追踪实际数据复制、同步和控制往返。当前 SHM 每请求创建共享段，数据经两次额外 memmove；PD TCP 每请求建立连接，D2H、传输和 H2D 之间主要以整批等待为主。

第一步实现有界、持久的 POSIX SHM SharedBufferPool，两个独立进程复用共享映射并直接使用共享 Buffer，管理 slot、请求身份、generation、读写状态及归还时序。实际探测 shared mapping 的 cudaHostRegister 支持，保留可用的 staging 路径，记录真实复制次数。第二步实现 PD 持久 TCP 数据连接和分块传输，复用已有 TCP/SHM Transfer Engine 及控制协议。第三步基于实测可用的 Pinned Buffer、Double Buffering、CUDA Copy Stream/Event，完成 chunk 级 D2H、TCP/SHM、H2D 流水线。Qwen3.5 的 Attention KV/GDN 需在合法完整验证与恢复后才发布并 ACK，明确 Buffer 使用及 GPU Event 生命周期。第四步基于 Profiling 深化 Storage PUT/GET 数据路径及 NUMA，重点研究预留槽直接接收并维持原有两阶段提交、失败和缓存生命周期语义。

主开发环境是 qwen38-vllm，远端双 RTX 2080 Ti 服务器的完整 SSH 别名为 moss-qwen，使用 ssh moss-qwen 访问，用于真实跨机 TCP/PD 实验。此前双 3090 位于 NUMA 1，驱动报告 GPU P2P CNS，两端容器未发现 RDMA 设备，当前内核/资源有实际限制。请开发前复核资源、CUDA 能力、/dev/shm 及 Git 版本，复用现有模型和独立环境。

优先读 Mooncake 的 Transfer Engine、TCP/SHM Transport、nano-mooncake，参考 DeepInfer 的共享内存恢复与逐层搬运思想、CUDA 官方 Host Memory/Stream/Event 文档、SGLang、LMCache、llfcchat 及我自己的 CUDALM-Core。先读实际代码和调用链，记录参考版本及许可。

请直接开始 M11.0 与 M11.1。复现基线、确认实际环境、定位瓶颈，完成持久共享缓冲池第一版和必要的 CPU/GPU 验证，随后按指南持续推进。每个子阶段提供真实源码和数据路径导读、可复现命令、少量必要回归、前后性能及关键学习问题。以已有 M10 的 Host Benchmark 与真实 PD 为主要对照，区分同机、跨机、微基准与端到端性能，记录实际结果和硬件限制。用 Git 维护开发进度，进一步优化依据真实数据选择。
~~~
