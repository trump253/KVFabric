# KVFabric — 轻量级高性能分布式 KV Cache 存储与传输系统开发指南

版本 v1.0 / 2026-12-01

项目名称为 KVFabric。本文件记录已确定的开发方向、工程约定、源码参考、开发顺序和验收标准，供未来各个开发会话持续使用。阶段成果均以实际实现和实验为准。

## 1. 项目定位与开发协作

目标是实现一个独立、完整、可学习的 C++ 分布式 KV Cache 缓存中间件，服务于真实 SGLang 推理实例。借鉴成熟系统的核心设计与实现方式，将复杂的生产系统提炼成类似 nano-vLLM 的紧凑实现。

项目重点是 C++ 系统开发，包括高性能网络通信、并发、内存管理、分布式资源调度及存储系统，同时积累 SGLang HiCache、跨实例前缀缓存复用和 AI Infra 开发经验。最终项目可用于 C++ 后端/系统软件/存储/通信与 AI Infra 岗位的面试。

- Agent 主导实现。负责调研和阅读参考代码、方案细化、编码、构建、调试、必要测试、性能实验和简要学习材料。
- 用户主导方向。负责理解和消化核心代码、审查设计取舍、把控路线，在 Agent 指导下参与针对性的优化与验证，并准备面试。
- 每个里程碑结束时提供实际完成情况、关键源码路径、一个核心调用链、资源生命周期、必要验证结果，以及 3～5 个需要真正理解的问题。使用已有文档持续更新，避免为每次修改生成大量新文档。
- 每次开发收尾时，核对并清理已过时或重复的编译产物和临时文件，保留仍在使用的构建目录与必要的验证记录。在交接时给出具体下一步，例如从哪个测试跟读源码、动手验证什么，或下一阶段先打通哪条调用链。
- 重大架构调整、可能影响已有部署的环境变更和研究方向改变需与用户沟通。常规实现细节由 Agent 根据现有代码与本指南自主推进。

开发成果归属要准确。README 明确参考项目、引用或复用的源码及许可，记录实际修改和测试结果。简历用语依据用户真实参与、能够解释且经过验证的工作。

## 2. 已有基础与避免重复学习

| 经历 | 已有学习和实践基础 | 本项目应当复用或进一步深入的内容 |
|---|---|---|
| llfcchat C++ 聊天项目 | 跟学过该项目，接触 Boost.Asio、Beast、TCP/HTTP、gRPC、并发、服务端架构等 | 网络会话、异步收发、生产者消费者模型、连接管理和 RPC；按需复习已理解的模块 |
| CUDALM-Core | C++17/CUDA 原生 FP16 推理引擎，Qwen3、Paged KV、BlockManager、Prefill/Decode、连续组批、GPU 采样、CUDA Event、Nsight | 复用已熟悉的分页缓存概念、Block 生命周期与性能分析方法，重点扩展外部缓存和跨实例共享 |
| NibbleLinear | W4A16 CUDA 算子、INT4 布局、Warp 归约、Tensor Core、PyTorch Extension、FakeTensor/custom op | 复用 C++/Python 绑定经验、Tensor 数据布局、性能基线与数值验证习惯 |
| 模型部署 | 使用 vLLM、llama.cpp 部署模型，阅读过 nano-vLLM | 学习 SGLang 的 Radix Cache、HiCache、缓存调度和外部后端接口，优先理解与当前项目有关的路径 |
| CANN 竞赛 | Ascend C 算子开发经历 | 形成对设备、Host/Device 和数据搬运的认识 |

已有项目只作为参考和学习来源。CUDALM-Core 的测量口径及 NibbleLinear 的算子实验边界继续按照既有项目文档理解。

本项目的新增能力集中在 C++ Linux 软件工程、Master 与多 Storage Server、异步 TCP 数据传输、分层存储以及真实推理集成。

## 3. 架构总览

最终部署包括一个 Master、多个独立 Storage Server、一个或多个 SGLang 推理实例。每个 Storage Server 拥有自己的 DRAM 内存池和可选 SSD 冷数据层。

~~~mermaid
flowchart TB
    subgraph WA["SGLang Worker A"]
        GA["L1 GPU KV Cache"] <--> HA["L2 Host KV Cache"]
        HA <--> CA["HiCache Adapter + C++ Cache Client"]
    end
    subgraph WB["SGLang Worker B"]
        GB["L1 GPU KV Cache"] <--> HB["L2 Host KV Cache"]
        HB <--> CB["HiCache Adapter + C++ Cache Client"]
    end

    M["Master Server<br/>全局目录 · 节点 · 资源调度"]
    CA <-->|gRPC 控制消息| M
    CB <-->|gRPC 控制消息| M

    subgraph SA["Storage Server 1"]
        A1["C++ TCP 服务端 / Cache Manager"]
        A1 --> AR["DRAM Block Pool"]
        AR <--> AD["SSD Backend"]
        A1 --> AD
    end
    subgraph SB["Storage Server 2"]
        B1["C++ TCP 服务端 / Cache Manager"]
        B1 --> BR["DRAM Block Pool"]
        BR <--> BD["SSD Backend"]
        B1 --> BD
    end

    M <-->|节点注册、心跳、状态更新| A1
    M <-->|节点注册、心跳、状态更新| B1

    CA <-->|异步 TCP 数据传输| A1
    CA <-->|异步 TCP 数据传输| B1
    CB <-->|异步 TCP 数据传输| A1
    CB <-->|异步 TCP 数据传输| B1
~~~

Transfer Engine 是客户端和各存储节点共同使用的 C++ 传输模块。Master 接收元数据及控制请求，KV Cache 数据直接传输到选定的 Storage Server。

### 3.1 与缓存层级的对应关系

| 缓存层 | 归属 | 职责 |
|---|---|---|
| L1 | SGLang | GPU 上正在使用的 KV Page 及前缀缓存 |
| L2 | SGLang HiCache | 本地 CPU Host Pool、缓存搬运及预取 |
| L3 | 本项目 | 远程共享缓存池，跨推理实例保存与复用 KV Page |
| L3 内部热层 | 各 Storage Server | DRAM 内存池 |
| L3 内部冷层 | 各 Storage Server | SSD 固定块存储 |

SGLang 负责模型执行、Continuous Batching、Prefix Cache、L1/L2 调度和 Pinned Memory。项目通过 HiCache Storage Adapter 消费或填充框架提供的 Host Buffer，关注 L2 与 L3 之间的传输和 L3 内部存储。

初版使用单 Master、单副本、普通 TCP 网络、相同模型和 TP=1 的推理实例，减少并行布局兼容带来的复杂性。Master 与多个 Storage Server、DRAM + SSD 是正式项目范围。PD 分离、多副本、vLLM 适配属于后续扩展。

## 4. 技术选型

| 模块 | 技术栈 |
|---|---|
| 核心语言 | 现代 C++20，必要的 Python |
| 构建 | Linux、CMake、GCC/Clang |
| 控制平面 | gRPC、Protobuf |
| 数据平面 | Boost.Asio、TCP、异步 I/O |
| 并发与内存 | RAII、Mutex、Atomic、线程池、Free List、Hash Map、LRU |
| SSD | Linux 文件 I/O，固定大小槽位，pread/pwrite，独立 I/O 工作线程 |
| Python 绑定 | pybind11 |
| 推理框架 | SGLang HiCache 自定义外部存储后端 |
| 性能工具 | perf、GDB、必要的 Sanitizer、SGLang benchmark，Nsight Systems 按 GPU 问题选用 |
| 版本管理 | Git |

选择成熟基础库处理 RPC、异步网络和 Python 绑定。控制平面使用少量清晰的 RPC 消息，数据平面使用简洁、带长度及请求标识的二进制协议。提升性能时先做基线和 Profiling。

## 5. 模块职责与代码参考

### 5.1 Framework Adapter

实现 SGLang HiCache 的外部存储接口，通过 pybind11 调用 C++ Cache Client。根据选定的 SGLang release 核对实际接口、参数与控制器调用链。

- 提供单块/批量 get、set、exists 等框架所需接口，按接口合同返回命中和失败信息。
- 适配 Host KV Page 的布局、大小、dtype 和有效 Buffer 生命周期。优先使用 Host Buffer 直接填充读取结果，减少额外用户态复制。
- 确认 batch_exists 等前缀查询的语义，处理连续前缀命中。实际获取时仍检查每块状态，失败按 SGLang 合法的缓存 miss/重算路径处理。
- 保证批量写入完成通知和实际数据发布一致，适配层保活传入的 Tensor/Buffer 直到异步 I/O 完成。
- 初版支持相同模型版本、dtype、page size、layout 和 TP=1；缓存标识使用框架提供的合法前缀标识并附带必要的模型和格式命名空间。由 SGLang 负责前缀匹配、模型计算和 GPU 搬运。

重点参考 SGLang 的 HiCacheStorage、BackendFactory、Cache Controller 和现有 Mooncake adapter。

- [HiCacheStorage 接口](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/hicache_storage.py)
- [Storage Backend Factory](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/storage/backend_factory.py)
- [Cache Controller](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/cache_controller.py)
- [Mooncake Storage Adapter](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/mem_cache/storage/mooncake_store)

### 5.2 Cache Client

C++ SDK 提供 put/get/exists 和相应批量接口，与上层推理框架解耦。

- 向 Master 查询元数据或申请写入，按存储节点将批量任务分组。
- 复用到对应节点的连接，提交异步数据传输并聚合完成状态。
- 管理在途任务、Buffer 所有权、超时、取消和失败返回。
- 对相同缓存 key 支持合理的重复请求及重试语义。读取命中后遇到淘汰或节点故障时，将结果报告成 miss/失败供上层处理。

参考 [Mooncake C++ Store Client](https://github.com/kvcache-ai/Mooncake/blob/main/mooncake-store/src/client_service.cpp) 与 [nano-mooncake StoreClient](https://github.com/chenwenxiaolive/nano-mooncake/blob/master/mooncake_store.py)。

### 5.3 Master Server — 分布式重点

Master 管理全局对象目录和逻辑存储资源，存储节点管理本地字节数据与内存/磁盘槽位。

| 组件 | 职责 |
|---|---|
| Metadata Manager | key 到节点 ID、对象版本及状态的映射 |
| Node Manager | 节点注册、地址、可用容量、心跳、节点失效 |
| Allocator / Placement Policy | 选择存储节点，考虑容量与待完成的分配，支持基本负载分布 |
| Object Lifecycle | 预留、写入完成后发布、淘汰、失败清理 |

首版采用中心化元数据和简单容量感知分配。Master 只保存位置信息和控制状态，节点内部 DRAM/SSD 位置由 Storage Server 管理。节点正常工作时可贡献不同容量。最终实现 Master + 至少两个可独立启动的 Storage Server。

核心写入语义采用两阶段流程。Master 分配目标节点和预留标识，Storage Server 完整收到并校验数据后提交完成状态，Master 将该 key 发布为可查询。并发事务通过对象版本/预留标识约束，失败的预留超时释放，重复提交保持幂等。节点故障后 Master 将相关索引失效，缓存由推理框架从模型计算恢复。

数据节点只接受服务合同中有效的 key/预留标识及长度，Master 与节点使用可明确验证的状态协议。缓存故障恢复应保证正确返回完整对象或 miss。单 Master 重启允许进入冷缓存重新注册的简化恢复流程。

参考：

- [Mooncake 架构及控制/数据平面](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/architecture.md)
- [Mooncake Store 的 Master、Buffer Allocator 与对象管理](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/store/mooncake-store.md)
- [nano-mooncake MasterService 与两阶段 Put](https://github.com/chenwenxiaolive/nano-mooncake/blob/master/mooncake_store.py)

### 5.4 Transfer Engine — 通信重点

负责从客户端 Host Buffer 向 Storage Server 传输 KV Page，以及反向读取数据。

- 使用 Boost.Asio 的异步 TCP 连接与读写接口处理多客户端并发，充分利用 llfcchat 的网络知识。
- 协议支持批量操作、请求标识、消息长度和明确的响应状态，校验合法长度及对象身份，处理完整消息、分段读取、连接关闭和超时。
- 维护持久连接，合理限制队列与在途字节数。网络请求持有数据对象直到 I/O 完成，保证异步生命周期安全。
- 在可复现基线上研究直接在持有的 Buffer 中接收/发送、批量 I/O、读写调度与连接复用带来的收益。普通 TCP 的内核数据复制仍属于传输成本。
- 用前台读取和后台写回混合负载衡量 P99，只有实际观测到相应瓶颈才进行优先级等针对性优化。

参考：

- [Mooncake Transfer Engine 设计](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/index.md) 与 BatchTransfer 思想
- [nano-mooncake TransferEngine](https://github.com/chenwenxiaolive/nano-mooncake/blob/master/transfer_engine.py)
- [llfcchat](https://github.com/secondtonone1/llfcchat) 中的 Asio TCP、会话、异步回调和并发服务实现
- [InfiniStore](https://github.com/bytedance/InfiniStore) 的 C++ 存储服务及 TCP/RDMA 实现

### 5.5 Storage Server — 存储重点

独立维护本节点的 Cache Manager、内存池、LRU、SSD Backend 和本地元数据。

- 预分配 DRAM Memory Pool，将固定大小 KV Page 分配到 Block 槽位中，使用 Free List 管理空闲块，确保容量有界。
- 通过 Hash Map 索引 key，LRU 维护冷热顺序。首次实现使用易理解的锁粒度，按照实测竞争程度考虑分片优化。
- 使用 RAII Handle 或等价的明确所有权机制管理读取中的对象。正在写入、读取或迁移的缓存块在操作完成前保持有效。
- 写入完整后才能公开对象。淘汰、超时和连接失败时回收资源。最终淘汰通知 Master，使用对象版本处理滞后通知，避免误删新对象。
- Master 依据节点注册和心跳组织集群，读写时再以节点当前对象状态为准，保证缓存安全和正确。

参考：

- [InfiniStore 设计与内存池](https://github.com/bytedance/InfiniStore/blob/main/docs/source/design.rst)
- [Mooncake Store 的 Buffer Allocator](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/store/mooncake-store.md)
- [LMCache Memory Management](https://github.com/LMCache/LMCache/blob/dev/lmcache/v1/memory_management.py)
- [CacheLib Item 与 Read/Write Handle](https://cachelib.org/docs/Cache_Library_User_Guides/Item_and_Handle/)
- CUDALM-Core 的 BlockManager 与 PagedKvPool

### 5.6 SSD Backend — 简化实现

每个节点支持 DRAM 热层和简单的 SSD 冷层，扩展总体缓存容量。

- 采用配置化容量的预分配数据文件，以固定大小槽位和偏移组织 KV Page。索引记录对象当前存储介质及位置。
- DRAM 容量不足时，根据 LRU 将可淘汰的冷页写入 SSD；完整写入后才切换位置、回收 DRAM 槽位。
- SSD 读取由独立 I/O 工作线程完成，命中后在容量允许时简单提升至 DRAM；容量不足时允许读取至必要的临时 Buffer 并返回。
- SSD 满时执行简单的冷数据淘汰。处理文件 I/O 的短读、短写和错误，保持已发布对象状态与数据一致。
- 第一版 SSD 作为有界、可重算的冷缓存。重启可重新开始缓存，持久化目录恢复属于更高要求。

参考 [Mooncake SSD Offload](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/deployment/mooncake-store-deployment-guide.md)、[LMCache 本地存储](https://docs.lmcache.ai/kv_cache/storage_backends/local_storage.html)、[FlexKV 存储与传输](https://github.com/taco-project/FlexKV)。

## 6. 核心数据流

~~~mermaid
sequenceDiagram
    participant S as SGLang / Client
    participant M as Master
    participant N as Storage Server
    S->>M: 申请写入 key 与大小
    M-->>S: 目标节点及预留标识
    S->>N: TCP 传输 KV Page
    N->>N: 分配、完整写入、验证
    N->>M: 确认完成并提交
    M-->>N: 发布位置元数据
    N-->>S: 写入成功
    S->>M: 批量查询前缀块
    M-->>S: 可用节点与对象位置
    S->>N: 读取对应块
    N-->>S: DRAM 或 SSD 数据
    S->>S: 填充 Host Buffer，框架恢复 GPU KV
~~~

当推理实例 A 完成请求并写入可复用 KV Page 后，实例 B 收到包含相同前缀的独立请求，可以查询外部 L3、加载完整命中前缀并计算剩余输入。正在 Decode 的 KV Cache 由推理框架保留在 GPU。缓存命中且加载时间低于重算等条件下有机会降低 TTFT。

## 7. 开发环境与 Git 工作流

主环境使用已决定的 qwen38-vllm SSH 环境。2026-12-01 只读检查发现该环境为 Ubuntu 24.04、64 个逻辑 CPU、377 GiB 系统内存、双 RTX 3090 24GB，GCC 13.3、CMake 4.2.3、Python 3.12、NVIDIA Driver 570.172.08。可用资源和软件版本会变化，启动时复核。曾检查到 /root 与 /workspace 属于容器 Overlay 文件系统，应确认个人可写的持久化目录；已有挂载用途须根据环境确认。

- 重视 Git 持久化。在 qwen38-vllm 下选择独立项目目录并初始化或使用用户已经建立的独立仓库。使用同一 Git remote 进行各设备同步，结合实际仓库设置分支，不依赖容器内部未提交文件长期保存成果。
- Windows 本机（RTX 5060 Ti 16GB）用于代码阅读、Git 同步及文档。laptop（RTX 4060 8GB、WSL2 Ubuntu 20.04）用于后续跨机器 Storage Server 及传输验证。
- 前期用 qwen38-vllm 单机多个进程启动 Master 和两个存储节点；真实推理验证使用两张 3090 各运行独立相同模型的 SGLang Worker，固定 TP=1，选择合适大小的 Qwen 等模型。后续把存储节点放到其他设备测跨机器网络。
- SGLang 使用独立 Python 虚拟环境或独立容器。核对驱动支持的 CUDA 与 SGLang/PyTorch/Kernel 版本，先完成小模型 Smoke。当前 SGLang 官方最新安装方案已要求 CUDA 13，0.5.19 CUDA 12 系列可作为兼容候选，实际以所选版本的文档和 Smoke 结果为准。已有 vLLM 模型部署环境应保持可用。[SGLang 官方安装说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/get-started/install.mdx)
- 在 qwen38-vllm 上，模型权重统一存入 `/opt/data/private/models/<模型名>`。SGLang 与 P/D 示例共用项目根目录下的 `.venv`，VS Code 工作区使用同一解释器。新设备按 [M4 环境步骤](docs/M4.md) 在项目根目录重建。
- CPU 核心模块在无 GPU 依赖下可构建和运行。SSD 功能测试可以先用本地文件，性能报告需核对文件系统和真实存储介质。单机 Loopback 数据与跨设备网络数据分别记录。
- 每个里程碑进行小步 Git 提交，保留可复现代码与必要实验摘要。开始修改前检查 git status，按用户已有流程同步。已有 remote 时按约定推送；如 remote 尚未配置，先保存本地 Git 提交并根据用户仓库配置完成同步。构建目录、模型权重、虚拟环境、缓存文件、临时压测大数据等加入 .gitignore。

开发参考代码可使用 Git 拉取到独立参考目录。原项目本体可以通过用户自己的 GitHub 仓库访问，Windows 参考路径为 D:/Resume/project/cudalm-core 和 D:/Resume/project/nibblelinear。参考代码与项目源码的引用关系在 README 中记录。

## 8. 工程组织与复杂度原则

建议目录如下，实际按需要逐步建立。

~~~text
KVFabric/
  CMakeLists.txt
  README.md
  include/kvcache/          # 对外接口和主要类型
  src/
    memory/                # DRAM Block Pool
    storage/               # Cache Manager、LRU、SSD
    transport/             # TCP 数据平面
    master/                # 控制平面、目录、分配和节点管理
    client/                # C++ Client SDK
    server/                # Storage Server 入口
  proto/                   # 控制平面 RPC 合同
  python/                  # pybind11 与 SGLang Adapter
  tests/                   # 集中维护的少量核心测试/集成验证
  benchmarks/              # 统一压测入口与必要结果摘要
  docs/                    # 架构、开发指南、源码导读和性能记录
~~~

原则：

- 参照 nano-vLLM，把核心调用链保持清晰。按业务职责划分模块，优先采用组合、明确所有权和直观控制流。
- 代码规模随已确定的功能范围自然增长。完整性、正确性、清晰可读与可维护性优先，源码行数仅作为观察指标。每个里程碑关注重复逻辑、不必要的模块和阅读成本，允许依据实际需求增加必要的实现、异常处理和关键验证。严禁为了减少行数而压缩代码、削弱功能或简化必要的状态与资源管理。
- 严禁无必要的抽象、接口层级、模板技巧、复杂框架、自研通用工具库或新增与目标无关的功能。先实现简单且完整的路径，逐步优化真实瓶颈。
- 文件名、类型、方法、变量命名准确表达职责。统一命名风格，头文件声明与实现边界合理，依赖方向清晰，接口精简。注释主要解释关键不变量、资源所有权和异步时序。
- 优先使用现有库和参考实现中的成熟机制。避免在项目源码中重复粘贴整个大型仓库或引入不需要的模块。对源码复用遵守许可证，记录来源、commit 及本项目改动。两个 nano-mooncake 仓库公开目录中暂未发现明确的许可证文件，先作为学习资料理解设计。
- 文档保持少而实用，README 负责快速启动，设计文档负责理解架构，进度和性能记录集中更新。
- 避免重演 CUDALM-Core 中测试、Fixture、报告和辅助脚本数量过多导致阅读成本过高的问题。

### 测试与验证约定

用足够覆盖关键正确性的最少测试完成验证。测试服务于功能正确性和求职项目的可复现证据，严格控制测试数量及基础设施复杂度。

- 一个小型核心单元测试集合，验证内存池耗尽与回收、LRU、并发读写、读取期间的对象生命周期，包含必要的失败和边界情况。
- 一个可复用的集成测试入口，启动 Master、两个 Storage Server 和客户端，验证批量数据往返、重复 key、节点离线及失效处理；SSD 阶段增加冷数据迁移和读取校验。每个阶段扩充同一入口中有实际必要的案例。
- 一个真实 SGLang Smoke 和一个复用的 Benchmark 入口，验证跨实例命中、正确缓存恢复和实际推理效果。阶段优化按需增加针对性回归检查。
- ASan/TSan 等用于诊断实际内存或并发问题，必要时在小型测试集上运行。保持 Benchmark 与正确性测试职责明确。
- 严禁为每个实现细节创建独立测试工程、冗长 Fixture、自动生成大量变体、重复压测脚本或复杂的验收编排。以真实回归风险、实际开发价值和可验证功能为增量测试依据。

## 9. 里程碑开发路线

按顺序逐步完成。一项功能理解并验证后再扩大范围。

| 阶段 | 内容与完成标准 | 学习源码重点 |
|---|---|---|
| M0 | 环境与 Git 初始化，确定依赖版本、参考仓库和项目布局；独立 C++20/CMake 工程可编译 | Mooncake 和 nano-mooncake 的整体架构；已有项目源码 |
| M1 | 实现固定块内存池、Cache Manager、LRU、资源句柄和容量限制；能在单进程读写及回收 | CUDALM-Core BlockManager、Mooncake Buffer Allocator、InfiniStore、LMCache |
| M2 | 实现 Boost.Asio TCP C++ Client/Server、批量传输、连接复用和生命周期管理；多客户端读写正确 | llfcchat、nano-mooncake TransferEngine、Mooncake TCP Transport |
| M3 | 实现独立 Master 与两个或更多 Storage Server、gRPC 控制消息、节点注册/心跳、目录、资源分配与提交状态；多节点部署及基本失效正确 | Mooncake Store Master/Client、nano-mooncake Store 和元数据服务 |
| M4 | 实现 pybind11 与 SGLang HiCache Adapter。两个相同模型实例实际通过 L3 共享前缀缓存，验证生成正确性和命中 | HiCacheStorage、BackendFactory、Cache Controller、Mooncake Adapter |
| M5 | 为 Storage Server 增加简单 SSD 层，完成冷数据迁移、命中读取以及容量控制 | Mooncake SSD Offload、LMCache Local Storage、FlexKV |
| M6 | 在有真实意义的负载上完成基线、Profiling、针对性优化，形成可复现性能记录与简历素材 | 成熟实现的批量传输、缓存管理、读写调度和实验设计 |

各阶段结束维护少量 Git 提交和一份集中进度记录。用户可以按代码导读逐层消化，必要时要求 Agent 讲解某个模块、追踪函数调用和复现关键测试。

### 9.1 基线和优化优先级

首先完成核心机制，然后针对测得的瓶颈选择少量可验证的改进。

1. 异步 TCP 批量传输与连接复用，测单块对比批量的 P50/P99、带宽与 CPU 开销。
2. DRAM 固定块内存池、所有权及并发索引，测分配/回收成本、并发吞吐、锁竞争、内存占用。
3. 混合读写情况下的前台读取尾延迟，按确实观测到的竞争问题调整在途限额和读写调度。
4. 分布式分配及各节点的负载分布，验证增加 Storage Server 后的容量及并发传输效果。
5. DRAM + SSD 条件下的缓存命中、读写成本及容量收益。

优先选 1～2 个最有收益的具体瓶颈深入优化，避免相同阶段同时尝试大量机制。对每项优化保留一个基线和对应变更，记录失败尝试时只留下有助于理解的简短结论。

### 9.2 正式验收和简历证据

- 必备功能是两个以上独立 Storage Server，一个 Master，控制和数据平面分离，C++ 客户端并发读写，有界 DRAM 池和简单 SSD 层，以及 SGLang L3 适配。
- 跨实例实验使实例 A 完成请求并明确确认 L3 写入，另一个兼容配置的实例 B 在 L1/L2 未命中相应前缀的条件下请求共同前缀。核对缓存恢复、输出数值/生成结果、实际命中的外部块及 TTFT。
- 对比 SGLang 的原生 L1/L2、SGLang + 自研 L3。条件允许时使用同一固定版本及相同模型、负载、缓存容量对比 Mooncake TCP；结果说明是 Loopback 还是实际跨设备传输。若基线运行受环境限制，记录限制并完成已可验证的比较。
- 指标以有效吞吐、传输延迟 P50/P99、缓存命中率、峰值内存、TTFT、Tokens/s 为主。区分微基准与端到端，固定模型、dtype、并发、输入/输出长度、缓存大小、硬件和测量口径。实际结果有性能退化时如实记录。
- 简历可以体现分布式资源管理、控制与数据平面分离、C++ 异步网络和并发生命周期、内存/SSD 分层与 SGLang 集成。具体性能数值必须来自真实可复现实验。

## 10. 后续扩展（按优先级）

核心项目完成后，根据时间和兴趣选择。

| 扩展 | 内容 | 主要学习目标 |
|---|---|---|
| P1 多副本与热点负载均衡 | 在 Master 中扩展 key 到多个节点副本；先支持少量固定副本和读取位置选择，再研究热点复制，副本失败返回其他可用副本 | 分布式存储、资源调度、故障处理与读负载均衡 |
| P1 vLLM Adapter | 复用 C++ SDK，通过 vLLM 的分层缓存扩展接口接入；核验兼容版本和缓存布局 | 框架无关的数据平面、框架二次开发 |
| P2 Prefill/Decode 分离 | 在条件允许时复用 Transfer Engine，研究两个独立 P/D Worker 的缓存直接交接以及 TTFT/ITL | 分布式推理、计算与通信重叠 |

多副本参考 [Mooncake 热点副本 RFC](https://github.com/kvcache-ai/Mooncake/issues/3388)。vLLM 可参考 [OffloadingConnector / SecondaryTierManager](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/)。PD 分离参考 [SGLang PD Disaggregation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx)。PD 扩展需要专门的请求交接与 KV 缓冲区生命周期协议，原有 L3 读写接口要作为已有基础来复用。

项目维持学习型定位。RDMA、多 Master HA、Raft、复杂持久化恢复、异构硬件适配等属于未来有明确需求时才考虑的长期选项。

## 11. 参考材料索引

| 来源 | 建议重点阅读 | 本项目对应 |
|---|---|---|
| [Mooncake](https://github.com/kvcache-ai/Mooncake) | mooncake-store、mooncake-transfer-engine、官方架构文档。优先参考经典 C++ Store 与 TCP 数据路径 | Master、存储、Transfer Engine、控制/数据平面分离 |
| [nano-mooncake（chenwenxiaolive）](https://github.com/chenwenxiaolive/nano-mooncake) | transfer_engine.py、mooncake_store.py、metadata_server.py、nano_store_connector.py | 轻量架构提炼，理解 Master 与客户端如何协作 |
| [nano-mooncake（BokaiGuo）](https://github.com/BokaiGuo/nano-mooncake) | store.py、transfer、scheduler、runtime 的机制及实验 | 读写生命周期、缓存复用与实验参考 |
| [InfiniStore](https://github.com/bytedance/InfiniStore) | src、TCP 服务、内存池、设计文档 | C++ Storage Server 与内存管理 |
| [LMCache](https://github.com/LMCache/LMCache) | memory_management.py、storage_backend、对象生命周期、Native Storage Backends | 分层缓存和 Buffer 管理 |
| [SGLang](https://github.com/sgl-project/sglang) | HiCacheStorage、Cache Controller、Storage Backend Factory、Mooncake Adapter | Framework Adapter、真实推理验证 |
| [llfcchat](https://github.com/secondtonone1/llfcchat) | HTTP/TCP Server、Asio、gRPC、会话与线程管理 | 异步通信与 RPC |
| [CUDALM-Core（用户已有项目）](https://github.com/trump253/cudalm-core) | include/cudalm/paged_kv_pool.h、src/runtime/block_manager.cpp、src/kernels/paged_kv_transfer.cu、docs/guides/m8-serving/engine-overview.md | Block 分配与资源生命周期、Paged KV 数据布局 |
| [NibbleLinear（用户已有项目）](https://github.com/trump253/NibbleLinear) | csrc/bindings.cpp、python/nibblelinear/custom_ops.py、docs/PERFORMANCE.md | C++/Python 绑定、Benchmark 验证方法 |
| [CacheLib](https://github.com/facebook/CacheLib) | Item/Handle、缓存生命周期、DRAM/SSD 设计 | 缓存索引与内存管理 |
| [FlexKV](https://github.com/taco-project/FlexKV) | StorageEngine、GlobalCacheEngine、TransferEngine | 简化 SSD 层、分层存储 |

开发开始时固定实际参考的 commit 或 release。优先阅读小型实现，再定位成熟仓库中的对应源码和真实接口。源码参考与迁移应保持原有许可证及归属。

## 12. 开始本项目的 Prompt

将本文件附给新的开发会话，并发送下面的 Prompt。

~~~text
请在 SSH 主机 qwen38-vllm 的 Ubuntu/Linux 环境中启动 KVFabric（轻量级分布式 KV Cache 存储与传输系统）项目。先完整阅读随消息附上的《KVFabric 开发指南》，将其作为本项目的长期开发约定。若当前会话运行在本机，使用已配置的 SSH 别名 qwen38-vllm 进入开发环境。

我是计算机硕士，做过 CUDALM-Core（C++17/CUDA 原生推理引擎）、NibbleLinear（W4A16 CUDA 算子）和 llfcchat 学习项目，已有 C++、网络、CUDA、Paged KV、推理及性能分析基础。本项目同时面向 C++ 系统开发和 AI Infra 求职。目标是参考 Mooncake、nano-mooncake、InfiniStore、LMCache、SGLang 等的核心实现，建设类似 nano-vLLM 的独立、完整、可读、可维护的项目。

你负责源码阅读与参考提炼、代码开发、构建、必要验证及性能优化，我负责理解消化、审查与把控方向。每个阶段完成后留下简短的源码导读和实际验证结果，讲清设计取舍、数据流、资源生命周期与关键代码。优先阅读真实参考实现，按照文档的模块映射借鉴，并记录来源。允许复用的代码保留许可证和归属。

技术路线已确定：SGLang HiCache 接入、Python/pybind11 适配、C++20、CMake、gRPC/Protobuf 控制平面、Boost.Asio 异步 TCP 数据平面、单 Master 与多个 Storage Server、每节点 DRAM 内存池以及简化的 SSD 冷数据层。控制与数据平面分离是重点。先完成主线，后续扩展热点多副本与读取负载均衡、vLLM Adapter、PD 分离。

严格控制不必要的项目复杂度。代码行数仅作为观察指标，完整性、正确性和可维护性优先，按实际需要实现必要功能。严禁过度架构、过度抽象、过度测试、无必要的脚本与报告膨胀。保持文件、接口、变量命名及资源所有权清晰。以关键正确性、可构建、端到端功能和可复现性能证据作为验收依据。用 Git 维护进度，便于我在多台设备同步。保持现有 vLLM 环境可用，SGLang 使用独立、与远程驱动兼容的环境。

请直接开始 M0 和 M1。先核对当前目录、Git 状态、可用持久化空间、编译工具链、Python/CUDA/驱动及可访问的参考代码，确认独立项目目录和依赖方案。然后建立尽量小的 CMake/C++20 工程，阅读 Mooncake Store、InfiniStore、LMCache 的相关实现及 CUDALM-Core 的 BlockManager/Paged KV 设计，完成第一版固定块内存池、缓存索引、引用生命周期、LRU 和容量控制。使用少量针对关键不变量的测试验证核心功能，提供实际构建及运行命令、源码导读和 Git 状态。后续按指南逐阶段推进，遇到具有实质影响的架构调整、环境限制或性能问题时及时与我沟通。
~~~
