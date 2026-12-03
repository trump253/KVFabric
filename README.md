# KVFabric

KVFabric 为推理进程提供共享 L3 缓存。单 Master 通过 gRPC 管理节点、对象目录、预留和提交。KV 页在客户端和 Storage Server 之间直接通过 Boost.Asio TCP 传输。每个节点有独立的固定块 DRAM 池，可选固定槽位冷文件。开发约定与各阶段验收条件见[《KVFabric 开发指南》](KVFabric-开发指南.md)和[《KVFabric 扩展开发指南》](KVFabric-扩展开发指南.md)。

## 构建与运行

在 Ubuntu 上安装 C++20 工具链和依赖。Python 绑定只需要 CPython 开发头和 pybind11，编译及集群测试可在 CPU 机器上完成。

```sh
apt-get install --no-install-recommends cmake ninja-build g++ libboost-dev libgrpc++-dev libprotobuf-dev protobuf-compiler protobuf-compiler-grpc python3-dev pybind11-dev
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DKVFABRIC_BUILD_PYTHON=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

**运行集群。** 以下三个常驻命令分别在三个终端执行，在第四个终端读写一页。停止时在服务端终端按 Ctrl+C。

```sh
build/kvfabric_master 127.0.0.1:7500
build/kvfabric_server 127.0.0.1 7401 4096 64 --master 127.0.0.1:7500 --node a
build/kvfabric_server 127.0.0.1 7402 4096 64 --master 127.0.0.1:7500 --node b
```

```sh
PYTHONPATH=build/python python3 - <<'PYTHON'
from kvfabric_native import ClusterClient
c = ClusterClient("127.0.0.1:7500")
page = bytes(range(256)) * 16
assert c.put_many(["demo"], [page]) == [True]
out = bytearray(4096)
assert c.get_into(["demo"], [out]) == [True] and out == page
PYTHON
```

## 阶段与学习入口

| 阶段 | 跟读路径与实验证据 |
| --- | --- |
| M1–M2 | 从慢读者测试跟到发送完成和槽位回收。[联合走读](#m2-数据平面与-m1-联合走读) |
| M3 | 预留、TCP PUT、版本化提交、掉线失效。验证 32:64 槽的两节点分配和逐字节回读。[控制面](docs/M3.md) |
| M4 | 两个独立 SGLang TP=1 进程共享 Qwen3.5 全注意力 K/V 和线性注意力检查点。[HiCache 与实测](docs/M4.md) |
| M5 | DRAM 页降级、冷文件短写、读提升与最终淘汰。[节点分层存储](docs/M5.md) |
| M6 | 追踪一个 Python Host Buffer 的所有权，再重做五轮前后对照。[开发导读](docs/M6.md) · [性能与优化记录](docs/performance.md) |
| 扩展一 | 热读触发双副本、轮转选择、同次读取故障回退。[热点副本](docs/replication.md) |
| 扩展二 | vLLM CPU offload 槽与多个独立 Engine 的远端命中。[vLLM 接入](docs/vLLM.md) |
| 扩展三 | 两个独立的 Transformers P/D 进程移交 Qwen3.5 混合缓存，校验完整后 ACK。[初版交接](docs/pd-handoff.md) |
| M7 | qwen38 与 moss 的直接私网部署，四种拓扑的 C++ 基线、节点失效及 SGLang 远端命中。[两机复现](docs/M7.md) |
| M8 | 从每会话 strand、分片 LRU 和 SDK 连接池追到多核扩展、背压及尾延迟。[并发与实测](docs/M8.md) |
| M9 | 按实际 KV/GDN 恢复成本选择读取或重算，对比原生、固定阈值和默认 L3。[成本调度](docs/M9.md) |
| M10 | TCP/SHM 批传输、页锁定 Host Tensor、同机双卡及 3090 → 2080 Ti 的直接 P/D。[数据生命周期与实验](docs/M10.md) |
| M11 | 持久 POSIX 共享池、CUDA 注册与分块流水线、跨机持久 TCP、Storage 大页 PUT 直收与 NUMA。[V2 源码、复现与实测](docs/M11.md) · [开发指南](KVFabric-M11-TransferEngineV2-开发指南.md) |

**学习顺序。** 先运行 `ctest --test-dir build -R 'storage|transport' -V`，在 `test_slow_reader` 中找到谁持有最后一个块句柄，再运行 `ctest --test-dir build -R cluster -V`。沿 M3 的 `Locate → TCP PUT → COMMIT` 解释 Master 在哪个时刻允许另一个客户端读取。最后对照 M4 的模型输出和 M6 的数据路径，区分页传输耗时和首 token 延迟。

### Git 与多设备同步

首次同步执行 `git clone https://github.com/trump253/KVFabric.git`。已有工作副本可在 `main` 上执行 `git pull --ff-only`。本机私有 NFS 的 `/opt/data/private/kvfabric-snapshots/KVFabric.bundle` 保存离线快照，可用 `git clone -b main /path/to/KVFabric.bundle KVFabric` 恢复。模型、Python 环境和编译产物在各台机器分别准备。

### 独立存储节点

要手动跑一次往返，在一个终端启动每页 4 字节、共两个槽位的节点。

```sh
./build/kvfabric_server 127.0.0.1 7400 4 2
```

在另一个终端从仓库根目录执行。服务端看到的是二进制页，`cmp` 会比较包括零字节在内的全部内容。实验结束后在服务端终端按 Ctrl+C。

```sh
sample_dir=$(mktemp -d)
printf 'K\0V1' > "$sample_dir/in"
./build/kvfabric_client 127.0.0.1 7400 put prefix/a "$sample_dir/in"
./build/kvfabric_client 127.0.0.1 7400 get prefix/a "$sample_dir/out"
cmp "$sample_dir/in" "$sample_dir/out"
rm -r "$sample_dir"
```

一次命令可带多组 `KEY FILE`，或用 `exists KEY [KEY ...]` 查询。结果按请求顺序输出。退出码 0 表示全部成功（含重复写），2 表示至少一项 miss 或业务失败，1 表示参数、文件或传输错误。C++ 程序可保留同一个 `TcpClient` 跨批复用连接。[SDK 接口](include/kvcache/tcp_client.h)

### VS Code Remote

在远程窗口打开仓库根目录。Python 扩展默认使用项目的 `.venv`。若状态栏仍显示旧解释器，运行「Python: Select Interpreter」选择 `.venv/bin/python`。若 CMake 的「配置」显示「未选择工具包」，点这一行选本机 GCC，保留 `Debug`。生成目标选 `all`。测试视图中的 `storage` 运行 M1 单元测试，`transport` 会启动并回收 M2 的服务端进程。测试视图中的 `cluster` 覆盖目录、多副本和冷层。启动目标选 `kvfabric_server` 可手动启动默认节点。IDE 的编译数据库在 `build-vscode/`，命令行 Release 构建使用 `build/`。[工作区配置](.vscode/settings.json)

## M0 环境与依赖

2026-12-01 在本机 Ubuntu 24.04.4 上核对。

| 项目 | 本机结果 |
| --- | --- |
| 工具链 | GCC 13.3、CMake 4.2.3、Ninja 1.13.0、Git 2.43、Python 3.12.3 |
| 计算资源 | 64 个逻辑 CPU、377 GiB 内存、2 张 RTX 3090（各 24 GiB），NVIDIA 驱动 570.172.08、`nvcc` 12.8.93 |
| 工作区 | `/root/KVFabric` 是独立项目目录，与 `/workspace` 同处容器 overlay，可用约 260 GiB |
| 挂载存储 | `/opt/data/private` 是可写 NFS 挂载，卷可用约 102 TiB。个人配额及数据保留期有待确认 |

M2 的普通 TCP 使用 Boost 1.83.0 的 Asio 头文件，已验证 CMake 目标 `Boost::headers` 和 `Threads::Threads`。M3 使用 gRPC C++ 1.51.1 和 Protobuf 3.21.12。在 Ubuntu 24.04 上用管理员权限安装这两阶段的开发库和代码生成器。

```sh
apt-get install --no-install-recommends libboost-dev libgrpc++-dev libprotobuf-dev protobuf-compiler protobuf-compiler-grpc
dpkg -L libboost1.83-dev libgrpc++-dev libprotobuf-dev
pkg-config --modversion grpc++ protobuf
protoc --version
```

本机的 C++ 头文件分别在 `/usr/include/boost/`、`/usr/include/grpcpp/` 和 `/usr/include/google/protobuf/`。gRPC、Protobuf 共享库在 `/usr/lib/x86_64-linux-gnu/`，两个生成器在 `/usr/bin/`。

**依赖验证（2026-12-01，本机 TCP 回环）。** GCC 13.3 / C++20，临时工程分别验证了传输和 RPC。

- Asio 连续跑 3 轮，每轮 4 个客户端各复用一条连接。累计 48 个完整帧逐字节一致，覆盖 1 字节到 1 MiB 及拆分发送。另有 3 次发送方声明 128 字节、仅发送 19 字节就关闭写端，接收端均识别出不完整帧。
- gRPC 用 `protoc` 和 `grpc_cpp_plugin` 从 `.proto` 生成 C++ 桩，客户端与服务端分进程运行。3 轮中每轮 8 个线程共享 channel，各发 32 次，累计 768/768 次响应的 ID 与二进制字段匹配。50 ms 截止时间均触发 `DEADLINE_EXCEEDED`，服务退出后使用原 channel 均返回 `UNAVAILABLE`。

SGLang 和 P/D 示例共用仓库根目录的 `.venv`，在项目终端运行 `source .venv/bin/activate` 即可使用。vLLM 示例使用本机已有的 `/usr/bin/python3`。权重统一放在 `/opt/data/private/models/`，双卡验证使用其中的 `Qwen3.5-0.8B` 和 `Qwen3.5-9B`，该目录还存有 `Qwen3.8-27B-GPTQ-8bit`。M4 使用 Ubuntu pybind11-dev 2.11.1、SGLang 0.5.10 和 PyTorch 2.9.1+cu128。[环境重建与启动参数](docs/M4.md)

M5 使用 Linux 的 `posix_fallocate`、`pread`、`pwrite`。

### M0 复盘问题

1. 一次跨节点的 KV Page 读取，哪些字节经过 Master，哪些字节直接从存储节点返回？
2. 如何用快速构建命令确认纯 CPU 的 Storage Server 核心可独立编译？
3. 容器重建后，哪些项目文件可以从同一 Git remote 恢复，哪些需要在目标机重新生成？

## M1 源码导读

一次读写沿着 `CacheManager::put → BlockPool::try_acquire → 整页复制 → 索引发布 → CacheManager::get → ReadHandle` 完成。

1. **分槽。** 构造内存池时检查尺寸和乘法溢出，一次分配 `block_size × block_count` 字节。空闲栈保存槽号，槽号乘页长得到偏移。每次取槽创建一个共享的 Lease，最后一个所有者释放时把槽号压回栈。这个容量只计算页数据，槽号、key、索引和引用计数另外占用内存。[BlockPool](src/memory/block_pool.cpp)
2. **写入和发布。** `put` 接受非空 key 和恰好一页的字节。锁覆盖查重、选槽、复制和索引发布，读者只能取得整页。相同 key 以首次成功写入为准，重复写返回 `already_present` 并保留原内容和 LRU 顺序。业务层负责让 key 唯一标识内容及布局。[CacheManager::put](src/storage/cache_manager.cpp)
3. **读取和回收。** 索引指向 LRU 链表节点。`get` 命中时把节点移到表头，交给调用方一个可复制的只读句柄。池满时从表尾跳过被读者持有的页，淘汰第一个只由缓存持有的页。全部被持有时返回 `no_capacity`，调用方可以在读者释放后重试。即使管理器已析构，只要读者继续持有句柄，从它取得的 `span` 就有效。[ReadHandle 和接口](include/kvcache/cache_manager.h)

M1 用一把缓存锁保持索引与 LRU 一致。单页复制期间，同一管理器的其他查找或写入会等待。若池满且有许多在读页，选槽最坏需要扫描整条 LRU。M2 的 TCP 发送沿用这个读句柄，直至异步发送完成。

**实际验证（2026-12-01）。** GCC 13.3 Release 构建通过，CTest 为 `1/1`。同一个入口测试了池耗尽与归还、非法长度和重复写入的处理、LRU 与读句柄保活，以及四线程争写同一 4 KiB 页。争写检查恰好一次 `stored`、三次 `already_present`，并逐字节核对各读者获得胜者的数据。Debug 分别用 ASan + UBSan 和 TSan 运行同一测试，均通过。[核心测试](tests/storage_test.cpp)

### M1 复盘问题

1. 查重、复制和索引发布分别发生在哪里？相同 key 的两个并发写者各会看到什么结果？
2. 为什么只保存 `read.bytes()` 到异步回调会有风险？应该由谁把句柄保留到发送完成？
3. 两个槽依次写入 A、B，客户端仍持有 A，再写 C 会淘汰谁？如果 B 也有人读，写者如何得知并重试？

## M2 数据平面与 M1 联合走读

从一笔跨进程 GET 跟到槽位回收，再回头看 PUT。

1. **发送查询。** `TcpClient::get` 将一批 key 编成一帧，复用到该节点的连接。SDK 对调用方同步返回，内部协程用 Asio 异步连接和收发。每个客户端对象同时处理一批，同一对象上的其他调用在互斥锁前等待。请求 ID、操作和数量必须与应答一致。[TCP 客户端](src/client/tcp_client.cpp)
2. **固定槽位。** 服务端 `serve` 读满并校验请求，对每个 key 调用 M1 的 `CacheManager::get`。命中时，LRU 节点移到表头，新增一个持有槽位的 `ReadHandle`。EXISTS 同样刷新命中的 LRU，只返回状态。[缓存管理器](src/storage/cache_manager.cpp)
3. **发送缓存页。** 每个命中的 `ReplyPart` 持有读句柄，Asio 的 buffer 指向槽内原始字节。协程挂起时句柄仍然有效，其他连接可继续读写。写完或断连展开协程后释放读句柄，此时仍在索引中的页才有机会被 LRU 淘汰。客户端收齐并校验整帧，再把结果复制给调用方。[服务端会话](src/server/storage_server.cpp)
4. **对照写入。** PUT 先收齐有界的请求体，校验所有项的结构后，逐页调用 `CacheManager::put` 复制并发布。半帧断开会丢弃整个未收完的请求。完整批次按项返回结果，一页长度错误可以与另一页成功同时出现。若写完后应答丢失，调用方可按同一个不可变 key 显式重试，SDK 在下一次调用时重连。[帧解析](src/transport/protocol.cpp)

**协议与边界。** 每批使用 16 字节帧头，依次为 `KVF1`、操作、方向、项数、请求 ID、正文长度，多字节整数用网络字节序。每个请求项有两个 32 位长度（key、数据），随后是对应字节。应答项为 32 位状态、32 位数据长度及数据，顺序对应请求。每批最多 64 项，每个 key 为 1–1024 字节，每个方向正文最多 16 MiB。若某个 GET 命中页放不进本批应答，对应项返回 `too_large`，可缩小批次重试。[协议定义](src/transport/protocol.h)

节点用单个 I/O 线程调度至多 32 条连接，每条连接一次处理一帧。命令行格式为 `kvfabric_server [address [port [block_size [block_count [timeout_ms]]]]]`，默认 `127.0.0.1 7400 4096 1024 30000`。服务端的截止时间从开始等本帧头到完成应答，空闲连接同样会到期。客户端的网络截止时间覆盖本批连接、写入和收齐应答。池外内存包括每条连接接收中的一份正文，PUT 的整页复制在 I/O 线程上完成。

**实际验证（2026-12-01，单机回环）。** Release、VS Code Debug 和启用 ASan + UBSan 的 Debug 均通过 `storage` 与 `transport` 两个 CTest 入口。集成测试运行真实服务端进程，覆盖批量命中与 miss、重复 key、非法页、两个客户端争写，以及断连或超时后同一 key 的重新写入。单槽 8 MiB 慢读者用例在 GET 头到达后暂停接收，另一连接 PUT 得到 `no_capacity`。关闭读连接后重试成功，旧 key 返回 miss，新页逐字节一致。[集成测试](tests/transport_test.cpp)

### 一起复盘 M1 和 M2

1. 跟读 `test_slow_reader`。另一条连接得到 `no_capacity` 时，服务端的哪个对象还持有旧页？如果只在协程里保存 `span`，会发生什么？
2. 读 `test_interrupted_put`。上传一半就断开，与服务端已发布、应答途中断开，两种情况下客户端各能判断什么？
3. 连续两次调用 SDK 的 GET 与分别运行两次 CLI 的 GET，连接生命周期有何区别？为什么 SDK 要核对返回的请求 ID？

## 参考源码与归属

M0–M2 的 C++ 代码独立实现。以下链接固定本次阅读的提交，便于对照设计。

| 来源 | 阅读重点及在 KVFabric 中的取舍 |
| --- | --- |
| llfcchat · `4a01c4f` · GPLv3 | 阅读 CSession 补齐分段消息、在写完成回调后移除队首的路径。M2 通过协程帧保活一批读句柄。[分段读](https://github.com/secondtonone1/llfcchat/blob/4a01c4f2538e7b12e5da293556bac43a2c1c3b6d/server/ChatServer/CSession.cpp#L230-L249) · [发送完成](https://github.com/secondtonone1/llfcchat/blob/4a01c4f2538e7b12e5da293556bac43a2c1c3b6d/server/ChatServer/CSession.cpp#L195-L207) |
| Mooncake TCP 与 nano-mooncake TransferEngine | Mooncake 校验 batch 容量并按目标复用连接，nano-mooncake 聚合逐项结果、按长度完成传输。M2 采用有界批次和每个 SDK 客户端一条持久连接。[Mooncake submitTransfer](https://github.com/kvcache-ai/Mooncake/blob/e891e3e8805c029c4556bdff6eca6cf26fed77bb/mooncake-transfer-engine/src/transport/tcp_transport/tcp_transport.cpp#L561-L580) · [连接复用](https://github.com/kvcache-ai/Mooncake/blob/e891e3e8805c029c4556bdff6eca6cf26fed77bb/mooncake-transfer-engine/src/transport/tcp_transport/tcp_transport.cpp#L778-L789) · [nano-mooncake BatchDesc](https://github.com/chenwenxiaolive/nano-mooncake/blob/ea051a5299aea42db4ce14063ce9da6c4d0ce039/transfer_engine.py#L66-L97) |
| CUDALM-Core · `3cff045` | BlockManager 从空闲表取还块，PagedKvPool 检查字节数再分配 GPU 存储。M1 沿用块号管理思路，在 DRAM 内以字节页保存数据。该提交根目录未见许可证。[BlockManager](https://github.com/trump253/cudalm-core/blob/3cff0455450d355a840404effd0a711540761e34/src/runtime/block_manager.cpp#L98-L139) · [PagedKvPool](https://github.com/trump253/cudalm-core/blob/3cff0455450d355a840404effd0a711540761e34/src/runtime/paged_kv_pool.cpp#L85-L116) |
| Mooncake Store · `e891e3e` · Apache-2.0 | 分配器返回拥有缓冲区的句柄，析构时由存活的分配器回收空间。客户端向 Master 申请副本位置，完成写入后提交结果。M1 借鉴句柄回收和写完再发布的顺序。[AllocatedBuffer 析构](https://github.com/kvcache-ai/Mooncake/blob/e891e3e8805c029c4556bdff6eca6cf26fed77bb/mooncake-store/src/allocator.cpp#L98-L106) · [分配与回收](https://github.com/kvcache-ai/Mooncake/blob/e891e3e8805c029c4556bdff6eca6cf26fed77bb/mooncake-store/src/allocator.cpp#L313-L348) · [Client::Put](https://github.com/kvcache-ai/Mooncake/blob/e891e3e8805c029c4556bdff6eca6cf26fed77bb/mooncake-store/src/client_service.cpp#L2117-L2227) |
| nano-mooncake · `ea051a5` | StoreClient 演示申请位置、传输和提交的调用链。原型的 BumpAllocator 只增长偏移，KVFabric 通过空闲表循环使用槽位。该提交源码树未见许可证，仅参考设计。[StoreClient.put](https://github.com/chenwenxiaolive/nano-mooncake/blob/ea051a5299aea42db4ce14063ce9da6c4d0ce039/mooncake_store.py#L234-L271) · [BumpAllocator](https://github.com/chenwenxiaolive/nano-mooncake/blob/ea051a5299aea42db4ce14063ce9da6c4d0ce039/mooncake_store.py#L70-L87) |
| InfiniStore · `e572c19` · Apache-2.0 | MemoryPool 按固定块从连续地址空间计算数据地址。服务端保活在途缓冲区，完成回调再更新 key 索引及 LRU。M1 采用固定页寻址与延迟发布。[MemoryPool](https://github.com/bytedance/InfiniStore/blob/e572c198da4dc2268b664353f3d8336a20fa9420/src/mempool.cpp#L55-L111) · [PTR 生命周期](https://github.com/bytedance/InfiniStore/blob/e572c198da4dc2268b664353f3d8336a20fa9420/src/infinistore.h#L23-L40) · [完成处理](https://github.com/bytedance/InfiniStore/blob/e572c198da4dc2268b664353f3d8336a20fa9420/src/infinistore.cpp#L405-L424) |
| LMCache · `219a29e` · Apache-2.0 | MemoryObj 同时检查引用数和 pin 数来决定何时归还内存。M1 的只读句柄把使用期间的保活表达为 RAII 生命周期。[ref_count 与 pin](https://github.com/LMCache/LMCache/blob/219a29ea38082dba09ae2d20be1c847be34f1e1c/lmcache/v1/memory_management.py#L397-L446) · [淘汰条件](https://github.com/LMCache/LMCache/blob/219a29ea38082dba09ae2d20be1c847be34f1e1c/lmcache/v1/memory_management.py#L521-L531) |
