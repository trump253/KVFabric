# KVFabric

KVFabric 的目标是为 SGLang HiCache 提供跨推理实例共享的 L3 KV Page 存储。目标架构由单 Master 和多个 Storage Server 组成。客户端通过 gRPC 向 Master 申请位置或查询目录，通过异步 TCP 与持有该页的节点交换数据。开发顺序、长期约定和各阶段验收条件见[《KVFabric 开发指南》](KVFabric-开发指南.md)。

## 构建与运行

M0/M1 已完成。在仓库根目录用 C++20 工具链构建静态库 `kvfabric_storage`，再运行单进程存储测试。所有依赖来自 C++ 标准库和系统线程库。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build
ctest --test-dir build --output-on-failure
./build/storage_test
```

### VS Code Remote

在远程窗口打开仓库根目录。若「配置」显示「未选择工具包」，点这一行选本机 GCC（本机为 `GCC 13.3.0 x86_64-linux-gnu`），保留 `Debug`。配置完成后，生成目标选 `all`，启动目标选 `storage_test`，在测试视图运行 `storage`。CMake Tools 使用 Ninja，将 IDE 构建和 IntelliSense 的编译数据库放在 `build-vscode/`。命令行 Release 构建使用上面的 `build/`。[工作区配置](.vscode/settings.json)

本机已验证 CMake Tools 1.25.10 配置这两个目标，C/C++ 1.35.6 使用 GCC 的 C++20 模式解析源码。按相同编译参数检查了三个实现/测试文件和两个公共头文件，GCC 语法诊断为零。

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

M4 需要 pybind11 和独立的 SGLang、PyTorch 及配套 GPU 内核环境。本机已有 Python 3.12 开发头文件。`v0.5.19-cu129` 是待验证的 SGLang 候选，待在现有驱动上跑通小模型再固定版本。M5 计划使用 Linux 的 `pread`/`pwrite` 实现 SSD 层。[SGLang 安装说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/get-started/install.mdx)

### M0 复盘问题

1. 一次跨节点的 KV Page 读取，哪些字节经过 Master，哪些字节直接从存储节点返回？
2. 如何用快速构建命令确认纯 CPU 的 Storage Server 核心可独立编译？
3. 容器重建后，哪些项目文件可以从同一 Git remote 恢复，哪些需要在目标机重新生成？

## M1 源码导读

一次读写沿着 `CacheManager::put → BlockPool::try_acquire → 整页复制 → 索引发布 → CacheManager::get → ReadHandle` 完成。

1. **分槽。** 构造内存池时检查尺寸和乘法溢出，一次分配 `block_size × block_count` 字节。空闲栈保存槽号，槽号乘页长得到偏移。每次取槽创建一个共享的 Lease，最后一个所有者释放时把槽号压回栈。这个容量只计算页数据，槽号、key、索引和引用计数另外占用内存。[BlockPool](src/memory/block_pool.cpp)
2. **写入和发布。** `put` 接受非空 key 和恰好一页的字节。锁覆盖查重、选槽、复制和索引发布，读者只能取得整页。相同 key 以首次成功写入为准，重复写返回 `already_present` 并保留原内容和 LRU 顺序。业务层负责让 key 唯一标识内容及布局。[CacheManager::put](src/storage/cache_manager.cpp)
3. **读取和回收。** 索引指向 LRU 链表节点。`get` 命中时把节点移到表头，交给调用方一个可复制的只读句柄。池满时从表尾跳过被读者持有的页，淘汰第一个只由缓存持有的页。全部被持有时返回 `no_capacity`，调用方可以在读者释放后重试。即使管理器已析构，只要读者继续持有句柄，从它取得的 `span` 就有效。[ReadHandle 和接口](include/kvcache/cache_manager.h)

M1 用一把缓存锁保持索引与 LRU 一致。单页复制期间，同一管理器的其他查找或写入会等待。若池满且有许多在读页，选槽最坏需要扫描整条 LRU。后续 TCP 传输持有读句柄直至发送完成，再用实测负载判断锁竞争。

**实际验证（2026-12-01）。** GCC 13.3 Release 构建通过，CTest 为 `1/1`。同一个入口测试了池耗尽与归还、非法长度和重复写入的处理、LRU 与读句柄保活，以及四线程争写同一 4 KiB 页。争写检查恰好一次 `stored`、三次 `already_present`，并逐字节核对各读者获得胜者的数据。Debug 分别用 ASan + UBSan 和 TSan 运行同一测试，均通过。[核心测试](tests/storage_test.cpp)

### M1 复盘问题

1. 查重、复制和索引发布分别发生在哪里？相同 key 的两个并发写者各会看到什么结果？
2. 为什么只保存 `read.bytes()` 到异步回调会有风险？应该由谁把句柄保留到发送完成？
3. 两个槽依次写入 A、B，客户端仍持有 A，再写 C 会淘汰谁？如果 B 也有人读，写者如何得知并重试？

## 参考源码与归属

M0/M1 的 C++ 代码独立实现。以下链接固定本次阅读的提交，便于对照设计。

| 来源 | 阅读重点及在 KVFabric 中的取舍 |
| --- | --- |
| CUDALM-Core · `3cff045` | BlockManager 从空闲表取还块，PagedKvPool 检查字节数再分配 GPU 存储。M1 沿用块号管理思路，在 DRAM 内以字节页保存数据。该提交根目录未见许可证。[BlockManager](https://github.com/trump253/cudalm-core/blob/3cff0455450d355a840404effd0a711540761e34/src/runtime/block_manager.cpp#L98-L139) · [PagedKvPool](https://github.com/trump253/cudalm-core/blob/3cff0455450d355a840404effd0a711540761e34/src/runtime/paged_kv_pool.cpp#L85-L116) |
| Mooncake Store · `e891e3e` · Apache-2.0 | 分配器返回拥有缓冲区的句柄，析构时由存活的分配器回收空间。客户端向 Master 申请副本位置，完成写入后提交结果。M1 借鉴句柄回收和写完再发布的顺序。[AllocatedBuffer 析构](https://github.com/kvcache-ai/Mooncake/blob/e891e3e8805c029c4556bdff6eca6cf26fed77bb/mooncake-store/src/allocator.cpp#L98-L106) · [分配与回收](https://github.com/kvcache-ai/Mooncake/blob/e891e3e8805c029c4556bdff6eca6cf26fed77bb/mooncake-store/src/allocator.cpp#L313-L348) · [Client::Put](https://github.com/kvcache-ai/Mooncake/blob/e891e3e8805c029c4556bdff6eca6cf26fed77bb/mooncake-store/src/client_service.cpp#L2117-L2227) |
| nano-mooncake · `ea051a5` | StoreClient 演示申请位置、传输和提交的调用链。原型的 BumpAllocator 只增长偏移，KVFabric 通过空闲表循环使用槽位。该提交源码树未见许可证，仅参考设计。[StoreClient.put](https://github.com/chenwenxiaolive/nano-mooncake/blob/ea051a5299aea42db4ce14063ce9da6c4d0ce039/mooncake_store.py#L234-L271) · [BumpAllocator](https://github.com/chenwenxiaolive/nano-mooncake/blob/ea051a5299aea42db4ce14063ce9da6c4d0ce039/mooncake_store.py#L70-L87) |
| InfiniStore · `e572c19` · Apache-2.0 | MemoryPool 按固定块从连续地址空间计算数据地址。服务端保活在途缓冲区，完成回调再更新 key 索引及 LRU。M1 采用固定页寻址与延迟发布。[MemoryPool](https://github.com/bytedance/InfiniStore/blob/e572c198da4dc2268b664353f3d8336a20fa9420/src/mempool.cpp#L55-L111) · [PTR 生命周期](https://github.com/bytedance/InfiniStore/blob/e572c198da4dc2268b664353f3d8336a20fa9420/src/infinistore.h#L23-L40) · [完成处理](https://github.com/bytedance/InfiniStore/blob/e572c198da4dc2268b664353f3d8336a20fa9420/src/infinistore.cpp#L405-L424) |
| LMCache · `219a29e` · Apache-2.0 | MemoryObj 同时检查引用数和 pin 数来决定何时归还内存。M1 的只读句柄把使用期间的保活表达为 RAII 生命周期。[ref_count 与 pin](https://github.com/LMCache/LMCache/blob/219a29ea38082dba09ae2d20be1c847be34f1e1c/lmcache/v1/memory_management.py#L397-L446) · [淘汰条件](https://github.com/LMCache/LMCache/blob/219a29ea38082dba09ae2d20be1c847be34f1e1c/lmcache/v1/memory_management.py#L521-L531) |
