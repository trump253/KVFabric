# 回环 TCP 读取优化记录

2026-12-02，在 Ubuntu 24.04、Xeon Gold 6326、GCC 13.3 Release 下测量。客户端和节点分别固定在同一 NUMA 节点的物理核 4、2。服务端始终使用 M2 提交 `a5ae51b` 的同一版本（第一项实验）。对照仅替换客户端：基线走拥有型 GET 后复制至 Host Buffer，优化后走 M6 的 `get_into`，调用方最终持有的字节相同。gRPC、跨机网络、SSD 和 GPU 计算时间均不在此计时范围内。[测量入口](../benchmarks/transfer_bench.cpp)

## 定位

用 Ubuntu 的 google-perftools 对客户端单独做 500 Hz 采样。每次取 4 × 1,835,008 B，测量 2100 批。基线收集到 4814 个样本，2168 个落在 libc 的 `rep movsb`、1413 个落在 `rep stos`，合计 74.4%。符号剥离的 libc 将两处标为最近的导出符号，实际指令按 profile 映射减去加载基址并用 objdump 核实，偏移分别为 0x198c89、0x19943a。358 个样本落在 brk，667 个落在 recvmsg。优化后收集到 1372 个样本，611 个在 recvmsg，371 个在复制指令。相同迭代数包含固定的预热与校验，采样场次单独运行。[缓冲区和校验顺序](../src/client/tcp_client.cpp)

## 正式对照

64 个预填充的热页，150 槽 DRAM，单前台持久连接，先跑 64 批并逐字节校验。每种配置独立完成五组 A/B，奇偶轮交换顺序。每批按完成时间计算延迟，表中各列取五轮对应指标的中位数。GiB/s 只计成功读回的有效载荷，CPU ms/GiB 用客户端进程的用户态与内核态 CPU 时间除以有效 GiB。768 KiB 和 2 MiB 分别等于两种 Qwen3.5 配置中 64 token 的 BF16 全注意力 K/V 字节数。混合模型还有独立的线性状态，实际适配器按固定槽切片。该测试使用表内的单一页长。各轮对应的延迟分位数、带宽和 CPU 结果已提交。[逐轮数据](../benchmarks/loopback.csv)

| 页 × 批量 | 读取轮数 | 有效 GiB/s，前 → 后 | 批 P50 ms | 批 P99 ms | 客户端 CPU ms/GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 768 KiB × 1 | 650 | 0.454 → 2.668 | 0.791 → 0.244 | 42.899 → 0.547 | 1246 → 269 |
| 768 KiB × 8 | 600 | 0.217 → 0.693 | 12.441 → 3.882 | 64.308 → 49.703 | 2114 → 552 |
| 2 MiB × 4 | 600 | 0.718 → 2.265 | 10.591 → 2.839 | 16.920 → 8.254 | 1281 → 322 |
| 768 KiB × 8，每 4 次读后同步写一页 | 600 | 0.201 → 0.595 | 12.892 → 4.061 | 64.638 → 50.934 | 2202 → 605 |
| 768 KiB × 8，另一持久连接每秒写 15 页 | 600 | 0.215 → 0.633 | 12.536 → 4.179 | 65.103 → 49.529 | 2170.461 → 603.411 |

并发写入实验在独立连接以固定速率提交不同 key，实际完成每秒 15.041 → 15.091 个 PUT，CPU 口径包括客户端两个线程。

第一次优化后 8 页批量尾部仍可到约 50 ms，下文给出第二次实验的抓包定位。单核回环吞吐还受载荷、帧数和机器负载影响。关于推理 TTFT、生成与实际存储命中，见 [M4 实验](M4.md)。

## 复现

在仓库根目录执行。临时目录只保存旧版本与测量程序。以下固定一端口，先确认没有本机服务占用。更换页长之前重启同一个旧版节点。

```bash
exp_dir=$(mktemp -d)
mkdir "$exp_dir/optimized"
git archive de323fa | tar x -C "$exp_dir/optimized"
cmake -S "$exp_dir/optimized" -B "$exp_dir/new-build" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$exp_dir/new-build" --target kvfabric_bench
optimized="$exp_dir/new-build/kvfabric_bench"
git archive a5ae51b | tar x -C "$exp_dir"
cmake -S "$exp_dir" -B "$exp_dir/b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$exp_dir/b" --target kvfabric_server kvfabric_transport
g++ -std=c++20 -O3 -DNDEBUG -I"$exp_dir/include" "$exp_dir/optimized/benchmarks/transfer_bench.cpp" \
    "$exp_dir/b/libkvfabric_transport.a" -pthread -o "$exp_dir/before"
taskset -c 2 "$exp_dir/b/kvfabric_server" 127.0.0.1 17400 2097152 150 &
node_pid=$!
# 两端均填入预分配目标。加参 15 可另开连接每秒写入 15 个新页
for round in 1 2 3 4 5; do
    if (( round % 2 )); then clients=("$exp_dir/before" "$optimized")
    else clients=("$optimized" "$exp_dir/before"); fi
    for client in "${clients[@]}"; do taskset -c 4 "$client" 17400 2097152 4 600 0; done
done
kill "$node_pid"
wait "$node_pid"
```

采样时将节点页长设为 1835008，同样固定服务端与客户端核心，使用 `LD_PRELOAD=libprofiler.so.0 CPUPROFILE=/tmp/client.prof CPUPROFILE_FREQUENCY=500` 启动客户端并传参 `17400 1835008 4 2100 0`。复现第一项时固定使用 `de323fa` 可排除后续 socket 选项的影响。查看 `google-pprof --addresses --text <客户端可执行文件> /tmp/client.prof`。

**可复核的简历素材**：在 C++20 异步 TCP 客户端中引入有界接收缓冲复用与面向 Host Buffer 的批量读取，完成整帧校验后填充目标页。在单机回环、4 × 2 MiB、五轮配对实验中，有效读取带宽提高到原来的 3.15 倍，客户端 CPU/GiB 下降约 75%。讲解时可以从两条热点指令、一次被省去的复制以及持久连接的高水位内存成本展开。

## 批量 GET 约 50 ms 尾延迟的定位

在 IPv4 回环用两个物理核固定 server=2、client=4。以 `ea50131` 为基点，使用同一 GCC Release 构建分别切换两个连接端点的 `tcp::no_delay`。每轮 64 页工作集预热并核验字节，再测 600 次 768 KiB × 8 GET_into。四轮交替正序、逆序运行四种组合。表中 P50/P99 先在单轮求分位数，再对四轮结果取中位数。

| NODELAY | 吞吐 GiB/s | P50 ms | P99 ms | 各轮 P99 范围 ms |
| --- | ---: | ---: | ---: | ---: |
| 默认 | 0.700 | 3.787 | 49.903 | 49.162–57.947 |
| 仅 SDK | 2.097 | 2.190 | 25.133 | 4.565–46.235 |
| 仅节点 | 0.599 | 4.418 | 50.032 | 49.726–51.397 |
| 双端 | 2.493 | 2.228 | 4.463 | 3.697–5.365 |

双端 strace 观察到 8 项 GET 的帧头、逐项前缀和 key 共 17 段，Asio 的首个 sendmsg 提交 16 个 iovec。最后一个 9 B key 由独立调用提交。反向 6 MiB 响应也有独立的 80 B 尾段。有一次服务端 sendmsg 已返回 80，客户端仍为最后这 80 B 在 epoll_wait 中等待 46.22 ms。

对单个基准端口抓包，实际捕获 49,128 个回环包，内核丢包 0。一次请求先发送 143 B，对端在 43.422 ms 后发纯 ACK，18 µs 后客户端发出最后 9 B。反向响应也出现前一段 53 B 后等待 43.526 ms 的纯 ACK，17 µs 后才出现最后 80 B。两个方向的短尾均受到 Nagle 与 delayed ACK 的交互影响。现在在 SDK 成功连接后、节点接受连接后各设置一次 TCP_NODELAY。两次单页对照中双端 P99 为 0.393、0.448 ms。跨机网络的包数和尾延迟仍需分别测量。

```sh
cmake --build build --target kvfabric_server kvfabric_bench -j4
taskset -c 2 build/kvfabric_server 127.0.0.1 7400 786432 150
# 另一个终端
taskset -c 4 build/kvfabric_bench 7400 786432 8 600 0
```

## 单节点集群的进程峰值 RSS

2026-12-02 在 qwen38-vllm 上用 Release 构建跑了三轮，同机回环，每轮重启全部进程。Storage 配置 256 个 1 MiB 热槽、4 个分片、4 个 Reactor 线程。4 个调用者共享一个连接池，上限 4 条连接。每个调用者预填并校验 4 页，再做 100 批混合读写，每批 4 页。每轮计时内完成 320 批 GET、80 批新 key PUT，结束时 4 个调用者均逐字节回读通过。[读写与校验入口](../benchmarks/transfer_bench.cpp)

| 进程 | 第一轮 KiB | 第二轮 KiB | 第三轮 KiB | 中位数 MiB |
| --- | ---: | ---: | ---: | ---: |
| Master | 14916 | 14908 | 15080 | 14.6 |
| Storage | 317772 | 313928 | 309332 | 306.6 |
| C++ 客户端 | 64204 | 64192 | 64440 | 62.7 |

Storage 的 256 MiB 配额只计页载荷。进程 RSS 还包括请求缓冲、索引、线程栈的驻留部分与共享库。服务进程在校验结束后读取 Linux `VmHWM`，客户端退出时通过 `wait4` 读取 `ru_maxrss`。三个进程可在不同时间到达各自峰值，表中各行单独报告。

在仓库根目录构建 `kvfabric_master`、`kvfabric_server` 和 `kvfabric_bench` 后，以下命令复现一轮。端口 0 由系统分配。

```bash
PYTHONPATH=tests python3 - <<'PY'
import os
from contextlib import ExitStack
from pathlib import Path
from run_transport_test import listening

with ExitStack() as services:
    master, port = services.enter_context(listening(['build/kvfabric_master', '127.0.0.1:0']))
    endpoint = f'127.0.0.1:{port}'
    storage, _ = services.enter_context(listening([
        'build/kvfabric_server', '127.0.0.1', '0', '1048576', '256', '--master', endpoint,
        '--node', 'rss', '--io-threads', '4', '--shards', '4']))
    args = ['build/kvfabric_bench', '--master', endpoint, '1048576', '4', '100', '4', '20', '4']
    _, status, usage = os.wait4(os.posix_spawn(args[0], args, os.environ), 0)
    assert os.waitstatus_to_exitcode(status) == 0
    print('client KiB', usage.ru_maxrss)
    for proc in (master, storage):
        lines = Path(f'/proc/{proc.pid}/status').read_text().splitlines()
        print(proc.args[0], next(line for line in lines if line.startswith('VmHWM:')))
PY
```
