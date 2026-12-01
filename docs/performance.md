# 回环 TCP 读取优化记录

2026-12-02，在 Ubuntu 24.04、Xeon Gold 6326、GCC 13.3 Release 下测量。客户端和节点分别固定在同一 NUMA 节点的物理核 4、2。服务端始终使用 M2 提交 `a5ae51b` 的同一版本。对照仅替换客户端：基线走拥有型 GET 后复制至 Host Buffer，优化后走 M6 的 `get_into`，调用方最终持有的字节相同。gRPC、跨机网络、SSD 和 GPU 计算时间均不在此计时范围内。[测量入口](../benchmarks/transfer_bench.cpp)

## 定位

用 Ubuntu 的 google-perftools 对客户端单独做 500 Hz 采样。每次取 4 × 1,835,008 B，测量 2100 批。基线收集到 4814 个样本，2168 个落在 libc 的 `rep movsb`、1413 个落在 `rep stos`，合计 74.4%。符号剥离的 libc 将两处标为最近的导出符号，实际指令按 profile 映射减去加载基址并用 objdump 核实，偏移分别为 0x198c89、0x19943a。358 个样本落在 brk，667 个落在 recvmsg。优化后收集到 1372 个样本，611 个在 recvmsg，371 个在复制指令。相同迭代数包含固定的预热与校验，采样场次单独运行。[缓冲区和校验顺序](../src/client/tcp_client.cpp)

## 正式对照

64 个预填充的热页，150 槽 DRAM，单前台持久连接，先跑 64 批并逐字节校验。每种配置独立完成五组 A/B，奇偶轮交换顺序。每批按完成时间计算延迟，表中各列取五轮对应指标的中位数。GiB/s 只计成功读回的有效载荷，CPU ms/GiB 用客户端进程的用户态与内核态 CPU 时间除以有效 GiB。768 KiB 和 2 MiB 分别等于两种 Qwen3.5 配置中 64 token 的 BF16 全注意力 K/V 字节数。混合模型还有独立的线性状态，实际适配器按固定槽切片。该测试使用表内的单一页长。

| 页 × 批量 | 读取轮数 | 有效 GiB/s，前 → 后 | 批 P50 ms | 批 P99 ms | 客户端 CPU ms/GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 768 KiB × 1 | 650 | 0.454 → 2.668 | 0.791 → 0.244 | 42.899 → 0.547 | 1246 → 269 |
| 768 KiB × 8 | 600 | 0.217 → 0.693 | 12.441 → 3.882 | 64.308 → 49.703 | 2114 → 552 |
| 2 MiB × 4 | 600 | 0.718 → 2.265 | 10.591 → 2.839 | 16.920 → 8.254 | 1281 → 322 |
| 768 KiB × 8，每 4 次读后同步写一页 | 600 | 0.201 → 0.595 | 12.892 → 4.061 | 64.638 → 50.934 | 2202 → 605 |
| 768 KiB × 8，另一持久连接每秒写 15 页 | 600 | 0.215 → 0.633 | 12.536 → 4.179 | 65.103 → 49.529 | 2170.461 → 603.411 |

并发写入实验在独立连接以固定速率提交不同 key，实际完成每秒 15.041 → 15.091 个 PUT，CPU 口径包括客户端两个线程。

8 页批量的尾部仍可到约 50 ms，本轮未归因到网络栈或调度器。单核回环吞吐还受载荷、帧数和机器负载影响。关于推理 TTFT、生成与实际存储命中，见 [M4 实验](M4.md)。

## 复现

在仓库根目录执行。临时目录只保存旧版本与测量程序。以下固定一端口，先确认没有本机服务占用。更换页长之前重启同一个旧版节点。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target kvfabric_bench
exp_dir=$(mktemp -d)
git archive a5ae51b | tar x -C "$exp_dir"
cmake -S "$exp_dir" -B "$exp_dir/b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$exp_dir/b" --target kvfabric_server kvfabric_transport
g++ -std=c++20 -O3 -DNDEBUG -I"$exp_dir/include" benchmarks/transfer_bench.cpp \
    "$exp_dir/b/libkvfabric_transport.a" -pthread -o "$exp_dir/before"
taskset -c 2 "$exp_dir/b/kvfabric_server" 127.0.0.1 17400 2097152 150 &
node_pid=$!
# 两端均填入预分配目标。加参 15 可另开连接每秒写入 15 个新页
for round in 1 2 3 4 5; do
    if (( round % 2 )); then clients=("$exp_dir/before" build/kvfabric_bench)
    else clients=(build/kvfabric_bench "$exp_dir/before"); fi
    for client in "${clients[@]}"; do taskset -c 4 "$client" 17400 2097152 4 600 0; done
done
kill "$node_pid"
wait "$node_pid"
```

采样时将节点页长设为 1835008，同样固定服务端与客户端核心，使用 `LD_PRELOAD=libprofiler.so.0 CPUPROFILE=/tmp/client.prof CPUPROFILE_FREQUENCY=500` 启动客户端并传参 `17400 1835008 4 2100 0`。查看 `google-pprof --addresses --text <客户端可执行文件> /tmp/client.prof`。

**可复核的简历素材**：在 C++20 异步 TCP 客户端中引入有界接收缓冲复用与面向 Host Buffer 的批量读取，完成整帧校验后填充目标页。在单机回环、4 × 2 MiB、五轮配对实验中，有效读取带宽提高到原来的 3.15 倍，客户端 CPU/GiB 下降约 75%。讲解时可以从两条热点指令、一次被省去的复制以及持久连接的高水位内存成本展开。
