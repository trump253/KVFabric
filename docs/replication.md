# 热点双副本与读取轮转

Master 的第三个可选参数是热点阈值，默认值 0 表示维持单副本。下面的启动方式在 1 秒窗口内累计到 3 次 GET 位置查询时尝试增加一份副本。两个 Storage Server 按 M3 的方式登记。

```sh
build/kvfabric_master 127.0.0.1:7500 10000 3
ctest --test-dir build -R cluster -V
```

- Master 在每个 key 上记录窗口起点、读取次数和轮转位置。EXISTS 和普通元数据探测不计热度。只有一个可读副本、源节点没有未完成的复制任务，且另一节点有同页长空槽时，Master 才预留目标 ticket。一次预留也占用两副本限额。[准入与撤销](../src/master/master.cpp)
- 源节点从心跳响应取走任务。一个后台任务持有本地 `ReadHandle` 直到目标节点的 TCP PUT 返回。目标沿用 M3 的凭证验证、完整写入和提交过程。源版本在复制中被淘汰或离线会同时撤销未发布的目标 ticket。目标已提交后，两个副本各自保留。未完成的任务按 M3 租约回收。[心跳与后台复制](../src/server/node_control.cpp)
- SDK 对 GET 在目录返回的可读副本间轮换首选节点。首选节点失联或返回 miss 时，同一次调用可尝试另一副本。最后一份可读副本失效后返回 miss。轮转按选择次数计数，暂无按网络带宽或尾延迟加权的策略。[SDK 读取路径](../src/client/cluster_client.cpp)

集成测试在 IPv4 回环启动真实 Master 和两个 Storage 进程。4 次 EXISTS 加 2 次 GET 后仍为单副本，第 3 次 GET 后观察到第二个不同节点完成提交。随后的 8 次 GET 首选节点为 4:4，每次返回原始 256 B。杀掉即将首选的节点，在心跳租约仍有效的窗口读取，SDK 从另一节点获得完整数据。随后目录先缩为单副本，最后节点离线并过租约后为 miss。[测试](../tests/cluster_test.cpp)

Mooncake 的 RFC 提议由 Master 记录热点、发放版本租约，再由源侧 worker 执行数据复制。固定提交的 Store 源码中可以看到读路径登记访问、按照版本和 lease 清理过期任务。KVFabric 采用固定时间窗口、单源一个任务、每对象最多两份，数据复制复用已有 TCP PUT。以上代码独立实现。[RFC #3388](https://github.com/kvcache-ai/Mooncake/issues/3388) · [Store 读取记录](https://github.com/kvcache-ai/Mooncake/blob/e891e3e8805c029c4556bdff6eca6cf26fed77bb/mooncake-store/src/master_service.cpp#L4733-L4756) · [任务过期校验](https://github.com/kvcache-ai/Mooncake/blob/e891e3e8805c029c4556bdff6eca6cf26fed77bb/mooncake-store/src/master_service.cpp#L1961-L2017)
