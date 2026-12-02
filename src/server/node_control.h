#pragma once

#include "control_rpc.h"
#include "kvcache/cache_manager.h"
#include <array>
#include <future>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace kvcache {

// The stored TCP keys are opaque version tickets; page bytes never enter these RPCs.
class NodeControl {
public:
    NodeControl(const std::string& endpoint, std::string id, std::string address,
                unsigned port, std::size_t page_size, std::size_t slots, CacheManager& cache);
    // Duplicate ticket retries must revalidate after the first writer's COMMIT/DROP.
    std::vector<std::unique_lock<std::mutex>> lock_writes(const ctl::Updates& checks);
    ctl::Updates batch() const;
    ctl::Decisions apply(const ctl::Updates& request);
    static void event(ctl::Updates& batch, ctl::Action action, std::string_view ticket,
                      std::size_t size = 0);
private:
    void heartbeat();
    std::unique_ptr<ctl::Directory::Stub> stub_;
    ctl::Node node_;
    static constexpr std::size_t writer_stripes = 64;
    std::array<std::mutex, writer_stripes> writer_locks_;
    std::mutex drop_mutex_;
    std::set<std::string> pending_drops_;
    CacheManager& cache_;
    std::future<void> copy_task_;
    std::jthread monitor_;
};

} // namespace kvcache
