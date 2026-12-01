#pragma once

#include "control_rpc.h"
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace kvcache {

// The stored TCP keys are opaque version tickets; page bytes never enter these RPCs.
class NodeControl {
public:
    NodeControl(const std::string& endpoint, std::string id, std::string address,
                unsigned port, std::size_t page_size, std::size_t slots);
    ctl::Updates batch() const;
    ctl::Decisions apply(const ctl::Updates& request);
    static void event(ctl::Updates& batch, ctl::Action action, std::string_view ticket,
                      std::size_t size = 0);
private:
    void heartbeat();
    std::unique_ptr<ctl::Directory::Stub> stub_;
    ctl::Node node_;
    std::mutex drop_mutex_;
    std::set<std::string> pending_drops_;
    std::jthread monitor_;
};

} // namespace kvcache
