#include "node_control.h"
#include "kvcache/tcp_client.h"
#include <bitset>
#include <iostream>

namespace kvcache {

NodeControl::NodeControl(const std::string& endpoint, std::string id, std::string address,
                         unsigned port, std::size_t page_size, std::size_t slots, CacheManager& cache)
    : stub_(directory_stub(endpoint)), cache_(cache) {
    node_.set_id(std::move(id));
    node_.set_incarnation(unique_id());
    node_.set_address(std::move(address));
    node_.set_port(port);
    node_.set_page_size(page_size);
    node_.set_slots(slots);
    heartbeat();
    monitor_ = std::jthread([this](std::stop_token stop) {
        while (!stop.stop_requested()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            if (stop.stop_requested()) break;
            try { heartbeat(); }
            catch (const std::exception& e) { std::cerr << "heartbeat: " << e.what() << '\n'; }
        }
    });
}

void NodeControl::heartbeat() {
    if (copy_task_.valid() && copy_task_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        try { copy_task_.get(); }
        catch (const std::exception& e) { std::cerr << "replica copy: " << e.what() << '\n'; }
    }
    auto heartbeat = node_;
    heartbeat.set_accepts_copy(!copy_task_.valid());
    ctl::Ack response;
    call_rpc(*stub_, &ctl::Directory::Stub::Heartbeat, heartbeat, response);
    if (!response.ok()) throw std::runtime_error("node ID already has a live incarnation");
    if (response.has_copy()) {
        copy_task_ = std::async(std::launch::async, [this, plan = response.copy()] {
            auto source = cache_.get(plan.source_ticket());
            if (!source) return;  // The target reservation expires.
            const auto& dst = plan.destination();
            TcpClient target(dst.address(), dst.port(), std::chrono::seconds(2));
            const PutPage page{dst.ticket(), source.bytes()};
            (void)target.put(std::span(&page, 1));
        });
    }
    auto drops = batch();
    {
        std::lock_guard lock(drop_mutex_);
        for (const auto& ticket : pending_drops_) {
            event(drops, ctl::DROP, ticket);
            if (drops.events_size() == 256) break;
        }
    }
    if (drops.events_size()) {
        ctl::Decisions ignored;
        call_rpc(*stub_, &ctl::Directory::Stub::Update, drops, ignored);
        std::lock_guard lock(drop_mutex_);
        for (const auto& removed : drops.events()) pending_drops_.erase(removed.ticket());
    }
}

std::vector<std::unique_lock<std::mutex>> NodeControl::lock_writes(const ctl::Updates& checks) {
    std::bitset<writer_stripes> needed;
    for (const auto& e : checks.events())
        needed.set(std::hash<std::string>{}(e.ticket()) % writer_locks_.size());
    std::vector<std::unique_lock<std::mutex>> held;
    held.reserve(needed.count());
    for (std::size_t i = 0; i < needed.size(); ++i)
        if (needed[i]) held.emplace_back(writer_locks_[i]); // consistent order across batches
    return held;
}

ctl::Updates NodeControl::batch() const {
    ctl::Updates batch;
    batch.set_node(node_.id());
    batch.set_incarnation(node_.incarnation());
    return batch;
}

void NodeControl::event(ctl::Updates& batch, ctl::Action action, std::string_view ticket,
                        std::size_t size) {
    auto* e = batch.add_events();
    e->set_action(action);
    e->set_ticket(ticket.data(), ticket.size());
    e->set_size(size);
}

ctl::Decisions NodeControl::apply(const ctl::Updates& request) {
    ctl::Decisions result;
    if (request.events_size()) {
        try {
            call_rpc(*stub_, &ctl::Directory::Stub::Update, request, result);
        } catch (...) {
            // Eviction already happened locally. Retry the versioned removal on heartbeat.
            std::lock_guard lock(drop_mutex_);
            for (const auto& e : request.events())
                if (e.action() == ctl::DROP) pending_drops_.insert(e.ticket());
            throw;
        }
        if (result.ok_size() != request.events_size() || result.published_size() != request.events_size()) throw std::runtime_error("incomplete directory update");
    }
    return result;
}

} // namespace kvcache
