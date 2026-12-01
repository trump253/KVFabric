#include "control_rpc.h"

#include <grpcpp/server_builder.h>
#include <grpcpp/server.h>
#include <grpcpp/security/server_credentials.h>
#include <algorithm>
#include <charconv>
#include <deque>
#include <iostream>
#include <map>
#include <mutex>
#include <unordered_map>

namespace {
using namespace kvcache;
using Clock = std::chrono::steady_clock;

struct Storage {
    ctl::Node info;
    Clock::time_point heartbeat;
    std::string copy_job;
    std::uint64_t entries = 0, pending = 0, last_pick = 0;
};

struct Copy {
    std::string key, node, writer;
    bool ready = false;
    std::string source_ticket;
    bool dispatched = false;
};

struct ObjectEntry {
    std::vector<std::string> tickets;  // At most two, including pending copies.
    Clock::time_point window_start{};
    unsigned reads = 0;
    unsigned cursor = 0;
};

class Directory final : public ctl::Directory::Service {
public:
    Directory(std::chrono::milliseconds ttl, unsigned threshold) : ttl_(ttl), threshold_(threshold) {}

    grpc::Status Heartbeat(grpc::ServerContext*, const ctl::Node* node, ctl::Ack* out) override {
        if (node->id().empty() || node->incarnation().empty() || node->address().empty() ||
            !node->port() || node->port() > 65535 || !node->slots() || !node->page_size()) {
            return {grpc::StatusCode::INVALID_ARGUMENT, "invalid node"};
        }
        std::lock_guard lock(mutex_);
        expire();
        auto& storage = nodes_[node->id()];
        if (storage.info.id().empty()) storage.info = *node;
        if (storage.info.incarnation() != node->incarnation() || storage.info.address() != node->address() ||
            storage.info.port() != node->port() || storage.info.slots() != node->slots() ||
            storage.info.page_size() != node->page_size()) return grpc::Status::OK;
        if (node->accepts_copy() && !storage.copy_job.empty()) {
            auto& copy = copies_.at(storage.copy_job);
            if (!copy.dispatched) {
                auto* plan = out->mutable_copy();
                plan->set_source_ticket(copy.source_ticket);
                *plan->mutable_destination() = location(nodes_.at(copy.node), storage.copy_job);
                copy.dispatched = true;
            }
        }
        storage.heartbeat = Clock::now();
        out->set_ok(true);
        return grpc::Status::OK;
    }

    grpc::Status Locate(grpc::ServerContext*, const ctl::Query* request, ctl::Routes* out) override {
        if (request->objects_size() > 1024) return {grpc::StatusCode::INVALID_ARGUMENT, "too many keys"};
        std::lock_guard lock(mutex_);
        expire();
        for (const auto& object : request->objects()) {
            auto* row = out->add_rows();
            if (object.key().empty() || object.key().size() > 1024) {
                row->set_state(ctl::INVALID);
                continue;
            }
            auto it = keys_.find(object.key());
            if (it != keys_.end()) {
                auto& entry = it->second;
                const auto& first = copies_.at(entry.tickets.front());
                if (!request->writer().empty() && object.size() != nodes_.at(first.node).info.page_size()) {
                    row->set_state(ctl::INVALID);
                } else if (first.ready) {
                    row->set_state(ctl::READY);
                    // Rotation happens only for GET. Metadata probes do not consume a turn.
                    auto index = entry.cursor % entry.tickets.size();
                    for (std::size_t n = 0; n < entry.tickets.size(); ++n) {
                        const auto& ticket = entry.tickets[(index+n) % entry.tickets.size()];
                        const auto& copy = copies_.at(ticket);
                        if (copy.ready) *row->add_locations() = location(nodes_.at(copy.node), ticket);
                    }
                    if (request->reading_pages()) {
                        ++entry.cursor;
                        consider_copy(entry);
                    }
                } else if (!request->writer().empty() && request->writer() == first.writer) {
                    row->set_state(ctl::RESERVED);
                    *row->add_locations() = location(nodes_.at(first.node), entry.tickets.front());
                } else if (!request->writer().empty()) {
                    row->set_state(ctl::FULL);
                }
                continue;
            }
            if (request->writer().empty()) continue;
            Storage* target = nullptr;
            bool size_supported = false;
            for (auto& [id, node] : nodes_) {
                if (object.size() != node.info.page_size()) continue;
                size_supported = true;
                if (node.pending >= node.info.slots()) continue;
                // Empty slots first; fully populated nodes may replace local LRU pages.
                if (!target || load(node) < load(*target) ||
                    (load(node) == load(*target) && node.last_pick < target->last_pick)) target = &node;
            }
            if (!target) {
                row->set_state(size_supported || nodes_.empty() ? ctl::FULL : ctl::INVALID);
                continue;
            }
            auto& entry = keys_[object.key()];
            const auto ticket = reserve(entry, object.key(), *target, request->writer(), {});
            row->set_state(ctl::RESERVED);
            *row->add_locations() = location(*target, ticket);
        }
        return grpc::Status::OK;
    }

    grpc::Status Update(grpc::ServerContext*, const ctl::Updates* request, ctl::Decisions* out) override {
        if (request->events_size() > 1024) return {grpc::StatusCode::INVALID_ARGUMENT, "too many events"};
        std::lock_guard lock(mutex_);
        expire();
        auto node = nodes_.find(request->node());
        for (const auto& event : request->events()) {
            auto it = copies_.find(event.ticket());
            if (node == nodes_.end() || node->second.info.incarnation() != request->incarnation() ||
                it == copies_.end() || it->second.node != node->first) {
                out->add_ok(false);
                out->add_published(false);
                continue;
            }
            auto& copy = it->second;
            out->add_published(copy.ready);
            switch (event.action()) {
            case ctl::READ: out->add_ok(copy.ready); break;
            case ctl::WRITE: out->add_ok(event.size() == node->second.info.page_size()); break;
            case ctl::COMMIT:
                if (!copy.ready) {
                    clear_copy_job(copy);
                    copy.ready = true;
                    copy.writer.clear();
                    --node->second.pending;
                    ++node->second.entries;
                }
                out->add_ok(true);
                break;
            case ctl::DROP: erase(event.ticket()); out->add_ok(true); break;
            default: out->add_ok(false); break;
            }
        }
        return grpc::Status::OK;
    }

private:
    static double load(const Storage& node) {
        return static_cast<double>(node.entries + node.pending) / node.info.slots();
    }

    static ctl::Location location(const Storage& node, const std::string& ticket) {
        ctl::Location loc;
        loc.set_node(node.info.id());
        loc.set_address(node.info.address());
        loc.set_port(node.info.port());
        loc.set_page_size(node.info.page_size());
        loc.set_ticket(ticket);
        return loc;
    }

    std::string reserve(ObjectEntry& entry, std::string key, Storage& target,
                        std::string writer, std::string source) {
        auto ticket = unique_id();
        copies_.emplace(ticket, Copy{std::move(key), target.info.id(), std::move(writer), false, std::move(source)});
        entry.tickets.push_back(ticket);
        pending_.emplace_back(Clock::now() + ttl_, ticket);
        ++target.pending;
        target.last_pick = ++round_;
        return ticket;
    }

    void consider_copy(ObjectEntry& entry) {
        if (!threshold_ || entry.tickets.size() != 1) return;
        const auto now = Clock::now();
        if (now - entry.window_start >= std::chrono::seconds(1)) {
            entry.reads = 0;
            entry.window_start = now;
        }
        if (++entry.reads < threshold_) return;
        const auto source_ticket = entry.tickets.front();
        const auto& original = copies_.at(source_ticket);
        auto& source = nodes_.at(original.node);
        if (!source.copy_job.empty()) return;
        Storage* target = nullptr;
        for (auto& [id, node] : nodes_) {
            if (id == original.node || node.info.page_size() != source.info.page_size() ||
                node.entries + node.pending >= node.info.slots()) continue;
            if (!target || load(node) < load(*target)) target = &node;
        }
        if (target) source.copy_job = reserve(entry, original.key, *target, {}, source_ticket);
    }

    void clear_copy_job(Copy& copy) {
        if (copy.source_ticket.empty()) return;
        const auto source = copies_.find(copy.source_ticket);
        if (source != copies_.end()) nodes_.at(source->second.node).copy_job.clear();
        copy.source_ticket.clear();
    }

    // Dropping a source also revokes an unfinished copy of that generation. Once
    // committed, either replica can independently survive eviction or node loss.
    void erase(std::string ticket) {
        const auto it = copies_.find(ticket);
        if (it == copies_.end()) return;
        auto& copy = it->second;
        const auto key = copy.key;
        auto& node = nodes_.at(copy.node);
        if (copy.ready) --node.entries;
        else --node.pending;
        clear_copy_job(copy);
        auto& tickets = keys_.at(key).tickets;
        std::erase(tickets, ticket);
        copies_.erase(it);
        if (tickets.empty()) {
            keys_.erase(key);
        } else if (copies_.at(tickets.front()).source_ticket == ticket) {
            erase(tickets.front());
        }
        if (node.copy_job == ticket || !copies_.contains(node.copy_job)) node.copy_job.clear();
    }

    void expire() {
        const auto now = Clock::now();
        while (!pending_.empty() && pending_.front().first <= now) {
            auto it = copies_.find(pending_.front().second);
            if (it != copies_.end() && !it->second.ready) erase(it->first);
            pending_.pop_front();
        }
        for (auto n = nodes_.begin(); n != nodes_.end();) {
            if (now - n->second.heartbeat < ttl_) { ++n; continue; }
            std::vector<std::string> lost;
            for (const auto& [ticket, copy] : copies_)
                if (copy.node == n->first) lost.push_back(ticket);
            for (const auto& ticket : lost) erase(ticket);
            n = nodes_.erase(n);
        }
    }

    std::chrono::milliseconds ttl_;
    unsigned threshold_;
    std::mutex mutex_;
    std::map<std::string, Storage> nodes_;
    std::unordered_map<std::string, Copy> copies_;
    std::unordered_map<std::string, ObjectEntry> keys_;
    std::deque<std::pair<Clock::time_point,std::string>> pending_;
    std::uint64_t round_ = 0;
};
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 4) throw std::invalid_argument("usage: kvfabric_master [listen_address:port [lease_ms [hot_reads_per_second]]]");
        const auto ttl = argc > 2 ? std::stol(argv[2]) : 10000L;
        if (ttl < 300 || ttl > 3600000) throw std::invalid_argument("lease_ms must be 300..3600000");
        const long threshold = argc > 3 ? std::stol(argv[3]) : 0;
        if (threshold < 0 || threshold > 1000000) throw std::invalid_argument("invalid hot read threshold");
        Directory directory{std::chrono::milliseconds(ttl), static_cast<unsigned>(threshold)};
        grpc::ServerBuilder builder;
        int port = 0;
        builder.AddListeningPort(argc > 1 ? argv[1] : "127.0.0.1:7500", grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(&directory);
        auto server = builder.BuildAndStart();
        if (!server || !port) throw std::runtime_error("cannot listen");
        std::cout << "LISTEN " << port << std::endl;
        server->Wait();
    } catch (const std::exception& e) {
        std::cerr << "kvfabric_master: " << e.what() << '\n';
        return 1;
    }
}
