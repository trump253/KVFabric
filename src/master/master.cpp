#include "control_rpc.h"

#include <grpcpp/server_builder.h>
#include <grpcpp/server.h>
#include <grpcpp/security/server_credentials.h>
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
    std::uint64_t entries = 0, pending = 0, last_pick = 0;
};

struct Copy {
    std::string key, node, writer;
    bool ready = false;
};

class Directory final : public ctl::Directory::Service {
public:
    explicit Directory(std::chrono::milliseconds ttl) : ttl_(ttl) {}

    grpc::Status Heartbeat(grpc::ServerContext*, const ctl::Node* node, ctl::Ack* out) override {
        if (node->id().empty() || node->incarnation().empty() || node->address().empty() ||
            !node->port() || node->port() > 65535 || !node->slots() || !node->page_size()) {
            return {grpc::StatusCode::INVALID_ARGUMENT, "invalid node"};
        }
        std::lock_guard lock(mutex_);
        expire();
        auto& storage = nodes_[node->id()];
        if (storage.info.id().empty()) storage.info = *node;
        if (storage.info.SerializeAsString() != node->SerializeAsString()) return grpc::Status::OK;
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
                auto& copy = copies_.at(it->second);
                const auto& node = nodes_.at(copy.node);
                if (!request->writer().empty() && object.size() != node.info.page_size()) {
                    row->set_state(ctl::INVALID);
                } else if (copy.ready || (!request->writer().empty() && request->writer() == copy.writer)) {
                    row->set_state(copy.ready ? ctl::READY : ctl::RESERVED);
                    location(*row, node, it->second);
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
            auto ticket = unique_id();
            auto deadline = Clock::now() + ttl_;
            copies_.emplace(ticket, Copy{object.key(), target->info.id(), request->writer()});
            keys_.emplace(object.key(), ticket);
            pending_.emplace_back(deadline, ticket);
            ++target->pending;
            target->last_pick = ++round_;
            row->set_state(ctl::RESERVED);
            location(*row, *target, ticket);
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
                    copy.ready = true;
                    copy.writer.clear();
                    --node->second.pending;
                    ++node->second.entries;
                }
                out->add_ok(true);
                break;
            case ctl::DROP: erase(it); out->add_ok(true); break;
            default: out->add_ok(false); break;
            }
        }
        return grpc::Status::OK;
    }

private:
    static double load(const Storage& node) {
        return static_cast<double>(node.entries + node.pending) / node.info.slots();
    }

    static void location(ctl::Route& row, const Storage& node, const std::string& ticket) {
        auto* loc = row.add_locations();
        loc->set_node(node.info.id());
        loc->set_address(node.info.address());
        loc->set_port(node.info.port());
        loc->set_page_size(node.info.page_size());
        loc->set_ticket(ticket);
    }

    using Copies = std::unordered_map<std::string, Copy>;
    void erase(Copies::iterator it) {
        auto& node = nodes_.at(it->second.node);
        if (it->second.ready) --node.entries;
        else --node.pending;
        keys_.erase(it->second.key);
        copies_.erase(it);
    }

    void expire() {
        const auto now = Clock::now();
        while (!pending_.empty() && pending_.front().first <= now) {
            auto it = copies_.find(pending_.front().second);
            if (it != copies_.end() && !it->second.ready) erase(it);
            pending_.pop_front();
        }
        for (auto n = nodes_.begin(); n != nodes_.end();) {
            if (now - n->second.heartbeat < ttl_) { ++n; continue; }
            for (auto it = copies_.begin(); it != copies_.end();) {
                if (it->second.node == n->first) erase(it++);
                else ++it;
            }
            n = nodes_.erase(n);
        }
    }

    std::chrono::milliseconds ttl_;
    std::mutex mutex_;
    std::map<std::string, Storage> nodes_;
    Copies copies_;
    std::unordered_map<std::string, std::string> keys_;
    std::deque<std::pair<Clock::time_point,std::string>> pending_;
    std::uint64_t round_ = 0;
};
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 3) throw std::invalid_argument("usage: kvfabric_master [listen_address:port [lease_ms]]");
        const auto ttl = argc > 2 ? std::stol(argv[2]) : 10000L;
        if (ttl < 300 || ttl > 3600000) throw std::invalid_argument("lease_ms must be 300..3600000");
        Directory directory{std::chrono::milliseconds(ttl)};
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
