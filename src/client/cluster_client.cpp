#include "kvcache/cluster_client.h"
#include "control_rpc.h"
#include "protocol.h"

#include <boost/asio/post.hpp>
#include <boost/asio/thread_pool.hpp>

#include <algorithm>
#include <functional>
#include <future>
#include <limits>
#include <mutex>
#include <semaphore>
#include <unordered_map>

namespace kvcache {
namespace {

struct Job {
    std::size_t index;
    ctl::Location location;
    ctl::Location fallback;
};

// One directory window has at most 64 destinations. Use a total pointer order
// across independent allocations, and keep aliased writes in input order.
bool destinations_overlap(std::span<const std::span<std::byte>> destinations) {
    const std::less<const std::byte*> before;
    for (std::size_t i = 0; i < destinations.size(); ++i) {
        const auto a = destinations[i];
        if (a.empty()) continue;
        for (auto b : destinations.first(i)) {
            if (!b.empty() && before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size())) {
                return true;
            }
        }
    }
    return false;
}

}  // namespace

struct ClusterClient::Session {
    Session(const std::string& endpoint, std::size_t limit)
        : stub(directory_stub(endpoint)), connections_per_node(limit) {
        if (limit == 0 || limit > 16)
            throw std::invalid_argument("connections_per_node must be in [1,16]");
    }

    std::shared_ptr<TcpClient> connection(const ctl::Location& location) {
        const std::string endpoint = location.address() + ":" + std::to_string(location.port());
        std::lock_guard lock(mutex);
        // The pool owns one reference per socket. A transfer holds another
        // until its frame and any single-item retries have completed.
        auto& pool = clients[endpoint];
        std::shared_ptr<TcpClient>* least_busy = nullptr;
        long lowest = std::numeric_limits<long>::max();
        for (auto& client : pool) {
            const auto references = client.use_count();
            if (references < lowest) {
                least_busy = &client;
                lowest = references;
            }
        }
        if (pool.size() < connections_per_node && lowest != 1) {
            return pool.emplace_back(std::make_shared<TcpClient>(location.address(), location.port()));
        }
        return *least_busy;
    }

    void transfer(wire::Op op, std::span<const Job> jobs, std::span<const PutPage> pages,
                  std::span<const std::span<std::byte>> dst, std::vector<PageResult>& results) {
        const bool put = op == wire::Op::put;
        for (std::size_t first = 0; first < jobs.size();) {
            std::vector<std::string> tickets;
            std::vector<PutPage> writes;
            std::vector<std::span<std::byte>> targets;
            std::size_t request_size = 0, reply_size = 0;
            auto end = first;
            for (; end < jobs.size(); ++end) {
                const auto& job = jobs[end];
                const auto& ticket = job.location.ticket();
                const auto request_bytes = 8 + ticket.size() + (put ? pages[job.index].data.size() : 0);
                const auto reply_bytes = 8u + (op == wire::Op::get ? job.location.page_size() : 0u);
                if (request_bytes > wire::max_body - request_size || reply_bytes > wire::max_body - reply_size) break;
                request_size += request_bytes;
                reply_size += reply_bytes;
                tickets.push_back(ticket);
                if (!dst.empty()) targets.push_back(dst[job.index]);
                if (put) writes.push_back({ticket, pages[job.index].data});
            }
            if (end == first) {
                results[jobs[first++].index].status = TransferStatus::too_large;
                continue;
            }
            try {
                auto client = connection(jobs.front().location);
                std::vector<PageResult> batch;
                if (put) batch = client->put(writes);
                else if (!targets.empty()) {
                    for (auto status : client->get_into(tickets, targets)) batch.push_back({status, {}});
                } else if (op == wire::Op::get) batch = client->get(tickets);
                else batch = client->exists(tickets);
                for (auto i = first; i < end; ++i) {
                    auto& result = results[jobs[i].index];
                    result = std::move(batch[i-first]);
                    if (op == wire::Op::get && result.status == TransferStatus::too_large) {
                        const auto key = std::span(tickets).subspan(i-first, 1);
                        if (targets.empty()) result = std::move(client->get(key).front());
                        else result.status = client->get_into(key, std::span(targets).subspan(i-first, 1)).front();
                    }
                }
            } catch (const std::exception&) {
                // A failed read is a cache miss; a timed-out write has an unknown outcome.
                for (auto i = first; i < end; ++i)
                    results[jobs[i].index] = {put ? TransferStatus::no_capacity : TransferStatus::miss, {}};
            }
            if (!put) {
                for (auto i = first; i < end; ++i) {
                    auto& result = results[jobs[i].index];
                    const auto& spare = jobs[i].fallback;
                    if (result.status == TransferStatus::ok || spare.ticket().empty()) continue;
                    try {
                        const std::span key(&spare.ticket(), 1);
                        auto alternate = connection(spare);
                        if (!dst.empty()) {
                            result.status = alternate->get_into(key, dst.subspan(jobs[i].index, 1)).front();
                        } else {
                            auto reply = op == wire::Op::get ? alternate->get(key) : alternate->exists(key);
                            result = std::move(reply.front());
                        }
                    } catch (const std::exception&) {
                        result = {TransferStatus::miss, {}};
                    }
                }
            }
            first = end;
        }
    }

    std::vector<PageResult> run(wire::Op op, std::span<const PutPage> pages,
                                std::span<const std::string> keys,
                                std::span<const std::span<std::byte>> dst = {}) {
        const bool put = op == wire::Op::put;
        const auto size = put ? pages.size() : keys.size();
        // Apply backpressure on the caller before allocating directory windows
        // or posting groups. Each admitted call posts at most one 64-item window.
        admission.acquire();
        struct Permit {
            std::counting_semaphore<16>& slots;
            ~Permit() { slots.release(); }
        } permit{admission};
        const auto& writer = writer_id;
        std::vector<PageResult> results(size, {TransferStatus::miss, {}});
        for (std::size_t base = 0; base < size; base += wire::max_items) {
            const auto count = std::min(wire::max_items, size - base);
            ctl::Query query;
            if (put) query.set_writer(writer);
            query.set_reading_pages(op == wire::Op::get);
            for (std::size_t i = base; i < base + count; ++i) {
                auto* object = query.add_objects();
                const auto& key = put ? pages[i].key : keys[i];
                // Leave an invalid key empty instead of sending an unbounded string.
                if (key.size() <= wire::max_key) object->set_key(key);
                if (put) object->set_size(pages[i].data.size());
            }
            ctl::Routes routes;
            call_rpc(*stub, &ctl::Directory::Stub::Locate, query, routes);
            if (routes.rows_size() != static_cast<int>(count)) throw std::runtime_error("incomplete directory response");
            const bool ordered = !dst.empty() && destinations_overlap(dst.subspan(base, count));
            std::vector<std::vector<Job>> groups;
            std::unordered_map<std::string, std::size_t> node_groups;
            for (std::size_t j = 0; j < count; ++j) {
                const auto& row = routes.rows(static_cast<int>(j));
                auto& result = results[base + j];
                if (row.state() == ctl::FULL) result.status = TransferStatus::no_capacity;
                else if (row.state() == ctl::INVALID) result.status = TransferStatus::invalid_page;
                else if (row.state() == ctl::READY && put) result.status = TransferStatus::already_present;
                else if (row.locations_size()) {
                    const auto& loc = row.locations(0);
                    auto group = groups.size();
                    if (!ordered) group = node_groups.try_emplace(loc.node(), group).first->second;
                    if (group == groups.size()) groups.emplace_back();
                    groups[group].push_back({base + j, loc, row.locations_size() > 1
                        ? row.locations(1) : ctl::Location{}});
                }
            }
            if (ordered || groups.size() <= 1) {
                for (const auto& group : groups) transfer(op, group, pages, dst, results);
                continue;
            }

            // One pool per SDK, initialized only when a window spans multiple nodes.
            std::call_once(start_workers, [this] {
                workers = std::make_unique<boost::asio::thread_pool>(4);
            });
            std::vector<std::future<void>> completed;
            completed.reserve(groups.size());
            try {
                for (const auto& group : groups) {
                    std::packaged_task<void()> task([&, jobs = std::span(group)] {
                        transfer(op, jobs, pages, dst, results);
                    });
                    completed.push_back(task.get_future());
                    boost::asio::post(*workers, std::move(task));
                }
                for (auto& done : completed) done.get();
            } catch (...) {
                // Even if submission or a worker throws, all borrowed buffers
                // and the disjoint slots in results must outlive submitted work.
                for (auto& done : completed) if (done.valid()) done.wait();
                throw;
            }
        }
        return results;
    }

    std::once_flag start_workers;
    std::unique_ptr<boost::asio::thread_pool> workers;
    std::unique_ptr<ctl::Directory::Stub> stub;
    const std::string writer_id = unique_id();
    const std::size_t connections_per_node;
    std::counting_semaphore<16> admission{16};
    std::mutex mutex;
    std::unordered_map<std::string, std::vector<std::shared_ptr<TcpClient>>> clients;
};

ClusterClient::ClusterClient(std::string endpoint, std::size_t connections_per_node)
    : session_(std::make_unique<Session>(endpoint, connections_per_node)) {}
ClusterClient::~ClusterClient() = default;

std::vector<PageResult> ClusterClient::put(std::span<const PutPage> pages) {
    return session_->run(wire::Op::put, pages, {});
}
std::vector<PageResult> ClusterClient::get(std::span<const std::string> keys) {
    return session_->run(wire::Op::get, {}, keys);
}
std::vector<TransferStatus> ClusterClient::get_into(std::span<const std::string> keys,
                                                    std::span<const std::span<std::byte>> dst) {
    if (keys.size() != dst.size()) throw std::invalid_argument("keys and destinations differ in count");
    std::vector<TransferStatus> status;
    status.reserve(keys.size());
    for (const auto& row : session_->run(wire::Op::get, {}, keys, dst)) status.push_back(row.status);
    return status;
}
std::vector<PageResult> ClusterClient::exists(std::span<const std::string> keys) {
    return session_->run(wire::Op::exists, {}, keys);
}
}  // namespace kvcache
