#include "kvcache/cache_manager.h"
#include "protocol.h"
#include "node_control.h"

#include <boost/asio.hpp>
#include <boost/beast/core/tcp_stream.hpp>

#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <thread>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace asio = boost::asio;
namespace wire = kvcache::wire;
using asio::ip::tcp;
using kvcache::TransferStatus;
using TimedStream = boost::beast::tcp_stream;
constexpr std::size_t max_connections = 32;

TransferStatus put_status(kvcache::PutResult result) {
    switch (result) {
    case kvcache::PutResult::stored: return TransferStatus::ok;
    case kvcache::PutResult::already_present: return TransferStatus::already_present;
    case kvcache::PutResult::no_capacity: return TransferStatus::no_capacity;
    case kvcache::PutResult::invalid_page: return TransferStatus::invalid_page;
    }
    throw std::logic_error("unexpected cache result");
}

struct ReplyPart {
    wire::ItemPrefix prefix;
    kvcache::ReadHandle page;
};

struct IncomingPut {
    std::string key;
    kvcache::CacheManager::PendingPut reserved;
    std::vector<std::byte> staging;
};

// No index entry or victim is touched until every item has arrived and the
// final framing check succeeded. Input views borrow this coroutine's caller.
asio::awaitable<void> receive_put(TimedStream& stream, wire::Header header, kvcache::CacheManager& cache,
                                  std::vector<IncomingPut>& owners, std::vector<wire::RequestItem>& items) {
    owners.resize(header.count);
    items.reserve(header.count);
    std::size_t remaining = header.body_size;
    for (auto& item : owners) {
        wire::ItemPrefix prefix;
        if (remaining < prefix.size()) throw std::runtime_error("short PUT prefix");
        co_await asio::async_read(stream, asio::buffer(prefix), asio::use_awaitable);
        remaining -= prefix.size();
        const auto [key_length, size] = wire::request_lengths(header.op, prefix);
        if (key_length > remaining || size > remaining - key_length)
            throw std::runtime_error("incomplete PUT item");
        remaining -= key_length + size;
        item.key.resize(key_length);
        co_await asio::async_read(stream, asio::buffer(item.key), asio::use_awaitable);
        item.reserved = cache.reserve_put(item.key, size);
        auto dest = item.reserved.bytes();
        if (!item.reserved) {
            item.staging.resize(size);
            dest = item.staging;
        }
        co_await asio::async_read(stream, asio::buffer(dest.data(), dest.size()), asio::use_awaitable);
        items.push_back({item.key, dest});
    }
    if (remaining) throw std::runtime_error("trailing PUT bytes");
}

// A single batch is processed in order. All wire fields have been validated
// before the first write, and node publication follows the local data copy.
std::vector<ReplyPart> process_batch(const std::vector<wire::RequestItem>& items, wire::Op op,
                                     kvcache::CacheManager& cache, kvcache::NodeControl* control,
                                     std::size_t& reply_size, std::span<IncomingPut> incoming) {
    using namespace kvcache;
    std::vector<std::unique_lock<std::mutex>> writer_locks;
    ctl::Decisions allowed;
    ctl::Updates updates;
    std::vector<std::pair<std::size_t,int>> commits;
    if (control) {
        auto checks = control->batch();
        for (const auto& item : items)
            NodeControl::event(checks, op == wire::Op::put ? ctl::WRITE : ctl::READ, item.key, item.data.size());
        if (op == wire::Op::put) writer_locks = control->lock_writes(checks);
        allowed = control->apply(checks);
        updates = control->batch();
    }
    std::vector<ReplyPart> parts(items.size());
    for (std::size_t i = 0; i < items.size(); ++i) {
        const std::string key(items[i].key);
        auto& part = parts[i];
        TransferStatus status = TransferStatus::miss;
        if (control && !allowed.ok(static_cast<int>(i))) {
            status = op == wire::Op::put ? TransferStatus::invalid_page : TransferStatus::miss;
        } else if (op == wire::Op::put && control && allowed.published(static_cast<int>(i))) {
            // A retry may acknowledge the original immutable page, never recreate
            // an evicted version with bytes supplied later.
            status = cache.contains(key) ? TransferStatus::already_present : TransferStatus::no_capacity;
            if (status == TransferStatus::no_capacity) NodeControl::event(updates, ctl::DROP, key);
        } else if (op == wire::Op::put) {
            std::string victim;
            const auto result = !incoming.empty() && incoming[i].reserved
                                ? std::move(incoming[i].reserved).publish(&victim)
                                : cache.put(key, items[i].data, &victim);
            status = put_status(result);
            if (control) {
                if (!victim.empty()) NodeControl::event(updates, ctl::DROP, victim);
                if (status == TransferStatus::ok || status == TransferStatus::already_present) {
                    commits.emplace_back(i, updates.events_size());
                    NodeControl::event(updates, ctl::COMMIT, key);
                } else NodeControl::event(updates, ctl::DROP, key);
            }
        } else if (op == wire::Op::exists) {
            status = cache.contains(key) ? TransferStatus::ok : TransferStatus::miss;
        } else {
            bool no_buffer = false;
            auto page = cache.get(key, &no_buffer);
            if (no_buffer) status = TransferStatus::no_capacity;
            if (page) {
                if (page.bytes().size() > wire::max_body - reply_size) {
                    status = TransferStatus::too_large;
                } else {
                    reply_size += page.bytes().size();
                    part.page = std::move(page);
                    status = TransferStatus::ok;
                }
            }
        }
        if (control && status == TransferStatus::miss && allowed.ok(static_cast<int>(i)))
            NodeControl::event(updates, ctl::DROP, key);
        part.prefix = wire::item_prefix(static_cast<std::uint32_t>(status),
                                        static_cast<std::uint32_t>(part.page.bytes().size()));
    }
    if (control) {
        auto results = control->apply(updates);
        for (auto [index, event] : commits)
            if (!results.ok(event))
                parts[index].prefix = wire::item_prefix(static_cast<std::uint32_t>(TransferStatus::no_capacity), 0);
    }
    return parts;
}

// Each of at most 32 sessions submits at most one blocking batch at a time.
struct WorkQueue {
    explicit WorkQueue(std::size_t threads) : pool(threads) {}
    asio::thread_pool pool;
    std::atomic<unsigned> queued{0}, peak{0};

    void submitted() {
        auto count = queued.fetch_add(1, std::memory_order_relaxed) + 1;
        auto high = peak.load(std::memory_order_relaxed);
        while (high < count && !peak.compare_exchange_weak(high, count, std::memory_order_relaxed)) {}
    }
};

asio::awaitable<void> serve(TimedStream& stream, kvcache::CacheManager& cache,
                            std::chrono::milliseconds timeout, kvcache::NodeControl* control,
                            WorkQueue* workers, bool direct_put) {
    stream.socket().set_option(tcp::no_delay(true));
    for (;;) {
        stream.expires_after(timeout);
        wire::HeaderBytes header_bytes;
        co_await asio::async_read(stream, asio::buffer(header_bytes), asio::use_awaitable);
        auto header = wire::decode_header(header_bytes, false);
        std::vector<ReplyPart> parts;
        std::size_t reply_size = header.count * sizeof(wire::ItemPrefix);
        {
            std::vector<std::byte> body;
            std::vector<IncomingPut> incoming;
            std::vector<wire::RequestItem> items;
            if (direct_put && header.op == wire::Op::put) {
                co_await receive_put(stream, header, cache, incoming, items);
            } else {
                body.resize(header.body_size);
                co_await asio::async_read(stream, asio::buffer(body), asio::use_awaitable);
                items = wire::decode_request(header, body);
            }
            if (workers) {
                // The enclosing coroutine owns the input bytes until the worker returns.
                workers->submitted();
                parts = co_await asio::co_spawn(workers->pool, [&]() -> asio::awaitable<std::vector<ReplyPart>> {
                    workers->queued.fetch_sub(1, std::memory_order_relaxed);
                    co_return process_batch(items, header.op, cache, control, reply_size, incoming);
                }, asio::use_awaitable);
            } else {
                parts = process_batch(items, header.op, cache, control, reply_size, incoming);
            }
        }

        header.body_size = static_cast<std::uint32_t>(reply_size);
        header_bytes = wire::encode_header(header, true);
        std::vector<asio::const_buffer> buffers;
        buffers.reserve(1 + 2 * parts.size());
        buffers.push_back(asio::buffer(header_bytes));
        for (const auto& part : parts) {
            buffers.push_back(asio::buffer(part.prefix));
            if (part.page) {
                auto bytes = part.page.bytes();
                buffers.emplace_back(bytes.data(), bytes.size());
            }
        }
        // Each part owns the cache slot borrowed by its Asio buffer until completion.
        co_await asio::async_write(stream, buffers, asio::use_awaitable);
    }
}

using Sessions = std::set<std::shared_ptr<TimedStream>>;

asio::awaitable<void> accept_clients(tcp::acceptor& acceptor, asio::io_context& io,
                                     bool multithreaded, Sessions& sessions, kvcache::CacheManager& cache,
                                     std::chrono::milliseconds timeout, kvcache::NodeControl* control,
                                     WorkQueue* workers, bool direct_put) {
    for (;;) {
        asio::any_io_executor executor = io.get_executor();
        if (multithreaded) executor = asio::make_strand(io);
        tcp::socket socket(executor);
        boost::system::error_code ec;
        co_await acceptor.async_accept(socket, asio::redirect_error(asio::use_awaitable, ec));
        if (!acceptor.is_open()) co_return;
        if (ec) throw boost::system::system_error(ec);
        if (sessions.size() == max_connections) continue;
        auto stream = std::make_shared<TimedStream>(std::move(socket));
        sessions.insert(stream);
        // Registry changes share the acceptor strand. A session's stream, timers
        // and I/O completions all use its own executor, including shutdown.
        asio::co_spawn(executor, serve(*stream, cache, timeout, control, workers, direct_put),
            asio::bind_executor(acceptor.get_executor(), [&sessions, &acceptor, stream](std::exception_ptr error) {
                sessions.erase(stream);
                if (!error || !acceptor.is_open()) return;
                try {
                    std::rethrow_exception(error);
                } catch (const boost::system::system_error& e) {
                    if (e.code() != asio::error::eof) std::cerr << "session: " << e.what() << '\n';
                } catch (const std::exception& e) {
                    std::cerr << "session: " << e.what() << '\n';
                }
            }));
    }
}

std::size_t number(std::string_view text, std::size_t minimum, std::size_t maximum) {
    std::size_t value{};
    const auto end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || ptr != end || value < minimum || value > maximum) {
        throw std::invalid_argument("invalid numeric argument: " + std::string(text));
    }
    return value;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string master = std::getenv("KVFABRIC_MASTER") ? std::getenv("KVFABRIC_MASTER") : "";
        std::string node = std::getenv("KVFABRIC_NODE_ID") ? std::getenv("KVFABRIC_NODE_ID") : "";
        std::size_t io_threads = 1, shards = 1, put_spares = 0;
        std::optional<std::size_t> worker_count;
        bool profile = false;
        int positional = 1;
        while (positional < argc && !std::string_view(argv[positional]).starts_with("--")) ++positional;
        for (int i = positional; i < argc; i += 2) {
            if (i + 1 == argc) throw std::invalid_argument("missing option value");
            const std::string_view option(argv[i]);
            if (option == "--master") master = argv[i + 1];
            else if (option == "--node") node = argv[i + 1];
            else if (option == "--io-threads") io_threads = number(argv[i + 1], 1, max_connections);
            else if (option == "--workers") worker_count = number(argv[i + 1], 0, max_connections);
            else if (option == "--shards") shards = number(argv[i + 1], 1, 64);
            else if (option == "--put-spares") put_spares = number(argv[i + 1], 0, wire::max_items);
            else if (option == "--profile") profile = number(argv[i + 1], 0, 1);
            else throw std::invalid_argument("unknown option: " + std::string(option));
        }
        if (master.empty() != node.empty()) throw std::invalid_argument("provide both --master and --node");
        argc = positional;
        if (argc > 6) {
            throw std::invalid_argument("usage: kvfabric_server [address [port [block_size [block_count [timeout_ms]]]]]");
        }
        const auto address = asio::ip::make_address(argc > 1 ? argv[1] : "127.0.0.1");
        const auto port = argc > 2 ? number(argv[2], 0, 65535) : 7400;
        const auto block_size = argc > 3 ? number(argv[3], 1, wire::max_body - 9) : 4096;
        const auto count = argc > 4 ? number(argv[4], 1, std::numeric_limits<std::size_t>::max()) : 1024;
        const auto timeout_ms = argc > 5 ? number(argv[5], 1, std::numeric_limits<int>::max()) : 30000;

        const char* cold_dir = std::getenv("KVFABRIC_SSD_DIR");
        const char* slots = std::getenv("KVFABRIC_SSD_SLOTS");
        const auto cold_slots = slots ? number(slots, 1, std::numeric_limits<std::size_t>::max() - count) : 0;
        kvcache::CacheManager cache(block_size, count, cold_dir ? cold_dir : "", cold_slots, shards, profile, put_spares);
        Sessions sessions;
        asio::io_context io(static_cast<int>(io_threads));
        tcp::acceptor acceptor(asio::make_strand(io), {address, static_cast<unsigned short>(port)});
        std::unique_ptr<kvcache::NodeControl> control;
        if (!master.empty()) {
            if (block_size > wire::max_body - 8 - 36) throw std::invalid_argument("page exceeds cluster frame limit");
            if (address.is_unspecified()) throw std::invalid_argument("cluster nodes require a reachable numeric address");
            control = std::make_unique<kvcache::NodeControl>(master, node, address.to_string(),
                        acceptor.local_endpoint().port(), block_size, count + cold_slots, cache);
        }
        std::unique_ptr<WorkQueue> workers;
        const auto count_workers = worker_count.value_or(cold_slots ? 1 : 0);
        if (count_workers) workers = std::make_unique<WorkQueue>(count_workers);

        asio::signal_set signals(acceptor.get_executor(), SIGINT, SIGTERM);
        auto stop = [&] {
            acceptor.close();
            for (const auto& stream : sessions)
                asio::dispatch(stream->get_executor(), [stream] { stream->close(); });
        };
        signals.async_wait([&](auto ec, int) { if (!ec) stop(); });
        std::exception_ptr listen_error;
        asio::co_spawn(acceptor.get_executor(),
            accept_clients(acceptor, io, io_threads > 1, sessions, cache,
                           std::chrono::milliseconds(timeout_ms), control.get(), workers.get(), put_spares != 0),
            asio::bind_executor(acceptor.get_executor(), [&](std::exception_ptr error) {
                if (error) { listen_error = error; stop(); }
                signals.cancel();
            }));
        const auto listen_port = acceptor.local_endpoint().port();
        std::vector<std::jthread> reactors;
        try {
            for (std::size_t i = 1; i < io_threads; ++i)
                reactors.emplace_back([&io] { io.run(); });
        } catch (...) {
            io.stop();
            throw;
        }
        std::cout << "LISTEN " << listen_port << std::endl;
        io.run();
        reactors.clear();
        if (listen_error) std::rethrow_exception(listen_error);
        if (profile) {
            const auto metrics = cache.profile();
            std::cerr << "shard_lock_wait_ns=" << metrics.lock_wait.count()
                      << " put_copy_ns=" << metrics.put_copy_time.count()
                      << " copied_bytes=" << metrics.copied_bytes << " direct_bytes=" << metrics.direct_bytes
                      << " worker_queue_peak=" << (workers ? workers->peak.load() : 0) << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << "kvfabric_server: " << e.what() << '\n';
        return 1;
    }
}
