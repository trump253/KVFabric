#include "kvcache/cache_manager.h"
#include "protocol.h"
#include "node_control.h"

#include <boost/asio.hpp>
#include <boost/beast/core/tcp_stream.hpp>

#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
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

// A single batch is processed in order. All wire fields have been validated
// before the first write, and node publication follows the local data copy.
std::vector<ReplyPart> process_batch(const std::vector<wire::RequestItem>& items, wire::Op op,
                                     kvcache::CacheManager& cache, kvcache::NodeControl* control,
                                     std::size_t& reply_size) {
    using namespace kvcache;
    ctl::Decisions allowed;
    ctl::Updates updates;
    std::vector<std::pair<std::size_t,int>> commits;
    if (control) {
        auto checks = control->batch();
        for (const auto& item : items)
            NodeControl::event(checks, op == wire::Op::put ? ctl::WRITE : ctl::READ, item.key, item.data.size());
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
            status = put_status(cache.put(key, items[i].data, &victim));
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

asio::awaitable<void> serve(tcp::socket socket, kvcache::CacheManager& cache,
                            std::chrono::milliseconds timeout, kvcache::NodeControl* control,
                            asio::thread_pool* workers) {
    socket.set_option(tcp::no_delay(true));
    TimedStream stream(std::move(socket));
    for (;;) {
        stream.expires_after(timeout);
        wire::HeaderBytes header_bytes;
        co_await asio::async_read(stream, asio::buffer(header_bytes), asio::use_awaitable);
        auto header = wire::decode_header(header_bytes, false);
        std::vector<ReplyPart> parts;
        std::size_t reply_size = header.count * sizeof(wire::ItemPrefix);
        {
            std::vector<std::byte> body(header.body_size);
            co_await asio::async_read(stream, asio::buffer(body), asio::use_awaitable);
            auto items = wire::decode_request(header, body);
            if (workers) {
                // The enclosing coroutine owns the input bytes until the worker returns.
                parts = co_await asio::co_spawn(*workers, [&]() -> asio::awaitable<std::vector<ReplyPart>> {
                    co_return process_batch(items, header.op, cache, control, reply_size);
                }, asio::use_awaitable);
            } else {
                parts = process_batch(items, header.op, cache, control, reply_size);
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

asio::awaitable<void> accept_clients(tcp::acceptor& acceptor, kvcache::CacheManager& cache,
                                     std::chrono::milliseconds timeout, std::size_t& active,
                                     kvcache::NodeControl* control, asio::thread_pool* workers) {
    for (;;) {
        auto socket = co_await acceptor.async_accept(asio::use_awaitable);
        if (active == max_connections) {
            continue;  // The accepted socket closes as it leaves this iteration.
        }
        ++active;
        asio::co_spawn(acceptor.get_executor(), serve(std::move(socket), cache, timeout, control, workers),
            [&active](std::exception_ptr error) {
                --active;
                if (error) {
                    try {
                        std::rethrow_exception(error);
                    } catch (const boost::system::system_error& e) {
                        if (e.code() != asio::error::eof) {
                            std::cerr << "session: " << e.what() << '\n';
                        }
                    } catch (const std::exception& e) {
                        std::cerr << "session: " << e.what() << '\n';
                    }
                }
            });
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
        int positional = 1;
        while (positional < argc && !std::string_view(argv[positional]).starts_with("--")) ++positional;
        for (int i = positional; i < argc; i += 2) {
            if (i + 1 == argc) throw std::invalid_argument("missing option value");
            const std::string_view option(argv[i]);
            if (option == "--master") master = argv[i + 1];
            else if (option == "--node") node = argv[i + 1];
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
        kvcache::CacheManager cache(block_size, count, cold_dir ? cold_dir : "", cold_slots);
        std::size_t active = 0;
        asio::io_context io(1);
        tcp::acceptor acceptor(io, {address, static_cast<unsigned short>(port)});
        std::unique_ptr<kvcache::NodeControl> control;
        if (!master.empty()) {
            if (block_size > wire::max_body - 8 - 36) throw std::invalid_argument("page exceeds cluster frame limit");
            if (address.is_unspecified()) throw std::invalid_argument("cluster nodes require a reachable numeric address");
            control = std::make_unique<kvcache::NodeControl>(master, node, address.to_string(),
                        acceptor.local_endpoint().port(), block_size, count + cold_slots, cache);
        }
        // One serialized worker per tiered node keeps blocking file I/O off the network executor.
        std::unique_ptr<asio::thread_pool> workers;
        if (cold_slots) workers = std::make_unique<asio::thread_pool>(1);
        asio::signal_set signals(io, SIGINT, SIGTERM);
        signals.async_wait([&io](auto, int) { io.stop(); });
        asio::co_spawn(io, accept_clients(acceptor, cache, std::chrono::milliseconds(timeout_ms), active, control.get(), workers.get()),
            [&io](std::exception_ptr error) {
                if (error) std::rethrow_exception(error);
                io.stop();
            });
        std::cout << "LISTEN " << acceptor.local_endpoint().port() << std::endl;
        io.run();
    } catch (const std::exception& e) {
        std::cerr << "kvfabric_server: " << e.what() << '\n';
        return 1;
    }
}
