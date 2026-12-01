#include "kvcache/cache_manager.h"
#include "protocol.h"

#include <boost/asio.hpp>
#include <boost/beast/core/tcp_stream.hpp>

#include <charconv>
#include <chrono>
#include <csignal>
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

asio::awaitable<void> serve(tcp::socket socket, kvcache::CacheManager& cache,
                            std::chrono::milliseconds timeout) {
    TimedStream stream(std::move(socket));
    for (;;) {
        // One absolute deadline covers the header, body and entire response.
        stream.expires_after(timeout);
        wire::HeaderBytes header_bytes;
        co_await asio::async_read(stream, asio::buffer(header_bytes), asio::use_awaitable);
        auto header = wire::decode_header(header_bytes, false);
        std::vector<ReplyPart> parts(header.count);
        std::size_t reply_size = header.count * sizeof(wire::ItemPrefix);
        {
            std::vector<std::byte> body(header.body_size);
            co_await asio::async_read(stream, asio::buffer(body), asio::use_awaitable);
            const auto items = wire::decode_request(header, body);
            for (std::size_t i = 0; i < items.size(); ++i) {
                const std::string key(items[i].key);
                auto& part = parts[i];
                TransferStatus status;
                if (header.op == wire::Op::put) {
                    status = put_status(cache.put(key, items[i].data));
                } else {
                    auto page = cache.get(key);
                    status = page ? TransferStatus::ok : TransferStatus::miss;
                    if (header.op == wire::Op::get && page) {
                        const auto size = page.bytes().size();
                        if (size > wire::max_body - reply_size) {
                            status = TransferStatus::too_large;
                        } else {
                            reply_size += size;
                            part.page = std::move(page);
                        }
                    }
                }
                part.prefix = wire::item_prefix(static_cast<std::uint32_t>(status),
                                                static_cast<std::uint32_t>(part.page.bytes().size()));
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
                                     std::chrono::milliseconds timeout, std::size_t& active) {
    for (;;) {
        auto socket = co_await acceptor.async_accept(asio::use_awaitable);
        if (active == max_connections) {
            continue;  // The accepted socket closes as it leaves this iteration.
        }
        ++active;
        asio::co_spawn(acceptor.get_executor(), serve(std::move(socket), cache, timeout),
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
        if (argc > 6) {
            throw std::invalid_argument("usage: kvfabric_server [address [port [block_size [block_count [timeout_ms]]]]]");
        }
        const auto address = asio::ip::make_address(argc > 1 ? argv[1] : "127.0.0.1");
        const auto port = argc > 2 ? number(argv[2], 0, 65535) : 7400;
        const auto block_size = argc > 3 ? number(argv[3], 1, wire::max_body - 9) : 4096;
        const auto count = argc > 4 ? number(argv[4], 1, std::numeric_limits<std::size_t>::max()) : 1024;
        const auto timeout_ms = argc > 5 ? number(argv[5], 1, std::numeric_limits<int>::max()) : 30000;

        kvcache::CacheManager cache(block_size, count);
        std::size_t active = 0;
        asio::io_context io(1);
        tcp::acceptor acceptor(io, {address, static_cast<unsigned short>(port)});
        asio::signal_set signals(io, SIGINT, SIGTERM);
        signals.async_wait([&io](auto, int) { io.stop(); });
        asio::co_spawn(io, accept_clients(acceptor, cache, std::chrono::milliseconds(timeout_ms), active),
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
