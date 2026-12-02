#include "kvcache/tcp_client.h"
#include "protocol.h"
#include "transfer_engine.h"

#include <boost/asio.hpp>
#include <boost/beast/core/tcp_stream.hpp>

#include <cstring>
#include <mutex>
#include <stdexcept>

namespace kvcache {
namespace asio = boost::asio;
using asio::ip::tcp;

namespace {

void check_count(std::size_t count) {
    if (count > wire::max_items) {
        throw std::invalid_argument("too many items in TCP batch");
    }
}

std::uint32_t body_size(std::span<const wire::RequestItem> items) {
    std::size_t size = 0;
    for (const auto& item : items) {
        if (item.key.empty() || item.key.size() > wire::max_key) {
            throw std::invalid_argument("key length outside TCP protocol limits");
        }
        size += sizeof(wire::ItemPrefix) + item.key.size();
        if (size > wire::max_body || item.data.size() > wire::max_body - size) {
            throw std::length_error("TCP batch body exceeds protocol limit");
        }
        size += item.data.size();
    }
    return static_cast<std::uint32_t>(size);
}

}  // namespace

struct TcpClient::Connection {
    Connection(const std::string& address, std::uint16_t port, std::chrono::milliseconds timeout)
        : endpoint(asio::ip::make_address(address), port), timeout(timeout) {
        if (port == 0 || timeout <= std::chrono::milliseconds::zero()) {
            throw std::invalid_argument("port and timeout must be positive");
        }
    }

    asio::awaitable<std::vector<PageResult>> transfer(wire::Header request,
                                                      std::span<const wire::RequestItem> items,
                                                      std::span<const std::span<std::byte>> dst) {
        const auto header = wire::encode_header(request, false);
        std::vector<wire::ItemPrefix> prefixes(items.size());
        std::vector<asio::const_buffer> buffers{asio::buffer(header)};
        for (std::size_t i = 0; i < items.size(); ++i) {
            const auto& [key, data] = items[i];
            prefixes[i] = wire::item_prefix(static_cast<std::uint32_t>(key.size()),
                                            static_cast<std::uint32_t>(data.size()));
            buffers.emplace_back(asio::buffer(prefixes[i]));
            buffers.emplace_back(key.data(), key.size());
            if (!data.empty()) {
                buffers.emplace_back(data.data(), data.size());
            }
        }
        // The same deadline covers connection setup and the entire frame exchange.
        stream.expires_after(timeout);
        if (!stream.socket().is_open()) {
            co_await stream.async_connect(endpoint, asio::use_awaitable);
            stream.socket().set_option(tcp::no_delay(true));
        }
        TransferEngine transport(stream);
        co_await transport.send(buffers);

        wire::HeaderBytes reply_bytes;
        const asio::mutable_buffer reply_header = asio::buffer(reply_bytes);
        co_await transport.receive(std::span(&reply_header, 1));
        const auto reply = wire::decode_header(reply_bytes, true);
        if (reply.op != request.op || reply.id != request.id || reply.count != request.count) {
            throw std::runtime_error("TCP response does not match request");
        }
        // A connection serializes its exchanges. Reuse its bounded high-water
        // buffer and validate the entire reply before touching any destinations.
        if (reply.body_size > capacity) {
            scratch = std::make_unique_for_overwrite<std::byte[]>(reply.body_size);
            capacity = reply.body_size;
        }
        std::span body(scratch.get(), reply.body_size);
        const asio::mutable_buffer payload(body.data(), body.size());
        co_await transport.receive(std::span(&payload, 1));
        const auto decoded = wire::decode_reply(reply, body);
        std::vector<PageResult> result(decoded.size());
        for (std::size_t i = 0; i < decoded.size(); ++i) {
            const auto& item = decoded[i];
            result[i].status = item.status;
            if (item.data.empty()) continue;
            if (dst.empty()) {
                result[i].data.assign(item.data.begin(), item.data.end());
            } else if (dst[i].size() == item.data.size()) {
                std::memcpy(dst[i].data(), item.data.data(), item.data.size());
            } else {
                result[i].status = TransferStatus::invalid_page;
            }
        }
        co_return result;
    }

    std::vector<PageResult> exchange(wire::Op op, std::span<const wire::RequestItem> items,
                                     std::span<const std::span<std::byte>> dst = {}) {
        if (items.empty()) {
            return {};
        }
        auto size = body_size(items);
        std::lock_guard lock(mutex);
        wire::Header request{op, static_cast<std::uint16_t>(items.size()), ++request_id, size};
        io.restart();
        auto completed = asio::co_spawn(io, transfer(request, items, dst),
                                       asio::bind_executor(io.get_executor(), asio::use_future));
        io.run();
        try {
            return completed.get();
        } catch (...) {
            stream.close();
            throw;
        }
    }

    std::vector<PageResult> query(wire::Op op, std::span<const std::string> keys,
                                  std::span<const std::span<std::byte>> dst = {}) {
        check_count(keys.size());
        std::vector<wire::RequestItem> items;
        items.reserve(keys.size());
        for (const auto& key : keys) {
            items.push_back({key, {}});
        }
        return exchange(op, items, dst);
    }

    asio::io_context io;
    boost::beast::tcp_stream stream{io};
    tcp::endpoint endpoint;
    std::chrono::milliseconds timeout;
    std::mutex mutex;
    std::uint32_t request_id = 0;
    std::unique_ptr<std::byte[]> scratch;
    std::size_t capacity = 0;
};

TcpClient::TcpClient(std::string address, std::uint16_t port, std::chrono::milliseconds timeout)
    : connection_(std::make_unique<Connection>(address, port, timeout)) {}

TcpClient::~TcpClient() = default;

std::vector<PageResult> TcpClient::put(std::span<const PutPage> pages) {
    check_count(pages.size());
    std::vector<wire::RequestItem> items;
    items.reserve(pages.size());
    for (const auto& page : pages) {
        items.push_back({page.key, page.data});
    }
    return connection_->exchange(wire::Op::put, items);
}

std::vector<PageResult> TcpClient::get(std::span<const std::string> keys) {
    return connection_->query(wire::Op::get, keys);
}

std::vector<TransferStatus> TcpClient::get_into(std::span<const std::string> keys,
                                                std::span<const std::span<std::byte>> dst) {
    if (keys.size() != dst.size()) throw std::invalid_argument("keys and destinations differ in count");
    std::vector<TransferStatus> status;
    status.reserve(keys.size());
    for (const auto& row : connection_->query(wire::Op::get, keys, dst)) status.push_back(row.status);
    return status;
}

std::vector<PageResult> TcpClient::exists(std::span<const std::string> keys) {
    return connection_->query(wire::Op::exists, keys);
}

}  // namespace kvcache
