#include "transfer_engine.h"

#include <cstring>
#include <stdexcept>

namespace kvcache {
namespace asio = boost::asio;

namespace {
// Check the complete batch before modifying a mapping or a destination.
template<class Buffer>
void check_extent(std::span<const Buffer> buffers, size_t available) {
    for (const auto& buffer : buffers) {
        if (buffer.size() > available) throw std::length_error("batch exceeds shared region");
        available -= buffer.size();
    }
}
}  // namespace

asio::awaitable<void> TransferEngine::send(std::span<const asio::const_buffer> buffers) {
    if (stream_) {
        co_await asio::async_write(*stream_, buffers, asio::use_awaitable);
    } else {
        check_extent(buffers, region_.size());
        for (const auto& buffer : buffers) {
            if (buffer.size()) std::memmove(region_.data(), buffer.data(), buffer.size());
            region_ = region_.subspan(buffer.size());
        }
    }
}

asio::awaitable<void> TransferEngine::receive(std::span<const asio::mutable_buffer> buffers) {
    if (stream_) {
        co_await asio::async_read(*stream_, buffers, asio::use_awaitable);
    } else {
        check_extent(buffers, region_.size());
        for (const auto& buffer : buffers) {
            if (buffer.size()) std::memmove(buffer.data(), region_.data(), buffer.size());
            region_ = region_.subspan(buffer.size());
        }
    }
}
}  // namespace kvcache
