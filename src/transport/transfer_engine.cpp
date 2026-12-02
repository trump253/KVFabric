#include "transfer_engine.h"

#include <cstring>
#include <stdexcept>
#include <string>

namespace kvcache {
namespace asio = boost::asio;

TcpTransferError::TcpTransferError(boost::system::error_code error, std::size_t completed, std::size_t partial)
    : boost::system::system_error(error, "TCP transfer: completed_buffers=" + std::to_string(completed) +
                                        ", partial_bytes=" + std::to_string(partial)),
      completed_buffers(completed), partial_bytes(partial) {}

namespace {
template<class Buffer>
[[noreturn]] void throw_tcp_error(boost::system::error_code error, std::span<const Buffer> buffers,
                                  std::size_t bytes_transferred) {
    std::size_t completed = 0;
    for (const auto& buffer : buffers) {
        if (bytes_transferred < buffer.size()) break;
        bytes_transferred -= buffer.size();
        ++completed;
    }
    throw TcpTransferError(error, completed, bytes_transferred);
}

// Check the complete batch before modifying a mapping or a destination.
template<class Buffer>
void check_extent(std::span<const Buffer> buffers, size_t available) {
    for (const auto& buffer : buffers) {
        if (buffer.size() > available) {
            throw std::length_error("batch exceeds shared region: completed_buffers=0, partial_bytes=0");
        }
        available -= buffer.size();
    }
}
}  // namespace

asio::awaitable<void> TransferEngine::send(std::span<const asio::const_buffer> buffers) {
    if (stream_) {
        boost::system::error_code error;
        const auto bytes = co_await asio::async_write(*stream_, buffers, asio::redirect_error(asio::use_awaitable, error));
        if (error) throw_tcp_error(error, buffers, bytes);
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
        boost::system::error_code error;
        const auto bytes = co_await asio::async_read(*stream_, buffers, asio::redirect_error(asio::use_awaitable, error));
        if (error) throw_tcp_error(error, buffers, bytes);
    } else {
        check_extent(buffers, region_.size());
        for (const auto& buffer : buffers) {
            if (buffer.size()) std::memmove(buffer.data(), region_.data(), buffer.size());
            region_ = region_.subspan(buffer.size());
        }
    }
}
}  // namespace kvcache
