#pragma once

#include <boost/asio.hpp>
#include <boost/beast/core/tcp_stream.hpp>
#include <span>

namespace kvcache {

// Progress in this local scatter/gather call, in buffer order.
class TcpTransferError : public boost::system::system_error {
public:
    TcpTransferError(boost::system::error_code error, std::size_t completed, std::size_t partial);
    const std::size_t completed_buffers;
    const std::size_t partial_bytes;  // Bytes transferred in the first incomplete buffer.
};

// The caller owns the connected stream or mapped region, and holds every
// borrowed buffer through completion. Offsets in a mapping are process-local.
class TransferEngine {
public:
    explicit TransferEngine(boost::beast::tcp_stream& stream) : stream_(&stream) {}
    explicit TransferEngine(std::span<std::byte> region) : region_(region) {}

    boost::asio::awaitable<void> send(std::span<const boost::asio::const_buffer> buffers);
    boost::asio::awaitable<void> receive(std::span<const boost::asio::mutable_buffer> buffers);

private:
    boost::beast::tcp_stream* stream_ = nullptr;
    std::span<std::byte> region_;
};

}  // namespace kvcache
