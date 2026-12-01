#pragma once

#include "kvcache/transfer_status.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace kvcache {

struct PutPage {
    std::string key;
    std::span<const std::byte> data;
};

struct PageResult {
    TransferStatus status;
    std::vector<std::byte> data;
};

// One persistent connection to a numeric IP address. Concurrent callers share
// it in serial order. Inputs are borrowed until return; results own their data.
// A network/protocol error throws, closes the socket, and leaves put outcomes
// unknown. Only a subsequent explicit call can initiate another connection.
class TcpClient {
public:
    TcpClient(std::string address, std::uint16_t port,
              std::chrono::milliseconds timeout = std::chrono::seconds(30));
    ~TcpClient();

    [[nodiscard]] std::vector<PageResult> put(std::span<const PutPage> pages);
    [[nodiscard]] std::vector<PageResult> get(std::span<const std::string> keys);
    // Each writable destination must match its page exactly. Misses and size
    // mismatches leave it untouched. Buffers are borrowed until return.
    [[nodiscard]] std::vector<TransferStatus> get_into(std::span<const std::string> keys,
        std::span<const std::span<std::byte>> destinations);
    [[nodiscard]] std::vector<PageResult> exists(std::span<const std::string> keys);

private:
    struct Connection;
    std::unique_ptr<Connection> connection_;
};

}  // namespace kvcache
