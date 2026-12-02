#pragma once

#include "kvcache/tcp_client.h"

namespace kvcache {

// Directory metadata goes to the Master. Page bytes use persistent node TCP connections.
class ClusterClient {
public:
    // Concurrent callers share up to connections_per_node persistent sockets
    // per endpoint. A single socket retains the original serialized behavior.
    explicit ClusterClient(std::string master_endpoint, std::size_t connections_per_node = 1);
    ~ClusterClient();
    [[nodiscard]] std::vector<PageResult> put(std::span<const PutPage> pages);
    [[nodiscard]] std::vector<PageResult> get(std::span<const std::string> keys);
    // Each writable destination must match its page exactly. Misses and size
    // mismatches leave it untouched. Overlapping outputs are filled in input
    // order. Buffers are borrowed until all node transfers complete.
    [[nodiscard]] std::vector<TransferStatus> get_into(std::span<const std::string> keys,
        std::span<const std::span<std::byte>> destinations);
    [[nodiscard]] std::vector<PageResult> exists(std::span<const std::string> keys);

private:
    struct Session;
    std::unique_ptr<Session> session_;
};

}  // namespace kvcache
