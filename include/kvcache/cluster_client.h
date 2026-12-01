#pragma once

#include "kvcache/tcp_client.h"

namespace kvcache {

// Directory metadata goes to the Master. Page bytes use persistent node TCP connections.
class ClusterClient {
public:
    explicit ClusterClient(std::string master_endpoint);
    ~ClusterClient();
    [[nodiscard]] std::vector<PageResult> put(std::span<const PutPage> pages);
    [[nodiscard]] std::vector<PageResult> get(std::span<const std::string> keys);
    [[nodiscard]] std::vector<PageResult> exists(std::span<const std::string> keys);

private:
    struct Session;
    std::unique_ptr<Session> session_;
};

}  // namespace kvcache
