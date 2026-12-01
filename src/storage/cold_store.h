#pragma once

#include "kvcache/block_pool.h"

#include <span>
#include <string>
#include <vector>

namespace kvcache {

// CacheManager serializes reads, spare-slot writes and metadata changes.
// The extra physical slot lets a failed write leave every published slot intact.
class ColdStore {
public:
    ColdStore(const std::string& directory, std::size_t size, std::size_t count);
    ~ColdStore();
    ColdStore(const ColdStore&) = delete;
    ColdStore& operator=(const ColdStore&) = delete;

    void write_spare(std::span<const std::byte> page);
    void read(std::size_t slot, std::span<std::byte> page);
    std::size_t claim_spare() noexcept;
    void release(std::size_t slot) noexcept;

    const std::size_t capacity;
    BlockPool read_buffers;

private:
    const std::size_t block_size_;
    std::vector<std::size_t> free_;
    int fd_ = -1;
};

}  // namespace kvcache
