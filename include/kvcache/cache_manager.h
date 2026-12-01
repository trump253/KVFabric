#pragma once

#include "kvcache/block_pool.h"

#include <cstddef>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>

namespace kvcache {

enum class PutResult { stored, already_present, no_capacity, invalid_page };

class ReadHandle {
public:
    ReadHandle() = default;
    explicit operator bool() const noexcept { return static_cast<bool>(block_); }

    // A borrowed view. Keep a copy of the handle until the last read completes.
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept;

private:
    friend class CacheManager;
    ReadHandle(std::shared_ptr<const std::byte[]> block, std::size_t size);
    std::shared_ptr<const std::byte[]> block_;
    std::size_t size_ = 0;
};

class CacheManager {
public:
    CacheManager(std::size_t block_size, std::size_t block_count);

    // Immutable keys. A retry of a published key preserves the original page.
    [[nodiscard]] PutResult put(const std::string& key, std::span<const std::byte> page,
                                std::string* evicted = nullptr);
    [[nodiscard]] ReadHandle get(const std::string& key);
    [[nodiscard]] bool contains(const std::string& key);

private:
    struct Entry {
        std::string key;
        std::shared_ptr<const std::byte[]> block;
    };

    BlockPool pool_;
    std::mutex mutex_;
    std::list<Entry> lru_;  // Most recently read or inserted first.
    std::unordered_map<std::string, std::list<Entry>::iterator> index_;
};

}  // namespace kvcache
