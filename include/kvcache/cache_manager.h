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

class ColdStore;

class CacheManager {
public:
    CacheManager(std::size_t block_size, std::size_t block_count,
                 const std::string& cold_directory = {}, std::size_t cold_slots = 0);
    ~CacheManager();

    // Immutable keys. A retry of a published key preserves the original page.
    [[nodiscard]] PutResult put(const std::string& key, std::span<const std::byte> page,
                                std::string* evicted = nullptr);
    [[nodiscard]] ReadHandle get(const std::string& key, bool* no_buffer = nullptr);
    [[nodiscard]] bool contains(const std::string& key);

private:
    struct Entry {
        std::string key;
        std::shared_ptr<std::byte[]> block;  // null for an entry on disk
        std::size_t slot = 0;
    };

    using Entries = std::list<Entry>;
    Entries::iterator hot_victim();
    std::shared_ptr<std::byte[]> demote(Entries::iterator entry);

    BlockPool pool_;
    std::unique_ptr<ColdStore> cold_;
    std::mutex mutex_;
    Entries hot_lru_;
    Entries cold_lru_;
    std::unordered_map<std::string, Entries::iterator> index_;
};

}  // namespace kvcache
