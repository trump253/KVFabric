#pragma once

#include "kvcache/block_pool.h"

#include <cstddef>
#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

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
    struct Shard;

public:
    // The receiver exclusively owns an unpublished pool slot. Dropping it aborts
    // the write. Keep the cache alive while accessing or publishing the reservation.
    class PendingPut {
    public:
        PendingPut() = default;
        PendingPut(PendingPut&&) = default;
        PendingPut& operator=(PendingPut&&) = default;
        explicit operator bool() const noexcept { return static_cast<bool>(block_); }
        std::span<std::byte> bytes() const noexcept;
        PutResult publish(std::string* evicted = nullptr) &&;
    private:
        friend class CacheManager;
        Shard* shard_ = nullptr;
        std::string key_;
        std::shared_ptr<std::byte[]> block_;
    };

    struct Profile {
        std::chrono::nanoseconds lock_wait{}, put_copy_time{};
        std::uint64_t copied_bytes = 0, direct_bytes = 0;
    };

    CacheManager(std::size_t block_size, std::size_t block_count,
                 const std::string& cold_directory = {}, std::size_t cold_slots = 0,
                 std::size_t shard_count = 1, bool profile_locks = false,
                 std::size_t put_spares_per_shard = 0);
    ~CacheManager();

    // Immutable keys. A retry of a published key preserves the original page.
    [[nodiscard]] PutResult put(const std::string& key, std::span<const std::byte> page,
                                std::string* evicted = nullptr);
    [[nodiscard]] PendingPut reserve_put(const std::string& key, std::size_t bytes);
    [[nodiscard]] ReadHandle get(const std::string& key, bool* no_buffer = nullptr);
    [[nodiscard]] bool contains(const std::string& key);

    [[nodiscard]] Profile profile() const;
    [[nodiscard]] std::chrono::nanoseconds lock_wait() const { return profile().lock_wait; }

private:
    Shard& shard(const std::string& key) const;
    std::vector<std::unique_ptr<Shard>> shards_;
};

}  // namespace kvcache
