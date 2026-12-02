#include "kvcache/cache_manager.h"
#include "cold_store.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <iterator>
#include <limits>
#include <list>
#include <mutex>
#include <unordered_map>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace kvcache {

ReadHandle::ReadHandle(std::shared_ptr<const std::byte[]> block, std::size_t size)
    : block_(std::move(block)), size_(size) {}

std::span<const std::byte> ReadHandle::bytes() const noexcept {
    return {block_.get(), block_ ? size_ : 0};
}

// Each shard owns its slots and both LRUs. No metadata iterator crosses a lock.
struct CacheManager::Shard {
    struct Entry {
        std::string key;
        std::shared_ptr<std::byte[]> block;
        std::size_t slot = 0;
    };
    using Entries = std::list<Entry>;

    Shard(std::size_t size, std::size_t count, const std::string& directory,
          std::size_t cold_slots, bool profile)
        : pool_(size, count), profile_(profile) {
        if (cold_slots) cold_ = std::make_unique<ColdStore>(directory, size, cold_slots);
    }

    std::unique_lock<std::mutex> lock() {
        if (!profile_) return std::unique_lock(mutex_);
        std::unique_lock guard(mutex_, std::try_to_lock);
        if (!guard) {
            auto start = std::chrono::steady_clock::now();
            guard.lock();
            wait_ += std::chrono::steady_clock::now() - start;
        }
        return guard;
    }

    Entries::iterator hot_victim();
    std::shared_ptr<std::byte[]> demote(Entries::iterator entry);
    PutResult put(const std::string& key, std::span<const std::byte> page, std::string* evicted);
    ReadHandle get(const std::string& key, bool* no_buffer);

    BlockPool pool_;
    std::unique_ptr<ColdStore> cold_;
    const bool profile_;
    std::chrono::nanoseconds wait_{};
    std::mutex mutex_;
    Entries hot_lru_, cold_lru_;
    std::unordered_map<std::string, Entries::iterator> index_;
};

CacheManager::CacheManager(std::size_t size, std::size_t count, const std::string& directory,
                           std::size_t cold_slots, std::size_t shard_count, bool profile_locks) {
    if (!size || !shard_count || shard_count > count)
        throw std::invalid_argument("each shard needs at least one positive-sized DRAM slot");
    if (count > std::numeric_limits<std::size_t>::max() / size)
        throw std::length_error("DRAM capacity overflows size_t");
    if (directory.empty() != (cold_slots == 0))
        throw std::invalid_argument("configure both cold directory and cold slot count");
    for (std::size_t i = 0; i < shard_count; ++i) {
        auto share = [=](std::size_t slots) { return slots / shard_count + (i < slots % shard_count); };
        shards_.push_back(std::make_unique<Shard>(size, share(count), directory, share(cold_slots), profile_locks));
    }
}

CacheManager::~CacheManager() = default;

CacheManager::Shard& CacheManager::shard(const std::string& key) const {
    if (shards_.size() == 1) return *shards_.front();
    return *shards_[std::hash<std::string>{}(key) % shards_.size()];
}

PutResult CacheManager::put(const std::string& key, std::span<const std::byte> page,
                            std::string* evicted) {
    return shard(key).put(key, page, evicted);
}

ReadHandle CacheManager::get(const std::string& key, bool* no_buffer) {
    return shard(key).get(key, no_buffer);
}

bool CacheManager::contains(const std::string& key) {
    auto& s = shard(key);
    auto guard = s.lock();
    return s.index_.contains(key);
}

std::chrono::nanoseconds CacheManager::lock_wait() const {
    std::chrono::nanoseconds total{};
    for (const auto& s : shards_) {
        std::lock_guard guard(s->mutex_);
        total += s->wait_;
    }
    return total;
}

CacheManager::Shard::Entries::iterator CacheManager::Shard::hot_victim() {
    auto victim = std::find_if(hot_lru_.rbegin(), hot_lru_.rend(), [](const Entry& entry) {
        return entry.block.use_count() == 1;
    });
    return victim == hot_lru_.rend() ? hot_lru_.end() : std::prev(victim.base());
}

// write_spare() has completed. Moving the list node preserves its index iterator.
std::shared_ptr<std::byte[]> CacheManager::Shard::demote(Entries::iterator entry) {
    entry->slot = cold_->claim_spare();
    cold_lru_.splice(cold_lru_.begin(), hot_lru_, entry);
    return std::move(entry->block);
}

PutResult CacheManager::Shard::put(const std::string& key, std::span<const std::byte> page,
                            std::string* evicted) {
    if (evicted) evicted->clear();
    if (key.empty() || page.size() != pool_.block_size()) return PutResult::invalid_page;
    auto guard = lock();
    if (index_.contains(key)) return PutResult::already_present;

    auto block = pool_.try_acquire();
    auto victim = hot_lru_.end();
    std::string discarded;
    if (!block) {
        victim = hot_victim();
        if (victim == hot_lru_.end()) return PutResult::no_capacity;
        if (cold_) {
            cold_->write_spare({victim->block.get(), page.size()});
            if (cold_lru_.size() == cold_->capacity) discarded = cold_lru_.back().key;
        } else {
            discarded = victim->key;
        }
    }

    // Finish all potentially throwing allocations before changing either LRU.
    Entries pending;
    pending.push_front({key, {}});
    index_.emplace(key, pending.begin());
    if (victim != hot_lru_.end()) {
        if (cold_) {
            block = demote(victim);
            if (!discarded.empty()) {
                cold_->release(cold_lru_.back().slot);
                cold_lru_.pop_back();
            }
        } else {
            block = std::move(victim->block);
            hot_lru_.erase(victim);
        }
        if (!discarded.empty()) index_.erase(discarded);
    }
    std::memcpy(block.get(), page.data(), page.size());
    pending.front().block = std::move(block);
    hot_lru_.splice(hot_lru_.begin(), pending);
    if (evicted) *evicted = std::move(discarded);
    return PutResult::stored;
}

ReadHandle CacheManager::Shard::get(const std::string& key, bool* no_buffer) {
    if (no_buffer) *no_buffer = false;
    auto guard = lock();
    auto found = index_.find(key);
    if (found == index_.end()) return {};
    auto entry = found->second;
    const auto size = pool_.block_size();
    if (entry->block) {
        hot_lru_.splice(hot_lru_.begin(), hot_lru_, entry);
        return ReadHandle(entry->block, size);
    }

    auto buffer = cold_->read_buffers.try_acquire();
    if (!buffer) {
        if (no_buffer) *no_buffer = true;
        return {};
    }
    try {
        cold_->read(entry->slot, {buffer.get(), size});
    } catch (const std::system_error& error) {
        std::cerr << "dropping unreadable cold page: " << error.what() << '\n';
        cold_->release(entry->slot);
        cold_lru_.erase(entry);
        index_.erase(found);
        return {};
    }
    cold_lru_.splice(cold_lru_.begin(), cold_lru_, entry);
    // A cold entry exists only after DRAM filled. Exchange it with an idle
    // hot page if possible. Pinned pages and failed promotions keep their tier.
    auto victim = hot_victim();
    if (victim == hot_lru_.end()) return ReadHandle(std::move(buffer), size);
    try {
        cold_->write_spare({victim->block.get(), size});
    } catch (const std::system_error& error) {
        std::cerr << "skipping cold promotion: " << error.what() << '\n';
        return ReadHandle(std::move(buffer), size);
    }
    auto block = demote(victim);
    std::memcpy(block.get(), buffer.get(), size);
    cold_->release(entry->slot);
    entry->block = std::move(block);
    hot_lru_.splice(hot_lru_.begin(), cold_lru_, entry);
    return ReadHandle(entry->block, size);
}

}  // namespace kvcache
