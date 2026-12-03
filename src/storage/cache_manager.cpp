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
          std::size_t cold_slots, bool profile, std::size_t spares)
        : pool_(size, count + spares), hot_capacity_(count), profile_(profile) {
        if (cold_slots) cold_ = std::make_unique<ColdStore>(directory, size, cold_slots);
    }

    std::unique_lock<std::mutex> lock() {
        if (!profile_) return std::unique_lock(mutex_);
        std::unique_lock guard(mutex_, std::try_to_lock);
        if (!guard) {
            auto start = std::chrono::steady_clock::now();
            guard.lock();
            metrics_.lock_wait += std::chrono::steady_clock::now() - start;
        }
        return guard;
    }

    Entries::iterator hot_victim();
    std::shared_ptr<std::byte[]> demote(Entries::iterator entry);
    PutResult put(const std::string& key, std::span<const std::byte> page, std::string* evicted,
                  std::shared_ptr<std::byte[]> received = {});
    ReadHandle get(const std::string& key, bool* no_buffer);

    BlockPool pool_;
    const std::size_t hot_capacity_;
    std::unique_ptr<ColdStore> cold_;
    const bool profile_;
    Profile metrics_;
    std::mutex mutex_;
    Entries hot_lru_, cold_lru_;
    std::unordered_map<std::string, Entries::iterator> index_;
};

CacheManager::CacheManager(std::size_t size, std::size_t count, const std::string& directory,
                           std::size_t cold_slots, std::size_t shard_count, bool profile_locks,
                           std::size_t put_spares_per_shard) {
    if (!size || !shard_count || shard_count > count)
        throw std::invalid_argument("each shard needs at least one positive-sized DRAM slot");
    const auto max_blocks = std::numeric_limits<std::size_t>::max() / size;
    if (count > max_blocks || put_spares_per_shard > (max_blocks - count) / shard_count)
        throw std::length_error("DRAM capacity overflows size_t");
    if (directory.empty() != (cold_slots == 0))
        throw std::invalid_argument("configure both cold directory and cold slot count");
    for (std::size_t i = 0; i < shard_count; ++i) {
        auto share = [=](std::size_t slots) { return slots / shard_count + (i < slots % shard_count); };
        shards_.push_back(std::make_unique<Shard>(size, share(count), directory, share(cold_slots),
                                                profile_locks, put_spares_per_shard));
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

CacheManager::PendingPut CacheManager::reserve_put(const std::string& key, std::size_t bytes) {
    PendingPut result;
    auto& s = shard(key);
    if (key.empty() || bytes != s.pool_.block_size()) return result;
    auto guard = s.lock();
    // Ordinary PUTs can still fill every vacant logical slot while the peer stalls.
    result.block_ = s.pool_.try_acquire(s.hot_capacity_ - s.hot_lru_.size());
    if (result.block_) {
        result.key_ = key;
        result.shard_ = &s;
    }
    return result;
}

std::span<std::byte> CacheManager::PendingPut::bytes() const noexcept {
    return block_ ? std::span(block_.get(), shard_->pool_.block_size()) : std::span<std::byte>{};
}

PutResult CacheManager::PendingPut::publish(std::string* evicted) && {
    if (!block_) throw std::logic_error("empty PUT reservation");
    const auto page = bytes();
    return shard_->put(key_, page, evicted, std::move(block_));
}

ReadHandle CacheManager::get(const std::string& key, bool* no_buffer) {
    return shard(key).get(key, no_buffer);
}

bool CacheManager::contains(const std::string& key) {
    auto& s = shard(key);
    auto guard = s.lock();
    return s.index_.contains(key);
}

CacheManager::Profile CacheManager::profile() const {
    Profile total;
    for (const auto& s : shards_) {
        std::lock_guard guard(s->mutex_);
        total.lock_wait += s->metrics_.lock_wait;
        total.put_copy_time += s->metrics_.put_copy_time;
        total.direct_bytes += s->metrics_.direct_bytes;
        total.copied_bytes += s->metrics_.copied_bytes;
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
                            std::string* evicted, std::shared_ptr<std::byte[]> received) {
    if (evicted) evicted->clear();
    if (key.empty() || page.size() != pool_.block_size()) return PutResult::invalid_page;
    auto guard = lock();
    if (index_.contains(key)) return PutResult::already_present;

    std::shared_ptr<std::byte[]> block;
    auto victim = hot_lru_.end();
    std::string discarded;
    if (hot_lru_.size() == hot_capacity_) {
        victim = hot_victim();
        if (victim == hot_lru_.end()) return PutResult::no_capacity;
        if (cold_) {
            cold_->write_spare({victim->block.get(), page.size()});
            if (cold_lru_.size() == cold_->capacity) discarded = cold_lru_.back().key;
        } else {
            discarded = victim->key;
        }
    }

    if (!received && victim == hot_lru_.end()) {
        block = pool_.try_acquire();
        if (!block) throw std::logic_error("vacant cache slot unavailable");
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
    if (received) {
        block = std::move(received);
        if (profile_) metrics_.direct_bytes += page.size();
    } else {
        const auto start = profile_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::memcpy(block.get(), page.data(), page.size());
        if (profile_) {
            metrics_.put_copy_time += std::chrono::steady_clock::now() - start;
            metrics_.copied_bytes += page.size();
        }
    }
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
