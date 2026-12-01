#include "kvcache/cache_manager.h"
#include "cold_store.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace kvcache {

ReadHandle::ReadHandle(std::shared_ptr<const std::byte[]> block, std::size_t size)
    : block_(std::move(block)), size_(size) {}

std::span<const std::byte> ReadHandle::bytes() const noexcept {
    return {block_.get(), block_ ? size_ : 0};
}

CacheManager::CacheManager(std::size_t size, std::size_t count,
                           const std::string& directory, std::size_t cold_slots)
    : pool_(size, count) {
    if (directory.empty() != (cold_slots == 0)) {
        throw std::invalid_argument("configure both cold directory and cold slot count");
    }
    if (cold_slots) cold_ = std::make_unique<ColdStore>(directory, size, cold_slots);
}

CacheManager::~CacheManager() = default;

CacheManager::Entries::iterator CacheManager::hot_victim() {
    auto victim = std::find_if(hot_lru_.rbegin(), hot_lru_.rend(), [](const Entry& entry) {
        return entry.block.use_count() == 1;
    });
    return victim == hot_lru_.rend() ? hot_lru_.end() : std::prev(victim.base());
}

// write_spare() has completed. Moving the list node preserves its index iterator.
std::shared_ptr<std::byte[]> CacheManager::demote(Entries::iterator entry) {
    entry->slot = cold_->claim_spare();
    cold_lru_.splice(cold_lru_.begin(), hot_lru_, entry);
    return std::move(entry->block);
}

PutResult CacheManager::put(const std::string& key, std::span<const std::byte> page,
                            std::string* evicted) {
    if (evicted) evicted->clear();
    if (key.empty() || page.size() != pool_.block_size()) return PutResult::invalid_page;
    std::lock_guard lock(mutex_);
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

ReadHandle CacheManager::get(const std::string& key, bool* no_buffer) {
    if (no_buffer) *no_buffer = false;
    std::lock_guard lock(mutex_);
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

bool CacheManager::contains(const std::string& key) {
    std::lock_guard lock(mutex_);
    return index_.contains(key);
}

}  // namespace kvcache
