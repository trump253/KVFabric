#include "kvcache/cache_manager.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <utility>

namespace kvcache {

ReadHandle::ReadHandle(std::shared_ptr<const std::byte[]> block, std::size_t size)
    : block_(std::move(block)), size_(size) {}

std::span<const std::byte> ReadHandle::bytes() const noexcept {
    return {block_.get(), block_ ? size_ : 0};
}

CacheManager::CacheManager(std::size_t block_size, std::size_t block_count)
    : pool_(block_size, block_count) {}

PutResult CacheManager::put(const std::string& key, std::span<const std::byte> page,
                            std::string* evicted) {
    if (evicted) {
        evicted->clear();
    }
    if (key.empty() || page.size() != pool_.block_size()) {
        return PutResult::invalid_page;
    }
    std::lock_guard lock(mutex_);
    if (index_.contains(key)) {
        return PutResult::already_present;
    }

    auto block = pool_.try_acquire();
    if (!block) {
        // Only get() can make the first external owner, under this same lock.
        const auto victim = std::find_if(lru_.rbegin(), lru_.rend(), [](const Entry& entry) {
            return entry.block.use_count() == 1;
        });
        if (victim == lru_.rend()) {
            return PutResult::no_capacity;
        }
        if (evicted) {
            *evicted = victim->key;
        }
        index_.erase(victim->key);
        lru_.erase(std::prev(victim.base()));  // Last owner returns the slot to our private pool.
        block = pool_.try_acquire();
    }

    std::memcpy(block.get(), page.data(), page.size());
    // Stage the node locally so a failed map allocation also releases its slot.
    std::list<Entry> pending;
    pending.push_front({key, std::move(block)});
    index_.emplace(key, pending.begin());
    lru_.splice(lru_.begin(), pending);
    return PutResult::stored;
}

ReadHandle CacheManager::get(const std::string& key) {
    std::lock_guard lock(mutex_);
    const auto found = index_.find(key);
    if (found == index_.end()) {
        return {};
    }
    const auto entry = found->second;
    lru_.splice(lru_.begin(), lru_, entry);
    return ReadHandle(entry->block, pool_.block_size());
}

bool CacheManager::contains(const std::string& key) {
    std::lock_guard lock(mutex_);
    return index_.contains(key);
}

}  // namespace kvcache
