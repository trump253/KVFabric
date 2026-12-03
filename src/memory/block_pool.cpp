#include "kvcache/block_pool.h"

#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace kvcache {
namespace {

std::size_t checked_capacity(std::size_t block_size, std::size_t block_count) {
    if (block_size == 0 || block_count == 0) {
        throw std::invalid_argument("block size and count must be positive");
    }
    if (block_count > std::numeric_limits<std::size_t>::max() / block_size) {
        throw std::length_error("block pool capacity overflows size_t");
    }
    return block_size * block_count;
}

}  // namespace

struct BlockPool::State {
    State(std::size_t size, std::size_t count)
        : block_size(size),
          storage(std::make_unique_for_overwrite<std::byte[]>(checked_capacity(size, count))) {
        free_slots.reserve(count);
        for (std::size_t i = count; i > 0; --i) {
            free_slots.push_back(i - 1);
        }
    }

    // The shared pointer returned to callers points into storage, but owns this
    // lease. The free list was sized at startup, so returning a slot cannot allocate.
    struct Lease {
        Lease(std::shared_ptr<State> owner, std::size_t index)
            : pool(std::move(owner)), slot(index) {}
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;

        std::shared_ptr<State> pool;
        std::size_t slot;

        ~Lease() {
            std::lock_guard lock(pool->mutex);
            pool->free_slots.push_back(slot);
        }
    };

    const std::size_t block_size;
    std::unique_ptr<std::byte[]> storage;
    std::vector<std::size_t> free_slots;
    std::mutex mutex;
};

BlockPool::BlockPool(std::size_t block_size, std::size_t block_count)
    : state_(std::make_shared<State>(block_size, block_count)) {}

std::size_t BlockPool::block_size() const noexcept {
    return state_->block_size;
}

std::shared_ptr<std::byte[]> BlockPool::try_acquire(std::size_t keep_free) {
    std::lock_guard lock(state_->mutex);
    if (state_->free_slots.size() <= keep_free) {
        return {};
    }
    const auto slot = state_->free_slots.back();
    auto lease = std::make_shared<State::Lease>(state_, slot);
    state_->free_slots.pop_back();
    return {std::move(lease), state_->storage.get() + slot * state_->block_size};
}

}  // namespace kvcache
