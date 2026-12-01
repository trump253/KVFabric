#pragma once

#include <cstddef>
#include <memory>

namespace kvcache {

class BlockPool {
public:
    BlockPool(std::size_t block_size, std::size_t block_count);
    BlockPool(const BlockPool&) = delete;
    BlockPool& operator=(const BlockPool&) = delete;

    std::size_t block_size() const noexcept;

    // Empty on exhaustion. The last owner returns the slot, even if the pool
    // object has gone away. Fill all block_size() bytes before sharing them.
    [[nodiscard]] std::shared_ptr<std::byte[]> try_acquire();

private:
    struct State;
    std::shared_ptr<State> state_;
};

}  // namespace kvcache
