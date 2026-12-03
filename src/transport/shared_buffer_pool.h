#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>

namespace kvcache {

// One producer and one consumer attach for the lifetime of a worker pair.
// A raw data view keeps the mapping alive. Its user must still own the slot
// and finish external DMA before publishing, releasing or cancelling it.
class SharedBufferPool {
public:
    static std::unique_ptr<SharedBufferPool> create(size_t slots, size_t slot_bytes);
    static std::unique_ptr<SharedBufferPool> open(const std::string& name, size_t slots, size_t slot_bytes, bool producer = false);
    ~SharedBufferPool();
    SharedBufferPool(const SharedBufferPool&) = delete;
    SharedBufferPool& operator=(const SharedBufferPool&) = delete;

    const std::string& name() const { return name_; }
    size_t stride() const { return stride_; }
    std::span<std::byte> data() const;
    std::pair<size_t, uint64_t> acquire(const std::string& request, size_t length);
    void publish(size_t slot, uint64_t generation);
    void begin_read(size_t slot, uint64_t generation, const std::string& request, size_t length);
    void release(size_t slot, uint64_t generation);
    bool cancel(size_t slot, uint64_t generation);
    void unlink();

private:
    struct Slot;
    SharedBufferPool(std::string name, size_t slots, size_t slot_bytes, bool create, bool producer);
    Slot& at(size_t slot, bool producer);
    std::string name_;
    size_t slots_, slot_bytes_, stride_, data_offset_, extent_;
    void* mapping_;
    int owner_pid_ = 0;
    bool named_ = false;
    bool producer_;
    std::atomic<size_t> next_{0};
};

}  // namespace kvcache
