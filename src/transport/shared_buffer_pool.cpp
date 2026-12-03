#include "shared_buffer_pool.h"

#include <boost/atomic/ipc_atomic.hpp>
#include <boost/uuid/random_generator.hpp>
#include <boost/uuid/uuid_io.hpp>

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <new>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace kvcache {
namespace {
enum State : uint64_t { free_slot, writing, ready, reading };
constexpr uint64_t max_generation = std::numeric_limits<uint64_t>::max() >> 2;
constexpr std::string_view prefix = "/kvfabric-pool-";

uint64_t tag(uint64_t generation, State state) {
    if (!generation || generation > max_generation) throw std::invalid_argument("invalid slot generation");
    return (generation << 2) | state;
}

struct Header {
    uint64_t magic, slots, slot_bytes;
};
constexpr uint64_t pool_magic = 0x4b5646504f4f4c31ULL;

size_t align_page(size_t n, size_t page) {
    if (n > std::numeric_limits<size_t>::max() - (page - 1)) throw std::length_error("pool too large");
    return ((n + page - 1) / page) * page;
}

void validate_request(const std::string& id) {
    if (id.size() != 32 || id.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos)
        throw std::invalid_argument("expected a 32-digit hexadecimal request id");
}

struct File {
    int fd;
    ~File() { if (fd >= 0) ::close(fd); }
};
}  // namespace

struct alignas(64) SharedBufferPool::Slot {
    boost::ipc_atomic<uint64_t> tag{0};
    uint64_t length;
    char request[32];
};

std::unique_ptr<SharedBufferPool> SharedBufferPool::create(size_t slots, size_t slot_bytes) {
    const auto name = std::string(prefix) + boost::uuids::to_string(boost::uuids::random_generator()());
    return std::unique_ptr<SharedBufferPool>(new SharedBufferPool(name, slots, slot_bytes, true, true));
}

std::unique_ptr<SharedBufferPool> SharedBufferPool::open(const std::string& name, size_t slots, size_t slot_bytes, bool producer) {
    if (!name.starts_with(prefix) || name.find('/', 1) != std::string::npos || name.find('\0') != std::string::npos)
        throw std::invalid_argument("invalid shared pool name");
    return std::unique_ptr<SharedBufferPool>(new SharedBufferPool(name, slots, slot_bytes, false, producer));
}

SharedBufferPool::SharedBufferPool(std::string name, size_t slots, size_t slot_bytes, bool create, bool producer)
    : name_(std::move(name)), slots_(slots), slot_bytes_(slot_bytes), producer_(producer) {
    static_assert(boost::ipc_atomic<uint64_t>::is_always_lock_free);
    // One cache line for the header, one per slot. Payload starts on a separate
    // page so CUDA registration covers data only in each process's mapping.
    static_assert(sizeof(Header) <= sizeof(Slot));
    if (!slots || slots > 1024 || !slot_bytes) throw std::invalid_argument("invalid shared pool dimensions");
    const auto page = static_cast<size_t>(::getpagesize());
    stride_ = align_page(slot_bytes, page);
    data_offset_ = align_page((slots + 1) * sizeof(Slot), page);
    if (stride_ > (std::numeric_limits<ssize_t>::max() - data_offset_) / slots)
        throw std::length_error("pool too large");
    extent_ = data_offset_ + slots * stride_;
    File file{::shm_open(name_.c_str(), O_RDWR | O_CLOEXEC | (create ? O_CREAT | O_EXCL : 0), 0600)};
    if (file.fd < 0) throw std::system_error(errno, std::generic_category(), "shm_open");
    if (create) {
        named_ = true;
        owner_pid_ = ::getpid();
    }
    mapping_ = MAP_FAILED;
    try {
        if (create) {
            // Reserve backing pages now. A sparse tmpfs file can otherwise SIGBUS
            // a worker mid-request when it first touches an unallocated page.
            const int error = ::posix_fallocate(file.fd, 0, extent_);
            if (error) throw std::system_error(error, std::generic_category(), "allocate shared pool");
        } else {
            struct stat info{};
            if (::fstat(file.fd, &info)) throw std::system_error(errno, std::generic_category(), "fstat");
            if (info.st_size != static_cast<off_t>(extent_)) throw std::invalid_argument("shared pool extent mismatch");
        }
        mapping_ = ::mmap(nullptr, extent_, PROT_READ | PROT_WRITE, MAP_SHARED, file.fd, 0);
        if (mapping_ == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "mmap");
        auto* header = static_cast<Header*>(mapping_);
        if (create) {
            new (header) Header{pool_magic, slots, slot_bytes};
            auto* meta = static_cast<std::byte*>(mapping_) + sizeof(Slot);
            for (size_t i = 0; i < slots; ++i) new (meta + i * sizeof(Slot)) Slot{};
        } else if (header->magic != pool_magic || header->slots != slots || header->slot_bytes != slot_bytes) {
            throw std::invalid_argument("shared pool layout mismatch");
        }
    } catch (...) {
        if (mapping_ != MAP_FAILED) ::munmap(mapping_, extent_);
        if (named_) ::shm_unlink(name_.c_str());
        throw;
    }
}

void SharedBufferPool::unlink() {
    if (!owner_pid_ || owner_pid_ != ::getpid()) throw std::logic_error("only producer can unlink shared pool");
    if (named_ && ::shm_unlink(name_.c_str()) && errno != ENOENT)
        throw std::system_error(errno, std::generic_category(), "shm_unlink");
    named_ = false;
}

SharedBufferPool::~SharedBufferPool() {
    if (named_ && owner_pid_ == ::getpid()) ::shm_unlink(name_.c_str());
    ::munmap(mapping_, extent_);
}

std::span<std::byte> SharedBufferPool::data() const {
    return {static_cast<std::byte*>(mapping_) + data_offset_, extent_ - data_offset_};
}

SharedBufferPool::Slot& SharedBufferPool::at(size_t slot, bool producer) {
    if (slot >= slots_) throw std::out_of_range("invalid shared pool slot");
    if (producer != producer_) throw std::logic_error("wrong shared pool role");
    auto* addr = static_cast<std::byte*>(mapping_) + (slot + 1) * sizeof(Slot);
    return *reinterpret_cast<Slot*>(addr);
}

std::pair<size_t, uint64_t> SharedBufferPool::acquire(const std::string& request, size_t length) {
    validate_request(request);
    if (!length || length > slot_bytes_) throw std::length_error("invalid slot payload length");
    // The peer releases only after its last use of this generation.
    const size_t first = next_.fetch_add(1, std::memory_order_relaxed) % slots_;
    for (size_t i = 0; i < slots_; ++i) {
        const size_t index = (first + i) % slots_;
        auto& slot = at(index, true);
        auto stamp = slot.tag.load();
        if ((stamp & 3) != free_slot) continue;
        const auto generation = (stamp >> 2) + 1;
        if (!slot.tag.compare_exchange_strong(stamp, tag(generation, writing))) continue;
        std::memcpy(slot.request, request.data(), sizeof(slot.request));
        slot.length = length;
        return {index, generation};
    }
    throw std::runtime_error("shared buffer pool full");
}

void SharedBufferPool::publish(size_t index, uint64_t generation) {
    auto& slot = at(index, true);
    auto expected = tag(generation, writing);
    if (!slot.tag.compare_exchange_strong(expected, tag(generation, ready)))
        throw std::logic_error("stale slot publish");
}

void SharedBufferPool::begin_read(size_t index, uint64_t generation, const std::string& request, size_t length) {
    validate_request(request);
    auto& slot = at(index, false);
    auto expected = tag(generation, ready);
    if (!slot.tag.compare_exchange_strong(expected, tag(generation, reading)))
        throw std::logic_error("shared slot not ready for this generation");
    if (slot.length != length || std::memcmp(slot.request, request.data(), sizeof(slot.request))) {
        slot.tag.store(tag(generation, ready));
        throw std::invalid_argument("shared slot identity or extent mismatch");
    }
}

void SharedBufferPool::release(size_t index, uint64_t generation) {
    auto& slot = at(index, false);
    auto expected = tag(generation, reading);
    if (!slot.tag.compare_exchange_strong(expected, tag(generation, free_slot)))
        throw std::logic_error("stale slot release");
}

bool SharedBufferPool::cancel(size_t index, uint64_t generation) {
    auto& slot = at(index, true);
    auto expected = tag(generation, writing);
    if (slot.tag.compare_exchange_strong(expected, tag(generation, free_slot))) return true;
    expected = tag(generation, ready);
    return slot.tag.compare_exchange_strong(expected, tag(generation, free_slot));
}
}  // namespace kvcache
