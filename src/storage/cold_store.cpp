#include "cold_store.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace kvcache {
namespace {

std::size_t read_slots(std::size_t size, std::size_t count) {
    if (!size || !count || count >= static_cast<std::size_t>(std::numeric_limits<off_t>::max()) / size) {
        throw std::invalid_argument("invalid cold file dimensions including spare slot");
    }
    // At most one 16 MiB reply of staging memory, with 64 small pages at most.
    return std::min({count, std::size_t{64}, std::max<std::size_t>(1, (16u << 20) / size)});
}

}  // namespace

ColdStore::ColdStore(const std::string& directory, std::size_t size, std::size_t count)
    : capacity(count), read_buffers(size, read_slots(size, count)), block_size_(size) {
    free_.reserve(count + 1);
    for (std::size_t i = count + 1; i > 0; --i) {
        free_.push_back(i - 1);
    }
    auto path = directory + "/kvfabric-XXXXXX";
    int fd = ::mkostemp(path.data(), O_CLOEXEC);
    if (fd == -1) {
        throw std::system_error(errno, std::generic_category(), "create cold file");
    }
    if (::unlink(path.c_str()) == -1) {
        const int error = errno;
        ::close(fd);
        throw std::system_error(error, std::generic_category(), "unlink cold file");
    }
    int error;
    do {
        error = ::posix_fallocate(fd, 0, static_cast<off_t>((count + 1) * size));
    } while (error == EINTR);
    if (error) {
        ::close(fd);
        throw std::system_error(error, std::generic_category(), "preallocate cold file");
    }
    fd_ = fd;
}

ColdStore::~ColdStore() {
    ::close(fd_);
}

std::size_t ColdStore::claim_spare() noexcept {
    const auto slot = free_.back();
    free_.pop_back();
    return slot;
}

void ColdStore::release(std::size_t slot) noexcept {
    free_.push_back(slot);
}

void ColdStore::write_spare(std::span<const std::byte> page) {
    auto offset = static_cast<off_t>(free_.back() * block_size_);
    while (!page.empty()) {
        auto n = ::pwrite(fd_, page.data(), page.size(), offset);
        if (n == -1 && errno == EINTR) continue;
        if (n <= 0) throw std::system_error(n < 0 ? errno : EIO, std::generic_category(), "cold pwrite");
        page = page.subspan(static_cast<std::size_t>(n));
        offset += n;
    }
}

void ColdStore::read(std::size_t slot, std::span<std::byte> page) {
    auto offset = static_cast<off_t>(slot * block_size_);
    while (!page.empty()) {
        auto n = ::pread(fd_, page.data(), page.size(), offset);
        if (n == -1 && errno == EINTR) continue;
        if (n <= 0) throw std::system_error(n < 0 ? errno : EIO, std::generic_category(), "cold pread");
        page = page.subspan(static_cast<std::size_t>(n));
        offset += n;
    }
}

}  // namespace kvcache
