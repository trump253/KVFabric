#pragma once

#include <cstdint>
#include <string_view>

namespace kvcache {

enum class TransferStatus : std::uint32_t {
    ok = 0,
    already_present = 1,
    miss = 2,
    no_capacity = 3,
    invalid_page = 4,
    too_large = 5
};

std::string_view status_name(TransferStatus status) noexcept;

}  // namespace kvcache
