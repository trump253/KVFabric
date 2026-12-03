#pragma once

#include "kvcache/transfer_status.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace kvcache::wire {

inline constexpr std::size_t max_items = 64;
inline constexpr std::size_t max_key = 1024;
inline constexpr std::size_t max_body = 16 * 1024 * 1024;
enum class Op : std::uint8_t { put = 1, get = 2, exists = 3 };

struct Header {
    Op op;
    std::uint16_t count;
    std::uint32_t id;
    std::uint32_t body_size;
};
using HeaderBytes = std::array<std::byte, 16>;
using ItemPrefix = std::array<std::byte, 8>;

HeaderBytes encode_header(Header header, bool response);
Header decode_header(const HeaderBytes& bytes, bool response);
ItemPrefix item_prefix(std::uint32_t first, std::uint32_t length);

// Decodes the two network-order uint32 fields and validates the item type.
std::pair<std::uint32_t, std::uint32_t> request_lengths(Op op, std::span<const std::byte> prefix);

// Views borrow the frame body. Decoding validates the entire body before
// returning any items to the cache or caller.
struct RequestItem { std::string_view key; std::span<const std::byte> data; };
struct ReplyItem { TransferStatus status; std::span<const std::byte> data; };
std::vector<RequestItem> decode_request(Header header, std::span<const std::byte> body);
std::vector<ReplyItem> decode_reply(Header header, std::span<const std::byte> body);

}  // namespace kvcache::wire
