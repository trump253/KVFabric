#include "protocol.h"

#include <boost/endian/conversion.hpp>

#include <algorithm>
#include <stdexcept>

namespace kvcache {

std::string_view status_name(TransferStatus status) noexcept {
    switch (status) {
        case TransferStatus::ok: return "ok";
        case TransferStatus::already_present: return "already_present";
        case TransferStatus::miss: return "miss";
        case TransferStatus::no_capacity: return "no_capacity";
        case TransferStatus::invalid_page: return "invalid_page";
        case TransferStatus::too_large: return "too_large";
    }
    return "unknown";
}

namespace wire {
namespace {

constexpr std::array magic{std::byte{'K'}, std::byte{'V'}, std::byte{'F'}, std::byte{'1'}};

void validate_header(Header h, bool response) {
    if (h.op != Op::put && h.op != Op::get && h.op != Op::exists) {
        throw std::runtime_error("unknown transfer operation");
    }
    const auto prefixes = h.count * ItemPrefix{}.size();
    if (h.count == 0 || h.count > max_items || h.body_size > max_body ||
        h.body_size < prefixes + (response ? 0 : h.count)) {
        throw std::runtime_error("invalid batch count or body length");
    }
    if (response && h.op != Op::get && h.body_size != prefixes) {
        throw std::runtime_error("unexpected data in status-only reply");
    }
    if (!response && h.op != Op::put && h.body_size > prefixes + h.count * max_key) {
        throw std::runtime_error("key list exceeds its size limit");
    }
}

// Consume only after checking the remaining length. This also avoids adding
// two peer-supplied sizes to compute an unchecked end offset.
std::span<const std::byte> take(std::span<const std::byte>& body, std::size_t length) {
    if (length > body.size()) {
        throw std::runtime_error("incomplete transfer item");
    }
    auto field = body.first(length);
    body = body.subspan(length);
    return field;
}

std::uint32_t take_u32(std::span<const std::byte>& body) {
    auto field = take(body, 4);
    return boost::endian::load_big_u32(reinterpret_cast<const unsigned char*>(field.data()));
}

bool allowed_reply(Op op, TransferStatus status) {
    switch (status) {
        case TransferStatus::ok: return true;
        case TransferStatus::miss: return op == Op::get || op == Op::exists;
        case TransferStatus::too_large: return op == Op::get;
        case TransferStatus::already_present:
        case TransferStatus::invalid_page: return op == Op::put;
        case TransferStatus::no_capacity: return op == Op::put || op == Op::get;
    }
    return false;
}

}  // namespace

HeaderBytes encode_header(Header h, bool response) {
    validate_header(h, response);
    HeaderBytes bytes{};
    std::copy(magic.begin(), magic.end(), bytes.begin());
    bytes[4] = static_cast<std::byte>(h.op);
    bytes[5] = static_cast<std::byte>(response);
    auto* p = reinterpret_cast<unsigned char*>(bytes.data());
    boost::endian::store_big_u16(p + 6, h.count);
    boost::endian::store_big_u32(p + 8, h.id);
    boost::endian::store_big_u32(p + 12, h.body_size);
    return bytes;
}

Header decode_header(const HeaderBytes& bytes, bool response) {
    if (!std::equal(magic.begin(), magic.end(), bytes.begin()) ||
        bytes[5] != static_cast<std::byte>(response)) {
        throw std::runtime_error("unexpected transfer protocol version or direction");
    }
    const auto* p = reinterpret_cast<const unsigned char*>(bytes.data());
    Header h{static_cast<Op>(bytes[4]), boost::endian::load_big_u16(p + 6),
             boost::endian::load_big_u32(p + 8), boost::endian::load_big_u32(p + 12)};
    validate_header(h, response);
    return h;
}

ItemPrefix item_prefix(std::uint32_t first, std::uint32_t length) {
    ItemPrefix bytes{};
    auto* p = reinterpret_cast<unsigned char*>(bytes.data());
    boost::endian::store_big_u32(p, first);
    boost::endian::store_big_u32(p + 4, length);
    return bytes;
}

std::pair<std::uint32_t, std::uint32_t> request_lengths(Op op, std::span<const std::byte> prefix) {
    const auto key = take_u32(prefix);
    const auto data = take_u32(prefix);
    if (key == 0 || key > max_key || (op != Op::put && data != 0))
        throw std::runtime_error("invalid request key or data length");
    return {key, data};
}

std::vector<RequestItem> decode_request(Header h, std::span<const std::byte> body) {
    if (body.size() != h.body_size) {
        throw std::runtime_error("request length mismatch");
    }
    std::vector<RequestItem> items;
    items.reserve(h.count);
    for (std::size_t i = 0; i < h.count; ++i) {
        const auto [key_length, data_length] = request_lengths(h.op, take(body, sizeof(ItemPrefix)));
        const auto key = take(body, key_length);
        items.push_back({{reinterpret_cast<const char*>(key.data()), key.size()},
                         take(body, data_length)});
    }
    if (!body.empty()) {
        throw std::runtime_error("trailing request bytes");
    }
    return items;
}

std::vector<ReplyItem> decode_reply(Header h, std::span<const std::byte> body) {
    if (body.size() != h.body_size) {
        throw std::runtime_error("reply length mismatch");
    }
    std::vector<ReplyItem> items;
    items.reserve(h.count);
    for (std::size_t i = 0; i < h.count; ++i) {
        const auto status = static_cast<TransferStatus>(take_u32(body));
        const auto length = take_u32(body);
        const bool has_page = h.op == Op::get && status == TransferStatus::ok;
        if (!allowed_reply(h.op, status) || (length != 0) != has_page) {
            throw std::runtime_error("invalid status or payload for operation");
        }
        items.push_back({status, take(body, length)});
    }
    if (!body.empty()) {
        throw std::runtime_error("trailing reply bytes");
    }
    return items;
}

}  // namespace wire
}  // namespace kvcache
