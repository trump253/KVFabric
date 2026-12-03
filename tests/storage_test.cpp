#include "kvcache/block_pool.h"
#include "kvcache/cache_manager.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <functional>
#include <limits>
#include <vector>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {

using namespace kvcache;

void check(bool passed, const char* expression, int line) {
    if (!passed) {
        std::cerr << "storage_test.cpp:" << line << ": " << expression << '\n';
        std::exit(EXIT_FAILURE);
    }
}
#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

std::span<const std::byte> bytes(std::string_view text) {
    return std::as_bytes(std::span(text.data(), text.size()));
}

void test_pool() {
    auto invalid = [](std::size_t size, std::size_t count) {
        try {
            BlockPool pool(size, count);
            return false;
        } catch (const std::logic_error&) {
            return true;
        }
    };
    CHECK(invalid(0, 2));
    CHECK(invalid(2, 0));
    CHECK(invalid(std::numeric_limits<std::size_t>::max() / 2 + 1, 2));

    BlockPool pool(4, 2);
    auto first = pool.try_acquire();
    auto second = pool.try_acquire();
    CHECK(first && second && first.get() != second.get());
    auto copy = first;
    first.reset();
    CHECK(!pool.try_acquire());
    copy.reset();
    CHECK(pool.try_acquire());
}

void test_publication_and_lru() {
    CacheManager cache(4, 2);
    CHECK(cache.put("a", bytes("aaaa")) == PutResult::stored);
    CHECK(cache.put("b", bytes("bbbb")) == PutResult::stored);
    CHECK(cache.put("", bytes("0000")) == PutResult::invalid_page);
    CHECK(cache.put("c", bytes("xxx")) == PutResult::invalid_page);
    CHECK(cache.put("c", bytes("xxxxx")) == PutResult::invalid_page);
    CHECK(!cache.get("c"));
    CHECK(cache.put("a", bytes("xxxx")) == PutResult::already_present);
    CHECK(std::ranges::equal(cache.get("a").bytes(), bytes("aaaa")));
    CHECK(cache.put("b", bytes("xxxx")) == PutResult::already_present);
    CHECK(cache.put("c", bytes("cccc")) == PutResult::stored);
    CHECK(!cache.get("b"));
    CHECK(std::ranges::equal(cache.get("a").bytes(), bytes("aaaa")));
    CHECK(std::ranges::equal(cache.get("c").bytes(), bytes("cccc")));
}

void test_pinned_lifetime() {
    ReadHandle survivor;
    {
        CacheManager cache(4, 2);
        CHECK(cache.put("a", bytes("aaaa")) == PutResult::stored);
        auto reader = cache.get("a");
        survivor = reader;
        reader = {};
        CHECK(cache.put("b", bytes("bbbb")) == PutResult::stored);
        std::jthread writer([&] {
            CHECK(cache.put("c", bytes("cccc")) == PutResult::stored);
        });
        writer.join();
        CHECK(!cache.get("b"));
        auto pinned_c = cache.get("c");
        CHECK(pinned_c);
        CHECK(cache.put("d", bytes("dddd")) == PutResult::no_capacity);
        CHECK(!cache.get("d"));
        CHECK(std::ranges::equal(pinned_c.bytes(), bytes("cccc")));
        pinned_c = {};
        CHECK(cache.put("d", bytes("dddd")) == PutResult::stored);
    }
    CHECK(std::ranges::equal(survivor.bytes(), bytes("aaaa")));
}

void test_shard_capacity() {
    CacheManager cache(4, 3, {}, 0, 2);
    std::array<std::vector<std::string>, 2> keys;
    for (int i = 0; keys[0].size() < 3 || keys[1].empty(); ++i) {
        auto key = std::to_string(i);
        keys[std::hash<std::string>{}(key) % 2].push_back(key);
    }
    const auto& busy = keys[0];  // two hot slots here, one in the other shard
    CHECK(cache.put(busy[0], bytes("aaaa")) == PutResult::stored);
    CHECK(cache.put(busy[1], bytes("bbbb")) == PutResult::stored);
    auto first = cache.get(busy[0]);
    auto second = cache.get(busy[1]);
    CHECK(cache.put(busy[2], bytes("cccc")) == PutResult::no_capacity);
    CHECK(cache.put(keys[1][0], bytes("dddd")) == PutResult::stored);
    second = {};
    std::string evicted;
    CHECK(cache.put(busy[2], bytes("cccc"), &evicted) == PutResult::stored);
    CHECK(evicted == busy[1] && !cache.contains(evicted));
    CHECK(std::ranges::equal(first.bytes(), bytes("aaaa")));
}

void test_reserved_put() {
    CacheManager cache(4, 1, {}, 0, 1, true, 1);
    auto pending = cache.reserve_put("new", 4);
    CHECK(pending && !cache.reserve_put("extra", 4));
    CHECK(cache.put("old", bytes("keep")) == PutResult::stored);
    std::ranges::copy(bytes("part"), pending.bytes().begin());
    CHECK(!cache.contains("new"));
    auto pinned = cache.get("old");
    CHECK(std::move(pending).publish() == PutResult::no_capacity);
    CHECK(!pending && std::ranges::equal(pinned.bytes(), bytes("keep")));
    pinned = {};
    auto retry = cache.reserve_put("new", 4);
    auto* received_at = retry.bytes().data();
    std::ranges::copy(bytes("done"), retry.bytes().begin());
    std::string evicted;
    CHECK(std::move(retry).publish(&evicted) == PutResult::stored && evicted == "old");
    auto read = cache.get("new");
    CHECK(read.bytes().data() == received_at && std::ranges::equal(read.bytes(), bytes("done")));
    CHECK(cache.profile().direct_bytes == 4 && cache.profile().copied_bytes == 4);
}

void test_concurrent_publication() {
    constexpr std::size_t writers = 4;
    using Page = std::array<std::byte, 4096>;
    CacheManager cache(Page{}.size(), 1);
    std::barrier start(writers);
    std::array<PutResult, writers> results{};
    std::array<std::byte, writers> observed{};
    std::array<std::jthread, writers> threads;
    for (std::size_t i = 0; i < writers; ++i) {
        threads[i] = std::jthread([&, i] {
            Page page;
            page.fill(static_cast<std::byte>(i + 1));
            start.arrive_and_wait();
            results[i] = cache.put("shared", page);
            auto read = cache.get("shared");
            CHECK(read && read.bytes().size() == page.size());
            observed[i] = read.bytes().front();
            CHECK(std::ranges::all_of(read.bytes(), [&](std::byte value) {
                return value == observed[i];
            }));
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    CHECK(std::ranges::count(results, PutResult::stored) == 1);
    CHECK(std::ranges::count(results, PutResult::already_present) == writers - 1);
    auto winner = std::ranges::find(results, PutResult::stored) - results.begin();
    CHECK(std::ranges::count(observed, static_cast<std::byte>(winner + 1)) == writers);
}

}  // namespace

int main() {
    test_pool();
    test_publication_and_lru();
    test_pinned_lifetime();
    test_shard_capacity();
    test_reserved_put();
    test_concurrent_publication();
    std::cout << "Passed pool, publication/LRU, pinned lifetime and concurrent publication\n";
}
