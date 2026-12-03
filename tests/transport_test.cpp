#include "kvcache/tcp_client.h"
#include "protocol.h"
#include "shared_buffer_pool.h"
#include "transfer_engine.h"

#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/read.hpp>
#include <boost/asio/write.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <future>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

using namespace kvcache;
using enum TransferStatus;
using boost::asio::ip::tcp;
namespace asio = boost::asio;

const std::string address = "127.0.0.1";

void check(bool passed, const char* expression) {
    if (!passed) {
        throw std::runtime_error(expression);
    }
}
#define CHECK(expression) check((expression), #expression)

bool statuses(const std::vector<PageResult>& pages, std::initializer_list<TransferStatus> expected) {
    return std::ranges::equal(pages, expected, {}, &PageResult::status);
}

void test_shared_slots() {
    const std::string rid(32, 'a');
    auto owner = SharedBufferPool::create(2, 37);
    auto producer = SharedBufferPool::open(owner->name(), 2, 37, true);
    auto consumer = SharedBufferPool::open(owner->name(), 2, 37);
    owner->unlink();

    auto [slot, generation] = producer->acquire(rid, 37);
    auto [other, pending] = producer->acquire(rid, 1);
    CHECK(slot != other);
    bool full = false;
    try { producer->acquire(rid, 1); }
    catch (const std::runtime_error&) { full = true; }
    CHECK(full);
    const size_t offset = slot * producer->stride() + 36;
    producer->data()[offset] = std::byte{42};
    producer->publish(slot, generation);
    bool rejected = false;
    try { consumer->begin_read(slot, generation, std::string(32, 'b'), 37); }
    catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
    consumer->begin_read(slot, generation, rid, 37);
    CHECK(consumer->data()[offset] == std::byte{42});
    CHECK(!producer->cancel(slot, generation));
    consumer->release(slot, generation);

    const auto [again, newer] = producer->acquire(rid, 2);
    CHECK(again == slot && newer > generation);
    CHECK(!producer->cancel(slot, generation));
    bool stale = false;
    try { consumer->release(slot, generation); }
    catch (const std::logic_error&) { stale = true; }
    CHECK(stale);
    CHECK(producer->cancel(other, pending));
    producer->publish(again, newer);
    CHECK(producer->cancel(again, newer));
}

void test_batches(std::uint16_t port, std::size_t page_size) {
    TcpClient client(address, port);
    std::vector first(page_size, std::byte{0});
    std::vector second(page_size, std::byte{0xff});
    first.back() = std::byte{0x7f};
    std::array pages{PutPage{"a", first}, PutPage{"a", second},
                     PutPage{"invalid", std::span(first).first(1)}, PutPage{"b", second}};
    CHECK(statuses(client.put(pages), {ok, already_present, invalid_page, ok}));

    const std::array<std::string, 3> keys{"b", "invalid", "a"};
    const auto presence = client.exists(keys);
    CHECK(statuses(presence, {ok, miss, ok}));
    CHECK(std::ranges::all_of(presence, [](const auto& page) { return page.data.empty(); }));
    const auto read = client.get(keys);
    CHECK(statuses(read, {ok, miss, ok}));
    CHECK(read[0].data == second && read[1].data.empty() && read[2].data == first);
    std::vector hit(page_size, std::byte{7}), missing = hit, wrong_size(page_size - 1, std::byte{7});
    std::array outputs{std::span(hit), std::span(missing), std::span(wrong_size)};
    CHECK(client.get_into(keys, outputs) == std::vector({ok, miss, invalid_page}));
    CHECK(hit == second && std::ranges::all_of(missing, [](auto v) { return v == std::byte{7}; }));
    CHECK(std::ranges::all_of(wrong_size, [](auto v) { return v == std::byte{7}; }));
}

void test_competing_clients(std::uint16_t port, std::size_t page_size) {
    std::barrier start(2);
    auto write_read = [&](std::byte value) {
        std::vector page(page_size, value);
        start.arrive_and_wait();
        TcpClient client(address, port);
        auto written = client.put(std::array{PutPage{"shared", page}});
        auto read = client.get(std::array<std::string, 1>{"shared"});
        CHECK(written.size() == 1 && statuses(read, {ok}));
        return std::pair{written[0].status, std::move(read[0].data)};
    };
    auto worker = std::async(std::launch::async, write_read, std::byte{1});
    auto local = write_read(std::byte{2});
    auto remote = worker.get();
    CHECK((remote.first == ok && local.first == already_present) ||
          (local.first == ok && remote.first == already_present));
    const auto winner = remote.first == ok ? std::byte{1} : std::byte{2};
    CHECK(local.second == remote.second && local.second == std::vector(page_size, winner));
}

asio::awaitable<void> test_transfer_progress() {
    const auto executor = co_await asio::this_coro::executor;
    tcp::acceptor listener(executor, {asio::ip::make_address(address), 0});
    tcp::socket peer(executor);
    peer.connect(listener.local_endpoint());
    boost::beast::tcp_stream stream(listener.accept());
    asio::write(peer, asio::buffer("abc", 3));
    peer.shutdown(tcp::socket::shutdown_send);

    TransferEngine tcp_engine(stream);
    std::string target(6, '?');
    const std::array reads{asio::mutable_buffer(target.data(), 2),
                           asio::mutable_buffer(target.data() + 2, 4)};
    try {
        co_await tcp_engine.receive(reads);
        throw std::runtime_error("incomplete TCP transfer succeeded");
    } catch (const TcpTransferError& error) {
        CHECK(error.code() == asio::error::eof);
        CHECK(error.completed_buffers == 1 && error.partial_bytes == 1);
        CHECK(target == "abc???");
    }

    std::array<std::byte, 3> region{};
    TransferEngine shm_engine(region);
    const std::array writes{asio::const_buffer("ab", 2), asio::const_buffer("cd", 2)};
    try {
        co_await shm_engine.send(writes);
        throw std::runtime_error("oversize shared-memory transfer succeeded");
    } catch (const std::length_error&) {
        CHECK(std::ranges::all_of(region, [](auto byte) { return byte == std::byte{}; }));
    }
    co_await shm_engine.send(std::span(writes).first(1));
    CHECK(region[0] == std::byte{'a'} && region[1] == std::byte{'b'});
}

void test_interrupted_put(std::uint16_t port, std::uint32_t page_size, bool disconnect) {
    const std::string key = disconnect ? "interrupted" : "stalled";
    const auto key_size = static_cast<std::uint32_t>(key.size());
    auto prefix = wire::item_prefix(key_size, page_size);
    const auto first_key = key + "/first";
    const auto first_prefix = wire::item_prefix(first_key.size(), page_size);
    const auto item_size = static_cast<std::uint32_t>(prefix.size()) + key_size + page_size;
    const auto size = static_cast<std::uint32_t>(item_size + first_prefix.size() + first_key.size() + page_size);
    auto header = wire::encode_header({wire::Op::put, 2, 1, size}, false);

    asio::io_context io;
    tcp::socket socket(io);
    socket.connect({asio::ip::make_address(address), port});
    std::array<std::byte, 1> fragment{};
    std::array parts{asio::const_buffer(prefix.data(), prefix.size()),
                     asio::const_buffer(key.data(), key.size()),
                     asio::const_buffer(fragment.data(), fragment.size())};
    std::vector<std::byte> first_page(page_size, std::byte{1});
    asio::write(socket, std::array<asio::const_buffer, 4>{
        asio::buffer(header), asio::buffer(first_prefix), asio::buffer(first_key), asio::buffer(first_page)});
    // Interrupt the final item after the first complete page entered its private reservation.
    asio::write(socket, parts);
    if (disconnect) {
        socket.shutdown(tcp::socket::shutdown_send);
    }
    // For a stalled writer the server's deadline must close the connection.
    boost::system::error_code closed;
    socket.read_some(asio::buffer(fragment), closed);
    CHECK(closed == asio::error::eof || closed == asio::error::connection_reset);

    TcpClient client(address, port);
    CHECK(statuses(client.get(std::array{first_key, key}), {miss, miss}));
    std::vector complete(page_size, std::byte{7});
    CHECK(statuses(client.put(std::array{PutPage{key, complete}}), {ok}));
}

void test_slow_reader(std::uint16_t port, std::uint32_t page_size) {
    TcpClient writer(address, port);
    std::vector page(page_size, std::byte{3});
    const std::string key = "held";
    CHECK(statuses(writer.put(std::array{PutPage{key, page}}), {ok}));

    asio::io_context io;
    tcp::socket reader(io, tcp::v4());
    reader.set_option(asio::socket_base::receive_buffer_size(4096));
    reader.connect({asio::ip::make_address(address), port});
    const auto key_size = static_cast<std::uint32_t>(key.size());
    const auto prefix = wire::item_prefix(key_size, 0);
    auto header = wire::encode_header({wire::Op::get, 1, 1,
                                      static_cast<std::uint32_t>(prefix.size()) + key_size}, false);
    asio::write(reader, std::array<asio::const_buffer, 3>{
        asio::buffer(header), asio::buffer(prefix), asio::buffer(key)});
    // The response header confirms GET acquired the slot. Leave its page unread.
    asio::read(reader, asio::buffer(header));
    CHECK(wire::decode_header(header, true).body_size == prefix.size() + page_size);
    page.front() = std::byte{4};
    const std::array replacement{PutPage{"replacement", page}};
    CHECK(statuses(writer.put(replacement), {no_capacity}));

    reader.close();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    auto result = writer.put(replacement);
    while (statuses(result, {no_capacity}) && std::chrono::steady_clock::now() < deadline) {
        result = writer.put(replacement);
    }
    CHECK(statuses(result, {ok}));
    auto read = writer.get(std::array<std::string, 2>{key, "replacement"});
    CHECK(statuses(read, {miss, ok}) && read[1].data == page);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 3 || argc == 4);
        const auto port = static_cast<std::uint16_t>(std::stoul(argv[1]));
        const auto page_size = static_cast<std::uint32_t>(std::stoul(argv[2]));
        if (argc == 4) {
            CHECK(std::string_view(argv[3]) == "slow-reader");
            test_slow_reader(port, page_size);
            std::cout << "Passed in-flight GET pin and slot reuse after disconnect\n";
            return 0;
        }
        asio::io_context io;
        auto progress = asio::co_spawn(io, test_transfer_progress(), asio::bind_executor(io.get_executor(), asio::use_future));
        io.run();
        progress.get();
        test_shared_slots();
        test_batches(port, page_size);
        test_competing_clients(port, page_size);
        test_interrupted_put(port, page_size, true);
        test_interrupted_put(port, page_size, false);
        std::cout << "Passed batch round trips, concurrent clients, disconnect and deadline\n";
    } catch (const std::exception& error) {
        std::cerr << "transport test failed: " << error.what() << '\n';
        return 1;
    }
}
