#include "control_rpc.h"
#include "kvcache/cluster_client.h"

#include <algorithm>
#include <array>
#include <csignal>
#include <iostream>
#include <thread>

using namespace kvcache;
namespace {

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

ctl::Routes locate(ctl::Directory::Stub& directory, std::span<const std::string> keys,
                   const std::string& writer = {}, bool reading = false) {
    ctl::Query request;
    request.set_writer(writer);
    request.set_reading_pages(reading);
    for (const auto& key : keys) {
        auto* o = request.add_objects();
        o->set_key(key);
        o->set_size(256);
    }
    ctl::Routes reply;
    call_rpc(directory, &ctl::Directory::Stub::Locate, request, reply);
    return reply;
}

void run(const std::string& endpoint, int first_pid) {
    auto directory = directory_stub(endpoint);
    ClusterClient client(endpoint);
    std::array keys{std::string("transaction")};
    auto start = locate(*directory, keys, "writer-A").rows(0);
    check(start.state() == ctl::RESERVED, "cannot reserve");
    const auto route = start.locations(0);
    check(locate(*directory, keys, "writer-A").rows(0).locations(0).ticket() == route.ticket(), "unstable reservation");
    check(locate(*directory, keys, "writer-B").rows(0).state() == ctl::FULL, "concurrent writer got a pending key");
    check(client.exists(keys)[0].status == TransferStatus::miss, "uncommitted key readable");
    TcpClient raw(route.address(), route.port());
    std::vector<std::byte> page(256, std::byte{19});
    std::array<PutPage,1> writes{{{route.ticket(),page}}};
    check(raw.put(writes)[0].status == TransferStatus::ok, "valid ticket rejected");
    check(raw.put(writes)[0].status == TransferStatus::already_present, "commit retry not idempotent");
    check(client.get(keys)[0].data == page, "committed bytes mismatch");
    writes[0].key = "forged-ticket";
    check(raw.put(writes)[0].status == TransferStatus::invalid_page, "unreserved ticket accepted");

    keys[0] = "abandoned";
    auto abandoned = locate(*directory, keys, "writer-A").rows(0).locations(0);
    std::this_thread::sleep_for(std::chrono::milliseconds(1250));
    auto fresh = locate(*directory, keys, "writer-B").rows(0);
    check(fresh.state() == ctl::RESERVED && fresh.locations(0).ticket() != abandoned.ticket(), "expired ticket retained");
    TcpClient old(abandoned.address(), abandoned.port());
    writes[0].key = abandoned.ticket();
    check(old.put(writes)[0].status == TransferStatus::invalid_page, "expired ticket accepted");

    constexpr std::size_t n = 75;
    std::vector<std::string> batch_keys;
    std::vector<std::vector<std::byte>> values;
    std::vector<PutPage> batch;
    for (std::size_t i = 0; i < n; ++i) {
        batch_keys.push_back("cluster-" + std::to_string(i));
        values.emplace_back(256, static_cast<std::byte>(i));
        batch.push_back({batch_keys.back(), values.back()});
    }
    auto put = client.put(batch);
    auto get = client.get(batch_keys);
    auto dup = client.put(batch);
    auto locations = locate(*directory, batch_keys);
    std::size_t first_count = 0;
    for (std::size_t i = 0; i < n; ++i) {
        check(put[i].status == TransferStatus::ok && get[i].data == values[i], "batch data mismatch");
        check(dup[i].status == TransferStatus::already_present, "duplicate key changed");
        if (locations.rows(i).locations(0).node() == "a") ++first_count;
    }
    check(first_count > 0 && first_count < n/2, "capacity-aware placement did not use both nodes proportionally");
    std::size_t other = 1;
    while (locations.rows(other).locations(0).node() == locations.rows(0).locations(0).node()) ++other;
    std::array<std::byte, 384> shared;
    shared.fill(std::byte{0xff});
    const std::array alias_keys{batch_keys.front(), batch_keys[other]};
    const std::array<std::span<std::byte>, 2> targets{std::span(shared).first(256), std::span(shared).last(256)};
    check(client.get_into(alias_keys, targets) == std::vector(2, TransferStatus::ok),
          "overlapping cross-node destinations failed");
    check(std::ranges::equal(std::span(shared).first(128), std::span(values.front()).first(128)) &&
          std::ranges::equal(targets[1], values[other]), "overlapping writes did not follow input order");
    check(kill(first_pid, SIGTERM) == 0, "cannot stop node a");
    std::this_thread::sleep_for(std::chrono::milliseconds(1250));
    auto after = client.get(batch_keys);
    auto fresh_locations = locate(*directory, batch_keys);
    for (std::size_t i = 0; i < n; ++i) {
        if (locations.rows(i).locations(0).node() == "a") {
            check(after[i].status == TransferStatus::miss && fresh_locations.rows(i).state() == ctl::MISS,
                  "dead node remained published");
        } else check(after[i].data == values[i], "healthy node lost data");
    }
    std::cout << "cluster: slots 32:64, capacity placement " << first_count << ":" << n-first_count
              << ", checked " << n << " pages before/after offline; reservation/commit/expiry passed\n";
}

void parallel_put(const std::string& endpoint, std::array<int, 2> ports) {
    auto directory = directory_stub(endpoint);
    for (std::size_t i = 0; i < ports.size(); ++i) {
        ctl::Node node;
        node.set_id("gated-" + std::to_string(i));
        node.set_incarnation(unique_id());
        node.set_address("127.0.0.1");
        node.set_port(ports[i]);
        node.set_page_size(64 + i);
        node.set_slots(1);
        ctl::Ack ack;
        call_rpc(*directory, &ctl::Directory::Stub::Heartbeat, node, ack);
        check(ack.ok(), "cannot register gated node");
    }
    // Sizes 64 and 65 select the two gated sockets. The real node accepts 256.
    std::array<std::byte, 256> page{};
    const std::array writes{PutPage{"left", std::span(page).first(64)}, PutPage{"healthy", page},
                            PutPage{"right", std::span(page).first(65)}};
    ClusterClient client(endpoint);
    const auto rows = client.put(writes);
    const std::array expected{TransferStatus::no_capacity, TransferStatus::ok, TransferStatus::no_capacity};
    check(std::ranges::equal(rows, expected, {}, &PageResult::status), "cross-node errors lost item order");
    auto read = client.get(std::array{std::string("healthy")});
    check(read[0].status == TransferStatus::ok && std::ranges::equal(read[0].data, page),
          "healthy node failed to publish its page");
}

void cold(const std::string& endpoint) {
    ClusterClient client(endpoint);
    auto directory = directory_stub(endpoint);
    const std::array<std::string, 4> keys{"ssd-a", "ssd-b", "ssd-c", "ssd-d"};
    std::array<std::vector<std::byte>, 4> values;
    std::vector<PutPage> writes;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        values[i].assign(512, static_cast<std::byte>(i + 1));
        writes.push_back({keys[i], values[i]});
    }
    const auto stored = client.put(std::span(writes).first(3));
    check(std::ranges::all_of(stored, [](auto& r) { return r.status == TransferStatus::ok; }),
          "three tiered reservations failed");
    check(client.get(std::span(keys).first(1))[0].data == values[0], "cold read/promotion failed");
    check(client.put(std::span(writes).last(1))[0].status == TransferStatus::ok, "cold eviction failed");
    check(locate(*directory, std::span(keys).subspan(1, 1)).rows(0).state() == ctl::MISS,
          "master retained evicted cold key");

    // D stays pinned through the batch. A and C use the two scratch slots.
    const std::array reads{keys[3], keys[0], keys[2], keys[0]};
    auto result = client.get(reads);
    check(result[0].data == values[3] && result[1].data == values[0] && result[2].data == values[2],
          "cold fallback failed");
    check(result[3].status == TransferStatus::no_capacity, "scratch capacity not enforced");
    check(client.get(std::span(keys).first(1))[0].data == values[0], "cold retry failed");
    std::cout << "cold: 1 hot + 2 cold; promotion, eviction notification and bounded reads passed\n";
}

void replicas(const std::string& endpoint, int pid_a, int pid_b) {
    auto directory = directory_stub(endpoint);
    ClusterClient client(endpoint);
    const std::array keys{std::string("hot")};
    const std::vector<std::byte> data(256, std::byte{97});
    const std::array pages{PutPage{keys[0], data}};
    check(client.put(pages)[0].status == TransferStatus::ok, "initial write failed");
    for (int n = 0; n < 4; ++n) check(client.exists(keys)[0].status == TransferStatus::ok, "exists missed");
    for (int n = 0; n < 2; ++n) check(client.get(keys)[0].data == data, "initial reads failed");
    std::this_thread::sleep_for(std::chrono::milliseconds(260));
    check(locate(*directory, keys).rows(0).locations_size() == 1, "copied before threshold");
    check(client.get(keys)[0].data == data, "threshold read failed");
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (locate(*directory, keys).rows(0).locations_size() == 1) {
        check(std::chrono::steady_clock::now() < until, "no committed hot copy");
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    std::array<int,2> selections{};
    for (int n = 0; n < 8; ++n) {
        auto row = locate(*directory, keys).rows(0);
        check(row.locations_size() == 2 && row.locations(0).node() != row.locations(1).node(), "not on distinct nodes");
        ++selections[row.locations(0).node() == "a" ? 0 : 1];
        check(client.get(keys)[0].data == data, "rotated read differs");
    }
    check(selections[0] == 4 && selections[1] == 4, "unbalanced read selection");
    const bool a_first = locate(*directory, keys).rows(0).locations(0).node() == "a";
    check(kill(a_first ? pid_a : pid_b, SIGKILL) == 0, "cannot stop first replica");
    std::this_thread::sleep_for(std::chrono::milliseconds(35));
    check(locate(*directory, keys).rows(0).locations_size() == 2, "dead node already expired before fallback test");
    std::vector<std::byte> target(data.size());
    const std::array destinations{std::span(target)};
    check(client.get_into(keys, destinations).front() == TransferStatus::ok && target == data,
          "same-call fallback did not fill original destination");
    std::this_thread::sleep_for(std::chrono::milliseconds(1250));
    check(locate(*directory, keys).rows(0).locations_size() == 1, "lost survivor on expiry");
    check(client.get(keys)[0].data == data, "survivor unreadable");
    check(kill(a_first ? pid_b : pid_a, SIGKILL) == 0, "cannot stop last replica");
    std::this_thread::sleep_for(std::chrono::milliseconds(1250));
    check(locate(*directory, keys).rows(0).state() == ctl::MISS, "stale metadata after last replica");
    std::cout << "hot replicas: threshold=3; GET first choice 4:4; fallback before lease expiry; "
                 "one surviving copy then last-copy miss\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[2]) == "cold") cold(argv[1]);
        else if (argc == 5 && std::string_view(argv[2]) == "parallel")
            parallel_put(argv[1], {std::stoi(argv[3]), std::stoi(argv[4])});
        else if (argc == 3) run(argv[1], std::stoi(argv[2]));
        else if (argc == 4) replicas(argv[1], std::stoi(argv[2]), std::stoi(argv[3]));
        else return 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
