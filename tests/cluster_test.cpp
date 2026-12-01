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
                   const std::string& writer = {}) {
    ctl::Query request;
    request.set_writer(writer);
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
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) return 2;
        run(argv[1], std::stoi(argv[2]));
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
