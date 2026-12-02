#include "kvcache/cluster_client.h"

#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace kvcache;
using Clock = std::chrono::steady_clock;

namespace {
size_t number(std::string_view s, size_t min, size_t max) {
    size_t n;
    auto [end, ec] = std::from_chars(s.begin(), s.end(), n);
    if (ec != std::errc() || end != s.end() || n < min || n > max)
        throw std::invalid_argument("number out of range");
    return n;
}

double cpu_seconds() {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage)) throw std::runtime_error("getrusage failed");
    return usage.ru_utime.tv_sec + usage.ru_stime.tv_sec +
        1e-6 * (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec);
}

// Both revisions fill the same preallocated destinations, as required by HiCache.
template<class Client>
void read_pages(Client& client, std::span<const std::string> keys,
                std::span<std::span<std::byte>> destinations) {
    if constexpr (requires { client.get_into(keys, destinations); }) {
        for (auto status : client.get_into(keys, destinations))
            if (status != TransferStatus::ok) throw std::runtime_error("GET miss");
    } else {
        const auto pages = client.get(keys);
        for (size_t i = 0; i < keys.size(); ++i) {
            if (pages[i].status != TransferStatus::ok || pages[i].data.size() != destinations[i].size())
                throw std::runtime_error("GET miss or length mismatch");
            std::memcpy(destinations[i].data(), pages[i].data.data(), pages[i].data.size());
        }
    }
}
// A reader follows the last immutable batch published by its own producer.
struct WorkingSet {
    WorkingSet(size_t id, size_t bytes, size_t count, const std::string& run)
        : prefix(run + "/" + std::to_string(id) + "/"), source(bytes * count), target(source.size()),
          keys(count) {
        for (size_t i = 0; i < count; ++i) {
            auto page = std::span(source).subspan(i * bytes, bytes);
            for (size_t j = 0; j < bytes; ++j) page[j] = std::byte((j + 31*i + 17*id) % 251);
            writes.push_back({{}, page});
            destinations.push_back(std::span(target).subspan(i * bytes, bytes));
        }
    }

    template<class Client>
    void put(Client& client, size_t generation, size_t shards = 1, size_t active_shards = 1,
             size_t first_page = 0) {
        for (size_t i = 0; i < keys.size(); ++i) {
            keys[i] = prefix + std::to_string(generation) + "/" + std::to_string(i);
            if (shards > 1) {
                // Select the direct-TCP server's shard while filling the read-only working set.
                const auto base = keys[i] + "/";
                const auto target_shard = (first_page + i) % active_shards;
                size_t suffix = 10000;
                do {
                    keys[i] = base + std::to_string(suffix++);
                } while (std::hash<std::string>{}(keys[i]) % shards != target_shard);
            }
            writes[i].key = keys[i];
            // Distinguish stale generations without filling the whole page in the timed loop.
            source[i * writes[i].data.size()] = std::byte(generation % 251);
        }
        for (const auto& page : client.put(writes))
            if (page.status != TransferStatus::ok) throw std::runtime_error("fresh PUT failed");
    }

    template<class Client>
    void verify(Client& client) {
        read_pages(client, keys, destinations);
        if (target != source) throw std::runtime_error("readback differs from submitted batch");
    }

    std::string prefix;
    std::vector<std::byte> source, target;
    std::vector<std::string> keys;
    std::vector<PutPage> writes;
    std::vector<std::span<std::byte>> destinations;
    std::vector<double> gets_us, puts_us;
};

double percentile(const std::vector<double>& sorted, double q) {
    return sorted.empty() ? 0 : sorted[static_cast<size_t>(std::ceil(q * sorted.size())) - 1];
}

template<class ClientFor>
void measure(ClientFor client_for, size_t bytes, size_t batch, size_t iterations,
             size_t clients, size_t write_percent, size_t shards = 1, size_t active_shards = 1) {
    const auto run = std::to_string(Clock::now().time_since_epoch().count());
    std::vector<WorkingSet> sets;
    sets.reserve(clients);
    for (size_t i = 0; i < clients; ++i) {
        auto& set = sets.emplace_back(i, bytes, batch, run);
        set.put(client_for(i), 0, shards, active_shards, i * batch);
        set.verify(client_for(i));
    }
    // Declared after the futures so destruction wakes waiting threads if launching fails.
    std::vector<std::future<void>> workers;
    workers.reserve(clients);
    std::promise<void> start;
    auto gate = start.get_future().share();
    for (size_t i = 0; i < clients; ++i) {
        workers.emplace_back(std::async(std::launch::async, [&, i, gate] {
            gate.get();
            auto& client = client_for(i);
            auto& set = sets[i];
            size_t credit = i * 100 / clients;
            for (size_t turn = 1; turn <= iterations; ++turn) {
                credit += write_percent;
                const bool write = credit >= 100;
                const auto begin = Clock::now();
                if (write) {
                    credit -= 100;
                    set.put(client, turn);
                } else read_pages(client, set.keys, set.destinations);
                auto& samples = write ? set.puts_us : set.gets_us;
                samples.push_back(std::chrono::duration<double, std::micro>(Clock::now() - begin).count());
            }
        }));
    }
    rusage before{}, after{};
    getrusage(RUSAGE_SELF, &before);
    const auto begin = Clock::now();
    start.set_value();
    for (auto& worker : workers) worker.get();
    const double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    getrusage(RUSAGE_SELF, &after);
    std::vector<double> reads, writes;
    for (size_t i = 0; i < clients; ++i) {
        auto& set = sets[i];
        set.verify(client_for(i));
        reads.insert(reads.end(), set.gets_us.begin(), set.gets_us.end());
        writes.insert(writes.end(), set.puts_us.begin(), set.puts_us.end());
    }
    std::ranges::sort(reads);
    std::ranges::sort(writes);
    const double gib = static_cast<double>(reads.size() + writes.size()) * bytes * batch / (1ULL << 30);
    auto ms = [](timeval a, timeval b) { return 1000. * (b.tv_sec-a.tv_sec) + .001 * (b.tv_usec-a.tv_usec); };
    std::cout << "bytes,batch,clients,write_pct,get_batches,put_batches,seconds,payload_GiB_s,"
                 "get_p50_us,get_p99_us,put_p50_us,put_p99_us,user_ms_GiB,sys_ms_GiB\n"
              << bytes << ',' << batch << ',' << clients << ',' << write_percent << ','
              << reads.size() << ',' << writes.size() << ',' << std::fixed << std::setprecision(3)
              << seconds << ',' << gib/seconds << ',' << percentile(reads,.5) << ',' << percentile(reads,.99)
              << ',' << percentile(writes,.5) << ',' << percentile(writes,.99)
              << ',' << ms(before.ru_utime,after.ru_utime)/gib << ',' << ms(before.ru_stime,after.ru_stime)/gib << '\n';
}

void endpoint_benchmark(int argc, char** argv) {
    const bool cluster = std::string_view(argv[1]) == "--master";
    if (argc != 8 && argc != (cluster ? 9 : 10)) throw std::invalid_argument(
        "usage: kvfabric_bench --master|--tcp IP:PORT PAGE_BYTES BATCH ITERATIONS_PER_CLIENT CLIENTS WRITE_PERCENT "
        "[CONNECTIONS_PER_NODE (master) | SERVER_SHARDS ACTIVE_SHARDS (read-only TCP)]");
    const std::string endpoint = argv[2];
    const auto bytes = number(argv[3], 1, 16*1024*1024-1024);
    const auto batch = number(argv[4], 1, 64);
    const auto iterations = number(argv[5], 1, 10000000);
    const auto clients = number(argv[6], 1, 64);
    const auto write_pct = number(argv[7], 0, 100);
    if (cluster) {
        ClusterClient client(endpoint, argc == 9 ? number(argv[8], 1, 16) : 1);
        measure([&](size_t) -> ClusterClient& { return client; }, bytes,batch,iterations,clients,write_pct);
    } else {
        const auto shards = argc == 10 ? number(argv[8], 1, 64) : 1;
        const auto active_shards = argc == 10 ? number(argv[9], 1, shards) : 1;
        if (argc == 10 && write_pct) throw std::invalid_argument("shard selection requires a pure GET workload");
        const auto colon = endpoint.rfind(':');
        if (colon == std::string::npos) throw std::invalid_argument("expected IP:PORT");
        if ((bytes+128)*batch > 16*1024*1024) throw std::invalid_argument("TCP batch exceeds frame limit");
        auto port = number(endpoint.substr(colon+1),1,65535);
        std::vector<std::unique_ptr<TcpClient>> connections;
        for (size_t i = 0; i < clients; ++i)
            connections.emplace_back(std::make_unique<TcpClient>(endpoint.substr(0,colon),port));
        measure([&](size_t i) -> TcpClient& { return *connections[i]; }, bytes, batch, iterations,
                clients, write_pct, shards, active_shards);
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && (std::string_view(argv[1]) == "--master" || std::string_view(argv[1]) == "--tcp")) {
            endpoint_benchmark(argc, argv);
            return 0;
        }
        if (argc != 6 && argc != 7) throw std::invalid_argument(
            "usage: kvfabric_bench PORT PAGE_BYTES BATCH ITERATIONS WRITE_EVERY [BACKGROUND_PUTS_PER_SECOND]");
        const auto port = number(argv[1], 1, 65535);
        const auto bytes = number(argv[2], 1, 16 * 1024 * 1024 - 1024);
        const auto batch = number(argv[3], 1, 64);
        const auto iterations = number(argv[4], 1, 10000000);
        const auto write_every = number(argv[5], 0, iterations);
        const auto rate = argc == 7 ? number(argv[6], 0, 1000) : 0;
        if ((bytes + 8) * batch > 16 * 1024 * 1024) throw std::invalid_argument("GET exceeds frame limit");
        TcpClient client("127.0.0.1", port);
        constexpr size_t working_set = 64;
        std::vector<std::string> keys;
        std::vector<std::byte> seed(bytes);
        const auto prefix = std::to_string(getpid()) + "/";
        auto store = [&](const std::string& key) {
            PutPage page{key, seed};
            const auto status = client.put(std::span(&page, 1)).front().status;
            if (status != TransferStatus::ok) throw std::runtime_error("PUT failed");
        };
        for (size_t i = 0; i < working_set; ++i) {
            keys.push_back(prefix + std::to_string(i));
            std::fill(seed.begin(), seed.end(), static_cast<std::byte>(i));
            store(keys.back());
        }
        std::vector<std::byte> host(bytes * batch);
        std::vector<std::span<std::byte>> dst;
        for (size_t i = 0; i < batch; ++i) dst.emplace_back(host.data() + bytes * i, bytes);
        std::vector<std::string> query(batch);
        auto read = [&](size_t turn) {
            for (size_t i = 0; i < batch; ++i) query[i] = keys[(turn * batch + i) % keys.size()];
            read_pages(client, query, dst);
        };
        for (size_t i = 0; i < working_set; ++i) {
            read(i);
            for (size_t j = 0; j < batch; ++j) {
                auto expected = static_cast<std::byte>((i * batch + j) % working_set);
                if (!std::ranges::all_of(dst[j], [expected](auto v) { return v == expected; }))
                    throw std::runtime_error("incorrect bytes in warmup");
            }
        }
        std::vector<double> us;
        us.reserve(iterations);
        const auto cpu0 = cpu_seconds();
        const auto start = Clock::now();
        size_t background_writes = 0;
        std::exception_ptr write_error;
        std::jthread writer;
        if (rate) {
            writer = std::jthread([&](std::stop_token stop) {
                try {
                    TcpClient background("127.0.0.1", port);
                    const auto period = std::chrono::microseconds(1000000 / rate);
                    auto next = start;
                    while (!stop.stop_requested()) {
                        PutPage page{prefix + "bg/" + std::to_string(background_writes), seed};
                        if (background.put(std::span(&page, 1)).front().status != TransferStatus::ok)
                            throw std::runtime_error("background PUT failed");
                        ++background_writes;
                        next = std::max(next + period, Clock::now());
                        std::this_thread::sleep_until(next);
                    }
                } catch (...) { write_error = std::current_exception(); }
            });
        }
        for (size_t i = 0; i < iterations; ++i) {
            const auto t = Clock::now();
            read(i);
            us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t).count());
            if (write_every && (i + 1) % write_every == 0) store(prefix + "w/" + std::to_string(i));
        }
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        const double cpu = cpu_seconds() - cpu0;
        if (writer.joinable()) {
            writer.request_stop();
            writer.join();
            if (write_error) std::rethrow_exception(write_error);
        }
        const double gib = static_cast<double>(bytes) * batch * iterations / (1ULL << 30);
        std::sort(us.begin(), us.end());
        auto pct = [&](double q) { return us.at(static_cast<size_t>(std::ceil(q * us.size())) - 1); };
        std::cout << "bytes,batch,iterations,write_every,read_GiB_s,p50_us,p99_us,client_cpu_ms_GiB,bg_put_s\n"
                  << bytes << ',' << batch << ',' << iterations << ',' << write_every << ','
                  << std::fixed << std::setprecision(3) << gib / seconds << ',' << pct(.50) << ','
                  << pct(.99) << ',' << cpu * 1000 / gib << ',' << background_writes / seconds << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
