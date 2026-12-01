#include "kvcache/tcp_client.h"

#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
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
}  // namespace

int main(int argc, char** argv) {
    try {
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
