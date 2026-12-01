#include "kvcache/tcp_client.h"
#include "protocol.h"

#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

using namespace kvcache;

std::uint16_t parse_port(std::string_view text) {
    std::uint16_t port = 0;
    auto end = text.data() + text.size();
    auto [parsed, err] = std::from_chars(text.data(), end, port);
    if (err != std::errc{} || parsed != end || port == 0) {
        throw std::invalid_argument("port must be between 1 and 65535");
    }
    return port;
}

std::vector<std::byte> read_file(const char* path, std::size_t limit) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    auto size = input.tellg();
    if (size < 0) {
        throw std::runtime_error(std::string("cannot read input file: ") + path);
    }
    if (static_cast<std::uintmax_t>(size) > limit) {
        throw std::length_error("input files exceed the batch byte limit");
    }
    std::vector<std::byte> data(static_cast<std::size_t>(size));
    input.seekg(0);
    if (!data.empty()) {
        input.read(reinterpret_cast<char*>(data.data()), size);
    }
    if (!input) {
        throw std::runtime_error(std::string("failed reading input file: ") + path);
    }
    return data;
}

void write_file(const char* path, const std::vector<std::byte>& data) {
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(data.data()),
                 static_cast<std::streamsize>(data.size()));
    output.close();
    if (!output) {
        throw std::runtime_error(std::string("failed writing output file: ") + path);
    }
}

int run(int argc, char** argv) {
    if (argc < 5) {
        throw std::invalid_argument("usage: kvfabric_client ADDRESS PORT "
                                    "put|get KEY FILE [KEY FILE ...] | exists KEY [KEY ...]");
    }
    const std::string_view op(argv[3]);
    bool pairs = op == "put" || op == "get";
    if (!pairs && op != "exists") {
        throw std::invalid_argument("expected put, get, or exists");
    }
    if (pairs && (argc - 4) % 2 != 0) {
        throw std::invalid_argument("each key needs a file path");
    }
    const int stride = pairs ? 2 : 1;
    const auto count = static_cast<std::size_t>((argc - 4) / stride);
    if (count > wire::max_items) {
        throw std::length_error("too many items in TCP batch");
    }
    TcpClient client(argv[1], parse_port(argv[2]));
    std::vector<std::string> keys;
    for (int i = 4; i < argc; i += stride) {
        keys.emplace_back(argv[i]);
    }
    std::vector<PageResult> results;
    if (op == "put") {
        std::vector<std::vector<std::byte>> files;
        std::vector<PutPage> pages;
        std::size_t remaining = wire::max_body;
        for (std::size_t i = 0; i < count; ++i) {
            auto meta = sizeof(wire::ItemPrefix) + keys[i].size();
            if (keys[i].empty() || keys[i].size() > wire::max_key || meta > remaining) {
                throw std::invalid_argument("key length or batch size outside TCP protocol limits");
            }
            remaining -= meta;
            files.push_back(read_file(argv[5 + 2 * i], remaining));
            remaining -= files.back().size();
            pages.push_back({keys[i], files.back()});
        }
        results = client.put(pages);
    } else if (op == "get") {
        results = client.get(keys);
    } else {
        results = client.exists(keys);
    }
    int exit_code = 0;
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& item = results[i];
        std::cout << keys[i] << ' ' << status_name(item.status) << '\n';
        if (op == "get" && item.status == TransferStatus::ok) {
            write_file(argv[5 + 2 * i], item.data);
        }
        if (item.status != TransferStatus::ok && item.status != TransferStatus::already_present) {
            exit_code = 2;
        }
    }
    return exit_code;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "kvfabric_client: " << e.what() << '\n';
        return 1;
    }
}
