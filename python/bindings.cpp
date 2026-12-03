#include "kvcache/cluster_client.h"
#include "transfer_engine.h"
#include "shared_buffer_pool.h"

#include <fcntl.h>
#include <unistd.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <span>
#include <vector>

namespace py = pybind11;
using namespace kvcache;

namespace {

// Exporting pins both the owner and its address (e.g. resizable bytearray).
// Destroy after gil_scoped_release goes out of scope, including on exceptions.
class Buffers {
public:
    explicit Buffers(size_t size) : views_(size) {}
    Buffers(const Buffers&) = delete;
    Buffers& operator=(const Buffers&) = delete;
    ~Buffers() {
        for (auto& view : views_) {
            if (view.obj) PyBuffer_Release(&view);
        }
    }

    void acquire(const py::sequence& objects, bool writable) {
        if (objects.size() != views_.size()) throw py::value_error("keys and buffers differ in count");
        const int flags = PyBUF_C_CONTIGUOUS | (writable ? PyBUF_WRITABLE : 0);
        for (size_t i = 0; i < views_.size(); ++i) {
            if (PyObject_GetBuffer(objects[i].ptr(), &views_[i], flags) < 0)
                throw py::error_already_set();
            if (views_[i].len <= 0) throw py::value_error("page buffer must be nonempty");
        }
    }

    std::span<std::byte> operator[](size_t i) const {
        const auto& view = views_[i];
        return {static_cast<std::byte*>(view.buf), static_cast<size_t>(view.len)};
    }

private:
    std::vector<Py_buffer> views_;
};

std::vector<bool> put_many(ClusterClient& client, const std::vector<std::string>& keys,
                           const py::sequence& objects) {
    Buffers buffers(keys.size());
    buffers.acquire(objects, false);
    py::gil_scoped_release release;
    std::vector<PutPage> pages;
    pages.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) pages.push_back({keys[i], buffers[i]});
    std::vector<bool> written;
    for (auto& item : client.put(pages)) {
        written.push_back(item.status == TransferStatus::ok || item.status == TransferStatus::already_present);
    }
    return written;
}

std::vector<bool> get_into(ClusterClient& client, const std::vector<std::string>& keys,
                           const py::sequence& targets) {
    Buffers buffers(keys.size());
    buffers.acquire(targets, true);
    py::gil_scoped_release release;
    std::vector<std::span<std::byte>> destinations;
    destinations.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) destinations.push_back(buffers[i]);
    std::vector<bool> hits;
    for (auto status : client.get_into(keys, destinations)) hits.push_back(status == TransferStatus::ok);
    return hits;
}

std::vector<bool> exists_many(ClusterClient& client, const std::vector<std::string>& keys) {
    py::gil_scoped_release release;
    std::vector<bool> hits;
    for (auto& item : client.exists(keys)) hits.push_back(item.status == TransferStatus::ok);
    return hits;
}

// Storage exchanges use this same stream backend with KVF1 framing. The PD
// workers frame and validate a complete tensor batch with their own manifest.
void transfer_buffers(const py::sequence& objects, bool write, int fd,
                      py::object region, int timeout_ms) {
    namespace asio = boost::asio;
    if ((fd >= 0) == !region.is_none() || timeout_ms <= 0)
        throw py::value_error("specify one connected socket or mapped region and a positive timeout");
    const auto count = objects.size();
    Buffers pages(count), mapping(1);
    pages.acquire(objects, !write);
    if (!region.is_none()) mapping.acquire(py::make_tuple(region), write);
    py::gil_scoped_release release;
    asio::io_context io;
    std::optional<boost::beast::tcp_stream> stream;
    std::optional<TransferEngine> engine;
    if (fd >= 0) {
        stream.emplace(io);
        const int copy = fcntl(fd, F_DUPFD_CLOEXEC, 0);
        if (copy < 0) throw std::system_error(errno, std::generic_category(), "duplicate TCP socket");
        boost::system::error_code ec;
        stream->socket().assign(asio::ip::tcp::v4(), copy, ec);
        if (ec) {
            close(copy);
            throw boost::system::system_error(ec);
        }
        stream->expires_after(std::chrono::milliseconds(timeout_ms));
        engine.emplace(*stream);
    } else {
        engine.emplace(mapping[0]);
    }
    if (write) {
        std::vector<asio::const_buffer> buffers;
        for (size_t i = 0; i < count; ++i) buffers.emplace_back(pages[i].data(), pages[i].size());
        auto done = asio::co_spawn(io, engine->send(buffers), asio::bind_executor(io.get_executor(), asio::use_future));
        io.run();
        done.get();
    } else {
        std::vector<asio::mutable_buffer> buffers;
        for (size_t i = 0; i < count; ++i) buffers.emplace_back(pages[i].data(), pages[i].size());
        auto done = asio::co_spawn(io, engine->receive(buffers), asio::bind_executor(io.get_executor(), asio::use_future));
        io.run();
        done.get();
    }
}

}  // namespace

PYBIND11_MODULE(kvfabric_native, m) {
    py::class_<SharedBufferPool>(m, "SharedBufferPool", py::buffer_protocol())
        .def_static("create", &SharedBufferPool::create, py::arg("slots"), py::arg("slot_bytes"))
        .def_static("open", &SharedBufferPool::open, py::arg("name"), py::arg("slots"), py::arg("slot_bytes"), py::arg("producer") = false)
        .def_property_readonly("name", &SharedBufferPool::name)
        .def_property_readonly("stride", &SharedBufferPool::stride)
        .def("acquire", &SharedBufferPool::acquire)
        .def("publish", &SharedBufferPool::publish)
        .def("begin_read", &SharedBufferPool::begin_read)
        .def("release", &SharedBufferPool::release)
        .def("cancel", &SharedBufferPool::cancel)
        .def("unlink", &SharedBufferPool::unlink)
        .def_buffer([](SharedBufferPool& pool) {
            auto view = pool.data();
            return py::buffer_info(view.data(), 1, "B", 1, {view.size()}, {1});
        });
    m.def("transfer_buffers", &transfer_buffers, py::arg("buffers"), py::kw_only(),
          py::arg("write"), py::arg("socket_fd") = -1, py::arg("region") = py::none(),
          py::arg("timeout_ms") = 30000);
    py::class_<ClusterClient>(m, "ClusterClient")
        .def(py::init<std::string, std::size_t>(), py::arg("master_endpoint"), py::arg("connections_per_node") = 1)
        .def("put_many", &put_many, py::arg("keys"), py::arg("pages"))
        .def("get_into", &get_into, py::arg("keys"), py::arg("buffers"))
        .def("exists_many", &exists_many, py::arg("keys"));
}
