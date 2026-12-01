#include "kvcache/cluster_client.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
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
    const auto pages = client.get(keys);
    std::vector<bool> hits(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        auto dst = buffers[i];
        if (pages.at(i).status == TransferStatus::ok && pages[i].data.size() == dst.size()) {
            std::memcpy(dst.data(), pages[i].data.data(), dst.size());
            hits[i] = true;
        }
    }
    return hits;
}

std::vector<bool> exists_many(ClusterClient& client, const std::vector<std::string>& keys) {
    py::gil_scoped_release release;
    std::vector<bool> hits;
    for (auto& item : client.exists(keys)) hits.push_back(item.status == TransferStatus::ok);
    return hits;
}

}  // namespace

PYBIND11_MODULE(kvfabric_native, m) {
    py::class_<ClusterClient>(m, "ClusterClient")
        .def(py::init<std::string>(), py::arg("master_endpoint"))
        .def("put_many", &put_many, py::arg("keys"), py::arg("pages"))
        .def("get_into", &get_into, py::arg("keys"), py::arg("buffers"))
        .def("exists_many", &exists_many, py::arg("keys"));
}
