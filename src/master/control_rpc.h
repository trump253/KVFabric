#pragma once

#include "directory.grpc.pb.h"
#include <grpcpp/create_channel.h>
#include <boost/uuid/random_generator.hpp>
#include <boost/uuid/uuid_io.hpp>
#include <chrono>
#include <stdexcept>

namespace kvcache {
namespace ctl = kvfabric::control;

inline std::string unique_id() {
    thread_local boost::uuids::random_generator generator;
    return boost::uuids::to_string(generator());
}

inline std::unique_ptr<ctl::Directory::Stub> directory_stub(const std::string& endpoint) {
    return ctl::Directory::NewStub(grpc::CreateChannel(endpoint, grpc::InsecureChannelCredentials()));
}

template<class Request, class Response>
void call_rpc(ctl::Directory::Stub& stub,
              grpc::Status (ctl::Directory::Stub::*method)(grpc::ClientContext*, const Request&, Response*),
              const Request& request, Response& response) {
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(2));
    const auto status = (stub.*method)(&context, request, &response);
    if (!status.ok()) throw std::runtime_error("directory RPC: " + status.error_message());
}
}  // namespace kvcache
