cmake_minimum_required(VERSION 3.16)
project(KVFabric LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(Threads REQUIRED)
find_package(Boost CONFIG REQUIRED)

add_library(kvfabric_storage STATIC
    src/memory/block_pool.cpp
    src/storage/cache_manager.cpp
    src/storage/cold_store.cpp
)
target_compile_features(kvfabric_storage PUBLIC cxx_std_20)
target_include_directories(kvfabric_storage PUBLIC include)
target_link_libraries(kvfabric_storage PUBLIC Threads::Threads)

add_library(kvfabric_transport STATIC src/transport/protocol.cpp src/transport/transfer_engine.cpp
    src/transport/shared_buffer_pool.cpp src/client/tcp_client.cpp)
target_compile_features(kvfabric_transport PUBLIC cxx_std_20)
target_include_directories(kvfabric_transport PUBLIC include PRIVATE src/transport)
target_link_libraries(kvfabric_transport PUBLIC Boost::headers Threads::Threads)

add_executable(kvfabric_server src/server/storage_server.cpp)
target_include_directories(kvfabric_server PRIVATE src/transport)
target_link_libraries(kvfabric_server PRIVATE kvfabric_storage kvfabric_transport)

add_executable(kvfabric_client src/client/main.cpp)
target_include_directories(kvfabric_client PRIVATE src/transport)
target_link_libraries(kvfabric_client PRIVATE kvfabric_transport)

include(CTest)
if(BUILD_TESTING)
    add_executable(storage_test tests/storage_test.cpp)
    target_link_libraries(storage_test PRIVATE kvfabric_storage)
    add_test(NAME storage COMMAND storage_test)

    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_executable(transport_test tests/transport_test.cpp)
    target_include_directories(transport_test PRIVATE src/transport)
    target_link_libraries(transport_test PRIVATE kvfabric_transport)
    add_test(NAME transport COMMAND Python3::Interpreter
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_transport_test.py
        $<TARGET_FILE:kvfabric_server> $<TARGET_FILE:transport_test>)
    set_tests_properties(transport PROPERTIES TIMEOUT 40)
endif()

find_package(Protobuf REQUIRED)
find_package(gRPC CONFIG REQUIRED)
set(control_proto ${CMAKE_CURRENT_SOURCE_DIR}/proto/directory.proto)
set(control_generated ${CMAKE_CURRENT_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${control_generated})
add_custom_command(
    OUTPUT ${control_generated}/directory.pb.cc ${control_generated}/directory.pb.h
           ${control_generated}/directory.grpc.pb.cc ${control_generated}/directory.grpc.pb.h
    COMMAND protobuf::protoc --proto_path=${CMAKE_CURRENT_SOURCE_DIR}/proto
            --cpp_out=${control_generated} --grpc_out=${control_generated}
            --plugin=protoc-gen-grpc=$<TARGET_FILE:gRPC::grpc_cpp_plugin> ${control_proto}
    DEPENDS ${control_proto} protobuf::protoc gRPC::grpc_cpp_plugin)
add_library(kvfabric_control STATIC ${control_generated}/directory.pb.cc ${control_generated}/directory.grpc.pb.cc)
target_compile_features(kvfabric_control PUBLIC cxx_std_20)
target_include_directories(kvfabric_control PUBLIC ${control_generated} src/master)
target_link_libraries(kvfabric_control PUBLIC gRPC::grpc++ protobuf::libprotobuf Boost::headers)
add_executable(kvfabric_master src/master/master.cpp)
target_link_libraries(kvfabric_master PRIVATE kvfabric_control)
target_sources(kvfabric_server PRIVATE src/server/node_control.cpp)
target_link_libraries(kvfabric_server PRIVATE kvfabric_control)
add_library(kvfabric_cluster STATIC src/client/cluster_client.cpp)
target_include_directories(kvfabric_cluster PUBLIC include PRIVATE src/transport)
target_link_libraries(kvfabric_cluster PUBLIC kvfabric_transport PRIVATE kvfabric_control)
if(BUILD_TESTING)
    add_executable(cluster_test tests/cluster_test.cpp)
    target_link_libraries(cluster_test PRIVATE kvfabric_cluster kvfabric_control)
    add_test(NAME cluster COMMAND Python3::Interpreter
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_transport_test.py --cluster
        $<TARGET_FILE:kvfabric_master> $<TARGET_FILE:kvfabric_server> $<TARGET_FILE:cluster_test>)
    set_tests_properties(cluster PROPERTIES TIMEOUT 45)
endif()

option(KVFABRIC_BUILD_PYTHON "Build the Python host-buffer client" OFF)
if(KVFABRIC_BUILD_PYTHON)
    add_subdirectory(python)
endif()

add_executable(kvfabric_bench EXCLUDE_FROM_ALL benchmarks/transfer_bench.cpp)
target_link_libraries(kvfabric_bench PRIVATE kvfabric_cluster)
