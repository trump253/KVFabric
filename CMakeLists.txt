cmake_minimum_required(VERSION 3.16)
project(KVFabric LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)
find_package(Boost CONFIG REQUIRED)

add_library(kvfabric_storage STATIC
    src/memory/block_pool.cpp
    src/storage/cache_manager.cpp
)
target_compile_features(kvfabric_storage PUBLIC cxx_std_20)
target_include_directories(kvfabric_storage PUBLIC include)
target_link_libraries(kvfabric_storage PUBLIC Threads::Threads)

add_library(kvfabric_transport STATIC src/transport/protocol.cpp src/client/tcp_client.cpp)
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
