cmake_minimum_required(VERSION 3.16)
project(KVFabric LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)

add_library(kvfabric_storage STATIC
    src/memory/block_pool.cpp
    src/storage/cache_manager.cpp
)
target_compile_features(kvfabric_storage PUBLIC cxx_std_20)
target_include_directories(kvfabric_storage PUBLIC include)
target_link_libraries(kvfabric_storage PUBLIC Threads::Threads)

include(CTest)
if(BUILD_TESTING)
    add_executable(storage_test tests/storage_test.cpp)
    target_link_libraries(storage_test PRIVATE kvfabric_storage)
    add_test(NAME storage COMMAND storage_test)
endif()
