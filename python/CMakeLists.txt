find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(kvfabric_native bindings.cpp)
target_link_libraries(kvfabric_native PRIVATE kvfabric_cluster)
