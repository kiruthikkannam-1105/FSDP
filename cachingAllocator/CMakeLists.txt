cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(caching_allocator)
find_package(CUDA REQUIRED)


add_executable(
    cachingAllocator
    cachingAllocator.cpp
    test.cpp
)

target_link_libraries(cachingAllocator -lcudart)
set_property(TARGET cachingAllocator PROPERTY CXX_STANDARD 17)
