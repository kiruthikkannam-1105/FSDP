#include "cachingAllocator.hpp"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <random>
#include <chrono>

size_t getCudaUsedMB() {
    size_t freeMem, totalMem;
    cudaMemGetInfo(&freeMem, &totalMem);
    return (totalMem - freeMem) / (1024 * 1024);
}

int main() {
    const size_t numBlocks = 1000;
    const size_t maxBlockSize = 10 * 1024 * 1024; // up to 10 MB

    std::vector<void*> rawPointers;
    rawPointers.reserve(numBlocks);

    std::mt19937 rng(1234);
    std::uniform_int_distribution<size_t> dist(1 * 1024 * 1024, maxBlockSize);

    std::cout << "=== RAW cudaMalloc allocation ===\n";
    for (size_t i = 0; i < numBlocks; ++i) {
        size_t size = dist(rng);
        void* ptr = nullptr;
        cudaMalloc(&ptr, size);
        rawPointers.push_back(ptr);
    }

    std::cout << "[Raw cudaMalloc] Memory used (fragmented): " << getCudaUsedMB() << " MB\n";

    // Free every other block to simulate fragmentation
    for (size_t i = 0; i < rawPointers.size(); i += 2) {
        cudaFree(rawPointers[i]);
        rawPointers[i] = nullptr;
    }

    std::cout << "[Raw cudaMalloc] Memory used after partial free: " << getCudaUsedMB() << " MB\n";

    for (void* ptr : rawPointers) {
        if (ptr) cudaFree(ptr);
    }

    std::cout << "\n=== Using CachingAllocator ===\n";
    CachingAllocator ca;

    std::vector<Block*> blocks;
    blocks.reserve(numBlocks);

    for (size_t i = 0; i < numBlocks; ++i) {
        size_t size = dist(rng);
        Block* b = ca.allocateMemory(size, 0);
        blocks.push_back(b);
    }

    std::cout << "[CachingAllocator] Memory used (after first allocation): " << getCudaUsedMB() << " MB\n";

    // Free every other block to simulate fragmentation
    for (size_t i = 0; i < blocks.size(); i += 2) {
        ca.freeMemory(blocks[i]);
    }

    std::cout << "[CachingAllocator] Memory used (after partial free): " << getCudaUsedMB() << " MB\n";

    // Allocate again to reuse cached blocks
    for (size_t i = 0; i < blocks.size(); i += 2) {
        Block* b = ca.allocateMemory(dist(rng), 0);
        blocks[i] = b;
    }

    std::cout << "[CachingAllocator] Memory used (after reuse): " << getCudaUsedMB() << " MB\n";

    ca.printStats();

    // Free all at the end
    for (Block* b : blocks) {
        ca.freeMemory(b);
    }

    ca.emptyCache(Device::CUDA);

    std::cout << "[CachingAllocator] Memory used after emptyCache: " << getCudaUsedMB() << " MB\n";

    return 0;
}
