#include "cachingAllocator.hpp"
#include <cuda_runtime.h>
#include <iostream>
#include "/home/blu-bridge015/Desktop/parallelism/Tensor-Implementations/include/TensorLib.h"

int main() {
    // -----------------------------
    // Initialize caching allocator
    // -----------------------------
    CachingAllocator ca;

    // -----------------------------
    // Create CUDA streams
    // -----------------------------
    cudaStream_t stream1, stream2;
    cudaStreamCreate(&stream1);
    cudaStreamCreate(&stream2);

    std::cout << "=== Before Any Allocation ===" << std::endl;
    ca.printStats();
    // Expected:
    // Total allocated: 0, Total free: 0, Streams cached: 0

    // -----------------------------
    // Tensor allocation
    // -----------------------------
    OwnTensor::Shape shape;
    shape.dims = {4, 4}; // 4x4 tensor

    std::cout << "\n--- Allocate tensor1 (requires_grad, caching on stream1) ---" << std::endl;
    OwnTensor::Tensor tensor1(shape, OwnTensor::Dtype::Float32,
                              OwnTensor::DeviceIndex(OwnTensor::Device::CUDA),
                              true, true, stream1, &ca);
    ca.printStats();
    // Expected: Total allocated ~1024, Streams cached: 1

    std::cout << "\n--- Allocate tensor2 (no grad, caching on stream2) ---" << std::endl;
    OwnTensor::Tensor tensor2(shape, OwnTensor::Dtype::Float32,
                              OwnTensor::DeviceIndex(OwnTensor::Device::CUDA),
                              false, true, stream2, &ca);
    ca.printStats();
    // Expected: Total allocated ~1536, Streams cached: 2

    std::cout << "\n--- Allocate tensor3 (requires_grad, caching on stream1) ---" << std::endl;
    OwnTensor::Tensor tensor3(shape, OwnTensor::Dtype::Float32,
                              OwnTensor::DeviceIndex(OwnTensor::Device::CUDA),
                              true, true, stream1, &ca);
    ca.printStats();
    // Expected: Total allocated ~2560, Streams cached: 2

    // -----------------------------
    // Free some tensors (merge test)
    // -----------------------------
    std::cout << "\n--- Free tensor1 and tensor3 ---" << std::endl;
    tensor1 = OwnTensor::Tensor(); // releases shared_ptr
    tensor3 = OwnTensor::Tensor(); // releases shared_ptr
    ca.printStats();
    // Expected: Total allocated ~2560, Total free ~tensor1+tensor3 size, Streams cached: 2

    // -----------------------------
    // Allocate another tensor (splitting test)
    // -----------------------------
    std::cout << "\n--- Allocate tensor4 (same size as previous) ---" << std::endl;
    OwnTensor::Tensor tensor4(shape, OwnTensor::Dtype::Float32,
                              OwnTensor::DeviceIndex(OwnTensor::Device::CUDA),
                              false, true, stream1, &ca);
    ca.printStats();
    // Expected: Total allocated increases if block reused partially (splitting)

    // -----------------------------
    // Free remaining tensors
    // -----------------------------
    std::cout << "\n--- Free tensor2 and tensor4 ---" << std::endl;
    tensor2 = OwnTensor::Tensor();
    tensor4 = OwnTensor::Tensor();
    ca.printStats();
    // Expected: Total allocated same as before, Total free increases

    // -----------------------------
    // Empty the cache (final cleanup)
    // -----------------------------
    std::cout << "\n--- Empty the cache ---" << std::endl;
    ca.emptyCache(Device::CUDA);
    ca.printStats();
    // Expected:
    // Total allocated: 0, Total free: 0, Streams cached: 0

    // -----------------------------
    // Cleanup streams
    // -----------------------------
    cudaStreamDestroy(stream1);
    cudaStreamDestroy(stream2);

    return 0;
}
