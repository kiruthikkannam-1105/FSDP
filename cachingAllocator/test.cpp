#include "cachingAllocator.hpp"
// #include <torch/torch.h>
#include <cuda_runtime.h>

int main(){
    CachingAllocator ca;

    cudaStream_t stream1,stream2;
    cudaStreamCreate(&stream1);
    cudaStreamCreate(&stream2);

    std::cout<<"Before Everything:";

    ca.printStats();


    Block* b1=ca.allocNewBlock(1024,stream1);
    ca.printStats();
    Block* b2=ca.allocNewBlock(1024*2048,stream2,PoolType::LARGE);
    // ca.printStats();
    Block* b3=ca.allocNewBlock(510,stream2,PoolType::SMALL);
    ca.printStats();
    
    ca.emptyCache(Device::CUDA);

    ca.printStats();
    return 0;
}