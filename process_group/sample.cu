#include <cuda_runtime.h>
#include <iostream>
#include<nccl.h>
// #include<torch/torch.h>
#include<vector>
#include<thread>

#include <mutex>

std::mutex print_mutex;

void safe_print(const std::string &msg) {
    std::lock_guard<std::mutex> lock(print_mutex);
    std::cout << msg << std::endl;
}

void NCCL(int rank,int world_size,ncclUniqueId id){
    cudaSetDevice(rank);
    ncclComm_t comm;
    ncclCommInitRank(&comm,world_size,id,rank);
    safe_print("Rank " + std::to_string(rank) + " initialized.");

     const int N = 4;
    float *d_data;
    cudaMalloc(&d_data, N * sizeof(float));

    // Initialize host data
    float h_data[N];
    for(int i = 0; i < N; i++) h_data[i] = rank + 1;  // Each rank has values: rank+1
    cudaMemcpy(d_data, h_data, N * sizeof(float), cudaMemcpyHostToDevice);

    // Perform NCCL AllReduce (sum)
    ncclAllReduce(
        d_data,       // send buffer
        d_data,       // receive buffer
        N,            // number of elements
        ncclFloat,    // datatype
        ncclSum,      // reduction op
        comm,         // communicator
        0             // CUDA stream 0
    );

    // Wait for all operations to finish
    cudaDeviceSynchronize();

    // Copy result back to host
    cudaMemcpy(h_data, d_data, N * sizeof(float), cudaMemcpyDeviceToHost);

    std::string result = "Rank " + std::to_string(rank) + " AllReduce result: ";
    for(int i = 0; i < N; i++) result += std::to_string(h_data[i]) + " ";
    safe_print(result);

    // Cleanup
    cudaFree(d_data);
    ncclCommDestroy(comm);
}

int main(){
    int world_size;
    cudaError_t err=cudaGetDeviceCount(&world_size);
    if(err!=cudaSuccess){
        std::cout<<"Error"<<std::endl;
        return 0;
    }
    ncclUniqueId id;
    ncclGetUniqueId(&id);

    std::vector<std::thread> threads;

    for(int i=0;i<world_size;i++){
        threads.emplace_back(NCCL,i,world_size,id);
    }

    for(auto& i:threads){
        i.join();
    }



}