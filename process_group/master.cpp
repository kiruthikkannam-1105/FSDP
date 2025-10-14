#include "components.h"
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include <unistd.h>
#include <sys/wait.h>

using namespace preliminaries;

int main() {
    // 1. Define processes
    int sum_gpus_prev = 0;
    int node_rank = 0;
    define_process(sum_gpus_prev, node_rank, "localhost");
    sum_gpus_prev += getNumGPUs();

    update_world_size();  // updates world_size in all processInfo

    // 2. Fork multiple processes (simulate multiple ranks)
    int world_size = 2;  // set to number of GPUs to test
    for (int rank = 0; rank < world_size; ++rank) {
        pid_t pid = fork();
        if (pid == 0) { // child process
            setenv("RANK", std::to_string(rank).c_str(), 1);
            setenv("WORLD_SIZE", std::to_string(world_size).c_str(), 1);

            CommGroup comm;  // now rank_to_process is ready

            // Allocate buffer
            float host_buf[4] = {float(rank+1), float(rank+2), float(rank+3), float(rank+4)};
            float* dev_buf;
            cudaMalloc(&dev_buf, 4 * sizeof(float));
            cudaMemcpy(dev_buf, host_buf, 4 * sizeof(float), cudaMemcpyHostToDevice);

            // All Reduce
            comm.all_reduce(dev_buf, 4, comm.default_stream);
            cudaStreamSynchronize(comm.default_stream);

            // Copy back
            cudaMemcpy(host_buf, dev_buf, 4 * sizeof(float), cudaMemcpyDeviceToHost);

            std::cout << "Rank " << rank << " after all_reduce: ";
            for (int i = 0; i < 4; ++i) std::cout << host_buf[i] << " ";
            std::cout << std::endl;

            cudaFree(dev_buf);
            exit(0); // child exits
        }
    }

    // Wait for children to finish
    while (wait(nullptr) > 0);

    return 0;
}
