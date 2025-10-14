#include <nccl.h>
#include <cuda_runtime.h>
#include <memory>
#include <vector>
#include <string>
#include <stdexcept>
#include <iostream>
#include <thread>
#include <mutex>
#include <chrono>
#include <iomanip>
// ---------------- Work ----------------
class Work {
public:
    explicit Work(cudaStream_t stream) : stream_(stream), completed_(false), success_(true) {
        if (cudaEventCreateWithFlags(&event_, cudaEventDisableTiming) != cudaSuccess)
            throw std::runtime_error("Failed to create CUDA event");
    }

    ~Work() { cudaEventDestroy(event_); }

    void markCompleted(bool success = true) {
        success_ = success;
        completed_ = true;
        // Record event on the associated stream
        cudaEventRecord(event_, stream_);
    }

    bool wait() {
        if (!completed_) return false;
        cudaEventSynchronize(event_);
        return success_;
    }

private:
    cudaStream_t stream_;
    cudaEvent_t event_;
    bool completed_;
    bool success_;
};

// ---------------- ProcessGroup ----------------
class ProcessGroup {
public:
    struct Meta {
        int rank = 0;
        int world_size = 0;
        ncclComm_t comm = nullptr;
    };

    ProcessGroup(int rank, int world_size, int device, const ncclUniqueId &id)
        : rank_(rank), world_size_(world_size), device_(device) 
    {
        cudaSetDevice(device_);

        // Create separate streams for overlapping collectives
        checkCuda(cudaStreamCreate(&compute_stream_));
        checkCuda(cudaStreamCreate(&reduce_scatter_stream_));
        checkCuda(cudaStreamCreate(&all_gather_stream_));
        checkCuda(cudaStreamCreate(&broadcast_stream_));
        checkCuda(cudaStreamCreate(&all_reduce_stream_));

        // Initialize NCCL communicator
        ncclResult_t res = ncclCommInitRank(&meta_.comm, world_size_, id, rank_);
        if (res != ncclSuccess)
            throw std::runtime_error(std::string("ncclCommInitRank failed: ") + ncclGetErrorString(res));
    }

    ~ProcessGroup() {
        ncclCommDestroy(meta_.comm);
        cudaStreamDestroy(compute_stream_);
        cudaStreamDestroy(reduce_scatter_stream_);
        cudaStreamDestroy(all_gather_stream_);
        cudaStreamDestroy(broadcast_stream_);
        cudaStreamDestroy(all_reduce_stream_);
    }

    // ----------------- Collectives -----------------
    template<typename T>
    std::shared_ptr<Work> all_reduce(T* data, size_t count, ncclDataType_t dtype) {
        auto work = std::make_shared<Work>(all_reduce_stream_);
        ncclCheck(ncclAllReduce(data, data, count, dtype, ncclSum, meta_.comm, all_reduce_stream_));
        work->markCompleted(true);
        return work;
    }

    template<typename T>
    std::shared_ptr<Work> reduce_scatter(T* recv_buf, T* send_buf, size_t count_per_rank, ncclDataType_t dtype) {
        auto work = std::make_shared<Work>(reduce_scatter_stream_);
        ncclCheck(ncclReduceScatter(send_buf, recv_buf, count_per_rank, dtype, ncclSum, meta_.comm, reduce_scatter_stream_));
        work->markCompleted(true);
        return work;
    }

    template<typename T>
    std::shared_ptr<Work> all_gather(T* recv_buf, T* send_buf, size_t count_per_rank, ncclDataType_t dtype) {
        auto work = std::make_shared<Work>(all_gather_stream_);
        ncclCheck(ncclAllGather(send_buf, recv_buf, count_per_rank, dtype, meta_.comm, all_gather_stream_));
        work->markCompleted(true);
        return work;
    }

    template<typename T>
    std::shared_ptr<Work> broadcast(T* data, size_t count, int root, ncclDataType_t dtype) {
        auto work = std::make_shared<Work>(broadcast_stream_);
        ncclCheck(ncclBroadcast(data, data, count, dtype, root, meta_.comm, broadcast_stream_));
        work->markCompleted(true);
        return work;
    }

    int rank() const { return rank_; }
    int world_size() const { return world_size_; }

private:
    // ---------------- Helpers -----------------
    void checkCuda(cudaError_t err) {
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("CUDA Error: ") + cudaGetErrorString(err));
    }

    void ncclCheck(ncclResult_t res) {
        if (res != ncclSuccess)
            throw std::runtime_error(std::string("NCCL Error: ") + ncclGetErrorString(res));
    }

private:
    int rank_;
    int world_size_;
    int device_;
    Meta meta_;

    cudaStream_t compute_stream_;
    cudaStream_t reduce_scatter_stream_;
    cudaStream_t all_gather_stream_;
    cudaStream_t broadcast_stream_;
    cudaStream_t all_reduce_stream_;
};

// Global mutex to keep host prints tidy
// std::mutex g_io_mutex;

// void worker(int rank, int world_size, const ncclUniqueId &id) {
//     try {
//         ProcessGroup pg(rank, world_size, rank, id);

//         auto t_start = std::chrono::steady_clock::now();

//         // Example: each rank has a shard of 4 floats
//         size_t shard_size = 4;
//         std::vector<float> h_shard(shard_size, float(rank + 1));

//         float* d_shard = nullptr;
//         cudaMalloc(&d_shard, shard_size * sizeof(float));
//         cudaMemcpy(d_shard, h_shard.data(), shard_size * sizeof(float), cudaMemcpyHostToDevice);

//         // We'll record finish times (ms since t_start) for each collective
//         std::chrono::steady_clock::time_point t_reduce_scatter, t_all_gather, t_broadcast, t_all_reduce;

//         // Run FSDP-like collectives and record times after wait()
//         {
//             auto w1 = pg.reduce_scatter(d_shard, d_shard, shard_size, ncclFloat32);
//             w1->wait();
//             t_reduce_scatter = std::chrono::steady_clock::now();
//         }

//         {
//             auto w2 = pg.all_gather(d_shard, d_shard, shard_size, ncclFloat32);
//             w2->wait();
//             t_all_gather = std::chrono::steady_clock::now();
//         }

//         {
//             auto w3 = pg.broadcast(d_shard, shard_size, 0, ncclFloat32);
//             w3->wait();
//             t_broadcast = std::chrono::steady_clock::now();
//         }

//         {
//             auto w4 = pg.all_reduce(d_shard, shard_size, ncclFloat32);
//             w4->wait();
//             t_all_reduce = std::chrono::steady_clock::now();
//         }

//         // Copy back to host (after last sync)
//         cudaMemcpy(h_shard.data(), d_shard, shard_size * sizeof(float), cudaMemcpyDeviceToHost);

//         // Convert timepoints to ms since start
//         auto ms = [&](std::chrono::steady_clock::time_point tp)->double{
//             return std::chrono::duration<double, std::milli>(tp - t_start).count();
//         };

//         double t1_ms = ms(t_reduce_scatter);
//         double t2_ms = ms(t_all_gather);
//         double t3_ms = ms(t_broadcast);
//         double t4_ms = ms(t_all_reduce);

//         // Use an NCCL-based simple barrier loop to print in order (rank 0 prints first, then rank1, ...)
//         // We'll use an all_reduce on an int as a lightweight barrier.
//         for (int turn = 0; turn < world_size; ++turn) {
//             if (rank == turn) {
//                 std::lock_guard<std::mutex> lg(g_io_mutex);
//                 std::cout << std::fixed << std::setprecision(2);
//                 std::cout << "Rank " << rank << " timings (ms since start):\n";
//                 std::cout << "  reduce_scatter end: " << t1_ms << " ms\n";
//                 std::cout << "  all_gather   end: " << t2_ms << " ms\n";
//                 std::cout << "  broadcast    end: " << t3_ms << " ms\n";
//                 std::cout << "  all_reduce   end: " << t4_ms << " ms\n";
//                 std::cout << "  final shard: ";
//                 for (auto v : h_shard) std::cout << v << " ";
//                 std::cout << "\n\n";
//             }
//             // barrier: sum a single int across ranks (we don't care about result)
//             int ready = 1;
//             auto wb = pg.all_reduce(&ready, 1, ncclInt32);
//             wb->wait();
//         }

//         cudaFree(d_shard);

//     } catch (const std::exception &e) {
//         std::lock_guard<std::mutex> lg(g_io_mutex);
//         std::cerr << "Rank " << rank << " exception: " << e.what() << std::endl;
//     }
// }

// int main() {
//     int world_size = 2;

//     // Generate a unique NCCL ID
//     ncclUniqueId id;
//     if (ncclGetUniqueId(&id) != ncclSuccess) {
//         std::cerr << "Failed to get NCCL unique ID\n";
//         return 1;
//     }

//     std::cout << "Running ProcessGroup test with " << world_size << " ranks." << std::endl;

//     // Launch worker threads (simulate multi-process for single-node testing)
//     std::vector<std::thread> threads;
//     for (int rank = 0; rank < world_size; ++rank) {
//         threads.emplace_back(worker, rank, world_size, std::ref(id));
//     }

//     // Join threads
//     for (auto &t : threads) t.join();

//     return 0;
// }