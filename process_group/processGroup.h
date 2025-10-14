#pragma once
#include <nccl.h>
#include <cuda_runtime.h>
#include <memory>
#include <vector>
#include <string>
#include <stdexcept>
#include <iostream>


class Work {
public:
    Work(cudaStream_t stream)
        : stream_(stream), completed_(false), success_(true) 
    {
        cudaEventCreateWithFlags(&event_, cudaEventDisableTiming);
    }

    ~Work() {
        cudaEventDestroy(event_);
    }

    void markCompleted(bool success = true, const std::string& err = "") {
        success_ = success;
        err_ = err;
        completed_ = true;
        cudaEventRecord(event_, stream_);
    }

    bool isCompleted() const {
        if (!completed_) return false;
        cudaError_t status = cudaEventQuery(event_);
        return status == cudaSuccess;
    }

    bool isSuccess() const { return success_; }

    bool wait() {
        if (!completed_) return false;
        cudaEventSynchronize(event_);
        return success_;
    }

    const char* errorString() const {
        return err_.empty() ? nullptr : err_.c_str();
    }

private:
    cudaStream_t stream_;
    cudaEvent_t event_;
    bool completed_;
    bool success_;
    std::string err_;
};


class ProcessGroup {
public:
    struct ProcessMeta {
        int64_t rank = 0;
        int64_t local_rank = 0;
        int64_t node_id = 0;
        int world_size = 0;
        bool is_master = false;
        std::string host_name = "";
        ncclComm_t comm;
    };

    ProcessGroup(int rank = 0, int world_size = 1, int device = -1);
    ~ProcessGroup();

    int getRank();
    int getLocalRank();
    int getWorldSize() const;
    bool isMaster() const;
    std::string getHostName() const;
    int getNodeId();

    // -----------------------------
    // Async collectives returning Work
    // -----------------------------
    template <typename T>
    std::shared_ptr<Work> all_reduce(T* data, size_t count, ncclDataType_t dtype, size_t shard_offset = 0, size_t shard_count = 0);

    template <typename T>
    std::shared_ptr<Work> all_gather(T* data, size_t count, ncclDataType_t dtype, size_t shard_offset = 0);

    template <typename T>
    std::shared_ptr<Work> broadcast(T* data, size_t count, ncclDataType_t dtype, int root = 0);

    template <typename T>
    std::shared_ptr<Work> reduce_scatter(T* data, size_t count, ncclDataType_t dtype);

    template <typename T>
    std::shared_ptr<Work> send(T* data, size_t count, ncclDataType_t dtype, int dst_rank);

    template <typename T>
    std::shared_ptr<Work> receive(T* data, size_t count, ncclDataType_t dtype, int src_rank);

    void barrier();
    void syncStream(cudaStream_t stream);

private:
    void initNCCL(int device);

    ProcessMeta meta_;
    int device_;
    cudaStream_t default_stream_;    // compute
    cudaStream_t async_stream1_;     // collectives
    cudaStream_t async_stream2_;     // all_gather

    int tot_process_;
};


template <typename T>
std::shared_ptr<Work> ProcessGroup::all_reduce(T* data, size_t count, ncclDataType_t dtype, size_t shard_offset, size_t shard_count) {
    size_t numel = (shard_count > 0) ? shard_count : count;
    T* ptr = data + shard_offset;

    auto work = std::make_shared<Work>(async_stream1_);
    ncclResult_t res = ncclAllReduce(ptr, ptr, numel, dtype, ncclSum, meta_.comm, async_stream1_);
    if (res != ncclSuccess) work->markCompleted(false, ncclGetErrorString(res));
    else work->markCompleted(true);
    return work;
}

template <typename T>
std::shared_ptr<Work> ProcessGroup::all_gather(T* data, size_t count, ncclDataType_t dtype, size_t shard_offset) {
    T* ptr = data + shard_offset;
    auto work = std::make_shared<Work>(async_stream2_);
    ncclResult_t res = ncclAllGather(ptr, ptr, count, dtype, meta_.comm, async_stream2_);
    if (res != ncclSuccess) work->markCompleted(false, ncclGetErrorString(res));
    else work->markCompleted(true);
    return work;
}

template <typename T>
std::shared_ptr<Work> ProcessGroup::broadcast(T* data, size_t count, ncclDataType_t dtype, int root) {
    auto work = std::make_shared<Work>(async_stream1_);
    ncclResult_t res = ncclBroadcast(data, data, count, dtype, root, meta_.comm, async_stream1_);
    if (res != ncclSuccess) work->markCompleted(false, ncclGetErrorString(res));
    else work->markCompleted(true);
    return work;
}

template <typename T>
std::shared_ptr<Work> ProcessGroup::reduce_scatter(T* data, size_t count, ncclDataType_t dtype) {
    auto work = std::make_shared<Work>(async_stream1_);
    ncclResult_t res = ncclReduceScatter(data, data, count, dtype, ncclSum, meta_.comm, async_stream1_);
    if (res != ncclSuccess) work->markCompleted(false, ncclGetErrorString(res));
    else work->markCompleted(true);
    return work;
}

template <typename T>
std::shared_ptr<Work> ProcessGroup::send(T* data, size_t count, ncclDataType_t dtype, int dst_rank) {
    auto work = std::make_shared<Work>(async_stream1_);
    ncclResult_t res = ncclSend(data, count, dtype, dst_rank, meta_.comm, async_stream1_);
    if (res != ncclSuccess) work->markCompleted(false, ncclGetErrorString(res));
    else work->markCompleted(true);
    return work;
}

template <typename T>
std::shared_ptr<Work> ProcessGroup::receive(T* data, size_t count, ncclDataType_t dtype, int src_rank) {
    auto work = std::make_shared<Work>(async_stream1_);
    ncclResult_t res = ncclRecv(data, count, dtype, src_rank, meta_.comm, async_stream1_);
    if (res != ncclSuccess) work->markCompleted(false, ncclGetErrorString(res));
    else work->markCompleted(true);
    return work;
}


// inline void ProcessGroup::barrier() {
//     cudaStreamSynchronize(async_stream1_);
//     cudaStreamSynchronize(async_stream2_);
// }

// inline void ProcessGroup::syncStream(cudaStream_t stream) {
//     cudaStreamSynchronize(stream);
// }
