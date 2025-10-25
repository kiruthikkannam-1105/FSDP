#include "flatParameter.h"
#include "../Tensor-Parallelism/cudaFunctions.h"

// #include <c10d/ProcessGroupNCCL.hpp>
// #include <c10d/Reducer.hpp>
// #include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <iostream>



void FlatParameter::shardParameter(int64_t rank, int64_t world_size, torch::Device rank_device) {
    
    computeBatchSize(world_size);

    int64_t offset_start = rank * batch_size_;
    int64_t offset_end = std::min(offset_start + batch_size_, static_cast<int64_t>(tot_parameters));

    int64_t local_num_elements = offset_end - offset_start;

    
    shard_offset_ = offset_start;
    shard_numel_ = local_num_elements;

    is_sharded_ = true;
    full_param_ready_ = false;

    
    local_shard_ = flat_tensor_.slice(0, shard_offset_, shard_offset_ + shard_numel_).to(rank_device);

}



// void FlatParameter::allGatherFullParameter(std::shared_ptr<void> process_group){}

