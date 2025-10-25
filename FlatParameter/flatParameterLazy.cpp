// #include "flatParameter.h"
// #include "../Tensor-Parallelism/cudaFunctions.h" // For CudaUtils
// // std::min

// // ---------------------- Sharding (Lazy) with even padding ----------------------
// void FlatParameter::shardParameter(int64_t rank, int64_t world_size, torch::Device rank_device) {
//     // ---------------- Step 1: Ensure total_size_ is divisible by world_size ----------------
//     int64_t remainder = total_size_ % world_size;
//     if (remainder != 0) {
//         int64_t pad_size = world_size - remainder;
//         // Append zeros to flat_tensor_ (CPU)
//         flat_tensor_ = torch::cat({flat_tensor_, torch::zeros({pad_size}, flat_tensor_.options())});
//         total_size_ += pad_size;

//         // Adjust param_meta_? Not strictly needed for padding at the end
//     }

//     // ---------------- Step 2: Compute shard size ----------------
//     int64_t shard_size = total_size_ / world_size;
//     shard_offset_ = rank * shard_size;
//     shard_numel_ = shard_size;

//     is_sharded_ = true;
//     full_param_ready_ = false;

//     // ---------------- Step 3: Free previous shard ----------------
//     freePreviousShardIfExists();

//     // ---------------- Step 4: Allocate local shard on GPU ----------------
//     CudaUtils& cuda = CudaUtils::getInstance();
//     cuda.MaybeSetDevice(rank_device.index());

//     local_shard_ = torch::empty({shard_numel_}, torch::TensorOptions()
//                                            .dtype(flat_tensor_.dtype())
//                                            .device(rank_device));

//     // ---------------- Step 5: Copy relevant portion from CPU flat_tensor_ ----------------
//     int64_t copy_len = std::min(shard_numel_, flat_tensor_.numel() - shard_offset_);
//     local_shard_.slice(0, 0, copy_len).copy_(flat_tensor_.slice(0, shard_offset_, shard_offset_ + copy_len).to(rank_device));

//     // The remaining elements (if any) are already zeros due to padding
// }

// // ---------------------- Lazy All-Gather ----------------------
// void FlatParameter::allGatherFullParameter(std::shared_ptr<ProcessGroup> process_group) {
//     if (full_param_ready_) return;

//     // If full_param_buffer_ is not allocated yet, allocate it on local_shard_ device
//     if (!full_param_buffer_.defined()) {
//         full_param_buffer_ = torch::empty({total_size_}, torch::TensorOptions()
//                                           .dtype(flat_tensor_.dtype())
//                                           .device(local_shard_.device()));
//     }

//     // Copy local shard to buffer
//     full_param_buffer_.slice(0, shard_offset_, shard_offset_ + shard_numel_)
//                       .copy_(local_shard_);

//     // Real NCCL all-gather
//     auto work = process_group->all_gather<float>(
//         full_param_buffer_.data_ptr<float>(),
//         local_shard_.data_ptr<float>(),
//         shard_numel_,
//         ncclFloat32
//     );
//     work->wait();

//     full_param_ready_ = true;
// }


// // ---------------------- Free GPU Local Shard ----------------------
// void FlatParameter::freeLocalShard() {
//     if (local_shard_.defined()) {
//         local_shard_.reset();
//         std::cout << "[freeLocalShard] Local shard freed from GPU" << std::endl;
//     }
// }

// void FlatParameter::freePreviousShardIfExists() {
//     if (local_shard_.defined()) {
//         local_shard_.reset();
//         std::cout << "[freePreviousShardIfExists] Previous local shard freed from GPU" << std::endl;
//     }
// }
