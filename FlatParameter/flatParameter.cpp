#include "flatParameter.h"
#include "../Tensor-Parallelism/cudaFunctions.h"
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <mutex>
#include <torch/torch.h>
#include <atomic>
#include <thread>

std::mutex FlatParameter::g_flatparam_mutex;

ncclDataType_t FlatParameter::torchDtypeToNccl(const torch::Dtype &dt) {
    if (dt == torch::kFloat32) return ncclFloat32;
    if (dt == torch::kFloat16) return ncclFloat16;
    if (dt == torch::kBFloat16) return ncclBfloat16;
    if (dt == torch::kInt32) return ncclInt32;
    throw std::runtime_error("Unsupported torch dtype for NCCL");
}

// ----------------- Constructor -----------------
FlatParameter::FlatParameter(const std::vector<ParamMeta>& metas,
                             int64_t total_size,
                             torch::Dtype dtype)
    : param_meta_(metas), total_size_(total_size), dtype_(dtype) {
    for (size_t i = 0; i < param_meta_.size(); ++i) {
        name_to_index_[param_meta_[i].name] = static_cast<int>(i);
    }
}

// ----------------- Sharding -----------------
// ----------------- Sharding (fixed) -----------------
void FlatParameter::shardParameter(int64_t rank, int64_t world_size, torch::Device rank_device, torch::Tensor& flat_tensor) {
    std::lock_guard<std::mutex> lg(g_flatparam_mutex);

    // Compute padded size (multiple of world_size)
    int64_t padded_size = ((total_size_ + world_size - 1) / world_size) * world_size;

    // Pad flat_tensor if needed
    if (flat_tensor.numel() < padded_size) {
        auto pad = torch::zeros({padded_size - flat_tensor.numel()}, flat_tensor.options());
        flat_tensor = torch::cat({flat_tensor, pad}, 0);
    }

    // Store padded size for debugging / slicing
    padded_total_size_ = padded_size;

    // Determine shard size and offset
    shard_numel_ = padded_size / world_size;
    shard_offset_ = rank * shard_numel_;
    is_sharded_ = true;

    // Slice local shard safely
    local_shard_ = flat_tensor.slice(0, shard_offset_, shard_offset_ + shard_numel_).to(rank_device);
}

// ----------------- All-gather -----------------
void FlatParameter::allGatherFullParameter(std::shared_ptr<ProcessGroup> process_group) {
    std::lock_guard<std::mutex> lg(g_flatparam_mutex);
    if (full_param_ready_) return;

    auto dev = local_shard_.device();
    if (!full_param_buffer_.defined())
        full_param_buffer_ = torch::empty({padded_total_size_}, torch::TensorOptions().dtype(dtype_).device(dev));

    // Use local_shard_.numel() to avoid off-by-one
    full_param_buffer_.slice(0, shard_offset_, shard_offset_ + local_shard_.numel()).copy_(local_shard_);

    ncclDataType_t nccl_dtype = torchDtypeToNccl(dtype_);

    if (dtype_ == torch::kFloat32)
        process_group->all_gather<float>(
            full_param_buffer_.data_ptr<float>(),
            local_shard_.data_ptr<float>(),
            local_shard_.numel(),
            nccl_dtype
        )->wait();
    else if (dtype_ == torch::kFloat16)
        process_group->all_gather<at::Half>(
            full_param_buffer_.data_ptr<at::Half>(),
            local_shard_.data_ptr<at::Half>(),
            local_shard_.numel(),
            nccl_dtype
        )->wait();
    else if (dtype_ == torch::kBFloat16)
        process_group->all_gather<at::BFloat16>(
            full_param_buffer_.data_ptr<at::BFloat16>(),
            local_shard_.data_ptr<at::BFloat16>(),
            local_shard_.numel(),
            nccl_dtype
        )->wait();
    else if (dtype_ == torch::kInt32)
        process_group->all_gather<int32_t>(
            full_param_buffer_.data_ptr<int32_t>(),
            local_shard_.data_ptr<int32_t>(),
            local_shard_.numel(),
            nccl_dtype
        )->wait();
    else
        throw std::runtime_error("Unsupported dtype for all-gather");

    full_param_ready_ = true;
}


// ----------------- Prepare for forward -----------------
void FlatParameter::prepareForForward(std::shared_ptr<ProcessGroup> pg,
                                     int64_t rank, int64_t world_size, torch::Device rank_device,
                                     const torch::Tensor& flat_tensor) {
    // if (!is_sharded_) shardParameter(rank, world_size, rank_device, flat_tensor);
    allGatherFullParameter(pg);

    // bind views
    param_views_.clear();
    param_views_.resize(param_meta_.size());
    for (size_t i = 0; i < param_meta_.size(); ++i) {
        const auto& m = param_meta_[i];
        param_views_[i] = full_param_buffer_.slice(0, m.offset, m.offset + m.num_ele).view(m.shape);
        param_views_[i].set_requires_grad(true);
    }

    pg_for_hooks_ = pg;
    pg_rank_ = rank;
    pg_world_size_ = world_size;
}

// --------------------- Register gradient hooks ---------------------
void FlatParameter::registerGradHooks(std::shared_ptr<ProcessGroup> process_group) {
    std::lock_guard<std::mutex> lg(g_flatparam_mutex);

    if (!local_shard_.defined()) return;
    local_shard_.set_requires_grad(true);
    pg_for_hooks_ = process_group;

    // Register a hook that copies gradient directly into local_grad_shard_
    auto handle = local_shard_.register_hook([this](torch::Tensor grad) {
        gradHookCallback(grad);
        return grad;
    });

    std::lock_guard<std::mutex> hlg(hooks_mutex_);
    hook_handles_.push_back(handle);
}

// --------------------- Unregister hooks ---------------------
void FlatParameter::unregisterGradHooks() {
    std::lock_guard<std::mutex> hlg(hooks_mutex_);
    for (auto& handle : hook_handles_) {
        if (local_shard_.defined()) {
            local_shard_.remove_hook(handle);
        }
    } 
    hook_handles_.clear();
}

// --------------------- Hook callback ---------------------
// Copies autograd gradient into local_grad_shard_ directly
void FlatParameter::gradHookCallback(torch::Tensor grad) {
    std::lock_guard<std::mutex> lg(g_flatparam_mutex);
    if (!local_grad_shard_.defined())
        local_grad_shard_ = torch::empty_like(grad);
    
    local_grad_shard_.copy_(grad);
}

// --------------------- Reduce-Scatter ---------------------
// Memory-efficient backward for FSDP v1
void FlatParameter::reduceScatterGradients(std::shared_ptr<ProcessGroup> process_group) {
    std::lock_guard<std::mutex> lg(g_flatparam_mutex);

    if (!local_grad_shard_.defined())
        throw std::runtime_error("Local gradient shard not defined for reduce-scatter.");

    // In FSDP v1, we do in-place reduce-scatter on local_grad_shard_
    ncclDataType_t nccl_dtype = torchDtypeToNccl(dtype_);
    size_t n = shard_numel_;

    if (dtype_ == torch::kFloat32) {
        process_group->reduce_scatter<float>(
            local_grad_shard_.data_ptr<float>(),  // output shard
            local_grad_shard_.data_ptr<float>(),  // input shard (in-place)
            n,
            nccl_dtype
        )->wait();
    } else if (dtype_ == torch::kFloat16) {
        process_group->reduce_scatter<at::Half>(
            local_grad_shard_.data_ptr<at::Half>(),
            local_grad_shard_.data_ptr<at::Half>(),
            n,
            nccl_dtype
        )->wait();
    } else if (dtype_ == torch::kBFloat16) {
        process_group->reduce_scatter<at::BFloat16>(
            local_grad_shard_.data_ptr<at::BFloat16>(),
            local_grad_shard_.data_ptr<at::BFloat16>(),
            n,
            nccl_dtype
        )->wait();
    } else if (dtype_ == torch::kInt32) {
        process_group->reduce_scatter<int32_t>(
            local_grad_shard_.data_ptr<int32_t>(),
            local_grad_shard_.data_ptr<int32_t>(),
            n,
            nccl_dtype
        )->wait();
    } else {
        throw std::runtime_error("Unsupported dtype for reduce-scatter");
    }
}
    
// ----------------- Views -----------------
torch::Tensor FlatParameter::view(const std::string& name) {
    auto it = name_to_index_.find(name);
    if (it == name_to_index_.end()) throw std::out_of_range("Parameter name not found");
    return param_views_.at(it->second);
}

std::vector<torch::Tensor>& FlatParameter::getAllViews(){
    return param_views_;
}

// ----------------- Free helpers -----------------
void FlatParameter::freeLocalShard() {
    std::lock_guard<std::mutex> lg(g_flatparam_mutex);
    local_shard_.reset();
}
torch::Tensor FlatParameter::getLocalGradShard() const {
    return local_grad_shard_;
}

void FlatParameter::freeFullParameter() {
    std::lock_guard<std::mutex> lg(g_flatparam_mutex);
    full_param_buffer_.reset();
    full_param_ready_ = false;
}

void FlatParameter::freeFullGradBuffer() {
    std::lock_guard<std::mutex> lg(g_flatparam_mutex);
    full_grad_buffer_.reset();
}


torch::Tensor FlatParameter::getFullParameter() {
    return full_param_buffer_;
}

void FlatParameter::prepareParamViewsForShard() {
    std::lock_guard<std::mutex> lg(g_flatparam_mutex);
    param_views_.clear();
    param_views_.reserve(param_meta_.size());

    local_shard_.set_requires_grad(true);

    for (const auto& m : param_meta_) {
        int64_t shard_end = shard_offset_ + shard_numel_;
        int64_t param_start = m.offset;
        int64_t param_end = m.offset + m.num_ele;

        if (param_end <= shard_offset_ || param_start >= shard_end) {
            param_views_.push_back(torch::Tensor()); // empty
            continue;
        }

        int64_t local_start = std::max<int64_t>(0, param_start - shard_offset_);
        int64_t local_end   = std::min<int64_t>(shard_numel_, param_end - shard_offset_);
        auto t = local_shard_.slice(0, local_start, local_end); // <- NO .view()
        param_views_.push_back(t);
    }
}