#pragma once
#include <torch/torch.h>
#include <memory>
#include <vector>
#include <string>
#include <unordered_map>
#include <mutex>
#include <algorithm>
#include "../process_group/processGroup.cpp"
#include <torch/csrc/autograd/cpp_hook.h>

struct ParamMeta {
    std::string name;
    std::vector<int64_t> shape;
    int64_t offset;
    int64_t num_ele;
};

enum class Device { CPU=0, CUDA=1 };

class FlatParameter {
public:
    // Constructor
    FlatParameter(const std::vector<ParamMeta>& metas,
                  int64_t total_size,
                  torch::Dtype dtype = torch::kFloat32);

    // Sharding / Forward
    void shardParameter(int64_t rank, int64_t world_size, torch::Device rank_device, torch::Tensor& flat_tensor);
    void allGatherFullParameter(std::shared_ptr<ProcessGroup> process_group);
    void prepareForForward(std::shared_ptr<ProcessGroup> process_group,
                           int64_t rank, int64_t world_size, torch::Device rank_device, const torch::Tensor& flat_tensor);

    // Backward / Gradient
    void registerGradHooks(std::shared_ptr<ProcessGroup> process_group);
    void unregisterGradHooks();
    void collectFullGradAndReduce(std::shared_ptr<ProcessGroup> process_group);
    void reduceScatterGradients(std::shared_ptr<ProcessGroup> process_group);
    void prepareParamViewsForShard();
    void backwardWithReduceScatter(std::shared_ptr<ProcessGroup> pg);

    // Views
    torch::Tensor view(const std::string& name) ;
    std::vector<torch::Tensor>& getAllViews();

    // Query
    bool isSharded() const { return is_sharded_; }
    bool hasFullParam() const { return full_param_ready_; }
    torch::Tensor getLocalShard() const { return local_shard_; }
    torch::Tensor getFlatParamBuffer() const { return full_param_buffer_; }

    // Free helpers
    void freeLocalShard();
    torch::Tensor getLocalGradShard() const;
    void freeFullParameter();
    void freeFullGradBuffer();
    torch::Tensor getFullParameter();

    ~FlatParameter() = default;

private:
    void createViews();
    void gradHookCallback(torch::Tensor grad);

private:
    std::vector<ParamMeta> param_meta_;
    std::unordered_map<std::string,int> name_to_index_;
    std::vector<torch::Tensor> param_views_;

    torch::Dtype dtype_;
    int64_t total_size_;
    int64_t padded_total_size_;

    // Shard info
    bool is_sharded_{false};
    bool full_param_ready_{false};
    int64_t shard_offset_{0};
    int64_t shard_numel_{0};

    torch::Tensor local_shard_;        // shard on device
    torch::Tensor full_param_buffer_;  // full gathered tensor
    torch::Tensor local_grad_shard_;
    torch::Tensor full_grad_buffer_;   // full gradients
    std::vector<torch::autograd::Edge> saved_edges_;
    std::vector<unsigned int> hook_handles_;

    static std::mutex g_flatparam_mutex;
    static ncclDataType_t torchDtypeToNccl(const torch::Dtype &dt);

    std::shared_ptr<ProcessGroup> pg_for_hooks_;
    int64_t pg_rank_{0}, pg_world_size_{1};
    std::mutex hooks_mutex_;
};
