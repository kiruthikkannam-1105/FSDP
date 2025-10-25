// #include "flatParameter.h"
// #include <torch/torch.h>
// #include <vector>
// #include <iostream>
// #include<torch/torch.h>

// int main() {
//     int world_size = 2;

//     // 5 tensors
//     auto tensor1 = torch::randn({4,4});
//     auto tensor2 = torch::randn({4,4});
//     auto tensor3 = torch::randn({4,4});
//     auto tensor4 = torch::randn({4,4});
//     auto tensor5 = torch::randn({4,4});

//     // ------ First FSDP unit ------
//     std::vector<ParamMeta> metaData1;
//     int64_t offset=0;
//     for(auto t : {tensor1, tensor2, tensor3}) {
//         ParamMeta meta;
//         meta.name = "tensor" + std::to_string(metaData1.size()+1);
//         meta.shape = t.sizes().vec();
//         meta.num_ele = t.numel();
//         meta.offset = offset;
//         offset += t.numel();
//         metaData1.push_back(meta);
//     }
//     int64_t total_size1 = offset;

//     auto flatTensor1 = torch::cat({tensor1.view(-1), tensor2.view(-1), tensor3.view(-1)}, 0);
//     FlatParameter fp1_rank0(metaData1, total_size1, torch::kFloat32);
//     FlatParameter fp1_rank1(metaData1, total_size1, torch::kFloat32);

//     fp1_rank0.shardParameter(0, world_size, torch::Device(torch::kCUDA,0), flatTensor1);
//     fp1_rank1.shardParameter(1, world_size, torch::Device(torch::kCUDA,1), flatTensor1);

//     std::cout << "Rank 0 local shard sizes: " << fp1_rank0.getLocalShard() << " , " 
//               << fp1_rank0.getLocalShard().sizes() << std::endl;
//     std::cout << "Rank 1 local shard sizes: " << fp1_rank1.getLocalShard() << " , " 
//               << fp1_rank1.getLocalShard().sizes() << std::endl;

//     // ------ Second FSDP unit ------
//     std::vector<ParamMeta> metaData2;
//     offset=0;
//     for(auto t : {tensor4, tensor5}) {
//         ParamMeta meta;
//         meta.name = "tensor" + std::to_string(metaData2.size()+4);
//         meta.shape = t.sizes().vec();
//         meta.num_ele = t.numel();
//         meta.offset = offset;
//         offset += t.numel();
//         metaData2.push_back(meta);
//     }
//     int64_t total_size2 = offset;

//     auto flatTensor2 = torch::cat({tensor4.view(-1), tensor5.view(-1)}, 0);
//     FlatParameter fp2_rank0(metaData2, total_size2, torch::kFloat32);
//     FlatParameter fp2_rank1(metaData2, total_size2, torch::kFloat32);

//     fp2_rank0.shardParameter(0, world_size, torch::Device(torch::kCUDA,0), flatTensor2);
//     fp2_rank1.shardParameter(1, world_size, torch::Device(torch::kCUDA,1), flatTensor2);

//     std::cout << "Rank 0 local shard sizes: " << fp2_rank0.getLocalShard() << " , " 
//               << fp2_rank0.getLocalShard().sizes() << std::endl;
//     std::cout << "Rank 1 local shard sizes: " << fp2_rank1.getLocalShard() << " , " 
//               << fp2_rank1.getLocalShard().sizes() << std::endl;

//     return 0;
// }


// #include "flatParameter.h"
// #include <torch/torch.h>
// #include <unistd.h>
// #include <sys/wait.h>
// #include <vector>
// #include <iostream>
// #include <cstring>

// void run_rank(int rank, int world_size, ncclUniqueId nccl_id) {
//     torch::Device device(torch::kCUDA, rank);
//     cudaSetDevice(rank);

//     // ---- Create ProcessGroup ----
//     std::shared_ptr<ProcessGroup> pg = std::make_shared<ProcessGroup>(rank, world_size, rank, nccl_id);

//     // ---- Tensors for first FSDP unit ----
//     auto tensor1 = torch::randn({2000, 1000}, device);
//     auto tensor2 = torch::randn({1003, 1000}, device);
//     auto tensor3 = torch::randn({4000, 4213}, device);

//     std::vector<ParamMeta> metaData1;
//     int64_t offset = 0;
//     for (auto t : {tensor1, tensor2, tensor3}) {
//         ParamMeta meta;
//         meta.name = "tensor" + std::to_string(metaData1.size() + 1);
//         meta.shape = t.sizes().vec();
//         meta.num_ele = t.numel();
//         meta.offset = offset;
//         offset += t.numel();
//         metaData1.push_back(meta);
//     }
//     int64_t total_size1 = offset;
//     auto flatTensor1 = torch::cat({tensor1.view(-1), tensor2.view(-1), tensor3.view(-1)}, 0);

//     FlatParameter fp1(metaData1, total_size1, torch::kFloat32);
//     fp1.shardParameter(rank, world_size, device, flatTensor1);

//     std::cout << "Rank " << rank << " local shard size: " << fp1.getLocalShard().sizes() << std::endl;

//     // All-gather full parameter
//     fp1.allGatherFullParameter(pg);
//     if (rank == 0) {
//         std::cout << "All-gather complete for FSDP unit 1. Full tensor size: "
//                   << fp1.getFullParameter().sizes() << std::endl;
//     }

//     // ---- Tensors for second FSDP unit ----
//     auto tensor4 = torch::randn({4212, 4323}, device);
//     auto tensor5 = torch::randn({4123, 4233}, device);

//     std::vector<ParamMeta> metaData2;
//     offset = 0;
//     for (auto t : {tensor4, tensor5}) {
//         ParamMeta meta;
//         meta.name = "tensor" + std::to_string(metaData2.size() + 4);
//         meta.shape = t.sizes().vec();
//         meta.num_ele = t.numel();
//         meta.offset = offset;
//         offset += t.numel();
//         metaData2.push_back(meta);
//     }
//     int64_t total_size2 = offset;
//     auto flatTensor2 = torch::cat({tensor4.view(-1), tensor5.view(-1)}, 0);

//     FlatParameter fp2(metaData2, total_size2, torch::kFloat32);
//     fp2.shardParameter(rank, world_size, device, flatTensor2);

//     std::cout << "Rank " << rank << " local shard size (unit2): " << fp2.getLocalShard().sizes() << std::endl;

//     fp2.allGatherFullParameter(pg);
//     if (rank == 0) {
//         std::cout << "All-gather complete for FSDP unit 2. Full tensor size: "
//                   << fp2.getFullParameter().sizes() << std::endl;
//     }
// }

// int main() {
//     int world_size = 2;
//     ncclUniqueId nccl_id;
//     ncclGetUniqueId(&nccl_id);

//     for (int rank = 0; rank < world_size; ++rank) {
//         pid_t pid = fork();
//         if (pid == 0) {
//             run_rank(rank, world_size, nccl_id);
//             return 0;
//         }
//     }

//     for (int rank = 0; rank < world_size; ++rank) {
//         int status;
//         wait(&status);
//     }

//     return 0;
// }

#include "flatParameter.h"
#include <torch/torch.h>
#include <unistd.h>
#include <sys/wait.h>
#include <vector>
#include <iostream>
#include <nccl.h>

// Helper to print small tensors
void printTensor(const std::string& name, const torch::Tensor& t) {
    if (t.defined()) {
        std::cout << name << ":\n" << t.cpu() << "\n";
    } else {
        std::cout << name << " is undefined.\n";
    }
}

// ---------------- Run a single rank ----------------
void run_rank(int rank, int world_size, ncclUniqueId nccl_id) {
    cudaSetDevice(rank);
    torch::Device device(torch::kCUDA, rank);

    std::shared_ptr<ProcessGroup> pg = std::make_shared<ProcessGroup>(rank, world_size, rank, nccl_id);

    // ---------------- FSDP Unit 1 ----------------
    auto tensor1 = torch::randn({2, 2}, device);
    auto tensor2 = torch::randn({2, 2}, device);
    auto tensor3 = torch::randn({2, 2}, device);

    std::vector<ParamMeta> metaData1;
    int64_t offset = 0;
    for (auto t : {tensor1, tensor2, tensor3}) {
        ParamMeta meta;
        meta.name = "tensor" + std::to_string(metaData1.size() + 1);
        meta.shape = t.sizes().vec();
        meta.num_ele = t.numel();
        meta.offset = offset;
        offset += t.numel();
        metaData1.push_back(meta);
    }
    int64_t total_size1 = offset;
    auto flatTensor1 = torch::cat({tensor1.view(-1), tensor2.view(-1), tensor3.view(-1)}, 0);

    FlatParameter fp1(metaData1, total_size1, torch::kFloat32);
    fp1.shardParameter(rank, world_size, device, flatTensor1);
    fp1.prepareParamViewsForShard();

    printTensor("Rank " + std::to_string(rank) + " local shard (unit1)", fp1.getLocalShard());
    for (size_t i = 0; i < fp1.getAllViews().size(); ++i)
        printTensor("Rank " + std::to_string(rank) + " view" + std::to_string(i) + " (unit1)", fp1.getAllViews()[i]);

    // ---------------- FSDP Unit 2 ----------------
    auto tensor4 = torch::randn({2, 2}, device);
    auto tensor5 = torch::randn({2, 2}, device);

    std::vector<ParamMeta> metaData2;
    offset = 0;
    for (auto t : {tensor4, tensor5}) {
        ParamMeta meta;
        meta.name = "tensor" + std::to_string(metaData2.size() + 4);
        meta.shape = t.sizes().vec();
        meta.num_ele = t.numel();
        meta.offset = offset;
        offset += t.numel();
        metaData2.push_back(meta);
    }
    int64_t total_size2 = offset;
    auto flatTensor2 = torch::cat({tensor4.view(-1), tensor5.view(-1)}, 0);

    FlatParameter fp2(metaData2, total_size2, torch::kFloat32);
    fp2.shardParameter(rank, world_size, device, flatTensor2);
    fp2.prepareParamViewsForShard();

    printTensor("Rank " + std::to_string(rank) + " local shard (unit2)", fp2.getLocalShard());
    for (size_t i = 0; i < fp2.getAllViews().size(); ++i)
        printTensor("Rank " + std::to_string(rank) + " view" + std::to_string(i) + " (unit2)", fp2.getAllViews()[i]);

    // ---------------- Register Grad Hooks ----------------
    fp1.registerGradHooks(pg);
    fp2.registerGradHooks(pg);

    // ---------------- Forward Simulation (out-of-place) ----------------
    for (auto& v : fp1.getAllViews()) {
        if (v.defined()) {
            auto updated = v * 2.0;  // out-of-place
            printTensor("Rank " + std::to_string(rank) + " forward updated unit1 view", updated);
        }
    }
    for (auto& v : fp2.getAllViews()) {
        if (v.defined()) {
            auto updated = v + 1.0;  // out-of-place
            printTensor("Rank " + std::to_string(rank) + " forward updated unit2 view", updated);
        }
    }

    // ---------------- Backward Simulation ----------------
    for (auto& v : fp1.getAllViews()) {
        if (v.defined()) v.sum().backward();
    }
    for (auto& v : fp2.getAllViews()) {
        if (v.defined()) v.sum().backward();
    }

    printTensor("Rank " + std::to_string(rank) + " local shard grads (before reduce-scatter) unit1", fp1.getLocalGradShard());
    printTensor("Rank " + std::to_string(rank) + " local shard grads (before reduce-scatter) unit2", fp2.getLocalGradShard());

    // ---------------- Reduce-Scatter Gradients ----------------
    fp1.reduceScatterGradients(pg);
    fp2.reduceScatterGradients(pg);

    printTensor("Rank " + std::to_string(rank) + " reduce-scatter complete unit1", fp1.getLocalGradShard());
    printTensor("Rank " + std::to_string(rank) + " reduce-scatter complete unit2", fp2.getLocalGradShard());

    // ---------------- Cleanup ----------------
    fp1.unregisterGradHooks();
    fp2.unregisterGradHooks();
    fp1.freeLocalShard();
    fp2.freeLocalShard();
}
// ---------------- Main ----------------
int main() {
    int world_size = 2;
    ncclUniqueId nccl_id;
    ncclGetUniqueId(&nccl_id);

    for (int rank = 0; rank < world_size; ++rank) {
        pid_t pid = fork();
        if (pid == 0) {
            run_rank(rank, world_size, nccl_id);
            return 0;
        }
    }

    for (int rank = 0; rank < world_size; ++rank) {
        int status;
        wait(&status);
    }

    std::cout << "Test completed for all ranks." << std::endl;
    return 0;
}
