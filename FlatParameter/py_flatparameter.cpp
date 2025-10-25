#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>
#include <torch/extension.h>
#include <memory>
#include "flatParameter.h"

namespace py = pybind11;

PYBIND11_MODULE(py_flatparameter, m) {

    // ------------------ ParamMeta ------------------
    py::class_<ParamMeta>(m, "ParamMeta")
        .def(py::init<>())
        .def_readwrite("name", &ParamMeta::name)
        .def_readwrite("shape", &ParamMeta::shape)
        .def_readwrite("offset", &ParamMeta::offset)
        .def_readwrite("num_ele", &ParamMeta::num_ele);

    // ------------------ Device ------------------
    py::enum_<Device>(m, "Device")
        .value("CPU", Device::CPU)
        .value("CUDA", Device::CUDA)
        .export_values();

    // ------------------ Dtype Enum ------------------
    py::enum_<torch::Dtype>(m, "Dtype")
        .value("Float32", torch::kFloat32)
        .value("Float64", torch::kFloat64)
        .value("Float16", torch::kFloat16)
        .value("BFloat16", torch::kBFloat16)
        .value("Int32", torch::kInt)
        .value("Int64", torch::kLong)
        .export_values();

    // ------------------ FlatParameter ------------------
    py::class_<FlatParameter, std::shared_ptr<FlatParameter>>(m, "FlatParameter")
        // Constructor: requires explicit dtype
        .def(py::init<const std::vector<ParamMeta>&, int64_t, torch::Dtype>(),
             py::arg("metas"), py::arg("total_size"), py::arg("dtype"))

        // Python helper: default dtype = Float32
        .def_static("create_float32", [](const std::vector<ParamMeta>& metas, int64_t total_size) {
            return std::make_shared<FlatParameter>(metas, total_size, torch::kFloat32);
        }, py::arg("metas"), py::arg("total_size"))

        // ---------------- Forward / Shard ----------------
        .def("shard_parameter", &FlatParameter::shardParameter,
             py::arg("rank"), py::arg("world_size"), py::arg("rank_device"), py::arg("flat_tensor"))
        .def("all_gather_full_param", &FlatParameter::allGatherFullParameter)
        .def("prepare_for_forward", &FlatParameter::prepareForForward,
             py::arg("process_group"), py::arg("rank"), py::arg("world_size"),
             py::arg("rank_device"), py::arg("flat_tensor"))

        // ---------------- Backward / Grad ----------------
        .def("register_grad_hooks", &FlatParameter::registerGradHooks)
        .def("unregister_grad_hooks", &FlatParameter::unregisterGradHooks)
        .def("reduce_scatter_gradients", &FlatParameter::reduceScatterGradients)
        .def("prepare_param_views_for_shard", &FlatParameter::prepareParamViewsForShard)

        // ---------------- Views ----------------
        .def("view", &FlatParameter::view)
        .def("get_all_views", &FlatParameter::getAllViews, py::return_value_policy::reference)

        // ---------------- Query ----------------
        .def("is_sharded", &FlatParameter::isSharded)
        .def("has_full_param", &FlatParameter::hasFullParam)
        .def("get_local_shard", &FlatParameter::getLocalShard)
        .def("get_flat_param_buffer", &FlatParameter::getFlatParamBuffer)

        // ---------------- Free helpers ----------------
        .def("free_local_shard", &FlatParameter::freeLocalShard)
        .def("get_local_grad_shard", &FlatParameter::getLocalGradShard)
        .def("free_full_param", &FlatParameter::freeFullParameter)
        .def("free_full_grad_buffer", &FlatParameter::freeFullGradBuffer)
        .def("get_full_parameter", &FlatParameter::getFullParameter);
}
