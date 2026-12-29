// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <Python.h>
#include <ATen/cuda/EmptyTensor.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/autograd/python_variable.h>
#include <mcr/mc_runtime_api.h>

#include <array>
#include <cstdint>
#include <exception>
#include <new>

namespace {

constexpr auto plan_type = "flaggems_vllm.megagate.launch_plan";

struct LaunchPlan {
    mcFunction_t kernel;
    unsigned blocks, threads, shared;
    int tokens, hidden, experts, top_k, device;
    int has_bias, wide_ids;
    std::array<void *, 4> workspace;
};

void destroy_plan(PyObject *capsule) {
    delete static_cast<LaunchPlan *>(PyCapsule_GetPointer(capsule, plan_type));
}

PyObject *prepare(PyObject *, PyObject *args) {
    unsigned long long kernel;
    unsigned blocks, threads, shared;
    int tokens, hidden, experts, top_k, device, has_bias, wide_ids;
    PyObject *workspace;
    if (!PyArg_ParseTuple(args, "KIIIO!iiiiipp", &kernel, &blocks, &threads,
                          &shared, &PyTuple_Type, &workspace, &tokens, &hidden,
                          &experts, &top_k, &device, &has_bias, &wide_ids)) {
        return nullptr;
    }
    if (PyTuple_GET_SIZE(workspace) != 4) {
        PyErr_SetString(PyExc_ValueError, "Expected four MegaGate workspace pointers");
        return nullptr;
    }
    std::array<void *, 4> pointers;
    for (size_t i = 0; i < pointers.size(); ++i) {
        pointers[i] = PyLong_AsVoidPtr(PyTuple_GET_ITEM(workspace, i));
    }
    if (PyErr_Occurred()) {
        return nullptr;
    }
    auto plan = new (std::nothrow) LaunchPlan{
        reinterpret_cast<mcFunction_t>(kernel), blocks, threads, shared,
        tokens, hidden, experts, top_k, device, has_bias, wide_ids, pointers,
    };
    if (!plan) {
        return PyErr_NoMemory();
    }
    auto *capsule = PyCapsule_New(plan, plan_type, destroy_plan);
    if (!capsule) {
        delete plan;
    }
    return capsule;
}

bool compatible(const at::Tensor &tensor, int device, at::ScalarType dtype) {
    return tensor.is_cuda() && tensor.get_device() == device &&
           tensor.scalar_type() == dtype && tensor.is_contiguous();
}

PyObject *launch(PyObject *, PyObject *const *args, Py_ssize_t size) {
    if (size != 4) {
        PyErr_SetString(PyExc_TypeError, "Expected launch plan, activations, weight and bias");
        return nullptr;
    }
    const auto *plan = static_cast<const LaunchPlan *>(
        PyCapsule_GetPointer(args[0], plan_type));
    if (!plan) {
        return nullptr;
    }
    const auto has_bias = args[3] != Py_None;
    if (!THPVariable_Check(args[1]) || !THPVariable_Check(args[2]) ||
        has_bias != plan->has_bias || (has_bias && !THPVariable_Check(args[3]))) {
        Py_RETURN_NONE;
    }
    try {
        const auto &x = THPVariable_Unpack(args[1]);
        const auto &weight = THPVariable_Unpack(args[2]);
        const auto &bias = has_bias ? THPVariable_Unpack(args[3]) : x;
        if (!compatible(x, plan->device, at::kBFloat16) ||
            !compatible(weight, plan->device, at::kBFloat16) ||
            x.dim() != 2 || x.size(0) != plan->tokens || x.size(1) != plan->hidden ||
            weight.dim() != 2 || weight.size(0) != plan->experts ||
            weight.size(1) != plan->hidden ||
            (has_bias && (!compatible(bias, plan->device, at::kFloat) ||
                          bias.dim() != 1 || bias.size(0) != plan->experts))) {
            Py_RETURN_NONE;
        }
        auto *x_ptr = x.data_ptr();
        auto *weight_ptr = weight.data_ptr();
        auto *bias_ptr = bias.data_ptr();
        if ((reinterpret_cast<uintptr_t>(x_ptr) |
             reinterpret_cast<uintptr_t>(weight_ptr) |
             reinterpret_cast<uintptr_t>(bias_ptr)) % 16) {
            Py_RETURN_NONE;
        }

        const c10::cuda::CUDAGuard guard(x.device());
        const auto stream = c10::cuda::getCurrentCUDAStream(plan->device);
        const int64_t shape[] = {plan->tokens, plan->top_k};
        // The kernel writes every output. Allocate without the optional
        // deterministic-mode fill performed by the public empty operator.
        auto values = at::detail::empty_cuda(shape, x.options().dtype(at::kFloat));
        auto ids = at::detail::empty_cuda(
            shape, x.options().dtype(plan->wide_ids ? at::kLong : at::kInt));
        auto *values_ptr = values.data_ptr();
        auto *ids_ptr = ids.data_ptr();
        if ((reinterpret_cast<uintptr_t>(values_ptr) | reinterpret_cast<uintptr_t>(ids_ptr)) % 16) {
            Py_RETURN_NONE;
        }
        std::array<void *, 11> slots = {
            x_ptr, weight_ptr, bias_ptr,
            plan->workspace[0], plan->workspace[1], plan->workspace[2], plan->workspace[3],
            values_ptr, ids_ptr, nullptr, nullptr,
        };
        std::array<void *, 11> parameters;
        for (size_t i = 0; i < slots.size(); ++i) {
            parameters[i] = &slots[i];
        }
        const auto status = mcModuleLaunchKernel(
            plan->kernel, plan->blocks, 1, 1, plan->threads, 1, 1, plan->shared,
            reinterpret_cast<mcStream_t>(stream.stream()), parameters.data(), nullptr);
        if (status != mcSuccess) {
            PyErr_Format(PyExc_RuntimeError, "MetaX MegaGate launch failed with status %d", status);
            return nullptr;
        }
        auto *values_obj = THPVariable_Wrap(values);
        if (!values_obj) {
            return nullptr;
        }
        auto *ids_obj = THPVariable_Wrap(ids);
        if (!ids_obj) {
            Py_DECREF(values_obj);
            return nullptr;
        }
        auto *result = PyTuple_Pack(2, values_obj, ids_obj);
        Py_DECREF(values_obj);
        Py_DECREF(ids_obj);
        return result;
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

PyMethodDef methods[] = {
    {"prepare", prepare, METH_VARARGS, nullptr},
    {"launch", reinterpret_cast<PyCFunction>(launch), METH_FASTCALL, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "flaggems_megagate_launcher", nullptr, -1, methods};

} // namespace

PyMODINIT_FUNC PyInit_flaggems_megagate_launcher() {
    return PyModule_Create(&module);
}
