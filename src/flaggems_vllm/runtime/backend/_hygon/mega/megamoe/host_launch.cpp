// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Optional gfx938 Eager launcher. No device code is compiled here.
#include <hip/hip_runtime_api.h>
#include <torch/csrc/autograd/python_variable.h>

#include <cstdint>
#include <cstring>

namespace {
using Word = uint64_t;

// The first six words describe the launch. The rest are HCU kernel
// arguments, including the two null scratch pointers. Never mutate the
// cached plan: activation and weight addresses can change on every call.
struct Launch {
  Word words[96];
  void* args[96];

  bool unpack(PyObject* plan, const Word* pointers, size_t count) {
    if (!PyBytes_CheckExact(plan)) return false;
    const size_t bytes = PyBytes_GET_SIZE(plan);
    if (bytes % sizeof(Word) || bytes > sizeof(words) ||
        bytes < (6 + count + 2) * sizeof(Word))
      return false;
    std::memcpy(words, PyBytes_AS_STRING(plan), bytes);
    std::memcpy(words + 6, pointers, count * sizeof(Word));
    for (size_t i = 6; i < bytes / sizeof(Word); ++i) args[i - 6] = words + i;
    return true;
  }

  hipError_t fire(hipStream_t stream) {
    return hipModuleLaunchKernel(reinterpret_cast<hipFunction_t>(words[0]),
                                 words[1], words[2], words[3], words[4], 1, 1,
                                 words[5], stream, args, nullptr);
  }
};

// False means no work was submitted. The caller then uses the original
// validation and dispatch path, preserving its error messages.
PyObject* submit(PyObject*, PyObject* args) {
  PyObject *prep, *main, *hidden, *ids, *mix, *weights;
  unsigned long long stream_addr;
  int device, rows;
  if (!PyArg_ParseTuple(args, "KiiOOOOOO", &stream_addr, &device, &rows, &prep,
                        &main, &hidden, &ids, &mix, &weights))
    return nullptr;
  if (!PyTuple_CheckExact(weights) || PyTuple_GET_SIZE(weights) != 4)
    Py_RETURN_FALSE;

  PyObject* tensors[] = {hidden, ids, mix, PyTuple_GET_ITEM(weights, 0),
                         PyTuple_GET_ITEM(weights, 1), PyTuple_GET_ITEM(weights, 2),
                         PyTuple_GET_ITEM(weights, 3)};
  Word ptr[7];
  try {
    for (int i = 0; i < 7; ++i) {
      if (!THPVariable_CheckExact(tensors[i])) Py_RETURN_FALSE;
      const auto& t = THPVariable_Unpack(tensors[i]);
      if (!t.is_cuda() || t.get_device() != device || !t.is_contiguous())
        Py_RETURN_FALSE;
      if (i < 3 && (t.dim() != 2 || t.size(0) != rows ||
                    t.size(1) != (i == 0 ? 5120 : 6)))
        Py_RETURN_FALSE;
      if ((i == 0 && t.scalar_type() != at::kBFloat16) ||
          (i == 1 && t.scalar_type() != at::kInt && t.scalar_type() != at::kLong) ||
          (i == 2 && t.scalar_type() != at::kFloat) ||
          (i == 3 && t.dim() != 12) || (i == 5 && t.dim() != 11))
        Py_RETURN_FALSE;
      ptr[i] = reinterpret_cast<Word>(t.const_data_ptr());
      if (!ptr[i] || (ptr[i] & 15)) Py_RETURN_FALSE;
    }
  } catch (const std::exception& e) {
    return PyErr_Format(PyExc_RuntimeError, "%s", e.what());
  }

  // Routed-only signature uses ids and W1 for unused optional pointers.
  const Word inputs[] = {ptr[0], ptr[1], ptr[2], ptr[1]};
  const Word experts[] = {ptr[3], ptr[4], ptr[5], ptr[6], ptr[3]};
  Launch p, m;
  if (!p.unpack(prep, inputs, 4) || !m.unpack(main, experts, 5)) Py_RETURN_FALSE;
  auto stream = reinterpret_cast<hipStream_t>(stream_addr);
  auto rc = p.fire(stream);
  if (rc != hipSuccess)
    return PyErr_Format(PyExc_RuntimeError, "MegaMoE prep launch: %d", int(rc));
  // Prep advances the epoch. Never retry through the Python path here.
  rc = m.fire(stream);
  if (rc != hipSuccess)
    return PyErr_Format(PyExc_RuntimeError, "MegaMoE main launch: %d", int(rc));
  Py_RETURN_TRUE;
}

PyMethodDef methods[] = {{"submit", submit, METH_VARARGS, nullptr}, {nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "megamoe_hcu_host", nullptr, -1,
                      methods};
}  // namespace

#define INIT_NAME_IMPL(name) PyInit_##name
#define INIT_NAME(name) INIT_NAME_IMPL(name)
PyMODINIT_FUNC INIT_NAME(TORCH_EXTENSION_NAME)() { return PyModule_Create(&module); }
