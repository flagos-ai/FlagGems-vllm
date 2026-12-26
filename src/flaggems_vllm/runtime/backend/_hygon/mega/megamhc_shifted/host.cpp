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

#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <hip/hip_runtime_api.h>
#include <pybind11/pybind11.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>

#include <array>
#include <climits>
#include <cstdint>
#include <optional>
#include <utility>
#include <unistd.h>

namespace py = pybind11;

namespace {
constexpr int64_t H = 5120;
constexpr int64_t HC = 4;
constexpr int64_t K = HC * H;
constexpr int64_t LOGITS = HC * (HC + 2);

struct Kernel {
  // Keep the compiled module alive for as long as the HIP function is in use.
  py::object owner;
  hipFunction_t function;
  unsigned y, z, threads, shared;

  explicit Kernel(const py::tuple& desc) {
    TORCH_CHECK(desc.size() == 5);
    owner = desc[0];
    function = reinterpret_cast<hipFunction_t>(owner.attr("function").cast<uintptr_t>());
    y = desc[1].cast<unsigned>();
    z = desc[2].cast<unsigned>();
    threads = desc[3].cast<unsigned>();
    shared = desc[4].cast<unsigned>();
    TORCH_CHECK(function && y && z && threads, "Invalid MegaMHC Shifted launch");
  }

  void run(unsigned x, hipStream_t stream, void** args) const {
    const auto code = hipModuleLaunchKernel(function, x, y, z, threads, 1, 1, shared, stream, args, nullptr);
    TORCH_CHECK(code == hipSuccess, "MegaMHC Shifted submit failed: ", hipGetErrorString(code));
  }
};

using Ptr = uintptr_t;
using Inputs = std::array<const at::Tensor*, 9>;

// Offset views can be backed by much larger storage than their visible shape.
bool address(const at::Tensor& t, Ptr& ptr) {
  if (!t.has_storage() || t.storage().nbytes() > INT32_MAX) return false;
  ptr = reinterpret_cast<Ptr>(t.const_data_ptr());
  return ptr && !(ptr & 15);
}

bool validate(const py::tuple& tensors, int device, Inputs& in, std::array<Ptr, 9>& ptrs) {
  if (tensors.size() != in.size()) return false;
  constexpr auto B = at::kBFloat16;
  constexpr auto F = at::kFloat;
  constexpr std::array<at::ScalarType, 9> types{B, B, F, F, F, B, F, F, F};
  for (size_t i = 0; i < in.size(); ++i) {
    auto* obj = tensors[i].ptr();
    if (!THPVariable_CheckExact(obj)) return false;
    const auto& t = THPVariable_Unpack(obj);
    if (!t.is_cuda() || t.get_device() != device || t.layout() != at::kStrided ||
        t.scalar_type() != types[i] || !t.is_contiguous() || !address(t, ptrs[i])) {
      return false;
    }
    in[i] = &t;
  }
  const auto& [x, residual, post, comb, pre, weight, fn, scale, base] = in;
  if (x->dim() != 2 || x->size(1) != H) return false;
  const auto n = x->size(0);
  return n > 0 && n <= INT32_MAX / K && residual->sizes() == at::IntArrayRef({n, HC, H}) &&
         (post->sizes() == at::IntArrayRef({n, HC}) || post->sizes() == at::IntArrayRef({n, HC, 1})) &&
         comb->sizes() == at::IntArrayRef({n, HC, HC}) && pre->sizes() == at::IntArrayRef({n, HC}) &&
         weight->sizes() == at::IntArrayRef({H}) && fn->sizes() == at::IntArrayRef({LOGITS, K}) &&
         scale->sizes() == at::IntArrayRef({3}) && base->sizes() == at::IntArrayRef({LOGITS});
}

struct Plan {
  const pid_t pid = getpid();
  Kernel post, mix;
  std::optional<Kernel> project;
  int device, splits, block_m;
  uint64_t calls = 0;  // Accessed under the GIL.

  Plan(const py::tuple& first, const py::object& second, const py::tuple& last, int dev, int parts, int bm)
      : post(first), mix(last), device(dev), splits(parts), block_m(bm) {
    TORCH_CHECK(device >= 0 && splits > 0 && splits <= INT32_MAX / LOGITS && block_m >= 0);
    if (!second.is_none()) project.emplace(second.cast<py::tuple>());
    TORCH_CHECK(project.has_value() == (block_m > 0));
    TORCH_CHECK(project ? project->y == static_cast<unsigned>(splits) : post.y == static_cast<unsigned>(splits));
  }

  py::object submit(const py::tuple& inputs) {
    Inputs in;
    std::array<Ptr, 9> ptrs;
    if (pid != getpid() || !validate(inputs, device, in, ptrs)) return py::none();
    int current;
    void* raw;
    if (hipGetDevice(&current) != hipSuccess || current != device ||
        aoti_torch_get_current_cuda_stream(device, &raw)) {
      return py::none();
    }
    auto stream = static_cast<hipStream_t>(raw);
    hipStreamCaptureStatus status;
    if (hipStreamIsCapturing(stream, &status) != hipSuccess || status != hipStreamCaptureStatusNone) {
      return py::none();
    }

    // Allocate on the current stream. No output, scratch or live address belongs to the plan.
    const auto rows = in[0]->size(0);
    const int64_t stats_width = post.y == 1 ? 1 : 2 * post.y;
    int32_t width = static_cast<int32_t>(splits * LOGITS);
    auto updated = at::empty_like(*in[1]);
    auto layer = at::empty_like(*in[0]);
    auto aux = at::empty({0, H}, in[0]->options());
    auto post_out = at::empty({rows, HC, 1}, in[4]->options());
    auto comb_out = at::empty_like(*in[3]);
    auto next_pre = at::empty_like(*in[4]);
    auto scratch = at::empty({rows * (width + stats_width)}, in[4]->options());

    Ptr u, y, tmp, np, po, co;
    if (!address(updated, u) || !address(layer, y) || !address(scratch, tmp) ||
        !address(next_pre, np) || !address(post_out, po) || !address(comb_out, co)) {
      return py::none();
    }
    auto& [x, residual, p, c, pre, weight, fn, scale, base] = ptrs;
    int32_t n = static_cast<int32_t>(rows);
    // Preserve the HCU launcher's two implicit null scratch arguments in addition to our own workspace.
    Ptr global = 0, profile = 0;
    void* first[] = {&x, &residual, &p, &c, &pre, &weight, &u, &y, &tmp, &fn, &width, &global, &profile};
    void* second[] = {&u, &fn, &tmp, &n, &global, &profile};
    void* last[] = {&tmp, &scale, &base, &np, &po, &co, &y, &weight, &n, &global, &profile};

    // Returning None is legal only before the first submission. Propagate all errors from here on.
    post.run(n, stream, first);
    if (project) project->run(1 + (n - 1) / block_m, stream, second);
    mix.run(n, stream, last);
    ++calls;
    py::tuple result(6);
    size_t i = 0;
    for (auto* t : {&updated, &post_out, &comb_out, &layer, &next_pre, &aux}) {
      auto* wrapped = THPVariable_Wrap(std::move(*t));
      if (!wrapped) throw py::error_already_set();
      PyTuple_SET_ITEM(result.ptr(), i++, wrapped);
    }
    return result;
  }
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<Plan>(m, "Plan", py::module_local())
      .def(py::init<const py::tuple&, const py::object&, const py::tuple&, int, int, int>())
      .def("__call__", &Plan::submit)
      .def_readonly("calls", &Plan::calls);
}
