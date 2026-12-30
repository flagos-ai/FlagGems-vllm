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

#include "../../jit.h"
#include <ATen/hip/EmptyTensor.h>

#include <pybind11/stl.h>
#include <torch/csrc/autograd/python_variable.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <climits>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace flaggems_vllm::hcu {
namespace {

constexpr int64_t H = 5120;
constexpr int64_t HC = 4;
constexpr int64_t K = HC * H;
constexpr int64_t LOGITS = HC * (HC + 2);

using Inputs = std::array<const at::Tensor*, 9>;

// Offset views can be backed by much larger storage than their visible shape.
bool supported(const at::Tensor& t) {
  if (!t.has_storage() || t.storage().nbytes() > INT32_MAX) return false;
  const auto ptr = reinterpret_cast<uintptr_t>(t.const_data_ptr());
  return ptr && !(ptr & 15);
}

bool validate(const py::tuple& tensors, int device, Inputs& in) {
  if (tensors.size() != in.size()) return false;
  constexpr auto B = at::kBFloat16;
  constexpr auto F = at::kFloat;
  constexpr std::array<at::ScalarType, 9> types{B, B, F, F, F, B, F, F, F};
  for (size_t i = 0; i < in.size(); ++i) {
    auto* obj = tensors[i].ptr();
    if (!THPVariable_CheckExact(obj)) return false;
    const auto& t = THPVariable_Unpack(obj);
    if (!t.is_cuda() || t.get_device() != device || t.layout() != at::kStrided ||
        t.scalar_type() != types[i] || !t.is_contiguous() || !supported(t)) {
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

// Row intervals come from the same work-per-CU policy as the Python path.
struct Schedule {
  int end, tiles, splits, block_s, block_t, bm, bk, warps;
  bool split_outputs;
  Kernel post, project, mix;
};

struct Runner {
  const pid_t pid = getpid();
  const int device;
  const bool tle;
  const std::string file;
  size_t prepared = 0;
  std::array<std::vector<Schedule>, 2> schedules;
  // Observed from Python under the GIL. Count only complete submissions.
  uint64_t calls = 0;
  uint64_t projected = 0;
  uint64_t mega_calls = 0;

  Runner(const std::string& file, int device, bool tle, const py::tuple& tables)
      : device(device), tle(tle), file(file) {
    TORCH_CHECK(tables.size() == schedules.size(), "Expected both mHC rounding modes");
    for (size_t i = 0; i < schedules.size(); ++i) {
      for (auto row : tables[i]) {
        auto [end, tiles, splits, bs, bt, bm, bk, warps, split] = row.cast<std::array<int, 9>>();
        TORCH_CHECK(
            end > 0 && end <= INT32_MAX / (K * 2) && tiles > 0 && splits > 0 && tiles <= H &&
                splits <= K && H % tiles == 0 && bs > 0 && bt >= tiles &&
                (schedules[i].empty() || schedules[i].back().end < end) &&
                (bm ? (bm > 0 && bk > 0 && warps > 0 && K % splits == 0 && (K / splits) % bk == 0)
                    : tiles == splits),
            "Invalid mHC schedule");
        schedules[i].push_back({end, tiles, splits, bs, bt, bm, bk, warps, bool(split)});
      }
    }
  }

  size_t prepare() {
    TORCH_CHECK(pid == getpid() && triton_jit::HcuBackend::get_device_index() == device,
                "Select the worker device before preparing mHC");
    if (prepared) return prepared;
    auto stream = flag_gems::backend::getRawStream(flag_gems::backend::getCurrentStream());
    Preload prep(file, device, stream);
    const auto opts = at::TensorOptions().device(at::kCUDA, device);
    auto b = at::empty({1}, opts.dtype(at::kBFloat16));
    auto f = at::empty({1}, opts.dtype(at::kFloat));
    TORCH_CHECK(supported(b) && supported(f), "Unsupported mHC placeholder storage");
    // All runtime integers are do_not_specialize. Placeholder tensors
    // carry only the dtype, alignment and storage range of eligible calls.
    for (int mode = 0; mode < 2; ++mode) {
      for (auto& p : schedules[mode]) {
        const bool direct = !p.bm;
        const int block = p.tiles > 1 ? H / p.tiles : 1024;
        p.post = prep.bind("_mega_mhc_shifted_post_norm_kernel",
                           {p.tiles > 1 ? 1 : 8, 1, {{"enable_fp_fusion", "false"}}}, b, b, f, f, f, b,
                           b, b, f, f, int(p.splits * LOGITS), false, H, direct, 1e-20, block,
                           bool(mode), p.tiles);
        if (!direct) {
          p.project = prep.bind("_mega_mhc_shifted_project_kernel", {p.warps, 1, {{"kpack", "2"}}}, b,
                                f, f, p.end, false, K, p.splits, p.bm, p.bk);
        }
        p.mix = prep.bind("_mega_mhc_shifted_mix_kernel", {1, 1, {}}, f, f, f, f, f, f, b, b, p.end,
                          false, K, p.splits, p.block_s, 1e-20, 1e-6, 1e-6, 2.0, 20, tle,
                          p.split_outputs, p.tiles, p.block_t, 512, 1e-20);
      }
    }
    prepared = prep.size();
    return prepared;
  }

  py::object submit(const py::tuple& inputs, bool mega) {
    Inputs in;
    if (pid != getpid() || !validate(inputs, device, in) ||
        device != triton_jit::HcuBackend::get_device_index())
      return py::none();
    auto stream = flag_gems::backend::getRawStream(flag_gems::backend::getCurrentStream());
    if (triton_jit::stream_is_capturing(stream)) return py::none();

    TORCH_CHECK(prepared, "Call prepare() before submission");
    const int rows = in[0]->size(0);
    const auto& table = schedules[mega];
    auto it = std::lower_bound(table.begin(), table.end(), rows,
                               [](const Schedule& p, int n) { return p.end < n; });
    if (it == table.end()) return py::none();
    const auto& p = *it;
    const int64_t stats_width = p.tiles == 1 ? 1 : 2 * p.tiles;
    const int64_t width = p.splits * LOGITS;
    // Exact, contiguous HCU tensors were checked above. Use ATen's typed
    // device factory to avoid redispatching each independent allocation.
    const auto alloc = [this](at::IntArrayRef shape, at::ScalarType type) {
      return at::Tensor(at::detail::empty_cuda(shape, type, at::Device(at::kCUDA, device),
                                               at::MemoryFormat::Contiguous));
    };
    auto updated = alloc(in[1]->sizes(), at::kBFloat16);
    auto layer = alloc(in[0]->sizes(), at::kBFloat16);
    auto aux = alloc({0, H}, at::kBFloat16);
    auto post_out = alloc({rows, HC, 1}, at::kFloat);
    auto comb_out = alloc(in[3]->sizes(), at::kFloat);
    auto next_pre = alloc(in[4]->sizes(), at::kFloat);
    auto scratch = alloc({rows * (width + stats_width)}, at::kFloat);

    for (auto* t : {&updated, &layer, &scratch, &next_pre, &post_out, &comb_out})
      if (!supported(*t)) return py::none();

    // A launch error must propagate. Retrying after Post would run it twice.
    const auto& [x, r, po, c, pre, weight, fn, scale, base] = in;
    p.post->launch(stream, rows, p.tiles, p.bm ? 1 : 3, *x, *r, *po, *c, *pre, *weight, updated, layer,
                   scratch, *fn, int(width));
    if (p.project) {
      p.project->launch(stream, 1 + (rows - 1) / p.bm, p.splits, 1, updated, *fn, scratch, rows);
    }
    const int groups = (p.split_outputs ? 2 : 1) + (p.tiles > 1 ? H / 512 : 0);
    p.mix->launch(stream, rows, groups, 1, scratch, *scale, *base, next_pre, post_out, comb_out, layer,
                  *weight, rows);
    projected += (p.bm != 0);
    mega_calls += mega;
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

void bind_mega_mhc_shifted(py::module_& m) {
  py::class_<Runner>(m, "_MegaMHCShifted", py::module_local())
      .def(py::init<const std::string&, int, bool, const py::tuple&>())
      .def("prepare", &Runner::prepare)
      .def("__call__", &Runner::submit)
      .def_readonly("device", &Runner::device)
      .def_readonly("calls", &Runner::calls)
      .def_readonly("projected", &Runner::projected)
      .def_readonly("mega_calls", &Runner::mega_calls);
}
}  // namespace flaggems_vllm::hcu
