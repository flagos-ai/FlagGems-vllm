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

#include <ATen/hip/EmptyTensor.h>
#include <flag_gems/backend_utils.h>
#include <pybind11/stl.h>
#include <torch/csrc/autograd/python_variable.h>
#include <triton_jit/triton_jit_function.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace flaggems_vllm::hcu {
namespace {
using triton_jit::CompileOptions;
using triton_jit::TritonJITFunction;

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
  int end, tiles, splits, block_s, block_t, bm, bk;
  bool split_outputs;
  CompileOptions projection;
};

// Deduplicate signatures only during preparation. TritonJITFunction owns
// compiled kernels and binds live arguments on the current stream.
struct Preload {
  int device;
  std::set<
      std::tuple<const TritonJITFunction*, std::string, int, int, decltype(CompileOptions::extra)>>
      seen;
};

template <typename... Args>
void invoke(Preload* preload, const TritonJITFunction& fn, hipStream_t stream, unsigned x, unsigned y,
            unsigned z, const CompileOptions& opts, const Args&... args) {
  if (!preload) {
    fn(stream, x, y, z, opts, args...);
    return;
  }

  const auto& sig = fn.get_static_sig();
  TORCH_CHECK(sig.num_args == int(sizeof...(Args)), "HCU kernel signature mismatch");
  triton_jit::ParameterBuffer buf;
  c10::SmallVector<std::string> tokens;
  triton_jit::ArgHandle handler{sig, buf, tokens, 0};
  (handler.handle_arg(args), ...);
  auto key = triton_jit::join_sig(tokens);
  if (preload->seen.emplace(&fn, key, opts.num_warps, opts.num_stages, opts.extra).second) {
    fn.prepare(key, opts, preload->device, stream);
    TORCH_CHECK(fn.is_prepared(key, opts, preload->device), "HCU kernel preload failed");
  }
}

struct Runner {
  const pid_t pid = getpid();
  const int device;
  const bool tle;
  const TritonJITFunction& post;
  const TritonJITFunction& project;
  const TritonJITFunction& mix;
  size_t prepared = 0;
  std::array<std::vector<Schedule>, 2> schedules;
  // Observed from Python under the GIL. Count only complete submissions.
  uint64_t calls = 0;
  uint64_t projected = 0;
  uint64_t mega_calls = 0;

  static const TritonJITFunction& lookup(const std::string& file, const char* name) {
    TORCH_CHECK(!triton_jit::is_frozen(), "HCU JIT preparation requires an unfrozen runtime");
    return TritonJITFunction::get_instance(file, name);
  }

  Runner(const std::string& file, int device, bool tle, const py::tuple& tables)
      : device(device),
        tle(tle),
        post(lookup(file, "_mega_mhc_shifted_post_norm_kernel")),
        project(lookup(file, "_mega_mhc_shifted_project_kernel")),
        mix(lookup(file, "_mega_mhc_shifted_mix_kernel")) {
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
        schedules[i].push_back({end, tiles, splits, bs, bt, bm, bk, bool(split),
                                CompileOptions{warps, 1, {{"kpack", "2"}}}});
      }
    }
  }

  // Share one argument list between prepare and submit. The placeholders
  // used during preparation match the dtype, alignment and range of live tensors.
  void dispatch(Preload* prep, hipStream_t stream, const Schedule& p, bool mega, int n,
                const Inputs& in, const at::Tensor& updated, const at::Tensor& layer,
                const at::Tensor& scratch, const at::Tensor& next_pre, const at::Tensor& post_out,
                const at::Tensor& comb_out) const {
    const auto& [x, r, po, c, pre, weight, fn, scale, base] = in;
    const bool direct = !p.bm;
    const int norm_block = 512;
    const int block = p.tiles > 1 ? H / p.tiles : 1024;
    const int norm_tiles = p.tiles > 1 ? H / norm_block : 0;
    static const CompileOptions mix_opts{1, 1, {}};
    static const CompileOptions tiled{1, 1, {{"enable_fp_fusion", "false"}}};
    static const CompileOptions full{8, 1, {{"enable_fp_fusion", "false"}}};
    invoke(prep, post, stream, n, p.tiles, direct ? 3 : 1, p.tiles > 1 ? tiled : full, *x, *r, *po, *c,
           *pre, *weight, updated, layer, scratch, *fn, int(p.splits * LOGITS), false, H, direct,
           1e-20, block, mega, p.tiles);
    if (!direct) {
      invoke(prep, project, stream, 1 + (n - 1) / p.bm, p.splits, 1, p.projection, updated, *fn,
             scratch, n, false, K, p.splits, p.bm, p.bk);
    }
    invoke(prep, mix, stream, n, (p.split_outputs ? 2 : 1) + norm_tiles, 1, mix_opts, scratch, *scale,
           *base, next_pre, post_out, comb_out, layer, *weight, n, false, K, p.splits, p.block_s,
           1e-20, 1e-6, 1e-6, 2.0, 20, tle, p.split_outputs, p.tiles, p.block_t, norm_block, 1e-20);
  }

  size_t prepare() {
    TORCH_CHECK(pid == getpid() && triton_jit::HcuBackend::get_device_index() == device,
                "Select the worker device before preparing mHC");
    if (prepared) return prepared;
    auto stream = flag_gems::backend::getRawStream(flag_gems::backend::getCurrentStream());
    TORCH_CHECK(!triton_jit::is_frozen() && !triton_jit::stream_is_capturing(stream),
                "HCU JIT preparation requires an unfrozen, non-capturing stream");
    const auto opts = at::TensorOptions().device(at::kCUDA, device);
    auto b = at::empty({1}, opts.dtype(at::kBFloat16));
    auto f = at::empty({1}, opts.dtype(at::kFloat));
    TORCH_CHECK(supported(b) && supported(f), "Unsupported mHC placeholder storage");
    Inputs in{&b, &b, &f, &f, &f, &b, &f, &f, &f};
    Preload prep{device, {}};
    for (int mega = 0; mega < 2; ++mega)
      for (const auto& p : schedules[mega])
        dispatch(&prep, stream, p, mega, p.end, in, b, b, f, f, f, f);
    prepared = prep.seen.size();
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
    dispatch(nullptr, stream, p, mega, rows, in, updated, layer, scratch, next_pre, post_out,
             comb_out);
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
