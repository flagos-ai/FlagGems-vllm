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

#pragma once
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <flag_gems/backend_utils.h>
#include <triton_jit/triton_jit_function.h>
#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <vector>
#include <bit>
#include <cmath>

namespace fgv {
namespace py = pybind11;
using T = at::Tensor;
using Obj = py::object;

struct Platform {
  static bool accepts(const T& t) {
#if defined(BACKEND_CUDA) || defined(BACKEND_IX)
    return t.is_cuda();
#elif defined(BACKEND_MLU) || defined(BACKEND_MUSA) || defined(BACKEND_NPU)
    return t.is_privateuseone();
#else
#error "Unsupported backend"
#endif
  }
  static constexpr int max_grid_x(int warps) {
#if defined(BACKEND_MLU)
    return 65535 / warps;
#elif defined(BACKEND_CUDA) || defined(BACKEND_IX)
    return std::numeric_limits<int>::max();
#else
    return 65535;
#endif
  }
  static constexpr int max_grid_yz = 65535;
  static bool split_short_grid(int rows) {
#if defined(BACKEND_MLU)
    // Avoid promotion of short four-row grids by the MLU compiler.
    return rows % 4 == 0 && rows <= 64;
#else
    return false;
#endif
  }
};

// Some kernels can be promoted to a four-warp launch.
inline constexpr int kMaxGridX = Platform::max_grid_x(4);
inline constexpr const char* kAdapters = "flaggems_vllm_cpp.adapters";
enum class Input { Dense, Pitched, ReadOnlyStrided };

struct Metadata {
  std::string source, auxiliary;
#if defined(BACKEND_MUSA) || defined(BACKEND_IX)
  bool has_tle = false;
  int fp8_format = -1;
#endif
  Obj tensor_type, parameter_type;
  Obj fp32, fp16, bf16, e4m3, default_dtype;
  Obj debug_enabled, debug_level, debug, debug_message;
};

struct Unsupported {};
inline void require(bool condition) {
  if (!condition) throw Unsupported{};
}
inline int divup(int64_t n, int tile) { return (n + tile - 1) / tile; }
inline int pow2(int n) { return std::bit_ceil(static_cast<unsigned>(n)); }
inline bool index_type(const T& t) {
  return t.scalar_type() == at::kInt || t.scalar_type() == at::kLong;
}
inline bool floats(const T& x) {
  return x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf ||
         x.scalar_type() == at::kFloat;
}
inline bool narrow(const T& x) {
  return x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf;
}
inline bool shape(const T& x, at::IntArrayRef sizes) { return x.sizes().equals(sizes); }
inline bool separate(const T& x, const T& y) {
  // Fast paths below accept dense contiguous buffers only.
  const auto a = reinterpret_cast<uintptr_t>(x.data_ptr());
  const auto b = reinterpret_cast<uintptr_t>(y.data_ptr());
  return a < b ? b - a >= x.nbytes() : a - b >= y.nbytes();
}

#if defined(BACKEND_MUSA) || defined(BACKEND_IX)
struct GpuKernel;
GpuKernel& lookup_gpu_kernel(const std::string& source, const char* name, bool capturing);
const triton_jit::StaticSignature& static_signature(const GpuKernel& kernel);
void launch_gpu(GpuKernel& kernel, flag_gems::backend::RawStreamType stream, bool capturing,
                int device, int x, int y, int z, int warps, int stages,
                const std::string& signature, void** args, size_t count);
#endif

struct Call {
  const Metadata& meta;
  const std::vector<Obj>& defaults;
  std::array<py::handle, 32> args{};
  T first;
  unsigned launches = 0;
  bool fuse = true;
  flag_gems::backend::RawStreamType stream{};
#if defined(BACKEND_IX) || defined(BACKEND_MUSA)
  int warps = 4, stages = 2;
  bool capturing = false;
#endif
  bool auxiliary = false;
  void use_aux() { auxiliary = true; }
  void use_original() { auxiliary = false; }

  bool none(int i) const { return !args[i] || args[i].is_none(); }
  int number(int i, int lo, int hi) const {
    require(args[i] && PyLong_CheckExact(args[i].ptr()));
    int overflow = 0;
    auto n = PyLong_AsLongAndOverflow(args[i].ptr(), &overflow);
    require(!overflow && n >= lo && n <= hi);
    return static_cast<int>(n);
  }
  float scalar(int i) const {
    require(args[i] && PyFloat_CheckExact(args[i].ptr()));
    auto f = PyFloat_AS_DOUBLE(args[i].ptr());
    require(std::isfinite(f) && std::abs(f) <= std::numeric_limits<float>::max());
    return static_cast<float>(f);
  }
  bool boolean(int i) const {
    require(args[i] && PyBool_Check(args[i].ptr()));
    return args[i].ptr() == Py_True;
  }
  // Only a known read-only weight slot may accept a frozen nn.Parameter.
  T weight(int i, int rank) const { return tensor(i, rank, true); }
  T tensor(int i, int rank = -1, bool weight_slot = false, Input input = Input::Dense) const {
    auto a = args[i];
    require(a && (py::type::of(a).is(meta.tensor_type) ||
                  (weight_slot && py::type::of(a).is(meta.parameter_type))));
    auto t = a.cast<T>();
    require(Platform::accepts(t) && (!first.defined() || first.device() == t.device()) &&
            t.layout() == at::kStrided && !t.is_nested() && !t.requires_grad() && !t.is_neg() &&
            !t.is_conj() && t.dim() <= 8 && (rank < 0 || rank == t.dim()));
    if (input == Input::ReadOnlyStrided) return t;
    require(t.numel() > 0 && t.numel() < (1LL << 30));
    // Only grouped routing passes the row pitch to its read-only score load.
    require(t.is_contiguous() ||
            (input == Input::Pitched && t.dim() == 2 && t.stride(1) == 1 &&
             t.stride(0) >= t.size(1) && t.stride(0) <= (1LL << 30) / t.size(0)));
    return t;
  }
  template <int MaxX = kMaxGridX, typename... Args>
  void run(const char* name, int x, int y, int z, Args... params) {
    require(x > 0 && x <= MaxX && y > 0 && y <= Platform::max_grid_yz && z > 0 &&
            z <= Platform::max_grid_yz);
#if defined(BACKEND_IX) || defined(BACKEND_MUSA)
    auto& kernel = lookup_gpu_kernel(auxiliary ? meta.auxiliary : meta.source, name, capturing);
    const auto& spec = static_signature(kernel);
    TORCH_CHECK(spec.num_args == sizeof...(params), "GPU argument count mismatch: ", name);
    triton_jit::ParameterBuffer buffer;
    buffer.reserve(spec.num_args);
    c10::SmallVector<std::string> types;
    types.reserve(spec.num_args);
    triton_jit::ArgHandle handler{spec, buffer, types, 0};
    (handler.handle_arg(params), ...);
    // The paired IX and MUSA JIT launch ABI appends two scratch pointers.
    handler.append_global_scratch();
    handler.append_global_scratch();
    auto pointers = buffer.get_ptrs();
    ++launches;
    launch_gpu(kernel, stream, capturing, first.device().index(), x, y, z, warps, stages,
               triton_jit::join_sig(types), pointers.data(), pointers.size());
#else
    const auto& kernel = triton_jit::TritonJITFunction::get_instance(
        auxiliary ? meta.auxiliary : meta.source, name);
    ++launches;
    triton_jit::CompileOptions options{1, 1, {}};
    if (!fuse) options.extra["enable_fp_fusion"] = "false";
    kernel(stream, x, y, z, options, params...);
#endif
  }
};
using Wrapper = Obj (*)(Call&);
void bind(py::module_& m, const char* op, Wrapper wrapper, const char* module = nullptr,
          const char* auxiliary = nullptr, Input input = Input::Dense);
void bind_ops(py::module_& m);
#if defined(BACKEND_IX) || defined(BACKEND_MUSA)
// The public Python entry can delegate to a different Triton module.
// Resolve both once, before installing any public wrapper.
struct Binding {
  std::string entry;
  std::string kernel;
  const char* adapter;
};
void resolve_vendor(const std::string& name, Binding& binding);
void bind_vendor(py::module_& m);
void launch_moe(Call&, const T&, const T&, int, int, int);
void launch_qkv(Call&, const T&, const T&, const T&, const T&, const T&, const T&, float);
void bind_gpu(py::module_& m);
#endif
void bind_cast(py::module_& m);
#if defined(BACKEND_MLU)
void bind_mlu_routing(py::module_& m);
void bind_mlu_sampling(py::module_& m);
#endif
void bind_attention(py::module_& m);
void bind_routing(py::module_& m);
void bind_decode(py::module_& m);
void bind_sequence(py::module_& m);
void bind_dense(py::module_& m);
}  // namespace fgv
