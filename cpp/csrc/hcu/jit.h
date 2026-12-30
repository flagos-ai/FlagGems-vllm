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

#include <flag_gems/backend_utils.h>
#include <pybind11/stl.h>
#include <triton_jit/triton_jit_function.h>

#include <array>
#include <map>
#include <memory>
#include <string>
#include <tuple>

namespace flaggems_vllm::hcu {

// LibTritonJIT's typed operator() derives the signature on every call. For
// schedules with a fixed argument contract, prepare that signature once and
// use the public TritonKernel interface, including its normal launch hooks.
class PreparedKernel {
  triton_jit::TritonKernel kernel_;
  std::string signature_;
  int warps_;
  size_t runtime_;
  // Follow the two trailing scratch slots used by the installed HCU JIT.
  // Only these constant null arguments persist across calls.
  triton_jit::ParameterBuffer suffix_;
  c10::SmallVector<void*> tail_;

  static const void* value(const at::Tensor& t) { return t.const_data_ptr(); }
  static int32_t value(int32_t i) { return i; }

 public:
  PreparedKernel(const std::string& dir, const char* name, std::string signature, int warps,
                 size_t runtime, hipStream_t stream)
      : kernel_(dir, name), signature_(std::move(signature)), warps_(warps), runtime_(runtime) {
    triton_jit::StaticSignature empty{};
    c10::SmallVector<std::string> unused;
    triton_jit::ArgHandle handler{empty, suffix_, unused, 0};
    handler.append_global_scratch();
    handler.append_global_scratch();
    tail_ = suffix_.get_ptrs();
    kernel_.prepare(stream);
  }

  PreparedKernel(const PreparedKernel&) = delete;
  PreparedKernel& operator=(const PreparedKernel&) = delete;

  template <typename... Args>
  void launch(hipStream_t stream, unsigned x, unsigned y, unsigned z, const Args&... args) const {
    TORCH_CHECK(runtime_ == sizeof...(Args), "Unexpected HCU runtime argument count");
    // All addresses and scalars are local to this submission. A launch
    // hook may itself dispatch a kernel on the same thread.
    auto values = std::make_tuple(value(args)...);
    std::apply(
        [&](auto&... item) {
          std::array<void*, sizeof...(Args) + 2> ptrs{&item..., tail_[0], tail_[1]};
          kernel_.launch_with_signature(x, y, z, warps_, stream, ptrs.data(), signature_, ptrs.size());
        },
        values);
  }
};

using Kernel = std::shared_ptr<PreparedKernel>;

class Preload {
  const std::string file_;
  int device_;
  hipStream_t stream_;
  std::map<std::tuple<std::string, std::string, int, int, decltype(triton_jit::CompileOptions::extra)>,
           Kernel>
      kernels_;

 public:
  Preload(const std::string& file, int device, hipStream_t stream)
      : file_(file), device_(device), stream_(stream) {
    TORCH_CHECK(!triton_jit::is_frozen() && !triton_jit::stream_is_capturing(stream),
                "HCU JIT preparation requires an unfrozen, non-capturing stream");
  }
  size_t size() const { return kernels_.size(); }

  template <typename... Args>
  Kernel bind(const char* name, const triton_jit::CompileOptions& opts, const Args&... args) {
    const auto& fn = triton_jit::TritonJITFunction::get_instance(file_, name);
    const auto& sig = fn.get_static_sig();
    TORCH_CHECK(sig.num_args == int(sizeof...(Args)), "HCU signature mismatch: ", name);
    triton_jit::ParameterBuffer buf;
    c10::SmallVector<std::string> tokens;
    triton_jit::ArgHandle handler{sig, buf, tokens, 0};
    (handler.handle_arg(args), ...);
    // This fast path accepts a flat runtime prefix of pointers and
    // unspecialized int32 scalars, followed by compile-time constants.
    for (int i = 0; i < sig.num_args; ++i) {
      TORCH_CHECK((sig.at(i) == triton_jit::ArgType::CONSTEXPR) == (i >= int(buf.size())),
                  "Unexpected HCU argument layout for ", name);
    }
    auto signature = triton_jit::join_sig(tokens);
    auto& result = kernels_[{name, signature, opts.num_warps, opts.num_stages, opts.extra}];
    if (!result) {
      // Use the same compiler/cache as TritonJITFunction::get_kernel. Its
      // raw-argument overload cannot pass backend options like kpack.
      auto compile = pybind11::module_::import("standalone_compile").attr("compile_a_kernel");
      auto dir = compile(file_, name, signature, opts.num_warps, opts.num_stages, device_, opts.extra)
                     .cast<std::string>();
      result =
          std::make_shared<PreparedKernel>(dir, name, signature, opts.num_warps, buf.size(), stream_);
    }
    return result;
  }
};
}  // namespace flaggems_vllm::hcu
