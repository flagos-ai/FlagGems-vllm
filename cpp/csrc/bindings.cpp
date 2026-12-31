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

#ifdef FGV_WITH_WRAPPERS
#include "dispatch.h"
#endif
#include <flag_gems/backend_utils.h>
#include <torch/extension.h>
#include <triton_jit/triton_jit_function.h>

#include <cstdint>
#include <string>

#if defined(BACKEND_HCU)
namespace flaggems_vllm::hcu {
void bind_mega_mhc_shifted(pybind11::module_& m);
}
#endif

namespace {
std::uintptr_t current_stream(const at::Tensor& input) {
  flag_gems::backend::checkDeviceType(input, "input");
  const c10::DeviceGuard guard(input.device());
  auto stream = flag_gems::backend::getCurrentStream(input.device());
  return reinterpret_cast<std::uintptr_t>(flag_gems::backend::getRawStream(stream));
}

std::uintptr_t smoke_copy(const at::Tensor& src,
                          at::Tensor& dst,
                          const std::string& kernel_path) {
  flag_gems::backend::checkDeviceType(src, "src");
  flag_gems::backend::checkDeviceType(dst, "dst");
  TORCH_CHECK(src.device() == dst.device(), "src and dst must share a device");
  TORCH_CHECK(src.is_contiguous() && dst.is_contiguous(),
              "src and dst must be contiguous");
  TORCH_CHECK(src.scalar_type() == at::kFloat && dst.scalar_type() == at::kFloat,
              "src and dst must be float32");
  const int64_t n = src.numel();
  TORCH_CHECK(n == dst.numel() && n > 0 && n <= 64, "numel must be in 1..64");

  const c10::DeviceGuard guard(src.device());
  auto stream = flag_gems::backend::getCurrentStream(src.device());
  auto raw_stream = flag_gems::backend::getRawStream(stream);
  const auto& fn =
      triton_jit::TritonJITFunction::get_instance(kernel_path, "_smoke_copy_kernel");
  constexpr int64_t kBlockSize = 64;
  fn(raw_stream,
     /*grid_x=*/1U,
     /*grid_y=*/1U,
     /*grid_z=*/1U,
     /*num_warps=*/4U,
     /*num_stages=*/1U,
     src,
     dst,
     n,
     kBlockSize);
  return reinterpret_cast<std::uintptr_t>(raw_stream);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#if defined(BACKEND_CUDA)
  m.attr("backend") = "CUDA";
#elif defined(BACKEND_HCU)
  m.attr("backend") = "HCU";
  flaggems_vllm::hcu::bind_mega_mhc_shifted(m);
  pybind11::class_<triton_jit::ScopedFreeze>(m, "_ScopedFreeze", pybind11::module_local())
      .def(pybind11::init<>());
#elif defined(BACKEND_IX)
  m.attr("backend") = "IX";
#elif defined(BACKEND_MUSA)
  m.attr("backend") = "MUSA";
#elif defined(BACKEND_NPU)
  m.attr("backend") = "NPU";
#elif defined(BACKEND_MLU)
  m.attr("backend") = "MLU";
#else
#error "Missing FlagGems-vllm backend"
#endif
#ifdef _GLIBCXX_USE_CXX11_ABI
  constexpr int abi = _GLIBCXX_USE_CXX11_ABI;
  const auto torch_c = pybind11::module_::import("torch").attr("_C");
  if (torch_c.attr("_GLIBCXX_USE_CXX11_ABI").cast<bool>() != static_cast<bool>(abi)) {
    throw pybind11::import_error("FlagGems-vllm extension and Torch C++ ABI mismatch");
  }
  m.attr("cxx11_abi") = abi;
#endif
#ifdef FGV_WITH_WRAPPERS
  fgv::bind_ops(m);
#endif
  m.def("_jit_script_dir", [] { return triton_jit::get_script_dir().string(); });
  m.def("_current_stream", &current_stream, pybind11::arg("input"));
  m.def("_smoke_copy",
        &smoke_copy,
        pybind11::arg("src"),
        pybind11::arg("dst"),
        pybind11::arg("kernel_path"));
}
