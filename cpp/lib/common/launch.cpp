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

#include "dispatch.h"
#include <unordered_map>
#include <unordered_set>

#if defined(BACKEND_MUSA) || defined(BACKEND_IX)
namespace fgv {
// This libtriton_jit version does not have ScopedFreeze. Refuse a cold
// function before get_instance and a cold binary before launch_with_raw_args.
// Keep signatures, never tensor addresses, on the calling thread.
struct GpuKernel {
  const triton_jit::TritonJITFunction* function;
  std::unordered_set<std::string> warmed;
};

GpuKernel& lookup_gpu_kernel(const std::string& source, const char* name, bool capturing) {
  thread_local std::unordered_map<std::string, GpuKernel> kernels;
  auto key = source + ":" + name;
  auto it = kernels.find(key);
  if (it != kernels.end()) return it->second;
  TORCH_CHECK(!capturing, "Warm up the GPU kernel before graph capture: ", name);
  auto& fn = triton_jit::TritonJITFunction::get_instance(source, name);
  return kernels.emplace(std::move(key), GpuKernel{&fn, {}}).first->second;
}

const triton_jit::StaticSignature& static_signature(const GpuKernel& kernel) {
  return kernel.function->get_static_sig();
}

void launch_gpu(GpuKernel& kernel, flag_gems::backend::RawStreamType stream, bool capturing,
                int device, int x, int y, int z, int warps, int stages,
                const std::string& signature, void** args, size_t count) {
  auto key = fmt::format("{}:{}:{}:{}", device, warps, stages, signature);
  const bool warm = kernel.warmed.contains(key);
  TORCH_CHECK(!capturing || warm, "Warm up this GPU specialization before graph capture");
  kernel.function->launch_with_raw_args(stream, x, y, z, warps, stages, signature, args, count);
  if (!warm) kernel.warmed.insert(std::move(key));
}
}  // namespace fgv
#endif
