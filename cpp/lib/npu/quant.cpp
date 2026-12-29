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
namespace fgv {
namespace {
Obj quant(Call& c) {
  auto x = c.tensor(0, 2);
  int group = c.number(1, 16, 256), m = x.size(0), d = x.size(1);
  float eps = c.scalar(2);
  auto format = c.none(3) ? py::handle(c.meta.default_dtype) : c.args[3];
  require(floats(x) && group <= d && d % group == 0 && std::has_single_bit(unsigned(group)) &&
          x.stride(1) == 1 && format.is(c.meta.e4m3) && !c.boolean(4) && eps > 0);
  int n = x.numel() / group, cap = (group <= 128 ? 4096 : 2048) / group,
      workers = c.cores() * 8, ng = 1;
  while (ng * 2 <= cap && divup(n, ng * 2) >= workers) ng *= 2;
  int tasks = divup(n, ng);
  auto out = at::empty_like(x, x.options().dtype(at::kFloat8_e4m3fn));
  auto scales = at::empty({m, d / group}, x.options().dtype(at::kFloat));
  c.stages = 1;
  c.run("_per_token_group_quant_fp8_persistent", std::min(workers, tasks), 1, 1, x,
        out.view(at::kByte), scales, n, tasks, eps, -448.f, 448.f, 1.f / 448.f, c.boolean(5),
        group, group, ng, n % ng != 0);
  return py::make_tuple(out, scales);
}
Obj cache(Call& c) {
  auto k = c.tensor(0, 2), out = c.tensor(1, 3), slots = c.tensor(2, 1);
  int page = out.size(1), m = k.size(0);
  require(narrow(k) && k.size(1) == 128 && out.scalar_type() == at::kByte &&
          out.size(2) == 132 && page <= 128 && slots.scalar_type() == at::kLong &&
          slots.numel() == m && slots.stride(0) == 1 && separate(out, k) &&
          separate(out, slots) && reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0 &&
          c.number(3, 128, 128) == 128 && PyUnicode_CheckExact(c.args[4].ptr()) &&
          c.args[4].cast<std::string>() == "ue8m0");
  auto flat = out.view({out.size(0), page * 132});
  auto scales = flat.narrow(1, page * 128, page * 4).view(at::kFloat);
  c.warps = 8;
  c.stages = 3;
  c.run("_indexer_k_quant_and_cache_kernel", std::min(m, c.cores()), 1, 1, k, out, scales,
        slots, page * 33, page * 132, page, 1, m, 1, 128, 128, true);
  return py::none();
}
Obj silu(Call& c) {
  auto x = c.tensor(0, 2), s = c.tensor(1);
  int m = x.size(0), d = x.size(1) / 2;
  require(narrow(x) && d == 1024 && x.size(1) == 2 * d && s.scalar_type() == at::kFloat &&
          s.numel() == 1 && s.dim() <= 1 && c.none(2) && m <= 2048 && c.meta.int8_trunc);
  auto y = at::empty({m, d}, x.options().dtype(at::kChar));
  c.use_aux();
  c.warps = 4;
  c.run("_silu_and_mul_quant_kernel", 1, m, 1, x, y.view(at::kByte), s, d, 1024, 128.0f, 8,
        false, 1, 1, 1);
  return py::cast(y);
}
}  // namespace
void bind_npu_quant(py::module_& m) {
  bind(m, "per_token_group_quant_fp8", quant,
       "flaggems_vllm.runtime.backend._ascend.ops.per_token_group_quant_fp8");
  bind(m, "silu_and_mul_quant", silu,
       "flaggems_vllm.runtime.backend._ascend.ops.silu_and_mul_quant",
       "flaggems_vllm.ops.silu_and_mul_quant");
  bind(m, "indexer_k_quant_and_cache", cache,
       "flaggems_vllm.runtime.backend._ascend.ops.indexer_k_quant_and_cache");
}
}  // namespace fgv
