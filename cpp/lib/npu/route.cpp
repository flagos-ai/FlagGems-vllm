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
Obj grouped(Call& c) {
  auto x = c.tensor(0, 2), bias = c.weight(6, 1);
  int m = x.size(0), e = x.size(1), groups = c.number(1, 2, 32), keep = c.number(2, 1, 4),
      k = c.number(3, 1, 8);
  // Reserve the 256-expert DeepSeek configuration for the vendor raw TLE path.
  int width = e / groups;
  require(floats(x) && bias.scalar_type() == at::kFloat && bias.numel() == e && e <= 256 &&
          !(e == 256 && groups == 8 && keep == 4) && e % groups == 0 && width >= 2 &&
          width <= 32 && std::has_single_bit(unsigned(width)) && keep <= groups &&
          keep * width >= k && m <= 65535 && bias.stride(0) == 1);
  auto w = at::empty({m, k}, bias.options()),
       ids = at::empty({m, k}, x.options().dtype(at::kInt));
  c.warps = 1;
  c.use_aux();
  c.run("_grouped", m, 1, 1, x, w, ids, bias, m, groups, keep, k, e, width, int(c.boolean(4)),
        c.scalar(5), c.number(7, 0, 1), width == 32 && groups == pow2(groups), pow2(groups));
  return py::make_tuple(w, ids);
}
Obj clamp(Call& c) {
  auto x = c.tensor(0, 2), y = c.tensor(1, 2);
  int m = x.size(0), d = x.size(1), n = x.numel();
  float limit = c.scalar(2);
  require(floats(x) && x.scalar_type() == y.scalar_type() && shape(y, x.sizes()) && limit > 0 &&
          n < (1 << 20) && d >= 32 && d <= 2048);
  auto out = at::empty_like(x);
  if (m == 1 && std::has_single_bit(unsigned(d))) {
    c.run("_silu_clamp_packed_kernel", 1, 1, 1, x, y, out, limit, m, d, 1, true);
  } else {
    c.use_aux();
    c.warps = 4;
    c.stages = 1;
    c.run("_linear_clamp", divup(n, 4096), 1, 1, x, y, out, limit, n, 4096);
  }
  return py::cast(out);
}
Obj topk(Call& c) {
  auto w = c.tensor(0, 2), ids = c.tensor(1, 2), slots = c.tensor(2, 2), x = c.tensor(3, 2);
  int m = x.size(0), e = x.size(1), k = w.size(1);
  bool has_bias = !c.none(6);
  auto bias = has_bias ? c.weight(6, 1) : x;
  require(w.scalar_type() == at::kFloat && ids.scalar_type() == at::kInt &&
          slots.scalar_type() == at::kInt && floats(x) && w.size(0) == m && shape(ids, {m, k}) &&
          shape(slots, {m, k}) && k >= 1 && k <= 32 && e >= k && e <= 512 && m <= 65535 &&
          (!has_bias ||
           (bias.scalar_type() == at::kFloat && bias.numel() == e && bias.stride(0) == 1)) &&
          c.none(7) && c.none(8));
  require(separate(w, ids) && separate(w, slots) && separate(ids, slots));
  for (const auto& out : {w, ids, slots})
    require(separate(out, x) && (!has_bias || separate(out, bias)));
  bool norm = c.boolean(4), use_tle = c.boolean(9);
  float scale =
      PyLong_CheckExact(c.args[5].ptr()) ? float(c.number(5, -65536, 65536)) : c.scalar(5);
  int be = e > 1 ? pow2(e) : 1, bk = k > 1 ? pow2(k) : 1;
  c.warps = c.stages = 1;
  if (use_tle && c.meta.has_tle) {
    c.use_aux();
    c.run("_topk_tle_grid", std::min(m, c.cores()), 1, 1, x, w, ids, slots, bias, m, scale, e, k,
          norm, has_bias, be, bk);
  } else {
    int max_bm = std::max(1, 8192 / be), rpc = divup(m, c.cores());
    int bm = std::max(2, std::min({std::max(2, rpc > 1 ? pow2(rpc) : 1), max_bm, 16}));
    int grid = std::min(c.cores(), divup(m, bm));
    c.run("_fused_topk_kernel", grid, 1, 1, x, w, ids, slots, bias, m, scale, e, k, norm,
          has_bias, be, bm, bk, grid, bm >= 32);
  }
  return py::none();
}
}  // namespace
void bind_npu_route(py::module_& m) {
  bind(m, "topk_softplus_sqrt", topk,
       "flaggems_vllm.runtime.backend._ascend.ops.topk_softplus_sqrt",
       "flaggems_vllm_cpp.npu.adapters");
  bind(m, "grouped_topk", grouped, "flaggems_vllm.runtime.backend._ascend.ops.grouped_topk",
       "flaggems_vllm_cpp.npu.adapters");
  bind(m, "silu_and_mul_with_clamp", clamp,
       "flaggems_vllm.runtime.backend._ascend.ops.silu_and_mul_with_clamp",
       "flaggems_vllm_cpp.npu.adapters");
}
}  // namespace fgv
