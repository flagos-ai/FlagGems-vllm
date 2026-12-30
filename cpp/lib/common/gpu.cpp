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

#if defined(BACKEND_MUSA) || defined(BACKEND_IX)
namespace fgv {
namespace {
Obj sample(Call& c) {
  auto x = c.tensor(0, 2), idx = c.tensor(1, 1), temp = c.tensor(2, 1), seed = c.tensor(3, 1),
       pos = c.tensor(4, 1);
  int m = x.size(0), v = x.size(1), b = divup(v, 1024);
  require(x.scalar_type() == at::kFloat && index_type(idx) &&
          temp.scalar_type() == at::kFloat && seed.scalar_type() == at::kLong &&
          pos.scalar_type() == at::kLong && idx.numel() == m && pos.numel() == m &&
          temp.numel() == seed.numel() && x.stride(1) == 1 && v > 1024 && v < 32768 &&
          m * b <= 65535 && !c.boolean(6) && c.none(7) && c.none(8) && !c.boolean(9) &&
          c.none(10) && c.none(11) && c.none(12));
  for (const auto& a : {idx, temp, seed, pos}) require(a.stride(0) == 1);
  auto out = at::empty_like(pos), ids = at::empty({m, b}, pos.options()),
       mx = at::empty({m, b}, temp.options());
  c.warps = 4;
  c.stages = 1;
  c.run("_gumbel_sample_kernel", m, b, 1, x, idx, temp, seed, pos, std::nullopt, std::nullopt,
        std::nullopt, std::nullopt, std::nullopt, ids, mx, out, v, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0,
        0, b, v, pow2(m), c.boolean(5), false, false, false, false, false, false, false, false,
        1024, 0, 0, false);
  c.run("_gumbel_combine_kernel", m, 1, 1, ids, b, mx, b, out, b, pow2(b), 0, false);
  return py::cast(out);
}

Obj grouped(Call& c) {
  const auto x = c.tensor(0, 2), bias = c.weight(6, 1);
  int m = x.size(0), e = x.size(1), groups = c.number(1, 2, 8), keep = c.number(2, 1, 4),
      k = c.number(3, 1, 8);
  require(x.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat &&
          bias.numel() == e && m <= 65535 && std::has_single_bit(unsigned(groups)) &&
          e % groups == 0 && e <= 256 && keep <= groups);
  int width = e / groups;
  require(std::has_single_bit(unsigned(width)) && width >= 2 && width <= 32 &&
          k <= width * keep);
  auto w = at::empty({m, k}, x.options()), ids = at::empty({m, k}, x.options().dtype(at::kInt));
  bool norm = c.boolean(4);
  float scale = c.scalar(5);
  int score = c.number(7, 0, 1);
  c.stages = 3;
#if defined(BACKEND_MUSA)
  require(c.meta.has_tle);
  c.warps = 8;
  c.run("triton_grouped_topk_fused_small_expert_count_kernel", divup(m, 8), 1, 1, x, w, ids,
        bias, m, groups, keep, k, e, width, norm, scale, e, std::nullopt, std::nullopt, score,
        true, groups, width, pow2(k), true, true, 8);
#else
  require(c.none(8));
  c.warps = 1;
  auto scores = at::empty_like(x), biased = at::empty_like(x);
  c.run("triton_grouped_topk_fused_small_expert_count_kernel", m, 1, 1, x, w, ids, bias, m,
        groups, keep, k, e, width, norm, scale, e, scores, biased, score, false, groups, width,
        true, true, std::nullopt, false, false);
#endif
  return py::make_tuple(w, ids);
}
}  // namespace
void bind_gpu(py::module_& m) {
  bind(m, "gumbel_sample", sample);
  bind(m, "grouped_topk", grouped);
}
}  // namespace fgv
#endif
