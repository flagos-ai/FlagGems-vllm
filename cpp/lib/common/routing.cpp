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
Obj silu(Call& c) {
  auto x = c.tensor(0, 2), s = c.tensor(1);
  int m = x.size(0), d = x.size(1) / 2;
  require(narrow(x) && x.size(1) == 2 * d && d > 0 && s.scalar_type() == at::kFloat &&
          s.dim() <= 1 && s.numel() == 1 && c.none(2));
#if defined(BACKEND_IX) || defined(BACKEND_MUSA)
  require(d == 1024 && m <= 1024);
#if defined(BACKEND_MUSA)
  require(c.meta.fp8_format == 0);
  auto out = at::empty({m, d}, x.options().dtype(at::kFloat8_e4m3fn));
  c.run("_silu_and_mul_quant_kernel", 1, m, 1, x, out, s, d, 1024, 448.f, 0, false, 1, 1, 1);
#else
  require(c.meta.fp8_format == 6);
  auto out = at::empty({m, d}, x.options().dtype(at::kFloat8_e4m3fnuz));
  c.warps = 8;
  c.run("_silu_and_mul_quant_kernel", 1, m, 1, x, out.view(at::kByte), s, d, 1024, 240.f, 6,
        false, 1, 1, 1);
#endif
#else
  require(c.meta.default_dtype.is(c.meta.e4m3));
  auto out = at::empty({m, d}, x.options().dtype(at::kFloat8_e4m3fn));
  c.run("_silu_and_mul_quant_kernel", divup(d, 1024), m, 1, x, out.view(at::kByte), s, d, 1024,
        448., 5, false, d % 1024 == 0, 1, 1);
#endif
  return py::cast(out);
}
Obj align(Call& c) {
  auto ids = c.tensor(0, 2);
  require(ids.scalar_type() == at::kInt && c.none(3) && !c.boolean(4) && c.boolean(5) &&
          !c.boolean(6));
  int n = ids.numel(), block = c.number(1, 4, 128), experts = c.number(2, 16, 256);
  require(std::has_single_bit(unsigned(experts)) && n <= 8192);
  int cap = n + experts * (block - 1), blocks = divup(cap, block),
      tile = pow2(divup(n, experts));
  auto sorted = at::empty({cap}, ids.options()), exp = at::empty({blocks}, ids.options()),
       total = at::empty({1}, ids.options());
  auto sums = at::zeros({experts + 1}, ids.options()),
       counts = at::zeros({experts + 1, experts}, ids.options());
  c.run("moe_align_block_size_stage1", experts, 1, 1, ids, counts, experts, n, tile, sorted,
        exp, cap, blocks, pow2(divup(cap, experts)), pow2(divup(blocks, experts)), true);
  c.run("moe_align_block_size_stage2_vec", experts, 1, 1, counts, experts);
  c.run("moe_align_block_size_stage3", 1, 1, 1, total, counts, sums, experts, experts, block);
  c.run("moe_align_block_size_stage4", experts, 1, 1, ids, sorted, exp, counts, sums, experts,
        block, n, tile, true);
  return py::make_tuple(sorted, exp, total);
}
Obj scan(Call& c) {
  auto g = c.tensor(0, 4), a = c.weight(1, -1), bias = c.weight(2, -1);
  int b = g.size(0), t = g.size(1), h = g.size(2), d = g.size(3), bt = c.number(7, 64, 64);
  const float beta = c.scalar(3);
  require(narrow(g) && d <= 256 && h <= 128 && a.numel() == h && bias.numel() == h * d &&
          a.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat && c.none(5) &&
          c.none(6) && c.args[8].is(c.meta.fp32) && !c.boolean(9) && beta > 0);
  int nt = divup(t, bt);
  auto y = at::empty_like(g, g.options().dtype(at::kFloat));
  c.run("kda_gate_cumsum_fwd_kernel", divup(d, 32), nt, b * h, g, a, y, bias, std::nullopt,
        std::nullopt, 1.4426950216f, beta, c.scalar(4), false, c.scalar(10), t, h, d, bt,
        32, true, false, false, t, nt, b, b, false, false, std::nullopt, std::nullopt);
  return py::cast(y);
}
}  // namespace
void bind_routing(py::module_& m) {
  bind(m, "moe_align_block_size", align);
  bind(m, "fused_kda_gate_chunk_cumsum", scan);
  bind(m, "silu_and_mul_quant", silu);
}
}  // namespace fgv
