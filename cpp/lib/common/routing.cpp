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
  require(c.meta.default_dtype.is(c.meta.e4m3));
  auto out = at::empty({m, d}, x.options().dtype(at::kFloat8_e4m3fn));
  c.run("_silu_and_mul_quant_kernel", divup(d, 1024), m, 1, x, out.view(at::kByte), s, d, 1024,
        448., 5, false, d % 1024 == 0, 1, 1);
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
// Flat KDA forward path. The original launcher handles unflattened legacy
// layouts, positional numeric bounds, and the large tiled path.
Obj kda_gate(Call& c) {
  const auto g = c.first, a = c.weight(1, -1);
  const int d = c.number(2, 1, 256), heads = a.numel();
  require((g.dim() == 2 || g.dim() == 3) && floats(g) && floats(a) &&
          heads <= 256 && g.size(-1) == heads * d && g.numel() < 4 * 1024 * 1024);
  const bool has_bias = !c.none(3);
  const auto bias = has_bias ? c.weight(3, -1) : g;
  require(!has_bias || (bias.numel() == heads * d && floats(bias)));
  const float beta = c.scalar(4), threshold = c.scalar(5);
  require(beta > 0);
  const bool safe = c.none(6) ? !c.none(7) : c.boolean(6);
  const float bound = c.none(7) ? -5.0f : c.scalar(7);
  auto sizes = g.sizes().vec();
  sizes.back() = heads;
  sizes.push_back(d);
  auto out = at::empty(sizes, g.options().dtype(at::kFloat));
  const int tokens = g.numel() / (heads * d);
  // A 256-element tile keeps decode grids wide on MLU590.
  constexpr int block = 256;
  c.run("_fused_kda_gate_kernel", divup(g.numel(), block), 1, 1, g, a, bias, out,
        tokens, pow2(tokens), heads, d, beta, threshold, safe, bound, has_bias, block, false);
  return py::cast(out);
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
  bind(m, "fused_kda_gate", kda_gate);
  bind(m, "moe_align_block_size", align);
  bind(m, "fused_kda_gate_chunk_cumsum", scan);
  bind(m, "silu_and_mul_quant", silu);
}
}  // namespace fgv
