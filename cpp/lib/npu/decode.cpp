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
#include <optional>
namespace fgv {
namespace {
Obj reject(Call& c) {
  require(c.first.dim() == 2 && c.none(11) && !c.boolean(12) && !c.boolean(13) && c.none(14) &&
          c.none(15) && c.none(16) && c.none(17) && c.number(18, 0, 0) == 0 && !c.boolean(21));
  auto x = c.first, draft = c.tensor(2, 1), cu = c.tensor(3, 1), pos = c.tensor(4, 1);
  auto mapping = c.tensor(5, 1), expanded = c.tensor(6, 1), local = c.tensor(7, 1);
  auto temp = c.tensor(8, 1), seed = c.tensor(9, 1);
  int steps = c.number(10, 0, 32), n = x.size(0), v = x.size(1), requests = cu.numel() - 1;
  require(floats(x) && x.stride(1) == 1 && floats(temp) && requests > 0 && requests <= n &&
          requests <= kMaxGridX && mapping.numel() >= requests && temp.numel() >= requests &&
          seed.numel() >= temp.numel() && temp.stride(0) == 1);
  for (const auto& t : {draft, cu, pos, mapping, expanded, local, seed})
    require(index_type(t) && t.stride(0) == 1);
  for (const auto& t : {draft, pos, expanded, local}) require(t.numel() >= n);

  std::optional<T> cache, rows;
  int stride0 = 0, stride1 = 0;
  if (!c.none(1)) {
    // Apply the same device, tensor, layout and inference checks to cache fields.
    Obj values = py::getattr(c.args[1], "values", py::none());
    Obj remap = py::getattr(c.args[1], "row_mapping", py::none());
    Call fields{c.meta};
    fields.first = x;
    fields.args[0] = values;
    fields.args[1] = remap;
    cache = fields.tensor(0, 3, false, Input::ReadOnlyStrided);
    // Draft caches may be sliced from a wider vocabulary. Only the innermost
    // stride is fixed. Use the real row/step pitches, including padded tails.
    require(cache->numel() > 0 && cache->numel() < (1LL << 30) &&
            cache->stride(0) <= std::numeric_limits<int>::max() &&
            cache->stride(1) <= std::numeric_limits<int>::max());
    require(floats(*cache) && cache->size(1) >= steps && cache->stride(2) == 1);
    if (!remap.is_none()) {
      rows = fields.tensor(1, 1);
      require(index_type(*rows) && rows->stride(0) == 1 && rows->numel() >= temp.numel());
    } else {
      require(cache->size(0) >= temp.numel());
    }
    v = std::min(v, int(cache->size(2)));
    stride0 = cache->stride(0);
    stride1 = cache->stride(1);
  }
  require(v <= 262144);
  int blocks = divup(v, 1024), pitch = n == 1 ? int(x.size(1)) : int(x.stride(0));
  bool direct = blocks <= 2;
  auto out = at::empty({requests, steps + 1}, x.options().dtype(at::kLong));
  auto counts = at::empty({requests}, x.options().dtype(at::kInt));
  std::optional<T> ids, mx, sum, draft_mx, draft_sum;
  c.use_aux();
  c.warps = 4;
  c.stages = 2;
  if (!direct) {
    ids = at::empty({n, blocks}, out.options());
    mx = at::empty({n, blocks}, x.options().dtype(at::kFloat));
    sum = at::empty_like(*mx);
    if (cache) {
      draft_mx = at::empty_like(*mx);
      draft_sum = at::empty_like(*mx);
    }
    // Chunk the flattened grid, preserving absolute row and vocabulary offsets.
    int total = n * blocks;
    for (int start = 0; start < total; start += kMaxGridX) {
      c.run("_compute_local_stats_kernel", std::min(total - start, kMaxGridX), 1, 1, *ids, *mx,
            *sum, draft_mx, draft_sum, x, pitch, cache, stride0, stride1, rows, expanded, local,
            temp, v, n, blocks, start, true, cache.has_value(), rows.has_value(), 1024);
    }
  }
  c.run("_ascend_verify_chain", requests, 1, 1, out, counts, x, pitch, ids, mx, sum, draft_mx,
        draft_sum, cache, stride0, stride1, rows, draft, cu, mapping, expanded, local, temp,
        seed, pos, v, blocks, n, steps, cache.has_value(), rows.has_value(), pow2(blocks),
        pow2(std::min(v, 1024)));
  return py::make_tuple(out, counts);
}

Obj kda(Call& c) {
  auto q = c.tensor(0, 4), k = c.tensor(1, 4), v = c.tensor(2, 4), g = c.tensor(3, 4),
       beta = c.tensor(4, 3);
  auto state = c.tensor(6, 4), cu = c.tensor(8, 1), idx = c.tensor(9, 1);
  int n = q.size(1);
  require(narrow(q) && shape(q, {1, n, 4, 64}) && n <= 1024 &&
          q.scalar_type() == v.scalar_type() && k.scalar_type() == q.scalar_type() &&
          g.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat &&
          state.scalar_type() == at::kFloat && cu.scalar_type() == at::kInt &&
          idx.scalar_type() == at::kInt && cu.stride(0) == 1 && idx.stride(0) == 1 &&
          shape(k, q.sizes()) && shape(g, q.sizes()) && shape(v, q.sizes()) &&
          shape(beta, {1, n, 4}) && state.size(0) == n + 1 &&
          shape(state, {n + 1, 4, 64, 64}) && cu.numel() == n + 1 && idx.numel() == n &&
          c.none(5) && c.boolean(7) && c.none(10) && c.boolean(11) && c.none(12) &&
          c.none(13) && c.none(14) && !c.boolean(15) && !c.boolean(16) && c.none(17));
  for (const auto& a : {q, k, v, g, beta, cu, idx}) require(separate(state, a));
  if (c.meta.debug_enabled(c.meta.debug_level).is(py::handle(Py_True)))
    c.meta.debug(c.meta.debug_message);
  // Both kernels are required. The vendor metadata checks select the
  // uniform rows and the remaining ragged rows entirely on the device.
  auto out = at::empty_like(v);
  c.use_aux();
  c.warps = c.stages = 1;
  int bv = n * 4 < c.cores() ? 32 : 64, total = 4 * n * (64 / bv),
      cores = std::min(total, c.cores()), cap = std::max(16, pow2(n));
  c.run("_uniform", cores, 1, 1, q, k, v, g, beta, out, state, cu, idx, n, total / cores,
        total % cores, bv, cap);
  c.run("_ragged", 8, 1, 1, q, k, v, g, beta, out, state, cu, idx, n, total, bv, cap);
  return py::make_tuple(out, c.args[6]);
}
Obj ple(Call& c) {
  auto k = c.tensor(0, 3), q = c.tensor(1, 3), v = c.tensor(2, 2), kw = c.weight(3, 1),
       qw = c.weight(4, 1), cw = c.weight(5, 1);
  int n = k.size(0), h = c.number(6, 4, 4), d = k.size(2);
  auto eps = c.scalar(7);
  require(narrow(k) && eps > 0 && k.size(1) == h && d == 2560 && shape(q, k.sizes()) &&
          shape(v, {n, d}) && k.scalar_type() == q.scalar_type() &&
          k.scalar_type() == v.scalar_type() && kw.scalar_type() == at::kFloat &&
          qw.scalar_type() == at::kFloat && cw.scalar_type() == at::kFloat &&
          kw.numel() == d * h && qw.numel() == d * h && cw.numel() == d * h);
  auto gated = at::empty_like(k), out = at::empty_like(k);
  c.use_aux();
  // The original entry uses the Ascend launcher only for prefill.
  if (n >= 128) {
    int tiles = divup(n, 2), groups = std::min(12, tiles);
    c.run("_ple_gate_kernel", groups, h, 1, k, v, q, kw, qw, cw, gated, out, h * d, d, eps, n,
          groups, tiles, d, h, 512, 5, 2);
  } else {
    c.warps = 8;
    c.run("_ple_gate_norm_kernel", n * h, 1, 1, k, q, v, kw, qw, cw, gated, out, d, h, eps,
          1.f / std::sqrt(float(d)), pow2(d));
  }
  return py::make_tuple(gated, out);
}
}  // namespace
void bind_npu_decode(py::module_& m) {
  bind(m, "rejection_sample", reject,
       "flaggems_vllm.runtime.backend._ascend.ops.rejection_sampler",
       "flaggems_vllm_cpp.npu.adapters", Input::Pitched);
  bind(m, "fused_recurrent_kda_fwd", kda,
       "flaggems_vllm.runtime.backend._ascend.FLA.fused_recurrent_kda_fwd",
       "flaggems_vllm_cpp.npu.adapters");
  bind(m, "ple_gate", ple, "flaggems_vllm.ops.ple_gate", "flaggems_vllm_cpp.npu.adapters");
}
}  // namespace fgv
