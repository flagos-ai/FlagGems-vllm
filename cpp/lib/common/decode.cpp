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
Obj kda(Call& c) {
  auto q = c.tensor(0, 4), k = c.tensor(1, 4), v = c.tensor(2, 4), g = c.tensor(3, 4),
       beta = c.tensor(4, 3);
  auto state = c.tensor(6, 4), cu = c.tensor(8, 1), idx = c.tensor(9, 1);
  int n = q.size(1), h = q.size(2), d = q.size(3), w = v.size(3);
  require(narrow(q) && q.scalar_type() == v.scalar_type() &&
          k.scalar_type() == q.scalar_type() && floats(g) && floats(beta) && floats(state) &&
          index_type(cu) && index_type(idx) && q.size(0) == 1 && shape(k, q.sizes()) &&
          shape(g, q.sizes()) && shape(v, {1, n, h, w}) && shape(beta, {1, n, h}) &&
          state.size(0) == n + 1 && shape(state, {n + 1, h, w, d}) && cu.numel() == n + 1 &&
          idx.numel() == n && (d == 64 || d == 128) && w == d && c.none(5) && c.boolean(7) &&
          c.none(10) && c.boolean(11) && c.none(12) && c.none(13) && c.none(14) &&
          !c.boolean(15) && !c.boolean(16) && c.none(17));
  for (const auto& t : {q, k, v, g, beta, cu, idx}) require(separate(state, t));
  if (c.meta.debug_enabled(c.meta.debug_level).is(py::handle(Py_True)))
    c.meta.debug(c.meta.debug_message);
  auto out = at::empty_like(v);
  c.use_aux();
#if defined(BACKEND_MUSA)
  require(d == 64 && h == 4 && n <= 1024);
  int bv = n >= 128 ? 64 : 16;
  c.warps = bv == 64 ? 8 : 4;
  c.stages = 1;
  c.run("_kda", 64 / bv, h, n, q, k, v, g, beta, out, state, cu, idx, n, bv);
#else
  c.run("_decode_kda", n * h * (w / 16), 1, 1, q, k, v, g, beta, out, state, cu, idx,
        float(1. / std::sqrt(d)), n, h, d, w);
#endif
  return py::make_tuple(out, c.args[6]);
}

Obj reject(Call& c) {
  require(c.none(1) && c.none(11) && !c.boolean(12) && !c.boolean(13) && c.none(14) &&
          c.none(15) && c.none(16) && c.none(17) && c.number(18, 0, 0) == 0 && !c.boolean(21));
  auto x = c.tensor(0, 2), draft = c.tensor(2, 1), cu = c.tensor(3, 1), pos = c.tensor(4, 1);
  auto mapping = c.tensor(5, 1), exp = c.tensor(6, 1), loc = c.tensor(7, 1), t = c.tensor(8, 1),
       seed = c.tensor(9, 1);
  int steps = c.number(10, 0, 16), n = x.size(0), v = x.size(1), r = cu.numel() - 1,
      blocks = divup(v, 1024);
  require(floats(x) && floats(t) && n <= kMaxGridX && r >= 1 && r <= n && v <= 131072 &&
          mapping.numel() >= r && t.numel() >= r && seed.numel() >= t.numel() &&
          index_type(cu) && index_type(seed) && index_type(mapping));
  // Contiguity alone does not constrain strides on singleton dimensions.
  require(x.stride(1) == 1);
  for (const auto& a : {draft, cu, pos, mapping, exp, loc, t, seed}) require(a.stride(0) == 1);
  for (const auto& a : {draft, pos, exp, loc}) require(index_type(a) && a.numel() >= n);
  auto ids = at::empty({n, blocks}, x.options().dtype(at::kLong));
  auto mx = at::empty({n, blocks}, x.options().dtype(at::kFloat)), sum = at::empty_like(mx);
  auto out = at::empty({r, steps + 1}, ids.options()),
       counts = at::empty({r}, x.options().dtype(at::kInt));
#if defined(BACKEND_MUSA) || defined(BACKEND_IX)
  c.warps = 8;
#endif
  c.run("_compute_local_stats_kernel", n, blocks, 1, ids, mx, sum, std::nullopt, std::nullopt,
        x, v, std::nullopt, 0, 0, std::nullopt, exp, loc, t, v, n, blocks, 0, false, false,
        false, 1024);
  c.use_aux();
  c.run("_verify_chain", r, 1, 1, out, counts, x, ids, mx, sum, draft, cu, mapping, exp, loc, t,
        seed, pos, v, blocks, n, steps, pow2(blocks));
  return py::make_tuple(out, counts);
}

Obj mla(Call& c) {
  auto pos = c.tensor(0, 1), q = c.tensor(1, 3), k = c.tensor(2), kv = c.tensor(3, 2),
       cs = c.weight(4, 2);
  auto slots = c.tensor(6, 1), cache = c.tensor(7, 3), scale = c.weight(9, -1);
  int m = q.size(0), h = q.size(1), page = cache.size(1);
  require(narrow(q) && q.size(2) == 64 && h <= 256 && k.scalar_type() == q.scalar_type() &&
          kv.scalar_type() == q.scalar_type() && (shape(k, {m, 64}) || shape(k, {m, 1, 64})) &&
          shape(kv, {m, 512}) && pos.numel() == m && index_type(pos) && index_type(slots) &&
          slots.numel() == m && cs.size(1) == 64 && cs.scalar_type() == q.scalar_type() &&
          cache.size(2) == 576 && cache.scalar_type() == q.scalar_type() &&
          scale.numel() == 1 && scale.scalar_type() == at::kFloat &&
          PyUnicode_CheckExact(c.args[8].ptr()) && c.args[8].cast<std::string>() == "auto");
  for (const auto& t : {pos, kv, cs, slots, scale})
    require(separate(q, t) && separate(k, t) && separate(cache, t));
  require(separate(q, k) && separate(cache, q) && separate(cache, k));
  bool neox = c.boolean(5);
#if defined(BACKEND_IX) || defined(BACKEND_MUSA)
  require(h <= 128 && pos.stride(0) == 1 && slots.stride(0) == 1);
  const int tile = std::min(16, pow2(h));
  c.stages = 3;
  c.run("_q_pe_rope_kernel", m, divup(h, tile), 1, pos, q, cs, 64, h * 64, 64, h, m, 32, 32,
        tile, 1, neox);
  c.run("_q_pe_rope_kernel", m, 1, 1, pos, k, cs, 64, 64, 64, 1, m, 32, 32, 1, 1, neox);
  c.run("_k_pe_cache_store_kernel", m, 1, 1, kv, k, slots, cache, scale, 512, 64, page * 576,
        576, m, 512, page, 0, 32, 32, 512, 1, true);
#else
  c.run("_q_pe_rope_kernel", m, divup(h, 4), 1, pos, q, cs, 64, h * 64, 64, h, m, 32, 32, 4, 1,
        neox);
  c.run("_k_pe_cache_fused_kernel", m, 1, 1, pos, k, kv, cs, slots, cache, scale, 64, 64, 512,
        page * 576, 576, m, 512, page, 0, 32, 32, 512, 1, neox, false,
        q.scalar_type() == at::kHalf);
#endif
  return py::none();
}

template <bool broadcast>
Obj mhc(Call& c) {
  auto x = c.tensor(0, broadcast ? 2 : 3), w = c.weight(1, 2), s = c.weight(2, 1),
       b = c.weight(3, 1);
  require(x.size(-1) <= 8192);
  int n = x.size(0), d = x.size(-1), k = broadcast ? d : 4 * d;
  require(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kFloat &&
          (broadcast || x.size(1) == 4) && n <= 512 && d <= 8192 && d % 128 == 0 &&
          shape(w, {24, k}) && s.numel() == 3 && b.numel() == 24 &&
          s.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat);
  float rms = c.scalar(4), pre = c.scalar(5), sink = c.scalar(6), post = c.scalar(7);
  int rep = c.number(8, 1, 20);
  T norm;
  float eps = 0;
  if constexpr (broadcast) {
    norm = c.weight(9, 1);
    eps = c.scalar(10);
    c.number(11, 4, 4);
    require(norm.scalar_type() == x.scalar_type() && norm.numel() == d);
    c.use_aux();
  } else
    c.number(9, 1, 1);
  auto a = at::empty({n, 4, 1}, w.options()), mat = at::empty({n, 4, 4}, w.options()),
       y = at::empty({n, d}, x.options());
#if defined(BACKEND_MUSA)
  if constexpr (broadcast) {
    require(d == 1280);
    auto weight = w.to(at::kBFloat16).t().contiguous(),
         product = at::empty({n, 24}, x.options());
    auto res = at::empty({n, 4, d}, x.options());
    c.run("bmm_kernel", divup(n, 32), 1, 1, x, weight, product, n, 24, d, 1, 32, 32, 32, 1,
          false, false, true, false);
    c.use_original();
    c.warps = 16;
    c.stages = 1;
    if (n <= 32)
      c.run("mhc_pre_broadcast_single_block_kernel", n, 1, 1, product, s, b, x, norm, a, mat, y,
            res, n, d, 1, 4 * d, d, 1, d, 1, d, rms, pre, sink, post, rep, eps, 24, 2048);
    else
      c.run("mhc_pre_broadcast_fused_kernel_hc_mult_4", n, 1, 1, product, s, b, x, norm, a, mat,
            y, res, n, 1, d, 1, 4 * d, d, 1, d, 1, d, rms, pre, sink, post, rep, eps, 24, 2048);
    return py::make_tuple(res, a, mat, y);
  }
#endif
#if defined(BACKEND_MUSA)
  require(d == 1280);
  // Match the MUSA projection layout. Packing each current weight also
  // makes replay observe content updates to a fixed storage address.
  auto bf = at::empty({k, 32}, x.options()), proj = at::empty({n, 24}, w.options());
  c.run("_mhc_pack_kernel", divup(k * 32, 1024), 1, 1, w, bf, k, 24, 32, 1024);
  int rows = n == 1 ? 1 : (n <= 8 ? 8 : 64);
  c.warps = 8;
  c.run("mhc_pre_proj_gemm_kernel", divup(n, rows), 1, 1, x, bf, proj, n, k, k, 32, 1, 24, rows,
        rows == 8 ? 256 : 128, 32);
  c.warps = 16;
  c.stages = 1;
  c.run("mhc_pre_mm_fuse_kernel", n, 1, 1, proj, s, b, x, a, mat, y, n, 1, k, d, 1, d, 1, d, k,
        rms, pre, sink, post, rep, 24, 1024);
#else
  auto bf = at::empty({24, k}, x.options()), proj = at::empty({n, 24}, w.options());
  c.run("_mhc_cast_kernel", divup(24 * k, 1024), 1, 1, w, bf, 24, k, k, 1, 1024);
  auto p = broadcast ? at::empty({n, 24}, x.options()) : proj;
  c.run("mhc_pre_proj_gemm_kernel", divup(n, 16), 1, 1, x, bf, p, n, k, k, 1, k, 24, 16, 64,
        32);
  if constexpr (broadcast) {
    auto res = at::empty({n, 4, d}, x.options());
    c.run("_mhc_cast_kernel", divup(n * 24, 1024), 1, 1, p, proj, n, 24, 24, 1, 1024);
    c.use_original();
    c.run("mhc_pre_broadcast_fused_kernel_hc_mult_4", n, 1, 1, proj, s, b, x, norm, a, mat, y,
          res, n, 1, d, 1, 4 * d, d, 1, d, 1, d, rms, pre, sink, post, rep, eps, 24, 512);
    return py::make_tuple(res, a, mat, y);
  }
  c.run("mhc_pre_mm_fuse_kernel", n, 1, 1, proj, s, b, x, a, mat, y, n, 1, k, d, 1, d, 1, d, k,
        rms, pre, sink, post, rep, 24, 512);
#endif
  return py::make_tuple(a, mat, y);
}
}  // namespace
void bind_decode(py::module_& m) {
  bind(m, "fused_recurrent_kda_fwd", kda, "FLA.fused_recurrent_kda_fwd", kAdapters);
  bind(m, "rejection_sample", reject, "rejection_sampler", kAdapters);
  bind(m, "fused_mla_kv_concat", mla);
  bind(m, "mhc_pre", mhc<false>, "mhc.mhc_pre");
  bind(m, "mhc_pre_broadcast", mhc<true>, "mhc.mhc_pre_broadcast",
       "flaggems_vllm.ops.mhc.mhc_pre");
}
}  // namespace fgv
