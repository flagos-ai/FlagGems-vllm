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
bool fp32(const T& t) { return t.scalar_type() == at::kFloat; }
bool i32(const T& t) { return t.scalar_type() == at::kInt; }

Obj topk(Call& c) {
  auto w = c.tensor(0, 2), idx = c.tensor(1, 2), slots = c.tensor(2, 2), a = c.tensor(3, 2);
  int m = a.size(0), e = a.size(1), k = w.size(1);
  require(fp32(w) && i32(idx) && i32(slots) && floats(a) && w.size(0) == m &&
          shape(idx, {m, k}) && shape(slots, {m, k}) && k <= 8 && e >= k && e <= 512 &&
          c.none(6) && c.none(7) && c.none(8));
  require(separate(w, idx) && separate(w, slots) && separate(idx, slots) && separate(w, a) &&
          separate(idx, a) && separate(slots, a));
#if defined(BACKEND_IX) || defined(BACKEND_MUSA)
  require(c.meta.has_tle);
  c.warps = c.stages = 1;
  c.run("_fused_topk_kernel_tle", m, 1, 1, a, w, idx, slots, a, m, e, k, c.boolean(4),
        c.scalar(5), false, pow2(e), pow2(k));
#else
  c.run("_fused_topk_kernel", m, 1, 1, a, w, idx, slots, a, m, e, k, c.boolean(4), c.scalar(5),
        false, pow2(e));
#endif
  return py::none();
}
Obj global(Call& c) {
  auto idx = c.tensor(0, 2), req = c.tensor(1, 1), table = c.tensor(2, 2),
       valid = c.tensor(4, 1);
  const int m = idx.size(0), k = idx.size(1), block = c.number(3, 1, 65536);
  require(req.numel() == m && valid.numel() == m && i32(idx) && i32(req) && i32(table) &&
          i32(valid) && k <= 4096);
  auto y = at::empty_like(idx), lens = at::empty_like(req);
  c.run("_compute_global_topk_indices_and_lens_kernel", m, 1, 1, y, k, lens, idx, k, k, req,
        table, int(table.size(1)), block, valid, m, 128, 1);
  return py::make_tuple(y, lens);
}
Obj combine(Call& c) {
  auto idx = c.tensor(0, 2), start = c.tensor(1, 1), seq = c.tensor(2, 1),
       gather = c.tensor(3, 1);
  int window = c.number(4, 1, 2048), ratio = c.number(5, 1, 1024), k = c.number(6, 1, 2048);
  int m = c.number(7, 1, 1 << 24), n = c.number(8, 1, 1 << 24), r = seq.numel();
  require(i32(idx) && i32(start) && i32(seq) && i32(gather) && start.numel() == r + 1 &&
          gather.numel() == r && idx.size(1) == k && r <= kMaxGridX && idx.size(0) <= 131072);
  const int width = divup(k + window, 128) * 128;
  auto out = at::empty({idx.size(0), width}, idx.options()),
       lens = at::empty({idx.size(0)}, idx.options());
  c.run("_combine_topk_swa_indices_kernel", r, 128, 1, out, width, lens, idx, k, start, seq,
        gather, m, n, k, ratio, window, pow2(k), pow2(window), width, pow2(width));
  return py::make_tuple(out, lens);
}
Obj pack(Call& c) {
  auto x = c.first, l = c.tensor(1, 1);
  require(floats(x) && x.dim() >= 2 && x.dim() <= 4 && i32(l) && l.numel() <= 1024);
  int m = x.size(0), d = x.numel() / m, b = l.numel(),
      len = c.number(5, 1, Platform::max_grid_yz);
  c.number(3, 64, 64);
  c.number(4, 64, 64);
  require(int64_t(b) * len * d < (1LL << 30) && d <= 65536 &&
          PyFloat_CheckExact(c.args[2].ptr()));
  auto pad = PyFloat_AS_DOUBLE(c.args[2].ptr());
  require(pad == 0. || pad == -std::numeric_limits<double>::infinity());
  auto sizes = x.sizes().vec();
  sizes[0] = len;
  sizes.insert(sizes.begin(), b);
  auto out = at::empty(sizes, x.options());
  c.run("_pack_seq_kernel", b, divup(len, 32), divup(d, 64), x, out, l, m, d, len, float(pad),
        false, pow2(b), 32, 64, false);
  return py::cast(out);
}
Obj unpack(Call& c) {
  auto x = c.first, l = c.tensor(1, 1);
  require(floats(x) && x.dim() >= 3 && x.dim() <= 5 && i32(l) && l.numel() == x.size(0) &&
          l.numel() <= 1024);
  int b = l.numel(), len = x.size(1), d = x.numel() / b / len, m = c.number(4, 1, 1 << 26);
  c.number(2, 64, 64);
  c.number(3, 64, 64);
  require(m <= b * len && d <= 65536 && len <= Platform::max_grid_yz);
  auto sizes = x.sizes().vec();
  sizes.erase(sizes.begin());
  sizes[0] = m;
  auto out = at::empty(sizes, x.options());
  c.run("_unpack_seq_triton_kernel", b, divup(len, 32), divup(d, 64), x, out, l, b, len, d,
        pow2(b), 32, 64, false);
  return py::cast(out);
}
Obj clamp(Call& c) {
  auto x = c.first, y = c.tensor(1);
  float lim = c.scalar(2);
  require(floats(x) && x.scalar_type() == y.scalar_type() && shape(y, x.sizes()) && lim > 0 &&
          lim <= 128);
  if (x.scalar_type() == at::kHalf) lim = float(c10::Half(lim));
  if (x.scalar_type() == at::kBFloat16) lim = float(c10::BFloat16(lim));
  auto out = at::empty_like(x);
  // dtype is only a tuning key in the Python launcher.
  c.run("silu_and_mul_with_clamp_linear_kernel", divup(x.numel(), 2048), 1, 1, x, y, out, lim,
        int(x.numel()), 0, 2048, false);
  return py::cast(out);
}
Obj post(Call& c) {
  auto x = c.tensor(0, 2), r = c.tensor(1, 3), p = c.tensor(2, 2);
  int n = x.size(0), d = x.size(1), h = p.size(1);
  require(narrow(x) && x.scalar_type() == r.scalar_type() && fp32(p) && shape(r, {n, h, d}) &&
          p.size(0) == n && h <= 8 && d <= 16384);
  auto out = at::empty_like(r);
  c.fuse = false;
  c.run("_ihc_post_kernel", n * divup(d, 512), 1, 1, x, r, p, out, d, h, pow2(h), 512, n, 0, 0,
        false);
  return py::cast(out);
}
Obj pre(Call& c) {
  auto x = c.tensor(0, 3), w = c.weight(1, 2), s = c.weight(2, 1), b = c.weight(3, 1);
  int n = x.size(0), h = x.size(1), d = x.size(2), k = d * h;
  require(narrow(x) && fp32(w) && fp32(s) && fp32(b) && n <= 512 && h <= 8 && d <= 8192 &&
          shape(w, {2 * h, k}) && s.numel() == 2 && b.numel() == 2 * h);
  auto mag = c.scalar(4), eps = c.scalar(5), norm = c.scalar(6);
#if defined(BACKEND_MUSA) || defined(BACKEND_IX)
  require(h == 4 && d == 2048);
  c.stages = 3;
#if defined(BACKEND_IX)
  constexpr int first_prefill = 256, prefill_splits = 8, rows = 8, bk_tile = 128, pipe = 3;
#else
  constexpr int first_prefill = 32, prefill_splits = 32, rows = 4, bk_tile = 256, pipe = 1;
#endif
  if (n >= first_prefill) {
    auto ss = at::empty({prefill_splits, n}, w.options()),
         mix = at::empty({prefill_splits, n, 2 * h}, w.options());
    auto out = at::empty({n, d}, x.options()), post = at::empty({n, h}, w.options());
    c.warps = rows == 8 ? 1 : 4;
    c.run("_ihc_pre_stage1", divup(n, rows), prefill_splits, 1, x, w, ss, mix, n, k,
          k / prefill_splits, 2 * h, rows, bk_tile, prefill_splits, pipe);
    c.warps = 4;
    c.run("_ihc_pre_stage2", n, divup(d, 1024), 1, x, mix, ss, s, b, out, post, n, d, k, h, h,
          2 * h, prefill_splits, prefill_splits, 1024, mag, norm, eps);
    return py::make_tuple(out, post);
  }
  c.warps = 1;
#else
  require(n < 256);
#endif
  int bk = n < 2 ? 128 : n < 16 ? 256 : n < 64 ? 512 : 1024;
  int splits = divup(k, bk), stride = 1 + 2 * h;
  auto tmp = at::empty({n, splits, stride}, w.options());
  auto out = at::empty({n, d}, x.options()), post = at::empty({n, h}, w.options());
  c.fuse = false;
  c.run("_ihc_pre_stage1_decode", n, splits, 1, x, w, tmp, k, 2 * h, 2 * pow2(h), splits, bk,
        stride);
#if defined(BACKEND_MUSA) || defined(BACKEND_IX)
  c.warps = 4;
#endif
  c.run("_ihc_pre_stage2_decode", n, divup(d, 1024), 1, x, tmp, s, b, out, post, d, k, h,
        pow2(h), 2 * h, splits, stride, pow2(splits), 1024, mag, norm, eps);
  return py::make_tuple(out, post);
}
Obj ple(Call& c) {
  auto k = c.tensor(0, 3), q = c.tensor(1, 3), v = c.tensor(2, 2), kw = c.weight(3, 1),
       qw = c.weight(4, 1), cw = c.weight(5, 1);
  int n = k.size(0), h = c.number(6, 1, 8), d = k.size(2);
  auto eps = c.scalar(7);
  require(narrow(k) && eps > 0 && k.size(1) == h && d <= 4096 && shape(q, k.sizes()) &&
          shape(v, {n, d}) && k.scalar_type() == q.scalar_type() &&
          k.scalar_type() == v.scalar_type() && fp32(kw) && fp32(qw) && fp32(cw) &&
          kw.numel() == d * h && qw.numel() == d * h && cw.numel() == d * h);
  auto gated = at::empty_like(k), out = at::empty_like(k);
  c.use_aux();
#if defined(BACKEND_MUSA)
  require(h == 4 && d == 2560);
  c.stages = 3;
  c.run("_ple_gate_kernel", n * h, 1, 1, k, v, q, kw, qw, cw, gated, out, h * d, d, eps, d, h);
#else
  c.run("_ple_gate_norm_kernel", n * h, 1, 1, k, q, v, kw, qw, cw, gated, out, d, h, eps,
        1. / std::sqrt(d), pow2(d));
#endif
  return py::make_tuple(gated, out);
}
}  // namespace
void bind_sequence(py::module_& m) {
  bind(m, "topk_softplus_sqrt", topk);
  bind(m, "compute_global_topk_indices_and_lens", global,
       "deepseek_v4_attention_compute_global_topk_indices_and_lens");
  bind(m, "combine_topk_swa_indices", combine,
       "deepseek_v4_attention_combine_topk_swa_indices");
  bind(m, "pack_seq_triton", pack, "pack_seq");
  bind(m, "unpack_seq_triton", unpack, "unpack_seq");
  bind(m, "silu_and_mul_with_clamp", clamp);
  bind(m, "triton_ihc_post", post, "ihc.ihc_post");
  bind(m, "triton_ihc_pre", pre, "ihc.ihc_pre");
  bind(m, "ple_gate", ple, nullptr, "flaggems_vllm.ops.qwen4.ple_fusion");
}
}  // namespace fgv
