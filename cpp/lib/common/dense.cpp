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
Obj moe_sum(Call& c) {
  const auto x = c.tensor(0, 3), out = c.tensor(1, 2);
  const int m = x.size(0), k = x.size(1), h = x.size(2);
  require(c.none(2) && c.none(3) && k <= 16 && floats(x) &&
          out.scalar_type() == x.scalar_type() && shape(out, {m, h}) && separate(x, out));
#if defined(BACKEND_IX) || defined(BACKEND_MUSA)
  require(h % 128 == 0 && h <= 8192 && m <= 8192);
  launch_moe(c, x, out, m, k, h);
#else
  c.run("_moe_sum_pair_kernel", m, divup(h, 1024), 1, x, out, m, k, h, k * h, h, h, 1024,
        int(x.element_size()));
#endif
  return py::none();
}
Obj gemma(Call& c) {
  const auto x = c.first, w = c.weight(1, 1);
  require(x.dim() && floats(x) && floats(w) && w.numel() == x.size(-1) && w.numel() <= 8192);
  const int h = w.numel(), m = x.numel() / h;
  auto y = at::empty_like(x);
#if defined(BACKEND_IX) || defined(BACKEND_MUSA)
  require(narrow(x) && w.scalar_type() == x.scalar_type() && h <= 4096 && m <= 65535);
  c.warps = 16;
  c.stages = 3;
  c.run("_gemma_rms_norm_kernel", m, 1, 1, x, w, y, m, h, c.scalar(2), 1, pow2(h));
#else
  c.run("_gemma_rms_norm_kernel", m, 1, 1, x, w, y, m, h, c.scalar(2), 1, pow2(h));
#endif
  return py::cast(y);
}
Obj add_rms(Call& c) {
  const auto x = c.first, residual = c.tensor(1), w = c.weight(3, 1);
  auto dims = c.args[2];
  require((PyTuple_CheckExact(dims.ptr()) || PyList_CheckExact(dims.ptr())) &&
          py::len(dims) == 1 && x.dim() && floats(x) && floats(w) && w.numel() == x.size(-1) &&
          w.numel() <= 8192 && shape(residual, x.sizes()) &&
          residual.scalar_type() == x.scalar_type() && separate(x, residual) &&
          separate(w, x) && separate(w, residual));
  auto size = dims[py::int_(0)];
  int overflow = 0;
  require(PyLong_CheckExact(size.ptr()) &&
          PyLong_AsLongAndOverflow(size.ptr(), &overflow) == w.numel() && !overflow);
  const int h = w.numel();
#if defined(BACKEND_IX) || defined(BACKEND_MUSA)
  require(h <= 4096 && h >= 128 && x.dim() == 2 && w.scalar_type() == x.scalar_type());
  c.stages = 3;
#if defined(BACKEND_IX)
  const char* kernel = "_fused_add_rms_norm_whole_row_kernel";
#else
  const char* kernel = "fused_add_rms_norm_kernel";
#endif
  c.run(kernel, x.numel() / h, 1, 1, x, residual, w, h, 1, h, 1, h, c.scalar(4), pow2(h));
#else
  c.run("fused_add_rms_norm_kernel", x.numel() / h, 1, 1, x, residual, w, h, 1, h, 1, h,
        c.scalar(4), pow2(h));
#endif
  return py::make_tuple(c.args[0], c.args[1]);
}
Obj gate(Call& c) {
  const auto x = c.first, g = c.tensor(1);
  require(floats(x) && shape(g, x.sizes()) && g.scalar_type() == x.scalar_type());
  auto y = at::empty_like(x);
  const int n = x.numel();
  c.run("_gate_sigmoid_mul_row_kernel", 1, divup(n, 2048), 1, x, g, y, n, n, n, 2048);
  return py::cast(y);
}
Obj scale(Call& c) {
  const auto w = c.tensor(0, 2), s = c.tensor(1, 3);
  require(w.scalar_type() == at::kFloat && s.scalar_type() == at::kFloat &&
          shape(s, {w.size(0), w.size(1), 1}));
  auto y = at::empty_like(w);
#if defined(BACKEND_MUSA)
  int m = w.size(0), h = w.size(1), n = w.numel();
  require(h <= 1024 && m <= 65535);
  c.stages = 1;
  if (n <= 32) {
    c.warps = 1;
    c.run("tiny_indexer_weight_scale_kernel", 1, 1, 1, w, s, y, c.scalar(2), n, pow2(n));
  } else if (n <= 8192) {
    int block = n <= 256 ? 32 : 256;
    c.warps = n <= 256 ? 1 : 4;
    c.run("dense_indexer_weight_scale_kernel", divup(n, block), 1, 1, w, s, y, n, c.scalar(2),
          block, n % block == 0);
  } else {
    c.stages = 3;
    c.run("indexer_weight_scale_kernel", divup(n, 256), 1, 1, w, s, y, n, c.scalar(2), h, h, 1,
          h, 1, true, 256);
  }
#else
  c.run("_flat_kernel", divup(w.numel(), 1024), 1, 1, w, s, y, c.scalar(2), int(w.numel()),
        1024);
#endif
  return py::cast(y);
}
Obj expand(Call& c) {
  const auto x = c.tensor(0, 2);
  const int h = x.size(1), n = c.number(1, 1, 8);
  require(floats(x) && h <= 16384 && x.numel() <= int64_t(kMaxGridX) * 1024);
  auto y = at::empty({x.size(0), n, h}, x.options());
  const int tile = h % 128 ? 128 : 1024;
  c.run("_hc_expand_kernel", divup(x.numel(), tile), 1, 1, x, y, int(x.numel()), h, n, h, 1,
        tile);
  return py::cast(y);
}
Obj kv_concat(Call& c) {
  const auto k = c.tensor(0, 3), p = c.tensor(1, 2), y = c.tensor(2, 3);
  const int m = k.size(0), h = k.size(1);
  require(k.size(2) == 128 && narrow(k) && k.scalar_type() == p.scalar_type() &&
          y.scalar_type() == k.scalar_type() && shape(p, {m, 64}) && shape(y, {m, h, 192}) &&
          separate(k, y) && separate(p, y));
  c.run("_kv_concat_kernel", divup(y.numel(), 1024), 1, 1, k.view(at::kShort),
        p.view(at::kShort), y.view(at::kShort), int(y.numel()), h, 128 * h, 128, 64, 1024,
        false, false);
  return py::none();
}
Obj pool(Call& c) {
  const auto x = c.tensor(0, 2), l = c.tensor(1, 1);
  const int m = x.size(0), g = x.size(1), p = c.number(2, 1, 16);
  require(x.scalar_type() == at::kInt && l.scalar_type() == at::kInt && l.numel() == m &&
          g <= 65536 && m <= kMaxGridX && x.numel() < (1 << 25));
  require(x.stride(1) == 1 && l.stride(0) == 1);
  const int width = g * p + p - 1;
  auto out = at::empty({m, width}, x.options());
  c.run("_expand_pools_and_append_tail_kernel", m, divup(width, 512), 1, x, l, out, g * p,
        width, p, 512, g, width, m);
  return py::cast(out);
}
Obj qkv(Call& c) {
  const auto q = c.tensor(0, 2), k = c.tensor(1, 2), w = c.weight(2, 1), v = c.weight(3, 1);
  const int m = q.size(0), h = q.size(1), d = k.size(1);
  require(floats(q) && k.scalar_type() == q.scalar_type() && floats(w) && floats(v) &&
          h <= 8192 && d <= 8192 && m == k.size(0) && w.numel() == h && v.numel() == d);
  require(q.stride(1) == 1 && k.stride(1) == 1);
  require(m <= kMaxGridX);
  auto a = at::empty_like(q), b = at::empty_like(k);
  auto eps = c.scalar(4);
#if defined(BACKEND_IX) || defined(BACKEND_MUSA)
  require(h <= 4096 && d <= 4096 && q.scalar_type() == w.scalar_type() &&
          q.scalar_type() == v.scalar_type());
  launch_qkv(c, q, k, w, v, a, b, eps);
#else
  auto launch = [&](int rows, const T& x, const T& y, const T& u, const T& z) {
    c.run("_fused_q_kv_rmsnorm_kernel", rows, 2, 1, x, y, w, h, h, u, z, v, d, d, eps, h, d,
          pow2(std::max(h, d)));
  };
  if (Platform::split_short_grid(m)) {
    launch(m - 1, q, a, k, b);
    launch(1, q.narrow(0, m - 1, 1), a.narrow(0, m - 1, 1), k.narrow(0, m - 1, 1),
           b.narrow(0, m - 1, 1));
  } else {
    launch(m, q, a, k, b);
  }
#endif
  return py::make_tuple(a, b);
}
}  // namespace
void bind_dense(py::module_& m) {
  bind(m, "moe_sum", moe_sum);
  bind(m, "gemma_rms_norm", gemma);
  bind(m, "fused_add_rms_norm", add_rms);
  bind(m, "gate_sigmoid_mul", gate);
  bind(m, "fused_indexer_weight_scale", scale);
  bind(m, "hc_expand", expand);
  bind(m, "fused_kimi_k3_mla_kv_concat", kv_concat);
  bind(m, "expand_pools_and_append_tail", pool);
  bind(m, "fused_q_kv_rmsnorm", qkv, "deepseek_v4_attention_fused_q_kv_rmsnorm");
}
}  // namespace fgv
