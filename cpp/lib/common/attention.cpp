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
Obj combine(Call& c) {
  auto x = c.tensor(0, 2), b = c.tensor(1, 2);
  int h = c.number(3, 1, 8), m = x.size(0), d = b.size(1);
  require(floats(x) && floats(b) && b.size(0) == m && d <= 16384 && x.size(1) == d * h);
  bool gated = !c.none(2);
  auto i = gated ? c.tensor(2, 2) : x;
  require(x.stride(1) == 1 && b.stride(1) == 1 && i.stride(1) == 1);
  require(!gated || (floats(i) && shape(i, {m, h})));
  auto y = at::empty_like(x);
  c.use_aux();
  c.run("_dense_combine", m, divup(d, 512), 1, x, b, i, y, d, h, gated);
  return py::cast(y);
}

Obj pad(Call& c) {
  auto x = c.first;
  int extra = c.number(1, 0, 1024);
  require(x.dim() >= 2 && floats(x));
  int m = x.size(0), h = x.size(1), tail = x.numel() / m / h;
  require(int64_t(m) * (h + extra) * tail < (1LL << 30));
  auto sizes = x.sizes().vec();
  sizes[1] += extra;
  auto y = at::empty(sizes, x.options());
  auto unit = narrow(x) ? at::kShort : at::kInt;
  c.use_aux();
  c.run("_dense_pad", std::min(8192, divup(y.numel(), 1024)), 1, 1, x.view(unit), y.view(unit),
        m, h, extra, tail, int(x.element_size()));
  return py::cast(y);
}

template <bool gate>
Obj rope(Call& c) {
  const auto x = c.tensor(0, 2), qw = c.weight(gate ? 2 : 6, 1), kw = c.weight(gate ? 3 : 7, 1);
  const auto cache = c.tensor(gate ? 4 : 8, 2), pos = c.tensor(gate ? 5 : 10, 1);
  int m = x.size(0), q = c.number(gate ? 7 : 1, 1, 256), k = c.number(gate ? 8 : 2, 1, 256);
  int d = c.number(gate ? 9 : 4, 64, 256), r = cache.size(1);
  auto eps = c.scalar(gate ? 6 : 5);
  require(eps >= 0 && (d == 64 || d == 128 || d == 256) && r <= d &&
          (r == 32 || r == 64 || r == 128) && pos.numel() == m &&
          (pos.scalar_type() == at::kInt || pos.scalar_type() == at::kLong) && floats(cache) &&
          narrow(x) && qw.scalar_type() == x.scalar_type() &&
          kw.scalar_type() == x.scalar_type() && qw.numel() == d && kw.numel() == d);
  c.use_aux();
  if constexpr (gate) {
    auto key = c.tensor(1, 2);
    require(x.size(1) == 2 * q * d && shape(key, {m, k * d}) &&
            key.scalar_type() == x.scalar_type() && c.number(10, r, r) == r && c.none(11) &&
            c.none(13));
    auto out = at::empty({m, q * d}, x.options()), ko = at::empty_like(key),
         g = at::empty_like(out);
#if defined(BACKEND_MUSA) || defined(BACKEND_IX)
    require(d == 128 && r == 64 && q == 8 && k == 2);
    c.warps = 2;
#endif
    c.run("_rope_gate", m, q + k, 1, x, key, out, ko, g, qw, kw, cache, pos, eps, c.scalar(12),
          q, k, d, r);
    return py::make_tuple(out, ko, g);
  } else {
    int v = c.number(3, 0, 256);
    require(x.size(1) == (q + k + v) * d && c.number(11, -1, -1) == -1 && separate(x, qw) &&
            separate(x, kw) && separate(x, cache) && separate(x, pos));
#if defined(BACKEND_MUSA) || defined(BACKEND_IX)
    require(d == 128 && r == 64 && q == 8 && k == 2 && v == 2 && c.boolean(9));
#endif
    c.run("_rope", m, divup(q + k, 4), 1, x, qw, kw, cache, pos, eps, q, k, v, d, r,
          c.boolean(9));
    return py::none();
  }
}

// Kimi copy-only path. RoPE and packed projection views retain the original launcher.
template <bool prefill, bool ds>
Obj kimi(Call& c) {
  auto x = c.tensor(0, 3), a = c.tensor(1, 3), b = c.tensor(2, 2), d = c.tensor(3, 2);
  auto y = c.tensor(4, 3), cache = c.tensor(5, 3), slots = c.tensor(6, 1);
  int m = x.size(0), h = x.size(1), page = c.number(7, 1, 4096);
  constexpr int width = ds ? 656 : 576;
  require(c.none(8) && c.none(9) && m <= 8192 && h <= 256 && narrow(x) &&
          x.scalar_type() == a.scalar_type() && b.scalar_type() == x.scalar_type() &&
          x.scalar_type() == d.scalar_type() && y.scalar_type() == x.scalar_type() &&
          cache.scalar_type() == (ds ? at::kByte : x.scalar_type()) &&
          slots.scalar_type() == at::kLong && slots.numel() == m && cache.size(1) == page &&
          cache.size(2) == width);
  require(x.size(2) == (prefill ? 192 : 512) && shape(a, {m, h, prefill ? 128 : 64}) &&
          shape(b, {m, prefill ? 64 : 512}) && shape(d, {m, prefill ? 512 : 64}) &&
          shape(y, {m, h, prefill ? 192 : 576}));
  for (const auto& input : {x, a, b, d, slots})
    require(separate(y, input) && separate(cache, input));
  require(separate(y, cache));
#if defined(BACKEND_MUSA) || defined(BACKEND_IX)
  c.stages = prefill ? 3 : 1;
#endif
  if constexpr (prefill && ds) {
    require(h % 4 == 0);
    c.run("_prefill_kernel", m * (h / 4 + 1), 1, 1, x, a, b, d, y, cache, slots, slots, b,
          h * 192, 192, h * 128, 128, 64, page * width, width, 1, 1, h, page, false, true, 4,
          0);
  } else if constexpr (prefill) {
    c.run("_prefill_kernel", std::min(m * divup(h, 4), 8192), 1, 1, x, a, b, d, y, cache, slots,
          slots, b, m, h, h * 192, 192, h * 128, 128, 64, page * width, width, 1, 1, page,
          false, true, 8192, 4);
  } else if constexpr (ds) {
    c.run("_decode_kernel", m * (h + 1), 1, 1, x, a, b, d, y, cache, slots, slots, d, h * 512,
          512, h * 64, 64, 64, page * width, width, 1, 1, h, page, false, 1, 0);
  } else {
    c.run("_decode_kernel", m, h + 1, 1, x, a, b, d, y, cache, slots, slots, d, h * 512, 512,
          h * 64, 64, 64, page * width, width, 1, 1, h, page, false, false, 0, false);
  }
  return py::none();
}
}  // namespace
void bind_attention(py::module_& m) {
  bind(m, "hc_combine", combine, "qwen4.hc_combine", kAdapters);
  bind(m, "pad_indexer_heads", pad, nullptr, kAdapters);
  bind(m, "fused_qk_norm_rope", rope<false>, nullptr, kAdapters);
  bind(m, "fused_qk_rmsnorm_rope_gate", rope<true>, nullptr, kAdapters);
  bind(m, "fused_kimi_k3_mla_key_concat_kv_cache_insert", kimi<true, false>);
  bind(m, "fused_kimi_k3_mla_decode_q_concat_kv_cache_insert", kimi<false, false>);
  bind(m, "fused_kimi_k3_mla_key_concat_ds_mla_insert", kimi<true, true>);
  bind(m, "fused_kimi_k3_mla_decode_q_concat_ds_mla_insert", kimi<false, true>);
}
}  // namespace fgv
