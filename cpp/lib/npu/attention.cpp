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
template <bool prefill, bool ds>
Obj kimi(Call& c) {
  auto x = c.tensor(0, 3), a = c.tensor(1, 3), b = c.tensor(2, 2), d = c.tensor(3, 2);
  auto y = c.tensor(4, 3), cache = c.tensor(5, 3), slots = c.tensor(6, 1);
  int m = x.size(0), h = x.size(1), page = c.number(7, 1, 4096);
  constexpr int width = ds ? 656 : 576;
  require(c.none(8) && c.none(9) && m <= 4096 && h == 8 && narrow(x) &&
          x.scalar_type() == a.scalar_type() && b.scalar_type() == x.scalar_type() &&
          x.scalar_type() == d.scalar_type() && y.scalar_type() == x.scalar_type() &&
          cache.scalar_type() == (ds ? at::kByte : x.scalar_type()) &&
          slots.scalar_type() == at::kLong && slots.numel() == m && slots.stride(0) == 1 &&
          cache.size(1) == page && cache.size(2) == width);
  require(x.size(2) == (prefill ? 192 : 512) && shape(a, {m, h, prefill ? 128 : 64}) &&
          shape(b, {m, prefill ? 64 : 512}) && shape(d, {m, prefill ? 512 : 64}) &&
          shape(y, {m, h, prefill ? 192 : 576}));
  for (const auto& t : {x, a, b, d, slots}) require(separate(y, t) && separate(cache, t));
  require(separate(y, cache));
  if constexpr (prefill && ds) {
    c.use_aux();
    int tasks = m * (h / 4 + 1);
    c.run("_ds_key", std::min(tasks, c.cores()), 1, 1, x, a, b, d, y, cache, slots, tasks, h,
          page);
  } else if constexpr (prefill) {
    c.use_aux();
    const auto raw = at::kShort;
    c.run("_prefill_kernel", m * divup(h, 4), 1, 1, x, a.view(raw), b.view(raw), d.view(raw),
          y.view(raw), cache.view(raw), slots, slots, b.view(raw), m, h, h * 192, 192, h * 128,
          128, 64, page * width, width, 1, 1, page, false, true, 65535, 4);
  } else if constexpr (ds) {
    c.run("_ascend_decode_kernel", m, 2, 1, x, a, b, d, y, cache, slots, slots, d, h * 512, 512,
          h * 64, 64, 64, page * width, width, 1, 1, h, page, false, 32);
  } else {
    int tile = std::min(8, pow2(divup(m * h, c.cores())));
    int work = m * divup(h, tile), blocks = std::min(c.cores(), work);
    int count = work / blocks, extra = work % blocks;
    if (h <= tile) {
      count = divup(work, c.cores());
      blocks = divup(work, count);
      extra = count * blocks - work;
    }
    c.run("_decode_tiled_kernel", blocks, 1, 1, x, a, b, d, y, cache, slots, slots, d, h * 512,
          512, h * 64, 64, 64, page * width, width, 1, 1, h, page, false, count, tile, extra);
  }
  return py::none();
}
template <bool gated>
Obj rope(Call& c) {
  auto x = c.tensor(0, 2), qw = c.weight(gated ? 2 : 6, 1), kw = c.weight(gated ? 3 : 7, 1);
  auto cs = c.tensor(gated ? 4 : 8, 2), pos = c.tensor(gated ? 5 : 10, 1);
  int m = x.size(0), h = c.number(gated ? 7 : 1, 8, 8), k = c.number(gated ? 8 : 2, 2, 2);
  c.number(gated ? 9 : 4, 128, 128);
  float eps = c.scalar(gated ? 6 : 5);
  require(m <= 4096 && eps >= 0 && narrow(x) && cs.size(1) == 64 && index_type(pos) &&
          pos.numel() == m && pos.stride(0) == 1 && qw.numel() == 128 && kw.numel() == 128 &&
          qw.scalar_type() == x.scalar_type() && kw.scalar_type() == x.scalar_type() &&
          cs.scalar_type() == x.scalar_type());
  c.use_aux();
  if constexpr (gated) {
    auto key = c.tensor(1, 2);
    require(x.size(1) == 2 * h * 128 && shape(key, {m, k * 128}) &&
            key.scalar_type() == x.scalar_type() && c.number(10, 64, 64) == 64 && c.none(11) &&
            c.none(13));
    float beta = c.scalar(12);
    auto y = at::empty({m, h * 128}, x.options()), z = at::empty_like(key),
         gate = at::empty_like(y);
    c.warps = 2;
    c.run("_gate_rope", m, 1, 1, x, qw, y, gate, cs, pos, eps, beta, h, h * 128, true);
    c.run("_gate_rope", m, 1, 1, key, kw, z, gate, cs, pos, eps, beta, k, h * 128, false);
    return py::make_tuple(y, z, gate);
  } else {
    int v = c.number(3, 2, 2);
    require(x.size(1) == (h + k + v) * 128 && c.boolean(9) && c.number(11, -1, -1) == -1 &&
            separate(x, qw) && separate(x, kw) && separate(x, cs) && separate(x, pos));
    c.warps = 4;
    c.run("_neox_rope", std::min(m, c.cores() / 3), 3, 1, x, qw, kw, cs, pos, eps,
          (h + k + v) * 128, 64, m, h, k, v);
    return py::none();
  }
}
Obj mla(Call& c) {
  auto pos = c.tensor(0, 1), q = c.tensor(1, 3), k = c.tensor(2), kv = c.tensor(3, 2);
  auto cs = c.weight(4, 2), slots = c.tensor(6, 1), raw_cache = c.tensor(7),
       scale = c.weight(9, -1);
  int m = q.size(0), h = q.size(1), rope = q.size(2);
  require(narrow(q) && (rope == 64 || rope == 128) && h >= 1 && h <= 256 && m <= 65535 &&
          k.scalar_type() == q.scalar_type() && kv.scalar_type() == q.scalar_type() &&
          (shape(k, {m, rope}) || shape(k, {m, 1, rope})) && shape(kv, {m, 512}) &&
          index_type(pos) && pos.numel() >= m && pos.stride(0) == 1 && index_type(slots) &&
          slots.numel() == m && slots.stride(0) == 1 && cs.scalar_type() == q.scalar_type() &&
          cs.size(1) == rope && raw_cache.scalar_type() == q.scalar_type() &&
          (raw_cache.dim() == 3 || (raw_cache.dim() == 4 && raw_cache.size(2) == 1)) &&
          scale.numel() == 1 && scale.scalar_type() == at::kFloat &&
          PyUnicode_CheckExact(c.args[8].ptr()) && c.args[8].cast<std::string>() == "auto");
  auto cache = raw_cache.dim() == 4 ? raw_cache.squeeze(2) : raw_cache;
  require(cache.size(1) >= 1 && cache.size(2) == 512 + rope);
  for (const auto& t : {pos, kv, cs, slots, scale})
    require(separate(q, t) && separate(k, t) && separate(cache, t));
  require(separate(q, k) && separate(cache, q) && separate(cache, k));
  bool neox = c.boolean(5);
  int head_block = std::min(pow2(h), 32), chunks = divup(h, head_block);
  int rows = std::min(m, std::max(1, c.cores() / (chunks + 1)));
  require(rows * (chunks + 1) <= c.cores());
  auto k2d = k.view({m, rope});
  // Bound the physical grid so AutoBlockify never re-rotates k_pe in place,
  // and write q_pe via a scratch buffer before populating valid KV slots.
  auto q_out = at::empty_like(q);
  c.use_aux();
  c.warps = 4;
  c.stages = 1;
  c.run("_mla_rope", rows, chunks + 1, 1, pos, q, q_out, k2d, cs, m, h, rope, chunks, head_block,
        neox);
  c.run("_mla_copy_and_cache", std::min(m * h, c.cores()), 1, 1, q_out, q, kv, k2d, slots, cache,
        m, h, rope);
  return py::none();
}
}  // namespace
void bind_npu_attention(py::module_& m) {
  bind(m, "fused_mla_kv_concat", mla,
       "flaggems_vllm.runtime.backend._ascend.ops.fused_mla_kv_concat",
       "flaggems_vllm_cpp.npu.adapters");
  bind(m, "fused_qk_rmsnorm_rope_gate", rope<true>,
       "flaggems_vllm.runtime.backend._ascend.ops.fused_qk_rmsnorm_rope_gate",
       "flaggems_vllm_cpp.npu.adapters");
  bind(m, "fused_qk_norm_rope", rope<false>,
       "flaggems_vllm.runtime.backend._ascend.ops.fused_qk_norm_rope",
       "flaggems_vllm_cpp.npu.adapters");
  bind(m, "fused_kimi_k3_mla_key_concat_kv_cache_insert", kimi<true, false>,
       "flaggems_vllm.runtime.backend._ascend.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert",
       "flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert");
  bind(m, "fused_kimi_k3_mla_decode_q_concat_kv_cache_insert", kimi<false, false>,
       "flaggems_vllm.runtime.backend._ascend.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_"
       "insert");
  bind(m, "fused_kimi_k3_mla_decode_q_concat_ds_mla_insert", kimi<false, true>,
       "flaggems_vllm.runtime.backend._ascend.ops.fused_kimi_k3_mla_decode_q_concat_ds_mla_"
       "insert");
  bind(m, "fused_kimi_k3_mla_key_concat_ds_mla_insert", kimi<true, true>,
       "flaggems_vllm.runtime.backend._ascend.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert",
       "flaggems_vllm_cpp.npu.adapters");
}
}  // namespace fgv
