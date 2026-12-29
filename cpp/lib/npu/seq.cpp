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
Obj scan(Call& c) {
  auto g = c.tensor(0, 4), a = c.weight(1, -1);
  int b = g.size(0), t = g.size(1), h = g.size(2), d = g.size(3);
  int bt = c.number(7, 32, 128);
  require(floats(g) && floats(a) && a.numel() == h && (bt == 32 || bt == 64 || bt == 128));
  float beta = c.scalar(3), threshold = c.scalar(4), lower = c.scalar(10);
  bool safe = c.boolean(9);
  require(safe || beta > 0);
  auto dtype = g.scalar_type();
  if (!c.none(8)) {
    require(c.args[8].is(c.meta.fp32) || c.args[8].is(c.meta.bf16) ||
            c.args[8].is(c.meta.fp16));
    dtype = c.args[8].is(c.meta.fp32)   ? at::kFloat
            : c.args[8].is(c.meta.bf16) ? at::kBFloat16
                                        : at::kHalf;
  }
  std::optional<T> bias, cu, indices;
  if (!c.none(2)) {
    bias = c.weight(2, -1);
    require(floats(*bias) && bias->numel() == h * d);
  }
  int nt = divup(t, bt), sequences = b;
  bool automatic = !c.none(5) && c.none(6);
  if (!c.none(5)) {
    cu = c.tensor(5, 1);
    require(b == 1 && index_type(*cu) && cu->numel() >= 2);
    sequences = cu->numel() - 1;
    if (automatic) {
      require(sequences <= 1024);
      nt += sequences - 1;
    } else {
      indices = c.tensor(6, 2);
      require(index_type(*indices) && indices->size(1) == 2);
      nt = indices->size(0);
    }
  } else {
    require(c.none(6));
  }
  // Avoid the 64 x 128 autotune candidate (224 KiB > 192 KiB UB on 910B4).
  // Keep at most 4096 elements live, including for 128-row logical chunks.
  int rows = pow2(std::min(t, bt)), bd = rows <= 64 && d > 32 ? 64 : 32;
  int tiles = divup(d, bd);
  require(int64_t(tiles) * nt <= kMaxGridX && int64_t(tiles) * nt * b * h <= kMaxGridX);
  auto y = at::empty_like(g, g.options().dtype(dtype));
  c.warps = 4;
  c.stages = 1;
  if (automatic && sequences > 1) {
    indices = at::empty({sequences + 1}, cu->options().dtype(at::kLong));
    c.use_aux();
    c.run("_chunk_offsets_kernel", 1, 1, 1, *cu, *indices, sequences, bt, pow2(sequences));
    c.use_original();
  }
  c.run("_ascend_scan_kernel", tiles, nt, b * h, g, a, y, bias, cu, indices, 1.4426950216f,
        beta, threshold, safe, lower, t, h, d, bt, bd, rows, bias.has_value(), cu.has_value(),
        automatic, t, nt, b, sequences, int64_t(t + bt) * h * d * b >= (1LL << 31));
  return py::cast(y);
}

template <bool pack>
Obj sequence(Call& c) {
  const auto x = c.tensor(0, pack ? 2 : 3), l = c.tensor(1, 1);
  int b = l.numel(), d = x.size(-1);
  require(floats(x) && l.scalar_type() == at::kInt && b <= 2048 && d <= 512 &&
          !c.meta.tensorview);
  c.number(pack ? 3 : 2, 64, 64);
  c.number(pack ? 4 : 3, 64, 64);
  int len = pack ? c.number(5, 1, 256) : x.size(1);
  int n = pack ? x.size(0) : c.number(4, 1, 1 << 24);
  require(len <= 256 && n <= b * len && int64_t(b) * len * d < (1 << 30));
  int gt = divup(len, 64), gd = divup(d, 64), tiles = b * gt * gd;
  int per = divup(tiles, c.cores()), grid = divup(tiles, per), last = tiles - per * (grid - 1);
  if constexpr (pack) {
    require(PyFloat_CheckExact(c.args[2].ptr()));
    double pad = PyFloat_AS_DOUBLE(c.args[2].ptr());
    require(pad == 0.0 || pad == -std::numeric_limits<double>::infinity());
    auto out = at::empty({b, len, d}, x.options());
    c.use_aux();
    c.run("_pack", grid, 1, 1, x, out, l, n, d, len, pad == 0.0, per, last, gt, gd);
    return py::cast(out);
  } else {
    require(x.size(0) == b);
    auto out = at::empty({n, d}, x.options());
    c.run("_unpack_seq_triton_kernel", grid, 1, 1, x, out, l, b, len, d, 64, 64, per, last, gt,
          gd);
    return py::cast(out);
  }
}
Obj pool(Call& c) {
  auto x = c.tensor(0, 2), l = c.tensor(1, 1);
  int m = x.size(0), g = x.size(1), p = c.number(2, 4, 16);
  require((p == 4 || p == 16) && x.scalar_type() == at::kInt && l.scalar_type() == at::kInt &&
          g >= 32 && m == l.numel() && x.stride(1) == 1 && l.stride(0) == 1 &&
          x.numel() < (1 << 25));
  int bg = std::min(pow2(g), 2048 / p), br = std::clamp(m / 32, 1, 8);
  auto out = at::empty({m, g * p + p - 1}, x.options());
  c.use_aux();
  c.run("_expand_wide_pool_rows", divup(m, br), divup(g, bg), 1, x, l, out, m, g, p, g, bg, br);
  return py::cast(out);
}
Obj kv_concat(Call& c) {
  auto x = c.tensor(0, 3), p = c.tensor(1, 2), y = c.tensor(2, 3);
  int m = x.size(0), h = x.size(1);
  require(narrow(x) && p.scalar_type() == x.scalar_type() &&
          y.scalar_type() == x.scalar_type() && x.size(2) == 128 && shape(p, {m, 64}) &&
          shape(y, {m, h, 192}) && separate(x, y) && separate(p, y));
  c.use_aux();
  c.warps = 4;
  c.stages = 1;
  c.run("_kv_concat_ascend_kernel", std::min(m * h, c.cores()), 1, 1, x.view(at::kShort),
        p.view(at::kShort), y.view(at::kShort), m, h, h * 128, 128, 64, 1);
  return py::none();
}
Obj swa(Call& c) {
  auto idx = c.tensor(0, 2), start = c.tensor(1, 1), seq = c.tensor(2, 1),
       gather = c.tensor(3, 1);
  int window = c.number(4, 1, 512), ratio = c.number(5, 1, 1024), k = c.number(6, 1, 512);
  int m = c.number(7, 1, 1 << 24), n = c.number(8, 1, 1 << 24), r = seq.numel(),
      t = idx.size(0);
  for (const auto& a : {idx, start, seq, gather}) require(a.scalar_type() == at::kInt);
  require(start.numel() == r + 1 && gather.numel() == r && idx.size(1) == k && t <= 16384 &&
          r <= 512 && !c.meta.tensorview);
  int width = divup(k + window, 128) * 128, workers = std::min(128, pow2(divup(t, r)));
  require(r * workers <= 65535);
  auto out = at::empty({t, width}, idx.options()), lens = at::empty({t}, idx.options());
  c.run("_fill_neg_one_kernel", divup(t * width, 4096), 1, 1, out, t * width, 4096);
  c.run("_combine_topk_swa_indices_kernel", r, workers, 1, out, width, lens, idx, k, start, seq,
        gather, m, n, k, ratio, window, pow2(k), pow2(window));
  return py::make_tuple(out, lens);
}
}  // namespace
void bind_npu_seq(py::module_& m) {
  bind(m, "fused_kda_gate_chunk_cumsum", scan,
       "flaggems_vllm.runtime.backend._ascend.ops.fused_kda_gate_chunk_cumsum",
       "flaggems_vllm.ops.fused_kda_gate_chunk_cumsum");
  bind(m, "combine_topk_swa_indices", swa,
       "flaggems_vllm.runtime.backend._ascend.ops.deepseek_v4_attention_combine_topk_swa_"
       "indices");
  bind(m, "pack_seq_triton", sequence<true>,
       "flaggems_vllm.runtime.backend._ascend.ops.pack_seq", "flaggems_vllm_cpp.npu.adapters");
  bind(m, "unpack_seq_triton", sequence<false>,
       "flaggems_vllm.runtime.backend._ascend.ops.unpack_seq");
  bind(m, "expand_pools_and_append_tail", pool,
       "flaggems_vllm.ops.expand_pools_and_append_tail",
       "flaggems_vllm.runtime.backend._ascend.ops.expand_pools_and_append_tail");
  bind(m, "fused_kimi_k3_mla_kv_concat", kv_concat,
       "flaggems_vllm.ops.fused_kimi_k3_mla_kv_concat",
       "flaggems_vllm.runtime.backend._ascend.ops.fused_kimi_k3_mla_kv_concat");
}
}  // namespace fgv
