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
// Mirror the vendor single-pass UB budget for the joint Q/KV kernel.
Obj qkv(Call& c) {
  auto q = c.tensor(0, 2), k = c.tensor(1, 2), w = c.weight(2, 1), v = c.weight(3, 1);
  int m = q.size(0), h = q.size(1), d = k.size(1);
  require(floats(q) && k.scalar_type() == q.scalar_type() &&
          w.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type() &&
          w.numel() == h && v.numel() == d && k.size(0) == m && q.stride(1) == 1 &&
          k.stride(1) == 1 && m <= 1024 && h <= 8192 && d <= 8192);
  const int row_bytes = (4 + q.element_size()) * pow2(std::max(h, d));
  const int tile = std::min(pow2(m), int(std::bit_floor(unsigned((128 * 1024) / row_bytes))));
  auto y = at::empty_like(q), z = at::empty_like(k);
  c.warps = 8;
  c.run(c.meta.has_tle && narrow(q) ? "_rmsnorm_uni_sp_wub_kernel" : "_rmsnorm_uni_sp_kernel",
        divup(m, tile), 2, 1, q, y, w, h, h, k, z, v, d, d, c.scalar(4), m, h, d, pow2(h),
        pow2(d), tile);
  return py::make_tuple(y, z);
}
Obj gemma(Call& c) {
  auto x = c.tensor(0, 2), w = c.weight(1, 1);
  int m = x.size(0), d = x.size(1);
  require(floats(x) && x.scalar_type() == w.scalar_type() && d == w.numel() && d <= 6144 &&
          d >= 16 && std::has_single_bit(unsigned(d)));
  int rows = divup(m, (m >= 3072 ? 2 : 1) * c.cores()), grid = divup(m, rows);
  bool paired = rows > 1;
  auto out = at::empty_like(x);
  c.warps = 8;
  if (paired && !c.meta.has_tle)
    c.run("_gemma_rms_norm_bm2_kernel", grid, 1, 1, out, x, w, m, c.scalar(2), rows, d, d, 1, 1,
          true);
  else
    c.run("_gemma_rms_norm_kernel", grid, 1, 1, out, x, w, m, c.scalar(2), rows, d, d, 1, 1,
          true, paired ? 2 : 1, c.meta.has_tle);
  return py::cast(out);
}
Obj moe(Call& c) {
  auto x = c.tensor(0, 3), y = c.tensor(1, 2);
  int m = x.size(0), k = x.size(1), d = x.size(2);
  require(floats(x) && shape(y, {m, d}) && y.scalar_type() == x.scalar_type() && c.none(2) &&
          separate(x, y) && d >= 128 && d <= 4096 && k <= 4 && m < 1024);
  c.warps = 1;
  const bool piped = c.meta.pipeline;
  if (d % 128) {
    int block = std::min(2048, pow2(d)), count = m * divup(d, block);
    c.run("_strided_tle_kernel", std::min(count, c.cores()), 1, 1, x, y, x, count, k, d, k * d,
          d, 1, d, 1, 0, 0, false, block, piped, piped ? 2 : 1);
  } else {
    require(narrow(x) || m < 128 || d % 1024);
    int block = std::min(d & -d, 4096);
    while (block > 128 && m * (d / block) < 64) block /= 2;
    int rows = std::min(int(std::bit_floor(unsigned(k))), 8192 / block),
        count = m * (d / block);
    c.run("_dense_persistent_tle_kernel", std::min(count, c.cores()), 1, 1, x, y, x, count, k,
          d, block, rows, false, false, true, true, c.meta.has_tle, piped, piped ? 2 : 1);
  }
  return py::none();
}
Obj gate(Call& c) {
  auto x = c.tensor(0, 2), g = c.tensor(1, 2);
  int m = x.size(0), d = x.size(1), per = divup(d, 12288);
  require(floats(x) && x.scalar_type() == g.scalar_type() && shape(g, x.sizes()) && d <= 16384);
  auto out = at::empty_like(x);
  c.stages = 1;
  if (m > 1 && d % (128 * per) == 0 && g.stride(-1) == 1) {
    c.run("_gate_sigmoid_mul_tiles", std::min(m * per, c.cores()), 1, 1, x, g, out, m * per, d,
          per, false, d / per);
  } else {
    // The Ascend entry delegates these dense layouts to its flat kernel.
    c.use_aux();
    c.warps = 4;
    int block = x.numel() <= 2048 ? 1024 : 2048;
    c.run("_flat_gate", divup(x.numel(), block), 1, 1, x, g, out, int(x.numel()), block);
  }
  return py::cast(out);
}
Obj scale(Call& c) {
  auto w = c.tensor(0, 2), s = c.tensor(1, 3);
  int m = w.size(0), h = w.size(1), n = w.numel();
  // FP32 hits the gated TLE scale path, which is not covered by this kernel.
  require(narrow(w) && s.scalar_type() == at::kFloat && shape(s, {m, h, 1}) && n <= (1 << 26));
  auto out = at::empty({m, h}, s.options());
  int block = std::min(8192, pow2(n));
  c.run("fused_indexer_weight_scale_kernel", divup(n, block), 1, 1, w, s, out, n, c.scalar(2),
        h, h, 1, h, 1, true, block);
  return py::cast(out);
}
Obj expand(Call& c) {
  auto x = c.tensor(0, 2);
  int m = x.size(0), h = x.size(1), n = c.number(1, 1, 8);
  require(floats(x) && x.stride(1) == 1 && h >= 64 && h <= 16384 && x.numel() * n < (1 << 30));
  int bh = std::min(pow2(h), h > 4096 && m <= 64 ? 1024 : 512);
  int br = m <= 16 ? pow2(m) : (m <= 1024 ? 32 : 64);
  br = std::min(br, int(65536 / (bh * x.element_size())));
  while (br > 1 && divup(m, br) * divup(h, bh) < c.cores() / 2) br /= 2;
  auto y = at::empty({m, n, h}, x.options());
  c.warps = 2;
  c.run("_hc_expand_persistent_kernel", std::min(divup(m, br) * divup(h, bh), c.cores()), 1, 1,
        x, y, m, h, n, h, 1, br, bh);
  return py::cast(y);
}
Obj combine(Call& c) {
  auto x = c.tensor(0, 2), b = c.tensor(1, 2);
  int h = c.number(3, 1, 8), m = x.size(0), d = b.size(1);
  auto i = c.tensor(2, 2);
  require(h == 4 && d >= 128 && d <= 4096);
  require(floats(x) && floats(b) && floats(i) && shape(i, {m, h}) && b.size(0) == m &&
          x.size(1) == d * h && x.stride(1) == 1 && b.stride(1) == 1 && i.stride(1) == 1);
  c.warps = 4;
  c.stages = 1;
  auto y = at::empty_like(x);
  c.use_aux();
  int cols = divup(d, 512);
  require(cols <= c.cores());
  c.run("_combine_static", std::min(m, c.cores() / cols), cols, 1, x, b, i, y, m, d, h, 512);
  return py::cast(y);
}
Obj pad(Call& c) {
  auto x = c.first;
  int extra = c.number(1, 0, 1024);
  require(floats(x) && x.dim() >= 2);
  int m = x.size(0), h = x.size(1), in = x.numel() / m, tail = in / h;
  require(int64_t(h + extra) * tail * m < (1LL << 30));
  int out = (h + extra) * tail;
  require(std::has_single_bit(unsigned(out)) && (out == in || out == 2 * in));
  auto sizes = x.sizes().vec();
  sizes[1] += extra;
  auto y = at::empty(sizes, x.options());
  int block = std::min(4096, out), per = divup(out, block);
  int rows = std::min({128, 16384 / block, pow2(divup(m, c.cores()))}),
      tiles = divup(m, rows) * per;
  auto unit = narrow(x) ? at::kShort : at::kInt;
  c.warps = 4;
  c.stages = 1;
  c.run("_pad_regular_rows", std::min(tiles, c.cores()), 1, 1, x.view(unit), y.view(unit), m,
        tiles, in, out, per, in, 1, rows, block);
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
  // The Ascend entry explicitly delegates this small-M range to the shared launch.
  require(x.numel() / h < 8192 && h >= 128 && h <= 4096 && h != 1024 &&
          !(h == 4096 && x.numel() / h == 4096) && !c.meta.tensorview && x.stride(-1) == 1 &&
          residual.stride(-1) == 1);
  c.use_aux();
  c.stages = 1;
  c.run("_add_norm", std::min(int(x.numel() / h), c.cores()), 1, 1, x, residual, w, c.scalar(4),
        int(x.numel() / h), h, pow2(h));
  return py::make_tuple(c.args[0], c.args[1]);
}
}  // namespace
void bind_npu_dense(py::module_& m) {
  bind(m, "fused_q_kv_rmsnorm", qkv,
       "flaggems_vllm.runtime.backend._ascend.ops.deepseek_v4_attention_fused_q_kv_rmsnorm");
  bind(m, "moe_sum", moe, "flaggems_vllm.runtime.backend._ascend.ops.moe_sum");
  bind(m, "fused_add_rms_norm", add_rms,
       "flaggems_vllm.runtime.backend._ascend.ops.fused_add_rms_norm",
       "flaggems_vllm_cpp.npu.adapters");
  bind(m, "gemma_rms_norm", gemma, "flaggems_vllm.runtime.backend._ascend.ops.gemma_rms_norm");
  bind(m, "hc_combine", combine, "flaggems_vllm.runtime.backend._ascend.ops.hc_combine",
       "flaggems_vllm_cpp.npu.adapters");
  bind(m, "fused_indexer_weight_scale", scale,
       "flaggems_vllm.runtime.backend._ascend.ops.fused_indexer_weight_scale");
  bind(m, "gate_sigmoid_mul", gate,
       "flaggems_vllm.runtime.backend._ascend.ops.gate_sigmoid_mul",
       "flaggems_vllm_cpp.npu.adapters");
  bind(m, "hc_expand", expand, "flaggems_vllm.runtime.backend._ascend.ops.hc_expand");
  bind(m, "pad_indexer_heads", pad,
       "flaggems_vllm.runtime.backend._ascend.ops.pad_indexer_heads");
}
}  // namespace fgv
