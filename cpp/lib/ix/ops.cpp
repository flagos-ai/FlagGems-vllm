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
void launch_qkv(Call& c, const T& q, const T& k, const T& w, const T& v, const T& a, const T& b,
                float eps) {
  int m = q.size(0), h = q.size(1), d = k.size(1);
  require(h == 2048 && d == 512);
  c.stages = 3;
  if (m < 32) {
    c.run("_fused_q_kv_rmsnorm_small_kernel", m, 2, 1, q, a, w, h, h, k, b, v, d, d, eps, m, h,
          d, 1, 4096);
  } else {
    int rows = m < 128 ? 1 : 4;
    c.warps = m < 128 ? 2 : 8;
    c.run("_fused_q_kv_rmsnorm_tile_kernel", divup(m, rows), 2, 1, q, a, w, h, h, k, b, v, d, d,
          eps, m, h, d, rows, rows == 1 ? 1024 : 512);
  }
}
void launch_moe(Call& c, const T& x, const T& y, int m, int k, int h) {
  int size = x.element_size();
  if (m < 128) {
    c.warps = 8;
    c.run("_iluvatar_moe_sum_pair_kernel", m, divup(h, 2048), 1, x, y, m, k, h, k * h, h, h,
          2048, size);
  } else {
    c.warps = 16;
    c.stages = 3;
    c.run("_iluvatar_moe_sum_mt_kernel", divup(h, 1024), divup(m, 2), 1, x, y, m, h, k * h, h,
          h, m < 1024 ? 0 : 1, k, 2, 1024, size);
  }
}
void resolve_vendor(const std::string& name, Binding& b) {
  constexpr auto base = "flaggems_vllm.runtime.backend._iluvatar.ops.";
  if (name == "moe_sum" || name == "gemma_rms_norm" || name == "fused_add_rms_norm" ||
      name == "fused_q_kv_rmsnorm" || name == "topk_softplus_sqrt") {
    b.entry = b.kernel = base + b.entry.substr(b.entry.rfind('.') + 1);
  }
}
namespace {
Obj indexer_norm(Call& c) {
  const auto x = c.tensor(0, 2), w = c.weight(1, 1), bias = c.weight(2, 1);
  const int m = x.size(0), d = c.number(3, 128, 128);
  const auto eps = c.scalar(4);
  require(floats(x) && x.size(1) == d && w.numel() == d && bias.numel() == d &&
          w.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat &&
          x.stride(1) == 1 && eps > 0 && c.none(5));
  auto y = at::empty_like(x);
  c.stages = 1;
  c.run("_fused_indexer_k_norm_kernel", m, 1, 1, x, w, bias, y, m, d, d, 1, 1, 1, eps, 1, 1);
  return py::cast(y);
}

Obj mhc_post(Call& c) {
  const auto x = c.tensor(0, 2), residual = c.tensor(1, 3);
  const auto post = c.weight(2, -1), mix = c.weight(3, 3);
  const int m = x.size(0), h = x.size(1);
  // Only the public TRANSPOSED layout stores coefficients as mix[t, j, i].
  // Delegate other layouts (including non-contiguous views) to the original.
  require(c.args[4].is(c.defaults[4]) && x.scalar_type() == at::kBFloat16 &&
          residual.scalar_type() == at::kBFloat16 && shape(residual, {m, 4, h}) &&
          post.scalar_type() == at::kFloat && mix.scalar_type() == at::kFloat &&
          (shape(post, {m, 4}) || shape(post, {m, 4, 1})) && shape(mix, {m, 4, 4}) &&
          h >= 128 && h <= 8192);
  auto y = at::empty_like(residual);
  const int block = std::min(pow2(h), 2048);
  const int bucket = m <= 64 ? 1 : (m <= 512 ? 2 : 3);
  c.warps = std::clamp(block / 128, 1, 16);
  c.stages = 1;
  c.run("mhc_post_kernel_hc_mult_4", m, divup(h, block), 1, mix, residual, post, x, y, 16, 4, 1,
        bucket, h, block);
  return py::cast(y);
}

Obj token_int8(Call& c) {
  const auto x = c.tensor(0, 2);
  const int m = x.size(0), n = x.size(1);
  require(floats(x) && x.stride(1) == 1 && n >= 128 && n <= 8192 && n % 16 == 0 &&
          reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0);
  auto q = at::empty_like(x, x.options().dtype(at::kChar));
  auto scales = at::empty({m, 1}, x.options().dtype(at::kFloat));
  const int block = pow2(n);
  const bool reduce = x.scalar_type() == at::kBFloat16 && block > 128;
  const int parts = reduce && block >= 2048 && m == 1 ? 2 : 1;
  c.warps = std::clamp(block / 256, 1, 8);
  c.stages = 1;
  c.run("_per_token_quant_int8_kernel", m, parts, 1, x, q, scales, m, n, n, 1, block, 1,
        block == 128 ? 16 : 8, 1, false, reduce ? 8 : 0, parts);
  return py::make_tuple(q, scales);
}
}  // namespace

void bind_vendor(py::module_& m) {
  bind(m, "fused_indexer_k_norm", indexer_norm);
  bind(m, "mhc_post", mhc_post, "mhc.mhc_post");
  bind(m, "per_token_quant_int8", token_int8);
}
}  // namespace fgv
