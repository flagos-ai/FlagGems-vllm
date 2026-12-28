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
  c.run("_fused_q_kv_rmsnorm_medium_kernel", m, 2, 1, q, a, w, h, h, k, b, v, d, d, eps, m, h,
        d, 2048);
}
void launch_moe(Call& c, const T& x, const T& y, int m, int k, int h) {
  int size = x.element_size();
  if (m < 128) {
    c.warps = 2;
    c.run("_mthreads_moe_sum_pair_kernel", m, h / 128, 1, x, y, x, m, k, h, k * h, h, h, false,
          128, size);
  } else {
    c.stages = 3;
    c.run("_mthreads_moe_sum_mt_kernel", divup(h, 256), divup(m, 4), 1, x, y, x, m, h, k * h, h,
          h, m < 1024 ? 0 : 1, k, false, 4, 256, size);
  }
}
namespace {
Obj quant(Call& c) {
  auto x = c.tensor(0, 2);
  int group = c.number(1, 128, 128), m = x.size(0), d = x.size(1);
  float eps = c.scalar(2);
  auto dtype = c.none(3) ? py::handle(c.meta.default_dtype) : c.args[3];
  require(floats(x) && dtype.is(c.meta.e4m3) && eps > 0 && !c.boolean(4) && d % group == 0 &&
          x.stride(1) == 1);
  auto q = at::empty_like(x, x.options().dtype(at::kFloat8_e4m3fn));
  auto scales = at::empty({m, d / group}, x.options().dtype(at::kFloat));
  int ng = 1;
  while (ng < 8 && (d / group) % (ng * 2) == 0 && m * (d / group) / (2 * ng) >= 256) ng *= 2;
  c.warps = c.stages = 1;
  c.run("_per_token_group_quant_fp8_kernel", m * (d / group) / ng, 1, 1, x, q, scales, d, 0,
        eps, -448.f, 448.f, 1.f / 448.f, c.boolean(5), false, false, group, group, d / group,
        ng, false, false, true, true);
  return py::make_tuple(q, scales);
}
Obj cache(Call& c) {
  auto k = c.tensor(0, 2), out = c.tensor(1, 3), slots = c.tensor(2, 1);
  int page = out.size(1), m = k.size(0);
  require(narrow(k) && k.size(1) == 128 && out.scalar_type() == at::kByte &&
          out.size(2) == 132 && page <= 128 && slots.scalar_type() == at::kLong &&
          slots.numel() == m && slots.stride(0) == 1 && separate(out, k) &&
          separate(out, slots) && reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0 &&
          c.number(3, 128, 128) == 128 && PyUnicode_CheckExact(c.args[4].ptr()) &&
          c.args[4].cast<std::string>() == "ue8m0");
  auto flat = out.view({out.size(0), page * 132});
  auto values = flat.narrow(1, 0, page * 128).view(at::kFloat8_e4m3fn);
  auto scales = flat.narrow(1, page * 128, page * 4).view(at::kFloat);
  c.stages = 3;
  c.run("_indexer_k_quant_and_cache_kernel", m, 1, 1, k, values, scales, slots, page * 33,
        page * 132, page, 1, 128, 128, false, true, pow2(m), false);
  return py::none();
}
Obj inv(Call& c) {
  auto x = c.tensor(0, 3), pos = c.tensor(1, 1), cs = c.weight(2, 2);
  int m = x.size(0), h = x.size(1), groups = c.number(3, 1, 256), per = c.number(4, 1, 128);
  auto eps = c.scalar(8);
  require(x.scalar_type() == at::kBFloat16 && h == groups * per && x.size(2) == 512 &&
          pos.scalar_type() == at::kLong && pos.numel() == m && pos.stride(0) == 1 &&
          cs.size(1) == 64 && cs.scalar_type() == at::kFloat && eps > 0 &&
          (c.none(9) || c.args[9].is(c.meta.e4m3)) && !c.boolean(10));
  c.number(5, 448, 448);
  c.number(6, 64, 64);
  c.number(7, 128, 128);
  int aligned = divup(m, 4) * 4, tile = m >= 128 ? 8 : 1;
  auto q = at::empty({groups, m, 512 * per}, x.options().dtype(at::kFloat8_e4m3fn));
  auto s = at::empty({groups, 4 * per, aligned}, x.options().dtype(at::kFloat));
  c.warps = tile == 8 ? 4 : 1;
  c.stages = 1;
  c.run("_fused_inv_rope_fp8_quant_heads", aligned, divup(h, tile), 1, x, pos, cs, q, s, m, h,
        per, h * 512, 512, 64, aligned, eps, tile, false);
  return py::make_tuple(q.transpose(0, 1), s.transpose(1, 2).narrow(1, 0, m).transpose(0, 1));
}
}  // namespace
void resolve_vendor(const std::string& name, Binding& b) {
  const std::string base = "flaggems_vllm.runtime.backend._mthreads.";
  const std::string ops = base + "ops.";
  constexpr auto adapters = "flaggems_vllm_cpp.musa.adapters";
  if (name == "fused_recurrent_kda_fwd") {
    b.entry = b.kernel = base + "FLA." + name;
    b.adapter = adapters;
  } else if (name == "triton_ihc_post") {
    b.kernel = ops + "ihc_post";
  } else if (name == "ple_gate") {
    b.adapter = "flaggems_vllm.runtime.backend._mthreads.ops.ple_gate";
  } else if (name == "triton_ihc_pre" || name == "hc_combine" ||
             name == "per_token_group_quant_fp8" ||
             name == "fused_kimi_k3_mla_key_concat_kv_cache_insert" ||
             name == "fused_kimi_k3_mla_decode_q_concat_kv_cache_insert" ||
             name == "fused_kimi_k3_mla_key_concat_ds_mla_insert" ||
             name == "fused_kimi_k3_mla_decode_q_concat_ds_mla_insert") {
    // MUSA selects the launch plan but reuses the public kernel body.
    b.entry = ops + (name == "triton_ihc_pre" ? "ihc_pre" : name);
  } else if (name == "moe_sum" || name == "gemma_rms_norm" || name == "fused_add_rms_norm" ||
             name == "fused_q_kv_rmsnorm" || name == "topk_softplus_sqrt" ||
             name == "mhc_pre_broadcast" || name == "fused_mla_kv_concat" ||
             name == "fused_qk_norm_rope" || name == "fused_qk_rmsnorm_rope_gate" ||
             name == "grouped_topk" || name == "fused_indexer_weight_scale" ||
             name == "fused_inv_rope_fp8_quant") {
    b.entry = b.kernel = ops + b.entry.substr(b.entry.rfind('.') + 1);
    if (name == "mhc_pre_broadcast" || name == "fused_qk_norm_rope" ||
        name == "fused_qk_rmsnorm_rope_gate")
      b.adapter = adapters;
  }
}
void bind_vendor(py::module_& m) {
  bind(m, "per_token_group_quant_fp8", quant);
  bind(m, "indexer_k_quant_and_cache", cache);
  bind(m, "fused_inv_rope_fp8_quant", inv);
}
}  // namespace fgv
