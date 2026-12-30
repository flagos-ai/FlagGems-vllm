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
// The device multiplies grid X by the warp count. Split long rows along
// another axis, preserving the logical row number and the scale strides.
int tiles(int rows) { return divup(rows, kMaxGridX); }
Obj quant(Call& c) {
  auto x = c.tensor(0, 2);
  int group = c.number(1, 1, 8192), m = x.size(0), d = x.size(1);
  auto eps = c.scalar(2);
  require(floats(x) && eps > 0 && std::has_single_bit(unsigned(group)) && d % group == 0 &&
          !c.boolean(4));
  const py::handle format = c.none(3) ? py::handle(c.meta.default_dtype) : c.args[3];
  const bool fp32 = format.is(c.meta.fp32);
  require(fp32 || format.is(c.meta.e4m3));
  c.use_aux();
  auto q = at::empty_like(x, x.options().dtype(fp32 ? at::kFloat : at::kFloat8_e4m3fn));
  auto s = at::empty({m, d / group}, x.options().dtype(at::kFloat));
  int groups = x.numel() / group;
  c.run("_quant", std::min(groups, kMaxGridX), 1, 1, x, fp32 ? q : q.view(at::kByte), s, eps,
        groups, group, c.boolean(5), fp32);
  return py::make_tuple(q, s);
}
Obj cache(Call& c) {
  auto k = c.tensor(0, 2), cache = c.tensor(1, 3), slots = c.tensor(2, 1);
  int page = cache.size(1);
  require(narrow(k) && k.size(1) == 128 && slots.numel() == k.size(0) &&
          slots.scalar_type() == at::kLong && cache.scalar_type() == at::kByte &&
          cache.size(2) == 132 && page <= 128 && cache.data_ptr() &&
          reinterpret_cast<uintptr_t>(cache.data_ptr()) % 4 == 0 && separate(k, cache) &&
          separate(slots, cache) && c.number(3, 128, 128) == 128 &&
          PyUnicode_CheckExact(c.args[4].ptr()) && c.args[4].cast<std::string>() == "ue8m0");
  c.use_aux();
  auto scales =
      cache.view({cache.size(0), -1}).narrow(1, page * 128, page * 4).view(at::kFloat);
  int m = k.size(0), y = tiles(m);
  c.run("_cache", divup(m, y), y, 1, k, cache, scales, slots, int(cache.size(0)), m, page);
  return py::none();
}
Obj inv(Call& c) {
  auto x = c.tensor(0, 3), p = c.tensor(1, 1), table = c.tensor(2, 2);
  int m = x.size(0), h = x.size(1), g = c.number(3, 1, 128), per = c.number(4, 1, 128);
  auto eps = c.scalar(8);
  require(narrow(x) && eps > 0 && p.numel() == m && p.scalar_type() == at::kLong &&
          table.scalar_type() == at::kFloat && table.size(1) == 64 && x.size(2) == 512 &&
          g * per == h && c.args[9].is(c.meta.e4m3) && !c.boolean(10));
  c.number(5, 448, 448);
  c.number(6, 64, 64);
  c.number(7, 128, 128);
  c.use_aux();
  int aligned = divup(m, 4) * 4;
  auto q = at::empty({g, m, 512 * per}, x.options().dtype(at::kFloat8_e4m3fn));
  auto s = at::empty({g, 4 * per, aligned}, x.options().dtype(at::kFloat));
  int z = tiles(aligned);
  c.run("_inv", divup(aligned, z), h, z, x, p, table, q.view(at::kByte), s, m, eps, h, per);
  return py::make_tuple(q.transpose(0, 1), s.narrow(2, 0, m).transpose(1, 2).transpose(0, 1));
}
Obj grouped(Call& c) {
  const auto x = c.first, bias = c.weight(6, -1);
  require(x.dim() == 2);
  int e = x.size(1), groups = c.number(1, 1, 8), keep = c.number(2, 1, 4);
  int m = x.size(0), k = c.number(3, 1, 16), width = e / groups;
  require(e <= 1024 && e % groups == 0 && width >= 2 && keep <= groups &&
          (groups == 1 || std::has_single_bit(unsigned(width))) && k <= keep * width &&
          floats(x) && floats(bias) && bias.numel() == e && c.none(8));
  bool fast = e <= 256 && k <= 8 && (groups == 1 || (width <= 32 && width * keep <= 128));
  int pitch = m == 1 ? e : x.stride(0), y = tiles(m);
  auto w = at::empty({m, k}, x.options().dtype(at::kFloat)),
       idx = at::empty({m, k}, x.options().dtype(at::kInt));
  int scoring = c.number(7, 0, 1);
  c.use_aux();
  // The kernel indexes the contiguous bias by flat expert ID.
  const float scale = c.args[5] && PyLong_CheckExact(c.args[5].ptr())
                          ? static_cast<float>(c.number(5, std::numeric_limits<int>::min(),
                                                        std::numeric_limits<int>::max()))
                          : c.scalar(5);
  c.run("_route", divup(m, y), y, 1, x, bias, w, idx, scale, m, pitch, e, pow2(e), groups, keep,
        k, c.boolean(4), scoring == 1, fast);
  return py::make_tuple(w, idx);
}
}  // namespace
void bind_mlu_routing(py::module_& m) {
  constexpr auto fp8 = "flaggems_vllm_cpp.mlu.fp8";
  bind(m, "per_token_group_quant_fp8", quant, nullptr, fp8);
  bind(m, "indexer_k_quant_and_cache", cache, nullptr, fp8);
  bind(m, "fused_inv_rope_fp8_quant", inv, nullptr, fp8);
  bind(m, "grouped_topk", grouped, nullptr, "flaggems_vllm_cpp.mlu.routing", Input::Pitched);
}
}  // namespace fgv
