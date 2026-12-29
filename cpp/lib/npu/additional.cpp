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
Obj add_rms(Call& c) {
  const auto x = c.tensor(0, 2), z = c.tensor(1, 2), w = c.weight(3, 1);
  const int m = x.size(0), d = x.size(1);
  auto shape_arg = c.args[2];
  require((PyTuple_CheckExact(shape_arg.ptr()) || PyList_CheckExact(shape_arg.ptr())) &&
          py::len(shape_arg) == 1 && floats(x) && shape(z, x.sizes()) &&
          x.scalar_type() == z.scalar_type() && x.scalar_type() == w.scalar_type() &&
          d == w.numel() && m <= 65535 && d >= 16 && d <= 4096);
  auto width = shape_arg[py::int_(0)];
  int overflow = 0;
  require(PyLong_CheckExact(width.ptr()) &&
          PyLong_AsLongAndOverflow(width.ptr(), &overflow) == d && !overflow);
  const float eps = c.scalar(4);
  require(eps > 0);
  const int rows = divup(m, c.cores());
  auto out = at::empty_like(x);
  c.run("add_rms_norm_kernel", divup(m, rows), 1, 1, out, x, z, w, m, eps, rows, d, pow2(d),
        c.meta.has_tle);
  return py::cast(out);
}

Obj cumsum(Call& c) {
  const auto x = c.tensor(0, 1);
  const int n = x.numel();
  require(x.scalar_type() == at::kLong && x.stride(0) == 1 && n <= 1024);
  auto y = at::empty_like(x);
  c.run("_group_list_cumsum_kernel", 1, 1, 1, x, y, n, pow2(n));
  return py::cast(y);
}

Obj epilogue(Call& c) {
  const auto x = c.tensor(0, 2), ids = c.tensor(1, 2), pos = c.tensor(2, 1);
  const int m = x.size(0), top = x.size(1), pools = c.number(4, 1, 512);
  const bool compact = c.boolean(6);
  require(x.scalar_type() == at::kFloat && ids.scalar_type() == at::kLong &&
          pos.scalar_type() == at::kLong && shape(ids, x.sizes()) && pos.numel() == m &&
          c.number(3, 0, 0) == 0 && c.number(5, 4, 4) == 4 && top <= pools && m <= kMaxGridX);
  auto out =
      at::empty({m, 1, compact ? pools + 1 : pools * 4 + 3}, x.options().dtype(at::kInt));
  c.run("_indexer_epilogue_kernel", m, 1, 1, x, ids, pos, out, 0, top, pools, 4,
        pow2(pools * 4), compact);
  return py::cast(out);
}

Obj token_int8(Call& c) {
  const auto x = c.tensor(0, 2);
  const int m = x.size(0), n = x.size(1), cap = c.cores();
  require(floats(x) && x.stride(1) == 1 && n >= 128 && n <= 8192 && n % 16 == 0);
  // Defer to the vendor launcher when the raw CANN tile implementation is active.
  require(!c.meta.raw_quant);
  auto q = at::empty_like(x, x.options().dtype(at::kChar));
  auto scale = at::empty({m, 1}, x.options().dtype(at::kFloat));
  const int block = pow2(n);
  c.warps = 1;

  c.run("_per_token_quant_int8_kernel", std::min(m, cap), 1, 1, x, q, scale, m, n, n, 1, block,
        false);
  return py::make_tuple(q, scale);
}

Obj hc_mix(Call& c) {
  const auto x = c.tensor(0, 2), gate = c.tensor(1, 2);
  const int m = x.size(0), width = x.size(1), hc = c.number(2, 1, 8);
  require(floats(x) && shape(gate, x.sizes()) && gate.scalar_type() == x.scalar_type() &&
          width % hc == 0 && x.stride(1) == 1 && gate.stride(1) == 1 && width <= 32768);
  const int d = width / hc, bm = m <= 2 && x.scalar_type() == at::kBFloat16 ? 1 : 8;
  auto out = at::empty({m, d}, x.options());
  c.use_aux();
  c.warps = 4;
  c.stages = 1;
  c.run("_dense_hc_gate_mix", std::min(c.cores(), divup(m, bm) * divup(d, 512)), 1, 1, x, gate,
        out, m, d, hc, bm);
  return py::cast(out);
}

}  // namespace
void bind_npu_additional(py::module_& m) {
  bind(m, "hc_gate_mix", hc_mix, "flaggems_vllm.runtime.backend._ascend.ops.hc_gate_mix",
       "flaggems_vllm_cpp.npu.adapters");
  bind(m, "add_rms_norm", add_rms, "flaggems_vllm.runtime.backend._ascend.ops.add_rms_norm");
  bind(m, "group_list_cumsum", cumsum,
       "flaggems_vllm.runtime.backend._ascend.ops.group_list_cumsum");
  bind(m, "indexer_epilogue", epilogue,
       "flaggems_vllm.runtime.backend._ascend.ops.indexer_epilogue");
  bind(m, "per_token_quant_int8", token_int8,
       "flaggems_vllm.runtime.backend._ascend.ops.per_token_quant_int8");
}
}  // namespace fgv
