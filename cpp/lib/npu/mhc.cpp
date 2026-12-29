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
Obj post(Call& c) {
  auto x = c.first, residual = c.tensor(1, 3, false, Input::ReadOnlyStrided),
       gate = c.tensor(2, 2, false, Input::ReadOnlyStrided);
  require(x.dim() == 2 && narrow(x) && residual.scalar_type() == x.scalar_type() &&
          gate.scalar_type() == at::kFloat && residual.numel() > 0 &&
          residual.numel() < (1LL << 30) &&
          shape(residual, {x.size(0), gate.size(1), x.size(1)}) && gate.size(0) == x.size(0));
  int n = x.size(0), d = x.size(1), h = gate.size(1);
  require(h <= 16 && d <= 16384);
  int block = h <= 4 ? 512 : 128, blocks = divup(d, block);
  if (!x.is_contiguous() || !residual.is_contiguous() || !gate.is_contiguous()) {
    x = x.contiguous();
    residual = residual.contiguous();
    gate = gate.contiguous();
    c.after_copy();
  }
  auto out = at::empty_like(residual);
  c.use_aux();
  c.warps = 4;
  c.stages = 1;
  c.run("_ihc_post_grid", std::min(n * blocks, c.cores()), 1, 1, x, residual, gate, out, n, h,
        pow2(h), d, block, blocks);
  return py::cast(out);
}

Obj mhc(Call& c) {
  // The original dispatcher selects the tiled launcher on builds without TLE.
  require(c.meta.has_tle);
  auto x = c.tensor(0, 3), w = c.weight(1, 2), s = c.tensor(2, 1), b = c.tensor(3, 1);
  int n = x.size(0), d = x.size(-1), k = 4 * d;
  require(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kFloat && x.size(1) == 4 &&
          n <= 1024 && d >= 256 && d <= 4096 && d % 256 == 0 && shape(w, {24, k}) &&
          s.numel() == 3 && b.numel() == 24 && s.scalar_type() == at::kFloat &&
          b.scalar_type() == at::kFloat);
  float rms = c.scalar(4), pre = c.scalar(5), sink = c.scalar(6), mult = c.scalar(7);
  int rep = c.number(8, 1, 20);
  auto a = at::empty({n, 4, 1}, s.options()), mat = at::empty({n, 4, 4}, s.options()),
       y = at::empty({n, d}, x.options());
  int block = std::clamp(pow2(divup(n, 16)), 16, 128);
  c.number(9, 1, 1);
  c.use_aux();
  int bt = std::max(32, block), stride = divup(n, bt) * bt;
  auto packed = at::zeros({k, 32}, x.options());
  packed.narrow(1, 0, 24).copy_(w.t());
  c.after_copy();
  auto sq = at::empty({stride}, s.options()), mix = at::empty({32, stride}, s.options());
  auto weights = at::empty({4, stride}, s.options());
  c.run("mhc_pre_ascend_tle_proj_kernel", divup(n, block), 1, 1, x, packed, mix, sq, n, k, k,
        32, stride, 32, block, 512, 256);
  c.run("mhc_pre_ascend_tle_mix_kernel", stride / bt, 1, 1, mix, sq, s, b, weights, a, mat, n,
        k, stride, rms, pre, sink, mult, rep, 32, bt, false);
  c.run("mhc_pre_ascend_tle_reduce_kernel", divup(n, 32), 1, 1, weights, x, y, n, d, stride, k,
        d, 32, 256);
  return py::make_tuple(a, mat, y);
}
}  // namespace
void bind_npu_mhc(py::module_& m) {
  bind(m, "triton_ihc_post", post, "ihc.ihc_post", "flaggems_vllm_cpp.npu.adapters",
       Input::ReadOnlyStrided);
  bind(m, "mhc_pre", mhc, "flaggems_vllm.ops.mhc.mhc_pre",
       "flaggems_vllm.runtime.backend._ascend.ops.mhc_pre");
}
}  // namespace fgv
