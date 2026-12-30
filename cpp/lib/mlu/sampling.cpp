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
Obj sample(Call& c) {
  auto x = c.tensor(0, 2), idx = c.tensor(1, 1), t = c.tensor(2, 1), seed = c.tensor(3, 1),
       pos = c.tensor(4, 1);
  int n = x.size(0), v = x.size(1);
  // Bound the partial buffers and final reduction even for very wide vocabularies.
  int b = std::min(divup(v, 1024), 256);
  require(floats(x) && index_type(idx) && t.scalar_type() == at::kFloat &&
          seed.scalar_type() == at::kLong && pos.scalar_type() == at::kLong &&
          idx.numel() == n && pos.numel() == n && t.numel() == seed.numel() &&
          x.stride(1) == 1 && !c.boolean(6) && c.none(7) && c.none(8) && !c.boolean(9) &&
          c.none(10) && c.none(11) && c.none(12));
  // A length-one vector can be contiguous with stride != 1. Reinterpreting
  // int64 as pairs of int32 still requires a unit last stride.
  require(seed.stride(0) == 1 && pos.stride(0) == 1);
  auto out = at::empty_like(pos), ids = at::empty({n, b}, pos.options()),
       mx = at::empty({n, b}, t.options());
  c.use_aux();
  auto seeds = seed.view(at::kInt), positions = pos.view(at::kInt);
  bool apply = c.boolean(5);
  for (int start = 0; start < n; start += kMaxGridX) {
    c.run("_sample", std::min(n - start, kMaxGridX), b, 1, x, idx, t, seeds, positions, ids, mx,
          out, start, v, b, apply);
  }
  if (b > 1) {
    c.use_original();
    for (int start = 0; start < n; start += kMaxGridX) {
      c.run("_gumbel_combine_kernel", std::min(n - start, kMaxGridX), 1, 1, ids, b, mx, b, out,
            b, pow2(b), start, true);
    }
  }
  return py::cast(out);
}

}  // namespace
void bind_mlu_sampling(py::module_& m) {
  bind(m, "gumbel_sample", sample, nullptr, "flaggems_vllm_cpp.mlu.sampling");
}
}  // namespace fgv
