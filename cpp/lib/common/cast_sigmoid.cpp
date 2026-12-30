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
Obj cast_sigmoid(Call& c) {
  const auto& x = c.first;
  require(floats(x) && (c.none(2) || c.args[2].is(c.meta.fp32)));
  auto dtype = x.scalar_type();
  if (!c.none(1)) {
    if (c.args[1].is(c.meta.fp32))
      dtype = at::kFloat;
    else if (c.args[1].is(c.meta.fp16))
      dtype = at::kHalf;
    else if (c.args[1].is(c.meta.bf16))
      dtype = at::kBFloat16;
    else
      throw Unsupported{};
  }

#if defined(BACKEND_NPU)
  require(x.numel() < (1LL << 30));
#endif
  auto y = at::empty(x.sizes(), x.options().dtype(dtype));
  if (x.numel() == 0) return py::cast(y);
#if defined(BACKEND_NPU)
  const auto input = x.contiguous();
  if (!x.is_contiguous()) c.after_copy();
  constexpr int block = 4096;
  const int n = x.numel();
  c.warps = 8;
  c.stages = 1;
  if (divup(n, block) > c.cores()) {
    c.use_aux();
    c.run("_cast_grid_stride", c.cores(), 1, 1, input, y, n, block, c.cores());
  } else {
    c.run("_cast_sigmoid_kernel", divup(n, block), 1, 1, input, y, n, block);
  }
  return py::cast(y);
#else
  constexpr int block = 8192;
  constexpr int64_t limit = std::min<int64_t>(int64_t(Platform::max_grid_x(1)) * block,
                                              std::numeric_limits<int>::max());
  const auto input = x.contiguous();
  auto launch = [&](const T& src, const T& dst, int n) {
    c.run<Platform::max_grid_x(1)>("_cast_sigmoid_kernel", divup(n, block), 1, 1, src, dst, n,
                                   block);
  };
  if (x.numel() <= limit) {
    launch(input, y, x.numel());
    return py::cast(y);
  }
  auto src = input.view({-1});
  auto dst = y.view({-1});
  for (int64_t i = 0; i < x.numel(); i += limit) {
    int n = std::min(limit, x.numel() - i);
    launch(src.narrow(0, i, n), dst.narrow(0, i, n), n);
  }
  return py::cast(y);
#endif
}
}  // namespace
void bind_cast(py::module_& m) {
#if defined(BACKEND_NPU)
  constexpr auto auxiliary = "flaggems_vllm_cpp.npu.adapters";
#else
  constexpr auto auxiliary = nullptr;
#endif
  bind(m, "cast_sigmoid", cast_sigmoid, nullptr, auxiliary, Input::ReadOnlyStrided);
}
}  // namespace fgv
