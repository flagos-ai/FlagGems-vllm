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
void bind_npu_dense(py::module_& m);
void bind_npu_seq(py::module_& m);
void bind_npu_quant(py::module_& m);
void bind_npu_attention(py::module_& m);
void bind_npu_route(py::module_& m);
void bind_npu_decode(py::module_& m);
void bind_npu_mhc(py::module_& m);
void bind_npu_additional(py::module_& m);
void bind_npu(py::module_& m) {
  bind_npu_additional(m);
  bind_npu_dense(m);
  bind_npu_seq(m);
  bind_npu_quant(m);
  bind_npu_attention(m);
  bind_npu_route(m);
  bind_npu_decode(m);
  bind_npu_mhc(m);
}
}  // namespace fgv
