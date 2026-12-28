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

#include <ATen/ops/empty.h>
#include <torch/csrc/autograd/python_variable.h>

#include <cstdint>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {

// Reuse _LaunchPlan's generated launcher. Its ABI checks and module lifetime
// stay with _capture_launch, including both scratch slots and constexpr args.
void submit(py::handle plan, py::handle stream,
            std::initializer_list<py::handle> operands) {
  py::tuple head = plan.attr("head"), meta = plan.attr("metadata"),
            tail = plan.attr("trailing");
  py::tuple args(head.size() + 1 + meta.size() + operands.size() + tail.size());
  size_t i = 0;
  for (auto t : head)
    args[i++] = t;
  args[i++] = stream;
  for (auto t : meta)
    args[i++] = t;
  for (auto t : operands)
    args[i++] = t;
  for (auto t : tail)
    args[i++] = t;
  // The tuple is already complete. Avoid pybind11 unpacking and rebuilding it.
  auto *result = PyObject_CallObject(plan.attr("launch").ptr(), args.ptr());
  if (!result)
    throw py::error_already_set();
  Py_DECREF(result);
}

py::object wrap(at::Tensor t) {
  auto *obj = THPVariable_Wrap(t);
  if (!obj)
    throw py::error_already_set();
  return py::reinterpret_steal<py::object>(obj);
}

// A miss returns None before submitting anything. In particular, a failed
// combine must propagate to the caller without a second forward submission.
py::object replay(py::tuple inputs, double scale, int device, py::object stream,
                  py::function lookup, py::function workspace) {
  if (inputs.size() != 5)
    return py::none();
  constexpr at::ScalarType types[] = {at::kBFloat16, at::kBFloat16, at::kInt,
                                      at::kFloat, at::kInt};
  int bits = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    bits <<= 2;
    auto obj = inputs[i];
    if (i >= 3 && obj.is_none())
      continue;
    if (!THPVariable_CheckExact(obj.ptr()))
      return py::none();
    const auto &t = THPVariable_Unpack(obj.ptr());
    if (!t.is_cuda() || t.get_device() != device ||
        t.scalar_type() != types[i] || t.dim() != (i < 3 ? 3 : 1) ||
        !t.is_contiguous())
      return py::none();
    // Match _spec_bits, including views into larger KV cache allocations.
    if (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16)
      bits |= 1;
    if (t.storage().nbytes() > INT32_MAX)
      bits |= 2;
  }
  const auto &q = THPVariable_Unpack(inputs[0].ptr());
  const auto &kv = THPVariable_Unpack(inputs[1].ptr());
  const auto &idx = THPVariable_Unpack(inputs[2].ptr());
  const auto sq = q.size(0), hq = q.size(1), dqk = q.size(2);
  const auto skv = kv.size(0), topk = idx.size(2);
  const bool sink = !inputs[3].is_none(), length = !inputs[4].is_none();
  if (!sq || !skv || !topk || kv.size(1) != 1 || kv.size(2) != dqk ||
      idx.size(0) != sq || idx.size(1) != 1 ||
      (sink && THPVariable_Unpack(inputs[3].ptr()).size(0) != hq) ||
      (length && THPVariable_Unpack(inputs[4].ptr()).size(0) != sq))
    return py::none();

  auto hit = lookup(device, sq, hq, topk, dqk, skv, sink, length, bits);
  if (hit.is_none())
    return py::none();
  py::tuple entry = hit[py::int_(0)];
  const auto splits = hit[py::int_(1)].cast<int64_t>();
  py::tuple fixed = entry[0].attr("trailing");
  // Contiguous singleton dimensions need not have canonical strides.
  if (fixed.size() < 4 || fixed[0].cast<int64_t>() != q.stride(0) ||
      fixed[1].cast<int64_t>() != q.stride(1) ||
      fixed[2].cast<int64_t>() != kv.stride(0) ||
      fixed[3].cast<int64_t>() != idx.stride(0))
    return py::none();

  constexpr int dv = 512;
  auto y = wrap(at::empty({sq, hq, dv}, q.options()));
  auto m = wrap(at::empty({sq, hq}, q.options().dtype(at::kFloat)));
  auto l = wrap(at::empty({sq, hq}, q.options().dtype(at::kFloat)));
  py::object op = y, ml = y;
  if (splits > 1) {
    py::tuple pair =
        workspace(inputs[0].attr("device"), stream, sq * splits * hq, dv);
    op = pair[0];
    ml = pair[1];
  }
  py::float_ s(scale);
  submit(entry[0], stream,
         {inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], s, y, m, l, op,
          ml});
  if (splits > 1)
    submit(entry[1], stream, {op, ml, inputs[3], y, m, l});
  return py::make_tuple(y, m, l);
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("replay", &replay); }
