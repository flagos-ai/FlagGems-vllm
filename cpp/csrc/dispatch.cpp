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
#include <torch/csrc/jit/frontend/tracer.h>
#include <optional>
#include <unordered_map>

namespace fgv {
namespace {
thread_local std::unordered_map<std::string, uint64_t> native_calls;

bool capturing(flag_gems::backend::RawStreamType stream) {
#if defined(BACKEND_MLU)
  cnrtQueueCaptureStatus_t status;
  TORCH_CHECK(cnrtQueueIsCapturing(stream, &status) == cnrtSuccess,
              "Cannot query MLU queue capture status");
  TORCH_CHECK(status != cnrtQueueCaptureStatusInvalidated, "Invalidated MLU capture");
  return status == cnrtQueueCaptureStatusActive;
#elif defined(BACKEND_NPU)
  aclmdlRICaptureStatus status{};
  aclmdlRI graph = nullptr;
  TORCH_CHECK(aclmdlRICaptureGetInfo(stream, &status, &graph) == ACL_SUCCESS,
              "Cannot query Ascend stream capture status");
  TORCH_CHECK(status != ACL_MODEL_RI_CAPTURE_STATUS_INVALIDATED, "Invalidated NPU capture");
  return status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE;
#else
  return triton_jit::stream_is_capturing(reinterpret_cast<void*>(stream));
#endif
}
}  // namespace

void bind(py::module_& m, const char* op, Wrapper wrapper, const char* module,
          const char* auxiliary, Input input) {
  const std::string name(op);
  if (!m.attr("_enabled_ops").contains(py::str(name)) ||
      m.attr("_modules").contains(py::str(name)))
    return;
  const std::string leaf(module ? module : op);
  const std::string path =
      leaf.starts_with("flaggems_vllm.") ? leaf : "flaggems_vllm.ops." + leaf;
  auto mod = py::module_::import(path.c_str());
  const Obj original = mod.attr(op);
#if defined(BACKEND_NPU)
  // Never install a generic launcher over an active vendor or version override.
  const Obj current = py::module_::import("flaggems_vllm").attr(op);
  if (!current.is(original)) return;
#endif
  const Obj torch = py::module_::import("torch");
  const Obj compiling = torch.attr("compiler").attr("is_compiling");
  Metadata meta;
  meta.source = mod.attr("__file__").cast<std::string>();
  if (auxiliary)
    meta.auxiliary = py::module_::import(auxiliary).attr("__file__").cast<std::string>();
  meta.tensor_type = torch.attr("Tensor");
  meta.parameter_type = torch.attr("nn").attr("Parameter");
  meta.fp32 = torch.attr("float32");
  meta.fp16 = torch.attr("float16");
  meta.bf16 = torch.attr("bfloat16");
  meta.e4m3 = torch.attr("float8_e4m3fn");
  if (name == "per_token_group_quant_fp8") meta.default_dtype = mod.attr("SUPPORTED_FP8_DTYPE");
#if defined(BACKEND_NPU)
  meta.vector_cores = m.attr("_vector_cores").cast<int>();
  const char* feature = name == "gemma_rms_norm" ? "_HAS_TLE_RANGE_LOOP_VECTORIZE"
                        : name == "moe_sum"      ? "HAS_TLE_LOAD"
                        : name == "mhc_pre"      ? "_HAS_TLE"
                                                 : "HAS_TLE";
  meta.has_tle = py::getattr(mod, feature, py::bool_(false)).cast<bool>();
  if (name == "add_rms_norm")
    meta.has_tle = mod.attr("_HAS_TLE_RANGE_LOOP_VECTORIZE").cast<bool>();
  if (name == "per_token_quant_int8")
    meta.raw_quant = mod.attr("_supports_row_tiles")(torch.attr("device")("npu")).cast<bool>();
  meta.pipeline = py::getattr(mod, "HAS_TLE_PIPELINE", py::bool_(false)).cast<bool>();
  meta.tensorview = py::getattr(mod, "HAS_TENSORVIEW", py::bool_(false)).cast<bool>();
  if (name == "silu_and_mul_quant") {
    // The vendor selects a signed, truncating int8 format on 910B.
    const auto ops = py::module_::import("flaggems_vllm.ops.silu_and_mul_quant");
    const Obj dtype = ops.attr("fp8_dtype")("npu");
    const auto fmt = ops.attr("_fp8_fmt")(dtype).cast<py::tuple>();
    meta.int8_trunc = dtype.is(torch.attr("int8")) && fmt[0].cast<int>() == 8;
  }
#else
  if (name == "silu_and_mul_quant") {
    const Obj device = py::module_::import("flaggems_vllm.runtime").attr("device").attr("name");
    meta.default_dtype = mod.attr("_setup_fp8")(torch.attr("device")(device));
  }
#endif
  if (name == "fused_recurrent_kda_fwd") {
    const Obj logger = mod.attr("logger");
    meta.debug_enabled = logger.attr("isEnabledFor");
    meta.debug = logger.attr("debug");
    meta.debug_level = py::module_::import("logging").attr("DEBUG");
#if defined(BACKEND_NPU)
    meta.debug_message = py::str("GEMS_ASCEND FUSED_RECURRENT_KDA_FWD");
#else
    meta.debug_message = py::str("GEMS FUSED_RECURRENT_KDA_FWD");
#endif
  }
  const auto inspect = py::module_::import("inspect");
  const auto sig = inspect.attr("signature")(original);
  const auto empty = inspect.attr("Parameter").attr("empty");
  std::vector<std::string> keys;
  std::vector<Obj> defaults;
  size_t positional = 0;
  for (auto p : sig.attr("parameters").attr("values")()) {
    keys.push_back(py::str(p.attr("name")));
    defaults.push_back(p.attr("default"));
    if (p.attr("kind").cast<int>() == 1) ++positional;
  }
  TORCH_CHECK(keys.size() <= 32 && positional, "Invalid operator signature: ", name);
  m.attr("_modules")[py::str(name)] = py::str(path);
  m.def(op, [=](py::args args, py::kwargs kw) -> Obj {
    Call c{meta};
    try {
      require(args.size() <= positional);
      for (size_t i = 0; i < args.size(); ++i) c.args[i] = args[i];
      for (auto entry : kw) {
        require(PyUnicode_CheckExact(entry.first.ptr()));
        const auto it = std::find(keys.begin(), keys.end(), entry.first.cast<std::string>());
        require(it != keys.end());
        auto& slot = c.args[it - keys.begin()];
        require(!slot);
        slot = entry.second;
      }
      for (size_t i = args.size(); i < keys.size(); ++i) {
        if (!c.args[i]) {
          require(!defaults[i].is(empty));
          c.args[i] = defaults[i];
        }
      }
      c.first = c.tensor(0, -1, input == Input::ReadOnlyStrided, input);
      const c10::DeviceGuard guard(c.first.device());
      require(!torch::jit::tracer::isTracing() && !compiling().cast<bool>());
      c.stream = flag_gems::backend::getRawStream(
          flag_gems::backend::getCurrentStream(c.first.device()));
      // Warm launches can be recorded. Forbid JIT compilation during capture
      // even if the installed JIT cannot identify this vendor's stream.
#if defined(BACKEND_NPU)
      c.capturing = capturing(c.stream);
#else
      std::optional<triton_jit::ScopedFreeze> freeze;
      if (capturing(c.stream)) freeze.emplace();
#endif
      auto out = wrapper(c);
      TORCH_CHECK(c.launches || !c.first.numel(), "Fast path did not launch: ", name);
      ++native_calls[name];
      return out;
    } catch (Unsupported&) {
      TORCH_CHECK(!c.launches, "Rejected arguments after launch: ", name);
    }
    return original(*args, **kw);
  });
}

void bind_ops(py::module_& m) {
  m.attr("_wrapper_abi") = FGV_WRAPPER_ABI;
  m.attr("_modules") = py::dict();
  m.def("_native_calls", [](const std::string& name) {
    auto it = native_calls.find(name);
    return it == native_calls.end() ? uint64_t{0} : it->second;
  });
  auto dispatch = py::module_::import("flaggems_vllm_cpp.dispatch");
  if (dispatch.attr("WRAPPER_ABI").cast<int>() != FGV_WRAPPER_ABI)
    throw py::import_error("FlagGems-vllm wrapper ABI mismatch");
  const Obj enabled = dispatch.attr("ENABLED_OPS")[m.attr("backend")];
  if (!py::len(enabled)) return;
  m.attr("_enabled_ops") = enabled;
#if defined(BACKEND_NPU)
  const auto triton = py::module_::import("triton");
  const int cores = triton.attr("runtime")
                        .attr("driver")
                        .attr("active")
                        .attr("utils")
                        .attr("get_aivector_core_num")()
                        .cast<int>();
  TORCH_CHECK(cores > 0 && cores <= 65535, "Invalid Ascend vector core count");
  m.attr("_vector_cores") = cores;
  // The vendor implementation owns a name before common registration.
  bind_npu(m);
#endif
  bind_cast(m);
  bind_dense(m);
  bind_sequence(m);
  bind_decode(m);
  bind_routing(m);
  bind_attention(m);
#if defined(BACKEND_MLU)
  bind_mlu_routing(m);
  bind_mlu_sampling(m);
#endif
  py::delattr(m, "_enabled_ops");
}
}  // namespace fgv
