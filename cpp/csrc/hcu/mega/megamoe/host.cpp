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

// Optional gfx938 Eager host launcher for FP8 MegaMoE.
//
// Boundary with libtriton_jit: Python owns Triton warmup, HCU compile knobs
// (waves_per_eu, kpack, sched_latency, local use_buffer_ops, TLE layouts),
// dynamic-T specialization, and HIP module lifetime. Direct submission is
// isolated inside Launch::fire() so warmed 41-arg templates can be patched and
// launched across 40 layers without per-layer argument re-marshalling.

#include <c10/core/ScalarType.h>
#include <c10/core/TensorImpl.h>
#include <c10/core/UndefinedTensorImpl.h>
#include <c10/hip/HIPStream.h>
#include <c10/util/intrusive_ptr.h>
#include <hip/hip_runtime_api.h>
#include <pybind11/pybind11.h>
#include <torch/csrc/autograd/python_variable.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <type_traits>

namespace flaggems_vllm::hcu {
namespace {
using Word = uint64_t;
using WeakImplPtr = c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>;

constexpr int kHostPlanAbiVersion = 2;
constexpr size_t kHeaderWords = 6;
constexpr size_t kTrailingScratchWords = 2;
constexpr size_t kMaxWords = 96;
constexpr int kMaxTokens = 1024;
constexpr size_t kMaskWords = (kMaxTokens + 63) / 64;
constexpr int64_t kHidden = 5120;
constexpr int64_t kIntermediate = 2304;
constexpr int64_t kTopK = 6;
constexpr int64_t kExperts = 384;
constexpr int64_t kLocalExperts = 48;
constexpr int64_t kWorld = 8;

constexpr int64_t kSharedW1Bytes = 2 * kIntermediate * kHidden;
constexpr int64_t kSharedW2Bytes = kHidden * kIntermediate;
constexpr int64_t kSharedS1Bytes = 2 * kIntermediate * 4;
constexpr int64_t kSharedS2Bytes = kHidden * 4;
constexpr int64_t kSharedBaseBytes =
    kSharedW1Bytes + kSharedW2Bytes + kSharedS1Bytes + kSharedS2Bytes;

constexpr size_t kWeightCacheSize = 128;  // power of 2; covers 40+ MoE layers
constexpr size_t kWeightProbeLen = 8;
constexpr size_t kOutputViewCacheSize = 4;

constexpr std::array<int64_t, 12> kPackedW1Shape = {
    kLocalExperts, (2 * kIntermediate) / 256, kHidden / 128, 2, 2, 2, 4, 2, 2, 16, 2, 8};
constexpr std::array<int64_t, 2> kPackedS1Shape = {kLocalExperts, 2 * kIntermediate};
constexpr std::array<int64_t, 11> kPackedW2Shape = {
    kLocalExperts, kHidden / 128, kIntermediate / 128, 2, 2, 4, 2, 2, 16, 2, 8};
constexpr std::array<int64_t, 2> kPackedS2Shape = {kLocalExperts, kHidden};

PyObject* kStrStorage = nullptr;
PyObject* kStrSharedBase = nullptr;

enum class PrepareStatus {
  kReady,
  kFallback,
  kError,
};

// Header words: [0]=hipFunction_t, [1..3]=gridXYZ, [4]=blockDimX, [5]=sharedBytes.
// Words [6..nwords-1] hold kernel arguments + two trailing null scratch pointers.
struct Launch {
  Word words[kMaxWords];
  void* args[kMaxWords];
  size_t nwords = 0;

  void bind_args() {
    for (size_t i = kHeaderWords; i < nwords; ++i) args[i - kHeaderWords] = words + i;
  }

  hipError_t fire(hipStream_t stream) {
    return hipModuleLaunchKernel(
        reinterpret_cast<hipFunction_t>(words[0]), static_cast<unsigned int>(words[1]),
        static_cast<unsigned int>(words[2]), static_cast<unsigned int>(words[3]),
        static_cast<unsigned int>(words[4]), 1, 1, static_cast<unsigned int>(words[5]),
        stream, args, nullptr);
  }
};

struct WeightCacheSlot {
  PyObject* weak_weights = nullptr;
  std::optional<WeakImplPtr> impls[5];
  Word ptrs[5] = {};
  bool cuda_verified = false;

  void clear() {
    Py_CLEAR(weak_weights);
    for (auto& w : impls) w.reset();
    std::memset(ptrs, 0, sizeof(ptrs));
    cuda_verified = false;
  }
};

struct WeightCache {
  std::array<WeightCacheSlot, kWeightCacheSize> slots;
  uint64_t hits = 0;
  uint64_t misses = 0;

  void clear() {
    for (auto& slot : slots) slot.clear();
  }
};

struct OutputViewSlot {
  int64_t rows = 0;
  PyObject* view_obj = nullptr;
};

struct HostPlanObject {
  PyObject_HEAD
  int device;
  int cap_tokens;
  int block_m;
  bool is_bitmap;
  bool has_placement;
  bool has_shared;
  bool poisoned;
  at::ScalarType ids_scalar_type;
  double output_scale;
  uint64_t valid_rows_mask[kMaskWords];

  Word prep_words[kMaxWords];
  size_t prep_nwords;
  int prep_rows_idx;
  int prep_max_blocks_idx;
  int prep_sh_base_clr_idx;

  Word main_words[kMaxWords];
  size_t main_nwords;
  int main_tokens_idx;
  int main_output_idx;

  PyTypeObject* weights_type;
  PyObject* output_obj;
  Word output_data_ptr;
  OutputViewSlot output_views[kOutputViewCacheSize];
  size_t output_view_next;

  // Production CUDA cache and CPU pack_for_test cache are strictly isolated.
  WeightCache* weight_cache;
  WeightCache* test_weight_cache;
  uint64_t launch_calls;
  uint64_t launch_rejects;
  uintptr_t last_launch_stream;
};

inline bool check_aligned_ptr(const at::Tensor& t, Word& out_ptr) {
  out_ptr = reinterpret_cast<Word>(t.const_data_ptr());
  return out_ptr != 0 && (out_ptr & 15) == 0;
}

inline bool check_device_contig(const at::Tensor& t, int device, bool require_cuda) {
  return (!require_cuda || (t.is_cuda() && t.get_device() == device)) && t.is_contiguous();
}

template <size_t N>
inline bool matches_shape(c10::IntArrayRef sizes, const std::array<int64_t, N>& expected) {
  if (sizes.size() != N) return false;
  for (size_t i = 0; i < N; ++i) {
    if (sizes[i] != expected[i]) return false;
  }
  return true;
}

inline bool validate_weight_impl(const c10::TensorImpl* impl, int idx, int device,
                                 bool require_cuda) {
  if (require_cuda && (!impl->device().is_cuda() || impl->device().index() != device)) {
    return false;
  }
  if (!impl->is_contiguous()) return false;
  const at::ScalarType dtype = c10::typeMetaToScalarType(impl->dtype());
  switch (idx) {
    case 0: return dtype == at::kFloat8_e4m3fn && matches_shape(impl->sizes(), kPackedW1Shape);
    case 1: return dtype == at::kFloat && matches_shape(impl->sizes(), kPackedS1Shape);
    case 2: return dtype == at::kFloat8_e4m3fn && matches_shape(impl->sizes(), kPackedW2Shape);
    case 3: return dtype == at::kFloat && matches_shape(impl->sizes(), kPackedS2Shape);
    case 4: return dtype == at::kByte && impl->dim() == 1 && impl->numel() >= kSharedBaseBytes;
    default: return false;
  }
}

inline bool validate_output_tensor(const HostPlanObject* self, PyObject* cur_output_obj,
                                   bool require_cuda) {
  if (cur_output_obj != self->output_obj || !THPVariable_CheckExact(self->output_obj)) {
    return false;
  }
  const auto& out = THPVariable_Unpack(self->output_obj);
  return check_device_contig(out, self->device, require_cuda) &&
         out.scalar_type() == at::kBFloat16 && !out.requires_grad() && out.dim() == 2 &&
         out.size(0) == self->cap_tokens && out.size(1) == kHidden &&
         reinterpret_cast<Word>(out.const_data_ptr()) == self->output_data_ptr &&
         self->main_words[self->main_output_idx] == self->output_data_ptr;
}

void HostPlan_dealloc(PyObject* obj) {
  auto* self = reinterpret_cast<HostPlanObject*>(obj);
  for (WeightCache** cp : {&self->weight_cache, &self->test_weight_cache}) {
    if (*cp) {
      (*cp)->clear();
      delete *cp;
      *cp = nullptr;
    }
  }
  for (size_t i = 0; i < kOutputViewCacheSize; ++i) {
    Py_CLEAR(self->output_views[i].view_obj);
    self->output_views[i].rows = 0;
  }
  Py_CLEAR(self->weights_type);
  Py_CLEAR(self->output_obj);
  Py_TYPE(self)->tp_free(obj);
}

bool extract_weight_impls(const HostPlanObject* self, PyObject* storage, PyObject* shared_base,
                          const c10::TensorImpl* cur_impls[5]) {
  if ((shared_base != Py_None) != self->has_shared) return false;
  if (!PyTuple_CheckExact(storage) || PyTuple_GET_SIZE(storage) != 4) return false;
  for (int i = 0; i < 4; ++i) {
    PyObject* item = PyTuple_GET_ITEM(storage, i);
    if (!THPVariable_CheckExact(item)) return false;
    cur_impls[i] = THPVariable_Unpack(item).unsafeGetTensorImpl();
  }
  if (self->has_shared) {
    if (!THPVariable_CheckExact(shared_base)) return false;
    cur_impls[4] = THPVariable_Unpack(shared_base).unsafeGetTensorImpl();
  } else {
    cur_impls[4] = cur_impls[0];
  }
  return true;
}

bool resolve_weights(HostPlanObject* self, WeightCache& cache, PyObject* weights,
                     bool require_cuda, Word out_experts[5]) {
  PyObject* storage = PyObject_GetAttr(weights, kStrStorage);
  if (!storage) {
    PyErr_Clear();
    return false;
  }
  PyObject* shared_base = PyObject_GetAttr(weights, kStrSharedBase);
  if (!shared_base) {
    Py_DECREF(storage);
    PyErr_Clear();
    return false;
  }

  const c10::TensorImpl* cur_impls[5] = {};
  if (!extract_weight_impls(self, storage, shared_base, cur_impls)) {
    Py_DECREF(storage);
    Py_DECREF(shared_base);
    return false;
  }

  const size_t base = (reinterpret_cast<uintptr_t>(weights) >> 4) & (kWeightCacheSize - 1);
  const int ncheck = self->has_shared ? 5 : 4;

  // Verify live member TensorImpl* identity + data() on cache hit so bypassing
  // Python immutability (e.g. object.__setattr__) while old tensors stay alive
  // cannot serve stale pointers.
  for (size_t probe = 0; probe < kWeightProbeLen; ++probe) {
    auto& slot = cache.slots[(base + probe) & (kWeightCacheSize - 1)];
    if (slot.weak_weights != nullptr && PyWeakref_GET_OBJECT(slot.weak_weights) == weights) {
      bool ok = !require_cuda || slot.cuda_verified;
      for (int i = 0; ok && i < ncheck; ++i) {
        auto live = slot.impls[i].has_value() ? slot.impls[i]->lock() : nullptr;
        if (!live || live.get() != cur_impls[i] ||
            !validate_weight_impl(live.get(), i, self->device, require_cuda) ||
            reinterpret_cast<Word>(live->data()) != slot.ptrs[i]) {
          ok = false;
        }
      }
      if (ok) {
        Py_DECREF(storage);
        Py_DECREF(shared_base);
        std::memcpy(out_experts, slot.ptrs, sizeof(slot.ptrs));
        ++cache.hits;
        return true;
      }
      slot.clear();
      break;
    }
  }

  ++cache.misses;
  bool valid = true;
  std::optional<WeakImplPtr> impls[5];
  for (int i = 0; i < 4; ++i) {
    const auto& t = THPVariable_Unpack(PyTuple_GET_ITEM(storage, i));
    if (!validate_weight_impl(t.unsafeGetTensorImpl(), i, self->device, require_cuda) ||
        !check_aligned_ptr(t, out_experts[i])) {
      valid = false;
      break;
    }
    impls[i] = WeakImplPtr(t.getIntrusivePtr());
  }
  if (valid) {
    if (self->has_shared) {
      const auto& sb = THPVariable_Unpack(shared_base);
      if (!validate_weight_impl(sb.unsafeGetTensorImpl(), 4, self->device, require_cuda) ||
          !check_aligned_ptr(sb, out_experts[4])) {
        valid = false;
      } else {
        impls[4] = WeakImplPtr(sb.getIntrusivePtr());
      }
    } else {
      out_experts[4] = out_experts[0];
      impls[4] = impls[0];
    }
  }

  Py_DECREF(storage);
  Py_DECREF(shared_base);
  if (!valid) return false;

  PyObject* wr = PyWeakref_NewRef(weights, nullptr);
  if (!wr) {
    PyErr_Clear();
    return true;
  }
  size_t dst = base;
  for (size_t probe = 0; probe < kWeightProbeLen; ++probe) {
    const size_t idx = (base + probe) & (kWeightCacheSize - 1);
    PyObject* existing = cache.slots[idx].weak_weights;
    if (existing == nullptr || PyWeakref_GET_OBJECT(existing) == Py_None) {
      dst = idx;
      break;
    }
  }
  auto& slot = cache.slots[dst];
  slot.clear();
  slot.weak_weights = wr;
  for (int i = 0; i < 5; ++i) slot.impls[i] = std::move(impls[i]);
  std::memcpy(slot.ptrs, out_experts, sizeof(slot.ptrs));
  slot.cuda_verified = require_cuda;
  return true;
}

PrepareStatus prepare_launch(HostPlanObject* self, WeightCache& cache, PyObject* hidden,
                             PyObject* ids, PyObject* mix, PyObject* weights, PyObject* placement,
                             PyObject* scale_obj, PyObject* cur_output_obj, bool require_cuda,
                             Launch& prep_out, Launch& main_out, int64_t& rows_out) {
  // Output buffer corruption or rebinding is a hard error (never a benign Triton fallback).
  if (!validate_output_tensor(self, cur_output_obj, require_cuda)) {
    PyErr_SetString(PyExc_RuntimeError,
                    "Hygon FP8 MegaMoE workspace output buffer is invalid or mutated");
    return PrepareStatus::kError;
  }
  if (Py_TYPE(weights) != self->weights_type || (placement != Py_None) != self->has_placement ||
      PyBool_Check(scale_obj)) {
    return PrepareStatus::kFallback;
  }
  const double scale = PyFloat_AsDouble(scale_obj);
  if (scale == -1.0 && PyErr_Occurred()) {
    PyErr_Clear();
    return PrepareStatus::kFallback;
  }
  if (scale != self->output_scale) return PrepareStatus::kFallback;
  if (!THPVariable_CheckExact(hidden) || !THPVariable_CheckExact(ids) ||
      !THPVariable_CheckExact(mix)) {
    return PrepareStatus::kFallback;
  }
  const auto& h = THPVariable_Unpack(hidden);
  const auto& id = THPVariable_Unpack(ids);
  const auto& mx = THPVariable_Unpack(mix);

  if (h.dim() != 2 || h.size(1) != kHidden) return PrepareStatus::kFallback;
  const int64_t rows = h.size(0);
  if (rows < 1 || rows > self->cap_tokens) return PrepareStatus::kFallback;
  const uint64_t mask_word = self->valid_rows_mask[static_cast<size_t>((rows - 1) >> 6)];
  if (((mask_word >> ((rows - 1) & 63)) & 1ULL) == 0) return PrepareStatus::kFallback;

  if (!check_device_contig(h, self->device, require_cuda) ||
      !check_device_contig(id, self->device, require_cuda) ||
      !check_device_contig(mx, self->device, require_cuda) ||
      h.scalar_type() != at::kBFloat16 || id.scalar_type() != self->ids_scalar_type ||
      mx.scalar_type() != at::kFloat || id.dim() != 2 || id.size(0) != rows ||
      id.size(1) != kTopK || mx.dim() != 2 || mx.size(0) != rows || mx.size(1) != kTopK) {
    return PrepareStatus::kFallback;
  }

  Word inputs[4] = {};
  if (!check_aligned_ptr(h, inputs[0]) || !check_aligned_ptr(id, inputs[1]) ||
      !check_aligned_ptr(mx, inputs[2])) {
    return PrepareStatus::kFallback;
  }
  inputs[3] = inputs[1];
  if (self->has_placement) {
    if (!THPVariable_CheckExact(placement)) return PrepareStatus::kFallback;
    const auto& pl = THPVariable_Unpack(placement);
    if (!check_device_contig(pl, self->device, require_cuda) || pl.scalar_type() != at::kLong ||
        pl.dim() != 1 || pl.size(0) != kExperts || !check_aligned_ptr(pl, inputs[3])) {
      return PrepareStatus::kFallback;
    }
  }

  Word experts[5] = {};
  if (!resolve_weights(self, cache, weights, require_cuda, experts)) {
    return PrepareStatus::kFallback;
  }

  const uint64_t r = static_cast<uint64_t>(rows);
  const uint64_t bm = static_cast<uint64_t>(self->block_m);
  const uint64_t sh_base_clr = (kWorld * r * kTopK) / bm + kLocalExperts;
  const uint64_t max_blocks = sh_base_clr + (r + bm - 1) / bm;

  prep_out.nwords = self->prep_nwords;
  std::memcpy(prep_out.words, self->prep_words, prep_out.nwords * sizeof(Word));
  std::memcpy(prep_out.words + kHeaderWords, inputs, sizeof(inputs));
  prep_out.words[1] = self->is_bitmap ? (r + (kExperts / 16) * ((r * kTopK + 31) / 32))
                                      : (r + (r * kTopK + 255) / 256);
  prep_out.words[self->prep_rows_idx] = r;
  prep_out.words[self->prep_max_blocks_idx] = max_blocks;
  if (self->prep_sh_base_clr_idx >= 0) prep_out.words[self->prep_sh_base_clr_idx] = sh_base_clr;
  prep_out.bind_args();

  main_out.nwords = self->main_nwords;
  std::memcpy(main_out.words, self->main_words, main_out.nwords * sizeof(Word));
  std::memcpy(main_out.words + kHeaderWords, experts, sizeof(experts));
  main_out.words[self->main_tokens_idx] = r;
  main_out.bind_args();

  rows_out = rows;
  return PrepareStatus::kReady;
}

PyObject* make_output_view(HostPlanObject* self, int64_t rows) {
  if (rows == self->cap_tokens) {
    Py_INCREF(self->output_obj);
    return self->output_obj;
  }
  for (size_t i = 0; i < kOutputViewCacheSize; ++i) {
    auto& slot = self->output_views[i];
    if (slot.rows == rows && slot.view_obj != nullptr) {
      const auto& v = THPVariable_Unpack(slot.view_obj);
      if (!v.requires_grad() && v.scalar_type() == at::kBFloat16 && v.dim() == 2 &&
          v.size(0) == rows && v.size(1) == kHidden && v.is_contiguous() &&
          reinterpret_cast<Word>(v.const_data_ptr()) == self->output_data_ptr) {
        Py_INCREF(slot.view_obj);
        return slot.view_obj;
      }
      Py_CLEAR(slot.view_obj);
      slot.rows = 0;
      break;
    }
  }
  PyObject* view = THPVariable_Wrap(THPVariable_Unpack(self->output_obj).narrow(0, 0, rows));
  if (!view) return nullptr;
  size_t dst = self->output_view_next;
  for (size_t i = 0; i < kOutputViewCacheSize; ++i) {
    if (self->output_views[i].view_obj == nullptr) {
      dst = i;
      break;
    }
  }
  auto& slot = self->output_views[dst];
  Py_XDECREF(slot.view_obj);
  Py_INCREF(view);
  slot.view_obj = view;
  slot.rows = rows;
  self->output_view_next = (dst + 1) % kOutputViewCacheSize;
  return view;
}

PyObject* launch_on_stream(HostPlanObject* self, hipStream_t stream, PyObject* const* args) {
  hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
  const hipError_t cap_rc = hipStreamIsCapturing(stream, &cap_status);
  if (cap_rc != hipSuccess) {
    return PyErr_Format(PyExc_RuntimeError, "hipStreamIsCapturing failed (%s: %s)",
                        hipGetErrorName(cap_rc), hipGetErrorString(cap_rc));
  }
  if (cap_status == hipStreamCaptureStatusInvalidated) {
    PyErr_SetString(PyExc_RuntimeError, "HIP stream capture is invalidated");
    return nullptr;
  }
  if (cap_status != hipStreamCaptureStatusNone) {
    ++self->launch_rejects;
    Py_RETURN_NONE;
  }

  Launch p, m;
  int64_t rows = 0;
  PyObject* out_view = nullptr;
  try {
    const PrepareStatus st =
        prepare_launch(self, *self->weight_cache, args[0], args[1], args[2], args[3], args[4],
                       args[5], args[6], /*require_cuda=*/true, p, m, rows);
    if (st == PrepareStatus::kError) return nullptr;
    if (st == PrepareStatus::kFallback) {
      ++self->launch_rejects;
      Py_RETURN_NONE;
    }
    // Prepare the returned output view BEFORE submitting prep so no Python/C++
    // exception can occur after kernel submission starts.
    out_view = make_output_view(self, rows);
    if (!out_view) return nullptr;
  } catch (const std::exception& e) {
    Py_XDECREF(out_view);
    return PyErr_Format(PyExc_RuntimeError, "%s", e.what());
  }

  // Record target HIP stream and launch. Once kernel submission begins, any
  // failure poisons the plan because prep may have advanced the EP8 epoch.
  self->last_launch_stream = reinterpret_cast<uintptr_t>(stream);
  hipError_t rc = p.fire(stream);
  if (rc != hipSuccess) {
    Py_DECREF(out_view);
    self->poisoned = true;
    return PyErr_Format(PyExc_RuntimeError,
                        "MegaMoE prep launch failed after submission entry (%s: %s); "
                        "workspace is now poisoned",
                        hipGetErrorName(rc), hipGetErrorString(rc));
  }
  rc = m.fire(stream);
  if (rc != hipSuccess) {
    Py_DECREF(out_view);
    self->poisoned = true;
    return PyErr_Format(PyExc_RuntimeError,
                        "MegaMoE main launch failed after prep submission (%s: %s); "
                        "workspace is now poisoned",
                        hipGetErrorName(rc), hipGetErrorString(rc));
  }
  ++self->launch_calls;
  return out_view;
}

bool check_plan_ready_and_device(HostPlanObject* self, bool& device_match) {
  if (self->poisoned) {
    PyErr_SetString(PyExc_RuntimeError,
                    "Hygon FP8 MegaMoE HostPlan is poisoned after a partial submission; "
                    "close and recreate the EP8 workspace group");
    return false;
  }
  int cur_dev = -1;
  const hipError_t dev_rc = hipGetDevice(&cur_dev);
  if (dev_rc != hipSuccess) {
    PyErr_Format(PyExc_RuntimeError, "hipGetDevice failed (%s: %s)",
                 hipGetErrorName(dev_rc), hipGetErrorString(dev_rc));
    return false;
  }
  device_match = (cur_dev == self->device);
  return true;
}

PyObject* HostPlan_launch_live(PyObject* obj, PyObject* const* args, Py_ssize_t nargs) {
  if (nargs != 7) {
    PyErr_SetString(PyExc_TypeError, "MegaMoEHostPlan.launch_live expects 7 arguments");
    return nullptr;
  }
  auto* self = reinterpret_cast<HostPlanObject*>(obj);
  bool device_match = false;
  if (!check_plan_ready_and_device(self, device_match)) return nullptr;
  if (!device_match) {
    ++self->launch_rejects;
    Py_RETURN_NONE;
  }
  hipStream_t stream = nullptr;
  try {
#ifdef USE_ROCM
    stream = c10::hip::getCurrentHIPStream(static_cast<c10::DeviceIndex>(self->device)).stream();
#else
    stream = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(self->device)).stream();
#endif
  } catch (const std::exception& e) {
    return PyErr_Format(PyExc_RuntimeError, "%s", e.what());
  }
  static_assert(std::is_same_v<decltype(stream), hipStream_t>);
  return launch_on_stream(self, stream, args);
}

PyObject* HostPlan_launch(PyObject* obj, PyObject* const* args, Py_ssize_t nargs) {
  if (nargs != 8) {
    PyErr_SetString(PyExc_TypeError, "MegaMoEHostPlan.launch expects 8 arguments");
    return nullptr;
  }
  auto* self = reinterpret_cast<HostPlanObject*>(obj);
  bool device_match = false;
  if (!check_plan_ready_and_device(self, device_match)) return nullptr;
  if (!device_match) {
    ++self->launch_rejects;
    Py_RETURN_NONE;
  }
  unsigned long long stream_addr = PyLong_AsUnsignedLongLong(args[0]);
  if (stream_addr == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
    PyErr_Clear();
    ++self->launch_rejects;
    Py_RETURN_NONE;
  }
  return launch_on_stream(self, reinterpret_cast<hipStream_t>(stream_addr), args + 1);
}

PyObject* HostPlan_pack_for_test(PyObject* obj, PyObject* const* args, Py_ssize_t nargs) {
  if (nargs != 6 && nargs != 7) {
    PyErr_SetString(PyExc_TypeError, "MegaMoEHostPlan.pack_for_test expects 6 or 7 arguments");
    return nullptr;
  }
  auto* self = reinterpret_cast<HostPlanObject*>(obj);
  if (self->poisoned) {
    PyErr_SetString(PyExc_RuntimeError, "MegaMoEHostPlan is poisoned");
    return nullptr;
  }
  PyObject* cur_output_obj = (nargs == 7) ? args[6] : self->output_obj;
  Launch p, m;
  int64_t rows = 0;
  try {
    if (!self->test_weight_cache) self->test_weight_cache = new WeightCache();
    const PrepareStatus st =
        prepare_launch(self, *self->test_weight_cache, args[0], args[1], args[2], args[3], args[4],
                       args[5], cur_output_obj, /*require_cuda=*/false, p, m, rows);
    if (st == PrepareStatus::kError) return nullptr;
    if (st == PrepareStatus::kFallback) Py_RETURN_NONE;
    PyObject* prep_b = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(p.words),
                                                 static_cast<Py_ssize_t>(p.nwords * sizeof(Word)));
    PyObject* main_b = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(m.words),
                                                 static_cast<Py_ssize_t>(m.nwords * sizeof(Word)));
    PyObject* out = make_output_view(self, rows);
    if (!prep_b || !main_b || !out) {
      Py_XDECREF(prep_b);
      Py_XDECREF(main_b);
      Py_XDECREF(out);
      return nullptr;
    }
    PyObject* res = Py_BuildValue("(KOKON)", static_cast<unsigned long long>(p.words[1]), prep_b,
                                  static_cast<unsigned long long>(m.words[1]), main_b, out);
    Py_DECREF(prep_b);
    Py_DECREF(main_b);
    return res;
  } catch (const std::exception& e) {
    return PyErr_Format(PyExc_RuntimeError, "%s", e.what());
  }
}

PyObject* HostPlan_stats(PyObject* obj, PyObject*) {
  auto* self = reinterpret_cast<HostPlanObject*>(obj);
  return Py_BuildValue("(KKKK)", static_cast<unsigned long long>(self->launch_calls),
                       static_cast<unsigned long long>(self->launch_rejects),
                       static_cast<unsigned long long>(self->weight_cache->hits),
                       static_cast<unsigned long long>(self->weight_cache->misses));
}

PyObject* HostPlan_test_cache_stats(PyObject* obj, PyObject*) {
  auto* self = reinterpret_cast<HostPlanObject*>(obj);
  const auto hits = self->test_weight_cache ? self->test_weight_cache->hits : 0ULL;
  const auto misses = self->test_weight_cache ? self->test_weight_cache->misses : 0ULL;
  return Py_BuildValue("(KK)", static_cast<unsigned long long>(hits),
                       static_cast<unsigned long long>(misses));
}

PyObject* HostPlan_reset_stats(PyObject* obj, PyObject*) {
  auto* self = reinterpret_cast<HostPlanObject*>(obj);
  self->launch_calls = self->launch_rejects = 0;
  self->weight_cache->hits = self->weight_cache->misses = 0;
  if (self->test_weight_cache) self->test_weight_cache->hits = self->test_weight_cache->misses = 0;
  Py_RETURN_NONE;
}

PyObject* HostPlan_prewarm_weights(PyObject* obj, PyObject* weights) {
  auto* self = reinterpret_cast<HostPlanObject*>(obj);
  if (self->poisoned) {
    PyErr_SetString(PyExc_RuntimeError, "MegaMoEHostPlan is poisoned");
    return nullptr;
  }
  if (Py_TYPE(weights) != self->weights_type) Py_RETURN_FALSE;
  Word experts[5] = {};
  try {
    if (resolve_weights(self, *self->weight_cache, weights, /*require_cuda=*/true, experts)) {
      Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
  } catch (const std::exception& e) {
    return PyErr_Format(PyExc_RuntimeError, "%s", e.what());
  }
}

PyObject* HostPlan_get_poisoned(PyObject* obj, void*) {
  return PyBool_FromLong(reinterpret_cast<HostPlanObject*>(obj)->poisoned ? 1 : 0);
}

PyObject* HostPlan_get_last_launch_stream(PyObject* obj, void*) {
  return PyLong_FromUnsignedLongLong(
      static_cast<unsigned long long>(reinterpret_cast<HostPlanObject*>(obj)->last_launch_stream));
}

PyGetSetDef HostPlan_getset[] = {
    {"poisoned", HostPlan_get_poisoned, nullptr, nullptr, nullptr},
    {"last_launch_stream", HostPlan_get_last_launch_stream, nullptr, nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

PyMethodDef HostPlan_methods[] = {
    {"launch_live",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(HostPlan_launch_live)),
     METH_FASTCALL, nullptr},
    {"launch",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(HostPlan_launch)),
     METH_FASTCALL, nullptr},
    {"pack_for_test",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(HostPlan_pack_for_test)),
     METH_FASTCALL, nullptr},
    {"stats", HostPlan_stats, METH_NOARGS, nullptr},
    {"test_cache_stats", HostPlan_test_cache_stats, METH_NOARGS, nullptr},
    {"reset_stats", HostPlan_reset_stats, METH_NOARGS, nullptr},
    {"prewarm_weights", HostPlan_prewarm_weights, METH_O, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

PyTypeObject make_host_plan_type() {
  PyTypeObject t{};
  t.ob_base = {PyObject_HEAD_INIT(nullptr) 0};
  t.tp_name = "flaggems_vllm._cpp_ops.MegaMoEHostPlan";
  t.tp_basicsize = sizeof(HostPlanObject);
  t.tp_flags = Py_TPFLAGS_DEFAULT;
  t.tp_dealloc = HostPlan_dealloc;
  t.tp_methods = HostPlan_methods;
  t.tp_getset = HostPlan_getset;
  return t;
}

PyTypeObject HostPlanType = make_host_plan_type();

PyObject* create_plan(PyObject*, PyObject* args) {
  int abi_version = 0, device = 0, cap_tokens = 0, block_m = 0;
  int is_bitmap = 0, has_placement = 0, has_shared = 0, ids_is_int64 = 0;
  double output_scale = 1.0;
  PyObject *valid_mask_obj = nullptr, *prep_bytes = nullptr, *main_bytes = nullptr;
  int prep_rows_idx = -1, prep_max_blocks_idx = -1, prep_sh_base_clr_idx = -1;
  int main_tokens_idx = -1, main_output_idx = -1;
  PyObject *weights_type = nullptr, *output_obj = nullptr;

  if (!PyArg_ParseTuple(args, "iiiippppdOOiiiOiiOO", &abi_version, &device, &cap_tokens, &block_m,
                        &is_bitmap, &has_placement, &has_shared, &ids_is_int64, &output_scale,
                        &valid_mask_obj, &prep_bytes, &prep_rows_idx, &prep_max_blocks_idx,
                        &prep_sh_base_clr_idx, &main_bytes, &main_tokens_idx, &main_output_idx,
                        &weights_type, &output_obj)) {
    return nullptr;
  }

  if (abi_version != kHostPlanAbiVersion) {
    return PyErr_Format(PyExc_ValueError, "HostPlan ABI mismatch: got %d, expected %d",
                        abi_version, kHostPlanAbiVersion);
  }
  if (cap_tokens < 1 || cap_tokens > kMaxTokens || block_m <= 0 || !std::isfinite(output_scale)) {
    PyErr_SetString(PyExc_ValueError, "invalid HostPlan geometry or scale");
    return nullptr;
  }
  if (!PyBytes_CheckExact(valid_mask_obj) ||
      PyBytes_GET_SIZE(valid_mask_obj) != static_cast<Py_ssize_t>(kMaskWords * sizeof(uint64_t))) {
    PyErr_SetString(PyExc_ValueError, "valid_rows_mask must be 128-byte bytes");
    return nullptr;
  }
  if (!PyBytes_CheckExact(prep_bytes) || !PyBytes_CheckExact(main_bytes)) {
    PyErr_SetString(PyExc_TypeError, "prep and main plans must be bytes");
    return nullptr;
  }
  const size_t pbytes = static_cast<size_t>(PyBytes_GET_SIZE(prep_bytes));
  const size_t mbytes = static_cast<size_t>(PyBytes_GET_SIZE(main_bytes));
  constexpr size_t kMinPrep = (kHeaderWords + 4 + kTrailingScratchWords) * sizeof(Word);
  constexpr size_t kMinMain = (kHeaderWords + 5 + kTrailingScratchWords) * sizeof(Word);
  if (pbytes % sizeof(Word) || pbytes > kMaxWords * sizeof(Word) || pbytes < kMinPrep ||
      mbytes % sizeof(Word) || mbytes > kMaxWords * sizeof(Word) || mbytes < kMinMain) {
    PyErr_SetString(PyExc_ValueError, "invalid prep or main plan size");
    return nullptr;
  }
  const int pn = static_cast<int>(pbytes / sizeof(Word));
  const int mn = static_cast<int>(mbytes / sizeof(Word));
  const int prep_lo = static_cast<int>(kHeaderWords + 4);
  const int prep_hi = pn - static_cast<int>(kTrailingScratchWords);
  const int main_lo = static_cast<int>(kHeaderWords + 5);
  const int main_hi = mn - static_cast<int>(kTrailingScratchWords);
  const bool distinct_prep =
      prep_rows_idx != prep_max_blocks_idx &&
      (prep_sh_base_clr_idx == -1 ||
       (prep_sh_base_clr_idx != prep_rows_idx && prep_sh_base_clr_idx != prep_max_blocks_idx));
  if (!distinct_prep || prep_rows_idx < prep_lo || prep_rows_idx >= prep_hi ||
      prep_max_blocks_idx < prep_lo || prep_max_blocks_idx >= prep_hi ||
      (prep_sh_base_clr_idx != -1 &&
       (prep_sh_base_clr_idx < prep_lo || prep_sh_base_clr_idx >= prep_hi)) ||
      (!is_bitmap && prep_sh_base_clr_idx < 0) || main_tokens_idx < main_lo ||
      main_tokens_idx >= main_hi || main_output_idx < main_lo || main_output_idx >= main_hi ||
      main_output_idx == main_tokens_idx) {
    PyErr_SetString(PyExc_ValueError, "invalid dynamic scalar or output slot index");
    return nullptr;
  }
  if (!PyType_Check(weights_type) || !THPVariable_CheckExact(output_obj)) {
    PyErr_SetString(PyExc_TypeError, "weights_type must be a type and output must be a Tensor");
    return nullptr;
  }

  Word out_ptr = 0;
  try {
    const auto& out = THPVariable_Unpack(output_obj);
    if (out.scalar_type() != at::kBFloat16 || out.requires_grad() || out.dim() != 2 ||
        out.size(0) != cap_tokens || out.size(1) != kHidden || !out.is_contiguous() ||
        !check_aligned_ptr(out, out_ptr)) {
      PyErr_SetString(PyExc_ValueError,
                      "output must be 16-byte-aligned contiguous BF16 [cap_tokens, 5120] "
                      "without grad");
      return nullptr;
    }
  } catch (const std::exception& e) {
    return PyErr_Format(PyExc_RuntimeError, "%s", e.what());
  }

  Word bound_out_ptr = 0;
  std::memcpy(&bound_out_ptr,
              PyBytes_AS_STRING(main_bytes) + static_cast<size_t>(main_output_idx) * sizeof(Word),
              sizeof(Word));
  if (bound_out_ptr != out_ptr) {
    PyErr_SetString(PyExc_ValueError,
                    "main plan output slot pointer does not match workspace output buffer");
    return nullptr;
  }

  auto* self = PyObject_New(HostPlanObject, &HostPlanType);
  if (!self) return nullptr;
  self->device = device;
  self->cap_tokens = cap_tokens;
  self->block_m = block_m;
  self->is_bitmap = is_bitmap != 0;
  self->has_placement = has_placement != 0;
  self->has_shared = has_shared != 0;
  self->poisoned = false;
  self->ids_scalar_type = ids_is_int64 ? at::kLong : at::kInt;
  self->output_scale = output_scale;
  std::memcpy(self->valid_rows_mask, PyBytes_AS_STRING(valid_mask_obj),
              sizeof(self->valid_rows_mask));
  self->prep_nwords = static_cast<size_t>(pn);
  std::memcpy(self->prep_words, PyBytes_AS_STRING(prep_bytes), pbytes);
  self->prep_rows_idx = prep_rows_idx;
  self->prep_max_blocks_idx = prep_max_blocks_idx;
  self->prep_sh_base_clr_idx = prep_sh_base_clr_idx;
  self->main_nwords = static_cast<size_t>(mn);
  std::memcpy(self->main_words, PyBytes_AS_STRING(main_bytes), mbytes);
  self->main_tokens_idx = main_tokens_idx;
  self->main_output_idx = main_output_idx;

  Py_INCREF(weights_type);
  self->weights_type = reinterpret_cast<PyTypeObject*>(weights_type);
  Py_INCREF(output_obj);
  self->output_obj = output_obj;
  self->output_data_ptr = out_ptr;
  for (size_t i = 0; i < kOutputViewCacheSize; ++i) {
    self->output_views[i] = {0, nullptr};
  }
  self->output_view_next = 0;
  self->weight_cache = self->test_weight_cache = nullptr;
  self->launch_calls = self->launch_rejects = 0;
  self->last_launch_stream = 0;
  try {
    self->weight_cache = new WeightCache();
  } catch (const std::exception& e) {
    Py_DECREF(self);
    return PyErr_Format(PyExc_MemoryError, "%s", e.what());
  }
  return reinterpret_cast<PyObject*>(self);
}

PyMethodDef kModuleFuncs[] = {
    {"create_megamoe_host_plan", create_plan, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};
}  // namespace

void bind_mega_moe_fp8(pybind11::module_& m) {
  if (PyType_Ready(&HostPlanType) < 0) throw pybind11::error_already_set();
  if (!kStrStorage && !(kStrStorage = PyUnicode_InternFromString("_storage"))) {
    throw pybind11::error_already_set();
  }
  if (!kStrSharedBase && !(kStrSharedBase = PyUnicode_InternFromString("_shared_base"))) {
    throw pybind11::error_already_set();
  }
  m.attr("HOST_PLAN_ABI_VERSION") = kHostPlanAbiVersion;
  PyObject* mod_ptr = m.ptr();
  Py_INCREF(&HostPlanType);
  if (PyModule_AddObject(mod_ptr, "MegaMoEHostPlan",
                         reinterpret_cast<PyObject*>(&HostPlanType)) < 0) {
    Py_DECREF(&HostPlanType);
    throw pybind11::error_already_set();
  }
  if (PyModule_AddFunctions(mod_ptr, kModuleFuncs) < 0) throw pybind11::error_already_set();
}
}  // namespace flaggems_vllm::hcu
