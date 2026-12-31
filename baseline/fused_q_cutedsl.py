# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA baseline definition for ``fused_q_cutedsl``.

The upstream op is a cuTe-DSL kernel for SM100 devices, so it is defined in
``vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl`` behind a
``has_cutedsl()`` import gate. On any other host ``native()`` therefore returns
``None`` and the collector records the op as unavailable instead of comparing
against a different implementation.

On SM90 hosts (H100/H800) there is no cuTe kernel; the vendor-native path
there is vLLM's Triton ``fused_q`` (``deepseek_v32/common/kernels.py`` from
0.31 on, ``nvidia/kernels.py`` in 0.25) and ``native()`` returns a thin
adapter around it (see ``FGV_FUSED_Q_TRITON_*``).

The op mutates its output buffers in place: ``mqa_output`` (packed, optionally
FP8) plus the indexer buffers ``idx_q_fp8`` and ``idx_weights_out``.
"""

import hashlib
import importlib
import importlib.util
import json
import os
import sys

import torch

OP_NAME = "fused_q_cutedsl"
# The Triton vendor-native path (SM90) accepts fp16 as well; probed on
# H100 with the vendored file (native vs ours differ by 0.0 on fp16).
DTYPES = [torch.bfloat16, torch.float16]
IS_INPLACE = True
MUTATED_INPUTS = (5,)  # mqa_output: positional index 5 (always a tensor)

NATIVE_MODULE = "vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl"
NATIVE_NAME = "fused_q_cutedsl"
NATIVE_MODULE_ENV = "FGV_NATIVE_MODULE"
NATIVE_NAME_ENV = "FGV_NATIVE_NAME"
NATIVE_UNAVAILABLE_REASON = ""

# SM90 fallback: the upstream *Triton* `fused_q`. vLLM ships the cuTe-DSL
# kernel only for SM100; the Triton implementation is the real vendor-native
# path on H100/H800. Its location moved across releases.
TRITON_NATIVE_MODULES = (
    "vllm.models.deepseek_v32.common.kernels",  # vLLM >= 0.31
    "vllm.models.deepseek_v32.nvidia.kernels",  # vLLM 0.25
)
TRITON_NATIVE_MODULE = TRITON_NATIVE_MODULES[0]
TRITON_NATIVE_NAME = "fused_q"
TRITON_MODULE_ENV = "FGV_FUSED_Q_TRITON_MODULE"
TRITON_NAME_ENV = "FGV_FUSED_Q_TRITON_NAME"
TRITON_FILE_ENV = "FGV_FUSED_Q_TRITON_FILE"
TRITON_SHA256_ENV = "FGV_FUSED_Q_TRITON_SHA256"
# 1/0 forces programmatic-dependent-launch on/off; unset keeps the platform
# default. Sampling both matters because PDL changes the native baseline.
TRITON_PDL_ENV = "FGV_FUSED_Q_TRITON_PDL"
# Byte-verified copy of vLLM v0.31.0 deepseek_v32/common/kernels.py, used when
# no FGV_FUSED_Q_TRITON_FILE is given, so the SM90 baseline is self-contained.
VENDORED_TRITON_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "vendor",
    "vllm031_dsv32_kernels.py",
)
VENDORED_TRITON_SHA256 = (
    "3a4ac561f1076aadb2d5e485ce4c5202d054a6cad46e0a9bb4d42e6ab6486685"
)

ROPE_DIM = 64
QL_NOPE_DIM = 512
IDX_HEAD_DIM = 128
IDX_WEIGHTS_SOFTMAX_SCALE = 1.0
IDX_WEIGHTS_HEAD_SCALE = 1.0

# (tokens, num_q_heads, num_idx_heads, has_indexer, quantize_mqa,
#  index_rope_interleave, idx_rope_dim)
# idx_rope_dim is qk_rope_head_dim: DeepSeek-V3.2 / GLM-5.3 / dots3 all use 64,
# and the native kernel asserts idx_rope_cache.shape[1] == 64, so 64 is the only
# value that can be collected against a vendor baseline.
SHAPES = [
    (1, 16, 16, True, True, True, 64),
    (64, 16, 16, True, True, True, 64),
    (512, 16, 16, True, True, True, 64),
    (1024, 16, 16, True, True, True, 64),
    (512, 32, 32, True, True, False, 64),
    (512, 8, 8, True, True, True, 64),
    (512, 16, 16, False, True, True, 64),
    (512, 16, 16, True, False, True, 64),
]


def _device_vendor() -> str:
    """Vendor of the device we are running on (``nvidia`` on a plain CUDA box)."""
    try:
        import flaggems_vllm

        return str(flaggems_vllm.vendor_name).lower()
    except Exception:
        return "nvidia"


# The upstream implementation of this op is the cuTe-DSL kernel under
# ``vllm/models/deepseek_v32/nvidia/``.  It is *not* in the common layer, and the
# common-layer Triton ``fused_q`` is a different code path, so a non-NVIDIA
# backend has no like-for-like vendor baseline for this operator: those cards
# are compared against the H100 baseline instead (user rule, 2026-11-24).
VENDOR_NATIVE_OTHER_VENDORS = False


def native(backend=None):
    """Resolve the vendor-native callable, or ``None`` with the reason kept.

    Resolution order:

    1. ``FGV_NATIVE_MODULE`` / ``FGV_NATIVE_NAME`` -- vendor hook, no edit needed;
    2. ``NATIVE_MODULE.NATIVE_NAME`` -- vLLM's cuTe-DSL kernel (SM100 only);
    3. the upstream Triton ``fused_q`` -- the real SM90 path in every vLLM that
       ships this op (``vllm/models/deepseek_v32/common/kernels.py`` from 0.31
       on, ``.../nvidia/kernels.py`` in 0.25).  Resolution order inside this
       step: a byte-verified vendored copy (``baseline/vendor/
       vllm031_dsv32_kernels.py``), else ``FGV_FUSED_Q_TRITON_FILE`` +
       ``FGV_FUSED_Q_TRITON_SHA256``, else a real module import
       (``FGV_FUSED_Q_TRITON_MODULE``).  It is wrapped so the tuple-returning
       API looks like this op's out-parameter API.

    The ``backend`` argument is informational only; it does not select the
    target.
    """
    global NATIVE_UNAVAILABLE_REASON
    NATIVE_UNAVAILABLE_REASON = ""
    if not VENDOR_NATIVE_OTHER_VENDORS and _device_vendor() != "nvidia":
        NATIVE_UNAVAILABLE_REASON = (
            "upstream fused_q_cutedsl lives in vllm/models/deepseek_v32/nvidia/ "
            "(cuTe-DSL, SM100) -- outside the common layer, so this backend has "
            "no vendor baseline; compared against the H100 baseline"
        )
        return None
    reasons = []
    # The cuTe kernel is compiled for SM100 only.  Importing it on an SM90 host
    # succeeds (the Python module is pure), but *calling* it does not, so the
    # import alone must not decide that this host has a cuTe baseline.
    if not _sm100():
        reasons.append(
            "cuTe fused_q_cutedsl needs SM100 (device capability "
            f"{_capability()}); using the upstream Triton fused_q instead"
        )
        try:
            return _adapt_triton_native(_resolve_triton_native())
        except Exception as exc:
            reasons.append(f"triton fused_q: {type(exc).__name__}: {exc}")
            NATIVE_UNAVAILABLE_REASON = "; ".join(reasons)
            return None
    module_name = os.environ.get(NATIVE_MODULE_ENV, NATIVE_MODULE)
    op_name = os.environ.get(NATIVE_NAME_ENV, NATIVE_NAME)
    origin = f"{module_name}.{op_name}"
    try:
        module = importlib.import_module(module_name)
        op = getattr(module, op_name)
        if not callable(op):
            raise TypeError(f"{origin} is not callable")
        if (
            module_name == NATIVE_MODULE
            and getattr(op, "__module__", module.__name__) != module.__name__
        ):
            raise TypeError(
                f"{op_name} is re-exported from "
                f"{getattr(op, '__module__', '?')}, refusing to use it"
            )
        if module_name != NATIVE_MODULE or op_name != NATIVE_NAME:
            return op
        # Native cuTe kernel exists (SM100 hosts only): adapt its 12-arg API.
        return _adapt_cute_native(op)
    except Exception as exc:
        reasons.append(f"{origin}: {type(exc).__name__}: {exc}")

    try:
        return _adapt_triton_native(_resolve_triton_native())
    except Exception as exc:
        reasons.append(f"triton fused_q: {type(exc).__name__}: {exc}")

    NATIVE_UNAVAILABLE_REASON = "; ".join(reasons)
    return None


def _capability():
    """(major, minor) of device 0, or None when no CUDA/MUSA device is visible."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return tuple(torch.cuda.get_device_capability(0))
    except Exception:
        return None


def _sm100():
    cap = _capability()
    return bool(cap) and cap[0] >= 10


def _adapt_cute_native(op):
    """Expose the cuTe kernel's 12-arg API as this op's 16-arg out-param API."""

    def call(
        positions,
        q_pe,
        rope_cache,
        ql_nope,
        q_scale,
        mqa_output,
        idx_q,
        idx_rope_cache,
        idx_weights,
        idx_weights_softmax_scale,
        idx_weights_head_scale,
        idx_q_fp8,
        idx_weights_out,
        has_indexer=True,
        index_rope_interleave=True,
        quantize_mqa=True,
    ):
        # The cuTe kernel inlines the ue8m0 block scale; the two softmax/head
        # scales of the Triton variant have no counterpart and stay 1.0.
        if abs(float(idx_weights_softmax_scale) - 1.0) > 1e-6:
            raise NotImplementedError(
                "cuTe fused_q_cutedsl has no idx_weights_softmax_scale argument"
            )
        op(
            positions,
            q_pe,
            rope_cache,
            ql_nope,
            q_scale,
            mqa_output,
            idx_q,
            idx_rope_cache,
            idx_weights,
            idx_q_fp8,
            idx_weights_out,
            1.0,
        )

    call.__name__ = "fused_q_cutedsl_cute_adapter"
    return call


def _backend_can_codegen_fp8() -> bool:
    """Whether this backend can compile the fp8 casts upstream ``fused_q`` uses.

    The vendored Triton kernel casts to ``tl.float8e4nv`` unconditionally; on a
    backend whose Triton port cannot build that type (PPU/SDK 2.0.0) the
    baseline cannot run at all, so it must report "unavailable" and let the
    collected NV baseline (``--base-data``) provide the comparison.
    """
    try:
        from flaggems_vllm.utils.device_info import kernel_supports_fp8_e4m3
    except Exception:  # pragma: no cover - no flaggems_vllm on sys.path
        return True
    try:
        return kernel_supports_fp8_e4m3()
    except Exception:  # pragma: no cover - never block the baseline on a probe
        return True


def _resolve_triton_native():
    """Import the upstream Triton ``fused_q`` (pinned file or module)."""
    _install_compat_shims()
    pinned = os.environ.get(TRITON_FILE_ENV, "")
    if pinned:
        module = _load_pinned_module(pinned, os.environ.get(TRITON_SHA256_ENV, ""))
    else:
        # Vendor-first (user rule, 2026-11-24): when the vLLM installed on this
        # machine ships ``fused_q``, measure against that implementation -- it is
        # the vendor's own code on the vendor's own stack. The byte-verified
        # vendored copy is the fallback for hosts whose vLLM predates the
        # kernel (the NVIDIA acceptance image pins 0.24, which has none).
        # ``FGV_BASELINE_SOURCE=nvidia`` forces the vendored copy, e.g. to
        # reproduce the NVIDIA numbers on a chip that does ship fused_q.
        prefer_nvidia = (
            os.environ.get("FGV_BASELINE_SOURCE", "").strip().lower() == "nvidia"
        )
        module = None
        errors = []
        if not prefer_nvidia:
            explicit = os.environ.get(TRITON_MODULE_ENV, "")
            candidates = (explicit,) if explicit else TRITON_NATIVE_MODULES
            for candidate in candidates:
                try:
                    module = importlib.import_module(candidate)
                    break
                except Exception as exc:  # pragma: no cover - host vLLM
                    errors.append(f"{candidate}: {type(exc).__name__}: {exc}")
        if module is None:
            if not os.path.exists(VENDORED_TRITON_FILE):
                raise ImportError("; ".join(errors))
            module = _load_pinned_module(VENDORED_TRITON_FILE, VENDORED_TRITON_SHA256)
    op_name = os.environ.get(TRITON_NAME_ENV, TRITON_NATIVE_NAME)
    fn = getattr(module, op_name)
    if not callable(fn):
        raise TypeError(f"{op_name} in {module.__name__} is not callable")
    if not _backend_can_codegen_fp8():
        raise RuntimeError(
            "upstream Triton fused_q casts to tl.float8e4nv, which this "
            "backend's Triton port cannot codegen"
        )
    return fn


def _install_compat_shims():
    """Make a newer upstream kernels.py importable on an older vLLM install.

    Two surface differences matter when the pinned file comes from a release
    newer than the installed vLLM:

    * ``vllm.utils.torch_utils.is_quantized_kv_cache`` may live in a different
      module (it is imported at module scope by vLLM >= 0.31);
    * vLLM >= 0.31's ``fused_q`` optionally dispatches to the cuTe kernel behind
      ``from vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl import ...``
      and a PDL (programmatic dependent launch) knob on ``current_platform``.

    On SM90 the cuTe branch cannot be taken (``has_device_capability(100)`` is
    false), so we install an SM90 stub that reports "unsupported" — exactly the
    decision upstream makes on H100 — and hide PDL when the runtime lacks it.
    """
    try:
        from vllm.platforms import current_platform
    except Exception:  # pragma: no cover - no vLLM at all
        return
    pdl = os.environ.get(TRITON_PDL_ENV, "").strip().lower()
    # ``hasattr`` is not enough: some vLLM builds expose the attribute as a
    # None placeholder (vLLM 0.13 on PPU), which then blows up as
    # "'NoneType' object is not callable" inside the vendored kernel.
    if pdl in ("0", "false", "off", "no"):
        current_platform.is_arch_support_pdl = lambda: False
    elif pdl in ("1", "true", "on", "yes"):
        current_platform.is_arch_support_pdl = lambda: True
    elif not callable(getattr(current_platform, "is_arch_support_pdl", None)):
        current_platform.is_arch_support_pdl = lambda: False
    if not callable(getattr(current_platform, "fp8_dtype", None)):
        current_platform.fp8_dtype = lambda: torch.float8_e4m3fn
    try:
        from vllm.utils import torch_utils
    except Exception:  # pragma: no cover
        torch_utils = None
    if torch_utils is not None and not hasattr(torch_utils, "is_quantized_kv_cache"):
        helper = None
        try:
            from vllm.v1.kv_cache_interface import is_quantized_kv_cache as helper
        except Exception:
            helper = lambda dtype: False  # pragma: no cover - not used on SM90
        torch_utils.is_quantized_kv_cache = helper

    leaf = "vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl"
    if leaf in sys.modules:
        return
    try:
        importlib.import_module("vllm.models.deepseek_v32")
        return  # real vLLM tree: let its own import gate decide
    except Exception:
        pass
    import types

    parts = leaf.split(".")
    for index in range(2, len(parts)):
        name = ".".join(parts[:index])
        if name in sys.modules:
            continue
        module = types.ModuleType(name)
        module.__path__ = []  # mark as package
        sys.modules[name] = module
        parent = sys.modules.get(".".join(parts[: index - 1]))
        if parent is not None:
            setattr(parent, parts[index - 1], module)
    stub = types.ModuleType(leaf)
    stub.fused_q_cutedsl = None
    stub.is_fused_q_cutedsl_supported = lambda *args, **kwargs: False
    sys.modules[leaf] = stub
    setattr(
        sys.modules["vllm.models.deepseek_v32.nvidia.ops"],
        "fused_q_cutedsl",
        stub,
    )


def _load_pinned_module(path, expected_sha256=""):
    """Load a pinned upstream source file, verifying its sha256 if given."""
    with open(path, "rb") as handle:
        blob = handle.read()
    if expected_sha256:
        digest = hashlib.sha256(blob).hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"sha256 mismatch for {path}: {digest}")
    name = "fgv_pinned_fused_q"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load pinned module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _adapt_triton_native(fused_q):
    """Expose the upstream tuple-returning API as this op's out-param API."""

    def call(
        positions,
        q_pe,
        rope_cache,
        ql_nope,
        q_scale,
        mqa_output,
        idx_q,
        idx_rope_cache,
        idx_weights,
        idx_weights_softmax_scale,
        idx_weights_head_scale,
        idx_q_fp8,
        idx_weights_out,
        has_indexer=True,
        index_rope_interleave=True,
        quantize_mqa=True,
    ):
        idx_q_fp8_ret, idx_weights_ret, mqa_ret = fused_q(
            positions,
            q_pe,
            rope_cache,
            idx_q if has_indexer else None,
            idx_rope_cache if has_indexer else None,
            ql_nope,
            q_scale,
            idx_weights if has_indexer else None,
            float(idx_weights_softmax_scale),
            float(idx_weights_head_scale),
            has_indexer,
            index_rope_interleave,
            quantize_mqa,
        )
        mqa_output.copy_(mqa_ret.reshape(mqa_output.shape))
        if has_indexer:
            idx_q_fp8.copy_(idx_q_fp8_ret)
            idx_weights_out.copy_(idx_weights_ret)

    call.__name__ = "fused_q_triton_native_adapter"
    return call


def grid():
    bindings = []
    for (
        tokens,
        num_q_heads,
        num_idx_heads,
        has_indexer,
        quantize_mqa,
        interleave,
        idx_rope_dim,
    ) in SHAPES:
        bindings.append(
            {
                "tokens": tokens,
                "num_q_heads": num_q_heads,
                "num_idx_heads": num_idx_heads,
                "rope_dim": ROPE_DIM,
                "nope_dim": QL_NOPE_DIM,
                "idx_head_dim": IDX_HEAD_DIM,
                "idx_rope_dim": idx_rope_dim,
                "has_indexer": has_indexer,
                "quantize_mqa": quantize_mqa,
                "index_rope_interleave": interleave,
                "mqa_dtype": "float8_e4m3fn" if quantize_mqa else "bfloat16",
            }
        )
    return bindings


def build_inputs(binding, dtype, device):
    tokens = binding["tokens"]
    heads = binding["num_q_heads"]
    max_pos = max(tokens, 1)
    generator = torch.Generator(device="cpu").manual_seed(20261106)

    def floats(shape):
        return (
            torch.randn(shape, generator=generator)
            .to(device=device, dtype=dtype)
            .contiguous()
        )

    positions = torch.arange(max_pos, dtype=torch.int64)[:tokens].to(device)
    q_pe = floats((tokens, heads, binding["rope_dim"]))
    rope_cache = floats((max_pos, binding["rope_dim"]))
    ql_nope = floats((tokens, heads, binding["nope_dim"]))
    q_scale = (torch.rand(1, generator=generator) + 1.0).to(device)

    if binding["quantize_mqa"]:
        mqa_dtype = torch.float8_e4m3fn
        mqa_shape = (tokens, heads, binding["nope_dim"] + binding["rope_dim"])
    else:
        mqa_dtype = dtype
        mqa_shape = (tokens, heads, binding["rope_dim"])
    mqa_output = torch.empty(mqa_shape, device=device, dtype=mqa_dtype)

    if binding["has_indexer"]:
        idx_heads = binding["num_idx_heads"]
        idx_q = floats((tokens, idx_heads, binding["idx_head_dim"]))
        idx_rope_cache = floats((max_pos, binding["idx_rope_dim"]))
        idx_weights = floats((tokens, idx_heads))
        idx_q_fp8 = torch.empty(
            (tokens, idx_heads, binding["idx_head_dim"]),
            device=device,
            dtype=torch.float8_e4m3fn,
        )
        idx_weights_out = torch.empty((tokens, idx_heads), device=device, dtype=dtype)
    else:
        idx_q = idx_rope_cache = idx_weights = None
        idx_q_fp8 = idx_weights_out = None

    args = (
        positions,
        q_pe,
        rope_cache,
        ql_nope,
        q_scale,
        mqa_output,
        idx_q,
        idx_rope_cache,
        idx_weights,
        IDX_WEIGHTS_SOFTMAX_SCALE,
        IDX_WEIGHTS_HEAD_SCALE,
        idx_q_fp8,
        idx_weights_out,
        binding["has_indexer"],
        binding["index_rope_interleave"],
        binding["quantize_mqa"],
    )
    return args, {}


def key_shape(binding):
    return json.dumps(binding, sort_keys=True, separators=(",", ":"))


_ARG_NAMES = (
    "positions",
    "q_pe",
    "rope_cache",
    "ql_nope",
    "q_scale",
    "mqa_output",
    "idx_q",
    "idx_rope_cache",
    "idx_weights",
    "idx_weights_softmax_scale",
    "idx_weights_head_scale",
    "idx_q_fp8",
    "idx_weights_out",
    "has_indexer",
    "index_rope_interleave",
    "quantize_mqa",
)
# Scalar discriminators: benchmark/consts.py only uses config scalars to break
# a tensor-signature tie, so they must exist on both sides (config + record).
_DISCRIMINATOR_KEYS = ("has_indexer", "index_rope_interleave", "quantize_mqa")


def _dtype_name(tensor):
    return str(tensor.dtype).replace("torch.", "")


def config(binding, dtype):
    """Describe one collection point.

    ``inputs`` is derived from ``build_inputs`` so its tensor-shape multiset is
    exactly the one ``record_shapes()`` produces at benchmark time -- the
    signature fallback in ``benchmark/consts.py`` matches on equality, not
    inclusion.  Mutated buffers are inputs too: they are passed positionally.
    """
    args, _ = build_inputs(binding, dtype, "cpu")
    inputs = {}
    for name, value in zip(_ARG_NAMES, args):
        if isinstance(value, torch.Tensor):
            inputs[name] = {"shape": list(value.shape), "dtype": _dtype_name(value)}
        elif name in _DISCRIMINATOR_KEYS:
            inputs[name] = {"scalar": value}
    outputs = {}
    for key in MUTATED_INPUTS:
        name = _ARG_NAMES[key] if isinstance(key, int) else key
        if name in inputs:
            outputs[name] = {
                "shape": inputs[name]["shape"],
                "dtype": inputs[name]["dtype"],
            }
    return {
        "inputs": inputs,
        "outputs": outputs,
        "compute_dtype": "float32",
        "semantics": (
            "DeepSeek-V3.2 fused query path: RoPE on the q_pe lanes and the "
            "indexer query, then pack "
            f"[ql_nope:{binding['nope_dim']} | q_pe:{binding['rope_dim']}] "
            "into the (optionally FP8) MQA query; indexer weights are "
            "re-scaled by the ue8m0 quantization factor"
        ),
        "mutated_inputs": [
            _ARG_NAMES[key] if isinstance(key, int) else key for key in MUTATED_INPUTS
        ],
        "binding": binding,
    }
