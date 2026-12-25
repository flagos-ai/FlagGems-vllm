# benchmark/test_mhc_pre_broadcast.py

import importlib
import warnings

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.ops.mhc.mhc_pre_broadcast import derive_fn_broadcast

from . import base

mhc_pre_broadcast = flaggems_vllm.mhc_pre_broadcast

VENDOR = flaggems_vllm.vendor_name

# nvidia ships a dedicated tilelang kernel for the broadcast fast path
# (hc_mult == 4, all residual streams identical at model entry):
# vllm.model_executor.kernels.mhc.tilelang.mhc_pre_broadcast_tilelang.
# On mthreads import vllm-musa's own provider directly rather than relying on
# vLLM's mhc_pre_broadcast_tilelang carrying a downstream MUSA branch.
# Checked and confirmed absent: hygon's aiter module (only exposes
# mhc_pre_aiter) and thead's vllm.model_executor.layers.mhc (only exposes
# MHCPreOp/MHCPostOp/MHCFusedPostPreOp/HCHeadOp, no broadcast variant).
# A vendor added here must expose the same positional signature as
# mhc_pre_broadcast (see its docstring for argument order).
_NATIVE_MHC_PRE_BROADCAST = {
    "nvidia": (
        "vllm.model_executor.kernels.mhc.tilelang",
        "mhc_pre_broadcast_tilelang",
    ),
    "mthreads": (
        "vllm_musa.deepseek_v4_mhc",
        "mhc_pre_musa_with_norm",
    ),
}


def _wrap_vllm_native(op):
    """vLLM's mhc_pre_broadcast_tilelang needs BOTH the full `fn` (shape
    (hc_mult3, hc_mult*hidden_size) -- used to derive hc_mult and for shape
    assertions) and the broadcast-derived `fn_broadcast` (shape
    (hc_mult3, hidden_size) -- the actual broadcast fast-path tensor); see
    vllm/model_executor/kernels/mhc/tilelang.py. n_splits also sits before
    norm_weight positionally, so norm_weight/fn_broadcast must be passed by
    keyword. `fn` arrives as an extra {"fn": fn} kwarg from get_input_iter
    (see unpack_to_args_kwargs's dict -> kwargs handling in base.py)."""

    def _adapter(
        residual,
        fn_broadcast,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight,
        fn=None,
    ):
        if fn is None:
            raise ValueError(
                "mhc_pre_broadcast_tilelang baseline requires the full 'fn' "
                "tensor (see get_input_iter's extra {'fn': fn} kwarg)."
            )
        return op(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_weight=norm_weight,
            fn_broadcast=fn_broadcast,
        )

    return _adapter


def _wrap_musa_native(op):
    """Adapt vllm-musa's mhc_pre_musa_with_norm to the benchmark's signature.

    mhc_pre_musa_with_norm takes the expanded (T, hc_mult, H) residual and the
    full (hc_mult3, hc_mult*H) fn, applies RMSNorm, and returns only
    (post_mix, comb_mix, layer_input). Build residual_out here and return the
    4-tuple FlagGems' mhc_pre_broadcast returns.
    """

    def _adapter(
        residual,
        fn_broadcast,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight,
        fn=None,
    ):
        del fn_broadcast
        if fn is None:
            raise ValueError(
                "mhc_pre_musa_with_norm baseline requires the full 'fn' "
                "tensor (see get_input_iter's extra {'fn': fn} kwarg)."
            )
        num_tokens, hidden_size = residual.shape
        hc_mult = fn.shape[1] // hidden_size
        residual_out = (
            residual.unsqueeze(1).expand(num_tokens, hc_mult, hidden_size).contiguous()
        )
        post_mix, comb_mix, layer_input = op(
            residual_out,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_weight=norm_weight,
            norm_eps=1e-6,
        )
        return residual_out, post_mix, comb_mix, layer_input

    return _adapter


def _drop_fn_kwarg(op):
    """torch_op and gems_op are always invoked with the exact same
    args/kwargs (see base.Benchmark.run()). get_input_iter always yields an
    extra {'fn': fn} kwarg for the vLLM-native baseline's benefit; ops that
    don't need it (the PyTorch reference, flaggems_vllm's own broadcast
    kernel) must accept and silently discard it."""

    def _adapter(*args, fn=None, **kwargs):
        return op(*args, **kwargs)

    return _adapter


def _get_baseline_mhc_pre_broadcast_op():
    """Vendor-native mhc_pre_broadcast if available, else None.

    Mirrors moe_sum's _get_baseline_op: when no vendor-native kernel
    exists on this machine, there is no meaningful performance baseline.
    The PyTorch reference implementation in tests/ exists only to check
    correctness and was never optimized for performance, so timing it
    would produce a misleading speedup number. The caller then runs
    latency-only (optionally compared against --base-data)."""
    entry = _NATIVE_MHC_PRE_BROADCAST.get(VENDOR)
    if entry is not None:
        module_name, attr = entry
        try:
            native = getattr(importlib.import_module(module_name), attr)
            if VENDOR == "mthreads":
                return _wrap_musa_native(native)
            return _wrap_vllm_native(native)
        except (ImportError, AttributeError) as exc:
            warnings.warn(
                f"mhc_pre_broadcast benchmark: {VENDOR} declares a native "
                f"baseline at {module_name}.{attr} but it could not be "
                f"loaded ({exc!r}); no performance baseline available.",
                RuntimeWarning,
                stacklevel=2,
            )
    return None


class MHCPreBroadcastBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "N, hidden_size"
    # Metrics that require a real baseline op to be produced. Without one,
    # drop them instead of reporting a misleading number (mirrors moe_sum).
    BASELINE_METRICS = ("latency_base", "speedup")

    def __init__(self, *args, hc_mult=4, sinkhorn_repeat=10, **kwargs):
        self.hc_mult = hc_mult
        self.sinkhorn_repeat = sinkhorn_repeat
        super().__init__(*args, **kwargs)
        if self.torch_op is None:
            self.metrics = [
                metric for metric in self.metrics if metric not in self.BASELINE_METRICS
            ]
            self.to_bench_metrics = self.metrics

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (1, 1280),
            (8, 1280),
            (512, 1280),
            (512, 2560),
            (512, 4096),
            (1024, 1280),
            (1024, 2560),
            (1024, 4096),
            (2048, 1280),
            (2048, 2560),
            (2048, 4096),
            (8192, 1280),
            (8192, 2560),
            (8192, 4096),
        ]

    def get_input_iter(self, dtype):
        for n, hidden_size in self.shapes:
            hc_mult = self.hc_mult
            hc_mult3 = hc_mult * 2 + hc_mult * hc_mult
            device = self.device

            torch.manual_seed(42)
            residual = torch.randn(
                (n, hidden_size), dtype=torch.float, device=device
            ).bfloat16()
            fn = (
                torch.randn(
                    (hc_mult3, hc_mult * hidden_size), dtype=torch.float, device=device
                )
                * 1e-4
            )
            fn_broadcast = derive_fn_broadcast(fn, hc_mult)
            hc_scale = torch.randn((3,), dtype=torch.float, device=device) * 0.1
            hc_base = torch.randn((hc_mult3,), dtype=torch.float, device=device) * 0.1
            norm_weight = torch.randn(
                (hidden_size,), dtype=torch.float, device=device
            ).bfloat16()

            yield (
                residual,
                fn_broadcast,
                hc_scale,
                hc_base,
                1e-6,  # rms_eps
                1e-6,  # hc_pre_eps
                1e-6,  # hc_sinkhorn_eps
                1.0,  # hc_post_mult_value
                self.sinkhorn_repeat,
                norm_weight,
                {"fn": fn},  # consumed only by the vLLM-native adapter
            )


@pytest.mark.mhc_pre_broadcast
def test_mhc_pre_broadcast():
    baseline_op = _get_baseline_mhc_pre_broadcast_op()
    if baseline_op is None:
        print(
            f"[mhc_pre_broadcast] vendor {VENDOR!r} has no native baseline on "
            "this machine; measuring FlagGems latency only. Pass --base-data "
            "to also report a scaled comparison ('vs Base')."
        )

    bench = MHCPreBroadcastBenchmark(
        op_name="mhc_pre_broadcast",
        torch_op=baseline_op,
        gems_op=_drop_fn_kwarg(mhc_pre_broadcast),
        dtypes=[torch.bfloat16],
    )
    bench.run()
