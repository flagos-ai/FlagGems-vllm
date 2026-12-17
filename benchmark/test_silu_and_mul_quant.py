# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib

import pytest
import torch

import flaggems_vllm

from . import base

# ``(tokens, hidden_size)``; the activation input is ``(tokens, 2 * hidden_size)``.
# Only rows of at least 8 M elements are benchmarked.  Below that the launch
# floor dominates and the Triton kernel measures 0.55-0.56x the vendor op on
# H100 (``1x4096`` / ``64x4096``: ~8.5 us of launch overhead against ~1 us of
# work), which says nothing about its steady-state throughput.  The narrow
# ``K = 48/64/80`` and ``K = 3696`` decode rows stay in
# ``tests/test_silu_and_mul_quant.py`` for correctness only.
SHAPES = [
    (4096, 2048),
    (32768, 256),
    (1024, 8192),
    (2048, 8192),
    (4096, 8192),
    (4096, 14336),
]

DTYPES = [torch.float16, torch.bfloat16]


def torch_silu_and_mul_quant(x, scale):
    """Reference: ``silu(x[..., :d]) * x[..., d:] / scale`` saturated per backend.

    The storage dtype is whatever the operator itself picks here: an fp8 dtype on
    backends that can store fp8, ``int8`` on Ascend 910B where no fp8 dtype works.
    INT8 storage uses the encoding the backend selected: the vLLM-Ascend contract
    (round onto the fp16 grid, truncate, saturate) or the exact ``round`` one.
    """
    # The vendor op defines its own fp8 storage format (PPU's vLLM supports
    # float8_e4m3fn, while FlagGems uses float8_e4m3fnuz on that device).
    try:
        from vllm.platforms import current_platform

        out_dtype = current_platform.fp8_dtype()
    except Exception:  # noqa: BLE001 - older vLLM platforms may lack fp8_dtype
        module = importlib.import_module("flaggems_vllm.ops.silu_and_mul_quant")
        out_dtype = module.fp8_dtype(x.device)
    d = x.shape[-1] // 2
    act = torch.nn.functional.silu(x[..., :d].float())
    gate = x[..., d:].float()
    scaled = act * gate / float(scale.reshape(-1)[0].item())
    if out_dtype == torch.int8:
        if module._fp8_fmt(out_dtype)[0] == 8:
            return scaled.to(torch.float16).trunc().clamp(-128, 127).to(torch.int8)
        return scaled.round().clamp(-128, 127).to(torch.int8)
    limit = torch.finfo(out_dtype).max
    return scaled.clamp(-limit, limit).to(out_dtype)


def _input_fn(shape, dtype, device):
    tokens, hidden = shape
    x = torch.randn(tokens, 2 * hidden, dtype=dtype, device=device)
    scale = torch.tensor([hidden**-0.5], dtype=torch.float32, device=device)
    yield x, scale


_VENDOR_FUSED = None  # tri-state: unset -> callable -> False


def _vendor_fused_op():
    """The vendor's own fused ``silu_and_mul_quant``, or ``None``.

    vLLM registers ``torch.ops._C.silu_and_mul_quant`` from the stable-ABI
    library ``vllm._C_stable_libtorch``, which plain ``import vllm`` does not
    load.  Every other backend in this repository ships no fused kernel for this
    interface, and there the benchmark measures the H100 baseline instead (the
    operator is registered in ``conftest.H100_OPERATORS``), i.e. the "vendor
    without a direct interface -> compare against the NVIDIA equivalent" rule.
    """
    global _VENDOR_FUSED
    if _VENDOR_FUSED is None:
        op = getattr(torch.ops._C, "silu_and_mul_quant", None)
        if op is None:
            for module in (
                "vllm._C_stable_libtorch",
                "vllm._C",
                "vllm._custom_ops",
            ):
                try:
                    importlib.import_module(module)
                except Exception:  # noqa: BLE001 - no private library is normal
                    pass
                op = getattr(torch.ops._C, "silu_and_mul_quant", None)
                if op is not None:
                    break
        _VENDOR_FUSED = op if op is not None else False
    return _VENDOR_FUSED or None


def vendor_silu_and_mul_quant(x, scale):
    """Vendor fused kernel, ``NotImplementedError`` when the stack has none.

    ``benchmark/base.py`` turns that ``NotImplementedError`` into the documented
    "vendor vLLM cannot run this interface here" degrade: the case is scored
    against the collected H100 baseline (``source=nv-baseline``) instead of an
    eager PyTorch re-implementation.
    """
    op = _vendor_fused_op()
    if op is None:
        raise NotImplementedError(
            "this vendor stack ships no fused silu_and_mul_quant, so the case "
            "is compared against the H100 baseline"
        )
    # The vendor kernel defines its own fp8 storage format (PPU only supports
    # float8_e4m3fn, while FlagGems uses float8_e4m3fnuz there).
    try:
        from vllm.platforms import current_platform

        out_dtype = current_platform.fp8_dtype()
    except Exception:  # noqa: BLE001 - older vLLM platforms may lack fp8_dtype
        module = importlib.import_module("flaggems_vllm.ops.silu_and_mul_quant")
        out_dtype = module.fp8_dtype(x.device)
    d = x.shape[-1] // 2
    out = torch.empty(x.shape[:-1] + (d,), dtype=out_dtype, device=x.device)
    try:
        op(out, x, scale)
    except RuntimeError as exc:
        # Vendors that ship the wrapper but not the fp8 kernel (the PPU stack
        # raises "act_and_mul_quant_kernel_fp8_type not implemented for
        # 'Float8_e4m3fnuz'") hit this path; ``benchmark/base.py`` treats it as
        # the documented vendor-unsupported degrade rather than a failure.
        if "not implemented for" in str(exc) or "not supported" in str(exc):
            raise NotImplementedError(
                f"vendor fused silu_and_mul_quant cannot run this dtype: {exc}"
            ) from exc
        raise
    return out


class SiluAndMulQuantBenchmark(base.GenericBenchmark):
    """Only 2-D ``(tokens, 2 * hidden)`` inputs make sense for this operator."""

    def set_shapes(self, shape_file_path=None):
        self.shapes = SHAPES
        self.shape_desc = "tokens, hidden"

    def set_more_shapes(self):
        return []


@pytest.mark.silu_and_mul_quant
def test_silu_and_mul_quant_perf():
    bench = SiluAndMulQuantBenchmark(
        op_name="silu_and_mul_quant",
        gems_op=flaggems_vllm.silu_and_mul_quant,
        # ``vendor_silu_and_mul_quant`` raises ``NotImplementedError`` where the
        # vendor stack has no fused kernel, which makes ``benchmark/base.py``
        # score the case against the collected H100 baseline
        # (``source=nv-baseline`` + scaling factor) instead of eager PyTorch.
        torch_op=vendor_silu_and_mul_quant,
        input_fn=_input_fn,
        dtypes=DTYPES,
    )
    if flaggems_vllm.device.startswith("npu"):
        # The first ``torch_npu.profiler`` session of a process records extra
        # kernel rows, which would score the first case of this file ~2.4x slow
        # (measured on 4096x4096 fp16: 0.2556 ms in the first session vs
        # 0.1078/0.1078/0.1079 ms in the next ones, wall clock 0.145 ms).  Burn
        # one throwaway session on a tiny kernel so every case below is timed
        # by a warm profiler.  See SILU_AND_MUL_QUANT_RESULTS.md section 9.7.
        _warm = torch.zeros(8, device=flaggems_vllm.device)
        try:
            base.do_bench_npu_per_call(lambda: _warm.add_(1))
        except Exception:  # noqa: BLE001 - the profiler timer needs optional pandas
            # Without pandas the per-call profiler timer is unavailable and
            # ``benchmark/base.py`` falls back to the legacy ``do_bench_npu``
            # for every case, so burn the warm-up the same way.
            import triton.backends.ascend.testing as _asc_testing

            _asc_testing.do_bench_npu(lambda: _warm.add_(1))
    bench.run()


@pytest.mark.silu_and_mul_quant_out
def test_silu_and_mul_quant_out_perf():
    """Out-of-place entry, so ``-m silu_and_mul_quant_out`` finds a case."""

    def gems_out(x, scale):
        out_dtype = importlib.import_module(
            "flaggems_vllm.ops.silu_and_mul_quant"
        ).fp8_dtype(x.device)
        out = torch.empty(
            x.shape[:-1] + (x.shape[-1] // 2,), dtype=out_dtype, device=x.device
        )
        return flaggems_vllm.silu_and_mul_quant_out(x, scale, out)

    bench = SiluAndMulQuantBenchmark(
        op_name="silu_and_mul_quant_out",
        gems_op=gems_out,
        torch_op=vendor_silu_and_mul_quant,
        input_fn=_input_fn,
        dtypes=DTYPES,
    )
    bench.run()
