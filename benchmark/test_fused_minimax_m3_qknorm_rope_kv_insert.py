# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import inspect
from contextlib import nullcontext

import pytest
import torch

import flaggems_vllm

NAME = "fused_minimax_m3_qknorm_rope_kv_insert"
HEAD_DIM = 128
ROTARY = 64
EPS = 1e-6


def _adapt_native_cache_abi(fn, kv_cache_dtype):
    """Keep a common 20-argument caller ABI for both vLLM wrappers."""
    parameters = inspect.signature(fn).parameters
    cache_dtype = parameters.get("kv_cache_dtype")
    if cache_dtype is not None:
        if cache_dtype.kind is inspect.Parameter.POSITIONAL_ONLY:
            return fn

        def run(*args):
            return fn(*args[:-1], kv_cache_dtype=args[-1])

        return run

    positional = [
        param
        for param in parameters.values()
        if param.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) != 19 or positional[-1].name != "index_q_out":
        raise NotImplementedError("Installed vLLM has an unknown MiniMax cache ABI")
    if kv_cache_dtype not in ("auto", "bfloat16"):
        raise NotImplementedError("Legacy vLLM MiniMax supports only a BF16 cache")

    def run_bf16(*args):
        if args[-1] not in ("auto", "bfloat16"):
            raise NotImplementedError("Legacy vLLM MiniMax supports only a BF16 cache")
        return fn(*args[:-1])

    # The 19-argument BF16 ABI expects [blocks, 2, block, kv_heads, dim].
    # Prepare that view before timing rather than adapting it at each call.
    run_bf16.requires_logical_kv_cache = True
    return run_bf16


def native(device_type="cuda", *, kv_cache_dtype="auto"):
    import vllm._custom_ops as ops

    fn = getattr(ops, NAME, None)
    packet = getattr(torch.ops._C, NAME, None)
    if fn is None or packet is None:
        raise NotImplementedError("Installed vLLM has no fused MiniMax op")
    dispatch = "PrivateUse1" if device_type == "musa" else "CUDA"
    if not torch._C._dispatch_has_kernel_for_dispatch_key(f"_C::{NAME}", dispatch):
        raise NotImplementedError(
            f"Installed vLLM has no {dispatch} dispatch for MiniMax"
        )
    return _adapt_native_cache_abi(fn, kv_cache_dtype)


def _cache_reference(x, weights, table, pos, heads):
    nq, nkv, niq = heads
    k_end = nq + nkv
    v_end = k_end + nkv
    iq_end = v_end + niq
    out = x.clone()
    for (lo, hi), weight in zip(
        ((0, nq), (nq, k_end), (v_end, iq_end), (iq_end, iq_end + 1)), weights
    ):
        out[:, lo:hi] = literal_norm_rope(x[:, lo:hi], weight, table, pos, ROTARY)
    return out


def make_case(torch, t, block, heads, device, layout, *, native_op=None):
    """Build matching cache storage and select the native ABI's tensor view."""
    native_logical = getattr(native_op, "requires_logical_kv_cache", False)
    nq, nkv, niq = heads
    k_end = nq + nkv
    v_end = k_end + nkv
    iq_end = v_end + niq
    from baseline.minimax_qknorm_rope_cache import separate_inputs

    if nkv != 1 or niq != 1:
        raise ValueError("The paired workload uses KV1 and index-Q1")
    dtype = torch.bfloat16
    data = separate_inputs(
        {"tokens": t, "heads": nq, "block_size": block}, dtype, "cpu"
    )
    weights = [
        data[name]
        for name in ("q_weight", "k_weight", "index_q_weight", "index_k_weight")
    ]
    table, pos = data["cos_sin_cache"], data["positions"]
    src = data["packed"].view(t, iq_end + 1, HEAD_DIM)
    blocks = data["key_cache"].shape[0]
    slots, index_slots = data["slot_mapping"], data["index_slot_mapping"]

    ref = _cache_reference(src, weights, table, pos, heads)
    kv_shape = (blocks, 2, block, nkv, HEAD_DIM)
    idx_shape = (blocks, block, HEAD_DIM)
    kv_ref = torch.full(kv_shape, 11, dtype=dtype)
    idx_ref = torch.full(idx_shape, 11, dtype=dtype)
    kv_ref[slots // block, 0, slots % block] = ref[:, nq:k_end]
    kv_ref[slots // block, 1, slots % block] = ref[:, k_end:v_end]
    idx_ref.flatten(0, 1)[index_slots] = ref[:, iq_end]
    q_ref = ref[:, :nq].flatten(1).clone()
    iq_ref = ref[:, v_end:iq_end].flatten(1).clone()
    ref[:, :nq] = src[:, :nq]
    ref[:, v_end:iq_end] = src[:, v_end:iq_end]

    src_gpu = src.flatten(1).to(device)
    wq, wk, wiq, wik = (w.to(device) for w in weights)
    table, pos, slots, index_slots = (
        x.to(device) for x in (table, pos, slots, index_slots)
    )

    def allocate(for_native):
        qkv = src_gpu.clone()
        if layout == "head-major":
            packed = torch.full(
                (blocks, nkv, block, 2 * HEAD_DIM), 11, dtype=dtype, device=device
            )
            logical = packed.view(blocks, nkv, block, 2, HEAD_DIM).permute(
                0, 3, 2, 1, 4
            )
            kv_arg = packed if for_native and not native_logical else logical
        else:
            logical = torch.full(kv_shape, 11, dtype=dtype, device=device)
            kv_arg = logical
        index = torch.full(idx_shape, 11, dtype=dtype, device=device)
        q = torch.empty((t, nq * HEAD_DIM), dtype=dtype, device=device)
        iq = torch.empty((t, niq * HEAD_DIM), dtype=dtype, device=device)
        args = (
            qkv,
            wq,
            wk,
            table,
            pos,
            nq,
            nkv,
            ROTARY,
            EPS,
            wiq,
            wik,
            niq,
            slots,
            index_slots,
            kv_arg,
            index,
            block,
            q,
            iq,
            "auto",
        )
        outputs = (qkv, q, iq, logical, index)
        return args, outputs

    return (
        src_gpu,
        allocate(True),
        allocate(False),
        (ref.flatten(1), q_ref, iq_ref, kv_ref, idx_ref),
    )


def validate(label, outputs, expected):
    errors = {}
    for name, actual, ref in zip(
        ("qkv", "q", "index_q", "kv", "index_cache"), outputs, expected
    ):
        actual = actual.cpu()
        torch.testing.assert_close(
            actual,
            ref,
            atol=0.016,
            rtol=0.008,
            msg=lambda msg: f"{label} {name}: {msg}",
        )
        errors[name] = (actual.float() - ref.float()).abs().max().item()
    return errors


def metax_native():
    try:
        return native()
    except (ImportError, OSError, AttributeError, NotImplementedError, RuntimeError):
        return None


def mthreads_components(args):
    """Prepare a native-component baseline for the positive-slot M3 workload.

    vLLM-MUSA 0.32 has no MUSA dispatch for the fused M3 op. Its installed
    RMSNorm, RoPE and reshape-and-cache kernels support a composed reference.
    FP32 scratch preserves the norm/RoPE contract. Prepare model constants and
    scratch buffers outside timing, then use the same packed input reset as
    the fused candidate. The caller supplies the logical five-dimensional KV
    layout and distinct nonnegative cache slots from make_case.
    """
    import vllm._C  # noqa: F401
    import vllm._custom_ops as ops
    import vllm_musa._C  # noqa: F401

    for name in (
        "_C::rms_norm",
        "_C::rotary_embedding",
        "_C_cache_ops::reshape_and_cache_flash",
    ):
        if not torch._C._dispatch_has_kernel_for_dispatch_key(name, "PrivateUse1"):
            raise NotImplementedError(f"Installed vLLM-MUSA has no {name} dispatch")

    (
        x,
        qw,
        kw,
        cs,
        pos,
        nq,
        nkv,
        _,
        eps,
        iqw,
        ikw,
        niq,
        slots,
        isl,
        kv,
        index,
        _,
        q,
        iq,
        cache_dtype,
    ) = args
    tokens = x.shape[0]
    packed = x.view(tokens, nq + 2 * nkv + niq + 1, HEAD_DIM)
    slices = (
        packed[:, :nq],
        packed[:, nq : nq + nkv],
        packed[:, nq + 2 * nkv : nq + 2 * nkv + niq],
        packed[:, -1:],
    )
    weights = [1.0 + w.float() for w in (qw, kw, iqw, ikw)]
    table = cs.float()
    inputs = [
        torch.empty(s.shape, dtype=torch.float32, device=x.device) for s in slices
    ]
    outputs = [torch.empty_like(tensor) for tensor in inputs]
    scale = torch.ones((), dtype=torch.float32, device=x.device)

    def run():
        for input_, output, src, weight in zip(inputs, outputs, slices, weights):
            input_.copy_(src)
            ops.rms_norm(
                output.view(-1, HEAD_DIM), input_.view(-1, HEAD_DIM), weight, eps
            )
        q_norm, k_norm, iq_norm, ik_norm = outputs
        ops.rotary_embedding(
            pos, q_norm.flatten(1), k_norm.flatten(1), HEAD_DIM, table, True
        )
        ops.rotary_embedding(
            pos, iq_norm.flatten(1), ik_norm.flatten(1), HEAD_DIM, table, True
        )
        q.copy_(q_norm.flatten(1))
        iq.copy_(iq_norm.flatten(1))
        slices[1].copy_(k_norm)
        slices[-1].copy_(ik_norm)
        ops.reshape_and_cache_flash(
            slices[1],
            packed[:, nq + nkv : nq + 2 * nkv],
            kv[:, 0],
            kv[:, 1],
            slots,
            cache_dtype,
            scale,
            scale,
        )
        index.view(-1, HEAD_DIM).index_copy_(0, isl, slices[-1].view(tokens, HEAD_DIM))

    return run


def literal_norm_rope(x, weight, cs, positions, rotary):
    x = x.float()
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (1 + weight.float())
    phase = cs[positions].float()
    half = rotary // 2
    a, b = y[..., :half], y[..., half:rotary]
    c, s = phase[:, :half, None].transpose(1, 2), phase[:, half:, None].transpose(1, 2)
    return torch.cat((a * c - b * s, b * c + a * s, y[..., rotary:]), dim=-1)


def reference(x, w, cs, pos):
    x = x.view(-1, 8, 128).float()
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (1 + w.float())
    phase = cs[pos].float()
    c = phase[:, :32, None].transpose(1, 2)
    s = phase[:, 32:, None].transpose(1, 2)
    a, b = y[..., :32], y[..., 32:64]
    result = torch.cat((a * c - b * s, b * c + a * s, y[..., 64:]), -1).bfloat16()
    result[:, 6:] = x[:, 6:].bfloat16()
    return result.view(-1, 1024)


def candidate(x, w, cs, pos):
    x = x.clone()
    flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(
        x, w, w, cs, pos, 4, 2, 64, 1e-6
    )
    return x


def _benchmark(workload, torch_op, gems_op, **kwargs):
    # Unit tests also import the reference helpers above. Only import the
    # benchmark runner, which changes backend math settings, when benchmarking.
    from .base import Benchmark

    class MiniMaxBenchmark(workload, Benchmark):
        DEFAULT_METRICS = Benchmark.DEFAULT_METRICS[:]

    return MiniMaxBenchmark(
        op_name=NAME,
        torch_op=torch_op,
        gems_op=gems_op,
        dtypes=[torch.bfloat16],
        **kwargs,
    )


class OperatorWorkload:
    def set_shapes(self, shape_file_path=None):
        self.shapes = [1, 4, 64, 4096, 8192]
        self.shape_desc = "synthetic operator dimensions"

    def get_input_iter(self, dtype):
        for m in self.shapes:
            x = torch.randn((m, 1024), device=self.device, dtype=dtype)
            w = torch.randn((128,), device=self.device, dtype=dtype) * 0.1
            cs = torch.randn((max(m, 1), 64), device=self.device, dtype=dtype)
            pos = torch.arange(m, device=self.device, dtype=torch.int64)
            yield (x, w, cs, pos)


@pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert
@pytest.mark.skipif(
    flaggems_vllm.vendor_name in ("nvidia", "metax", "thead", "hygon", "mthreads"),
    reason="Use the native or native-component cache benchmark",
)
def test_perf_fused_minimax_m3_qknorm_rope_kv_insert():
    _benchmark(OperatorWorkload, reference, candidate).run()


class NativeCacheWorkload:
    """Compare the same native and logical BF16 cache layouts, including reset."""

    native_op = None
    cache_layout = "head-major"
    native_label = "native"
    variant_prefix = ""

    def prepare_native(self, args):
        return {}

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(t, 8, b) for t in (16, 128, 192, 256) for b in (16, 64)]
        if flaggems_vllm.vendor_name in ("thead", "hygon"):
            self.shapes += [(t, q, 16) for t in (512, 1024) for q in (8, 16)]
        if flaggems_vllm.vendor_name == "hygon":
            self.shapes += [(t, q, 16) for t in (1, 4, 4096) for q in (8, 16)]
        self.shape_desc = "T, Q heads, KV block size (KV1, index-Q1, D128, R64)"

    def get_input_iter(self, dtype):
        for t, heads, block in self.shapes:
            src, (na, no), (ga, go), expected = make_case(
                torch,
                t,
                block,
                (heads, 1, 1),
                self.device,
                self.cache_layout,
                native_op=self.native_op,
            )
            options = self.prepare_native(na)
            self.torch_op(src, na, ga, **options)
            self.gems_op(src, na, ga, **options)
            validate(f"{self.native_label} vs CPU", no, expected)
            validate("FlagGems vs CPU", go, expected)
            self.base_variant = f"{self.variant_prefix}Q{heads}_B{block}"
            yield (src, na, ga, options) if options else (src, na, ga)


def _run_cache_candidate(src, na, ga, prepared=None):
    ga[0].copy_(src)
    flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(*ga)


@pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("nvidia", "metax", "thead", "hygon"),
    reason="NVIDIA, MetaX, T-Head or Hygon required",
)
def test_perf_native_minimax_m3_cache():
    from .conftest import Config

    native_op = None
    if not Config.query:
        try:
            native_op = native()
        except (ImportError, OSError, NotImplementedError) as exc:
            pytest.skip(f"Native MiniMax baseline unavailable: {exc}")

    def run_native(src, na, ga):
        na[0].copy_(src)
        native_op(*na)

    bench = _benchmark(
        NativeCacheWorkload, run_native, _run_cache_candidate, native_op=native_op
    )
    # Enter before the lazy input iterator allocates weights and mutable caches.
    # Wrapping only the timed calls would leave ordinary tensors on the in-place
    # dispatch path. Keep reset, validation and timing symmetric for both ops.
    use_inference = not Config.query and flaggems_vllm.vendor_name in (
        "hygon",
        "thead",
        "nvidia",
    )
    with torch.inference_mode() if use_inference else nullcontext():
        bench.run()


class MthreadsComponentsWorkload(NativeCacheWorkload):
    """Compare the same cache payload with installed MUSA components."""

    cache_layout = "logical"
    native_label = "MUSA components"
    variant_prefix = "MUSA_components_"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (t, q, 16) for t in (1, 16, 128, 512, 1024, 4096) for q in (8, 16)
        ]
        self.shape_desc = "T, Q heads, KV block size (MUSA native components)"

    def prepare_native(self, args):
        try:
            return {"prepared": mthreads_components(args)}
        except (ImportError, OSError, NotImplementedError) as exc:
            pytest.skip(f"MUSA native components unavailable: {exc}")


@pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert
@pytest.mark.skipif(flaggems_vllm.vendor_name != "mthreads", reason="MUSA required")
def test_perf_mthreads_minimax_m3_components():
    def run_native(src, na, ga, prepared):
        na[0].copy_(src)
        prepared()

    _benchmark(MthreadsComponentsWorkload, run_native, _run_cache_candidate).run()
