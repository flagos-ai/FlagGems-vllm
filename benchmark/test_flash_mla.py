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
import math
import os
import warnings

import pytest
import torch
import triton

import flaggems_vllm

from . import base, consts
from .conftest import Config

vendor_name = flaggems_vllm.vendor_name
torch_device_fn = flaggems_vllm.runtime.torch_device_fn


_NATIVE_MLA = {
    "nvidia": (
        "vllm.third_party.flashmla.flash_mla_interface",
        "flash_mla",
    ),
    "thead": ("flash_mla",),
    "ascend": ("torch_npu",),
    "iluvatar": ("ixformer",),
    "hygon": ("flash_mla",),
}


class _SingleSetCache:
    """Single-slot cache keyed by key, tensor identity, and version counter."""

    def __init__(self):
        self.key = None
        self.refs = ()
        self.versions = ()
        self.value = None

    def clear(self):
        self.key = None
        self.refs = ()
        self.versions = ()
        self.value = None

    def get(self, key, tensors):
        if (
            self.key == key
            and len(tensors) == len(self.refs)
            and all(
                a is b and a._version == v
                for a, b, v in zip(tensors, self.refs, self.versions)
            )
        ):
            return self.value
        return None

    def set(self, key, tensors, value):
        self.key = key
        self.refs = tuple(tensors)
        self.versions = tuple(t._version for t in tensors)
        self.value = value


_MLA_META_CACHE = _SingleSetCache()
_FIA_SPLIT_CACHE = _SingleSetCache()
_ILV_PAGE_CACHE = _SingleSetCache()


def _paged_native_op(fn, meta_fn):
    """Adapt flash_mla_with_kvcache-style kernels to the benchmark signature."""

    def op(
        q,
        block_table,
        blocked_k,
        max_seqlen_pad,
        block_size,
        b,
        s_q,
        cache_seqlens,
        h_q,
        h_kv,
        d,
        dv,
        causal,
    ):
        key = (s_q, h_q, h_kv, max_seqlen_pad)
        tensors = (cache_seqlens,)
        meta = _MLA_META_CACHE.get(key, tensors)
        if meta is None:
            # Build scheduler metadata once per input set outside the timed region.
            meta = meta_fn(cache_seqlens, s_q * h_q // h_kv, h_kv)
            _MLA_META_CACHE.set(key, tensors, meta)
            torch_device_fn.synchronize()
        tile_scheduler_metadata, num_splits = meta
        return fn(
            q,
            blocked_k,
            block_table,
            cache_seqlens,
            dv,
            tile_scheduler_metadata,
            num_splits,
            causal=causal,
        )

    return op


def _fia_native_op(
    q,
    block_table,
    blocked_k,
    max_seqlen_pad,
    block_size,
    b,
    s_q,
    cache_seqlens,
    h_q,
    h_kv,
    d,
    dv,
    causal,
):
    """Adapt CANN FIA in MLA mode (nope/rope split, BNSD layout)."""
    key = (b, s_q, dv)
    tensors = (q, blocked_k)
    state = _FIA_SPLIT_CACHE.get(key, tensors)
    if state is None:
        # Amortize layout split/transpose outside the timed region.
        q_nope = q[..., :dv].transpose(1, 2).contiguous()
        q_rope = q[..., dv:].transpose(1, 2).contiguous()
        k_nope = blocked_k[..., :dv].permute(0, 2, 1, 3).contiguous()
        k_rope = blocked_k[..., dv:].permute(0, 2, 1, 3).contiguous()
        seqlen_q = torch.full([b], s_q, dtype=torch.int32, device=q.device)
        state = (q_nope, q_rope, k_nope, k_rope, seqlen_q)
        _FIA_SPLIT_CACHE.set(key, tensors, state)
        torch_device_fn.synchronize()
    q_nope, q_rope, k_nope, k_rope, seqlen_q = state

    out = torch.ops.npu.npu_fused_infer_attention_score_v2(
        q_nope,
        k_nope,
        k_nope,
        query_rope=q_rope,
        key_rope=k_rope,
        block_table=block_table,
        actual_seq_qlen=seqlen_q,
        actual_seq_kvlen=cache_seqlens,
        num_query_heads=h_q,
        num_key_value_heads=h_kv,
        softmax_scale=1.0 / math.sqrt(d),
        input_layout="BNSD",
        block_size=block_size,
        sparse_mode=0,
        return_softmax_lse=True,
    )
    return out[0].transpose(1, 2), out[1]


def _ixformer_native_op(ixformer_mod):
    """Adapt Iluvatar ixformer paged MLA (16-token pages) to the benchmark signature."""

    def op(
        q,
        block_table,
        blocked_k,
        max_seqlen_pad,
        block_size,
        b,
        s_q,
        cache_seqlens,
        h_q,
        h_kv,
        d,
        dv,
        causal,
    ):
        key = (b, block_table.shape[1], block_size)
        tensors = (block_table, blocked_k)
        state = _ILV_PAGE_CACHE.get(key, tensors)
        if state is None:
            # ixformer.vllm_paged_attention_mla requires 16-token pages; map
            # larger pages (e.g. block_size=64) outside the timed region.
            if block_size == 16:
                bt_16 = block_table
            else:
                assert (
                    block_size % 16 == 0
                ), f"ixformer MLA requires 16-aligned block_size, got {block_size}"
                ratio = block_size // 16
                sub_offsets = torch.arange(
                    ratio, device=block_table.device, dtype=block_table.dtype
                )
                bt_16 = (
                    (block_table.unsqueeze(-1) * ratio + sub_offsets)
                    .reshape(b, -1)
                    .contiguous()
                )
            bk_16 = blocked_k.contiguous().view(-1, 16, d)
            state = (bt_16, bk_16)
            _ILV_PAGE_CACHE.set(key, tensors, state)
            torch_device_fn.synchronize()
        bt_16, bk_16 = state
        out = torch.empty([b * s_q, h_q, dv], dtype=q.dtype, device=q.device)
        ixformer_mod.vllm_paged_attention_mla(
            out,
            q.view(b * s_q, h_q, d),
            bk_16,
            1.0 / math.sqrt(d),
            bt_16,
            cache_seqlens,
            max_seqlen_pad,
        )
        return out.view(b, s_q, h_q, dv)

    return op


def _native_baseline():
    """Vendor-native dense MLA decode baseline, or None when unavailable."""
    entry = _NATIVE_MLA.get(vendor_name)
    if entry is None:
        warnings.warn(
            f"flash_mla benchmark: vendor {vendor_name!r} has no native baseline; "
            "running without one, so latency_base/speedup stay empty.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    if vendor_name == "ascend":
        try:
            importlib.import_module(entry[0])
            getattr(torch.ops.npu, "npu_fused_infer_attention_score_v2")
            return _fia_native_op
        except (ImportError, OSError, AttributeError) as exc:
            warnings.warn(
                f"flash_mla benchmark: ascend native baseline unavailable ({exc!r}); "
                "running without one, so latency_base/speedup stay empty.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None

    if vendor_name == "iluvatar":
        try:
            ixformer_mod = importlib.import_module(entry[0])
            if not callable(getattr(ixformer_mod, "vllm_paged_attention_mla")):
                raise AttributeError("vllm_paged_attention_mla is not callable")
            return _ixformer_native_op(ixformer_mod)
        except (ImportError, OSError, AttributeError) as exc:
            warnings.warn(
                f"flash_mla benchmark: iluvatar native baseline unavailable ({exc!r}); "
                "running without one, so latency_base/speedup stay empty.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None

    errors = []
    for name in entry:
        try:
            module = importlib.import_module(name)
            fn = getattr(module, "flash_mla_with_kvcache")
            meta_fn = getattr(module, "get_mla_metadata")
            if callable(fn) and callable(meta_fn):
                return _paged_native_op(fn, meta_fn)
            errors.append(
                f"{name} (missing callable flash_mla_with_kvcache/get_mla_metadata)"
            )
        except (ImportError, OSError, AttributeError) as exc:
            errors.append(f"{name} ({exc!r})")

    warnings.warn(
        f"flash_mla benchmark: {vendor_name} declares a native baseline at {entry} "
        f"but it could not be loaded ({'; '.join(errors)}); running without one, "
        "so latency_base/speedup stay empty.",
        RuntimeWarning,
        stacklevel=2,
    )
    return None


def _first_out(value):
    """Native MLA kernels return (out, lse); flaggems_vllm.flash_mla returns out."""
    if isinstance(value, (tuple, list)):
        return value[0]
    return value


def _native_cosine(native_op, probe_args):
    """Compare one native call against ours so we never time a different op."""
    with torch.no_grad():
        native_out = _first_out(native_op(*probe_args)).float()
        gems_out = _first_out(flaggems_vllm.flash_mla(*probe_args)).float()
    assert native_out.shape == gems_out.shape, (
        f"native out {tuple(native_out.shape)} vs ours " f"{tuple(gems_out.shape)}"
    )
    return torch.nn.functional.cosine_similarity(
        native_out.flatten(), gems_out.flatten(), 0
    ).item()


class _CheckedOp:
    """Wrap the op so every distinct shape is verified against the baseline."""

    def __init__(self, op, baseline, min_cos=0.999):
        self.op = op
        self.baseline = baseline
        self.min_cos = min_cos
        self.seen = {}

    @staticmethod
    def _key(args, kwargs=()):
        # GenericBenchmark passes inputs as kwargs, so key both args and kwargs.
        vals = list(args)
        if isinstance(kwargs, dict):
            vals += list(kwargs.values())
        elif kwargs:
            vals += list(kwargs)
        return tuple(tuple(v.shape) for v in vals if hasattr(v, "shape"))

    def __call__(self, *args, **kwargs):
        out = self.op(*args, **kwargs)
        key = self._key(args, kwargs)
        if key in self.seen:
            return out
        self.seen[key] = True
        with torch.no_grad():
            ref = _first_out(self.baseline(*args)).float()
            got = _first_out(out).float()
            cos = torch.nn.functional.cosine_similarity(
                ref.flatten(), got.flatten(), 0
            ).item()
        if cos < self.min_cos:
            raise AssertionError(
                f"flash_mla output disagrees with the baseline: cos={cos:.6f} "
                f"< {self.min_cos} at shapes {key}. Refusing to benchmark a "
                f"wrong kernel (set FLAGGEMS_VLLM_BENCH_MIN_COS to relax)."
            )
        return out


class FlashMLABenchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        # self.shapes is a list of tuples, each containing three elements:
        # (batch, num_heads, seq_len, head_size).
        return []

    def get_latency(self, op, *args, **kwargs):
        """Use triton do_bench on Ascend so multi-op calls match CUDA timing."""
        if vendor_name == "ascend" and Config.mode == consts.BenchMode.KERNEL:
            fn = lambda: op(*args, **kwargs)
            return triton.testing.do_bench(
                fn,
                warmup=Config.warm_up,
                rep=Config.repetition,
                return_mode="median",
            )
        return super().get_latency(op, *args, **kwargs)


@pytest.mark.flash_mla
def test_flash_mla(monkeypatch):
    def flash_mla_kwargs(shape, dtype, device):
        seqlen = shape[0]
        b = 128
        s_q = 1
        h_q = 128
        h_kv = 1
        d = 576
        dv = 512
        causal = True
        block_size = 64
        cache_seqlens = torch.tensor(
            [seqlen + 2 * i for i in range(b)],
            dtype=torch.int32,
            device=device,
        )
        max_seqlen = cache_seqlens.max().item()
        max_seqlen_pad = triton.cdiv(max_seqlen, 256) * 256

        q = torch.randn([b, s_q, h_q, d], dtype=dtype, device=device)
        block_table = torch.arange(
            b * max_seqlen_pad // block_size, dtype=torch.int32, device=device
        ).view(b, max_seqlen_pad // block_size)
        blocked_k = torch.randn(
            [block_table.numel(), block_size, h_kv, d],
            dtype=dtype,
            device=device,
        )
        yield q, block_table, blocked_k, max_seqlen_pad, block_size, b, s_q, cache_seqlens, h_q, h_kv, d, dv, causal

    baseline_op = _native_baseline()
    if baseline_op is None:
        gems_op = flaggems_vllm.flash_mla
    else:
        probe_args = next(flash_mla_kwargs((2048,), torch.bfloat16, base.device))
        cos = _native_cosine(baseline_op, probe_args)
        print(f"[native] cos={cos:.6f}")
        assert (
            cos > 0.95
        ), f"native baseline disagrees with FlagGems-vllm (cos={cos:.4f})"
        del probe_args
        _MLA_META_CACHE.clear()
        _FIA_SPLIT_CACHE.clear()
        _ILV_PAGE_CACHE.clear()
        empty_cache = getattr(torch_device_fn, "empty_cache", None)
        if callable(empty_cache):
            empty_cache()
        gems_op = _CheckedOp(
            flaggems_vllm.flash_mla,
            baseline_op,
            float(os.environ.get("FLAGGEMS_VLLM_BENCH_MIN_COS", "0.999")),
        )

    bench = FlashMLABenchmark(
        op_name="flash_mla",
        input_fn=flash_mla_kwargs,
        torch_op=baseline_op,
        gems_op=gems_op,
        dtypes=[
            torch.bfloat16,
        ],
    )
    bench.run()
