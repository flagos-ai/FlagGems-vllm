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

import dataclasses
import math
import random
import statistics
from dataclasses import asdict
from typing import List

import pytest
import torch

import flaggems_vllm
from tests.sparse_flash_attention_utils import (
    HYGON_SPARSE_FWD_SHAPES,
    make_hygon_indices,
)

from . import base
from .conftest import Config, emit_record_logger, update_result
from .consts import BenchmarkMetrics, BenchmarkResult, BenchMode


def _get_vllm_flashmla_sparse_reference():
    """Return vLLM's sparse FlashMLA op only when its extension is usable."""
    try:
        from vllm.v1.attention.ops import flashmla
    except Exception as error:
        return None, f"vLLM FlashMLA could not be imported: {error}"

    support_check = getattr(flashmla, "is_flashmla_sparse_supported", None)
    if not callable(support_check):
        return None, "vLLM does not expose is_flashmla_sparse_supported()"

    try:
        support = support_check()
    except Exception as error:
        return None, f"vLLM FlashMLA capability check failed: {error}"

    if isinstance(support, tuple):
        supported, reason = support
    else:
        supported, reason = bool(support), None
    if not supported:
        return None, reason or "vLLM sparse FlashMLA is not supported"

    reference = getattr(flashmla, "flash_mla_sparse_fwd", None)
    if not callable(reference):
        return None, "vLLM sparse FlashMLA reference is not callable"
    return reference, None


vllm_flash_mla_sparse_fwd, VLLM_FLASHMLA_SPARSE_UNAVAILABLE_REASON = (
    _get_vllm_flashmla_sparse_reference()
)
HAS_VLLM_FLASHMLA_SPARSE = vllm_flash_mla_sparse_fwd is not None


@dataclasses.dataclass
class TestParam:
    # Instruct pytest to ignore this class
    __test__ = False

    s_q: int
    s_kv: int
    topk: int
    h_q: int = 128
    h_kv: int = 1
    d_qk: int = 512
    d_v: int = 512
    is_all_indices_invalid: bool = False
    num_warmup: int = 5
    num_runs: int = 10
    have_attn_sink: bool = False
    have_topk_length: bool = False
    dtype: torch.dtype = torch.bfloat16
    device: torch.device = flaggems_vllm.device


# used by make_input_flashmla
_flashmla_sparse_counter = 0


class FlashmlaSparseBenchmark(base.Benchmark):
    def __init__(self):
        super().__init__(
            "flash_mla_sparse_fwd", vllm_flash_mla_sparse_fwd, [torch.bfloat16]
        )
        self.set_gems(flaggems_vllm.flash_mla_sparse_fwd)

    def set_shapes(self, shape_file_path=None):
        self.shape_desc = "SQ, HQ, DQK, SKV, HKV, TOPK, DV"
        # production prefill calls; SQ values within 2% merged
        self.shapes = [
            # DeepSeek-V4-Flash prefill
            (4, 64, 512, 66048, 1, 128, 512),
            (4, 64, 512, 1114624, 1, 640, 512),
            (4, 64, 512, 98816, 1, 8320, 512),
            (9, 64, 512, 1114624, 1, 640, 512),
            (9, 64, 512, 98816, 1, 8320, 512),
            (1028, 64, 512, 66048, 1, 128, 512),
            (1028, 64, 512, 1114624, 1, 640, 512),
            (1028, 64, 512, 98816, 1, 8320, 512),
            (4112, 64, 512, 66048, 1, 128, 512),
            (4112, 64, 512, 1114624, 1, 640, 512),
            (4112, 64, 512, 98816, 1, 8320, 512),
            (16384, 64, 512, 66048, 1, 128, 512),
            (16384, 64, 512, 1114624, 1, 640, 512),
            (16384, 64, 512, 98816, 1, 8320, 512),
            # GLM-5.2 prefill
            (64, 64, 576, 361344, 1, 2048, 512),
            (449, 64, 576, 361344, 1, 2048, 512),
            (512, 64, 576, 361344, 1, 2048, 512),
            (1280, 64, 576, 361344, 1, 2048, 512),
            (2821, 64, 576, 361344, 1, 2048, 512),
            (3586, 64, 576, 361344, 1, 2048, 512),
            (11264, 64, 576, 361344, 1, 2048, 512),
            (12356, 64, 576, 361344, 1, 2048, 512),
            (16384, 64, 576, 361344, 1, 2048, 512),
        ]

    def get_input_iter(self, dtype):
        _ = dtype
        for s_q, h_q, d_qk, s_kv, h_kv, topk, d_v in self.shapes:
            param = TestParam(
                s_q,
                s_kv,
                topk,
                h_q=h_q,
                h_kv=h_kv,
                d_qk=d_qk,
                d_v=d_v,
                # DeepSeek-V4 passes attn_sink; GLM-5 (DQK=576) does not
                have_attn_sink=d_qk == 512,
            )
            yield from FlashmlaSparseBenchmark.make_input_flashmla(param)

    @staticmethod
    def _init_seed(seed):
        random.seed(seed)
        torch.manual_seed(seed)

    @staticmethod
    def _randperm_batch(
        batch_size: int,
        perm_range: torch.Tensor,
        perm_size: int,
        paddings: List[int],
    ) -> torch.Tensor:
        """
        Generate random permutations in batch
        The return tensor, denoted as `res`, has a shape of [batch_size, perm_size].
        `0 <= res[i, :] < perm_range[i]` holds.
        Values within each row are unique.
        If, for some `i`, `perm_range[i] < perm_size` holds, then `res[i, :]` contains
        values in `[0, perm_range[i])` as many as possible, and the rest are filled with `padding`.
        """
        if perm_range.numel() != batch_size:
            raise ValueError("perm_range must contain one value per batch row")
        if perm_size < 0:
            raise ValueError("perm_size must be non-negative")
        if not paddings:
            raise ValueError("paddings must not be empty")

        ranges = perm_range.to(device="cpu", dtype=torch.int64).reshape(-1)
        if torch.any(ranges < 0):
            raise ValueError("perm_range values must be non-negative")

        # An affine permutation (offset + step * i) % range is unique whenever
        # step and range are coprime.  It needs only O(perm_size) temporary
        # storage instead of the previous O(batch_size * max(perm_range))
        # random score matrix (about 2 GiB for the largest benchmark case).
        positions = torch.arange(perm_size, dtype=torch.int64)
        padding_values = torch.tensor(paddings, dtype=torch.int32)
        res = torch.empty((batch_size, perm_size), dtype=torch.int32)
        for row, range_value in enumerate(ranges.tolist()):
            valid_size = min(range_value, perm_size)
            if valid_size:
                offset = random.randrange(range_value)
                step = 1
                if range_value > 1:
                    step = random.randrange(1, range_value)
                    while math.gcd(step, range_value) != 1:
                        step += 1
                        if step == range_value:
                            step = 1
                values = (offset + step * positions[:valid_size]) % range_value
                res[row, :valid_size] = values.to(torch.int32)

            if valid_size < perm_size:
                if len(paddings) == 1:
                    res[row, valid_size:].fill_(paddings[0])
                else:
                    filler_indices = torch.randint(
                        0, len(paddings), (perm_size - valid_size,)
                    )
                    res[row, valid_size:] = padding_values[filler_indices]
        return res

    @staticmethod
    def make_input_flashmla(param: TestParam):
        """Create input data for sparse MLA operator by referring to the FlashMLA examples"""
        s_q = param.s_q
        s_kv = param.s_kv
        h_q = param.h_q
        h_kv = param.h_kv
        d_qk = param.d_qk
        topk = param.topk
        have_attn_sink = param.have_attn_sink
        have_topk_length = param.have_topk_length
        is_all_indices_invalid = param.is_all_indices_invalid
        dtype = param.dtype
        device = param.device

        global _flashmla_sparse_counter
        FlashmlaSparseBenchmark._init_seed(_flashmla_sparse_counter)
        _flashmla_sparse_counter = _flashmla_sparse_counter + 1

        q = (
            torch.randn((s_q, h_q, d_qk), dtype=dtype, device=device) / 10
            + (random.random() - 0.5) / 10
        )
        kv = (
            torch.randn((s_kv, h_kv, d_qk), dtype=dtype, device=device) / 10
            + (random.random() - 0.5) / 10
        )
        q = q.clamp_(-10, 10)
        kv = kv.clamp_(-10, 10)
        invalid_indices_candidate = [
            -2147483648,
            -123456,
            -1,
            s_kv,
            114514,
            1919810,
            2147480000,
            2147483647,
        ]

        indices = FlashmlaSparseBenchmark._randperm_batch(
            s_q,
            torch.full((s_q,), s_kv, dtype=torch.int32),
            topk,
            invalid_indices_candidate,
        ).view(s_q, h_kv, topk)
        if is_all_indices_invalid:
            all_indices_invalid_mask = torch.randn(s_q, device="cpu") < -2
            indices[
                all_indices_invalid_mask[:, None, None].broadcast_to(indices.shape)
            ] = random.choice(invalid_indices_candidate)
        indices = indices.to(device)

        attn_sink = None
        if have_attn_sink:
            attn_sink = torch.randn((h_q,), dtype=torch.float32, device=device)
            mask = torch.randn((h_q,), dtype=torch.float32, device=device)
            attn_sink[mask < -0.5] = float("-inf")
            attn_sink[mask > +0.5] = float("+inf")

        topk_length = None
        if have_topk_length:
            topk_length = torch.randint(
                0, max(topk + 1, 64), (s_q,), dtype=torch.int32, device=device
            ).clamp_max(topk)

        yield (q, kv, indices, 0.5, param.d_v, attn_sink, topk_length)


class MetaxHq8DecodeBenchmark(base.Benchmark):
    def __init__(self, native_sparse_fwd):
        super().__init__("flash_mla_sparse_fwd", self._native_hq8, [torch.bfloat16])
        self.native_sparse_fwd = native_sparse_fwd
        self.set_gems(flaggems_vllm.flash_mla_sparse_fwd)

    def set_shapes(self, shape_file_path=None):
        self.shape_desc = "SQ, TOPK"
        self.shapes = [(1, 2048), (7, 2048)]

    def get_input_iter(self, dtype):
        for rows, topk in self.shapes:
            generator = torch.Generator(self.device).manual_seed(542)
            q = torch.randn(
                (rows, 8, 576), dtype=dtype, device=self.device, generator=generator
            )
            kv = torch.randn(
                (131072, 1, 576), dtype=dtype, device=self.device, generator=generator
            )
            indices = torch.randint(
                kv.shape[0],
                (rows, 1, topk),
                device=self.device,
                dtype=torch.int32,
                generator=generator,
            )
            length = torch.full((rows,), topk, device=self.device, dtype=torch.int32)
            sink = torch.randn(
                (8,), dtype=torch.float32, device=self.device, generator=generator
            )
            self._padded_q = torch.zeros(
                (rows, 64, 576), dtype=dtype, device=self.device
            )
            self._padded_sink = torch.full(
                (64,), -torch.inf, dtype=sink.dtype, device=self.device
            )
            yield q, kv, indices, 0.0625, {"attn_sink": sink, "topk_length": length}

    def _native_hq8(self, q, kv, indices, sm_scale, *, attn_sink, topk_length):
        self._padded_q[:, :8].copy_(q)
        self._padded_sink[:8].copy_(attn_sink)
        out, maximum, lse = self.native_sparse_fwd(
            self._padded_q,
            kv,
            indices,
            sm_scale,
            attn_sink=self._padded_sink,
            topk_length=topk_length,
        )
        return out[:, :8].contiguous(), maximum[:, :8], lse[:, :8]


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.skipif(
    not HAS_VLLM_FLASHMLA_SPARSE and flaggems_vllm.vendor_name != "enflame",
    reason=(
        VLLM_FLASHMLA_SPARSE_UNAVAILABLE_REASON or "vLLM sparse FlashMLA is unavailable"
    ),
)
def test_flash_mla_sparse_fwd():
    bench = FlashmlaSparseBenchmark()
    bench.run()


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available(),
    reason="MetaX C550 required",
)
def test_flash_mla_sparse_fwd_metax_hq8_decode_benchmark():
    if "c550" not in torch.cuda.get_device_name().lower():
        pytest.skip("MetaX C550 required")
    native = pytest.importorskip("flash_mla.flash_mla_interface")
    bench = MetaxHq8DecodeBenchmark(native.flash_mla_sparse_fwd)
    bench.run()


def _load_hygon_flashmla_baseline():
    try:
        import flash_mla.flash_mla_interface as das_fm

        return das_fm, "flash_mla.flash_mla_interface"
    except ImportError:
        pass
    if HAS_VLLM_FLASHMLA_SPARSE:
        return vllm_flash_mla_sparse_fwd, "vllm.v1.attention.ops.flashmla"
    return None, None


class HygonFlashmlaSparseBenchmark:
    """Paired cold-L2 benchmark for Hygon DCU flash_mla_sparse_fwd."""

    def __init__(self, device=None):
        self.device = device or flaggems_vllm.device
        self.baseline_mod, self.baseline_name = _load_hygon_flashmla_baseline()
        self.l2_flush = None

    def _bench_ms(self, fn, warmup=8, iters=20):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            self.l2_flush.zero_()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize()
            times.append(ev0.elapsed_time(ev1))
        return statistics.median(times)

    def _paired_bench(self, candidate_fn, baseline_fn, warmup, iters):
        samples = []
        for rep in range(2):
            funcs = (
                (candidate_fn, baseline_fn) if rep == 0 else (baseline_fn, candidate_fn)
            )
            pair = [self._bench_ms(fn, warmup=warmup, iters=iters) for fn in funcs]
            samples.append(pair if rep == 0 else pair[::-1])
        ours = statistics.median(x[0] for x in samples)
        ref = statistics.median(x[1] for x in samples)
        assert math.isfinite(ours) and ours > 0, "invalid candidate timing"
        assert math.isfinite(ref) and ref > 0, "invalid baseline timing"
        return ours, ref

    @torch.inference_mode()
    def run(self):
        if self.baseline_mod is None:
            pytest.skip(
                "Hygon FlashMLA baseline (flash_mla / vllm flashmla) is unavailable"
            )
        baseline_fn = (
            self.baseline_mod.flash_mla_sparse_fwd
            if hasattr(self.baseline_mod, "flash_mla_sparse_fwd")
            else self.baseline_mod
        )
        self.l2_flush = torch.empty(
            64 * 1024 * 1024, dtype=torch.int32, device=self.device
        )
        kv_pool = {}
        for group, s_q, h_q, d_qk, s_kv, topk, has_sink in HYGON_SPARSE_FWD_SHAPES:
            torch.manual_seed(42)
            key = (s_kv, d_qk)
            if key not in kv_pool:
                kv_pool.clear()
                torch.cuda.empty_cache()
                kv_pool[key] = (
                    torch.randn(s_kv, 1, d_qk, device=self.device, dtype=torch.bfloat16)
                    * 0.1
                )
            kv = kv_pool[key]
            q = (
                torch.randn(s_q, h_q, d_qk, device=self.device, dtype=torch.bfloat16)
                * 0.1
            )
            idx = make_hygon_indices(s_q, s_kv, topk, self.device)
            sink = (
                torch.randn(h_q, device=self.device, dtype=torch.float32)
                if has_sink
                else None
            )
            scale = d_qk**-0.5

            def candidate():
                return flaggems_vllm.flash_mla_sparse_fwd(
                    q, kv, idx, scale, 512, sink, None
                )[0]

            def baseline():
                return baseline_fn(q, kv, idx, scale, 512, sink, None)[0]

            max_err = (candidate().float() - baseline().float()).abs().max().item()
            assert max_err <= 0.015, f"Accuracy mismatch {max_err}"

            iters = 10 if s_q * topk >= 8_000_000 else 25
            warmup = 4 if iters == 10 else 8
            ours_ms, ref_ms = self._paired_bench(candidate, baseline, warmup, iters)
            name = f"{group}_q{s_q}_h{h_q}_d{d_qk}_k{topk}"
            print(
                f"FLASHMLA_HYGON_RESULT case={name} baseline={self.baseline_name} "
                f"candidate_ms={ours_ms:.4f} baseline_ms={ref_ms:.4f} "
                f"speedup={ref_ms / ours_ms:.4f} max_err={max_err:.5f}"
            )
            metrics = BenchmarkMetrics(
                shape_detail={
                    "case": name,
                    "op": "flash_mla_sparse_fwd",
                    "q": (s_q, h_q, d_qk),
                    "s_kv": s_kv,
                    "topk": topk,
                    "baseline": self.baseline_name,
                },
                latency_base=ref_ms,
                latency=ours_ms,
                speedup=ref_ms / ours_ms,
            )
            result = BenchmarkResult(
                op_name="flash_mla_sparse_fwd",
                dtype=str(torch.bfloat16),
                mode=BenchMode.KERNEL.value,
                level=Config.bench_level.value,
                result=[metrics],
            )
            update_result(result.op_name, asdict(result), merge_by_dtype=True)
            emit_record_logger(result.to_json())
        kv_pool.clear()
        torch.cuda.empty_cache()


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon"
    or not torch.cuda.is_available()
    or torch.version.hip is None,
    reason="requires a Hygon DCU",
)
def test_flash_mla_sparse_fwd_hygon_perf():
    if Config.user_desired_dtypes and torch.bfloat16 not in Config.user_desired_dtypes:
        pytest.skip("torch.bfloat16 is not in --dtypes")
    HygonFlashmlaSparseBenchmark().run()
