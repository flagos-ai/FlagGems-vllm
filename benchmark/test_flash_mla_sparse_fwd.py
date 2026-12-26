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
from typing import List

import pytest
import torch

import flaggems_vllm

from . import base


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


class MetaxH16PrefillBenchmark(base.Benchmark):
    def __init__(self):
        super().__init__("flash_mla_sparse_fwd", self._padded_h64, [torch.bfloat16])
        self.strict_vendor_baseline = True
        self.set_gems(flaggems_vllm.flash_mla_sparse_fwd)

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1008, 128), (1019, 256), (1024, 1152)]
        self.shape_desc = "queries, topk"

    def record_shapes(self, *args, **kwargs):
        return super().record_shapes(*args, baseline="FlagGems padded H64", **kwargs)

    def get_input_iter(self, dtype):
        gen = torch.Generator(self.device).manual_seed(1042)
        for rows, topk in self.shapes:
            q = torch.randn(
                (rows, 16, 512), device=self.device, generator=gen, dtype=dtype
            )
            kv = torch.randn(
                (8192, 1, 512), device=self.device, generator=gen, dtype=dtype
            )
            ids = torch.randint(
                kv.shape[0],
                (rows, 1, topk),
                device=self.device,
                generator=gen,
                dtype=torch.int32,
            )
            sink = torch.randn(
                (16,), device=self.device, generator=gen, dtype=torch.float32
            )
            lengths = torch.full((rows,), topk, device=self.device, dtype=torch.int32)
            # The existing implementation accepts 64 or 128 heads. Pad once
            # outside timing and leave the padded output in its native layout.
            self.q64 = torch.zeros((rows, 64, 512), device=self.device, dtype=dtype)
            self.q64[:, :16].copy_(q)
            self.sink64 = torch.full(
                (64,), -torch.inf, device=self.device, dtype=sink.dtype
            )
            self.sink64[:16].copy_(sink)
            yield q, kv, ids, 512**-0.5, 512, sink, lengths

    def _padded_h64(self, q, kv, ids, scale, d_v, sink, lengths):
        return flaggems_vllm.flash_mla_sparse_fwd(
            self.q64, kv, ids, scale, d_v, self.sink64, lengths
        )


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX C550 required")
def test_flash_mla_sparse_fwd_metax_h16_prefill():
    if "c550" not in torch.cuda.get_device_name().lower():
        pytest.skip("Requires C550")
    MetaxH16PrefillBenchmark().run()
