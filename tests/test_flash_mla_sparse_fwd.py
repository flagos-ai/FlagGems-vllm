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
import inspect
import math
import random
import sys
from typing import List, Optional, Tuple

import pytest
import torch

import flaggems_vllm

random.seed(42)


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
if not HAS_VLLM_FLASHMLA_SPARSE:
    torch.set_float32_matmul_precision("high")


@dataclasses.dataclass
class Flashmla_Sparse_Test_Param:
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


class FlashmlaSparseTestKit:
    # used by torch vertion flashmla_sparse
    @staticmethod
    def _merge_two_lse(
        lse0: torch.Tensor, lse1: Optional[torch.Tensor], s_q: int, h_q: int
    ) -> torch.Tensor:
        if lse1 is None:
            return lse0

        return torch.logsumexp(
            torch.stack([lse0.view(s_q, h_q), lse1.broadcast_to(s_q, h_q)], dim=0),
            dim=0,
        )

    # torch version flashmla_sparse
    @staticmethod
    def torch_flash_mla_sparse_fwd(
        s_q: int,
        s_kv: int,
        h_q: int,
        h_kv: int,
        d_qk: int,
        topk: int,
        q: torch.Tensor,  # [s_q, h_q, d_qk]
        kv: torch.Tensor,  # [s_q, 1, d_qk]
        indices: torch.Tensor,  # [s_q, 1, topk]
        sm_scale: float,
        d_v: int,
        attn_sink: Optional[torch.Tensor],  # [h_q]
        topk_length: Optional[torch.Tensor],  # [s_q]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
        - o: [s_q, h_q, dv]
        - o_fp32: [s_q, h_q, dv]
        - max_logits: [s_q, h_q]
        - lse: [s_q, h_q]
        """
        indices = indices.clone().squeeze(1)
        if topk_length is not None:
            mask = torch.arange(topk, device=topk_length.device).unsqueeze(
                0
            ).broadcast_to(s_q, topk) >= topk_length.unsqueeze(1)
            indices[mask] = -1
        invalid_mask = (indices < 0) | (indices >= s_kv)
        indices[invalid_mask] = 0
        q = q.float()
        gathered_kv = (
            kv.index_select(dim=0, index=indices.flatten())
            .reshape(s_q, topk, d_qk)
            .float()
        )
        P = q @ gathered_kv.transpose(1, 2)
        P *= sm_scale
        P[invalid_mask.unsqueeze(1).broadcast_to(P.shape)] = float("-inf")

        orig_lse = torch.logsumexp(P, dim=-1)
        max_logits = P.max(dim=-1).values
        # Some torch backends (e.g. KunlunXin P800) reduce an all -inf row to the
        # most negative finite float instead of -inf, while FlashMLA and the
        # generic kernel report -inf for a query that attends to no valid key.
        max_logits = torch.where(orig_lse == float("-inf"), float("-inf"), max_logits)

        lse_for_o = FlashmlaSparseTestKit._merge_two_lse(orig_lse, attn_sink, s_q, h_q)
        if not torch.is_inference_mode_enabled():
            lse_for_o = lse_for_o.clone()
        lse_for_o[lse_for_o == float("-inf")] = float(
            "+inf"
        )  # So that corresponding O will be 0
        s_for_o = torch.exp(P - lse_for_o.unsqueeze(-1))
        out = s_for_o @ gathered_kv[..., :d_v]

        lonely_q_mask = orig_lse == float("-inf")
        orig_lse[lonely_q_mask] = float("+inf")
        return (out.to(torch.bfloat16), max_logits, orig_lse)

    @staticmethod
    def get_correctness_test_params():
        cases = [
            Flashmla_Sparse_Test_Param(s_q, s_kv, topk, h_q, h_kv, d_qk, d_v)
            for s_q in [64, 128, 512]
            for s_kv in [1024, 2048, 4096]
            for h_q in [64, 128, 256]
            for h_kv in [1]
            for d_qk in [576]
            for d_v in [512]
            for topk in [64, 128, 256]
        ]
        return cases

    @staticmethod
    def _init_seed(seed):
        random.seed(seed)
        torch.manual_seed(seed)

    @staticmethod
    def make_input(param: Flashmla_Sparse_Test_Param):
        """Create input data for sparse MLA operator"""
        S = param.s_q
        H = param.h_q
        DQK = param.d_qk
        SKV = param.s_kv
        HKV = param.h_kv
        topk = param.topk
        dtype = param.dtype
        device = param.device
        requires_grad = False

        FlashmlaSparseTestKit._init_seed(42)

        q = torch.randn((S, H, DQK), dtype=dtype, device=device).requires_grad_(
            requires_grad
        )
        kv = torch.randn((SKV, HKV, DQK), dtype=dtype, device=device).requires_grad_(
            requires_grad
        )

        indices = torch.full((S, HKV, topk), SKV, dtype=torch.int32, device=device)
        for t in range(S):
            for h in range(HKV):
                i_i = torch.randperm(max(1, t))[:topk]
                indices[t, h, : len(i_i)] = i_i

        return q, kv, indices

    @staticmethod
    def get_correctness_test_params_flashmla():
        cases = [
            Flashmla_Sparse_Test_Param(
                s_q,
                s_kv,
                topk,
                h_q,
                d_qk=d_qk,
                have_attn_sink=have_attn_sink,
                have_topk_length=have_topk_length,
            )
            for s_q in [1, 62, 213]
            for h_q in [128, 64]
            for d_qk in [512, 576]
            for s_kv, topk in [
                (592, 128),
                (1840, 256),
                (1592, 384),
                (1521, 512),
                (95, 128),
                (153, 256),
                (114, 384),
            ]
            for have_attn_sink in [True, False]
            for have_topk_length in [True, False]
        ]
        # DeepSeek-V4-Flash prefill: TOPK split, small head blocks, 8 and 16 warps
        cases += [
            Flashmla_Sparse_Test_Param(
                s_q,
                s_kv,
                topk,
                h_q=64,
                d_qk=512,
                have_attn_sink=True,
                have_topk_length=have_topk_length,
            )
            for s_q in [4, 9, 16, 40]
            for s_kv, topk in [(592, 128), (2048, 640), (16384, 8320)]
            for have_topk_length in [True, False]
        ]
        # GLM-5.2 prefill, most frequent calls (no attn_sink / topk_length)
        cases += [
            Flashmla_Sparse_Test_Param(s_q, 361344, 2048, h_q=64, d_qk=576)
            for s_q in [64, 449]
        ]
        return cases

    @staticmethod
    def _randperm_batch(
        batch_size: int,
        perm_range: torch.Tensor,
        perm_size: int,
        paddings: List[int],
    ) -> torch.Tensor:
        """
        Generate random permutations in batch
        The return tensor, denoted as `res`, has a shape of [batch_size, perm_size]. `0 <= res[i, :] < perm_range[i]`
        holds.
        Values within each row are unique.
        If, for some `i`, `perm_range[i] < perm_size` holds, then `res[i, :]` contains values in `[0, perm_range[i])`
        as many as possible, and the rest are filled with `padding`.
        """
        assert not torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        perm_range_max = max(int(torch.max(perm_range).item()), perm_size)
        rand = torch.rand(batch_size, perm_range_max, dtype=torch.float32)
        rand[
            torch.arange(0, perm_range_max).broadcast_to(batch_size, perm_range_max)
            >= perm_range.view(batch_size, 1)
        ] = float("-inf")
        res = rand.topk(perm_size, dim=-1, sorted=True).indices.to(torch.int32)
        if len(paddings) == 1:
            res[res >= perm_range.view(batch_size, 1)] = paddings[0]
        else:
            fillers = torch.tensor(paddings, dtype=torch.int32).index_select(
                0,
                torch.randint(0, len(paddings), (res.numel(),), dtype=torch.int32),
            )
            res.masked_scatter_(res >= perm_range.view(batch_size, 1), fillers)
        torch.use_deterministic_algorithms(False)
        return res

    @staticmethod
    def make_input_flashmla(param: Flashmla_Sparse_Test_Param):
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
        FlashmlaSparseTestKit._init_seed(_flashmla_sparse_counter)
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
        indices = FlashmlaSparseTestKit._randperm_batch(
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
        return q, kv, indices, attn_sink, topk_length


# KV rings of the T-Head TLE kernel; pipe is the default (the fixture sets
# FLAGGEMS_FLASHMLA_SPARSE_PIPE explicitly). On other vendors the switch is
# ignored and the pipe ring is skipped
RINGS = ["async", "pipe"]


@pytest.fixture(params=RINGS)
def ring(request, monkeypatch):
    ring = request.param
    if ring == "pipe":
        if flaggems_vllm.vendor_name != "thead":
            pytest.skip("the tle.pipe ring belongs to the T-Head kernel")
        from flaggems_vllm.runtime.backend._thead.ops import flashmla_sparse

        if not flashmla_sparse._flash_mla_sparse_tle_enabled("pipe"):
            pytest.skip("the TLE kernels are disabled or unsupported")
    monkeypatch.setenv("FLAGGEMS_FLASHMLA_SPARSE_PIPE", "1" if ring == "pipe" else "0")
    return ring


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available(),
    reason="MetaX C550 required",
)
@pytest.mark.parametrize(
    "rows,with_sink,with_length",
    [(1, False, False), (7, True, True)],
)
def test_flash_mla_sparse_fwd_metax_hq8_decode(rows, with_sink, with_length):
    device = flaggems_vllm.device
    if "c550" not in torch.cuda.get_device_name(device).lower():
        pytest.skip("MetaX C550 required")
    from flaggems_vllm.runtime.backend._metax.ops import flash_mla_sparse_fwd

    assert flaggems_vllm.flash_mla_sparse_fwd is flash_mla_sparse_fwd
    generator = torch.Generator(device).manual_seed(542)
    q = torch.randn(
        (rows, 8, 576), device=device, dtype=torch.bfloat16, generator=generator
    )
    kv = torch.randn((768, 1, 576), device=device, dtype=q.dtype, generator=generator)
    indices = torch.randint(
        kv.shape[0],
        (rows, 1, 2048),
        device=device,
        dtype=torch.int32,
        generator=generator,
    )
    indices[..., 31:64] = -1
    indices[..., 64] = kv.shape[0]
    sink = None
    if with_sink:
        sink = torch.tensor(
            [-torch.inf, 1.0, torch.inf, -10.0, 0.0, 3.0, 4.0, 8.0], device=device
        )
    length = None
    if with_length:
        length = torch.full((rows,), 1541, device=device, dtype=torch.int32)
        length[1] = 0
        indices[2].fill_(-1)

    def check(outputs):
        expected = FlashmlaSparseTestKit.torch_flash_mla_sparse_fwd(
            rows,
            kv.shape[0],
            8,
            1,
            576,
            2048,
            q.cpu(),
            kv.cpu(),
            indices.cpu(),
            0.0625,
            512,
            sink.cpu() if with_sink else None,
            length.cpu() if with_length else None,
        )
        out, maximum, lse = (tensor.cpu() for tensor in outputs)
        torch.testing.assert_close(out, expected[0], atol=0.01, rtol=0.01)
        torch.testing.assert_close(maximum, expected[1], atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(lse, expected[2], atol=1e-4, rtol=1e-5)

    op = flaggems_vllm.flash_mla_sparse_fwd
    args = q, kv, indices, 0.0625, 512, sink, length
    check(op(*args))
    if rows == 7:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = op(*args)
        q.neg_()
        length[1] = 75
        length[-1] = 0
        indices.copy_(indices.flip(-1))
        graph.replay()
        check(output)


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.parametrize("param", FlashmlaSparseTestKit.get_correctness_test_params())
def test_flashmla_sparse(param, ring):
    """Sparse MLA forward propagation test"""
    # Skip FlashMLA unsupported cases
    if param.h_q != 64 and param.h_q != 128:
        # RuntimeError: Unsupported h_q: 256
        # FlashMLA csrc/api/sparse_fwd.h:197
        # FlashMLA requires that h_q is 64 or 128
        return

    if param.topk % 128 != 0:
        # Assertion `params.topk % (2*B_TOPK) == 0` failed
        # FlashMLA csrc/sm90/prefill/sparse/phase1.cuh:577
        # FlashMLA csrc/sm90/prefill/sparse/config.h:27 "B_TOPK = 64"
        # topk not divisible by 128, not supported by FlashMLA
        return

    # Create input
    q, kv, indices = FlashmlaSparseTestKit.make_input(param)
    sm_scale = param.d_qk**-0.5

    if HAS_VLLM_FLASHMLA_SPARSE:
        ref_output, ref_max_logbits, ref_lse = vllm_flash_mla_sparse_fwd(
            q, kv, indices, sm_scale, param.d_v
        )
    else:
        (
            ref_output,
            ref_max_logbits,
            ref_lse,
        ) = FlashmlaSparseTestKit.torch_flash_mla_sparse_fwd(
            param.s_q,
            param.s_kv,
            param.h_q,
            param.h_kv,
            param.d_qk,
            param.topk,
            q,
            kv,
            indices,
            sm_scale,
            param.d_v,
            None,
            None,
        )

    # Your operator implementation
    your_output, your_max_logbits, your_lse = flaggems_vllm.flash_mla_sparse_fwd(
        q,
        kv,
        indices,
        sm_scale,
        param.d_v,
    )

    # Accuracy comparison
    flaggems_vllm.testing.assert_close(your_output, ref_output, param.dtype, atol=1e-2)
    flaggems_vllm.testing.assert_close(
        your_max_logbits, ref_max_logbits, torch.float32, atol=1e-4
    )
    flaggems_vllm.testing.assert_close(your_lse, ref_lse, torch.float32, atol=1e-4)


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.parametrize(
    "param", FlashmlaSparseTestKit.get_correctness_test_params_flashmla()
)
def test_flash_mla_sparse_flashmla(param: Flashmla_Sparse_Test_Param, ring):
    """Sparse MLA forward propagation test from FlashMLA"""
    # Create input
    q, kv, indices, attn_sink, topk_length = FlashmlaSparseTestKit.make_input_flashmla(
        param
    )
    sm_scale = 0.5

    if HAS_VLLM_FLASHMLA_SPARSE:
        ref_output, ref_max_logbits, ref_lse = vllm_flash_mla_sparse_fwd(
            q, kv, indices, sm_scale, param.d_v, attn_sink, topk_length
        )
    else:
        (
            ref_output,
            ref_max_logbits,
            ref_lse,
        ) = FlashmlaSparseTestKit.torch_flash_mla_sparse_fwd(
            param.s_q,
            param.s_kv,
            param.h_q,
            param.h_kv,
            param.d_qk,
            param.topk,
            q,
            kv,
            indices,
            sm_scale,
            param.d_v,
            attn_sink,
            topk_length,
        )

    # Your operator implementation
    your_output, your_max_logbits, your_lse = flaggems_vllm.flash_mla_sparse_fwd(
        q, kv, indices, sm_scale, param.d_v, attn_sink, topk_length
    )

    # Accuracy comparison
    torch.testing.assert_close(
        your_output, ref_output, atol=8e-4, rtol=3.01 / 128, equal_nan=False
    )  # cos_diff_tol=7e-6
    torch.testing.assert_close(
        your_max_logbits,
        ref_max_logbits,
        atol=1e-6,
        rtol=2.01 / 65536,
        equal_nan=False,
    )
    torch.testing.assert_close(
        your_lse, ref_lse, atol=1e-6, rtol=2.01 / 65536, equal_nan=False
    )


def _check_against_torch(q, kv, indices, attn_sink, topk_length, d_v=512):
    """Run the operator and compare all three outputs with the torch reference."""
    s_q, h_q, d_qk = q.shape
    sm_scale = 0.5
    (
        ref_output,
        ref_max_logits,
        ref_lse,
    ) = FlashmlaSparseTestKit.torch_flash_mla_sparse_fwd(
        s_q,
        kv.shape[0],
        h_q,
        1,
        d_qk,
        indices.shape[-1],
        q,
        kv,
        indices,
        sm_scale,
        d_v,
        attn_sink,
        topk_length,
    )
    output, max_logits, lse = flaggems_vllm.flash_mla_sparse_fwd(
        q, kv, indices, sm_scale, d_v, attn_sink, topk_length
    )
    torch.testing.assert_close(
        output, ref_output, atol=8e-4, rtol=3.01 / 128, equal_nan=False
    )
    torch.testing.assert_close(
        max_logits, ref_max_logits, atol=1e-4, rtol=2.01 / 65536, equal_nan=False
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-4, rtol=2.01 / 65536)


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.parametrize("d_qk", [512, 576])
@pytest.mark.parametrize("invalid", ["negative", "out_of_range"])
@pytest.mark.parametrize("have_topk_length", [False, True])
def test_flash_mla_sparse_leading_block_invalid(d_qk, invalid, have_topk_length):
    """The first key blocks of every row hold no valid index.

    A kernel that rescales its accumulator against the running max has no max to
    adopt yet, and must not carry a sentinel into the blocks that follow.
    """
    param = Flashmla_Sparse_Test_Param(
        96,
        4096,
        640,
        h_q=64,
        d_qk=d_qk,
        have_attn_sink=True,
        have_topk_length=have_topk_length,
    )
    q, kv, indices, attn_sink, topk_length = FlashmlaSparseTestKit.make_input_flashmla(
        param
    )
    # 64 slots cover the first key block of either d_qk.
    indices[:, :, :64] = -1 if invalid == "negative" else param.s_kv + 5
    if topk_length is not None:
        topk_length.clamp_(min=0, max=640)
    _check_against_torch(q, kv, indices, attn_sink, topk_length)


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.parametrize("d_qk", [512, 576])
def test_flash_mla_sparse_running_max_jump(d_qk):
    """The first block scores far below every later one.

    Every score in the first block is 0 and every later one is d_qk / 2, so the
    running max jumps by 256-288 nats (370-415 in base 2) in one step, beyond
    what f32 holds for exp2 against the stale max. The result must still be
    the exact softmax, which is a single value.
    """
    s_q, s_kv, topk, block = 96, 4096, 640, 64
    device = flaggems_vllm.device
    q = torch.ones((s_q, 64, d_qk), dtype=torch.bfloat16, device=device)
    kv = torch.ones((s_kv, 1, d_qk), dtype=torch.bfloat16, device=device)
    kv[:block] = 0
    # Row ids [0, block) are the low-scoring ones and come first in every row;
    # the rest are drawn from the high-scoring ids.
    FlashmlaSparseTestKit._init_seed(7)
    rest = torch.rand(s_q, s_kv - block, device=device).argsort(dim=-1)
    rest = (rest[:, : topk - block] + block).to(torch.int32)
    head = torch.arange(block, dtype=torch.int32, device=device).expand(s_q, block)
    indices = torch.cat([head, rest], dim=-1).view(s_q, 1, topk).contiguous()
    attn_sink = torch.zeros((64,), dtype=torch.float32, device=device)
    _check_against_torch(q, kv, indices, attn_sink, None)


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.parametrize("have_topk_length", [False, True])
def test_flash_mla_sparse_split_leading_block_invalid(have_topk_length):
    """Few tokens and a long TOPK split the key blocks over several CTAs.

    Each split starts at its own first block, so a split whose leading block is
    invalid has to cope the same way a whole row does.
    """
    param = Flashmla_Sparse_Test_Param(
        8,
        20000,
        8192,
        h_q=64,
        d_qk=512,
        have_attn_sink=True,
        have_topk_length=have_topk_length,
    )
    q, kv, indices, attn_sink, topk_length = FlashmlaSparseTestKit.make_input_flashmla(
        param
    )
    # Blank out whole stretches so that some splits start on an invalid block.
    for start in range(0, 8192, 1024):
        indices[:, :, start : start + 64] = -1
    _check_against_torch(q, kv, indices, attn_sink, topk_length)


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.parametrize("d_qk", [512, 576])
def test_flash_mla_sparse_rows_without_valid_index(d_qk):
    """Rows with no valid index return O = 0, max_logits = -inf and lse = +inf."""
    param = Flashmla_Sparse_Test_Param(
        96, 4096, 640, h_q=64, d_qk=d_qk, have_attn_sink=True
    )
    q, kv, indices, attn_sink, _ = FlashmlaSparseTestKit.make_input_flashmla(param)
    indices[::3] = -1
    _check_against_torch(q, kv, indices, attn_sink, None)


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.parametrize("d_qk", [512, 576])
@pytest.mark.parametrize("s_q", [64, 256])
def test_flash_mla_sparse_repeated_launch(d_qk, s_q, monkeypatch):
    """The second call replays the captured launcher and must match the first.

    s_q=64 takes the split path, which replays both the forward and combine
    kernels; s_q=256 takes the single-launch LDS (512) or register (576) path.
    """
    monkeypatch.setattr(
        sys.modules[__name__], "_flashmla_sparse_counter", _flashmla_sparse_counter
    )
    if flaggems_vllm.vendor_name == "hygon":
        from flaggems_vllm.runtime.backend._hygon.ops import flashmla_sparse

        monkeypatch.setattr(flashmla_sparse, "_LAUNCH_CACHE", {})
    param = Flashmla_Sparse_Test_Param(
        s_q, 4096, 640, h_q=64, d_qk=d_qk, have_attn_sink=True
    )
    q, kv, indices, attn_sink, topk_length = FlashmlaSparseTestKit.make_input_flashmla(
        param
    )
    args = (q, kv, indices, 0.5, param.d_v, attn_sink, topk_length)
    first = flaggems_vllm.flash_mla_sparse_fwd(*args)
    if (
        flaggems_vllm.vendor_name == "hygon"
        and flashmla_sparse._raw_stream is not None
        and flashmla_sparse._replay_allowed()
    ):
        assert len(flashmla_sparse._LAUNCH_CACHE) == 1
        plan = next(iter(flashmla_sparse._LAUNCH_CACHE.values()))
        assert isinstance(plan, tuple) and plan is not False
        assert plan[0] is not None
        assert (plan[1] is not None) == (s_q == 64)
    second = flaggems_vllm.flash_mla_sparse_fwd(*args)
    for expected, actual in zip(first, second):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    _check_against_torch(q, kv, indices, attn_sink, topk_length)


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.parametrize(
    "rows,d_qk,sink,length",
    [
        (16, 512, True, True),
        (16, 576, False, True),
        (256, 512, False, False),
        (256, 576, True, False),
    ],
)
def test_flash_mla_sparse_hygon_host_replay(rows, d_qk, sink, length, monkeypatch):
    if flaggems_vllm.vendor_name != "hygon":
        pytest.skip("Requires Hygon backend")
    from flaggems_vllm.runtime.backend._hygon.ops import (  # noqa: flaggems_vllm_dispatch
        flashmla_sparse as op,
    )

    monkeypatch.setattr(
        sys.modules[__name__], "_flashmla_sparse_counter", _flashmla_sparse_counter
    )
    monkeypatch.setattr(op, "_LAUNCH_CACHE", {})
    param = Flashmla_Sparse_Test_Param(
        rows, 4096, 640, h_q=64, d_qk=d_qk, have_attn_sink=sink, have_topk_length=length
    )
    q, kv, idx, attn, lengths = FlashmlaSparseTestKit.make_input_flashmla(param)
    fn = flaggems_vllm.flash_mla_sparse_fwd
    fn(q, kv, idx, 0.5, 512, attn, lengths)
    if not any(op._LAUNCH_CACHE.values()):
        pytest.skip("Launcher ABI does not support replay")
    args = (q, kv, idx, 0.375, 512, attn, lengths)
    with monkeypatch.context() as patch:
        patch.setattr(op, "_host_extension", lambda: None)
        expected = fn(*args)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with monkeypatch.context() as patch:
            patch.setattr(op, "_replay", lambda *_: pytest.fail("missed host replay"))
            actual = fn(*args)
    torch.cuda.current_stream().wait_stream(stream)
    for x, y in zip(expected, actual):
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))

    # Changing the pointer specialization must miss before any submission.
    buf = torch.empty(q.numel() + 1, device=q.device, dtype=q.dtype)
    assert op._try_host_replay(buf[1:].view_as(q), *args[1:]) is None
    assert op._try_host_replay(q, kv[:-1], *args[2:]) is None
    with monkeypatch.context() as patch:
        patch.setattr(op.torch_device_fn, "is_current_stream_capturing", lambda: True)
        assert op._try_host_replay(*args) is None
    with monkeypatch.context() as patch:
        patch.setattr(op, "_replay_allowed", lambda: False)
        assert op._try_host_replay(*args) is None


@pytest.mark.flash_mla_sparse_fwd
def test_flash_mla_sparse_hygon_combine_error(monkeypatch):
    if flaggems_vllm.vendor_name != "hygon":
        pytest.skip("Requires Hygon backend")
    from flaggems_vllm.runtime.backend._hygon.ops import (  # noqa: flaggems_vllm_dispatch
        flashmla_sparse as op,
    )

    monkeypatch.setattr(op, "_LAUNCH_CACHE", {})
    q, kv, idx = FlashmlaSparseTestKit.make_input(
        Flashmla_Sparse_Test_Param(8, 1024, 640, h_q=64)
    )
    args = (q, kv, idx, 0.5)
    flaggems_vllm.flash_mla_sparse_fwd(*args)
    if not any(op._LAUNCH_CACHE.values()):
        pytest.skip("Launcher ABI does not support replay")
    key, (fwd, combine) = next(iter(op._LAUNCH_CACHE.items()))
    calls = []

    def fail(*_):
        calls.append("combine")
        raise RuntimeError("combine failed")

    op._LAUNCH_CACHE[key] = (
        fwd._replace(launch=lambda *_: calls.append("forward")),
        combine._replace(launch=fail),
    )
    monkeypatch.setattr(op, "_replay", lambda *_: pytest.fail("unexpected retry"))
    with pytest.raises(RuntimeError, match="combine failed"):
        flaggems_vllm.flash_mla_sparse_fwd(*args)
    assert calls == ["forward", "combine"]


@pytest.mark.flash_mla_sparse_fwd
def test_flash_mla_sparse_tle_fallback(monkeypatch):
    if flaggems_vllm.vendor_name != "hygon":
        pytest.skip("Requires Hygon backend")
    from flaggems_vllm.runtime.backend._hygon.ops import flashmla_sparse

    monkeypatch.setattr(flashmla_sparse, "HAS_TLE", False)
    monkeypatch.setattr(flashmla_sparse, "_LAUNCH_CACHE", {})
    monkeypatch.setattr(
        sys.modules[__name__], "_flashmla_sparse_counter", _flashmla_sparse_counter
    )
    param = Flashmla_Sparse_Test_Param(
        256, 4096, 640, h_q=64, d_qk=512, have_attn_sink=True
    )
    q, kv, indices, attn_sink, topk_length = FlashmlaSparseTestKit.make_input_flashmla(
        param
    )
    _check_against_torch(q, kv, indices, attn_sink, topk_length)


@pytest.mark.flash_mla_sparse_fwd
def test_flash_mla_sparse_large_kv_offset(monkeypatch):
    if flaggems_vllm.vendor_name != "nvidia" or not torch.cuda.is_available():
        pytest.skip("Requires an NVIDIA CUDA device")
    device = torch.device(flaggems_vllm.device)
    if torch.cuda.get_device_capability(device)[0] < 8:
        pytest.skip("Requires native BF16 support")
    if torch.cuda.mem_get_info(device)[0] < 5 * 1024**3:
        pytest.skip("Requires 5 GiB of free device memory")

    monkeypatch.setenv("FLAGGEMS_FLASHMLA_SPARSE_TLE", "0")
    width = 576
    topk = 128
    high_row = torch.iinfo(torch.int32).max // width + 1
    kv = torch.empty((high_row + 1, 1, width), device=device, dtype=torch.bfloat16)
    q = torch.zeros((2, 64, width), device=device, dtype=torch.bfloat16)
    indices = torch.empty((2, 1, topk), device=device, dtype=torch.int32)

    # Only the selected rows need to be initialized. Repeated indices make
    # the output equal to the selected V row and give an analytical LSE.
    q[..., -1] = 1
    kv[0].fill_(-0.5)
    kv[0, 0, -1] = 1
    kv[high_row].fill_(0.25)
    kv[high_row, 0, -1] = 2
    indices[0].fill_(0)
    indices[1].fill_(high_row)

    def check(results, swapped=False):
        out, max_logits, lse = results
        values = (0.25, -0.5) if swapped else (-0.5, 0.25)
        maxima = (1.0, 0.5) if swapped else (0.5, 1.0)
        for row, (value, maximum) in enumerate(zip(values, maxima)):
            torch.testing.assert_close(out[row], torch.full_like(out[row], value))
            torch.testing.assert_close(
                max_logits[row], torch.full_like(max_logits[row], maximum)
            )
            torch.testing.assert_close(
                lse[row], torch.full_like(lse[row], maximum + math.log(topk))
            )

    op = flaggems_vllm.flash_mla_sparse_fwd
    check(op(q, kv, indices, 0.5))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = op(q, kv, indices, 0.5)
    for swapped in (False, True, False):
        indices[0].fill_(high_row if swapped else 0)
        indices[1].fill_(0 if swapped else high_row)
        for result in outputs:
            result.fill_(float("nan"))
        graph.replay()
        check(outputs, swapped)


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="requires MetaX C550")
@pytest.mark.parametrize("num_queries", [1, 128])
def test_flash_mla_sparse_fwd_metax_c550(num_queries):
    op = flaggems_vllm.flash_mla_sparse_fwd
    assert op.supports_metax_c550()
    device = flaggems_vllm.device
    generator = torch.Generator(device=device).manual_seed(42)
    q = torch.randn(
        (num_queries, 64, 576), dtype=torch.bfloat16, device=device, generator=generator
    )
    kv = torch.randn(
        (512, 1, 576), dtype=torch.bfloat16, device=device, generator=generator
    )
    indices = torch.full((num_queries, 1, 2048), -1, dtype=torch.int32, device=device)
    indices[..., :128] = torch.arange(128, device=device)
    lengths = torch.full((num_queries,), 65, dtype=torch.int32, device=device)
    if num_queries > 1:
        lengths[-1] = 0
    sinks = torch.linspace(-2, 2, 64, dtype=torch.float32, device=device)
    scale = 576**-0.5
    actual = op(q, kv, indices, scale, attn_sink=sinks, topk_length=lengths)
    expected = FlashmlaSparseTestKit.torch_flash_mla_sparse_fwd(
        num_queries, 512, 64, 1, 576, 2048, q, kv, indices, scale, 512, sinks, lengths
    )
    flaggems_vllm.testing.assert_close(
        actual[0], expected[0], torch.bfloat16, atol=1e-2
    )
    for result, reference in zip(actual[1:], expected[1:]):
        flaggems_vllm.testing.assert_close(result, reference, torch.float32, atol=1e-4)


@pytest.mark.flash_mla_sparse_fwd
def test_flash_mla_sparse_vendor_export_and_abi():
    from flaggems_vllm.ops import flashmla_sparse as generic

    op = flaggems_vllm.flash_mla_sparse_fwd
    assert inspect.signature(op) == inspect.signature(generic.flash_mla_sparse_fwd)
    if flaggems_vllm.vendor_name == "thead":
        from flaggems_vllm.runtime.backend._thead.ops import flashmla_sparse

        assert op is flashmla_sparse.flash_mla_sparse_fwd
        # no query tokens: empty outputs, no launch
        q = torch.empty((0, 64, 512), dtype=torch.bfloat16, device=flaggems_vllm.device)
        kv = torch.empty((16, 1, 512), dtype=torch.bfloat16, device=q.device)
        indices = torch.empty((0, 1, 128), dtype=torch.int32, device=q.device)
        out, max_logits, lse = op(q, kv, indices, 512**-0.5)
        assert out.shape == (0, 64, 512) and out.dtype == torch.bfloat16
        assert max_logits.shape == (0, 64) and lse.shape == (0, 64)
