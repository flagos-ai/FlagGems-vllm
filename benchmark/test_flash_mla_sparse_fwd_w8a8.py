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

import math
import os
import random
from functools import partial
from importlib.metadata import version
from pathlib import Path

import pytest
import torch
from packaging.version import Version

import flaggems_vllm
from tests.test_flash_mla_sparse_fwd_w8a8 import (
    ASCEND_INT8_SPARSE,
    HAS_FP8_MLA,
    HYGON_INT8_MLA,
    METAX_INT8_MLA,
    MTHREADS_FP8_MLA,
    PPU_SPARSE_SUPPORTED,
    _pack_sparse_int8_fixture,
    _pack_sparse_qkv,
    assert_mthreads_sparse_accuracy,
    assert_sparse_fixture_close,
    assert_sparse_int8_close,
    check_sparse_int8,
    dequantize_sparse_int8_fixture,
    dequantize_sparse_rows,
    flashmla_reference,
    make_mthreads_sparse_inputs,
    make_sparse_inputs,
    mthreads_sparse_reference,
    native_v4_inputs,
    pack_metax_fixture,
    prepare_flash_mla_sparse_fwd_w8a8,
    prepare_sparse_int8,
    quantize_sparse_fp8_fixture,
    sparse_int8_registered,
)
from tests.test_flash_mla_with_kvcache_w8a8 import quantize_ascend_dense_int8

from . import base


def prepare_mate_baseline(inputs, query, *, attn_sink=None, topk_length=None):
    """Prepare native MODEL1 D512 or V3.2 D576 MATE FP8 cache.

    Power-of-two fixture scales preserve the dequantized FP8 mathematical input
    in BF16 query and tail storage. MODEL1 pages place all 576-byte token
    payloads before the 8-byte exponent records. The seven 64-element groups
    use the original token scale. Packing and metadata are outside timing.
    """
    from mate.flashmla import flash_mla_with_kvcache, get_mla_metadata

    _, qrope, kv, krope, _, ks, indices = inputs
    batch, queries, heads, _ = query.shape
    pages = kv.shape[0]
    raw = kv.view(pages, 64, 1, 512)
    token_scale = ks.view(pages, 64, 1, 1)
    if qrope.shape[-1] == 0:
        packed = torch.empty((pages, 64, 1, 584), dtype=torch.uint8, device=kv.device)
        page = packed.view(pages, -1)
        payload = page[:, : 64 * 576].view(pages, 64, 1, 576)
        exponents = page[:, 64 * 576 :].view(pages, 64, 1, 8)
        for first in range(0, pages, 256):
            last = min(first + 256, pages)
            values = raw[first:last]
            scales = token_scale[first:last]
            payload[first:last, ..., :448].copy_(values[..., :448].view(torch.uint8))
            payload[first:last, ..., 448:].copy_(
                (values[..., 448:].float() * scales)
                .to(torch.bfloat16)
                .view(torch.uint8)
            )
            exponent = ((scales.view(torch.int32) >> 23) & 255).to(torch.uint8)
            exponents[first:last, ..., :7].copy_(
                exponent.expand(last - first, 64, 1, 7)
            )
            exponents[first:last, ..., 7:].zero_()
    else:
        rope = krope.view(pages, 64, 1, 64)
        packed = torch.empty((pages, 64, 1, 656), dtype=torch.uint8, device=kv.device)
        for first in range(0, pages, 256):
            last = min(first + 256, pages)
            scales = token_scale[first:last]
            packed[first:last, ..., :512].copy_(raw[first:last].view(torch.uint8))
            packed[first:last, ..., 512:528].copy_(
                scales.expand(last - first, 64, 1, 4).contiguous().view(torch.uint8)
            )
            packed[first:last, ..., 528:].copy_(
                (rope[first:last].float() * scales).to(torch.bfloat16).view(torch.uint8)
            )
    scale = (512 + qrope.shape[-1]) ** -0.5
    # muDNN FillOp fails for some real batch sizes. Prepare the equivalent
    # explicit lengths by host-to-device copy before either path is timed.
    if topk_length is None:
        topk_length = torch.full(
            (batch,), indices.shape[-1], dtype=torch.int32, device="cpu"
        ).to(query.device)
    legacy_mate = Version(version("mate")) < Version("0.2.7")
    if legacy_mate and qrope.shape[-1] == 0:
        extra_topk_length = torch.zeros((batch,), dtype=torch.int32, device="cpu").to(
            query.device
        )
        extra_cache, extra_indices = packed, indices[..., :0]
    else:
        extra_topk_length = None
        extra_cache, extra_indices = None, None
    plans = []
    # MATE 0.2.4 needs bounded native calls for large batches.
    batch_step = 8192 if legacy_mate else max(1, batch)
    for first in range(0, batch, batch_step):
        last = min(first + batch_step, batch)
        metadata, splits = get_mla_metadata(
            None,
            queries * heads,
            1,
            num_heads_q=heads,
            is_fp8_kvcache=True,
            topk=indices.shape[-1],
            q=query[first:last],
            bs=last - first,
            topk_length=topk_length[first:last],
            extra_topk_length=(
                None if extra_topk_length is None else extra_topk_length[first:last]
            ),
        )
        plans.append((first, last, metadata, splits))
    if len(plans) == 1:
        output, lse = None, None
    else:
        output = torch.empty(
            (batch, queries, heads, 512), dtype=query.dtype, device=query.device
        )
        lse = torch.empty(
            (batch, heads, queries), dtype=torch.float32, device=query.device
        )

    def run():
        for first, last, metadata, splits in plans:
            values, logsum = flash_mla_with_kvcache(
                query[first:last],
                packed,
                None,
                None,
                512,
                metadata,
                splits,
                softmax_scale=scale,
                attn_sink=attn_sink,
                is_fp8_kvcache=True,
                indices=indices[first:last],
                topk_length=topk_length[first:last],
                extra_topk_length=(
                    None if extra_topk_length is None else extra_topk_length[first:last]
                ),
                extra_k_cache=extra_cache,
                extra_indices_in_kvcache=(
                    None if extra_indices is None else extra_indices[first:last]
                ),
            )
            if len(plans) == 1:
                return values, logsum
            output[first:last].copy_(values)
            lse[first:last].copy_(logsum)
        return output, lse

    return run


def prepare_ppu_sparse_baseline(native_q, native_k, ids, scale, dv, sink, lengths):
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from vllm.v1.attention.ops.flashmla import (
        flash_mla_sparse_fwd,
        flash_mla_with_kvcache,
        get_mla_metadata,
    )

    dim = native_q.shape[-1]
    if native_q.shape[0] <= 1028:
        native = partial(
            flash_mla_with_kvcache,
            native_q,
            native_k,
            None,
            None,
            dv,
            *get_mla_metadata(),
            indices=ids,
            softmax_scale=scale,
            attn_sink=sink,
            topk_length=lengths,
        )
        ref, ref_lse = native()
    else:
        native = partial(
            flash_mla_sparse_fwd,
            native_q[:, 0],
            native_k.view(-1, 1, dim),
            ids,
            scale,
            dv,
            sink,
            lengths,
        )
        ref, _, ref_lse = native()
        ref, ref_lse = ref[:, None], ref_lse[:, :, None]
    return native, (ref, ref_lse)


class FlashmlaSparseBenchmark(base.Benchmark):
    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))

    def __init__(self):
        if sparse_int8_registered:
            from flash_mla import flash_mla_sparse_fwd

            native = flash_mla_sparse_fwd
        elif MTHREADS_FP8_MLA:
            native = prepare_mate_baseline
        elif PPU_SPARSE_SUPPORTED:
            native = prepare_ppu_sparse_baseline
        elif flaggems_vllm.vendor_name == "enflame":
            # enflame has no independent sparse FP8 MLA baseline; record latency only.
            native = None
        else:
            native = flashmla_reference().flash_mla_sparse_fwd
        super().__init__(
            "flash_mla_sparse_fwd_w8a8",
            native,
            [torch.bfloat16],
        )
        self.set_gems(
            prepare_flash_mla_sparse_fwd_w8a8
            if MTHREADS_FP8_MLA
            else flaggems_vllm.flash_mla_sparse_fwd_w8a8
        )

    def get_input_iter(self, dtype):
        if MTHREADS_FP8_MLA:
            yield from self._get_mthreads_inputs(dtype)
            return
        if PPU_SPARSE_SUPPORTED:
            yield from self._get_ppu_inputs(dtype)
            return
        for shape in self.shapes:
            native_v4 = shape[-1] == "v4"
            parameters = shape[:-1] if native_v4 else shape
            if len(parameters) not in (7, 10):
                raise ValueError(
                    "Sparse MLA shapes need SQ,HQ,DQK,SKV,HKV,TOPK,DV, "
                    "optionally followed by sink,topk_length,seed"
                )
            inputs = make_sparse_inputs(
                parameters,
                dtype=dtype,
                sm_scale=(
                    576**-0.5 if METAX_INT8_MLA and parameters[2] == 576 else None
                ),
            )
            if HYGON_INT8_MLA:
                # Power-of-two scales keep dequantized INT8 values exact in
                # the BF16 baseline. Accuracy tests still cover arbitrary scales.
                packed = _pack_sparse_int8_fixture(*inputs, power_of_two=True)
                q, kv, indices, *options = dequantize_sparse_int8_fixture(
                    packed, inputs[1].shape[0], dtype
                )
                # Validate on a separate clone because native flash_mla_sparse_fwd
                # can sort indices in-place on Hygon.
                validation_inputs = (q, kv, indices.clone(), *options)
                inputs = (q, kv, indices.clone(), *options)
                reference, _, reference_lse = self.torch_op(*validation_inputs)
                output, lse = self.gems_op(*packed)
                assert_sparse_int8_close(
                    output[:, 0], lse[:, :, 0], reference, reference_lse
                )
                yield inputs, packed, shape
                continue
            if METAX_INT8_MLA:
                packed, query, cache = pack_metax_fixture(*inputs)
                native, handle = self.prepare_metax_inputs(packed, query, cache)
                yield native, handle, shape
                continue
            if flaggems_vllm.vendor_name == "enflame":
                packed = quantize_sparse_fp8_fixture(*inputs)
                expected, expected_lse = mthreads_sparse_reference(
                    packed[:7],
                    softmax_scale=packed[7],
                    attn_sink=packed[8],
                    topk_length=packed[9],
                )
                output, lse = self.gems_op(*packed)
                assert_sparse_fixture_close(
                    output[:, 0],
                    lse[:, :, 0],
                    expected[:, 0],
                    expected_lse[:, :, 0],
                )
                yield inputs, packed, shape
                continue
            if native_v4:
                inputs, packed = native_v4_inputs(inputs)
            else:
                packed = quantize_sparse_fp8_fixture(*inputs)
            reference, _, reference_lse = self.torch_op(*inputs)
            output, lse = self.gems_op(*packed)
            channels = (slice(None), slice(448, None)) if native_v4 else (slice(None),)
            for columns in channels:
                assert_sparse_fixture_close(
                    output[:, 0, :, columns],
                    lse[:, :, 0],
                    reference[..., columns],
                    reference_lse,
                )
            yield inputs, packed, shape

    def set_shapes(self, shape_file_path):
        if MTHREADS_FP8_MLA and Path(shape_file_path).resolve() == Path(
            self.DEFAULT_SHAPE_FILES
        ):
            shape_file_path = (
                Path(__file__).resolve().parents[1]
                / "src/flaggems_vllm/runtime/backend/_mthreads/core_shapes.yaml"
            )
        super().set_shapes(shape_file_path)
        if flaggems_vllm.vendor_name == "nvidia" and Path(
            shape_file_path
        ).resolve() == Path(self.DEFAULT_SHAPE_FILES):
            self.shapes = [
                (*shape, "v4") if shape[2] == 512 and shape[-1] != "v4" else shape
                for shape in self.shapes
            ]

    def _get_mthreads_inputs(self, dtype):
        for shape in self.shapes:
            if len(shape) not in (7, 10):
                raise ValueError(
                    "MThreads sparse FP8 MLA requires 7 or 10 shape fields"
                )
            batch, heads, dims, tokens, h_kv, topk, value_dim = shape[:7]
            if h_kv != 1 or value_dim != 512:
                raise ValueError(
                    "MThreads sparse FP8 MLA requires one KV head and DV=512"
                )
            if dims not in (512, 576):
                raise ValueError("MThreads sparse FP8 MLA requires DQK=512 or 576")
            seed = shape[9] if len(shape) == 10 else 42
            packed, query = make_mthreads_sparse_inputs(
                batch, heads, topk, tokens, dtype, dims - 512, seed
            )
            sink, length = shape[7:9] if len(shape) == 10 else (False, False)
            attn_sink = (
                torch.randn(heads, device=query.device, dtype=torch.float32)
                if sink
                else None
            )
            topk_length = (
                torch.randint(
                    0, topk + 1, (batch,), device=query.device, dtype=torch.int32
                )
                if length
                else None
            )
            kwargs = dict(attn_sink=attn_sink, topk_length=topk_length)
            expected = mthreads_sparse_reference(packed, **kwargs)
            gems, actual = self.gems_op(*packed, **kwargs)
            assert_mthreads_sparse_accuracy(actual, expected)
            native = self.torch_op(packed, query, **kwargs)
            native_result = native()
            try:
                assert_mthreads_sparse_accuracy(native_result, expected)
            except AssertionError as error:
                raise AssertionError(
                    f"[BASELINE_FAIL] MATE sparse FlashMLA vs reference: {error}"
                ) from error
            del native_result
            del expected
            yield native, gems, shape

    def _get_ppu_inputs(self, dtype):
        for shape in self.shapes:
            if len(shape) not in (7, 10):
                raise ValueError(
                    "Sparse MLA shapes need SQ,HQ,DQK,SKV,HKV,TOPK,DV, "
                    "optionally followed by sink,topk_length,seed"
                )
            query, cache, ids, _, dv, sink, lengths = make_sparse_inputs(
                shape, dtype=dtype
            )
            dim = query.shape[-1]
            scale = 0.5 if dim == 512 else dim**-0.5
            cache_tokens = cache.shape[0]
            q, qr, kv, kr, qs, ks = _pack_sparse_qkv(
                query, cache[:, 0], power_of_two=True, int8=True
            )
            del query, cache
            packed = (q, qr, kv, kr, qs, ks, ids, scale, sink, lengths)
            native_q = dequantize_sparse_rows(q, qr, qs).to(dtype)
            native_k = dequantize_sparse_rows(kv, kr, ks).to(dtype).unsqueeze(2)
            expected = mthreads_sparse_reference(
                packed[:7],
                softmax_scale=scale,
                attn_sink=sink,
                topk_length=lengths,
            )
            gems = partial(self.gems_op, *packed, cache_tokens=cache_tokens)
            assert_mthreads_sparse_accuracy(gems(), expected, output_atol=2e-3)
            native, ref = self.torch_op(
                native_q, native_k, ids, scale, dv, sink, lengths
            )
            assert_mthreads_sparse_accuracy(ref, expected, output_atol=2e-3)
            del expected
            yield native, gems, shape

    def prepare_metax_inputs(self, packed, query, cache):
        import flash_mla

        scale, sink, lengths = packed[7:]
        handle, actual = prepare_sparse_int8(
            *packed[:7], softmax_scale=scale, attn_sink=sink, topk_length=lengths
        )
        indices = packed[6].clone()
        valid = torch.zeros_like(indices[..., :1], dtype=torch.bool)
        if query.shape[0] <= 1028 and sink is None and lengths is None:
            # The vendor paged scheduler exceeds C550 shared memory at larger SQ.
            metadata, splits = flash_mla.get_mla_metadata()
            native = partial(
                flash_mla.flash_mla_with_kvcache,
                query[:, None],
                cache.view(-1, 64, 1, cache.shape[-1]),
                None,
                None,
                512,
                metadata,
                splits,
                softmax_scale=scale,
                indices=indices,
                indices_all_valid_per_q=valid,
            )
            expected = native()
        else:
            native = partial(
                self.torch_op,
                query,
                cache,
                indices,
                scale,
                512,
                indices_all_valid_per_q=valid[:, 0],
                attn_sink=sink,
                topk_length=lengths,
            )
            output, _, lse = native()
            expected = output[:, None], lse[:, :, None]
        check_sparse_int8(packed, actual, expected)
        mutated = not torch.equal(indices, packed[6])
        if mutated:
            # The paged reference may rewrite invalid indices in place.
            indices.copy_(packed[6])

            def native_with_reset():
                indices.copy_(packed[6])
                return native()

            return native_with_reset, handle
        return native, handle

    def unpack_to_args_kwargs(self, input_tuple):
        return [input_tuple], {}

    def record_shapes(self, input_tuple):
        return input_tuple[2]

    def get_latency(self, op, *args, **kwargs):
        original, packed, _ = args[0]
        selected = packed if op is self.gems_op else original
        if MTHREADS_FP8_MLA or METAX_INT8_MLA or PPU_SPARSE_SUPPORTED:
            return super().get_latency(selected)
        return super().get_latency(op, *selected)


def _make_coprime_indices(
    s_q: int, s_kv: int, topk: int, seed: int, device: torch.device
) -> torch.Tensor:
    rng = random.Random(seed)
    offsets = [rng.randrange(s_kv) for _ in range(s_q)]
    steps = []
    for _ in range(s_q):
        step = rng.randrange(1, s_kv) if s_kv > 1 else 1
        while math.gcd(step, s_kv) != 1:
            step = step + 1 if step + 1 < s_kv else 1
        steps.append(step)

    valid_k = min(s_kv, topk)
    indices = torch.full((s_q, 1, topk), -1, dtype=torch.int32, device=device)
    positions = torch.arange(valid_k, dtype=torch.int64, device=device)
    off_t = torch.tensor(offsets, dtype=torch.int64, device=device)
    step_t = torch.tensor(steps, dtype=torch.int64, device=device)
    # Chunk along s_q to avoid materializing large int64 temporaries.
    for start in range(0, s_q, 1024):
        end = min(start + 1024, s_q)
        vals = (
            off_t[start:end, None] + step_t[start:end, None] * positions[None, :]
        ) % s_kv
        indices[start:end, 0, :valid_k] = vals.to(torch.int32)
    return indices


def _ascend_sparse_inputs(shape, dtype):
    if len(shape) not in (7, 10):
        raise ValueError(f"Expected 7 or 10 fields for sparse MLA, got {shape}")
    s_q, h_q, d_qk, s_kv, h_kv, topk, d_v = shape[:7]
    sink, length, seed = shape[7:] if len(shape) == 10 else (False, False, 0)
    if sink or length:
        raise ValueError(
            "The Ascend BF16 baseline cannot match attn_sink or topk_length "
            f"for shape {shape}"
        )
    if h_kv != 1 or d_v != 512 or d_qk not in (512, 576):
        raise ValueError(f"Unsupported Ascend sparse MLA shape: {shape}")
    rope_dim = d_qk - 512
    device = flaggems_vllm.device
    torch.manual_seed(seed)
    pages = math.ceil(s_kv / 64)
    scale = 0.5

    q_raw = (torch.randn((s_q, 1, h_q, d_qk), dtype=dtype, device=device) / 10).clamp_(
        -10, 10
    )
    q_nope, q_rope, q_scale = quantize_ascend_dense_int8(q_raw, power_of_two=True)

    k_nope = torch.empty((pages, 64, 512), dtype=torch.int8, device=device)
    k_rope = torch.empty((pages, 64, rope_dim), dtype=dtype, device=device)
    k_scale = torch.empty((pages, 64, 1), dtype=torch.float32, device=device)
    native_k = torch.empty((pages, 64, 1, 512), dtype=dtype, device=device)
    # CANN npu_sparse_flash_attention (attention_mode=2) requires non-null dim-64 RoPE.
    native_kr = torch.zeros((pages, 64, 1, 64), dtype=dtype, device=device)
    for start in range(0, pages, 256):
        end = min(start + 256, pages)
        chunk = (
            torch.randn((end - start, 64, d_qk), dtype=dtype, device=device) / 10
        ).clamp_(-10, 10)
        kc, rc, sc = quantize_ascend_dense_int8(chunk, power_of_two=True)
        k_nope[start:end] = kc
        k_scale[start:end] = sc
        native_k[start:end, :, 0] = (kc.float() * sc).to(dtype)
        if rope_dim:
            k_rope[start:end] = rc
            native_kr[start:end, :, 0] = (rc.float() * sc).to(dtype)

    indices = _make_coprime_indices(s_q, s_kv, topk, seed, device)
    q_bf = (q_nope[:, 0].float() * q_scale[:, 0]).to(dtype).contiguous()
    if rope_dim:
        qr_bf = (q_rope[:, 0].float() * q_scale[:, 0]).to(dtype).contiguous()
    else:
        qr_bf = torch.zeros((s_q, h_q, 64), dtype=dtype, device=device)
    block_table = torch.arange(pages, dtype=torch.int32, device=device).view(1, pages)
    seq_q = torch.tensor([s_q], dtype=torch.int32, device=device)
    seq_kv = torch.tensor([s_kv], dtype=torch.int32, device=device)

    gems_args = (
        q_nope,
        q_rope,
        k_nope,
        k_rope,
        q_scale,
        k_scale,
        indices,
        scale,
    )
    native_args = (q_bf, native_k, native_k, indices, scale)
    native_kwargs = dict(
        block_table=block_table,
        actual_seq_lengths_query=seq_q,
        actual_seq_lengths_kv=seq_kv,
        query_rope=qr_bf,
        key_rope=native_kr,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=0,
        attention_mode=2,
        return_softmax_lse=False,
    )
    return gems_args, native_args, native_kwargs


def _ascend_sparse_fp32_reference(gems_args):
    """Memory-bounded independent FP32 reference for Ascend sparse W8A8 MLA."""
    q, qr, k, kr, qs, ks, idx, scale = gems_args
    has_rope = qr.shape[-1] > 0
    if has_rope:
        nq = torch.cat((q[:, 0].float(), qr[:, 0].float()), dim=-1) * qs[:, 0]
    else:
        nq = q[:, 0].float() * qs[:, 0]
    n, h, c = nq.shape
    top = idx.shape[-1]
    step = max(1, 196608 // top)
    out = torch.empty((n, 1, h, 512), device=q.device, dtype=torch.float32)
    lse = torch.empty((n, h, 1), device=q.device, dtype=torch.float32)
    k_flat = k.view(-1, 512)
    ks_flat = ks.view(-1, 1)
    kr_flat = kr.view(-1, qr.shape[-1]) if has_rope else None
    for start in range(0, n, step):
        part = slice(start, start + step)
        rows = min(step, n - start)
        positions = idx[part].reshape(-1).long()
        valid = (positions >= 0) & (positions < k_flat.shape[0])
        safe_pos = positions.clamp(0, k_flat.shape[0] - 1)
        k_sel = k_flat.index_select(0, safe_pos).view(rows, top, 512).float()
        ks_sel = ks_flat.index_select(0, safe_pos).view(rows, top, 1).float()
        kv_nope = k_sel * ks_sel
        if has_rope:
            kr_sel = (
                kr_flat.index_select(0, safe_pos).view(rows, top, qr.shape[-1]).float()
            )
            key = torch.cat((kv_nope, kr_sel * ks_sel), dim=-1)
        else:
            key = kv_nope
        logits = torch.bmm(nq[part], key.transpose(1, 2)) * scale
        valid_mask = valid.view(rows, 1, top)
        logits.masked_fill_(~valid_mask, -float("inf"))
        row_lse = logits.logsumexp(-1)
        all_masked = ~valid_mask.any(dim=-1)
        probs = logits.softmax(-1).masked_fill(all_masked.unsqueeze(-1), 0.0)
        out[part, 0] = torch.bmm(probs, kv_nope)
        lse[part, :, 0] = row_lse.masked_fill(all_masked, float("inf"))
        del k_sel, ks_sel, kv_nope, key, logits, probs
    return out, lse


class AscendSparseMLABenchmark(base.Benchmark):
    def __init__(self):
        import torch_npu

        super().__init__(
            "flash_mla_sparse_fwd_w8a8",
            torch_npu.npu_sparse_flash_attention,
            [torch.bfloat16],
        )
        self.set_gems(flaggems_vllm.flash_mla_sparse_fwd_w8a8)
        self.native_args: tuple[torch.Tensor | float, ...] = ()
        self.native_kwargs: dict[str, torch.Tensor | int | str | bool] = {}

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            self.native_args = ()
            self.native_kwargs = {}
            gems_args, self.native_args, self.native_kwargs = _ascend_sparse_inputs(
                shape, dtype
            )
            ref_out, ref_lse = _ascend_sparse_fp32_reference(gems_args)
            cand_out, cand_lse = self.gems_op(*gems_args)
            assert cand_out.dtype == torch.bfloat16
            assert cand_lse.dtype == torch.float32
            torch.testing.assert_close(cand_out.float(), ref_out, atol=0.15, rtol=0.01)
            torch.testing.assert_close(cand_lse, ref_lse, atol=2e-4, rtol=0.0)
            native_res = self.torch_op(*self.native_args, **self.native_kwargs)
            base_out = native_res[0] if isinstance(native_res, tuple) else native_res
            assert base_out.dtype == torch.bfloat16
            try:
                torch.testing.assert_close(
                    base_out[:, None].float(), ref_out, atol=0.15, rtol=0.01
                )
            except AssertionError as error:
                raise AssertionError(
                    f"[BASELINE_FAIL] Ascend sparse MLA baseline vs FP32 ref: {error}"
                ) from error
            del ref_out, ref_lse, cand_out, cand_lse, native_res, base_out
            yield gems_args, shape

    def unpack_to_args_kwargs(self, input_tuple):
        return [input_tuple], {}

    def record_shapes(self, input_tuple):
        return input_tuple[1]

    def get_latency(self, op, *args, **kwargs):
        gems_args, _ = args[0]
        if op is self.torch_op:
            return super().get_latency(op, *self.native_args, **self.native_kwargs)
        return super().get_latency(op, *gems_args)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not (
        HAS_FP8_MLA
        or sparse_int8_registered
        or ASCEND_INT8_SPARSE
        or PPU_SPARSE_SUPPORTED
    )
    and flaggems_vllm.vendor_name != "enflame",
    reason="Sparse W8A8 MLA backend is unavailable",
)
def test_flash_mla_sparse_fwd_w8a8(request, monkeypatch):
    if request.config.getoption("--parallel") > 0:
        pytest.skip("Use test_blas_perf_parallel.py for --parallel")
    if ASCEND_INT8_SPARSE:
        # Strip vLLM-Ascend custom OPP entries that can redirect torch_npu's
        # native SparseFlashAttention to an incompatible kernel; monkeypatch
        # restores the environment on exit so later tests stay unaffected.
        opp_path = os.environ.get("ASCEND_CUSTOM_OPP_PATH")
        if opp_path is not None:
            filtered = [
                entry
                for entry in opp_path.split(":")
                if entry and "vllm_ascend" not in entry and "vllm-ascend" not in entry
            ]
            if filtered:
                monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", ":".join(filtered))
            else:
                monkeypatch.delenv("ASCEND_CUSTOM_OPP_PATH", raising=False)
        AscendSparseMLABenchmark().run()
    else:
        FlashmlaSparseBenchmark().run()
