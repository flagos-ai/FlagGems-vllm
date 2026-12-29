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
import os
import random
from functools import partial
from typing import Optional

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.ops.flash_mla_with_kvcache import (
    get_mla_metadata as triton_get_mla_metadata,
)

from . import base, consts
from .conftest import Config

# Match the functional tests and the public backend dispatch.
triton_flash_mla = flaggems_vllm.flash_mla_with_kvcache

FP8_MAX = 448.0


def _to_fp8_u8(tensor: torch.Tensor) -> torch.Tensor:
    """Convert float tensor to float8_e4m3fn bytes (via CPU on Ascend NPU)."""
    if tensor.device.type == "npu":
        return tensor.cpu().to(torch.float8_e4m3fn).view(torch.uint8).to(tensor.device)
    return tensor.to(torch.float8_e4m3fn).view(torch.uint8)


def _ascend_native_get_mla_metadata(*args, **kwargs):
    return None, None


def _ascend_native_flash_mla(*args, **kwargs):
    raise NotImplementedError("Use _prepare_native() for Ascend native FlashMLA.")


def _native_api():
    if flaggems_vllm.vendor_name == "ascend":
        import torch_npu

        try:
            _ = torch_npu.npu_sparse_flash_attention
            _ = torch_npu.npu_fused_infer_attention_score_v2
        except AttributeError as exc:
            raise ImportError("torch_npu native MLA ops are unavailable") from exc
        return _ascend_native_flash_mla, _ascend_native_get_mla_metadata
    elif flaggems_vllm.vendor_name == "mthreads":
        from mate.flashmla import flash_mla_with_kvcache, get_mla_metadata
    elif flaggems_vllm.vendor_name in ("metax", "hygon"):
        from flash_mla import flash_mla_with_kvcache, get_mla_metadata
    elif flaggems_vllm.vendor_name == "thead":
        from vllm.plugins import load_general_plugins

        # Bind the PPU native provider before importing the vLLM wrapper.
        load_general_plugins()
        from vllm.v1.attention.ops.flashmla import (
            flash_mla_with_kvcache,
            get_mla_metadata,
        )
    else:
        from vllm.v1.attention.ops.flashmla import (
            flash_mla_with_kvcache,
            get_mla_metadata,
        )
    return flash_mla_with_kvcache, get_mla_metadata


try:
    HAS_CUDA_FLASHMLA = all(callable(fn) for fn in _native_api())
except ImportError:
    HAS_CUDA_FLASHMLA = False


def _native_available(mode):
    if not HAS_CUDA_FLASHMLA:
        return False
    if flaggems_vllm.vendor_name in ("ascend", "hygon", "metax", "mthreads"):
        return True
    # Some vLLM wheels expose stubs when the extension is missing.
    from vllm.v1.attention.ops import flashmla

    check = getattr(flashmla, f"is_flashmla_{mode}_supported", None)
    if check is None:
        return True
    result = check()
    return result[0] if isinstance(result, tuple) else result


def _decode_fp8_cache(cache, dim):
    """Build the equivalent BF16 input for native implementations that require it."""
    orig_device = cache.device
    pages, tokens = cache.shape[:2]
    work = cache.contiguous().view(torch.uint8)
    if orig_device.type == "npu":
        work = work.cpu()
    if dim == 512:
        paged = work.reshape(pages, -1)
        data = paged[:, : tokens * 576].reshape(pages, tokens, 576)
        exponents = paged[:, tokens * 576 :].reshape(pages, tokens, 8)[..., :7]
        scales = torch.exp2(exponents.float() - 127)
        nope_dim, group, rope_offset = 448, 64, 448
    else:
        data = work[:, :, 0, :]
        scales = data[..., 512:528].contiguous().view(torch.float32)
        nope_dim, group, rope_offset = 512, 128, 528
    nope = data[..., :nope_dim].contiguous().view(torch.float8_e4m3fn)
    nope = (nope.float().reshape(pages, tokens, -1, group) * scales[..., None]).flatten(
        -2
    )
    rope = data[..., rope_offset : rope_offset + 128].contiguous().view(torch.bfloat16)
    decoded = torch.cat((nope.to(torch.bfloat16), rope), dim=-1).unsqueeze(2)
    if orig_device.type == "npu":
        decoded = decoded.to(orig_device)
    return decoded


def _prepare_ascend_native(q, cache, block_table, lengths, head_dim_v, **kwargs):
    """Prepare native CANN BF16 sparse/dense MLA baseline outside timing."""
    import torch_npu

    batch, seq_q, h_q, d_qk = q.shape
    scale = float(kwargs.get("softmax_scale") or (d_qk**-0.5))
    indices = kwargs.get("indices")
    out_buf = kwargs.get("out")

    if indices is not None:
        if kwargs.get("is_fp8_kvcache"):
            cache_bf16 = _decode_fp8_cache(cache, d_qk)
        else:
            cache_bf16 = cache
        k_flat = cache_bf16.reshape(-1, 1, d_qk)
        if d_qk == 576:
            k_nope = k_flat[..., :512].contiguous()
            k_rope = k_flat[..., 512:].contiguous()
            q_flat = q.reshape(-1, h_q, 576)
            q_nope = q_flat[..., :512].contiguous()
            q_rope = q_flat[..., 512:].contiguous()
        else:
            k_nope = k_flat.contiguous()
            k_rope = torch.zeros(
                (k_flat.shape[0], 1, 64), dtype=q.dtype, device=q.device
            )
            q_nope = q.reshape(-1, h_q, 512).contiguous()
            q_rope = torch.zeros(
                (q_nope.shape[0], h_q, 64), dtype=q.dtype, device=q.device
            )

        idx = indices.reshape(batch * seq_q, 1, -1).contiguous()
        topk_length = kwargs.get("topk_length")
        if topk_length is not None:
            pos = torch.arange(idx.shape[-1], device=q.device, dtype=torch.int32)
            valid = (
                pos[None, None, :] < topk_length.repeat_interleave(seq_q)[:, None, None]
            )
            idx = torch.where(valid, idx, torch.full_like(idx, -1))
        extra_cache = kwargs.get("extra_k_cache")
        if extra_cache is not None:
            extra_bf16 = _decode_fp8_cache(extra_cache, d_qk).reshape(-1, 1, d_qk)
            base_tokens = k_nope.shape[0]
            k_nope = torch.cat((k_nope, extra_bf16), dim=0).contiguous()
            k_rope = torch.zeros(
                (k_nope.shape[0], 1, 64), dtype=q.dtype, device=q.device
            )
            extra_idx = (
                kwargs["extra_indices_in_kvcache"]
                .reshape(batch * seq_q, 1, -1)
                .contiguous()
            )
            extra_len = kwargs.get("extra_topk_length")
            if extra_len is not None:
                epos = torch.arange(
                    extra_idx.shape[-1], device=q.device, dtype=torch.int32
                )
                evalid = (
                    epos[None, None, :]
                    < extra_len.repeat_interleave(seq_q)[:, None, None]
                )
                extra_idx = torch.where(
                    evalid, extra_idx, torch.full_like(extra_idx, -1)
                )
            extra_idx = torch.where(extra_idx >= 0, extra_idx + base_tokens, extra_idx)
            idx = torch.cat((idx, extra_idx), dim=-1).contiguous()

        sq = torch.tensor([batch * seq_q], dtype=torch.int32, device=q.device)
        skv = torch.tensor([k_nope.shape[0]], dtype=torch.int32, device=q.device)
        attn_sink = kwargs.get("attn_sink")

        def _run_sparse():
            res_out, s_max, s_sum = torch_npu.npu_sparse_flash_attention(
                q_nope,
                k_nope,
                k_nope,
                idx,
                scale,
                actual_seq_lengths_query=sq,
                actual_seq_lengths_kv=skv,
                query_rope=q_rope,
                key_rope=k_rope,
                sparse_block_size=1,
                layout_query="TND",
                layout_kv="TND",
                sparse_mode=0,
                attention_mode=2,
                return_softmax_lse=True,
            )
            lse = s_max[0] + s_sum[0].log()
            if attn_sink is not None:
                factor = torch.where(
                    torch.isposinf(attn_sink),
                    torch.zeros_like(lse),
                    torch.reciprocal(
                        1.0 + torch.exp(torch.clamp(attn_sink - lse, max=88.0))
                    ),
                )
                res_out = (res_out.float() * factor.unsqueeze(-1)).to(res_out.dtype)
            res_out = res_out.view(batch, seq_q, h_q, head_dim_v)
            if out_buf is not None:
                out_buf.copy_(res_out)
                res_out = out_buf
            res_lse = lse.view(batch, seq_q, h_q).transpose(1, 2).contiguous()
            return res_out, res_lse

        return _run_sparse

    k_nope = cache[..., :head_dim_v].transpose(1, 2).contiguous()
    k_rope = cache[..., head_dim_v:].transpose(1, 2).contiguous()
    q_nope = q[..., :head_dim_v].transpose(1, 2).contiguous()
    q_rope = q[..., head_dim_v:].transpose(1, 2).contiguous()
    kv_lens = lengths.tolist()
    bt = block_table.contiguous()
    block_size = cache.shape[1]

    def _run_dense():
        res_out, res_lse = torch_npu.npu_fused_infer_attention_score_v2(
            q_nope,
            k_nope,
            k_nope,
            query_rope=q_rope,
            key_rope=k_rope,
            actual_seq_kvlen=kv_lens,
            block_table=bt,
            block_size=block_size,
            num_query_heads=h_q,
            num_key_value_heads=1,
            softmax_scale=scale,
            input_layout="BNSD_NBSD",
            return_softmax_lse=True,
        )
        res_out = res_out.permute(1, 2, 0, 3).contiguous()
        if out_buf is not None:
            out_buf.copy_(res_out)
            res_out = out_buf
        return res_out, res_lse.squeeze(-1).contiguous()

    return _run_dense


def _prepare_native(q, cache, block_table, lengths, head_dim_v, **kwargs):
    """Return the native call with equivalent inputs and metadata ready for timing."""
    vendor = flaggems_vllm.vendor_name
    if vendor == "ascend":
        return _prepare_ascend_native(
            q, cache, block_table, lengths, head_dim_v, **kwargs
        )
    native, metadata = _native_api()
    indices = kwargs.get("indices")
    if vendor == "metax" and indices is not None and kwargs.get("is_fp8_kvcache"):
        # C550 native sparse decode accepts a BF16 cache. Convert before timing.
        cache = _decode_fp8_cache(cache, q.shape[-1])
        if kwargs.get("extra_k_cache") is not None:
            kwargs["extra_k_cache"] = _decode_fp8_cache(
                kwargs["extra_k_cache"], q.shape[-1]
            )
        kwargs["is_fp8_kvcache"] = False
    if vendor == "mthreads":
        if indices is None:
            meta, splits = metadata(lengths, q.shape[1] * q.shape[2], cache.shape[2])
        else:
            extra = kwargs.get("extra_indices_in_kvcache")
            meta, splits = metadata(
                None,
                q.shape[1] * q.shape[2] // cache.shape[2],
                cache.shape[2],
                num_heads_q=q.shape[2],
                is_fp8_kvcache=True,
                topk=indices.shape[-1],
                extra_topk=extra.shape[-1] if extra is not None else None,
                q=q,
                bs=q.shape[0],
                topk_length=kwargs.get("topk_length"),
                extra_topk_length=kwargs.get("extra_topk_length"),
            )
        kwargs.pop("out", None)
    else:
        meta, splits = metadata()
        if vendor == "hygon":
            kwargs.pop("out", None)
    return partial(
        native, q, cache, block_table, lengths, head_dim_v, meta, splits, **kwargs
    )


@dataclasses.dataclass
class TestParam:
    __test__ = False

    batch: int
    topk: int = 0
    seqlen: int = 0
    h_q: int = 128
    h_kv: int = 1
    d_qk: int = 576
    d_v: int = 512
    page_block_size: int = 64
    num_pages: Optional[int] = None
    page_stride: Optional[int] = None
    is_fp8: bool = True
    have_attn_sink: bool = False
    have_topk_length: bool = False
    extra_topk: int = 0
    extra_page_block_size: int = 64
    extra_num_pages: Optional[int] = None
    extra_page_stride: Optional[int] = None
    use_out: bool = False
    causal: bool = True
    dtype: torch.dtype = torch.bfloat16
    device: torch.device = flaggems_vllm.device
    prefill_short_lengths: bool = False


_counter = 0


def _init_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def generate_v32_fp8_kv_cache(
    num_pages, page_block_size, h_kv=1, d_nope=512, d_rope=64, device="cuda"
):
    """Generate V32 FP8 KV cache data (656 bytes per token)."""
    total_tokens = num_pages * page_block_size

    nope_data = (
        torch.randn(total_tokens, h_kv, d_nope, dtype=torch.bfloat16, device=device)
        * 0.1
    )
    nope_flat = nope_data.reshape(-1, d_nope)
    groups = nope_flat.reshape(-1, 4, 128)
    scales = groups.float().abs().amax(dim=-1) / FP8_MAX
    scales = scales.clamp(min=1e-12)
    quantized = (groups.float() / scales[:, :, None]).clamp(-FP8_MAX, FP8_MAX)
    fp8_u8 = _to_fp8_u8(quantized.reshape(-1, d_nope))

    rope_data = (
        torch.randn(total_tokens, h_kv, d_rope, dtype=torch.bfloat16, device=device)
        * 0.1
    )

    kv_cache = torch.zeros(
        num_pages, page_block_size, h_kv, 656, dtype=torch.uint8, device=device
    )
    kv_cache[:, :, :, :512] = fp8_u8.reshape(num_pages, page_block_size, h_kv, 512)
    kv_cache[:, :, :, 512:528] = (
        scales.reshape(num_pages, page_block_size, h_kv, 4)
        .to(torch.float32)
        .view(torch.uint8)
        .reshape(num_pages, page_block_size, h_kv, 16)
    )
    kv_cache[:, :, :, 528:656] = (
        rope_data.reshape(num_pages, page_block_size, h_kv, d_rope)
        .view(torch.uint8)
        .reshape(num_pages, page_block_size, h_kv, 128)
    )
    return kv_cache


def generate_model1_fp8_kv_cache(
    num_pages, page_block_size, h_kv=1, d_nope=448, d_rope=64, device="cuda"
):
    """Generate MODEL1 page-oriented KV cache data (584 bytes per token)."""
    assert h_kv == 1, "FlashMLA sparse decode currently supports h_kv == 1"
    total_tokens = num_pages * page_block_size
    token_data_bytes = d_nope + d_rope * 2
    scale_bytes = 8

    nope_data = (
        torch.randn(total_tokens, d_nope, dtype=torch.bfloat16, device=device) * 0.1
    )
    groups = nope_data.reshape(total_tokens, 7, 64).float()
    block_max = torch.clamp(groups.abs().amax(dim=-1), min=1e-4)
    exponent = torch.ceil(torch.log2(block_max / FP8_MAX))
    scales = torch.exp2(exponent)
    fp8_u8 = _to_fp8_u8(
        torch.clamp(groups / scales[:, :, None], -FP8_MAX, FP8_MAX).reshape(
            total_tokens, d_nope
        )
    )
    rope_data = (
        torch.randn(total_tokens, d_rope, dtype=torch.bfloat16, device=device) * 0.1
    )

    data_bytes = torch.empty(
        total_tokens, token_data_bytes, dtype=torch.uint8, device=device
    )
    data_bytes[:, :d_nope] = fp8_u8.reshape(total_tokens, d_nope)
    data_bytes[:, d_nope:] = rope_data.view(torch.uint8).reshape(total_tokens, 128)

    encoded_scales = torch.zeros(
        total_tokens, scale_bytes, dtype=torch.uint8, device=device
    )
    encoded_scales[:, :7] = torch.clamp(exponent + 127.0, 0, 255).to(torch.uint8)

    kv_cache = torch.zeros(
        num_pages, page_block_size, h_kv, 584, dtype=torch.uint8, device=device
    )
    page_flat = kv_cache.view(num_pages, -1)
    page_flat[:, : page_block_size * token_data_bytes] = data_bytes.reshape(
        num_pages, page_block_size * token_data_bytes
    )
    page_flat[:, page_block_size * token_data_bytes :] = encoded_scales.reshape(
        num_pages, page_block_size * scale_bytes
    )
    return kv_cache


def _cuda_wrapper(q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs):
    return _prepare_native(
        q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs
    )()


def _triton_wrapper(q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs):
    meta, _ = triton_get_mla_metadata()
    return triton_flash_mla(
        q, k_cache, block_table, cache_seqlens, head_dim_v, meta, **kwargs
    )


class FlashMLAWithKVCacheBenchmark(base.Benchmark):
    def __init__(self, params=None):
        self.params = params
        super().__init__(
            "flash_mla_with_kvcache",
            _cuda_wrapper,
            [torch.bfloat16],
        )
        self.set_gems(_triton_wrapper)

    def get_latency(self, op, *args, **kwargs):
        if op is _cuda_wrapper:
            prepared = _prepare_native(*args, **kwargs)
        elif op is _triton_wrapper:
            meta, _ = triton_get_mla_metadata()
            prepared = lambda: triton_flash_mla(*args, meta, **kwargs)
        else:
            return super().get_latency(op, *args, **kwargs)
        return super().get_latency(lambda *a, **kw: prepared(), *args, **kwargs)

    def set_shapes(self, shape_file_path=None):
        self.shapes = []

    def get_input_iter(self, dtype):
        _ = dtype
        params = (
            self.get_performance_test_params() if self.params is None else self.params
        )
        for param in params:
            if _native_available("sparse" if param.topk else "dense"):
                yield from self.make_input(param)

    @staticmethod
    def get_performance_test_params():
        if (
            flaggems_vllm.vendor_name in ("ascend", "mthreads", "metax", "hygon")
            and Config.bench_level == consts.BenchLevel.CORE
        ):
            # FlagOSTune f24bc0f3: 20 V32 shapes tie at 11,232 calls each;
            # select the first ten by batch size. Comprehensive retains both layouts.
            return [
                TestParam(
                    batch=batch,
                    topk=2048,
                    h_q=64,
                    num_pages=512,
                    have_attn_sink=True,
                    use_out=True,
                )
                for batch in (1, 2, 4, 8, 12, 16, 24, 32, 40, 48)
            ]
        cases = (
            # V32 sparse FP8 decode (d_qk=576, 656-byte cache): GLM-5.2 decodes
            # with 64 heads, topk 2048 and 64-token pages, over a batch sweep
            # that crosses the partition counts the backends schedule with; the
            # rest vary topk, page size and head count.
            [
                TestParam(
                    batch=batch,
                    topk=2048,
                    h_q=64,
                    d_qk=576,
                    is_fp8=True,
                    have_attn_sink=True,
                    use_out=True,
                )
                for batch in [1, 2, 8, 16, 20, 21, 32, 64, 80, 128]
            ]
            + [
                TestParam(
                    batch=64,
                    topk=topk,
                    h_q=64,
                    d_qk=576,
                    is_fp8=True,
                    have_attn_sink=True,
                    use_out=True,
                )
                for topk in [128, 512, 1024, 4096]
            ]
            + [
                TestParam(
                    batch=128,
                    topk=topk,
                    h_q=128,
                    d_qk=576,
                    is_fp8=True,
                    have_attn_sink=True,
                    use_out=True,
                )
                for topk in [512, 2048]
            ]
            + [
                TestParam(
                    batch=batch,
                    topk=2048,
                    h_q=64,
                    d_qk=576,
                    page_block_size=page_block_size,
                    is_fp8=True,
                    have_attn_sink=True,
                    use_out=True,
                )
                for batch, page_block_size in [(16, 16), (16, 2), (64, 16), (64, 2)]
            ]
            # MODEL1 sparse FP8 decode (log-like d_qk=512, 584-byte cache):
            # DeepSeek-V4 decodes with 64 heads, topk 128 and dynamic lengths,
            # either alone or with an extra cache of 512 tokens in 64-token
            # pages or 8192 in pages of 2.
            + [
                TestParam(
                    batch=batch,
                    topk=128,
                    h_q=64,
                    d_qk=512,
                    num_pages=512,
                    is_fp8=True,
                    have_attn_sink=True,
                    have_topk_length=True,
                    use_out=True,
                    extra_topk=extra_topk,
                    extra_page_block_size=extra_page_block_size,
                    extra_num_pages=512,
                )
                for extra_topk, extra_page_block_size in [(0, 64), (512, 64), (8192, 2)]
                for batch in [1, 8, 32, 128, 512]
            ]
            + [
                TestParam(
                    batch=128,
                    topk=topk,
                    h_q=64,
                    d_qk=512,
                    num_pages=512,
                    is_fp8=True,
                    have_attn_sink=True,
                    have_topk_length=True,
                    use_out=True,
                )
                for topk in [512, 1024]
            ]
            + [
                TestParam(
                    batch=batch,
                    topk=128,
                    h_q=64,
                    d_qk=512,
                    num_pages=512,
                    is_fp8=True,
                    have_attn_sink=True,
                    have_topk_length=True,
                    use_out=True,
                )
                for batch in [20, 21]
            ]
            + [
                TestParam(
                    batch=256,
                    topk=128,
                    h_q=128,
                    d_qk=512,
                    num_pages=512,
                    is_fp8=True,
                    have_attn_sink=True,
                    have_topk_length=True,
                    use_out=True,
                )
            ]
            # Dense BF16 decode: seq_q=1 only.
            + [
                TestParam(
                    batch=128,
                    topk=0,
                    seqlen=seqlen,
                    h_q=128,
                    d_qk=576,
                    is_fp8=False,
                )
                for seqlen in [256, 512, 1024, 2048, 4096]
            ]
        )
        return cases

    @staticmethod
    def make_input(param: TestParam):
        global _counter
        if param.page_stride is not None:
            yield make_bw1101_model1_input(param)
            return
        _init_seed(_counter)
        _counter += 1

        batch = param.batch
        h_q = param.h_q
        h_kv = param.h_kv
        d_qk = param.d_qk
        d_v = param.d_v
        page_block_size = param.page_block_size
        dtype = param.dtype
        device = param.device

        q = torch.randn(batch, 1, h_q, d_qk, dtype=dtype, device=device) / 10
        kwargs = {}

        if param.topk > 0:
            topk = param.topk
            num_pages = param.num_pages or (math.ceil(topk / page_block_size) + 4)
            if d_qk == 576:
                k_cache = generate_v32_fp8_kv_cache(
                    num_pages, page_block_size, h_kv, device=device
                )
            elif d_qk == 512:
                k_cache = generate_model1_fp8_kv_cache(
                    num_pages, page_block_size, h_kv, device=device
                )
            else:
                raise ValueError(f"Unsupported sparse d_qk: {d_qk}")

            total_tokens = num_pages * page_block_size
            indices = torch.randint(
                0, total_tokens, (batch, 1, topk), dtype=torch.int32, device=device
            )

            kwargs["is_fp8_kvcache"] = True
            kwargs["indices"] = indices

            if param.have_attn_sink:
                attn_sink = torch.randn(h_q, dtype=torch.float32, device=device)
                mask = torch.randn(h_q, dtype=torch.float32, device=device)
                attn_sink[mask < -0.5] = float("-inf")
                attn_sink[mask > 0.5] = float("+inf")
                kwargs["attn_sink"] = attn_sink

            if param.have_topk_length:
                kwargs["topk_length"] = torch.randint(
                    1, topk + 1, (batch,), dtype=torch.int32, device=device
                )

            if param.extra_topk > 0:
                extra_num_pages = param.extra_num_pages or (
                    math.ceil(param.extra_topk / param.extra_page_block_size) + 4
                )
                extra_k_cache = generate_model1_fp8_kv_cache(
                    extra_num_pages,
                    param.extra_page_block_size,
                    h_kv,
                    device=device,
                )
                extra_indices = torch.randint(
                    0,
                    extra_num_pages * param.extra_page_block_size,
                    (batch, 1, param.extra_topk),
                    dtype=torch.int32,
                    device=device,
                )
                kwargs["extra_k_cache"] = extra_k_cache
                kwargs["extra_indices_in_kvcache"] = extra_indices
                kwargs["extra_topk_length"] = torch.randint(
                    1,
                    param.extra_topk + 1,
                    (batch,),
                    dtype=torch.int32,
                    device=device,
                )

            if param.use_out:
                kwargs["out"] = torch.empty(
                    batch, 1, h_q, d_v, dtype=dtype, device=device
                )

            block_table = None
            cache_seqlens = None
        else:
            seqlen = param.seqlen
            max_pages_per_seq = math.ceil(seqlen / page_block_size) + 4
            total_pages = batch * max_pages_per_seq
            k_cache = (
                torch.randn(
                    total_pages, page_block_size, h_kv, d_qk, dtype=dtype, device=device
                )
                * 0.1
            )
            block_table = torch.arange(
                total_pages, dtype=torch.int32, device=device
            ).view(batch, max_pages_per_seq)
            cache_seqlens = torch.full(
                (batch,), seqlen, dtype=torch.int32, device=device
            )
            cache_seqlens[0] = max(seqlen // 2, 1)
            if batch > 1:
                cache_seqlens[-1] = min(
                    seqlen + page_block_size, total_pages * page_block_size
                )
            kwargs["causal"] = param.causal

        yield (q, k_cache, block_table, cache_seqlens, d_v, kwargs)


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.skipif(
    not (_native_available("sparse") or _native_available("dense")),
    reason="Native FlashMLA not available",
)
def test_flash_mla_with_kvcache(monkeypatch):
    if flaggems_vllm.vendor_name == "ascend":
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
    bench = FlashMLAWithKVCacheBenchmark()
    bench.run()


def bw1101_model1_params(core=False):
    """Captured B8/16/24/32 layouts with all cache capacities and strides."""
    cases = [(b, p) for b in (8, 16, 24, 32) for p in (0, 128, 256)]
    if core:
        cases = [(8, 0), (16, 128), (32, 256)]
    return [
        TestParam(
            batch=batch,
            h_q=64,
            d_qk=512,
            topk=128,
            page_block_size=256,
            num_pages=354,
            page_stride=149760,
            have_attn_sink=True,
            have_topk_length=True,
            extra_topk=512 if page else 0,
            extra_page_block_size=page,
            extra_num_pages=(22529 if page == 128 else 22528) if page else 0,
            extra_page_stride=(74880 if page == 128 else 149760) if page else 0,
            causal=False,
        )
        for batch, page in cases
    ]


def bw1101_model1_prefill_params():
    """Captured short-query prefill layouts, retaining the full cache storage."""
    template = next(
        p
        for p in bw1101_model1_params()
        if p.batch == 8 and p.extra_page_block_size == 256
    )
    return [
        dataclasses.replace(template, batch=batch, prefill_short_lengths=True)
        for batch in (35, 41, 52, 133, 179)
    ]


def _bw1101_padded_cache(num_pages, page_size, page_stride, device):
    storage = torch.empty(num_pages, page_stride, dtype=torch.uint8, device=device)
    storage.fill_(0xA5)
    # Packed MODEL1 pages place all token data before all token scales.
    for start in range(0, num_pages, 1024):
        count = min(1024, num_pages - start)
        packed = generate_model1_fp8_kv_cache(count, page_size, device=device)
        storage[start : start + count, : page_size * 584].copy_(
            packed.reshape(count, -1)
        )
    return storage.as_strided(
        (num_pages, page_size, 1, 584), (page_stride, 584, 584, 1)
    )


def _bw1101_indices(batch, topk, num_pages, page_size, device):
    capacity = num_pages * page_size
    indices = torch.randint(
        capacity, (batch, 1, topk), dtype=torch.int32, device=device
    )
    indices[..., :4] = torch.tensor(
        [0, page_size - 1, page_size, capacity - 1],
        dtype=torch.int32,
        device=device,
    )
    return indices


def make_bw1101_model1_input(param):
    """Build the full replay layout shared by the unit test and benchmark."""
    _init_seed(17)
    batch, device = param.batch, param.device
    q = torch.randn(batch, 1, 64, 512, dtype=torch.bfloat16, device=device) * 0.1
    cache = _bw1101_padded_cache(
        param.num_pages, param.page_block_size, param.page_stride, device
    )
    indices = _bw1101_indices(
        batch, param.topk, param.num_pages, param.page_block_size, device
    )
    sink = torch.randn(64, dtype=torch.float32, device=device)
    sink[0], sink[1] = float("-inf"), float("inf")
    kwargs = dict(
        indices=indices,
        topk_length=torch.full((batch,), param.topk, dtype=torch.int32, device=device),
        attn_sink=sink,
        is_fp8_kvcache=True,
    )
    if param.extra_topk:
        kwargs.update(
            extra_k_cache=_bw1101_padded_cache(
                param.extra_num_pages,
                param.extra_page_block_size,
                param.extra_page_stride,
                device,
            ),
            extra_indices_in_kvcache=_bw1101_indices(
                batch,
                param.extra_topk,
                param.extra_num_pages,
                param.extra_page_block_size,
                device,
            ),
            extra_topk_length=torch.full(
                (batch,), param.extra_topk, dtype=torch.int32, device=device
            ),
        )
    if param.prefill_short_lengths:
        lengths = (3 + 8 * torch.arange(batch, dtype=torch.int32, device=device)) % 46
        kwargs["topk_length"].copy_(lengths)
        kwargs["extra_topk_length"].copy_(lengths)
    return q, cache, None, None, 512, kwargs


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon" or not torch.cuda.is_available(),
    reason="Requires a Hygon BW1101 device",
)
def test_flash_mla_with_kvcache_bw1101():
    import triton

    if triton.runtime.driver.active.get_current_target().arch != "gfx938":
        pytest.skip("Requires Hygon BW1101/gfx938")
    if not _native_available("sparse"):
        pytest.skip("Requires Hygon FlashMLA")
    core = Config.bench_level == consts.BenchLevel.CORE
    params = bw1101_model1_params(core=core)
    if not core:
        params.extend(bw1101_model1_prefill_params())
    FlashMLAWithKVCacheBenchmark(params).run()
