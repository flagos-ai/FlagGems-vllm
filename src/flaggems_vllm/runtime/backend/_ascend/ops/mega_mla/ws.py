# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


from dataclasses import dataclass

import torch
import triton
import triton.language as tl

HEAD_DIM = tl.constexpr(512)
RMS_EPS = tl.constexpr(1e-20)


QUERY_SQRT_DIM = tl.constexpr(22.627416997469706)
NEG_INF = tl.constexpr(float("-inf"))

MASK_VALUE = tl.constexpr(-3.4e38)


@triton.jit
def _round_bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _rsqrt(x):
    return 1.0 / tl.sqrt(x)


@triton.jit
def _pow2_i(e):
    bits = tl.where(e >= -126, (e + 127) << 23, 0x400000)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _e4m3_decode(u):
    sign = tl.where((u & 0x80) != 0, -1.0, 1.0)
    e = (u >> 3) & 0xF
    m = (u & 0x7).to(tl.float32)
    normal = (1.0 + m * 0.125) * _pow2_i(e - 7)

    return sign * tl.where(e == 0, m * 0.001953125, normal)


@triton.jit
def _rope_pairs(even, odd, cos, sin):
    re = _round_bf16(even * cos - odd * sin)
    ro = _round_bf16(even * sin + odd * cos)
    return re, ro


Q_LORA_RANK = 1280
KV_DIM = 512
HIDDEN_DIM = 5120


@triton.jit
def _dequant_mx_weight(
    W,
    S,
    OUT,
    N: tl.constexpr,
    K: tl.constexpr,
    OUT_ROW_OFFSET: tl.constexpr,
    NZ: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = pos < N * K
    pos = tl.where(mask, pos, 0)
    n = pos // K
    k = pos % K
    if NZ:
        off = ((k // 32) * (N // 16) + (n // 16)) * 512 + (n % 16) * 32 + (k % 32)
    else:
        off = pos
    u = tl.load(W + off, mask, 0).to(tl.int32) & 0xFF
    s = tl.load(S + n * (K // 32) + (k // 32), mask, 0).to(tl.int32) & 0xFF
    y = _e4m3_decode(u) * _pow2_i(s - 127)
    tl.store(OUT + (pos + OUT_ROW_OFFSET * K), y.to(tl.bfloat16), mask)


@dataclass(frozen=True)
class PreparedWeights:

    down: torch.Tensor
    up: torch.Tensor
    heads: int
    device: torch.device


def _weight_bytes(weight):
    return weight.view(torch.uint8) if weight.dtype == torch.float8_e4m3fn else weight


def _is_fractal_nz(weight):
    try:
        import torch_npu

        return int(torch_npu.get_npu_format(weight)) == int(torch_npu.Format.FRACTAL_NZ)
    except (AttributeError, RuntimeError, TypeError):
        return False


def _dequant_into(weight, scale, out, row_offset):
    n, k = weight.shape
    nz = _is_fractal_nz(weight)
    total = n * k
    block = 4096
    _dequant_mx_weight[(triton.cdiv(total, block),)](
        _weight_bytes(weight),
        scale.view(torch.uint8),
        out,
        N=n,
        K=k,
        OUT_ROW_OFFSET=row_offset,
        NZ=nz,
        BLOCK=block,
        enable_auto_blockify=False,
    )


def prepare_weights(
    query_down_proj_weight,
    kv_proj_weight,
    query_up_proj_weight,
    query_down_proj_scale,
    kv_proj_scale,
    query_up_proj_scale,
    *,
    heads,
):
    import torch_npu  # noqa: F401

    wa, wkv, wb = query_down_proj_weight, kv_proj_weight, query_up_proj_weight
    sa, skv, sb = query_down_proj_scale, kv_proj_scale, query_up_proj_scale
    for name, w, n, k in (
        ("query_down_proj_weight", wa, Q_LORA_RANK, HIDDEN_DIM),
        ("kv_proj_weight", wkv, KV_DIM, HIDDEN_DIM),
        ("query_up_proj_weight", wb, heads * KV_DIM, Q_LORA_RANK),
    ):
        if not isinstance(w, torch.Tensor) or w.ndim != 2 or tuple(w.shape) != (n, k):
            raise ValueError(f"{name} must have shape ({n}, {k})")
        if w.dtype != torch.float8_e4m3fn:
            raise ValueError(f"{name} must be float8_e4m3fn")
    for name, s, n, k in (
        ("query_down_proj_scale", sa, Q_LORA_RANK, HIDDEN_DIM),
        ("kv_proj_scale", skv, KV_DIM, HIDDEN_DIM),
        ("query_up_proj_scale", sb, heads * KV_DIM, Q_LORA_RANK),
    ):
        if not isinstance(s, torch.Tensor) or tuple(s.shape) != (n, k // 64, 2):
            raise ValueError(f"{name} must have shape ({n}, {k // 64}, 2)")
        if s.dtype != torch.float8_e8m0fnu or not s.is_contiguous():
            raise ValueError(f"{name} must be a contiguous float8_e8m0fnu tensor")
    device = wa.device
    if any(t.device != device for t in (wkv, wb, sa, skv, sb)):
        raise ValueError("projection weights and scales must share one device")
    if device.type != "npu":
        raise ValueError("projection weights must live on an NPU")
    down = torch.empty(
        (Q_LORA_RANK + KV_DIM, HIDDEN_DIM), dtype=torch.bfloat16, device=device
    )
    up = torch.empty((heads * KV_DIM, Q_LORA_RANK), dtype=torch.bfloat16, device=device)
    _dequant_into(wa, sa, down, 0)
    _dequant_into(wkv, skv, down, Q_LORA_RANK)
    _dequant_into(wb, sb, up, 0)
    return PreparedWeights(down=down, up=up, heads=heads, device=device)


HEAD_BLOCK = 16
KV_BLOCK = 128
GR_MAX = 64
GR = 32
BM = 16
BN = 64
BK = 128
UNDER_ATTN = True
STREAM_MIN_TOKENS_PER_BLOCK = 3
DEF_CHUNKS = None
ONE_PASS_BLOCKS = 8
STREAM_FULL_TOKENS = 5
STREAM_FULL_TOKENS_2P = 6
STREAM_FULL_BLOCKS = 14
STREAM_FULL_GROUPS = 4
STREAM_FULL_BLOCKS_8H = 5


def stream_shape(tokens_per_block, num_blocks, cmp_blocks, head_groups, heads):
    one_pass = num_blocks <= ONE_PASS_BLOCKS
    if (
        cmp_blocks >= STREAM_FULL_BLOCKS
        or tokens_per_block
        >= (STREAM_FULL_TOKENS if one_pass else STREAM_FULL_TOKENS_2P)
        or (
            one_pass
            and tokens_per_block >= STREAM_MIN_TOKENS_PER_BLOCK
            and (
                head_groups >= STREAM_FULL_GROUPS
                or (num_blocks == ONE_PASS_BLOCKS and tokens_per_block >= 4)
                or (
                    heads < HEAD_BLOCK
                    and cmp_blocks >= STREAM_FULL_BLOCKS_8H
                    and tokens_per_block >= 4
                )
            )
        )
    ):
        return GR_MAX, 2
    return GR, 0


SPLIT_HEADS = True
PRELOOP_TOKENS = 1024

PRELOOP_TOKENS_LATE = 2048
PRELOOP_TOKENS_64H = 128
PRELOOP_WIDE_BLOCKS = 16
KV_ROWS = 4
ROPE_ROWS = 32


def preloop_shape(tokens, heads, blocks):
    if heads == 64:
        return (64 if tokens >= PRELOOP_TOKENS_64H else 8), 1
    if heads == 16:
        first = PRELOOP_TOKENS if blocks <= PRELOOP_WIDE_BLOCKS else PRELOOP_TOKENS_LATE
        return (ROPE_ROWS, KV_ROWS) if tokens >= first else (8, 1)
    return 8, KV_ROWS if tokens >= PRELOOP_TOKENS_LATE else 1


def projection_tiles(mt):
    if mt == 1:
        return 64, 64, 256
    if mt == 2:
        return 128, 64, 256
    return 256, 128, 256


QUERY_MODE_FLAT, QUERY_MODE_LENGTHS, QUERY_MODE_REUSE = 0, 1, 2


def core_counts(device):
    properties = torch.npu.get_device_properties(device)
    cube, vector = int(properties.cube_core_num), int(properties.vector_core_num)
    if cube <= 0 or vector <= 0:
        raise RuntimeError(f"cannot query NPU core counts for {device}")
    return cube, vector


@dataclass(frozen=True)
class SequenceConfig:

    batches: int
    mode: int
    paged: bool
    win_cache_len: bool
    cmp_cache_len: bool
    win_topk: bool
    cmp_topk: bool
    win_topk_per_token: bool
    cmp_topk_per_token: bool


@dataclass(frozen=True)
class PlanKey:
    tokens: int
    heads: int
    win_width: int
    cmp_width: int
    win_page: int
    win_pages: int
    win_stride: int
    cmp_page: int
    cmp_pages: int
    cmp_stride: int
    win_table_cols: int
    cmp_table_cols: int
    sequence: SequenceConfig


def _next_pow2(value):
    return 1 << (value - 1).bit_length()


class _Scratch:
    """The scratch tensors, shared by every plan that asks for the same shape.  A token
    count takes the rows of the next power of two, so the memory follows the token
    buckets in use instead of growing with every token count."""

    def __init__(self, device, cube_cores):
        self.device, self.tensors = device, {}
        self.zero_rows = torch.zeros(
            (2 * cube_cores * GR_MAX, KV_DIM), dtype=torch.bfloat16, device=device
        )

    def empty(self, shape, dtype):
        if (shape, dtype) not in self.tensors:
            self.tensors[shape, dtype] = torch.empty(
                shape, dtype=dtype, device=self.device
            )
        return self.tensors[shape, dtype]


class _Plan:

    def __init__(
        self,
        key: PlanKey,
        weights: PreparedWeights,
        cube_cores: int,
        vector_cores: int,
        scratch: _Scratch,
    ):
        self.key = key
        self.cube_cores, self.vector_cores = cube_cores, vector_cores
        device = weights.device
        t, h = key.tokens, key.heads

        self.tokens_per_block = -(-t // cube_cores)
        self.win_blocks = -(-key.win_width // KV_BLOCK)
        self.num_blocks = self.win_blocks + -(-key.cmp_width // KV_BLOCK)
        self.k_pad = self.num_blocks * KV_BLOCK
        p, tpb = cube_cores, -(-_next_pow2(t) // cube_cores)
        bf16, f32 = torch.bfloat16, torch.float32
        self.qa = scratch.empty((p, tpb, Q_LORA_RANK), bf16)
        self.wkv = scratch.empty((p, tpb, KV_DIM), bf16)
        self.qn = scratch.empty((p, tpb, Q_LORA_RANK), bf16)
        self.qb = scratch.empty((p, tpb, h * KV_DIM), bf16)
        self.q = scratch.empty((p, tpb * h, KV_DIM), bf16)
        self.kv = scratch.empty((p, tpb, self.k_pad, KV_DIM), bf16)
        self.mask = scratch.empty((p, tpb, self.k_pad), f32)
        self.kvrot = scratch.empty((p, tpb, KV_DIM), bf16)

        hg = -(-h // HEAD_BLOCK)

        self.s_ws = scratch.empty(
            (p, 2, hg, self.num_blocks, HEAD_BLOCK, KV_BLOCK), f32
        )
        self.p_ws = scratch.empty(
            (p, 2, hg, self.num_blocks, HEAD_BLOCK, KV_BLOCK), bf16
        )
        self.zero_rows = scratch.zero_rows

        self.stream = (
            UNDER_ATTN and self.tokens_per_block >= STREAM_MIN_TOKENS_PER_BLOCK
        )
        self.gr, self.def_chunks = stream_shape(
            self.tokens_per_block,
            self.num_blocks,
            self.num_blocks - self.win_blocks,
            hg,
            h,
        )
        if DEF_CHUNKS is not None:
            self.def_chunks = DEF_CHUNKS
        self.split_heads = SPLIT_HEADS
        self.rope_rows, self.kv_rows = preloop_shape(t, h, self.num_blocks)
        self.query_info = torch.empty((t, 8), dtype=torch.int32, device=device)
        self.next_pow2_batches = _next_pow2(key.sequence.batches)

    def _sequence_args(self):
        seq = self.key.sequence
        return dict(
            T=self.key.tokens, B=seq.batches, PB=self.next_pow2_batches, MODE=seq.mode
        )

    def build_query_info(self, cu_q, used_q):
        from .device import _build_query_info

        return _build_query_info[(self.key.tokens,)](
            cu_q,
            used_q,
            self.query_info,
            T=self.key.tokens,
            B=self.key.sequence.batches,
            PB=self.next_pow2_batches,
            MODE=self.key.sequence.mode,
            enable_auto_blockify=False,
        )


@dataclass(frozen=True)
class QueryMetadata:

    query_info: torch.Tensor
    tokens: int
    batches: int


class MegaMlaWorkspace:

    def __init__(
        self,
        query_down_proj_weight,
        kv_proj_weight,
        query_up_proj_weight,
        query_down_proj_scale,
        kv_proj_scale,
        query_up_proj_scale,
        *,
        heads,
    ):
        self.weights = prepare_weights(
            query_down_proj_weight,
            kv_proj_weight,
            query_up_proj_weight,
            query_down_proj_scale,
            kv_proj_scale,
            query_up_proj_scale,
            heads=heads,
        )
        self.heads = int(heads)
        self.device = self.weights.device
        self.cube_cores, self.vector_cores = core_counts(self.device)
        self._plans = {}
        self._scratch = _Scratch(self.device, self.cube_cores)

    def plan(self, key):
        plan = self._plans.get(key)
        if plan is None:
            plan = self._plans[key] = _Plan(
                key, self.weights, self.cube_cores, self.vector_cores, self._scratch
            )
        return plan

    def _sequence_config(
        self,
        t,
        paged,
        topk_length,
        extra_topk_length,
        block_table,
        extra_block_table,
        cu_seqlens_qo,
        seqused_q,
        cache_seqlens,
        extra_cache_seqlens,
        sequence_metadata,
    ):
        win_per_token = topk_length is not None and int(topk_length.shape[0]) == t
        cmp_per_token = (
            extra_topk_length is not None and int(extra_topk_length.shape[0]) == t
        )
        per_request = {
            name: int(x.shape[0])
            for name, x in (
                ("block_table", block_table),
                ("extra_block_table", extra_block_table),
                ("cache_seqlens", cache_seqlens),
                ("extra_cache_seqlens", extra_cache_seqlens),
                ("topk_length", None if win_per_token else topk_length),
                ("extra_topk_length", None if cmp_per_token else extra_topk_length),
            )
            if x is not None
        }
        if sequence_metadata is not None:
            mode, batches = QUERY_MODE_REUSE, sequence_metadata.batches
        elif cu_seqlens_qo is not None or seqused_q is not None:
            mode = QUERY_MODE_LENGTHS
            batches = (
                int(cu_seqlens_qo.shape[0]) - 1
                if cu_seqlens_qo is not None
                else int(seqused_q.shape[0])
            )
        else:
            mode, batches = QUERY_MODE_FLAT, 1
            if len(set(per_request.values())) > 1:
                raise ValueError(
                    "per-request tensors disagree on the batch count"
                    f" {sorted(set(per_request.values()))}"
                )
            batches = next(iter(per_request.values()), batches)
            if t % batches:
                raise ValueError(
                    f"{t} tokens do not split flat over {batches} requests;"
                    " pass cu_seqlens_qo"
                )
        short = [name for name, rows in per_request.items() if rows < batches]
        if short:
            raise ValueError(
                f"{', '.join(short)}: fewer rows than the {batches} requests"
            )
        return SequenceConfig(
            batches=batches,
            mode=mode,
            paged=paged,
            win_cache_len=cache_seqlens is not None,
            cmp_cache_len=extra_cache_seqlens is not None,
            win_topk=topk_length is not None,
            cmp_topk=extra_topk_length is not None,
            win_topk_per_token=win_per_token,
            cmp_topk_per_token=cmp_per_token,
        )

    def run(
        self,
        hidden_states,
        query_norm_weight,
        kv_norm_weight,
        k_cache,
        extra_k_cache,
        indices_in_kvcache,
        extra_indices_in_kvcache,
        attn_sink,
        rope_cos,
        rope_sin,
        window_cache_slots,
        *,
        out=None,
        topk_length=None,
        extra_topk_length=None,
        block_table=None,
        extra_block_table=None,
        cu_seqlens_qo=None,
        seqused_q=None,
        cache_seqlens=None,
        extra_cache_seqlens=None,
        sequence_metadata=None,
        return_sequence_metadata=False,
    ):
        t = int(hidden_states.shape[0])
        paged = block_table is not None
        sequence = self._sequence_config(
            t,
            paged,
            topk_length,
            extra_topk_length,
            block_table,
            extra_block_table,
            cu_seqlens_qo,
            seqused_q,
            cache_seqlens,
            extra_cache_seqlens,
            sequence_metadata,
        )
        key = PlanKey(
            tokens=t,
            heads=self.heads,
            win_width=int(indices_in_kvcache.shape[1]),
            cmp_width=int(extra_indices_in_kvcache.shape[1]),
            win_page=int(k_cache.shape[1]),
            win_pages=int(k_cache.shape[0]),
            win_stride=int(k_cache.stride(0)),
            cmp_page=int(extra_k_cache.shape[1]),
            cmp_pages=int(extra_k_cache.shape[0]),
            cmp_stride=int(extra_k_cache.stride(0)),
            win_table_cols=int(block_table.shape[1]) if paged else 0,
            cmp_table_cols=int(extra_block_table.shape[1]) if paged else 0,
            sequence=sequence,
        )
        plan = self.plan(key)
        if out is None:
            out = torch.empty(
                (t, self.heads, KV_DIM), dtype=torch.bfloat16, device=self.device
            )
        empty_i32 = self._empty_i32()
        if sequence_metadata is not None:
            query_info = sequence_metadata.query_info
        else:
            query_info = plan.query_info
            if return_sequence_metadata:
                plan.build_query_info(
                    cu_seqlens_qo if cu_seqlens_qo is not None else empty_i32,
                    seqused_q if seqused_q is not None else empty_i32,
                )
        optional = (
            block_table if paged else empty_i32,
            extra_block_table if paged else empty_i32,
            topk_length if topk_length is not None else empty_i32,
            extra_topk_length if extra_topk_length is not None else empty_i32,
            cache_seqlens if cache_seqlens is not None else empty_i32,
            extra_cache_seqlens if extra_cache_seqlens is not None else empty_i32,
            cu_seqlens_qo if cu_seqlens_qo is not None else empty_i32,
            seqused_q if seqused_q is not None else empty_i32,
        )
        from .mega_mla_kernel import run_fused

        run_fused(
            plan,
            self.weights,
            hidden_states,
            query_norm_weight,
            kv_norm_weight,
            k_cache,
            extra_k_cache,
            indices_in_kvcache,
            extra_indices_in_kvcache,
            attn_sink,
            rope_cos,
            rope_sin,
            window_cache_slots,
            *optional,
            query_info,
            out,
        )
        if return_sequence_metadata:
            return out, QueryMetadata(query_info, t, sequence.batches)
        return out

    def _empty_i32(self):
        if not hasattr(self, "_empty"):
            self._empty = torch.empty(0, dtype=torch.int32, device=self.device)
        return self._empty
