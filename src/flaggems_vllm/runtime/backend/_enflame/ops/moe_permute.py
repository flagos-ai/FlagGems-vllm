# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Stable grouped-MoE permutation, implemented entirely with Triton.

Supports vLLM 0.32's Python entry and public scratch on NVIDIA, MUSA, PPU, MetaX,
Hygon and Ascend 910B.
Core permutation kernels use Triton; PyTorch allocations/copies are permitted.
Returned metadata aliases scratch and is overwritten by its next invocation.
"""

import sys
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import lru_cache
from math import prod
from types import MethodType

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

_TRITON_SCRATCH_VENDORS = ("mthreads", "thead", "metax", "hygon", "ascend", "enflame")
_IS_ASCEND = runtime.device.vendor_name == "ascend"
_IS_ENFLAME = runtime.device.vendor_name == "enflame"
_THEAD = tl.constexpr(runtime.device.vendor_name == "thead")
_DEVICE_TYPES = ("npu",) if _IS_ASCEND else ("cuda", "musa", "gcu")


@triton.jit
def _route(IDS, MAP, r, R: tl.constexpr, E: tl.constexpr, EP: tl.constexpr):
    key = tl.load(IDS + r, r < R, other=0).to(tl.int32)
    if EP:
        valid = (key >= 0) & (key < E)
        local = tl.load(MAP + key, (r < R) & valid, other=-1)
        key = tl.where(valid, tl.where(local == -1, E + key, local), E)
    return key


@libentry()
@libtuner(configs=runtime.get_tuned_config("moe_permute_plan"), key=["R", "E", "SMALL"])
@triton.jit
def _plan(
    IDS,
    MAP,
    COUNTS,
    RANK,
    INV,
    PERM,
    OFF,
    SORTED_KEYS,
    SORTED_ROWS,
    SORT_KEYS,
    R: tl.constexpr,
    E: tl.constexpr,
    L: tl.constexpr,
    NB: tl.constexpr,
    EP: tl.constexpr,
    SMALL: tl.constexpr,
    B: tl.constexpr,
):
    e = tl.program_id(0)
    b = tl.program_id(1)
    r = b * B + tl.arange(0, B)
    key = _route(IDS, MAP, r, R, E, EP)
    match = (r < R) & (key == e)
    rank = tl.cumsum(match.to(tl.int32)) - 1
    if SMALL:
        base = tl.sum(((r < R) & (key < e)).to(tl.int32))
        dst = base + rank
        tl.store(INV + r, dst, match)
        tl.store(PERM + dst, tl.where((not EP) | (e < L), r, R), match)
        if e <= L:
            tl.store(OFF + e, base.to(tl.int64))
        if SORTED_KEYS is not None:
            tl.store(SORTED_KEYS + dst, e, match)
            tl.store(SORTED_ROWS + dst, r, match)
            if EP:
                tl.store(SORT_KEYS + r, key, match)
    else:
        tl.store(COUNTS + e * NB + b, tl.sum(match.to(tl.int32)))
        tl.store(RANK + r, rank, match)


@libentry()
@triton.jit
def _scan(COUNTS, PREFIX, SUMS, N: tl.constexpr, B: tl.constexpr):
    # B is an algorithmic scan partition, not an independently tuned tile.
    p = tl.program_id(0)
    i = p * B + tl.arange(0, B)
    x = tl.load(COUNTS + i, i < N, other=0)
    s = tl.cumsum(x)
    tl.store(PREFIX + i, s - x, i < N)
    if SUMS is not None:
        tl.store(SUMS + p, tl.sum(x))


@libentry()
@libtuner(configs=runtime.get_tuned_config("moe_permute_maps"), key=["R", "E"])
@triton.jit
def _maps(
    IDS,
    MAP,
    RANK,
    PREFIX,
    CHUNK_PREFIX,
    INV,
    PERM,
    OFF,
    SORTED_KEYS,
    SORTED_ROWS,
    SORT_KEYS,
    R: tl.constexpr,
    E: tl.constexpr,
    L: tl.constexpr,
    NB: tl.constexpr,
    EP: tl.constexpr,
    SCAN: tl.constexpr,
    HIER: tl.constexpr,
    B: tl.constexpr,
):
    r = tl.program_id(0) * B + tl.arange(0, B)
    key = _route(IDS, MAP, r, R, E, EP)
    pos = key * NB + r // 1024
    base = tl.load(PREFIX + pos, r < R, other=0)
    if HIER:
        base += tl.load(CHUNK_PREFIX + pos // SCAN, r < R, other=0)
    dst = base + tl.load(RANK + r, r < R, other=0)
    tl.store(INV + r, dst, r < R)
    tl.store(PERM + dst, tl.where((not EP) | (key < L), r, R), r < R)
    if SORTED_KEYS is not None:
        tl.store(SORTED_KEYS + dst, key, r < R)
        tl.store(SORTED_ROWS + dst, r, r < R)
        if EP:
            tl.store(SORT_KEYS + r, key, r < R)
    e = r
    bins: tl.constexpr = 2 * E + 1 if EP else E + 1
    offpos = tl.minimum(e, bins - 1) * NB
    off = tl.load(PREFIX + offpos, e <= L, other=0)
    if HIER:
        off += tl.load(CHUNK_PREFIX + offpos // SCAN, e <= L, other=0)
    off = tl.where(e >= bins, R, off)
    tl.store(OFF + e, off.to(tl.int64), e <= L)


@libentry()
@libtuner(configs=runtime.get_tuned_config("moe_permute_copy"), key=["R", "H", "S"])
@triton.jit
def _copy(
    X,
    SCALE,
    PERM,
    Y,
    OUT_SCALE,
    R: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
    SIGN0: tl.constexpr,
    SIGN1: tl.constexpr,
    B: tl.constexpr,
):
    p = tl.program_id(0)
    # Keep AABS paired with H so the tuned B is not clamped to the scale width.
    h_tiles = tl.cdiv(H, B)
    limit = h_tiles * B
    c = tl.program_id(1) * B + tl.arange(0, B)
    src = tl.load(PERM + p)
    value = tl.load(X + (src // K) * H + c, (src < R) & (c < H) & (c < limit), other=0)
    tl.store(Y + p * H + c, value, (src < R) & (c < H) & (c < limit))
    if S > 0:
        # Match vLLM's clamp on unused EP rows (scale rows remain defined).
        row = tl.minimum(src, R - 1) // K
        for j in range((S + B - 1) // B):
            sc = j * B + tl.arange(0, B)
            v = tl.load(SCALE + row * S + sc, sc < S, other=0)
            if SIGN0 >= 0:
                k = sc % ELEM_BYTES
                flip = tl.where((k == SIGN0) | (k == SIGN1), 128, 0).to(tl.uint8)
                v = v ^ flip
            tl.store(OUT_SCALE + p * S + sc, v, (tl.program_id(1) == 0) & (sc < S))


@libentry()
@libtuner(configs=runtime.get_tuned_config("moe_permute_copy"), key=["R", "H", "E"])
@triton.jit
def _maps_copy(
    X,
    IDS,
    RANK,
    PREFIX,
    CHUNK_PREFIX,
    INV,
    PERM,
    OFF,
    Y,
    R: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    L: tl.constexpr,
    NB: tl.constexpr,
    SCAN: tl.constexpr,
    HIER: tl.constexpr,
    B: tl.constexpr,
):
    # Scatter directly from the histogram rank. The no-EP, no-scratch path
    # needs neither remote-row masking nor the public sorted-key buffers.
    row = tl.program_id(0)
    key = tl.load(IDS + row, row < R, other=0).to(tl.int32)
    pos = key * NB + row // 1024
    base = tl.load(PREFIX + pos, row < R, other=0)
    if HIER:
        base += tl.load(CHUNK_PREFIX + pos // SCAN, row < R, other=0)
    dst = base + tl.load(RANK + row, row < R, other=0)
    if tl.program_id(1) == 0:
        tl.store(INV + row, dst, row < R)
        tl.store(PERM + dst, row, row < R)
        offpos = tl.minimum(row, E) * NB
        off = tl.load(PREFIX + offpos, row <= L, other=0)
        if HIER:
            off += tl.load(CHUNK_PREFIX + offpos // SCAN, row <= L, other=0)
        off = tl.where(row > E, R, off)
        tl.store(OFF + row, off.to(tl.int64), row <= L)
    col = tl.program_id(1) * B + tl.arange(0, B)
    value = tl.load(X + (row // K) * H + col, (row < R) & (col < H), other=0)
    tl.store(Y + dst * H + col, value, (row < R) & (col < H))


@libentry()
@libtuner(configs=runtime.get_tuned_config("moe_permute_copy"), key=["R", "H", "S"])
@triton.jit
def _copy_narrow(
    X,
    SCALE,
    PERM,
    Y,
    OUT_SCALE,
    R: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
    SIGN0: tl.constexpr,
    SIGN1: tl.constexpr,
    B: tl.constexpr,
):
    # Pack several narrow rows into each CTA. One CTA per row wastes most
    # lanes on short scale vectors and schedules many tiny activation copies.
    BH: tl.constexpr = triton.next_power_of_2(H)
    BR: tl.constexpr = B // BH
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    src = tl.load(PERM + row, row < R, other=R)
    col = tl.arange(0, BH)
    valid = (row < R) & (src < R)
    value = tl.load(
        X + (src[:, None] // K) * H + col[None, :],
        valid[:, None] & (col[None, :] < H),
        other=0,
    )
    tl.store(
        Y + row[:, None] * H + col[None, :],
        value,
        valid[:, None] & (col[None, :] < H),
    )
    if S > 0:
        sc = tl.arange(0, triton.next_power_of_2(S))
        scale_row = tl.minimum(src, R - 1) // K
        value = tl.load(
            SCALE + scale_row[:, None] * S + sc[None, :],
            (row[:, None] < R) & (sc[None, :] < S),
            other=0,
        )
        if SIGN0 >= 0:
            k = sc[None, :] % ELEM_BYTES
            flip = tl.where((k == SIGN0) | (k == SIGN1), 128, 0).to(tl.uint8)
            value = value ^ flip
        tl.store(
            OUT_SCALE + row[:, None] * S + sc[None, :],
            value,
            (row[:, None] < R) & (sc[None, :] < S),
        )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("moe_permute_sparse_copy"),
    key=["R", "H", "L"],
)
@triton.jit
def _sparse_copy(
    X,
    PERM,
    OFF,
    Y,
    R: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    B: tl.constexpr,
    CTAS: tl.constexpr,
):
    # EP activation tails must stay untouched. A bounded persistent grid visits
    # only local rows instead of scheduling R * ceil(H / B) mostly masked CTAs.
    valid = tl.load(OFF + L).to(tl.int32)
    tiles: tl.constexpr = tl.cdiv(H, B)
    c = tl.arange(0, B)
    for tile in range(tl.program_id(0), valid * tiles, tl.num_programs(0)):
        row = tile // tiles
        col = (tile % tiles) * B + c
        src = tl.load(PERM + row) // K
        value = tl.load(X + src * H + col, col < H, other=0)
        tl.store(Y + row * H + col, value, col < H)


def _use_sparse_copy(
    dtype, rows, hidden, topk, experts, local, ep, scale_bytes, reuse=False
):
    # A separate path for large, wide, sparse EP permutations. The dense,
    # small-batch, quantized and scale-copy paths keep their existing kernels.
    if dtype != torch.bfloat16 or not ep or scale_bytes or rows < 8192:
        return False
    if hidden >= 4096:
        return (
            topk >= 6
            and 0 <= local * 4 <= experts
            and (rows > 8192 or (reuse and local * 16 <= experts))
        )
    if not (2048 <= hidden < 4096 and rows > 8192):
        return False
    if topk == 2:
        return reuse and 32 <= experts < 128 and local * 16 <= experts
    if topk == 6:
        return not reuse and experts < 128 and local * 16 <= experts
    return (
        topk >= 8
        and experts >= 128
        and (local * 16 <= experts or (reuse and local * 4 <= experts))
    )


def _use_direct_plan(dtype, rows, hidden, topk, experts, local, ep, scale_bytes, reuse):
    # A single per-expert scan avoids histogram allocation and three launches
    # for medium route counts. Large/dense workloads retain their partitioned
    # planner; reusable scratch only benefits in a small, sparse-expert bucket.
    if dtype != torch.bfloat16 or scale_bytes or rows <= 8192:
        return False
    if topk == 2 and rows <= 16384:
        if reuse:
            return (
                2048 <= hidden < 4096
                and 32 <= experts < 128
                and ep
                and local * 16 <= experts
            )
        return (hidden <= 2048 and (ep or experts < 128)) or (
            hidden >= 4096 and ep and local * 16 <= experts
        )
    return (
        not reuse
        and rows <= 32768
        and topk == 6
        and hidden >= 2048
        and experts < 128
        and ep
        and local * 16 <= experts
    )


@lru_cache(maxsize=512)
def _permute_schedule(
    dtype, rows, hidden, topk, experts, local, ep, scale_bytes, reuse
):
    # Cache metadata decisions only, never tensors or workspace state. In
    # particular the established paths avoid repeated host dispatch checks.
    direct = _use_direct_plan(
        dtype, rows, hidden, topk, experts, local, ep, scale_bytes, reuse
    )
    if runtime.device.vendor_name == "metax":
        # Large single-CTA scans can exceed MetaX's private-memory limit.
        # Use the existing partitioned planner with bounded 1024-row scans.
        direct = False
    sparse = (direct and ep) or _use_sparse_copy(
        dtype, rows, hidden, topk, experts, local, ep, scale_bytes, reuse
    )
    return direct, sparse


@libentry()
@libtuner(configs=runtime.get_tuned_config("moe_permute_fused"), key=["R", "H", "E"])
@triton.jit
def _fused(
    X,
    SCALE,
    IDS,
    MAP,
    Y,
    OUT_SCALE,
    INV,
    PERM,
    OFF,
    SORTED_KEYS,
    SORTED_ROWS,
    SORT_KEYS,
    R: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    S: tl.constexpr,
    BR: tl.constexpr,
    BH: tl.constexpr,
    BS: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
    SIGN0: tl.constexpr,
    SIGN1: tl.constexpr,
):
    # Direct stable rank avoids a plan launch for decode-sized routing tables.
    p = tl.program_id(0)
    r = tl.arange(0, BR)
    keys = _route(IDS, MAP, r, R, E, EP)
    if _THEAD:
        # Older PPU compilers can hoist the scalar store out of an if after
        # the reduction. Keep its bounds in an explicit memory-access mask.
        offset = tl.sum(((r < R) & (keys < p)).to(tl.int32))
        tl.store(OFF + p, offset.to(tl.int64), p <= L)
    elif p <= L:
        offset = tl.sum(((r < R) & (keys < p)).to(tl.int32))
        tl.store(OFF + p, offset.to(tl.int64))
    if p < R:
        key = _route(IDS, MAP, p, R, E, EP)
        dst = tl.sum(
            ((r < R) & ((keys < key) | ((keys == key) & (r < p)))).to(tl.int32)
        )
        if SORTED_KEYS is not None:
            tl.store(SORTED_KEYS + dst, key)
            tl.store(SORTED_ROWS + dst, p)
            if EP:
                tl.store(SORT_KEYS + p, key)
        tl.store(INV + p, dst)
        tl.store(PERM + dst, tl.where((not EP) | (key < L), p, R))
        if (not EP) | (key < L):
            c = tl.arange(0, BH)
            v = tl.load(X + (p // K) * H + c, c < H, other=0)
            tl.store(Y + dst * H + c, v, c < H)
        if S > 0:
            c = tl.arange(0, BS)
            src = tl.where((not EP) | (key < L), p, R - 1) // K
            v = tl.load(SCALE + src * S + c, c < S, other=0)
            if SIGN0 >= 0:
                k = c % ELEM_BYTES
                flip = tl.where((k == SIGN0) | (k == SIGN1), 128, 0).to(tl.uint8)
                v = v ^ flip
            tl.store(OUT_SCALE + dst * S + c, v, c < S)


@libentry()
@triton.jit
def _empty_offsets(OFF, L: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(OFF + i, 0, i <= L)


@libentry()
@triton.jit
def _init_rows(OUT, N: tl.constexpr):
    # Fixed-size metadata initialization; no scheduling search is needed.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    tl.store(OUT + i, i, i < N)


def _manager():
    workspace = sys.modules.get("vllm.v1.worker.workspace")
    if workspace is None and runtime.device.vendor_name not in _TRITON_SCRATCH_VENDORS:
        raise ModuleNotFoundError("vllm.v1.worker.workspace is not loaded")
    return workspace


@lru_cache(None)
def _sort_workspace_size(rows, experts, device_index):
    # Host-only CUB size query, not a native compute/fallback invocation.
    # The opaque buffer must also be usable if the caller switches to vLLM.
    if "vllm._custom_ops" not in sys.modules:
        raise ModuleNotFoundError("vllm._custom_ops is not loaded")

    with torch.cuda.device(device_index):
        return torch.ops._moe_C.moe_permute_sort_workspace_size(rows, experts)


def _reserve_native_fields(scratch, rows):
    if rows <= scratch.max_expanded_rows:
        return
    workspace = _manager()
    if (
        workspace is not None
        and workspace.is_workspace_manager_initialized()
        and workspace.current_workspace_manager().is_locked()
    ):
        raise AssertionError(
            f"Workspace is locked but MoE permute scratch requires "
            f"{rows} rows, current capacity is "
            f"{scratch.max_expanded_rows} rows. Scratch growth is not allowed "
            "after locking."
        )

    def empty_rows():
        return torch.empty(rows, dtype=torch.int32, device=scratch.device)

    scratch.token_expert_indices = empty_rows()
    _init_rows[(triton.cdiv(rows, 256),)](scratch.token_expert_indices, rows)
    for name in (
        "permuted_idx",
        "inv_permuted_idx",
        "permuted_experts_id",
        "sorted_row_idx",
        "topk_ids_int32",
        "topk_ids_for_sort",
    ):
        setattr(scratch, name, empty_rows())
    # Triton never consumes CUB's opaque storage. Preserve native-compatible
    # capacity on NVIDIA and expose the empty workspace field on Triton backends.
    size = (
        0
        if runtime.device.vendor_name in _TRITON_SCRATCH_VENDORS
        else _sort_workspace_size(rows, scratch.num_experts, scratch.device.index)
    )
    scratch.sort_workspace = torch.empty(size, dtype=torch.int8, device=scratch.device)
    scratch.max_expanded_rows = rows


@dataclass
class MoEPermuteScratch:
    """vLLM 0.32 scratch protocol, with Triton row-index initialization.

    Public capacity, buffers, casting and workspace-lock behavior follow vLLM.
    NVIDIA sort_workspace has native-compatible capacity, allowing calls to
    alternate between native and Triton implementations. MUSA, PPU, MetaX and
    Hygon use an empty opaque field because their kernels do not consume CUB storage.
    """

    num_experts: int
    num_local_experts: int
    device: torch.device
    max_expanded_rows: int = field(init=False, default=0)
    token_expert_indices: torch.Tensor = field(init=False)
    expert_first_token_offset: torch.Tensor = field(init=False)
    permuted_idx: torch.Tensor = field(init=False)
    inv_permuted_idx: torch.Tensor = field(init=False)
    sort_workspace: torch.Tensor = field(init=False)
    permuted_experts_id: torch.Tensor = field(init=False)
    sorted_row_idx: torch.Tensor = field(init=False)
    topk_ids_int32: torch.Tensor = field(init=False)
    topk_ids_for_sort: torch.Tensor = field(init=False)

    def __post_init__(self):
        assert self.num_experts > 0
        assert self.num_local_experts > 0
        self.expert_first_token_offset = torch.empty(
            self.num_local_experts + 1, dtype=torch.int64, device=self.device
        )
        self.device = self.expert_first_token_offset.device

    def reserve(self, expanded_rows):
        _reserve_native_fields(self, expanded_rows)

    def prepare_topk_ids(self, topk_ids):
        if topk_ids.dtype == torch.int32:
            return topk_ids
        if _IS_ASCEND and topk_ids.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            return _ascend_permute.cast_fp8_ids(topk_ids, self)
        out = self.topk_ids_int32[: topk_ids.numel()].view_as(topk_ids)
        out.copy_(topk_ids)
        return out


def get_moe_permute_scratch(*, num_experts, num_local_experts, device):
    """Use vLLM's exact persistent-resource key and ubatch/lane lifecycle."""
    native_module = sys.modules.get(
        "vllm.model_executor.layers.fused_moe.moe_permute_unpermute"
    )
    NativeScratch = getattr(native_module, "MoEPermuteScratch", None)
    if NativeScratch is None:
        if runtime.device.vendor_name not in _TRITON_SCRATCH_VENDORS:
            raise ModuleNotFoundError(
                "vllm.model_executor.layers.fused_moe.moe_permute_unpermute "
                "is not loaded"
            )
        NativeScratch = MoEPermuteScratch

    if _IS_ASCEND and not hasattr(NativeScratch, "reserve"):
        # vLLM 0.24 images ship a fixed-capacity, CUDA-only constructor.
        NativeScratch = MoEPermuteScratch

    def create():
        # The native constructor only allocates the offset buffer. Returning
        # its exact type also preserves callers' isinstance checks.
        result = NativeScratch(num_experts, num_local_experts, device)
        if (
            runtime.device.vendor_name in _TRITON_SCRATCH_VENDORS
            and NativeScratch is not MoEPermuteScratch
        ):
            # Retain the installed vLLM scratch type/resource key but reserve
            # with Triton rather than invoking a CUDA CUB capacity query.
            result.reserve = MethodType(MoEPermuteScratch.reserve, result)
        return result

    workspace = _manager()
    if workspace is None or not workspace.is_workspace_manager_initialized():
        return create()
    manager = workspace.current_workspace_manager()
    key = (NativeScratch, num_experts, num_local_experts, device)
    if _IS_ASCEND and not hasattr(manager, "get_persistent_resource"):
        # The 0.24 manager owns one workspace per ubatch and has no lane API.
        resources = vars(manager).setdefault("_flaggems_moe_permute_scratch", {})
        slot = (workspace.dbo_current_ubatch_id(), key)
        if slot not in resources:
            assert (
                not manager.is_locked()
            ), "Workspace is locked; resource was not allocated"
            resources[slot] = create()
        return resources[slot]
    return manager.get_persistent_resource(key, create)


class _PlanWorkspace:
    """Private algorithm buffers; public scratch belongs to the caller."""

    def __init__(self, e, local, device, rows, scratch=None):
        def alloc(n, dtype=torch.int32):
            return torch.empty(n, dtype=dtype, device=device)

        self.max_expanded_rows = rows
        if scratch is None:
            self.permuted_idx = alloc(rows)
            self.inv_permuted_idx = alloc(rows)
            self.expert_first_token_offset = alloc(local + 1, torch.int64)
        self.rank = self.counts = self.prefix = None
        self.sums = self.chunk_prefix = self.scan_total = None
        if rows > 8192 or (_IS_ASCEND and rows):
            self.rank = alloc(rows)
            n = (2 * e + 1) * triton.cdiv(rows, 1024)
            self.counts = alloc(n)
            self.prefix = alloc(n)
            # A single scan partition has no second-level prefix to compute.
            # Reserve hierarchy buffers only when even the largest EP plan
            # can require them; None also removes the unused scan-sum store.
            if n > (4096 if _IS_ASCEND else 32768):
                self.sums = alloc(triton.cdiv(n, 4096))
                self.chunk_prefix = alloc(triton.cdiv(n, 4096))
                self.scan_total = alloc(1)


def _workspace(scratch, e, local, device, rows):
    if scratch is None:
        return _PlanWorkspace(e, local, device, rows)
    assert device == scratch.device
    assert e == scratch.num_experts
    assert local == scratch.num_local_experts
    _reserve_native_fields(scratch, rows)
    # Preserve native's first-use, zero-capacity AttributeError as well.
    scratch.token_expert_indices
    result = getattr(scratch, "_flaggems_permute", None)
    if result is None or result.max_expanded_rows < scratch.max_expanded_rows:
        result = _PlanWorkspace(e, local, device, scratch.max_expanded_rows, scratch)
        scratch._flaggems_permute = result
    # Native calls may have replaced these buffers since the last Triton call.
    result.permuted_idx = scratch.permuted_idx
    result.inv_permuted_idx = scratch.inv_permuted_idx
    result.expert_first_token_offset = scratch.expert_first_token_offset
    return result


def _dense(tensor):
    span = 1
    for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
        if size > 1:
            if stride != span:
                return False
            span *= size
    return True


def _int32_ids(ids, scratch, ep):
    if ids.dtype == torch.int32:
        out = ids
    elif _IS_ENFLAME and ids.dtype == torch.complex64:
        # Casting complex64 route IDs to int32 is unsupported on GCU; the real
        # component carries the route value for the native cast contract.
        real = ids.view(torch.float32)[..., 0::2].contiguous()
        if scratch is not None:
            out = scratch.topk_ids_int32[: ids.numel()].view_as(ids)
            out.copy_(real)
            return out.contiguous() if ep else out
        return real
    elif _IS_ASCEND and ids.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        out = _ascend_permute.cast_fp8_ids(ids, scratch)
    elif (
        scratch is None
        and ids.is_contiguous()
        # The 910B Triton compiler cannot fuse a float64 load and int32 cast.
        and not (_IS_ASCEND and ids.dtype == torch.float64)
        # GCU i64 pointer loads advance by 16 bytes; normalize route tensors on host.
        and not _IS_ENFLAME
        and ids.dtype
        in (
            torch.int8,
            torch.uint8,
            torch.int16,
            torch.int64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
            torch.bool,
        )
    ):
        # The native cast can be fused into the route load for contiguous IDs.
        return ids
    elif scratch is not None:
        out = scratch.topk_ids_int32[: ids.numel()].view_as(ids)
        out.copy_(ids)
    else:
        # .to(int32) in vLLM preserves non-overlapping dense strides.
        out = (
            torch.empty_strided(
                ids.shape, ids.stride(), device=ids.device, dtype=torch.int32
            )
            if _dense(ids)
            else torch.empty(ids.shape, device=ids.device, dtype=torch.int32)
        )
        out.copy_(ids)
    return out.contiguous() if ep else out


def _raw_pointer(tensor, dtype, nbytes):
    # vLLM's native activation/map kernels ignore tensor strides. Preserve that
    # storage-level behavior, but never reproduce an out-of-storage CUDA access.
    available = (
        tensor.untyped_storage().nbytes()
        - tensor.storage_offset() * tensor.element_size()
    )
    if available < nbytes:
        raise NotImplementedError("native raw-pointer access exceeds backing storage")
    return triton.reinterpret(tensor, dtype)


def _contiguous_scale_bytes(tensor):
    elem = tensor.element_size()
    storage = tensor.untyped_storage()
    offset = tensor.storage_offset() * elem
    available = storage.nbytes() - offset
    base = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        storage, offset, (available,), (1,)
    )
    shape = tuple(tensor.shape) + (elem,)
    strides = tuple(s * elem for s in tensor.stride()) + (1,)
    return base.as_strided(shape, strides).contiguous()


def _empty_scale(shape, strides, device, dtype):
    elem = torch.empty(0, dtype=dtype).element_size()
    if strides is None:
        contig = [0] * len(shape)
        span = 1
        for i in range(len(shape) - 1, -1, -1):
            contig[i] = span
            span *= max(shape[i], 1)
        strides = tuple(contig)
    count = 0
    if all(size > 0 for size in shape):
        count = 1 + sum((size - 1) * stride for size, stride in zip(shape, strides))
    raw = torch.empty(max(count, 1) * elem, dtype=torch.uint8, device=device)
    return torch.empty(0, dtype=dtype, device=device).set_(
        raw.untyped_storage(), 0, shape, strides
    )


@lru_cache(maxsize=128)
def _scale_output_strides(shape, source_strides, rows):
    """Infer native index output layout from metadata only.

    Mirrors TensorIterator's dimension ordering for a contiguous index along
    dimension zero, including size-one/broadcast/empty stride tie breakers.
    No PyTorch indexing or arithmetic kernel is called.
    """
    shape = (rows, *shape[1:])
    ndim = len(shape)
    if ndim <= 2 or (rows in (0, 1) and all(d == 1 for d in shape[1:])):
        return None
    source = (0, *source_strides[1:])
    index = (1, *(1 if size == 1 else 0 for size in shape[1:]))
    order = list(reversed(range(ndim)))

    def compare(a, b):
        for strides in (source, index):
            x, y = strides[a], strides[b]
            if not x or not y:
                continue
            if x < y:
                return -1
            if x > y or shape[a] > shape[b]:
                return 1
        return 0

    for i in range(1, ndim):
        right = i
        for left in range(i - 1, -1, -1):
            cmp = compare(order[left], order[right])
            if cmp > 0:
                order[left], order[right] = order[right], order[left]
                right = left
            elif cmp < 0:
                break
    if order == list(reversed(range(ndim))):
        return None
    strides = [0] * ndim
    span = 1
    for dim in order:
        strides[dim] = span
        span *= shape[dim]
    return tuple(strides)


def _moe_permute(
    hidden_states,
    a1q_scale,
    topk_ids,
    n_expert,
    n_local_expert=-1,
    expert_map=None,
    permuted_hidden_states=None,
    scratch=None,
):
    """Match vLLM 0.32's Python entry and native storage-level permutation.

    Activation/output/map strides are ignored exactly as in the CUDA kernel;
    scale indexing respects logical strides. Undefined out-of-storage native
    accesses are rejected instead of launching an unsafe GPU operation.
    """
    x = hidden_states
    t, h = x.size()
    k = topk_ids.size(1)
    assert (
        h * x.element_size()
    ) % 16 == 0, "permue kernel need hidden dim align to 16B"
    r = t * k
    local = n_expert if n_local_expert == -1 else n_local_expert
    out = permuted_hidden_states
    if out is None:
        out = torch.empty((r, h), device=x.device, dtype=x.dtype)
    assert out.size() == (
        r,
        h,
    ), f"Expected permuted hidden states to be {(r, h)} but got {out.size()}"
    if x.device.type not in _DEVICE_TYPES:
        raise NotImplementedError(
            "moe_permute requires an Ascend NPU"
            if _IS_ASCEND
            else "moe_permute requires CUDA or MUSA"
        )
    if scratch is not None:
        assert topk_ids.device == scratch.device
        assert topk_ids.size(0) == t
    elif topk_ids.size(0) != t:
        raise NotImplementedError(
            "native mismatched-token raw-pointer access is undefined"
        )
    if x.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.uint8,
    ):
        raise RuntimeError("[moe permute]data type dispatch fail!")
    if n_expert <= 0 or r >= 2**31:
        raise NotImplementedError(
            "expert counts must be positive and routes must fit native int32 indices"
        )
    if topk_ids.device != x.device or out.device != x.device:
        raise NotImplementedError("native cross-device raw-pointer access is undefined")
    device_fn = torch.cuda if x.device.type == "cuda" else runtime.torch_device_fn
    context = (
        nullcontext()
        if x.device.index == device_fn.current_device()
        else device_fn.device(x.device)
    )
    with context:
        direct = sparse = False
        if not _IS_ASCEND and r >= 8192 and x.dtype == torch.bfloat16:
            plan_scale_bytes = (
                prod(a1q_scale.shape[1:]) * a1q_scale.element_size()
                if a1q_scale is not None and a1q_scale.ndim > 1
                else 0
            )
            direct, sparse = _permute_schedule(
                x.dtype,
                r,
                h,
                k,
                n_expert,
                local,
                expert_map is not None,
                plan_scale_bytes,
                scratch is not None,
            )
        if direct and scratch is None and not (_IS_ENFLAME and r > 8192):
            ws = None
            inv = torch.empty(r, device=x.device, dtype=torch.int32)
            perm = torch.empty(r, device=x.device, dtype=torch.int32)
            off = torch.empty(local + 1, device=x.device, dtype=torch.int64)
        else:
            ws = _workspace(scratch, n_expert, local, x.device, r)
            inv = ws.inv_permuted_idx
            perm = ws.permuted_idx
            if inv.numel() != r:
                inv, perm = inv[:r], perm[:r]
            off = ws.expert_first_token_offset
        ids = _int32_ids(topk_ids, scratch, expert_map is not None)
        if not ids.is_contiguous() or ids.numel() < r:
            _raw_pointer(ids, tl.int32, r * ids.element_size())
        ep_map = None
        if expert_map is not None:
            if expert_map.device != x.device:
                raise NotImplementedError("native cross-device map access is undefined")
            ep_map = _raw_pointer(expert_map, tl.int32, n_expert * 4)
        if out.dtype == x.dtype and x.is_contiguous() and out.is_contiguous():
            # Contiguous inputs/outputs guarantee enough backing storage.
            # Reinterpret FP8 as bytes to preserve every payload bit without
            # repeated storage queries or floating-point conversions.
            if x.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                xp = triton.reinterpret(x, tl.uint8)
                yp = triton.reinterpret(out, tl.uint8)
            else:
                xp, yp = x, out
        else:
            bits = {1: tl.uint8, 2: tl.uint16, 4: tl.uint32}[x.element_size()]
            xp = _raw_pointer(x, bits, t * h * x.element_size())
            yp = _raw_pointer(out, bits, r * h * x.element_size())
        sorted_keys = scratch.permuted_experts_id if scratch is not None else None
        sorted_rows = scratch.sorted_row_idx if scratch is not None else None
        sort_keys = scratch.topk_ids_for_sort if scratch is not None else None
        scale = a1q_scale
        scale_result = None
        scale_input = scale_output = None
        s = 0
        scale_elem = 0
        scale_sign0 = -1
        scale_sign1 = -1
        if scale is not None and scale.ndim > 1:
            if scale.dtype in (torch.uint16, torch.uint32, torch.uint64):
                names = {
                    torch.uint16: "UInt16",
                    torch.uint32: "UInt32",
                    torch.uint64: "UInt64",
                }
                raise NotImplementedError(
                    f"\"index_cuda\" not implemented for '{names[scale.dtype]}'"
                )
            if scale.device != x.device:
                raise RuntimeError(
                    "indices should be either on cpu or on the same device as the indexed tensor"
                )
            s = prod(scale.shape[1:]) * scale.element_size()
            scale_elem = scale.element_size()
            signs = []
            if scale.is_complex():
                comp = scale_elem // 2
                if scale.is_neg():
                    signs.append(comp - 1)
                if scale.is_conj() != scale.is_neg():
                    signs.append(scale_elem - 1)
            elif scale.is_neg():
                signs.append(scale_elem - 1)
            if signs:
                scale_sign0 = signs[0]
                scale_sign1 = signs[1] if len(signs) > 1 else -1
            scale_input = _contiguous_scale_bytes(scale)
            scale_shape = (r, *scale.shape[1:])
            strides = (
                _scale_output_strides(tuple(scale.shape), scale.stride(), r)
                if scale.ndim > 2
                else None
            )
            if strides is None:
                scale = _empty_scale(scale_shape, None, scale.device, scale.dtype)
            else:
                result = torch.empty_strided(
                    scale_shape, strides, device=scale.device, dtype=scale.dtype
                )
                if result.is_contiguous():
                    scale = result
                else:
                    scale_result = result
                    scale = _empty_scale(scale_shape, None, scale.device, scale.dtype)
            scale_output = triton.reinterpret(scale, tl.uint8)
            if a1q_scale.shape[0] == 0 and r:
                raise IndexError("index is out of bounds for dimension with size 0")
            if a1q_scale.shape[0] < t and r and s:
                # Every expanded token is indexed, including clamped EP tails.
                # Native indexing skips bounds checks when the tail is empty,
                # except for an empty leading dimension (checked above).
                # Report the native failure without poisoning the CUDA context.
                raise torch.AcceleratorError(
                    "CUDA error: device-side assert triggered (scale index out of bounds)"
                )
        if r == 0:
            # Preserve native results without its zero-grid launch error flag.
            _empty_offsets[(triton.cdiv(local + 1, 256),)](off, local, 256)
            return (
                out,
                (scale_result.copy_(scale) if scale_result is not None else scale),
                off,
                inv,
                perm,
            )
        if _IS_ASCEND:
            _ascend_permute.launch(
                xp,
                yp,
                ids,
                ep_map,
                ws,
                scratch,
                scale_input,
                scale_output,
                rows=r,
                row_bytes=h * x.element_size(),
                scale_bytes=s,
                topk=k,
                experts=n_expert,
                local=local,
            )
            return (
                out,
                (scale_result.copy_(scale) if scale_result is not None else scale),
                off,
                inv,
                perm,
            )
        if r <= 2048 and h <= 8192 and s <= 8192:
            _fused[(max(r, local + 1),)](
                xp,
                scale_input,
                ids,
                ep_map,
                yp,
                scale_output,
                inv,
                perm,
                off,
                sorted_keys,
                sorted_rows,
                sort_keys,
                r,
                h,
                k,
                n_expert,
                local,
                expert_map is not None,
                s,
                triton.next_power_of_2(r),
                triton.next_power_of_2(max(h, 1)),
                triton.next_power_of_2(max(s, 1)),
                scale_elem,
                scale_sign0,
                scale_sign1,
            )
            return (
                out,
                (scale_result.copy_(scale) if scale_result is not None else scale),
                off,
                inv,
                perm,
            )
        bins = 2 * n_expert + 1 if expert_map is not None else n_expert + 1
        # GCU miscompiles the 16384-element masked INV store in the single-block
        # plan, so keep rows > 8192 on the partitioned planner.
        small = r <= 8192 or (direct and not _IS_ENFLAME)
        nb = triton.cdiv(r, 1024)
        _plan[(max(bins, local + 1) if small else bins, 1 if small else nb)](
            ids,
            ep_map,
            ws.counts if ws is not None else None,
            ws.rank if ws is not None else None,
            inv,
            perm,
            off,
            sorted_keys,
            sorted_rows,
            sort_keys,
            r,
            n_expert,
            local,
            nb,
            expert_map is not None,
            small,
            triton.next_power_of_2(r) if small else 1024,
        )
        if not small:
            n = bins * nb
            scan = 4096 if n > 32768 else triton.next_power_of_2(n)
            chunks = triton.cdiv(n, scan)
            _scan[(chunks,)](ws.counts, ws.prefix, ws.sums, n, scan)
            if chunks > 1:
                _scan[(1,)](
                    ws.sums,
                    ws.chunk_prefix,
                    ws.scan_total,
                    chunks,
                    triton.next_power_of_2(chunks),
                )
            if (
                expert_map is None
                and scratch is None
                and x.element_size() == 1
                and h >= 512
                and s == 0
            ):
                _maps_copy[lambda meta: (max(r, local + 1), triton.cdiv(h, meta["B"]))](
                    xp,
                    ids,
                    ws.rank,
                    ws.prefix,
                    ws.chunk_prefix,
                    inv,
                    perm,
                    off,
                    yp,
                    r,
                    h,
                    k,
                    n_expert,
                    local,
                    nb,
                    scan,
                    chunks > 1,
                )
                return (
                    out,
                    (scale_result.copy_(scale) if scale_result is not None else scale),
                    off,
                    inv,
                    perm,
                )
            _maps[lambda meta: (triton.cdiv(max(r, local + 1), meta["B"]),)](
                ids,
                ep_map,
                ws.rank,
                ws.prefix,
                ws.chunk_prefix,
                inv,
                perm,
                off,
                sorted_keys,
                sorted_rows,
                sort_keys,
                r,
                n_expert,
                local,
                nb,
                expert_map is not None,
                scan,
                chunks > 1,
            )
        if 0 < h <= 256 and s <= 128:
            _copy_narrow[
                lambda meta: (triton.cdiv(r, meta["B"] // triton.next_power_of_2(h)),)
            ](
                xp,
                scale_input,
                perm,
                yp,
                scale_output,
                r,
                h,
                k,
                s,
                scale_elem,
                scale_sign0,
                scale_sign1,
            )
        elif sparse:
            _sparse_copy[lambda meta: (meta["CTAS"],)](
                xp,
                perm,
                off,
                yp,
                r,
                h,
                k,
                local,
            )
        else:
            _copy[lambda meta: (r, max(1, triton.cdiv(h, meta["B"])))](
                xp,
                scale_input,
                perm,
                yp,
                scale_output,
                r,
                h,
                k,
                s,
                scale_elem,
                scale_sign0,
                scale_sign1,
            )
        return (
            out,
            (scale_result.copy_(scale) if scale_result is not None else scale),
            off,
            inv,
            perm,
        )


if _IS_ASCEND:
    from flaggems_vllm.runtime.backend._ascend.ops import moe_permute as _ascend_permute

    moe_permute = _ascend_permute.moe_permute
else:
    moe_permute = _moe_permute

__all__ = ["MoEPermuteScratch", "get_moe_permute_scratch", "moe_permute"]
