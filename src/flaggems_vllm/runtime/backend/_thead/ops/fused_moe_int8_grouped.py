import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as _tle

    _HAS_TLE = True
except Exception:  # pragma: no cover
    _tle = None
    _HAS_TLE = False


@triton.jit
def gather_i8_kernel(src, dst, src_scale, dst_scale, sorted_ids, num_valid,
                     K: tl.constexpr, BLOCK_K: tl.constexpr, TOPK: tl.constexpr):
    row = tl.program_id(0)
    tid = tl.load(sorted_ids + row)
    valid = tid < num_valid
    tidx = tl.where(valid, tid // TOPK, 0)
    src_base = src + tidx * K
    dst_base = dst + row * K
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = (offs < K) & valid
        v = tl.load(src_base + offs, mask=mask, other=0)
        tl.store(dst_base + offs, v, mask=offs < K)
    s = tl.load(src_scale + tidx, mask=valid, other=0.0)
    tl.store(dst_scale + row, s)


@triton.jit
def group_gemm_i8_kernel(a_q, w, w_scale, a_scale, out, expert_ids, num_padded,
                         K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr,
                         BN: tl.constexpr, BK: tl.constexpr, USE_TLE: tl.constexpr,
                         EXPERT_RATIO: tl.constexpr, SWIZZLE_M: tl.constexpr):
    pid = tl.program_id(0)
    pid_m, pid_n = _swizzle_block_idx(pid, tl.cdiv(num_padded, BM), N // BN, SWIZZLE_M)
    if pid_m * BM >= num_padded:
        return
    e = tl.load(expert_ids + pid_m // EXPERT_RATIO).to(tl.int64)
    a_bp = tl.make_block_ptr(a_q + pid_m * BM * K, (BM, K), (K, 1), (0, 0), (BM, BK), (1, 0))
    b_bp = tl.make_block_ptr(w + e * N * K, (K, N), (1, K), (0, pid_n * BN), (BK, BN), (0, 1))
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for _ in range(0, K, BK):
        if USE_TLE:
            a = _tle.load(a_bp, is_async=True)
            b = _tle.load(b_bp, is_async=True)
        else:
            a = tl.load(a_bp)
            b = tl.load(b_bp)
        acc += tl.dot(a, b)
        a_bp = tl.advance(a_bp, (0, BK))
        b_bp = tl.advance(b_bp, (BK, 0))
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    as_row = tl.load(a_scale + rows)
    sc = tl.load(w_scale + e * N + cols)
    y = acc.to(tl.float32) * as_row[:, None] * sc[None, :]
    tl.store(out + rows[:, None] * N + cols[None, :], y.to(tl.bfloat16))


@triton.jit
def silu_mul_quant_i8_kernel(x, out, scale, I: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, I)
    g = tl.load(x + row * 2 * I + offs).to(tl.float32)
    u = tl.load(x + row * 2 * I + I + offs).to(tl.float32)
    act = (g / (1.0 + tl.exp(-g))) * u
    s = tl.maximum(tl.max(tl.abs(act)) / 127.0, 1e-8)
    q = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(act / s), -127.0), 127.0)
    tl.store(out + row * I + offs, q.to(tl.int8))
    tl.store(scale + row, s)


@triton.jit
def quant_per_token_i8_kernel(x, out, scale, N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    v = tl.load(x + row * N + offs).to(tl.float32)
    amax = tl.max(tl.abs(v))
    s = tl.maximum(amax / 127.0, 1e-8)
    q = tl.extra.cuda.libdevice.rint(v / s)
    q = tl.minimum(tl.maximum(q, -127.0), 127.0)
    tl.store(out + row * N + offs, q.to(tl.int8))
    tl.store(scale + row, s)


@triton.jit
def group_gemm2_i8_kernel(a_q, w2, w2_scale, a_scale, topk_weights, sorted_ids, out,
                          expert_ids, num_padded, num_valid,
                          K: tl.constexpr, H: tl.constexpr, BM: tl.constexpr,
                          BN: tl.constexpr, BK: tl.constexpr, TOPK: tl.constexpr,
                          USE_TLE: tl.constexpr, EXPERT_RATIO: tl.constexpr,
                          SWIZZLE_M: tl.constexpr):
    pid = tl.program_id(0)
    pid_m, pid_n = _swizzle_block_idx(pid, tl.cdiv(num_padded, BM), H // BN, SWIZZLE_M)
    if pid_m * BM >= num_padded:
        return
    e = tl.load(expert_ids + pid_m // EXPERT_RATIO).to(tl.int64)
    a_bp = tl.make_block_ptr(a_q + pid_m * BM * K, (BM, K), (K, 1), (0, 0), (BM, BK), (1, 0))
    b_bp = tl.make_block_ptr(w2 + e * H * K, (K, H), (1, K), (0, pid_n * BN), (BK, BN), (0, 1))
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for _ in range(0, K, BK):
        if USE_TLE:
            a = _tle.load(a_bp, is_async=True)
            b = _tle.load(b_bp, is_async=True)
        else:
            a = tl.load(a_bp)
            b = tl.load(b_bp)
        acc += tl.dot(a, b)
        a_bp = tl.advance(a_bp, (0, BK))
        b_bp = tl.advance(b_bp, (BK, 0))
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    tid = tl.load(sorted_ids + rows)
    valid = tid < num_valid
    tok = tl.where(valid, tid // TOPK, 0)
    slot = tl.where(valid, tid % TOPK, 0)
    as_row = tl.load(a_scale + rows)
    sc = tl.load(w2_scale + e * H + cols)
    w = tl.load(topk_weights + tok * TOPK + slot, mask=valid, other=0.0)
    y = acc.to(tl.float32) * as_row[:, None] * sc[None, :] * w[:, None]
    base = (tok * TOPK + slot)[:, None] * H
    tl.store(out + base + cols[None, :], y.to(tl.bfloat16), mask=valid[:, None])




@triton.jit
def group_gemm_i8_direct_kernel(a_q, w, w_scale, a_scale, sorted_ids, out, expert_ids,
                                num_padded, num_valid, K: tl.constexpr, N: tl.constexpr,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                                TOPK: tl.constexpr, USE_TLE: tl.constexpr,
                                EXPERT_RATIO: tl.constexpr, SWIZZLE_M: tl.constexpr):
    """First MoE GEMM reading A rows through the routed ids (no gather buffer)."""
    pid = tl.program_id(0)
    pid_m, pid_n = _swizzle_block_idx(pid, tl.cdiv(num_padded, BM), N // BN, SWIZZLE_M)
    if pid_m * BM >= num_padded:
        return
    e = tl.load(expert_ids + pid_m // EXPERT_RATIO).to(tl.int64)
    rows = pid_m * BM + tl.arange(0, BM)
    tid = tl.load(sorted_ids + rows)
    valid = tid < num_valid
    tok = tl.where(valid, tid // TOPK, 0)
    b_bp = tl.make_block_ptr(w + e * N * K, (K, N), (1, K), (0, pid_n * BN), (BK, BN), (0, 1))
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, K, BK):
        a = tl.load(a_q + tok[:, None] * K + (k + tl.arange(0, BK))[None, :],
                    mask=valid[:, None], other=0)
        if USE_TLE:
            b = _tle.load(b_bp, is_async=True)
        else:
            b = tl.load(b_bp)
        acc += tl.dot(a, b)
        b_bp = tl.advance(b_bp, (BK, 0))
    cols = pid_n * BN + tl.arange(0, BN)
    as_row = tl.load(a_scale + tok, mask=valid, other=0.0)
    sc = tl.load(w_scale + e * N + cols)
    y = acc.to(tl.float32) * as_row[:, None] * sc[None, :]
    tl.store(out + rows[:, None] * N + cols[None, :], y.to(tl.bfloat16))



@triton.jit
def _swizzle_block_idx(pid, num_m_blocks, num_n_blocks, GROUP_M: tl.constexpr):
    """Map a linear CTA id to (m, n) with GROUP_M m-blocks per n group (L2 reuse)."""
    blocks_per_group = num_n_blocks * GROUP_M
    group = pid // blocks_per_group
    first_m = group * GROUP_M
    in_group = pid % blocks_per_group
    m_in_group = tl.minimum(num_m_blocks - first_m, GROUP_M)
    m_block = first_m + (in_group % m_in_group)
    n_block = in_group // m_in_group
    return m_block, n_block

def run_int8_grouped(a_q, a_scale, w1, w1_scale, w2, w2_scale, topk_weights,
                     sorted_token_ids, expert_ids, num_tokens_post_padded,
                     num_valid_tokens, top_k, out, cfg, use_tle, align_bm=128):
    num_tokens, K = a_q.shape
    E, N1, _ = w1.shape
    H = w2.shape[1]
    I = N1 // 2
    BM = cfg["BLOCK_SIZE_M"]
    padded = int(num_tokens_post_padded.item())
    padded = ((padded + BM - 1) // BM) * BM
    expert_ratio = align_bm // BM if align_bm >= BM else 1
    num_valid = num_tokens * top_k
    dev = a_q.device
    bn1 = cfg["BLOCK_SIZE_N1"]
    bk1 = cfg["BLOCK_SIZE_K1"]
    bn2 = cfg["BLOCK_SIZE_N2"]
    bk2 = cfg["BLOCK_SIZE_K2"]
    swizzle = cfg.get("SWIZZLE_M", 2)

    gate_up = torch.empty((padded, N1), dtype=torch.bfloat16, device=dev)
    if cfg.get("DIRECT_A", False):
        # Narrow experts: read A through the routed ids instead of materializing
        # the gathered copy (saves a padded x K round trip).
        group_gemm_i8_direct_kernel[((padded // BM) * (N1 // bn1),)](
            a_q, w1, w1_scale, a_scale, sorted_token_ids, gate_up, expert_ids,
            padded, num_valid, K, N1, BM, bn1, bk1, top_k, use_tle, expert_ratio,
            swizzle, num_warps=cfg["WARPS1"], num_stages=cfg.get("STAGES1", 4))
    else:
        a_g = torch.empty((padded, K), dtype=torch.int8, device=dev)
        as_g = torch.empty((padded,), dtype=torch.float32, device=dev)
        gather_i8_kernel[(padded,)](a_q, a_g, a_scale, as_g, sorted_token_ids, num_valid,
                                    K, cfg["BLOCK_K_GATHER"], top_k, num_warps=4, num_stages=2)
        group_gemm_i8_kernel[((padded // BM) * (N1 // bn1),)](
            a_g, w1, w1_scale, as_g, gate_up, expert_ids, padded, K, N1, BM,
            bn1, bk1, use_tle, expert_ratio, swizzle,
            num_warps=cfg["WARPS1"], num_stages=cfg.get("STAGES1", 4))

    act_q = torch.empty((padded, I), dtype=torch.int8, device=dev)
    act_s = torch.empty((padded,), dtype=torch.float32, device=dev)
    silu_mul_quant_i8_kernel[(padded,)](gate_up, act_q, act_s, I, num_warps=4, num_stages=2)
    group_gemm2_i8_kernel[((padded // BM) * (H // bn2),)](
        act_q, w2, w2_scale, act_s, topk_weights, sorted_token_ids, out, expert_ids,
        padded, num_valid, I, H, BM, bn2, bk2, top_k, use_tle, expert_ratio, swizzle,
        num_warps=cfg["WARPS2"], num_stages=cfg.get("STAGES2", 4))
    return out
