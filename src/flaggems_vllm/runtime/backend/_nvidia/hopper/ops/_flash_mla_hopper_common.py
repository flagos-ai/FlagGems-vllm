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

"""Shared NVIDIA Hopper (SM90) helpers and inline PTX for FlashMLA kernels."""

import torch
import triton.language as tl
from triton import knobs

from flaggems_vllm.ops.flash_mla_with_kvcache_model1 import BLOCK_HEADS, FULL_HEAD_DIM
from flaggems_vllm.utils.device_info import get_device_capability

_num_sms_cache: dict[int, int] = {}
_is_hopper_cache: bool | None = None
_scratch_pool: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def is_hopper() -> bool:
    global _is_hopper_cache
    if _is_hopper_cache is None:
        major, _ = get_device_capability()
        _is_hopper_cache = major == 9
    return _is_hopper_cache


def is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def hooks_empty() -> bool:
    enter = knobs.runtime.launch_enter_hook
    exit_ = knobs.runtime.launch_exit_hook
    enter_empty = enter is None or (
        isinstance(enter, knobs.HookChain) and not enter.calls
    )
    exit_empty = exit_ is None or (
        isinstance(exit_, knobs.HookChain) and not exit_.calls
    )
    return enter_empty and exit_empty


def get_num_sms(dev_idx: int) -> int:
    n = _num_sms_cache.get(dev_idx)
    if n is None:
        n = torch.cuda.get_device_properties(dev_idx).multi_processor_count
        _num_sms_cache[dev_idx] = n
    return n


def get_scratch(
    device: torch.device, dev_idx: int, grid_ctas: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.cuda.is_current_stream_capturing():
        o_part = torch.empty(
            grid_ctas,
            2,
            BLOCK_HEADS.value,
            FULL_HEAD_DIM.value,
            dtype=torch.float32,
            device=device,
        )
        lse_part = torch.empty(
            grid_ctas, 2, BLOCK_HEADS.value, dtype=torch.float32, device=device
        )
        return o_part, lse_part
    entry = _scratch_pool.get(dev_idx)
    if entry is None or entry[0].shape[0] < grid_ctas:
        cap = max(grid_ctas, get_num_sms(dev_idx))
        o_part = torch.empty(
            cap,
            2,
            BLOCK_HEADS.value,
            FULL_HEAD_DIM.value,
            dtype=torch.float32,
            device=device,
        )
        lse_part = torch.empty(
            cap, 2, BLOCK_HEADS.value, dtype=torch.float32, device=device
        )
        entry = (o_part, lse_part)
        _scratch_pool[dev_idx] = entry
    return entry


def make_direct_prefix(compiled):
    launcher = compiled.run
    if (
        launcher.global_scratch_size == 0
        and launcher.profile_scratch_size == 0
        and launcher.launch_cooperative_grid is False
    ):
        return (
            launcher.launch,
            (
                compiled.function,
                False,
                launcher.launch_pdl,
                None,
                None,
                compiled.packed_metadata,
                None,
                None,
                None,
            ),
        )
    return None, None


# Hopper Programmatic Dependent Launch (PDL) primitives: emit PREEXIT in the
# primary split-KV kernel and wait in the dependent combine kernel so launch
# latency and prologue work overlap across the kernel boundary.
GDC_LAUNCH_DEPENDENTS_ASM = tl.constexpr(
    """{
    griddepcontrol.launch_dependents;
    mov.u32 $0, 0;
}"""
)

GDC_WAIT_ASM = tl.constexpr(
    """{
    griddepcontrol.wait;
    mov.u32 $0, 0;
}"""
)


def build_cvt4_prmt_store(
    v0: str, v1: str, v2: str, v3: str, sc_reg: str, s1: str, dst_off: int
) -> str:
    # Branchless bit-exact E4M3 -> BF16*2^-120 via prmt+shr+and+lop3 followed by
    # a single mul.rn.bf16x2 and 0-way bank-conflict 128B-swizzled st.shared.v4.
    # Lanes 4..7 swap (v0,v1) <-> (v2,v3) in place via f0/f2 and write s1=sA^16
    # first so lanes 0..3 hit even 16B banks while lanes 4..7 hit odd 16B banks
    # with zero extra live registers.
    return f"""    selp.b32 f0, {v2}, {v0}, p_hi4; selp.b32 f2, {v3}, {v1}, p_hi4;
    prmt.b32 f1, f0, 0, 0x3424; prmt.b32 f0, f0, 0, 0x1404;
    prmt.b32 f3, f2, 0, 0x3424; prmt.b32 f2, f2, 0, 0x1404;
    shr.b32 t0, f0, 4; shr.b32 t1, f1, 4;
    and.b32 t0, t0, 0x07F007F0; and.b32 t1, t1, 0x07F007F0;
    lop3.b32 f0, f0, t0, 0x80008000, 0xEC; lop3.b32 f1, f1, t1, 0x80008000, 0xEC;
    shr.b32 t0, f2, 4; shr.b32 t1, f3, 4;
    and.b32 t0, t0, 0x07F007F0; and.b32 t1, t1, 0x07F007F0;
    lop3.b32 f2, f2, t0, 0x80008000, 0xEC; lop3.b32 f3, f3, t1, 0x80008000, 0xEC;
    mul.rn.bf16x2 f0, f0, {sc_reg}; mul.rn.bf16x2 f1, f1, {sc_reg};
    mul.rn.bf16x2 f2, f2, {sc_reg}; mul.rn.bf16x2 f3, f3, {sc_reg};
    st.shared.v4.b32 [{s1} + {dst_off}], {{f0, f1, f2, f3}};
    selp.b32 f0, {v0}, {v2}, p_hi4; selp.b32 f2, {v1}, {v3}, p_hi4;
    prmt.b32 f1, f0, 0, 0x3424; prmt.b32 f0, f0, 0, 0x1404;
    prmt.b32 f3, f2, 0, 0x3424; prmt.b32 f2, f2, 0, 0x1404;
    shr.b32 t0, f0, 4; shr.b32 t1, f1, 4;
    and.b32 t0, t0, 0x07F007F0; and.b32 t1, t1, 0x07F007F0;
    lop3.b32 f0, f0, t0, 0x80008000, 0xEC; lop3.b32 f1, f1, t1, 0x80008000, 0xEC;
    shr.b32 t0, f2, 4; shr.b32 t1, f3, 4;
    and.b32 t0, t0, 0x07F007F0; and.b32 t1, t1, 0x07F007F0;
    lop3.b32 f2, f2, t0, 0x80008000, 0xEC; lop3.b32 f3, f3, t1, 0x80008000, 0xEC;
    mul.rn.bf16x2 f0, f0, {sc_reg}; mul.rn.bf16x2 f1, f1, {sc_reg};
    mul.rn.bf16x2 f2, f2, {sc_reg}; mul.rn.bf16x2 f3, f3, {sc_reg};
    xor.b32 t0, {s1}, 16;
    st.shared.v4.b32 [t0 + {dst_off}], {{f0, f1, f2, f3}};"""


# 8-warp (256 threads) 128B-swizzled 64x576 BF16 Q loader: 72 KB
# (64 KB into q_nope + 8 KB into q_rope, 1152 bytes/row).
LOAD_Q_576_ASM_8W = tl.constexpr(
    """{
    .reg .u32 t, r, lane8, r7, sw, sn0, sn1, sr0, sr1, goff;
    .reg .u64 gsrc0, gsrc1, loff64;
    mov.u32 t, %tid.x;
    shr.u32 r, t, 3;
    and.b32 lane8, t, 7;
    and.b32 r7, r, 7;
    xor.b32 sw, lane8, r7;
    shl.b32 sw, sw, 4;
    shl.b32 sn0, r, 7;
    add.u32 sn0, sn0, sw;
    add.u32 sr0, sn0, $3;
    add.u32 sr1, sr0, 4096;
    add.u32 sn0, sn0, $2;
    add.u32 sn1, sn0, 4096;
    mul.wide.u32 gsrc0, r, 1152;
    add.u64 gsrc0, gsrc0, $1;
    shl.b32 goff, lane8, 4;
    cvt.u64.u32 loff64, goff;
    add.u64 gsrc0, gsrc0, loff64;
    add.u64 gsrc1, gsrc0, 36864;
    cp.async.cg.shared.global.L2::128B [sn0 + 0],     [gsrc0 + 0],    16;
    cp.async.cg.shared.global.L2::128B [sn0 + 8192],  [gsrc0 + 128],  16;
    cp.async.cg.shared.global.L2::128B [sn0 + 16384], [gsrc0 + 256],  16;
    cp.async.cg.shared.global.L2::128B [sn0 + 24576], [gsrc0 + 384],  16;
    cp.async.cg.shared.global.L2::128B [sn0 + 32768], [gsrc0 + 512],  16;
    cp.async.cg.shared.global.L2::128B [sn0 + 40960], [gsrc0 + 640],  16;
    cp.async.cg.shared.global.L2::128B [sn0 + 49152], [gsrc0 + 768],  16;
    cp.async.cg.shared.global.L2::128B [sn0 + 57344], [gsrc0 + 896],  16;
    cp.async.cg.shared.global.L2::128B [sr0 + 0],     [gsrc0 + 1024], 16;
    cp.async.cg.shared.global.L2::128B [sn1 + 0],     [gsrc1 + 0],    16;
    cp.async.cg.shared.global.L2::128B [sn1 + 8192],  [gsrc1 + 128],  16;
    cp.async.cg.shared.global.L2::128B [sn1 + 16384], [gsrc1 + 256],  16;
    cp.async.cg.shared.global.L2::128B [sn1 + 24576], [gsrc1 + 384],  16;
    cp.async.cg.shared.global.L2::128B [sn1 + 32768], [gsrc1 + 512],  16;
    cp.async.cg.shared.global.L2::128B [sn1 + 40960], [gsrc1 + 640],  16;
    cp.async.cg.shared.global.L2::128B [sn1 + 49152], [gsrc1 + 768],  16;
    cp.async.cg.shared.global.L2::128B [sn1 + 57344], [gsrc1 + 896],  16;
    cp.async.cg.shared.global.L2::128B [sr1 + 0],     [gsrc1 + 1024], 16;
    cp.async.commit_group;
    mov.u32 $0, 0;
}"""
)


def _build_store_o_half_asm(bar_id: int, smem_half_off: int, glob_half_off: int) -> str:
    # 4-warp (128-thread) 128B-swizzled SMEM [64, 256] BF16 -> pipelined
    # coalesced 128B streaming STG.E.128 into global [64, 512] BF16 (reusing
    # q SMEM with 0 extra bytes; consumers write via hardware stmatrix).
    ops = []
    for w in range(4):
        if w > 0:
            ops.append("    add.u64 g, g, 16384;")
        b = w * 2048
        ops.append(
            f"""    ld.shared.v4.b32 {{v0, v1, v2, v3}}, [s0 + {b}];
    ld.shared.v4.b32 {{w0, w1, w2, w3}}, [s0 + {b + 8192}];
    st.global.cs.v4.b32 [g + 0], {{v0, v1, v2, v3}};
    ld.shared.v4.b32 {{v0, v1, v2, v3}}, [s0 + {b + 16384}];
    st.global.cs.v4.b32 [g + 128], {{w0, w1, w2, w3}};
    ld.shared.v4.b32 {{w0, w1, w2, w3}}, [s0 + {b + 24576}];
    st.global.cs.v4.b32 [g + 256], {{v0, v1, v2, v3}};
    st.global.cs.v4.b32 [g + 384], {{w0, w1, w2, w3}};"""
        )
    return (
        f"""{{
    .reg .u32 t, r, lane8, r7, sw, s0, loff;
    .reg .b32 v0, v1, v2, v3, w0, w1, w2, w3;
    .reg .u64 g, loff64;
    bar.sync {bar_id}, 128;
    mov.u32 t, %tid.x;
    and.b32 t, t, 127;
    shr.u32 r, t, 3;
    and.b32 lane8, t, 7;
    and.b32 r7, r, 7;
    xor.b32 sw, lane8, r7;
    shl.b32 sw, sw, 4;
    shl.b32 s0, r, 7;
    add.u32 s0, s0, sw;
    add.u32 s0, s0, $2;
    add.u32 s0, s0, {smem_half_off};
    mul.wide.u32 g, r, 1024;
    add.u64 g, g, $1;
    shl.b32 loff, lane8, 4;
    cvt.u64.u32 loff64, loff;
    add.u64 g, g, loff64;
    add.u64 g, g, {glob_half_off};
"""
        + "\n".join(ops)
        + f"""
    bar.sync {bar_id}, 128;
    mov.u32 $0, 0;
}}"""
    )


STORE_O_C0_ASM_4W = tl.constexpr(_build_store_o_half_asm(13, 0, 0))
STORE_O_C1_ASM_4W = tl.constexpr(_build_store_o_half_asm(14, 32768, 512))
