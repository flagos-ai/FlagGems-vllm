# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Only for the flagged gfx938 long-prefill fused kernel. One hardware CTA hosts three dot cohorts."""
import re

from .cohort_private import private_barriers


def translate(ir, meta):
    if (
        "define amdgpu_kernel void @fused(" not in ir
        or '"amdgpu-flat-work-group-size"="1,256"' not in ir
    ):
        return ir
    assert ir.count("define amdgpu_kernel") == 1
    base = int(meta["shared"])
    assert 0 < base <= 16384 and base % 16 == 0, base
    base = 16384
    start = ir.index("define amdgpu_kernel void @fused(")
    signature, kernel = ir[start:].split("\n", 1)
    main, tail = kernel.split("\n}", 1)
    ptr = "ptr addrspace(3) @global_smem"
    assert "@global_smem" in main
    constants = {}

    def address(match):
        ty, n = match.groups()
        key = (ty, n)
        if key not in constants:
            constants[key] = f"%cohort.addr{len(constants)}"
        return constants[key]

    main = re.sub(
        r"getelementptr (?:inbounds )?\((i\d+), ptr addrspace\(3\) @global_smem, i32 (\d+)\)",
        address,
        main,
    )
    main = main.replace(ptr, "ptr addrspace(3) %cohort.lds")
    assert "@global_smem" not in main
    virtual = """  %phys.tid = tail call i32 @llvm.amdgcn.workitem.id.x()
  %phys.group = tail call i32 @llvm.amdgcn.workgroup.id.x()
  %cohort = lshr i32 %phys.tid, 8
  %cohort.offset = mul i32 %cohort, BASE
  %cohort.lds = getelementptr i8, ptr addrspace(3) @global_smem, i32 %cohort.offset
  %virtual.group = mul i32 %phys.group, 3
""".replace(
        "BASE", str(base)
    )
    for (ty, n), name in constants.items():
        virtual += (
            f"  {name} = getelementptr {ty}, ptr addrspace(3) %cohort.lds, i32 {n}\n"
        )
    for intrinsic, value in [
        ("workitem", "and i32 %phys.tid, 255"),
        ("workgroup", "add i32 %virtual.group, %cohort"),
    ]:
        pattern = (
            r"(?m)^  (%[\w.]+) = (?:tail )?call i32 @llvm.amdgcn."
            + intrinsic
            + r".id.x\(\)[^\n]*"
        )
        main, n = re.subn(pattern, r"  \1 = " + value, main)
        assert n == 1, (intrinsic, n)
    errarg = re.findall(r"ptr addrspace\(1\)[^,)]* (%\d+)", signature)
    assert len(errarg) >= 36 and errarg[24] == "%24"
    assert main.count("call void @llvm.amdgcn.s.barrier()") == main.count(
        "tail call void @llvm.amdgcn.s.barrier()"
    )
    assert not re.search(r'asm[^\n"]*"[^"]*\bs_barrier\b', main)
    result = ir[:start] + signature + "\n" + virtual + main + "\n}" + tail
    result = private_barriers(result, errarg[24], 3 * base)
    result = result.replace(
        '"amdgpu-flat-work-group-size"="1,256"',
        '"amdgpu-flat-work-group-size"="768,768"',
    )
    from .native_l1_vote import native_l1

    result = native_l1(result, base)
    assert 3 * base + 80 == 49232 and ";EXPERT_WAVE_M" in result
    result = result.replace("s_nop 0 ;PUBLIC_SCALE_JOIN", "s_barrier")
    from .native_l2_barriers import lower

    result = lower(result)
    from .physical_tile_ready import lower as tile_ready

    result = tile_ready(result)
    assert 3 * base + 80 + 3 * 128 * 4 == 50768
    meta["shared"] = 50824
    meta["num_warps"] = 12
    return result
