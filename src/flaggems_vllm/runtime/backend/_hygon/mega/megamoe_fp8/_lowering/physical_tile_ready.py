# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Lower a block-uniform ready test to one physical CTA observer and a bounded LDS publication."""
import re


def lower(ir):
    pat = r'(?m)^(  %[\w.]+ = )(?:tail )?call i32 asm sideeffect ";V2_TILE_READY", "[^"]+"\(i64 ([^,()]+), i32 ([^,()]+), i32 ([^,()]+)\)([^\n]*)$'  # noqa: E501
    seen = 0
    for marker, generation in (
        ("V2_TILE_READY", "false"),
        ("V2_RING_GENERATION", "true"),
    ):

        def call(match):
            lhs, address, want, limit, metadata = match.groups()
            return f"{lhs}call i32 @tile_ready(i32 %phys.tid, i64 {address}, i32 {want}, i32 {limit}, i1 {generation}){metadata}"  # noqa: E501

        ir, count = re.subn(pat.replace("V2_TILE_READY", marker), call, ir)
        seen += count
        assert ";" + marker not in ir
    assert seen >= 2, seen
    a = ir.index("define internal i32 @macro_vote(")
    b = ir.index("\n}", a) + 2
    assert "store atomic volatile" in ir[a:b]
    ir = (
        ir[:a]
        + """define internal i32 @macro_vote(i32 %tid, i32 %ok, i32 %gen) alwaysinline convergent {
  ret i32 %ok
}"""
        + ir[b:]
    )
    return (
        ir
        + """
define internal i32 @tile_ready(i32 %tid, i64 %rawptr, i32 %want, i32 %limit, i1 %generation) alwaysinline convergent {
entry:
  %lead = icmp eq i32 %tid, 0
  %source = inttoptr i64 %rawptr to ptr addrspace(1)
  %slot = getelementptr i8, ptr addrspace(3) @global_smem, i32 50820
  br i1 %lead, label %observe, label %join
observe:
  %attempt = phi i32 [ 0, %entry ], [ %next, %spin ]
  %observed = load atomic volatile i32, ptr addrspace(1) %source syncscope("agent") acquire, align 4
  %exact = icmp eq i32 %observed, %want
  %advanced = icmp uge i32 %observed, %want
  %yes = select i1 %generation, i1 %advanced, i1 %exact
  %over = icmp uge i32 %attempt, %limit
  %finish = or i1 %yes, %over
  %next = add i32 %attempt, 1
  br i1 %finish, label %publish, label %spin
spin:
  call void asm sideeffect "s_sleep 1", "~{memory}"()
  br label %observe
publish:
  %value = zext i1 %yes to i32
  store atomic volatile i32 %value, ptr addrspace(3) %slot syncscope("workgroup") release, align 4
  br label %join
join:
  call void asm sideeffect "s_waitcnt vmcnt(0) lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  %bit = load atomic volatile i32, ptr addrspace(3) %slot syncscope("workgroup") acquire, align 4
  %answer = call i32 @llvm.amdgcn.readfirstlane(i32 %bit)
  fence syncscope("agent") acquire
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  ret i32 %answer
}
"""
    )
