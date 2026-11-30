# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Private four-wave rendezvous; one initialized LDS counter per cohort, with a bounded error path."""
import re


def private_barriers(ir, error_argument, shared_region):
    assert ir.count("@global_smem = external") == 1
    h = "tail call void @llvm.amdgcn.s.barrier()"
    assert ir.count(h) >= 2
    # Sixteen bytes above the three private regions are reserved by the launcher.
    ir = ir.replace(
        h, f"call void @cohort_wait(i32 %phys.tid, ptr addrspace(1) {error_argument})"
    )
    anchor = "  %cohort = lshr i32 %phys.tid, 8"
    assert ir.count(anchor) == 1
    ir = ir.replace(anchor, "  call void @cohort_init(i32 %phys.tid)\n" + anchor)
    helper = """define internal void @cohort_init(i32 %tid) alwaysinline convergent {
entry:
  %first = icmp ult i32 %tid, 3
  br i1 %first, label %init, label %bar
init:
  %offs = shl i32 %tid, 2
  %address = add i32 %offs, REGION
  %ptr = getelementptr i8, ptr addrspace(3) @global_smem, i32 %address
  store atomic volatile i32 0, ptr addrspace(3) %ptr syncscope("workgroup") release, align 4
  br label %bar
bar:
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  ret void
}

define internal void @cohort_wait(i32 %tid, ptr addrspace(1) %error) alwaysinline convergent {
entry:
  %group = lshr i32 %tid, 8
  %lane = and i32 %tid, 63
  %lead = icmp eq i32 %lane, 0
  %offset = shl i32 %group, 2
  %address = add i32 %offset, REGION
  %ptr = getelementptr i8, ptr addrspace(3) @global_smem, i32 %address
  call void asm sideeffect "s_waitcnt vmcnt(0) lgkmcnt(0)", "~{memory}"()
  fence syncscope("agent") seq_cst
  br i1 %lead, label %raise, label %join
raise:
  %prior = atomicrmw volatile add ptr addrspace(3) %ptr, i32 1 syncscope("workgroup") acq_rel
  br label %join
join:
  %reply = phi i32 [ 0, %entry ], [ %prior, %raise ]
  %arrival = call i32 @llvm.amdgcn.readfirstlane(i32 %reply)
  %floor = and i32 %arrival, -4
  %target = add i32 %floor, 4
  br label %poll
poll:
  %t = phi i32 [ 0, %join ], [ %next, %miss ]
  %raw = load atomic volatile i32, ptr addrspace(3) %ptr syncscope("workgroup") acquire, align 4
  %value = call i32 @llvm.amdgcn.readfirstlane(i32 %raw)
  %ready = icmp uge i32 %value, %target
  br i1 %ready, label %finish, label %miss
miss:
  %next = add nuw i32 %t, 1
  %timeout = icmp eq i32 %next, 32768
  br i1 %timeout, label %failed, label %poll
failed:
  %write = atomicrmw volatile or ptr addrspace(1) %error, i32 16384 syncscope("agent") monotonic
  br label %finish
finish:
  fence syncscope("agent") seq_cst
  ret void
}

""".replace(
        "REGION", str(shared_region)
    )
    pos = ir.index("declare ", ir.index("define amdgpu_kernel"))
    if not re.search(r"declare [^\n]+ @llvm\.amdgcn\.readfirstlane\(", ir):
        helper += "declare i32 @llvm.amdgcn.readfirstlane(i32)\n"
    return ir[:pos] + helper + ir[pos:]
