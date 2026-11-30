# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Publish twelve W1 ready bits and consume one hardware-barrier vote."""


def physical_vote(ir):
    a = ir.index("define internal i32 @macro_vote(")
    b = ir.index("\n}", a) + 2
    old = ir[a:b]
    assert (
        old.count("cmpxchg") == 1
        and old.count("8192") == 1
        and 'syncscope("workgroup")' in old
    )
    # Keep the twelve original per-wave slots. The physical CTA already rendezvous at each expert worker.
    base = next(line for line in old.splitlines() if "%base = getelementptr i8" in line)
    text = """define internal i32 @macro_vote(i32 %tid, i32 %ok, i32 %gen) alwaysinline convergent {
entry:
  %lane = and i32 %tid, 63
  %wave = lshr i32 %tid, 6
  %lead = icmp eq i32 %lane, 0
BASE
  %slot = getelementptr i32, ptr addrspace(3) %base, i32 %wave
  br i1 %lead, label %write_vote, label %join
write_vote:
  store atomic volatile i32 %ok, ptr addrspace(3) %slot syncscope("workgroup") release, align 4
  br label %join
join:
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  %col = urem i32 %lane, 12
  %where = getelementptr i32, ptr addrspace(3) %base, i32 %col
  %v = load atomic volatile i32, ptr addrspace(3) %where syncscope("workgroup") acquire, align 4
  %yes = icmp ne i32 %v, 0
  %bits = call i64 @llvm.amdgcn.ballot.i64(i1 %yes)
  %all = icmp eq i64 %bits, -1
  %r = zext i1 %all to i32
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  ret i32 %r
}""".replace(
        "BASE", base
    )
    return ir[:a] + text + ir[b:]
