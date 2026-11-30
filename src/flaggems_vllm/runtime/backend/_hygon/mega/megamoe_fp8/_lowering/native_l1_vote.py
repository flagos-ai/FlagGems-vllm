# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""A per-macro agreement followed by native CTA barriers only at the three uniform L1 call sites."""
import re


def native_l1(ir, base):
    assert ";EXPERT_WAVE_M" in ir
    # cohort_init zeroes the 3 private barrier counters, one reserved word, twelve votes and one decision.
    old = "%first = icmp ult i32 %tid, 3"
    assert ir.count(old) == 1
    ir = ir.replace(old, "%first = icmp ult i32 %tid, 17")
    pat = r'(?m)^(  %[\w.]+ = )(?:tail )?call i32 asm sideeffect ";BW1101_VOTE", "[^"]+"\(i32 ([^,()]+), i32 ([^,()]+)\)([^\n]*)$'  # noqa: E501
    ir, n = re.subn(pat, r"\1call i32 @macro_vote(i32 %phys.tid, i32 \2, i32 \3)\4", ir)
    assert n == 1 and "BW1101_VOTE" not in ir, n
    helper = """define internal i32 @macro_vote(i32 %tid, i32 %ok, i32 %gen) alwaysinline convergent {
entry:
  %lane = and i32 %tid, 63
  %wave = lshr i32 %tid, 6
  %lead = icmp eq i32 %lane, 0
  %base = getelementptr i8, ptr addrspace(3) @global_smem, i32 VOTEBASE
  %myvote = getelementptr i32, ptr addrspace(3) %base, i32 %wave
  %negative = sub i32 0, %gen
  %good = icmp ne i32 %ok, 0
  %ballot = select i1 %good, i32 %gen, i32 %negative
  %in = icmp ult i32 %lane, 12
  %slot = select i1 %in, i32 %lane, i32 11
  %votes = getelementptr i32, ptr addrspace(3) %base, i32 %slot
  %decision = getelementptr i32, ptr addrspace(3) %base, i32 12
  %previous = sub i32 %gen, 1
  br i1 %lead, label %publish, label %poll
publish:
  store atomic volatile i32 %ballot, ptr addrspace(3) %myvote syncscope("workgroup") release, align 4
  br label %poll
poll:
  %i = phi i32 [ 0, %entry ], [ 0, %publish ], [ %j, %retry ]
  %local = load atomic volatile i32, ptr addrspace(3) %votes syncscope("workgroup") acquire, align 4
  %yes = icmp eq i32 %local, %gen
  %no = icmp eq i32 %local, %negative
  %mask = call i64 @llvm.amdgcn.ballot.i64(i1 %yes)
  %wrong = call i64 @llvm.amdgcn.ballot.i64(i1 %no)
  %all = icmp eq i64 %mask, -1
  %any = icmp ne i64 %wrong, 0
  %exhausted = icmp uge i32 %i, 8192
  %stop = or i1 %any, %exhausted
  %propose = or i1 %stop, %all
  %elect = and i1 %lead, %propose
  %choice = select i1 %all, i32 %gen, i32 %negative
  br i1 %elect, label %decide, label %read
decide:
  %result = cmpxchg volatile ptr addrspace(3) %decision, i32 %previous, i32 %choice
    syncscope("workgroup") acq_rel acquire
  br label %read
read:
  %answer = load atomic volatile i32, ptr addrspace(3) %decision syncscope("workgroup") acquire, align 4
  %broadcast = call i32 @llvm.amdgcn.readfirstlane(i32 %answer)
  %positive = icmp eq i32 %broadcast, %gen
  %fail = icmp eq i32 %broadcast, %negative
  %done = or i1 %positive, %fail
  br i1 %done, label %exit, label %retry
retry:
  %j = add i32 %i, 1
  br label %poll
exit:
  %val = zext i1 %positive to i32
  ret i32 %val
}
""".replace(
        "VOTEBASE", str(3 * base + 16)
    )
    if not re.search(r"declare [^\n]*@llvm\.amdgcn\.ballot\.i64\(", ir):
        helper += "declare i64 @llvm.amdgcn.ballot.i64(i1)\n"
    idx = ir.index("define internal void @cohort_init")
    from .physical_w1_ballot import physical_vote

    return physical_vote(ir[:idx] + helper + "\n" + ir[idx:])
