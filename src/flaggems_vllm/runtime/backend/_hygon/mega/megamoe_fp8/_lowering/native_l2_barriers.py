# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Link two math cohorts and one barrier-mirroring cohort for public HT L2."""
import ast
import re
from pathlib import Path


def lower(ir):
    loc = dict(re.findall(r"(?m)^!(\d+) = (.*)$", ir))
    src = (Path(__file__).parent.parent / "cta_v2.py").read_text()
    calls = {
        node.lineno: node.end_lineno
        for node in ast.walk(ast.parse(src))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_l2"
        and any(
            arg.arg == "PUBLIC"
            and isinstance(arg.value, ast.Constant)
            and arg.value.value is True
            for arg in node.keywords
        )
    }
    assert len(calls) == 3, calls
    seen = {i: 0 for i in calls}
    caller_lines = set()

    def barrier(m):
        dbg = m[1]
        outer = 0
        while dbg:
            entry = loc[dbg]
            outer = int(re.search(r"line: (\d+)", entry)[1])
            inline = re.search(r"inlinedAt: !(\d+)", entry)
            dbg = inline[1] if inline else None
        caller_lines.add(outer)
        call_start = next(
            (start for start, end in calls.items() if start <= outer <= end), None
        )
        if call_start is None:
            return m[0]
        seen[call_start] += 1
        return (
            "  call void @l2_math_barrier(ptr addrspace(5) %l2.ordinal), !dbg !" + m[1]
        )

    ir = re.sub(
        r"(?m)^  call void @cohort_wait\(i32 %phys.tid, ptr addrspace\(1\) %24\), !dbg !(\d+)",
        barrier,
        ir,
    )
    assert min(seen.values()) >= 1, (seen, sorted(caller_lines))
    anchor = "  %phys.tid = tail call"
    assert ir.count(anchor) == 1
    ir = ir.replace(
        anchor, "  %l2.ordinal = alloca i32, align 4, addrspace(5)\n" + anchor
    )
    for tag, sub in [
        (
            "VOTE",
            "@l2_native_vote(i32 %phys.tid, i32 VALUE, ptr addrspace(5) %l2.ordinal)",
        ),
        ("ACTIVE", "@l2_math_end(i32 %phys.tid, ptr addrspace(5) %l2.ordinal)"),
        ("SHADOW", "@l2_shadow()"),
        ("JOIN", "@l2_join()"),
    ]:
        marker = "BW1101_L2_" + tag
        pat = (
            r'(?m)^(  (?:%[\w.]+ = )?)(?:tail )?call i32 asm sideeffect ";'
            + marker
            + r'", "[^"]+"\(i32 ([^,()]+)\)([^\n]*)$'
        )
        ir, n = re.subn(
            pat, lambda m: m[1] + "call i32 " + sub.replace("VALUE", m[2]) + m[3], ir
        )
        assert n == 1 and marker not in ir, (marker, n)
    helper = """define internal i32 @l2_native_vote(i32 %tid, i32 %ready, ptr addrspace(5) %ord)
    alwaysinline convergent {
entry:
  store i32 0, ptr addrspace(5) %ord, align 4
  %lane = and i32 %tid, 63
  %wave = lshr i32 %tid, 6
  %leader = icmp eq i32 %lane, 0
  %w0 = icmp eq i32 %tid, 0
  %base = getelementptr i8, ptr addrspace(3) @global_smem, i32 50768
  %stop = getelementptr i32, ptr addrspace(3) %base, i32 12
  br i1 %w0, label %reset, label %ballot
reset:
  store atomic volatile i32 0, ptr addrspace(3) %stop syncscope("workgroup") release, align 4
  br label %ballot
ballot:
  br i1 %leader, label %vote, label %bar
vote:
  %my = getelementptr i32, ptr addrspace(3) %base, i32 %wave
  store atomic volatile i32 %ready, ptr addrspace(3) %my syncscope("workgroup") release, align 4
  br label %bar
bar:
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  %index = urem i32 %lane, 12
  %peer = getelementptr i32, ptr addrspace(3) %base, i32 %index
  %v = load atomic volatile i32, ptr addrspace(3) %peer syncscope("workgroup") acquire, align 4
  %ok = icmp ne i32 %v, 0
  %mask = call i64 @llvm.amdgcn.ballot.i64(i1 %ok)
  %all = icmp eq i64 %mask, -1
  %value = zext i1 %all to i32
  ret i32 %value
}
define internal void @l2_math_barrier(ptr addrspace(5) %ord) alwaysinline convergent {
  %n = load i32, ptr addrspace(5) %ord, align 4
  %next = add i32 %n, 1
  store i32 %next, ptr addrspace(5) %ord, align 4
  call void @llvm.amdgcn.s.barrier()
  ret void
}
define internal i32 @l2_math_end(i32 %tid, ptr addrspace(5) %ord) alwaysinline convergent {
entry:
  %lead = icmp eq i32 %tid, 0
  br i1 %lead, label %signal, label %drain
signal:
  %n = load i32, ptr addrspace(5) %ord, align 4
  %end = add i32 %n, 1
  %ptr = getelementptr i8, ptr addrspace(3) @global_smem, i32 50816
  store atomic volatile i32 %end, ptr addrspace(3) %ptr syncscope("workgroup") release, align 4
  br label %drain
drain:
  call void asm sideeffect "s_waitcnt vmcnt(0) lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  ret i32 0
}
define internal i32 @l2_shadow() alwaysinline convergent {
entry:
  %ptr = getelementptr i8, ptr addrspace(3) @global_smem, i32 50816
  br label %watch
watch:
  %ordinal = phi i32 [ 1, %entry ], [ %next, %watch ]
  call void @llvm.amdgcn.s.barrier()
  %stamp = load atomic volatile i32, ptr addrspace(3) %ptr syncscope("workgroup") acquire, align 4
  %n = call i32 @llvm.amdgcn.readfirstlane(i32 %stamp)
  %complete = icmp eq i32 %n, %ordinal
  %next = add i32 %ordinal, 1
  br i1 %complete, label %done, label %watch
done:
  ret i32 0
}
define internal i32 @l2_join() alwaysinline convergent {
  call void @llvm.amdgcn.s.barrier()
  ret i32 0
}
"""
    return ir + "\n" + helper
