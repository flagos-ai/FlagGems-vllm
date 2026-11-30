# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Physical gfx938 768-thread CTA, 8 Triton math waves and 4 companion waves at collectives."""
import re
from pathlib import Path


def shadow(ir, meta):
    if "V2_SHORT_SHADOW" not in ir:
        return ir
    assert '"amdgpu-flat-work-group-size"="1,512"' in ir and meta["num_warps"] == 8
    assert ir.count("define amdgpu_kernel") == 1 and "@global_smem = external" in ir
    base = (int(meta["shared"]) + 3) // 4 * 4
    assert base + 4 <= 65536, (base, meta)
    start = ir.index("define amdgpu_kernel void @fused(")
    end = ir.index("\n}", start) + 2
    signature, body = ir[start:end].split("\n", 1)
    assert (
        signature.endswith("{")
        and body.count("ret void") >= 1
        and body.count("call void @llvm.amdgcn.s.barrier()") >= 4
    )
    assert base + 4 <= 32768, base
    # The stock eight waves retain original IDs, tiling, memory orders, exits and full dataflow.
    next_id = iter(range(10000))

    def bump(match):
        n = next(next_id)
        prefix = "%ll.iter." + str(n)
        return (
            match[0]
            + "\n  "
            + prefix
            + ".prev = load i32, ptr addrspace(5) %ll.counter, align 4\n  "
            + prefix
            + ".next = add i32 "
            + prefix
            + ".prev, 1\n  store i32 "
            + prefix
            + ".next, ptr addrspace(5) %ll.counter, align 4"
        )

    body, n = re.subn(
        r"(?m)^  (?:tail )?call void @llvm\.amdgcn\.s\.barrier\(\)[^\n]*$", bump, body
    )
    assert n >= 4, n

    def counter_ret(match):
        item = "%ll.ret." + str(next(next_id))
        return (
            "  "
            + item
            + " = load i32, ptr addrspace(5) %ll.counter, align 4\n  ret i32 "
            + item
            + match[1]
        )

    body, n = re.subn(r"(?m)^  ret void([^\n]*)$", counter_ret, body)
    assert n >= 1
    body = (
        "  %ll.counter = alloca i32, align 4, addrspace(5)\n  store i32 0, ptr addrspace(5) %ll.counter, align 4\n"
        + body
    )
    issue = r"(?m)^  [^\n]*V2_AUX_TAIL_BEGIN[^\n]*$"

    def mark(match):
        return (
            match[0]
            + """
  %aux.before = load i32, ptr addrspace(5) %ll.counter, align 4
  %aux.seq = add i32 %aux.before, 1
  %aux.slot = getelementptr i8, ptr addrspace(3) @global_smem, i32 58260
  store atomic volatile i32 %aux.seq, ptr addrspace(3) %aux.slot syncscope("workgroup") release, align 4
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
"""
        )

    config_line = next(v for v in body.splitlines() if "V2_AUX_TAIL_BEGIN" in v)
    dispatch_values = re.findall(r"i32 (?:noundef )?(-?[0-9]+)(?=[,)])", config_line)
    assert len(dispatch_values) == 7, (dispatch_values, config_line)
    pe, world, t, nd, audit, slots, limit = map(int, dispatch_values)
    assert (
        world in (2, 4, 8)
        and 0 <= pe < world
        and 0 < t * world <= 256
        and nd in (2, 4)
        and audit in (0, 1)
    )
    assert limit > 0 and (
        slots >= 0 or -slots >= (t * world * 6 + 15) // 16 + 384 // world
    )
    param_indices = (2, 3, 7, 10, 11, 12, 15, 16, 17, 18, 31, 24, 33, 34)
    operands = (
        ["ptr addrspace(1) %" + str(k) for k in param_indices]
        + ["i32 " + v for v in dispatch_values]
        + ["ptr addrspace(1) null"] * 2
    )
    worker_call = "call void @ll_wave_pull(" + ", ".join(operands) + ")"
    callsites = [v for v in body.splitlines() if "V2_CALL_WAVE_PULL" in v]
    assert len(callsites) == 1, callsites
    scatter = "call void @ll_wave_scatter(i32 0, ptr addrspace(1) null, ptr addrspace(1) null)"
    marks = [v for v in body.splitlines() if "V2_CALL_WAVE_SCATTER" in v]
    assert len(marks) == 1, marks
    body = body.replace(marks[0], marks[0] + chr(10) + "  " + scatter)
    body = body.replace(callsites[0], callsites[0] + chr(10) + "  " + worker_call)
    changed = 1
    assert changed == 1
    body, n = re.subn(issue, mark, body)
    assert n == 1, ("aux command", n)

    def mark_scatter(m):
        return mark(m).replace("%aux.", "%scatter.").replace("58260", "58264")

    body, n = re.subn(r"(?m)^  [^\n]*V2_SCATTER_BEGIN[^\n]*$", mark_scatter, body)
    assert n == 1, n
    body = body.replace("s_nop 0 ;V2_SHORT_SHADOW", "s_nop 0")
    args = re.findall(r"ptr addrspace\(1\)[^,)]* (%\d+)", signature)
    assert len(args) == 38 and args[0] == "%0" and args[-1] == "%37", args
    call = ", ".join("ptr addrspace(1) " + v for v in args)
    active = (
        signature.replace(
            "define amdgpu_kernel void @fused", "define internal i32 @ll_active"
        ).replace("local_unnamed_addr #", "alwaysinline #")
        + "\n"
        + body
    )
    header = signature.split(" !dbg")[0].rstrip()
    if not header.endswith("{"):
        header += " {"
    src = (
        """
  %tid = tail call i32 @llvm.amdgcn.workitem.id.x()
  %lead = icmp eq i32 %tid, 0
  %stop = getelementptr i8, ptr addrspace(3) @global_smem, i32 BASE
  br i1 %lead, label %initialize, label %enter
initialize:
  %aux.command = getelementptr i8, ptr addrspace(3) @global_smem, i32 58260
  %scatter.command = getelementptr i8, ptr addrspace(3) @global_smem, i32 58264
  store atomic volatile i32 0, ptr addrspace(3) %scatter.command syncscope("workgroup") release, align 4
  store atomic volatile i32 0, ptr addrspace(3) %aux.command syncscope("workgroup") release, align 4
  store atomic volatile i32 0, ptr addrspace(3) %stop syncscope("workgroup") release, align 4
  br label %enter
enter:
  call void @llvm.amdgcn.s.barrier()
  %math = icmp ult i32 %tid, 512
  br i1 %math, label %compute, label %watch
compute:
  %ordinal = call i32 @ll_active(ARGS)
  %final = add i32 %ordinal, 1
  br i1 %lead, label %publish, label %leave
publish:
  store atomic volatile i32 %final, ptr addrspace(3) %stop syncscope("workgroup") release, align 4
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  br label %leave
leave:
  call void @llvm.amdgcn.s.barrier()
  br label %end
watch:
  %iteration = phi i32 [ 1, %enter ], [ %next, %completed ]
  %next = add i32 %iteration, 1
  call void @llvm.amdgcn.s.barrier()
  %aux.ptr = getelementptr i8, ptr addrspace(3) @global_smem, i32 58260
  %aux.stamp = load atomic volatile i32, ptr addrspace(3) %aux.ptr syncscope("workgroup") acquire, align 4
  %aux.work = icmp eq i32 %aux.stamp, %iteration
  br i1 %aux.work, label %transfer, label %watched
transfer:
  WORKER
  br label %watched
watched:
  %scatter.ptr = getelementptr i8, ptr addrspace(3) @global_smem, i32 58264
  %scatter.stamp = load atomic volatile i32, ptr addrspace(3) %scatter.ptr syncscope("workgroup") acquire, align 4
  %scatter.work = icmp eq i32 %scatter.stamp, %iteration
  br i1 %scatter.work, label %sendback, label %completed
sendback:
  SCATTER_WORK
  br label %completed
completed:
  %value = load atomic volatile i32, ptr addrspace(3) %stop syncscope("workgroup") acquire, align 4
  %done = icmp eq i32 %value, %iteration
  br i1 %done, label %end, label %watch
end:
  ret void
}

""".replace(
            "BASE", str(base)
        )
        .replace("ARGS", call)
        .replace("WORKER", worker_call)
        .replace("SCATTER_WORK", scatter)
    )
    ir = ir[:start] + header + "\n" + src + "\n" + active + ir[end:]
    ir = ir.replace(
        '"amdgpu-flat-work-group-size"="1,512"',
        '"amdgpu-flat-work-group-size"="768,768"',
    )
    helper = Path(__file__).with_name("aux_body.ll").read_text()
    assert "@ll_wave_pull(" in ir and "@llvm.amdgcn.workitem.id.x(" in ir
    for decl in Path(__file__).with_name("aux_decls.ll").read_text().splitlines():
        name = decl.split("@")[1].split("(")[0]
        if not any(
            line.startswith("declare ") and "@" + name + "(" in line
            for line in ir.splitlines()
        ):
            ir += chr(10) + decl + chr(10)
    for decl in Path(__file__).with_name("scatter_decls.ll").read_text().splitlines():
        name = decl.split("@")[1].split("(")[0]
        if not any(
            line.startswith("declare ") and "@" + name + "(" in line
            for line in ir.splitlines()
        ):
            ir += chr(10) + decl + chr(10)
    ir += (
        chr(10)
        + Path(__file__).with_name("scatter_body.ll").read_text()
        + chr(10)
        + helper
    )
    meta["shared"] = 58268
    meta["num_warps"] = 12
    return ir
