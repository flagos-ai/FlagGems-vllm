# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Place one standalone Wave64 gate in each of the public geometry's 64 physical CTAs."""
import re
from pathlib import Path


def lower(ir):
    if ";V2_GATE_WAVE" not in ir:
        return ir
    p = Path(__file__).resolve().parent
    kernel = re.search(r"(?m)^define amdgpu_kernel void @fused\([^\n]+", ir)[0]
    args = re.findall(r"ptr addrspace\(1\)[^,)]* (%\d+)", kernel)
    assert args[:26] == ["%" + str(v) for v in range(26)]
    formal = ", ".join(
        ["ptr addrspace(1) %p" + str(i) for i in range(5)]
        + ["i32 %s" + str(i) for i in range(7)]
    )
    args = ", ".join(["ptr addrspace(1) %" + str(i) for i in range(20, 25)])
    labels = set()

    def site(m):
        operands = m["operands"].split(", ")
        assert len(operands) == 7 and all(
            re.fullmatch(r"i32 (?:noundef )?(?:%[\w.]+|-?\d+)", v) for v in operands
        ), operands
        labels.add((operands[1], operands[2]))
        return (
            m["res"]
            + "call i32 @wave_gate_all("
            + args
            + ", "
            + ", ".join(operands)
            + ")"
            + m["suffix"]
        )

    ir, n = re.subn(
        r'(?m)^(?P<res>  %[\w.]+ = )(?:tail )?call i32 asm sideeffect "s_nop 0 ;V2_GATE_WAVE", "[^"]+"\((?P<operands>[^()]*)\)(?P<suffix>[^\n]*)',  # noqa: E501
        site,
        ir,
    )
    assert n >= 5 and len(labels) >= 5 and ";V2_GATE_WAVE" not in ir, (n, labels)
    ir += (
        "\ndefine internal i32 @wave_gate_all("
        + formal
        + ") alwaysinline convergent {\n"
        + """entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %first = icmp ult i32 %tid, 64
  br i1 %first, label %work, label %join
work:
  call void @wave_gate_worker(FORMAL, ptr addrspace(1) null, ptr addrspace(1) null)
  br label %join
join:
  call void @llvm.amdgcn.s.barrier()
  %ptr = getelementptr i8, ptr addrspace(3) @global_smem, i32 51000
  %word = load atomic volatile i32, ptr addrspace(3) %ptr syncscope("workgroup") acquire, align 4
  %result = call i32 @llvm.amdgcn.readfirstlane(i32 %word)
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  call void @llvm.amdgcn.s.barrier()
  ret i32 %result
}
""".replace(
            "FORMAL", formal
        )
    )
    for line in (p / "gate_wave_decls.ll").read_text().splitlines():
        sym = line.split("@")[1].split("(")[0]
        if not re.search(r"(?m)^declare [^\n]*@" + re.escape(sym) + r"\(", ir):
            ir += "\n" + line + "\n"
    return ir + "\n" + (p / "gate_wave_body.ll").read_text() + "\n"
