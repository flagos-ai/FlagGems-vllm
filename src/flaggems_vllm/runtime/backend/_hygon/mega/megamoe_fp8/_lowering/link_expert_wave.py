# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Link the single-wave FlagTree expert projection into existing physical HT CTAs."""
import re
from pathlib import Path


def lower(ir, meta):
    if ";EXPERT_WAVE_M" not in ir:
        return ir
    p = Path(__file__).resolve().parent
    assert meta["num_warps"] == 12 and meta["shared"] <= 54400
    prefix = "natural" if "define internal void @ht_wave_pull_m" in ir else "expert"
    if "define internal void @ht_wave_pull_m128ring(" in ir:
        prefix = "expert"
    used = set()

    def inject(m):
        index = inject.count
        inject.count += 1
        h = int(m["height"])
        used.add(h)
        args = m["args"].split(", ")
        for j, a in enumerate(args):
            assert re.fullmatch(
                ("i64" if j < 6 else "i32") + r" (?:noundef )?(?:%[\w.]+|-?\d+)", a
            ), a
        assert len(args) == 14
        lines = ["  call void @llvm.amdgcn.s.barrier()"]
        params = []
        for j, a in enumerate(args[:6]):
            v = f"%ew{index}.p{j}"
            lines.append(
                f'  {v} = inttoptr {a.replace("noundef ", "")} to ptr addrspace(1)'
            )
            params.append("ptr addrspace(1) " + v)
        params += args[6:] + ["ptr addrspace(1) null"] * 2
        lines.append(f"  call void @v2_expert_wave_m{h}(" + ", ".join(params) + ")")
        if m["ssa"]:
            # LLVM's numbered local names are sequential even for a discarded SSA result.
            lines.append("  " + m["ssa"] + " = add i32 0, 0")
        return "\n".join(lines)

    inject.count = 0
    pattern = r'(?m)^  (?:(?P<ssa>%[\w.]+) = )?(?:tail )?call i32 asm sideeffect "s_nop 0 ;EXPERT_WAVE_M(?P<height>16|32|64|128)", "[^"]+"\((?P<args>[^()\n]*)\)[^\n]*'  # noqa: E501
    ir, n = re.subn(pattern, inject, ir)
    assert n >= 3 and {16, 32, 64}.issubset(used) and ";EXPERT_WAVE_M" not in ir, (
        n,
        used,
    )
    for h in sorted(used):
        for decl in (p / f"{prefix}_m{h}_decls.ll").read_text().splitlines():
            symbol = decl.split("@")[1].split("(")[0]
            if not re.search(r"(?m)^declare [^\n]*@" + re.escape(symbol) + r"\(", ir):
                ir += "\n" + decl + "\n"
        stem = f"{prefix}_m{h}_body"
        body = p / f"{stem}.ll"
        fragments = [body] if body.exists() else sorted(p.glob(f"{stem}.*.ll"))
        assert fragments, stem
        ir += "\n" + "".join(fragment.read_text() for fragment in fragments) + "\n"
    meta["shared"] = 54400 + 48 * max(used)
    assert meta["shared"] <= 65536
    from .read_amax import read_wave_amax12

    return read_wave_amax12(ir)
