# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Call twelve independent token workers from each physical Prefill dispatch CTA."""
import re
from pathlib import Path


def lower(ir):
    if ";V2_HT_WAVE_PULL" not in ir:
        return ir
    p = Path(__file__).resolve().parent
    pat = r'(?m)^  (?:%[\w.]+ = )?(?:tail )?call i32 asm sideeffect ";V2_HT_WAVE_PULL", "[^"]+"\(([^()]*)\)[^\n]*$'
    sites = list(re.finditer(pat, ir))
    assert len(sites) == 1
    site = sites[0]
    args = site[1].split(", ")
    assert len(args) == 7 and all(i.startswith("i32 ") for i in args)
    pe, world, t, dispatch, audit, m = [int(i.split()[-1]) for i in args[1:]]
    assert (
        world in (2, 4, 8)
        and 0 <= pe < world
        and t * world > 256
        and m in (64, 128)
        and dispatch == (2 if m == 64 else 4)
        and audit in (0, 1)
    )
    ids = (2, 3, 7, 10, 11, 12, 15, 16, 17, 18, 31, 24)
    sig = re.search(r"(?m)^define amdgpu_kernel void @fused\([^\n]+", ir)[0]
    assert all(
        re.search(r"ptr addrspace\(1\)[^,)]* %" + str(i) + r"\b", sig) for i in ids
    )
    ps = (
        ["ptr addrspace(1) %" + str(i) for i in ids]
        + ["i32 " + str(i) for i in (pe, world, t, dispatch, audit)]
        + ["ptr addrspace(1) null"] * 2
    )
    lhs = re.match(r"  (%[\w.]+) = ", site[0])
    preserved = ("  " + lhs[1] + " = add i32 0, 0\n") if lhs else ""
    ir = (
        ir[: site.start()]
        + preserved
        + f"  call void @ht_wave_pull_m{m}("
        + ", ".join(ps)
        + ")"
        + ir[site.end() :]
    )
    for line in (p / f"ht_pull_m{m}_decls.ll").read_text().splitlines():
        sym = line.split("@")[1].split("(")[0]
        if not re.search(r"(?m)^declare [^\n]*@" + re.escape(sym) + r"\(", ir):
            ir += "\n" + line + "\n"
    return ir + "\n" + (p / f"ht_pull_m{m}_body.ll").read_text() + "\n"
