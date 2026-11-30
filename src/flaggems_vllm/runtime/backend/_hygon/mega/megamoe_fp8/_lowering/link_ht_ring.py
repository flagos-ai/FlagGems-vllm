# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Call twelve independent token workers from each physical Prefill dispatch CTA."""
import re
from pathlib import Path


def lower(ir):
    if ";V2_HT_RING_PULL" not in ir:
        return ir
    from .ht_retire_lower import lower_last_retire

    ir = lower_last_retire(ir)
    p = Path(__file__).resolve().parent
    pat = r'(?m)^  (?:%[\w.]+ = )?(?:tail )?call i32 asm sideeffect ";V2_HT_RING_PULL", "[^"]+"\(([^()]*)\)[^\n]*$'
    sites = list(re.finditer(pat, ir))
    assert len(sites) == 1
    site = sites[0]
    args = site[1].split(", ")
    assert len(args) == 9 and all(i.startswith("i32 ") for i in args)
    pe, world, t, dispatch, audit, m, slots, limit = [
        int(i.split()[-1]) for i in args[1:]
    ]
    assert (
        world in (2, 4, 8)
        and 0 <= pe < world
        and t * world > 256
        and m in (64, 128)
        and dispatch == (2 if m == 64 else 4)
        and audit in (0, 1)
    )
    assert slots > 0 and limit > 0
    # Tokens across all ranks have at most six routes each. Each local expert can
    # contribute at most one partially filled block in addition to that total.
    max_blocks = (t * world * 6 + m - 1) // m + 384 // world
    if max_blocks <= slots:
        slots = (
            -slots
        )  # compile-time witness that every used slot is in generation zero
    ids = (2, 3, 7, 10, 11, 12, 15, 16, 17, 18, 31, 24, 33, 34)
    sig = re.search(r"(?m)^define amdgpu_kernel void @fused\([^\n]+", ir)[0]
    assert all(
        re.search(r"ptr addrspace\(1\)[^,)]* %" + str(i) + r"\b", sig) for i in ids
    )
    ps = (
        ["ptr addrspace(1) %" + str(i) for i in ids]
        + ["i32 " + str(i) for i in (pe, world, t, dispatch, audit, slots, limit)]
        + ["ptr addrspace(1) null"] * 2
    )
    lhs = re.match(r"  (%[\w.]+) = ", site[0])
    preserved = ("  " + lhs[1] + " = add i32 0, 0\n") if lhs else ""
    # The aggregate token capacity is invariant under EP2/EP8 repartition.
    # Below three 16-row fragments per expert, reuse the prepacked operand across W1 panels.
    dense = m == 128 and t * world * 6 > 384 * 48
    file_stem = "ht_ring_m128_rowmajor" if dense else f"ht_ring_m{m}"
    original_symbol = f"ht_wave_pull_m{m}ring"
    symbol = original_symbol + "_rowmajor" if dense else original_symbol
    ir = (
        ir[: site.start()]
        + preserved
        + f"  call void @{symbol}("
        + ", ".join(ps)
        + ")"
        + ir[site.end() :]
    )
    for line in (p / f"{file_stem}_decls.ll").read_text().splitlines():
        sym = line.split("@")[1].split("(")[0]
        if not re.search(r"(?m)^declare [^\n]*@" + re.escape(sym) + r"\(", ir):
            ir += "\n" + line + "\n"
    body = (p / f"{file_stem}_body.ll").read_text()
    full_symbol = "@" + original_symbol + "("
    assert body.count(full_symbol) == 1
    return ir + "\n" + body.replace(full_symbol, "@" + symbol + "(") + "\n"
