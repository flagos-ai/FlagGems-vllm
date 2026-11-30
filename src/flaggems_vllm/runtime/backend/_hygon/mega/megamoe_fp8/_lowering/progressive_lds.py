# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Defer the wait of a proven isolated batch of ordered ds_read_b128s to each first dependent use."""
import re

read = re.compile(r"^\s*ds_read_b128 v\[(\d+):(\d+)\], v(\d+) offset:(\d+)\s*$")
done = re.compile(r"^\s*s_waitcnt lgkmcnt\(0\) ;V2_GROUP_A\s*$")


def inert(s):
    a = s.strip()
    return not a or a.startswith((";", ".loc", ".Ltmp"))


def regs(s):
    out = set()
    for a, b, c in re.findall(r"\bv(?:\[(\d+):(\d+)\]|(\d+)\b)", s):
        out.update(range(int(a), int(b) + 1) if a else [int(c)])
    return out


def rewrite(asm):
    lines = asm.splitlines()
    out = []
    audit = []
    i = 0
    while i < len(lines):
        if not read.match(lines[i]):
            out.append(lines[i])
            i += 1
            continue
        first = i
        j = i
        seq = []
        groups = 0
        group_size = 0
        while j < len(lines):
            m = read.match(lines[j])
            if m:
                if groups and not group_size and int(m[4]) != seq[-1][3] + 1024:
                    break
                seq.append(tuple(map(int, m.groups())))
                group_size += 1
                j += 1
                continue
            if done.match(lines[j]):
                if group_size != 4:
                    break
                groups += 1
                group_size = 0
                j += 1
                continue
            if inert(lines[j]):
                j += 1
                continue
            break
        if (
            not groups
            or group_size
            or len(seq) not in (4, 8)
            or [x[3] % 8192 for x in seq]
            != list(range(seq[0][3] % 8192, seq[0][3] % 8192 + len(seq) * 1024, 1024))
        ):
            out.append(lines[i])
            i += 1
            continue
        dists = [set(range(a, b + 1)) for a, b, addr, off in seq]
        assert all(len(s) == 4 for s in dists) and len(set.union(*dists)) == 4 * len(
            seq
        )
        # The zero before this batch drains older LDS/scalar-memory work. No issue enters
        # between this batch and any nonzero wait. At a branch/unknown instruction, drain fully.
        out.append("\ts_waitcnt lgkmcnt(0) ;V2_PROGRESS_BEGIN")
        out.extend(line for line in lines[i:j] if not done.match(line))
        i = j
        retired = -1
        events = []
        while retired + 1 < len(seq) and i < len(lines):
            line = lines[i]
            ins = line.strip().split(" ", 1)[0]
            if inert(line):
                out.append(line)
                i += 1
                continue
            allowed = (
                ins.startswith("v_mmac_")
                or ins.startswith(
                    (
                        "s_add",
                        "s_sub",
                        "s_mov",
                        "s_lsh",
                        "s_and",
                        "s_or",
                        "s_mul",
                        "s_xor",
                        "s_nop",
                    )
                )
                or bool(re.match(r"^\s*s_waitcnt vmcnt\(\d+\)(?:\s*;.*)?$", line))
            )
            if not allowed or (ins.startswith("s_") and regs(line)):
                out.append("\ts_waitcnt lgkmcnt(0) ;V2_PROGRESS_END")
                events.append(("boundary", 0))
                break
            touched = regs(line)
            last = max((k for k, s in enumerate(dists) if s & touched), default=-1)
            if last > retired:
                remaining = len(seq) - last - 1
                out.append(f"\ts_waitcnt lgkmcnt({remaining}) ;V2_PROGRESS_DEP")
                events.append((last, remaining))
                retired = last
            out.append(line)
            i += 1
        assert events
        audit.append(dict(assembly_line=first + 1, lds_reads=len(seq), waits=events))
    result = "\n".join(out) + "\n"
    for k in (
        "ds_read_b128",
        "v_mmac_f32_16x16x32",
        "s_barrier",
        "matrix_load_64x16_b8",
    ):
        assert asm.count(k) == result.count(k), k
    assert any(any(n > 0 for _, n in r["waits"]) for r in audit)
    return result, audit
