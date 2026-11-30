# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


def read_wave_amax12(ir):
    if "V2_READ_WAVE_AMAX12" not in ir:
        return ir
    import re

    pat = r'(?m)^(\s*%[\w.]+ = )(?:tail )?call float asm sideeffect ";V2_READ_WAVE_AMAX12", "[^"]+"\(i32 ([^,()]+)\)([^\n]*)$'  # noqa: E501
    ir, count = re.subn(pat, r"\1call float @v2_wave_amax12(i32 \2)\3", ir)
    assert count and "V2_READ_WAVE_AMAX12" not in ir, count
    helper = [
        "define internal float @v2_wave_amax12(i32 %offset) alwaysinline {",
        "entry:",
        "  %p0 = inttoptr i32 %offset to ptr addrspace(3)",
    ]
    for k in range(3):
        if k:
            helper.append(
                f"  %p{k} = getelementptr float, ptr addrspace(3) %p0, i32 {k * 4}"
            )
        helper.append(
            f"  %vec{k} = load volatile <4 x float>, ptr addrspace(3) %p{k}, align 16"
        )
        for j in range(4):
            helper.append(
                f"  %v{k * 4 + j} = extractelement <4 x float> %vec{k}, i32 {j}"
            )
    values = [f"%v{k}" for k in range(12)]
    counter = 0
    while len(values) > 1:
        reduced = []
        for j in range(0, len(values) - 1, 2):
            name = f"%amax{counter}"
            counter += 1
            helper.append(
                f"  {name} = call float @llvm.maxnum.f32(float {values[j]}, float {values[j + 1]})"
            )
            reduced.append(name)
        if len(values) % 2:
            reduced.append(values[-1])
        values = reduced
    helper.extend(["  ret float " + values[0], "}", ""])
    if not re.search(r"declare [^\n]*@llvm\.maxnum\.f32\(", ir):
        helper += ["declare float @llvm.maxnum.f32(float, float)", ""]
    i = len(ir)
    return ir[:i] + "\n".join(helper) + "\n" + ir[i:]
