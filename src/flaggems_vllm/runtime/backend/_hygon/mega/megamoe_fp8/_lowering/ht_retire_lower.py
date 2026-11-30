# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Lower the two unused exchanges in the last W1 panel to the published HIP atomic stores."""
import re


def lower_last_retire(ir):
    pattern = (
        r"(?m)^  (?P<ready>%\d+) = atomicrmw xchg ptr addrspace\(1\) (?P<rp>%\d+), "
        r'i32 0 syncscope\("agent"\) monotonic, align 4(?P<rd>(?:, !dbg !\d+)?)\n'
        r"  (?P<gate>%\d+) = atomicrmw xchg ptr addrspace\(1\) (?P<gp>%\d+), i32 (?P<generation>%\d+|\d+) "
        r'syncscope\("agent"\) release, align 4(?P<gd>(?:, !dbg !\d+)?)$'
    )
    # Unnamed SSA registers repeat between functions. Validate only the fused main kernel.
    func = re.search(r"(?ms)^define amdgpu_kernel void @fused\([^\n]+\n.*?^}", ir)
    assert func is not None
    main = func[0]
    pairs = list(re.finditer(pattern, main))
    assert len(pairs) == 1, ("missing or ambiguous retirement store pair", len(pairs))
    pair = pairs[0]
    indices = []
    for ptr, base in [(pair["rp"], 18), (pair["gp"], 34)]:
        origin = re.search(
            r"(?m)^  "
            + re.escape(ptr)
            + r" = getelementptr(?: inbounds)? i32, ptr addrspace\(1\) %"
            + str(base)
            + r", i(?:32|64) (?P<index>%\d+)",
            main[: pair.start()],
        )
        assert origin is not None, (ptr, base)
        indices.append(origin["index"])
    assert indices[0] == indices[1]
    for value in (pair["ready"], pair["gate"]):
        assert len(re.findall(re.escape(value) + r"(?!\d)", main)) == 1
    stores = (
        f"  {pair['ready']} = add i32 0, 0\n"
        f"  {pair['gate']} = add i32 0, 0\n"
        f"  store atomic i32 0, ptr addrspace(1) {pair['rp']} syncscope(\"agent\") monotonic, align 4{pair['rd']}\n"
        f"  store atomic i32 {pair['generation']}, ptr addrspace(1) {pair['gp']} syncscope(\"agent\") release, align 4{pair['gd']}"  # noqa: E501
    )
    return ir[: func.start() + pair.start()] + stores + ir[func.start() + pair.end() :]
