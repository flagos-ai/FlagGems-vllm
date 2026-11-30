# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Lower gfx938 persistent CTA roles and their FP8 matrix loads."""
import hashlib
import math
import re
import tempfile
from pathlib import Path

from triton._C.libtriton import ir, passes


def lowering_revision():
    # A cache entry must distinguish edits to the Python passes or linked LLVM IR.
    digest = hashlib.sha256()
    for file in sorted(Path(__file__).parent.iterdir()):
        if file.suffix in (".py", ".ll"):
            digest.update(file.name.encode())
            digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def read_module(text, context):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ttgir") as temp:
        temp.write(text)
        temp.flush()
        mod = ir.parse_mlir_module(temp.name, context)
    mod.context = context
    return mod


def physical(index):
    # Old group order [tile, K32, K8, N16, byte], new [tile, K8, N16, K32, byte].
    return (index & ~1016) | ((index & 504) << 1) | ((index & 512) >> 6)


def coordinates(index, shape):
    result = []
    for extent in reversed(shape):
        result.append(index % extent)
        index //= extent
    assert index == 0
    return list(reversed(result))


def weight_views(code, old, n, prefix):
    pattern = rf"^{re.escape(old)} = #ttg.linear<\{{(.*?)\}}>$"
    match = re.search(pattern, code, re.MULTILINE)
    if match is None:
        raise ValueError(f"unsupported dot operand layout {old}")
    groups = {}
    for group in ("register", "lane", "warp", "block"):
        basis = re.search(rf"{group} = (\[(?:\[\d+\](?:, )?)*\])", match[1])
        if basis is None:
            raise ValueError(f"invalid 1D {group} basis in {match[1]}")
        groups[group] = [int(i) for i in re.findall(r"\d+", basis[1])]
    assert groups["register"][:4] == [1, 2, 4, 512], groups
    raw_shape = (n // 1024, 4, 16, 2, 8)
    assert math.prod(raw_shape) == n
    logical_shape = (n // 1024, 2, 4, 16, 8)

    def definition(name, fn):
        groups_ir = ", ".join(
            f"{key} = {[fn(i) for i in values]}" for key, values in groups.items()
        )
        return f"{name} = #ttg.linear<{{{groups_ir}}}>"

    aliases = [f"#{prefix}_{kind}" for kind in ("flat", "packed", "logical")]
    defs = [
        definition(aliases[0], lambda i: [physical(i)]),
        definition(aliases[1], lambda i: coordinates(physical(i), raw_shape)),
        definition(aliases[2], lambda i: coordinates(i, logical_shape)),
    ]

    def tensor(shape, layout):
        return (
            "tensor<" + "x".join(str(i) for i in shape) + "xf8E4M3FN, " + layout + ">"
        )

    types = [
        tensor((n,), aliases[0]),
        tensor(raw_shape, aliases[1]),
        tensor(logical_shape, aliases[2]),
        tensor((n,), old),
    ]
    return defs, aliases[0], types


def direct_linear_panel(code, include_a, wide_b=False):
    definitions = []
    # Preserve the reshape chain that the backend derives for its own dot
    # operand. Materialize the iota in that linear encoding before loading.
    var = r"%[\w.]+"
    pattern = (
        r"(?m)^( *)(" + var + r") = tt\.splat (" + var + r") : !tt\.ptr<f8E4M3FN> -> "
        r"tensor<(\d+)x!tt\.ptr<f8E4M3FN>, (#[\w.]+)>(?: loc\([^\n]+\))?\n *"
        r"("
        + var
        + r") = tt\.addptr \2, ("
        + var
        + r") : tensor<\4x!tt\.ptr<f8E4M3FN>, \5>, "
        r"tensor<\4xi32, \5>(?: loc\([^\n]+\))?\n *"
        r"("
        + var
        + r") = tt\.load \6 : tensor<\4x!tt\.ptr<f8E4M3FN>, \5>(?: loc\([^\n]+\))?\n *"
        r"(" + var + r") = ttg\.convert_layout \8 : tensor<\4xf8E4M3FN, \5> -> "
        r"tensor<\4xf8E4M3FN, (#[\w.]+)>(?: loc\([^\n]+\))?$"
    )
    count = {"a": 0, "b": 0}

    def change(m):
        indent, _, base, n, old, _, index, _, result, layout = m.groups()
        side = (
            "b" if result.startswith("%bv") else "a" if result.startswith("%av") else ""
        )
        if not side or (side == "a" and not include_a):
            return m[0]
        identity = (
            re.escape(index)
            + r" = tt\.make_range \{end = "
            + n
            + r" : i32, start = 0 : i32\} : tensor<"
            + n
            + r"xi32, "
            + re.escape(old)
            + r">"
        )
        assert re.search(
            identity, code
        ), f"unverified panel offset {index} for {n} values"
        prefix = f"%panel_{side}{count[side]}"
        count[side] += 1
        suffix = ""
        loaded = result
        if wide_b:
            defs, layout, views = weight_views(code, layout, int(n), prefix[1:])
            definitions.extend(defs)
            loaded = prefix + "_wide"
            suffix = (
                f"\n{indent}{prefix}_packed = tt.reshape {loaded} : {views[0]} -> {views[1]}\n"
                f"{indent}{prefix}_logical = tt.trans {prefix}_packed {{order = array<i32: 0, 3, 1, 2, 4>}} : {views[1]} -> {views[2]}\n"  # noqa: E501
                f"{indent}{result} = tt.reshape {prefix}_logical : {views[2]} -> {views[3]}"
            )
        ix = f"tensor<{n}xi32, {layout}>"
        ptr = f"tensor<{n}x!tt.ptr<f8E4M3FN>, {layout}>"
        if side == "b":
            lines, expert, delta = expert_buffer_prefix(
                code, m.start(), base, indent, prefix
            )
            return lines + buffer_marker(
                indent, prefix, expert, n, layout, loaded, suffix, delta
            )
        return (
            f"{indent}{prefix}_ix = tt.make_range {{end = {n} : i32, start = 0 : i32}} : {ix}\n"
            f"{indent}{prefix}_base = tt.splat {base} : !tt.ptr<f8E4M3FN> -> {ptr}\n"
            f"{indent}{prefix}_p = tt.addptr {prefix}_base, {prefix}_ix : {ptr}, {ix}\n"
            f"{indent}{loaded} = tt.load {prefix}_p : {ptr}" + suffix
        )

    code = re.sub(pattern, change, code)
    assert count["b"] >= 2 and (not include_a or count["a"] >= 1), count
    return "\n".join(definitions + [code])


"""gfx938 B-panel lowering. The FP8 dot and register lane mapping stay in Triton."""


def expert_buffer_prefix(code, cutoff, pointer, indent, prefix):
    """Factor the expert base out of a checked scalar FP8 weight address."""
    var = r"%[\w.]+"
    fragment = code[:cutoff]

    def definition(value, operation):
        found = list(
            re.finditer(r"(?m)^ *" + re.escape(value) + r" = " + operation, fragment)
        )
        assert found, (value, operation)
        return found[-1].groups()

    weight, offset = definition(
        pointer, rf"tt\.addptr (%w[12]), ({var}) : !tt\.ptr<f8E4M3FN>, i64"
    )
    extent = 5120 * 4608 if weight == "%w1" else 2304 * 5120

    def expert_term(value):
        found = list(
            re.finditer(r"(?m)^ *" + re.escape(value) + r" = ([^\n]+)", fragment)
        )
        assert found
        expr = found[-1][1]
        if re.match(rf"arith\.muli {var}, %c{extent}_i64 : i64\b", expr):
            return [value]
        parts = re.match(rf"arith\.addi ({var}), ({var}) : i64\b", expr)
        return sum((expert_term(v) for v in parts.groups()), []) if parts else []

    terms = expert_term(offset)
    assert len(terms) == 1, (weight, offset, terms)
    # All other terms address one packed expert (both extents are below 2**31).
    expert = prefix + "_expert"
    delta = prefix + "_delta"
    lines = [
        f"{expert} = tt.addptr {weight}, {terms[0]} : !tt.ptr<f8E4M3FN>, i64",
        f"{prefix}_rel = arith.subi {offset}, {terms[0]} : i64",
        f"{delta} = arith.trunci {prefix}_rel : i64 to i32",
    ]
    return "".join(indent + line + "\n" for line in lines), expert, delta


def buffer_marker(indent, prefix, base, n, layout, loaded, suffix, delta):
    ix = f"tensor<{n}xi32, {layout}>"
    ptr = f"tensor<{n}xi64, {layout}>"
    out = f"tensor<{n}xf8E4M3FN, {layout}>"
    constraints = ",".join(["=v"] * 4 + ["s"] * 16 + ["s"] * 16 + ["v"] * 16)
    return (
        f"{indent}{prefix}_ix = tt.make_range {{end = {n} : i32, start = 0 : i32}} : {ix}\n"
        f"{indent}{prefix}_addr = tt.ptr_to_int {base} : !tt.ptr<f8E4M3FN> -> i64\n"
        f"{indent}{prefix}_base = tt.splat {prefix}_addr : i64 -> {ptr}\n"
        f"{indent}{prefix}_delta32 = tt.splat {delta} : i32 -> {ix}\n"
        f'{indent}{loaded} = tt.elementwise_inline_asm ";BW1101_B16" {{constraints = "{constraints}", '
        f"packed_element = 16 : i32, pure = false}} {prefix}_base, {prefix}_delta32, {prefix}_ix : {ptr}, {ix}, {ix} -> {out}"  # noqa: E501
        + suffix
    )


def lower_buffer_inline(ir):
    import re

    if ";BW1101_B16" not in ir:
        return ir
    intrinsic = "llvm.amdgcn.raw.buffer.load.v4i32"
    decl = f"\ndeclare <4 x i32> @{intrinsic}(<4 x i32>, i32, i32, i32 immarg)\n"
    return_type = "{ <4 x i8>, <4 x i8>, <4 x i8>, <4 x i8> }"
    pattern = (
        r"(?m)^  (%[\w.]+) = (?:tail )?call "
        + re.escape(return_type)
        + r' asm(?: sideeffect)? ";BW1101_B16", "[^"]+"\(([^\n()]*)\)[^\n]*$'
    )
    seq = iter(range(10000))

    def replace(m):
        result, raw = m.groups()
        args = raw.split(", ")
        assert (
            len(args) == 48 and len(set(args[:16])) == 1 and len(set(args[16:32])) == 1
        )
        base = args[0].removeprefix("i64 ")
        lane = args[32]
        scalar_offset = args[16]
        assert scalar_offset.startswith("i32 ")
        assert base != args[0] and lane.startswith("i32 ")
        p = "%bpanel" + str(next(seq)) + "_"
        reg = p + "desc"
        lines = [
            p + "lo = trunc i64 " + base + " to i32",
            p + "h = lshr i64 " + base + ", 32",
            p + "hi = trunc i64 " + p + "h to i32",
            p + "tag = add i32 " + p + "hi, 1077936128",
            p
            + "r0 = insertelement <4 x i32> <i32 0, i32 0, i32 -2147483648, i32 131072>, i32 "
            + p
            + "lo, i32 0",
            reg + " = insertelement <4 x i32> " + p + "r0, i32 " + p + "tag, i32 1",
            p
            + f"vec = call <4 x i32> @{intrinsic}(<4 x i32> "
            + reg
            + ", "
            + lane
            + ", "
            + scalar_offset
            + ", i32 0)",
        ]
        prior = "poison"
        for i in range(4):
            word = p + "w" + str(i)
            bytes_ = p + "x" + str(i)
            dst = result if i == 3 else p + "v" + str(i)
            lines.extend(
                [
                    f"{word} = extractelement <4 x i32> {p}vec, i32 {i}",
                    f"{bytes_} = bitcast i32 {word} to <4 x i8>",
                    f"{dst} = insertvalue {return_type} {prior}, <4 x i8> {bytes_}, {i}",
                ]
            )
            prior = dst
        return "\n".join("  " + line for line in lines)

    if "@" + intrinsic + "(" not in ir:
        ir += decl
    ir, count = re.subn(pattern, replace, ir)
    assert count >= 3 and ";BW1101_B16" not in ir, count
    return ir


def apply_pipeline(backend, stages, options, language):
    if backend.target.arch != "gfx938":
        raise NotImplementedError("FP8 MegaMoE requires the FlagTree gfx938 backend")

    lower = stages["ttgir"]

    def run(source, metadata):
        module = lower(source, metadata)
        code = str(module)
        if "tt.func public @fused(" not in code:
            raise RuntimeError("unexpected FP8 MegaMoE entry in the compiler pipeline")
        changed = read_module(direct_linear_panel(code, True, True), module.context)
        pm = ir.pass_manager(module.context)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_cse(pm)
        pm.run(changed, "cta_v2_linear_panel")
        return changed

    lower_llvm = stages["llir"]
    from .fused_cohorts import translate

    def physical_cohorts(src, meta):
        llvm = lower_buffer_inline(str(lower_llvm(src, meta)))
        from .ll_shadow_waves import shadow

        result = shadow(translate(llvm, meta), meta)
        if "V2_PHYS_GATE_RELEASE" in result:
            assert meta["shared"] <= 51000 and meta["num_warps"] == 12
            rows = []
            releases = joins = 0
            for line in result.splitlines():
                rows.append(line)
                if line.startswith("  ") and "asm sideeffect" in line:
                    if "V2_PHYS_GATE_RELEASE" in line:
                        rows.extend(
                            [
                                "  fence release",
                                '  call void asm sideeffect "s_waitcnt vmcnt(0) lgkmcnt(0)", "~{memory}"()',
                            ]
                        )
                        releases += 1
                    if "V2_PHYS_ALL_JOIN" in line:
                        rows.append("  call void @llvm.amdgcn.s.barrier()")
                        joins += 1
                if (
                    line.startswith("  ")
                    and "asm sideeffect" in line
                    and "V2_RATIO_HANDOFF" in line
                ):
                    rows.append("  call void @llvm.amdgcn.s.barrier()")
            assert sum("V2_RATIO_HANDOFF" in row for row in rows) == 1
            assert releases and joins >= releases, (releases, joins)
            result = chr(10).join(rows) + chr(10)
            meta["shared"] = 54100
        from .link_expert_wave import lower as link_expert
        from .link_gate_wave import lower as lower_gate
        from .link_ht_pull import lower as link_pull
        from .link_ht_ring import lower as link_ring

        return link_expert(lower_gate(link_pull(link_ring(result))), meta)

    old_asm = stages["amdgcn"]

    def issue_waits(src, meta):
        isa = old_asm(src, meta)
        if ";V2_GROUP_A" not in isa:
            return isa
        from .progressive_lds import rewrite

        result, receipt = rewrite(isa)
        assert len(receipt) >= 4
        return result

    stages["amdgcn"] = issue_waits
    stages["llir"] = physical_cohorts
    stages["ttgir"] = run
