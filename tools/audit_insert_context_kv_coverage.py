#!/usr/bin/env python3
"""Audit insert_context_kv workload coverage against its three leaf operators.

The composition wrapper has four public arguments and a model-specific cache
layout. A leaf row is comparable only when all workload dimensions and the
storage/timing protocol agree. This tool reports exact shape matches and
parameter intersections without claiming that a token-count intersection is a
latency comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LEAF_MODULES = {
    "bf16": "baseline.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
    "fp8": "baseline.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
    "v4": "baseline.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
}


def _assignment_literals(path):
    """Read simple constant assignments without importing torch or vLLM."""
    import ast

    tree = ast.parse(path.read_text())
    values = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    return values


def composition_rows():
    vals = _assignment_literals(ROOT / "baseline/insert_context_kv.py")
    return [
        {
            "format": fmt,
            "tokens": tokens,
            "block_size": block,
            "heads": vals["NUM_HEADS"],
            "head_dim": vals["HEAD_DIM"],
            "cache_layout": "composition-page-byte-backing",
            "slot_mapping": "shuffled",
            "position_ids": "permuted",
        }
        for fmt in vals["FORMATS"]
        for tokens, block in ((1, 64), (65, 64), (1024, 256))
    ]


def leaf_rows(fmt):
    vals = _assignment_literals(ROOT / (LEAF_MODULES[fmt].replace(".", "/") + ".py"))
    rows = []
    if fmt == "bf16":
        for row in (*vals["CORE"], *vals["EXTRA"]):
            fields = vals["FIELDS"]
            b = dict(zip(fields, row))
            rows.append(
                {
                    "format": fmt,
                    "tokens": b["N"],
                    "block_size": b["S"],
                    "heads": b["H"],
                    "head_dim": vals["D"],
                    "apply_q_norm": b["apply_q_norm"],
                    "negative_slots": b["negative_slots"],
                    "page_padding": b["page_padding"],
                    "slot_mapping": "leaf-pattern",
                    "position_ids": "contiguous",
                }
            )
    else:
        tokens_values = vals.get(
            "NUM_TOKENS", [1, 4, 17, 64, 1024, 2048, 8192, 32768, 65536, 98304, 131072]
        )
        heads_values = vals.get("NUM_HEADS", [64, 128])
        for tokens in tokens_values:
            for heads in heads_values:
                rows.append(
                    {
                        "format": fmt,
                        "tokens": tokens,
                        "block_size": vals.get("BLOCK_SIZE", 64),
                        "heads": heads,
                        "head_dim": vals["HEAD_DIM"],
                        "slot_mapping": "contiguous",
                        "position_ids": "contiguous",
                    }
                )
    return rows


def exact_match(comp, leaf):
    # This is deliberately strict. Matching token count alone is not an exact
    # benchmark case because cache block, head count, and index/layout patterns
    # affect both work and memory traffic.
    return all(
        comp.get(k) == leaf.get(k)
        for k in (
            "tokens",
            "block_size",
            "heads",
            "head_dim",
            "slot_mapping",
            "position_ids",
        )
    )


def report():
    comp = composition_rows()
    result = {
        "composition_cases": len(comp),
        "composition_by_format": {},
        "leaves": {},
        "token_intersection": {},
        "exact_matches": {},
    }
    for fmt in ("bf16", "fp8", "v4"):
        crows = [r for r in comp if r["format"] == fmt]
        leaf_cases = leaf_rows(fmt)
        result["composition_by_format"][fmt] = len(crows)
        result["leaves"][fmt] = {"cases": len(leaf_cases), "rows": leaf_cases}
        result["token_intersection"][fmt] = sorted(
            {r["tokens"] for r in crows} & {r["tokens"] for r in leaf_cases}
        )
        result["exact_matches"][fmt] = [
            {"composition": c, "leaf": leaf_case}
            for c in crows
            for leaf_case in leaf_cases
            if exact_match(c, leaf_case)
        ]
    return result


def markdown(data):
    lines = [
        "# insert_context_kv coverage audit",
        "",
        "The composition benchmark has its own four-argument workload. "
        "An exact match requires token count, cache block size, head count, "
        "head dimension, slot mapping, and position pattern to agree.",
        "",
        f"* composition cases: **{data['composition_cases']}**",
        f"* exact comparable rows: **{sum(len(rows) for rows in data['exact_matches'].values())}**",
        "",
        "| format | composition cases | leaf cases | shared token counts | "
        "exact rows |",
        "|---|---:|---:|---|---:|",
    ]
    for fmt in ("bf16", "fp8", "v4"):
        lines.append(
            f"| {fmt} | {data['composition_by_format'][fmt]} | "
            f"{data['leaves'][fmt]['cases']} | "
            f"{', '.join(map(str, data['token_intersection'][fmt])) or 'none'} | "
            f"{len(data['exact_matches'][fmt])} |"
        )
    lines.extend(
        [
            "",
            "Shared token counts are coverage intersections only. They must not be "
            "used as latency comparisons because composition rows use eight local "
            "heads, shuffled slots, permuted positions, and a byte-page cache, "
            "while leaf rows use different head counts or contiguous indexing.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    data = report()
    output = json.dumps(data, indent=2, sort_keys=True)
    print(output)
    if args.json:
        args.json.write_text(output + "\n")
    if args.markdown:
        args.markdown.write_text(markdown(data))


if __name__ == "__main__":
    main()
