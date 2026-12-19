#!/usr/bin/env python3

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Static check for NO_TORCH_COMPUTE_FALLBACK in production operator code.

Flags calls to torch compute APIs (torch.<op>, torch.nn.functional.*,
torch.ops.aten.*) under src/flaggems_vllm/ops and the vendor ops/fused/FLA
directories. Memory/creation/metadata helpers are allowed. A line may opt out
with a trailing '# allow-torch-compute' comment, which reviewers should question.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ALLOWED_TORCH_CALLS = {
    "empty",
    "empty_like",
    "empty_strided",
    "zeros",
    "zeros_like",
    "as_strided",
    "device",
    "Size",
    "finfo",
    "iinfo",
    "get_default_dtype",
    "is_tensor",
    "is_floating_point",
    "no_grad",
    "inference_mode",
    # creation / metadata only, no device compute
    "tensor",
    "full",
    "full_like",
    "ones",
    "ones_like",
    "arange",
    "from_numpy",
    # sparse tensor constructors (FlagGems PR #10692)
    "sparse_bsc_tensor",
    "sparse_bsr_tensor",
    "sparse_compressed_tensor",
    "sparse_coo_tensor",
    "sparse_csc_tensor",
    "sparse_csr_tensor",
    "result_type",
    "promote_types",
    "is_grad_enabled",
    "set_grad_enabled",
    # autocast / inference-mode metadata queries (no kernel launch)
    "is_autocast_enabled",
    "is_autocast_cache_enabled",
    "is_inference_mode_enabled",
    "get_autocast_dtype",
    "get_float32_matmul_precision",
    # view ops: return aliases of the input storage, no kernel launch
    "adjoint",
    "broadcast_to",
    "chunk",
    "detach",
    "diagonal",
    "dsplit",
    "hsplit",
    "vsplit",
    "imag",
    "real",
    "moveaxis",
    "movedim",
    "narrow",
    "permute",
    "select",
    "split",
    "split_with_sizes",
    "squeeze",
    "swapaxes",
    "swapdims",
    "t",
    "tensor_split",
    "transpose",
    "unbind",
    "unflatten",
    "unsqueeze",
    "view_as_complex",
    "view_as_real",
    # may return a view or, for non-contiguous input, a copy (launching a copy
    # kernel). Allowed on purpose: the copy is layout-only, not tensor compute.
    "reshape",
    "flatten",
    "ravel",
    "conj",
    # memory management / allocation, no compute
    "empty_permuted",
    "empty_quantized",
    "as_tensor",
    "asarray",
    "scalar_tensor",
    "manual_seed",
    "get_rng_state",
    "set_rng_state",
    "Generator",
    # metadata / type queries, no kernel
    "numel",
    "is_complex",
    "is_conj",
    "is_inference",
    "is_signed",
    "is_same_size",
    "is_storage",
    "can_cast",
    "broadcast_shapes",
    "get_default_device",
    "set_default_dtype",
    "set_default_device",
    "typename",
}
# torch sub-namespaces that are runtime/infra rather than tensor compute.
ALLOWED_TORCH_NAMESPACES = {
    "cuda",
    "version",
    "library",
    "distributed",
    "utils",
    "jit",
    "compiler",
    "_C",
    "testing",
    "amp",
    # vendor device runtimes (stream/event/graph/device management)
    "npu",
    "musa",
    "mlu",
    "xpu",
    "mps",
    "gcu",
    "ixuca",
}
# torch.ops.aten.* calls that only read metadata and launch no kernel.
ALLOWED_ATEN_CALLS = {
    "torch.ops.aten.is_non_overlapping_and_dense",
}
PRAGMA = "allow-torch-compute"
VENDOR_SUBDIRS = ("ops", "fused", "FLA")

# Per-file exemptions for torch compute calls that dispatch to a vendor-native
# kernel rather than falling back to CPU/CUDA.  Key: path suffix (posix);
# value: set of fully-qualified call names that are allowed in that file.
FILE_ALLOWLIST: dict[str, set[str]] = {}


def dotted(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def functional_aliases(tree: ast.AST) -> set[str]:
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name == "torch.nn.functional" and item.asname:
                    aliases.add(item.asname)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "torch.nn":
                for item in node.names:
                    if item.name == "functional":
                        aliases.add(item.asname or item.name)
    return aliases


def classify(name: str, aliases: set[str]) -> bool:
    parts = name.split(".")
    if parts[0] in aliases:
        return True
    if parts[0] != "torch" or len(parts) < 2:
        return False
    if name.startswith("torch.nn.functional."):
        return True
    if name in ALLOWED_ATEN_CALLS:
        return False
    if name.startswith("torch.ops.aten."):
        return True
    if parts[1] in ALLOWED_TORCH_NAMESPACES or parts[1] in ALLOWED_TORCH_CALLS:
        return False
    # torch.ops.<custom> and torch.nn.* modules are not compute calls we can judge.
    if parts[1] in ("ops", "nn"):
        return False
    # Only lowercase names are functions; torch.Tensor / torch.dtype are types.
    return parts[1][:1].islower()


def check_file(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [f"{path}:{exc.lineno}: cannot parse ({exc.msg})"]
    lines = source.splitlines()
    aliases = functional_aliases(tree)
    posix = path.as_posix()
    file_allowed = next(
        (v for k, v in FILE_ALLOWLIST.items() if posix.endswith(k)), set()
    )
    # Torch compute is allowed in clearly marked reference implementations
    # (see docs NO_TORCH_COMPUTE_FALLBACK); skip calls inside *_ref / *_reference
    # functions so they do not need per-line bypass markers.
    ref_lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and re.search(
            r"(^|_)(ref|reference)($|_)", node.name
        ):
            ref_lines.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if node.lineno in ref_lines:
            continue
        name = dotted(node.func)
        if not name or not classify(name, aliases):
            continue
        if name in file_allowed:
            continue
        if PRAGMA in lines[node.lineno - 1]:
            continue
        found.append(f"{path}:{node.lineno}: forbidden torch compute call {name}()")
    return found


def default_files(root: Path) -> list[Path]:
    pkg = root / "src" / "flaggems_vllm"
    files = set((pkg / "ops").rglob("*.py"))
    for vendor in (pkg / "runtime" / "backend").glob("_*"):
        for sub in VENDOR_SUBDIRS:
            files.update((vendor / sub).rglob("*.py"))
    return sorted(p for p in files if p.is_file())


def in_scope(path: Path) -> bool:
    posix = path.as_posix()
    if "src/flaggems_vllm/ops/" in posix:
        return True
    if "src/flaggems_vllm/runtime/backend/_" in posix:
        return any(f"/{sub}/" in posix for sub in VENDOR_SUBDIRS)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="files to check (default: all production operator files)",
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--warn-only", action="store_true", help="report violations but exit 0"
    )
    args = parser.parse_args()

    if args.paths:
        files = [
            p for p in args.paths if p.suffix == ".py" and p.is_file() and in_scope(p)
        ]
    else:
        files = default_files(args.root)

    problems: list[str] = []
    for path in files:
        problems.extend(check_file(path))

    for line in problems:
        print(line)
    print(f"checked {len(files)} files, {len(problems)} violation(s)")
    if problems and not args.warn_only:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
