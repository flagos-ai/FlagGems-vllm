# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Build ungated benchmark baselines from pinned vLLM QSA sources."""

import ast
import sys
from contextlib import contextmanager
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory

# vLLM-MUSA PR #347, patches 0207 and 0215.
# https://github.com/MooreThreads/vllm-musa/pull/347
MTHREADS_SOURCE_SHA256 = (
    "14075e12d62b1c0fd732f11a7e532e5a370a398fe7d6a55e2ed25a668640cb50"
)
# vLLM 8b10bda, with the SAIL selector injected after loading.
# https://github.com/vllm-project/vllm/blob/8b10bda57ceab3a741d2fb3718af48cef691023e/vllm/models/qwen4_exp/nvidia/ops/qsa.py
THEAD_SOURCE_SHA256 = "cac685c7b31c32064be1251570b963b360f98e323dfae3f39d4f5bb5e67f7be8"
ENTRY = "qsa_sparse_paged_attention"
KERNELS = {"_qsa_sparse_paged_gqa_splitk_kernel", "_qsa_merge_splitk_kernel"}
GATE_NAMES = {
    "output_gate",
    "output_gate_ptr",
    "output_gate_view",
    "stride_output_gate_row",
    "stride_output_gate_head",
}


def _gate_argument(node):
    return isinstance(node, ast.Name) and node.id in GATE_NAMES


class _RemoveGate(ast.NodeTransformer):
    def visit_Assign(self, node):
        if any(_gate_argument(target) for target in node.targets):
            return None
        if (
            isinstance(node.value, ast.BinOp)
            and isinstance(node.value.op, ast.Mult)
            and ast.unparse(node.value.right) == "tl.sigmoid(output_gate)"
        ):
            return None
        return self.generic_visit(node)

    def visit_Assert(self, node):
        if ast.unparse(node.test) == "output_gate.is_contiguous()":
            return None
        return self.generic_visit(node)

    def visit_Call(self, node):
        node.args = [
            arg
            for arg in node.args
            if not _gate_argument(arg)
            and not (
                isinstance(arg, ast.Call)
                and ast.unparse(arg.func) == "output_gate_view.stride"
            )
        ]
        return self.generic_visit(node)


def _ungated_source(source, expected_sha256):
    if sha256(source).hexdigest() != expected_sha256:
        raise ValueError("The ungated benchmark requires the pinned vendor QSA source")
    module = ast.parse(source)
    # The specialized module serves only the attention benchmark.
    module.body = [
        node
        for node in module.body
        if not (
            isinstance(node, ast.FunctionDef)
            and node.name == "warmup_qsa_sparse_paged_attention"
        )
        and not (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in node.targets
            )
        )
    ]
    for node in module.body:
        if not isinstance(node, ast.FunctionDef) or node.name not in KERNELS | {ENTRY}:
            continue
        node.args.args = [arg for arg in node.args.args if arg.arg not in GATE_NAMES]
        keyword_args = [
            (arg, default)
            for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults)
            if arg.arg not in GATE_NAMES
        ]
        node.args.kwonlyargs = [arg for arg, _ in keyword_args]
        node.args.kw_defaults = [default for _, default in keyword_args]
        _RemoveGate().visit(node)
        if any(_gate_argument(child) for child in ast.walk(node)):
            raise ValueError(f"Gate references remain in {node.name}")
    return ast.unparse(module) + "\n"


@contextmanager
def ungated_baseline(source, expected_sha256, *, select_config=None):
    code = _ungated_source(source.read_bytes(), expected_sha256)
    with TemporaryDirectory(prefix="qsa_ungated_") as directory:
        path = Path(directory) / "qsa.py"
        path.write_text(code, encoding="utf-8")
        spec = spec_from_file_location(Path(directory).name, path)
        module = module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            if select_config is not None:
                module._select_config = select_config
            yield module.qsa_sparse_paged_attention
        finally:
            del sys.modules[spec.name]
