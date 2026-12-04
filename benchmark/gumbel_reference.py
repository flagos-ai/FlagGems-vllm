# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Load the installed vLLM sampler, or an explicitly selected source checkout."""

import ast
import builtins
import os
import sys
from functools import lru_cache
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from types import ModuleType, SimpleNamespace
from uuid import uuid4


def load_reference():
    reason = os.environ.get("GUMBEL_BENCH_DISABLE_NATIVE")
    if reason:
        raise RuntimeError(f"vLLM reference disabled: {reason}")
    checkout = os.environ.get("GUMBEL_NATIVE_SOURCE_ROOT")
    if checkout:
        # The installed wheel's version does not describe a separate checkout.
        return _from_checkout(Path(checkout).resolve()), None

    module = import_module("vllm.v1.worker.gpu.sample.gumbel")
    return _sampler(module), version("vllm")


def _sampler(module):
    op = module.gumbel_sample
    if getattr(op, "__globals__", None) is not vars(module):
        raise ValueError(
            "vLLM sampler was replaced; cannot time it as an independent reference"
        )
    return op


def _module(path):
    module = ModuleType(f"_gumbel_benchmark_{path.stem}_{uuid4().hex}")
    module.__file__ = str(path)
    # Triton looks up the defining module and the original source when compiling.
    sys.modules[module.__name__] = module
    return module


@lru_cache(maxsize=None)
def _from_checkout(root):
    """Allow the existing source-only override without replacing installed vLLM."""
    import triton
    import triton.language as tl

    gpu = root / "vllm/v1/worker/gpu"
    path = gpu / "sample/gumbel.py"
    source = path.read_bytes()

    def source_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm.triton_utils" and set(fromlist) == {"tl", "triton"}:
            return SimpleNamespace(tl=tl, triton=triton)
        if name == "vllm.v1.worker.gpu.spec_decode.draft_logits":
            # This file also imports the distributed model runner. The sampler
            # only needs this one JIT helper, including its original decorator.
            helper_path = gpu / "spec_decode/draft_logits.py"
            tree = ast.parse(helper_path.read_bytes(), filename=str(helper_path))
            nodes = [
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "draft_logits_row"
            ]
            if len(nodes) != 1 or tuple(fromlist) != ("draft_logits_row",):
                raise ImportError(f"Unsupported sampler dependency in {helper_path}")
            helper = _module(helper_path)
            helper.__dict__.update(triton=triton, tl=tl)
            exec(
                compile(
                    ast.Module(body=nodes, type_ignores=[]), str(helper_path), "exec"
                ),
                helper.__dict__,
            )
            return helper
        return builtins.__import__(name, globals, locals, fromlist, level)

    sampler = _module(path)
    sampler.__dict__["__builtins__"] = {**vars(builtins), "__import__": source_import}
    exec(compile(source, str(path), "exec"), sampler.__dict__)
    return _sampler(sampler)
