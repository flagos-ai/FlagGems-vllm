# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional, pinned FLA Ascend-Triton pre-WY baseline for the benchmark.

The Ascend FLA API also runs WY. Preserve the original launch code and JIT
kernels, intercepting only the final WY call/return to compare identical output
boundaries. The two source blobs must match the pinned revision.
"""

import ast
import hashlib
import importlib
import sys
from pathlib import Path

FLA_COMMIT = "c5b112be900dad2ea6192f8e9ded10042a69735d"
FLA_BLOBS = {
    "chunk_intra": "02f3be8b5edff38ef5d8177bef3eadf279aacc39",
    "chunk_intra_token_parallel": "6e28bb51a17ebe04254632201c8f67d539d763e2",
}


def _git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def resolve_fla_intra(root):
    path = Path(root).resolve()
    if not (path / "fla").is_dir():
        raise ValueError("expected an FLA source checkout")
    sys.path.insert(0, str(path))
    modules = {}
    for name, expected in FLA_BLOBS.items():
        mod = importlib.import_module("fla.ops.kda.backends.triton_ascend." + name)
        file = Path(mod.__file__).resolve()
        if path not in file.parents or _git_blob(file.read_bytes()) != expected:
            raise ValueError(f"FLA source mismatch: {file}; expected blob {expected}")
        modules[name] = mod

    module = modules["chunk_intra"]
    tree = ast.parse(Path(module.__file__).read_text())
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    names = ("_chunk_kda_fwd_intra_tail", "chunk_kda_fwd_intra_npu")
    adapted = []
    for name in names:
        fn = functions[name]
        wy, ret = fn.body[-2:]
        if (
            not isinstance(wy, ast.Assign)
            or not isinstance(wy.value, ast.Call)
            or ast.unparse(wy.value.func)
            not in (
                "_chunk_kda_fwd_wy",
                "chunk_fwd_wy.chunk_kda_fwd_wy_npu",
            )
            or not isinstance(ret, ast.Return)
            or ast.unparse(ret.value) != "(w, u, qg, kg, Aqk, Akk)"
        ):
            raise ValueError("unexpected FLA WY suffix")
        fn.body = fn.body[:-2] + [
            ast.Return(
                value=ast.Tuple(
                    elts=[
                        ast.Name(id="Aqk", ctx=ast.Load()),
                        ast.Name(id="Akk", ctx=ast.Load()),
                    ],
                    ctx=ast.Load(),
                )
            )
        ]
        fn.decorator_list = [
            d
            for d in fn.decorator_list
            if isinstance(d, ast.Name) and d.id == "input_guard"
        ]
        adapted.append(fn)
    namespace = dict(vars(module))
    namespace["chunk_kda_fwd_intra_token_parallel"] = modules[
        "chunk_intra_token_parallel"
    ].chunk_kda_fwd_intra_token_parallel_npu
    tree = ast.fix_missing_locations(ast.Module(body=adapted, type_ignores=[]))
    exec(compile(tree, module.__file__, "exec"), namespace)
    fn = namespace[names[1]]

    def baseline(q, k, gk, beta, **kwargs):
        return fn(
            q=q,
            k=k,
            v=None,
            gk=gk,
            beta=beta,
            safe_gate=False,
            disable_recompute=False,
            use_graph=False,
            **kwargs,
        )

    return baseline
