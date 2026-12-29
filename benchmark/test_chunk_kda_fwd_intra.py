# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""KDA pre-WY benchmark against the existing KKT + triangular solve pipeline."""

import ast
import hashlib
import importlib
import os
import sys
from pathlib import Path

import pytest
import torch

import flaggems_vllm as gems
from benchmark.base import Benchmark
from flaggems_vllm.utils.kda_intra import portable_kda_intra
from tests.test_FLA.test_chunk_kda_fwd_intra import make_inputs, reference_tiles

# FLA serving shapes, a grouped-head workload, and packed/short boundary cases.
SHAPES = [
    (1, 8192, 96, 96, 128, 64),
    (2, 16384, 16, 16, 128, 64),
    (4, 2048, 16, 16, 128, 64),
    (4, 4096, 64, 64, 128, 64),
    (8, 2048, 32, 32, 256, 64),
    (8, 1024, 8, 8, 64, 64),
    (1, 64, 1, 1, 64, 64),
    (2, 1024, 2, 8, 128, 64),
    (1, 1000, 4, 4, 128, 64, 256, 244, 500),
    (1, 160, 2, 4, 60, 32, 31, 65, 64),
]


FLA_COMMIT = "c5b112be900dad2ea6192f8e9ded10042a69735d"
FLA_BLOBS = {
    "chunk_intra": "02f3be8b5edff38ef5d8177bef3eadf279aacc39",
    "chunk_intra_token_parallel": "6e28bb51a17ebe04254632201c8f67d539d763e2",
}


def _git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def resolve_fla_intra(root):
    """Replay pinned FLA with the original JIT kernels, ending before WY."""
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


def portable_intra_baseline(
    q, k, gk, beta, scale, chunk_size=64, cu_seqlens=None, chunk_indices=None
):
    # Dispatching the public entry here would benchmark the backend against itself.
    return portable_kda_intra(
        q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices
    )


def resolve_metax_native():
    from vllm.third_party.flash_linear_attention.ops.kda import (
        chunk_kda_scaled_dot_kkt_fwd,
    )
    from vllm.third_party.flash_linear_attention.ops.solve_tril import solve_tril

    def native(
        q, k, gk, beta, scale, chunk_size=64, cu_seqlens=None, chunk_indices=None
    ):
        # The native KKT API takes expanded Q/K heads and returns FP32 scores.
        hv = gk.shape[2]
        if hv != q.shape[2]:
            groups = hv // q.shape[2]
            q = q.repeat_interleave(groups, dim=2)
            k = k.repeat_interleave(groups, dim=2)
        a, aq = chunk_kda_scaled_dot_kkt_fwd(
            q=q,
            k=k,
            gk=gk,
            beta=beta,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            output_dtype=torch.float32,
        )
        inv = solve_tril(
            A=a,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=q.dtype,
        )
        return aq.to(q.dtype), inv

    return native


def inputs_for_shape(shape, dtype):
    b, t, h, hv, k, bt, *lengths = shape
    return make_inputs(b, t, h, hv, k, dtype, bt, lengths or None)


class KDAIntraBenchmark(Benchmark):
    DEFAULT_SHAPE_FILES = str(Path(__file__).resolve().parent / "core_shapes.yaml")
    DEFAULT_DTYPES = [torch.bfloat16]
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    DEFAULT_SHAPES = SHAPES
    DEFAULT_SHAPE_DESC = "B,T,H,HV,K,BT, optional packed sequence lengths"

    def set_more_shapes(self):
        return SHAPES

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            args, kwargs = inputs_for_shape(shape, dtype)
            ref = (
                None
                if gems.vendor_name == "enflame"
                else self.torch_op(*args, **kwargs)
            )
            got = gems.chunk_kda_fwd_intra(*args, **kwargs)
            if ref is not None:
                for out, expected in zip(got, ref):
                    torch.testing.assert_close(out, expected, atol=0.003, rtol=0.03)
            reference_tiles(args, kwargs, got, sampled=True)
            yield (*args, kwargs)


@pytest.mark.chunk_kda_fwd_intra
def test_chunk_kda_fwd_intra_perf():
    ref = portable_intra_baseline
    root = os.environ.get("FLAGGEMS_KDA_FLA_ROOT")
    if root and gems.vendor_name == "ascend":
        print(f"KDA baseline: FLA Ascend-Triton pre-WY source replay {FLA_COMMIT}")
        ref = resolve_fla_intra(root)
    elif gems.vendor_name == "metax":
        try:
            ref = resolve_metax_native()
        except ImportError as exc:
            print(f"Native MetaX KDA unavailable ({exc}); using portable KKT + solve")
        else:
            print("KDA baseline: installed vLLM MetaX KKT + solve_tril (public ABI)")
    elif gems.vendor_name == "enflame":
        # The portable KKT baseline exceeds the GCU grid.y limit; measure Gems latency only.
        print("KDA baseline: none on enflame GCU; measuring FlagGems latency only")
        ref = None
    else:
        print("KDA baseline: portable FlagGems-vllm KKT + solve_tril composition")
    bench = KDAIntraBenchmark(op_name="chunk_kda_fwd_intra", torch_op=ref)
    bench.set_gems(gems.chunk_kda_fwd_intra)
    bench.run()
