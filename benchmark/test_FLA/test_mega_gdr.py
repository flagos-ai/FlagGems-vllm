# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Latency of the Ascend megaGDR operator against vllm-ascend's chunk gated delta rule.

megaGDR needs several ranks and pytest runs in one process, so the benchmark starts
``nproc`` ranks with torchrun.  Every rank runs this file as a script (the ``__main__``
block at the bottom), times both implementations and prints one ``MEGA_GDR_TIMINGS``
line; pytest takes the slowest rank per shape and hands the numbers to ``Benchmark``.
"""

import json
import os
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from benchmark.base import Benchmark
from benchmark.conftest import Config

os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "24000-24100")

try:
    from vllm_ascend.ops.triton.fla import chunk
    from vllm_ascend.ops.triton.fla.chunk_scaled_dot_kkt import (
        chunk_scaled_dot_kkt_fwd,
    )
    from vllm_ascend.ops.triton.fla.cumsum import chunk_local_cumsum
    from vllm_ascend.ops.triton.fla.solve_tril import solve_tril
    from vllm_ascend.ops.triton.fla.utils import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )
    from vllm_ascend.ops.triton.fla.wy_fast import recompute_w_u_fwd
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
    from vllm_ascend.utils import enable_custom_op
except ImportError as error:
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None
    chunk.get_forward_context = lambda: SimpleNamespace(attn_metadata=None)

KEY_DIM = VALUE_DIM = 128
CHUNK_SIZE = 64
WARMUP = 2
ITERS = 5
SHAPES = [(2048, 4, 2), (1024, 4, 4), (320, 4, 4), (4096, 16, 1)]
_TIMINGS_LINE = "MEGA_GDR_TIMINGS "


@pytest.mark.mega_gdr
def test_perf_mega_gdr(pytestconfig):
    import flaggems_vllm
    from flaggems_vllm.utils.triton_version_utils import has_triton_tle

    if flaggems_vllm.vendor_name != "ascend" or flaggems_vllm.device != "npu":
        pytest.skip("Ascend NPU backend required")
    if _IMPORT_ERROR is not None:
        pytest.skip("requires vllm-ascend FLA ops (vllm_ascend.ops.triton.fla)")
    if not has_triton_tle():
        pytest.skip("requires triton.experimental.tle (Ascend / FlagTree build)")
    if Config.parallel:
        pytest.skip("mega_gdr runs all ranks together (do not use --parallel)")
    nproc = int(pytestconfig.getoption("--nproc") or min(8, torch.npu.device_count()))
    nproc = min(nproc, torch.npu.device_count())
    if nproc < 2:
        pytest.skip("requires >= 2 free Ascend NPUs (PCP world_size >= 2)")
    bench = MegaGdrBenchmark(_time_all_ranks(nproc))
    bench.set_gems(_mega_gdr_fwd)
    bench.run()


class MegaGdrBenchmark(Benchmark):
    DEFAULT_DTYPES = [torch.bfloat16]
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    DEFAULT_SHAPES = SHAPES
    DEFAULT_SHAPE_DESC = "T, H, NSEG"

    def __init__(self, records):
        super().__init__("mega_gdr", torch_op=_ref_fwd)
        self.records = records

    def set_shapes(self, shape_file_path=None):
        self.shapes = SHAPES
        self.shape_desc = self.DEFAULT_SHAPE_DESC

    def get_input_iter(self, cur_dtype):
        yield from SHAPES

    def get_latency(self, op, *shape):
        ref_ms, fused_ms = self.records[tuple(shape)]
        return ref_ms if op is self.torch_op else fused_ms


def _time_all_ranks(nproc):
    here = Path(__file__).resolve()
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(here.parents[2] / "src"), str(here.parents[2]), str(here.parent)]
        + [os.environ.get("PYTHONPATH", "")]
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={nproc}",
        "-m",
        here.stem,
    ]
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            output, _ = process.communicate(timeout=1800)
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            raise
    if process.returncode:
        raise RuntimeError(f"mega_gdr ranks failed ({process.returncode}):\n{output}")
    records = {}
    decoder = json.JSONDecoder()
    pos = output.find(_TIMINGS_LINE)
    while pos >= 0:
        timings, end = decoder.raw_decode(output[pos + len(_TIMINGS_LINE) :])
        for T, H, NSEG, ref_ms, fused_ms in timings:
            slowest = records.setdefault((T, H, NSEG), [0.0, 0.0])
            slowest[0] = max(slowest[0], ref_ms)
            slowest[1] = max(slowest[1], fused_ms)
        pos = output.find(_TIMINGS_LINE, pos + len(_TIMINGS_LINE) + end)
    if len(records) < len(SHAPES):
        raise RuntimeError(
            f"mega_gdr timings missing from the ranks' output:\n{output}"
        )
    return records


def _run_rank():
    import torch_npu  # noqa: F401
    import triton.experimental.tle as tle
    import vllm.distributed.parallel_state as ps
    from vllm.distributed import init_model_parallel_group

    from flaggems_vllm.ops.mega_gdr import mega_gdr_cleanup

    rank, world_size = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(rank)
    enable_custom_op()
    init_device_properties_triton()
    os.environ.setdefault(
        "ASH_MASTER_PORT", str(int(os.environ.get("MASTER_PORT", "8666")) + 100)
    )
    tle.init_communicator()
    ps._PCP = init_model_parallel_group(
        [list(range(world_size))], rank, "hccl", group_name="mega-gdr-bench"
    )

    records = []
    for T, H, NSEG in SHAPES:
        args = _build_inputs(T, H, NSEG)
        records.append(
            [
                T,
                H,
                NSEG,
                _timed(lambda: _ref_fwd(*args)),
                _timed(lambda: _mega_gdr_fwd(*args)),
            ]
        )
    print(_TIMINGS_LINE + json.dumps(records), flush=True)
    mega_gdr_cleanup()


def _timed(fn):
    for _ in range(WARMUP):
        fn()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(ITERS):
        fn()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) / ITERS


def _build_inputs(T, H, NSEG):
    from vllm.distributed import get_pcp_group

    import flaggems_vllm

    L = T // get_pcp_group().world_size
    device = flaggems_vllm.device
    torch.manual_seed(20260827)

    def randn(*shape):
        return torch.randn(*shape, device=device, dtype=torch.float32)

    def normalized(shape):
        return F.normalize(randn(*shape), p=2, dim=-1).to(torch.bfloat16)

    def cat(parts):
        return torch.cat(parts, dim=1).contiguous()

    qs, ks, vs, gs, betas = [], [], [], [], []
    for _ in range(NSEG):
        qs.append(normalized((1, L, H, KEY_DIM)))
        ks.append(normalized((1, L, H, KEY_DIM)))
        vs.append(randn(1, L, H, VALUE_DIM).to(torch.bfloat16))
        gs.append(F.logsigmoid(randn(1, L, H)))
        betas.append(torch.sigmoid(randn(1, L, H)).to(torch.bfloat16))
    q, k, v, beta = cat(qs), cat(ks), cat(vs), cat(betas)
    g = cat(gs)
    state = (0.01 * randn(NSEG, H, KEY_DIM, VALUE_DIM)).to(torch.bfloat16)
    cu_seqlens = torch.arange(0, NSEG * L + 1, L, dtype=torch.int64, device=device)

    rows = (2**18) // (H * CHUNK_SIZE)
    cumsum_block = 1 << (rows - 1).bit_length()
    indices = prepare_chunk_indices(cu_seqlens, CHUNK_SIZE)
    meta = SimpleNamespace(
        block_indices_cumsum=prepare_chunk_indices(cu_seqlens, cumsum_block),
        cu_seqlens_host=tuple(cu_seqlens.tolist()),
        chunk_indices_chunk64=indices,
        chunk_indices_chunk64_host=tuple(indices.flatten().tolist()),
        chunk_offsets_chunk64=prepare_chunk_offsets(cu_seqlens, CHUNK_SIZE),
        chunk_indices_large_block=prepare_chunk_indices(cu_seqlens, 608 * 2),
        update_chunk_offsets_chunk64=None,
        final_chunk_indices_chunk64=None,
        keep_meta=None,
        cu_seqlens_kern=None,
    )
    return q, k, v, g, beta, KEY_DIM**-0.5, state, True, cu_seqlens, meta


def _ref_fwd(
    q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens, meta
):
    _, o, _, final_state, _, _, _ = chunk.chunk_gated_delta_rule_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        prebuilt_meta=meta,
    )
    return o, final_state


def _mega_gdr_fwd(
    q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens, meta
):
    from vllm.distributed import get_pcp_group

    import flaggems_vllm

    group = get_pcp_group()
    g_cum = chunk_local_cumsum(
        g,
        chunk_size=CHUNK_SIZE,
        cu_seqlens=cu_seqlens,
        block_indices=meta.block_indices_cumsum,
    )
    A = chunk_scaled_dot_kkt_fwd(
        k=k,
        beta=beta,
        g_cumsum=g_cum,
        cu_seqlens=cu_seqlens,
        chunk_indices=meta.chunk_indices_chunk64,
        output_dtype=torch.float32,
    )
    A = solve_tril(
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices_large_block=meta.chunk_indices_large_block,
        chunk_indices_bt=meta.chunk_indices_chunk64,
        output_dtype=k.dtype,
    )
    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g_cumsum=g_cum.transpose(1, 2).contiguous(),
        cu_seqlens=cu_seqlens,
        chunk_indices=meta.chunk_indices_chunk64,
    )
    h, v_new, final_state = flaggems_vllm.mega_gdr(
        k=k,
        w=w,
        u=u,
        g=g_cum,
        cu_seqlens=cu_seqlens,
        initial_state=initial_state,
        T=q.shape[1],
        chunk_offsets=meta.chunk_offsets_chunk64,
        cu_seqlens_host=meta.cu_seqlens_host,
        rank=group.rank_in_group,
        world_size=group.world_size,
    )
    q_ascendc = q.to(torch.bfloat16).transpose(1, 2).contiguous()
    k_ascendc = k.to(torch.bfloat16).transpose(1, 2).contiguous()
    g_ascendc = g_cum.transpose(1, 2).contiguous()
    ops = torch.ops._C_ascend
    chunk_fwd_o = getattr(ops, "chunk_fwd_o_vllm", None) or ops.chunk_fwd_o
    o_ascendc = chunk_fwd_o(
        q_ascendc,
        k_ascendc,
        v_new,
        h,
        scale,
        g=g_ascendc,
        g_gamma=None,
        cu_seqlens=meta.cu_seqlens_host,
        chunk_indices=meta.chunk_indices_chunk64_host,
        chunk_size=CHUNK_SIZE,
        transpose_state_layout=False,
    )
    o = o_ascendc.to(torch.bfloat16).transpose(1, 2).contiguous()
    return o, final_state


if __name__ == "__main__":
    _run_rank()
