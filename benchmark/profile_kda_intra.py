# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Repeatable Ascend kernel-time A/B with per-call task CSVs.

Run with PYTHONPATH=src:. and FLAGGEMS_KDA_FLA_ROOT pointing to the pinned FLA
source checkout. The baseline and candidate consume the same physical inputs
and each returns only Aqk and the triangular inverse.
"""

import argparse
import csv
import faulthandler
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
import torch_npu
import triton

import flaggems_vllm as gems
from benchmark.kda_intra_fla_reference import FLA_COMMIT, resolve_fla_intra
from benchmark.test_chunk_kda_fwd_intra import SHAPES, inputs_for_shape
from tests.test_FLA.test_chunk_kda_fwd_intra import reference_tiles


def _profile(path, functions, reverse, rounds):
    names = list(functions)
    order = []
    for i in range(rounds):
        rotated = names[i % len(names) :] + names[: i % len(names)]
        order.extend(reversed(rotated) if reverse else rotated)
    for name, fn in functions.items():
        print("WARMUP", name, flush=True)
        for _ in range(5):
            out = fn()
            torch.npu.synchronize()
            del out
    prof = torch_npu.profiler
    with prof.profile(
        activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
        schedule=prof.schedule(wait=0, warmup=0, active=len(order), repeat=1),
        on_trace_ready=prof.tensorboard_trace_handler(str(path)),
    ) as p:
        time.sleep(0.25)
        for name in order:
            out = functions[name]()
            torch.npu.synchronize()
            del out
            p.step()
    files = list(path.rglob("kernel_details.csv"))
    if len(files) != 1:
        raise RuntimeError(f"expected one kernel_details.csv, got {files}")
    with files[0].open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    by_step = {i: [] for i in range(len(order))}
    for row in rows:
        by_step[int(row["Step Id"])].append(row)
    samples = {n: [] for n in names}
    counts = {n: [] for n in names}
    for i, name in enumerate(order):
        kernels = by_step[i]
        assert kernels and all(float(r["Duration(us)"]) > 0 for r in kernels)
        samples[name].append(sum(float(r["Duration(us)"]) for r in kernels))
        counts[name].append(dict(Counter(r["Name"] for r in kernels)))
    for name, traces in counts.items():
        assert all(trace == traces[0] for trace in traces), (name, traces)
    return dict(
        order=order,
        kernel_csv=str(files[0]),
        samples_us=samples,
        kernel_counts={n: c[0] for n, c in counts.items()},
    )


def _errors(got, ref):
    stats = []
    for x, y in zip(got, ref):
        x, y = x.float(), y.float()
        e = x - y
        entry = dict(
            max_abs=float(e.abs().max()),
            relative_rmse=float(
                e.square().mean().sqrt() / (y.square().mean().sqrt() + 1e-12)
            ),
        )
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        torch.testing.assert_close(x, y, atol=0.003, rtol=0.03)
        assert entry["relative_rmse"] <= 0.025
        stats.append(entry)
    return stats


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", type=int, required=True, choices=range(len(SHAPES)))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--reverse", action="store_true")
    cli.add_argument("--rounds", type=int, default=7)
    config = cli.parse_args()
    faulthandler.dump_traceback_later(180, repeat=True)
    assert gems.vendor_name == "ascend"
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    assert not config.output.exists()
    config.output.mkdir(parents=True)
    shape = SHAPES[config.case]
    print(
        "ENV",
        gems.__file__,
        torch.__version__,
        torch_npu.__version__,
        triton.__version__,
        torch.npu.get_device_name(),
        FLA_COMMIT,
        flush=True,
    )
    print("CASE", config.case, shape, flush=True)
    ref = resolve_fla_intra(os.environ["FLAGGEMS_KDA_FLA_ROOT"])
    args, kwargs = inputs_for_shape(shape, torch.bfloat16)
    functions = {
        "fla": lambda: ref(*args, **kwargs),
        "gems": lambda: gems.chunk_kda_fwd_intra(*args, **kwargs),
    }
    reference = functions["fla"]()
    torch.npu.synchronize()
    output = functions["gems"]()
    torch.npu.synchronize()
    errors = _errors(output, reference)
    reference_tiles(args, kwargs, reference, sampled=True)
    reference_tiles(args, kwargs, output, sampled=True)
    repeated = functions["gems"]()
    for x, y in zip(output, repeated):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
    del reference, output, repeated
    print("CHECK_PASS", errors, flush=True)
    record = _profile(
        config.output / "profile", functions, config.reverse, config.rounds
    )
    # Also record synchronized eager-call latency for the entry's host guard.
    wall = {n: [] for n in functions}
    for i in range(5):
        for name in list(functions) if i % 2 == 0 else list(functions)[::-1]:
            torch.npu.synchronize()
            start = time.perf_counter()
            out = functions[name]()
            torch.npu.synchronize()
            wall[name].append((time.perf_counter() - start) * 1e6)
            del out
    record.update(
        case=config.case,
        shape=shape,
        errors=errors,
        wall_us=wall,
        baseline_commit=FLA_COMMIT,
    )
    (config.output / "record.json").write_text(json.dumps(record, indent=2))
    print(
        "RESULT",
        {n: statistics.median(x) for n, x in record["samples_us"].items()},
        record["kernel_counts"],
        flush=True,
    )
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
