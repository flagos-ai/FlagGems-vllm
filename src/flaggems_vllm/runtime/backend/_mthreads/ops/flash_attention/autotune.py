# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import inspect
import json
import logging
import math
import os
import statistics
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from threading import RLock

import torch
import triton
from triton.compiler.errors import CompilationError

from flaggems_vllm.runtime import get_tuned_config
from flaggems_vllm.runtime.backend._mthreads.ops.flash_attention.common import (
    AttentionPlan,
    compile_only,
    current_config,
    is_compiling,
    use_config,
)
from flaggems_vllm.runtime.flash_attention import split_workspace_bytes
from flaggems_vllm.utils.libentry import libcache

ROUTES = (
    "generic",
    "decode_tile",
    "bounded",
    "tle",
    "descriptor",
    "single_kv",
    "tle_decode",
    "warp",
    "warp_classified",
)
FAMILIES = ("direct", "packed_decode", "compact", "split_kv", "split_decode")
MAX_CANDIDATES = 40
MAX_PARTIAL_BYTES = 64 * 1024 * 1024
COMPILER_ENVIRONMENT = (
    "TRITON_MUSA_ENABLE_LLC_OPT",
    "TRITON_MUSA_ENABLE_LLVM_SLP",
    "TRITON_MUSA_VERSION",
    "TRITON_DEFAULT_FP_FUSION",
)


def compiler_environment(environ):
    return tuple((name, environ.get(name, "unset")) for name in COMPILER_ENVIRONMENT)


@dataclass(frozen=True)
class Candidate:
    route: str
    plan: AttentionPlan
    gather_tile: int = 0
    gather_warps: int = 0
    pack: int = 0
    compact: int = -1
    task_order: int = 0
    qk_splits: int = 1
    scalar_bound: int = 0

    def values(self):
        return dict(
            ROUTE=ROUTES.index(self.route),
            FAMILY=FAMILIES.index(self.plan.family),
            BM=self.plan.block_m,
            BN=self.plan.block_n,
            WARPS=self.plan.num_warps,
            STAGES=self.plan.num_stages,
            SPLITS=self.plan.num_splits,
            HEAD_PACK=self.plan.head_pack,
            GATHER_TILE=self.gather_tile,
            GATHER_WARPS=self.gather_warps,
            PACK=self.pack,
            COMPACT=self.compact,
            TILE_ORDER=self.task_order,
            QK_SPLITS=self.qk_splits,
            SCALAR_BOUND=self.scalar_bound,
        )


@dataclass(frozen=True)
class Problem:
    maxq: int
    maxk: int
    total: int
    heads: int
    groups: int
    dim: int
    batch: int
    routes: tuple


def candidates(problem, default, templates):
    """Keep the heuristic seed and each legal family before parameter neighbours."""
    result = [default]
    for template in templates:
        values = template.kwargs
        route = (
            default.route if values.get("ROUTE", -1) < 0 else ROUTES[values["ROUTE"]]
        )
        if route not in problem.routes:
            continue
        plan = default.plan
        if route == "generic":
            splits = values.get("SPLITS", plan.num_splits)
            if splits > 1:
                family = (
                    "split_decode"
                    if problem.maxq == 1 and problem.groups <= 16
                    else "split_kv"
                )
            elif problem.maxq == 1 and problem.groups <= 16:
                family = "packed_decode"
            else:
                family = (
                    "compact"
                    if values.get("COMPACT", int(plan.family == "compact")) == 1
                    else "direct"
                )
            plan = replace(
                plan,
                family=family,
                block_m=values.get("BM", plan.block_m),
                block_n=values.get("BN", plan.block_n),
                num_warps=values.get("WARPS", plan.num_warps),
                num_stages=values.get("STAGES", plan.num_stages),
                num_splits=splits,
                head_pack=values.get("HEAD_PACK", plan.head_pack),
            )
            if not legal_plan(problem, plan):
                continue
        elif route == "single_kv":
            plan = replace(
                plan,
                block_m=values.get("BM", plan.block_m),
                num_warps=values.get("WARPS", plan.num_warps),
            )
            if plan.block_m not in (0, 1, 4, 8, 16) or plan.num_warps not in (4, 8):
                continue
            if plan.block_m == 0 and plan.num_warps != 4:
                continue
        elif route == "tle_decode":
            plan = replace(
                plan,
                block_m=values.get("BM", 32),
                num_warps=values.get("WARPS", 4),
            )
            if plan.block_m != 32 or plan.num_warps != 4:
                continue
        elif route in ("warp", "warp_classified"):
            if problem.dim == 128:
                if values.get("BM", 32) != 32:
                    continue
                bm = 32
            else:
                bm = values.get("BM", 64)
            plan = replace(
                plan,
                block_m=bm,
                block_n=64,
                num_warps=4,
                num_stages=1,
            )
            if plan.block_m not in (32, 64):
                continue
        candidate = Candidate(
            route,
            plan,
            values.get("GATHER_TILE", 0),
            values.get("GATHER_WARPS", 0),
            values.get("PACK", 0),
            values.get("COMPACT", -1),
            values.get("TILE_ORDER", 0),
            values.get("QK_SPLITS", 1),
            values.get("SCALAR_BOUND", 0),
        )
        if candidate.pack and (problem.groups % candidate.pack or candidate.pack > 8):
            continue
        if candidate.gather_tile not in (
            0,
            16,
            32,
            64,
        ) or candidate.gather_warps not in (0, 4, 8):
            continue
        if route not in (
            "bounded",
            "tle",
            "descriptor",
            "warp",
            "warp_classified",
        ) and (candidate.gather_tile or candidate.gather_warps or candidate.pack):
            continue
        if route not in ("bounded", "warp", "warp_classified") and candidate.pack:
            continue
        if route not in ("bounded", "generic", "warp") and candidate.compact != -1:
            continue
        if route in ("warp", "warp_classified") and candidate.pack not in (
            0,
            1,
            2,
            4,
            8,
        ):
            continue
        if route == "warp_classified" and candidate.pack not in (0, 1):
            continue
        if candidate.task_order not in (0, 1):
            continue
        if candidate.task_order and route not in ("warp", "warp_classified"):
            continue
        if candidate.qk_splits not in (1, 2) or candidate.scalar_bound not in (0, 1):
            continue
        if candidate.qk_splits != 1 and route != "bounded":
            continue
        if candidate.scalar_bound and route not in (
            "bounded",
            "warp",
            "warp_classified",
        ):
            continue
        if candidate not in result:
            result.append(candidate)
        if len(result) == MAX_CANDIDATES:
            break
    return result


def legal_plan(problem, plan):
    if plan.block_m not in (16, 32, 64) or plan.block_n not in (32, 64):
        return False
    if plan.num_warps not in (4, 8) or plan.num_stages not in (1, 2):
        return False
    if plan.head_pack not in (1, 4, 8) or problem.groups % plan.head_pack:
        return False
    if plan.num_splits not in (1, 2, 4, 8, 16, 32):
        return False
    if plan.num_splits > 1:
        if problem.maxk < 8192 or problem.total > 256:
            return False
        if (
            plan.num_splits * problem.total * problem.heads * (problem.dim + 1) * 4
            > MAX_PARTIAL_BYTES
        ):
            return False
    if plan.family == "compact" and not 1 < problem.batch <= 128:
        return False
    return True


logger = logging.getLogger(__name__)
_MEMORY = {}
_WARMED = set()
_LOCK = RLock()
TUNING_RECORDS = {}
_TABLE = "mthreads_attention_pipeline_bucketed"
RESOURCE_ERRORS = (
    CompilationError,
    triton.OutOfResources,
    ValueError,
    RuntimeError,
    AssertionError,
)


@lru_cache(None)
def cache_table():
    # Compiler fingerprints cannot isolate incompatible Config table schemas.
    config = triton.Config({}, num_warps=4, num_stages=1)
    fields = sorted(
        (name, type(value).__name__)
        for name, value in config.all_kwargs().items()
        if isinstance(value, (int, float, str))
    )
    schema = json.dumps((triton.__version__, fields), separators=(",", ":"))
    return _TABLE + "_" + hashlib.sha256(schema.encode()).hexdigest()[:16]


@lru_cache(None)
def fingerprint(device):
    from triton._C import libtriton
    from triton.compiler.compiler import make_backend

    backend = make_backend(triton.runtime.driver.active.get_current_target())
    try:
        compiler_path = Path(inspect.getfile(type(backend)))
    except (TypeError, OSError):
        # Native backends may expose only a stable backend hash.
        compiler_path = None

    root = Path(__file__).resolve().parent
    files = sorted(root.glob("*.py")) + sorted(root.glob("*.bc"))
    files += [
        root.parents[1] / "tune_configs.yaml",
        root.parents[3] / "flash_attention.py",
    ]
    files += [
        Path(path)
        for path in dict(backend.parse_options({}).extern_libs or ()).values()
    ]
    if compiler_path is not None:
        files.append(compiler_path)
    digest = hashlib.sha256()
    digest.update(type(backend).__module__.encode())
    digest.update(type(backend).__qualname__.encode())
    digest.update(str(backend.hash()).encode())
    for path in files:
        digest.update(path.name.encode())
        digest.update(
            path.read_bytes().replace(b"\r\n", b"\n")
            if path.suffix != ".bc"
            else path.read_bytes()
        )
    # Compiler Python files alone do not identify a rebuilt native backend.
    with Path(libtriton.__file__).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    properties = torch.musa.get_device_properties(device)
    hardware = tuple(
        str(getattr(properties, name, "unknown"))
        for name in (
            "name",
            "major",
            "minor",
            "multi_processor_count",
            "total_memory",
        )
    )
    return (triton.__version__, torch.__version__, hardware, digest.hexdigest())


def bucket_length(length, step):
    if length <= step:
        return 1 << (length - 1).bit_length() if length else 0
    width = max(step, 1 << max(0, length.bit_length() - 5))
    return (length + width - 1) // width * width


def tensor_layout(tensor, *, page_table=False):
    if tensor is None:
        return None
    # Keep the layout and alignment classes that can affect loads or descriptors.
    address = tensor.data_ptr()
    alignment = min(128, address & -address) if address else 128
    stride = (
        (tensor.is_contiguous(), tensor.stride(-1)) if page_table else tensor.stride()
    )
    return (tensor.ndim, stride, str(tensor.dtype), alignment)


def tuning_key(tensors, semantics, problem, default, device, page, cache_chunk):
    partial_bytes = split_workspace_bytes(problem.total, problem.heads, problem.dim)
    max_splits = (
        min(32, MAX_PARTIAL_BYTES // partial_bytes)
        if problem.maxk >= 8192 and problem.total <= 256 and partial_bytes
        else 0
    )
    metadata = tuple(
        tensor_layout(tensor, page_table=index == 7)
        for index, tensor in enumerate(tensors)
    )
    payload = (
        fingerprint(device),
        metadata,
        semantics,
        (
            problem.heads,
            problem.groups,
            problem.dim,
            page,
            bucket_length(problem.maxq, 64),
            bucket_length(problem.maxk, 1024),
            bucket_length(problem.total, 64),
            bucket_length(problem.batch, 8),
            1 < problem.batch <= 128,
            max_splits,
            (problem.batch + cache_chunk - 1) // cache_chunk if cache_chunk else 0,
        ),
        problem.routes,
        tuple(default.values().values()),
        compiler_environment(os.environ),
    )
    return (json.dumps(payload, separators=(",", ":"), allow_nan=False),)


def graph_bench(fn, rep=5, quantiles=None):
    """Measure whole-pipeline MUSA Graph replay."""
    device = torch.musa
    device.synchronize()
    stream = device.Stream()
    stream.wait_stream(device.current_stream())
    with device.stream(stream):
        for _ in range(3):
            fn()
        start, end = device.Event(enable_timing=True), device.Event(enable_timing=True)
        start.record()
        for _ in range(3):
            fn()
        end.record()
        stream.synchronize()
        estimate = start.elapsed_time(end) / 3
        count = min(256, max(1, math.ceil(rep / max(estimate, 1e-4))))
        graph = device.MUSAGraph()
        with device.graph(graph, stream=stream):
            for _ in range(count):
                fn()
        samples = []
        for _ in range(5):
            start.record()
            graph.replay()
            end.record()
            stream.synchronize()
            samples.append(start.elapsed_time(end) / count)
    ordered = sorted(samples)
    if quantiles is not None:
        return [ordered[round(q * (len(ordered) - 1))] for q in quantiles]
    return statistics.median(samples)


def compile_candidate(fn, candidate):
    with use_config(candidate), compile_only() as kernels:
        fn()
    if not kernels:
        raise RuntimeError("No MThreads kernels compiled for attention candidate")
    resources = [
        dict(
            name=k.name, registers=k.n_regs, spills=k.n_spills, shared=k.metadata.shared
        )
        for k in kernels
    ]
    if any(k["spills"] >= 40 for k in resources):
        raise ValueError(f"Attention candidate exceeds spill limit: {resources}")
    return resources


def measure_candidate(fn, candidate, rep=5):
    with use_config(candidate):
        latency = graph_bench(fn, rep=rep)
    if not math.isfinite(latency) or latency <= 0:
        raise RuntimeError(f"Invalid tuning latency: {latency}")
    return latency


def confirm_selection(fn, reference, finalists):
    """Compare several finalists while resisting positive timing interference."""
    contenders = tuple(dict.fromkeys((reference, *finalists)))
    if len(contenders) == 1:
        return reference, {}
    samples = {candidate: [] for candidate in contenders}
    for index in range(5):
        offset = index % len(contenders)
        order = contenders[offset:] + contenders[:offset]
        for candidate in order:
            samples[candidate].append(measure_candidate(fn, candidate, rep=20))
    # Reject inflated timings and single low outliers; keep the seed below 1% gain.
    scores = {candidate: sorted(values)[1] for candidate, values in samples.items()}
    winner = reference
    for candidate in contenders[1:]:
        if scores[candidate] < scores[winner] * 0.99:
            winner = candidate
    return winner, samples


def run(fn, key, problem, default, *, tune_single_kernel=False):
    override = current_config()
    if override is not None or is_compiling():
        with use_config(override or default):
            return fn()
    if os.environ.get("MTHREADS_FA_AUTOTUNE", "1") == "0":
        with use_config(default):
            result = fn()
        _WARMED.add(key)
        return result
    if tune_single_kernel:
        with use_config(default):
            return fn(tune=True)
    if torch.musa.is_current_stream_capturing():
        selected = _MEMORY.get(key)
        if selected is None:
            if key not in _WARMED:
                raise RuntimeError(
                    "Warm up this attention workload before MUSA Graph capture"
                )
            selected = default
        with use_config(selected):
            return fn()
    with _LOCK:
        selected = _MEMORY.get(key)
        if selected is None:
            pool = candidates(
                problem, default, get_tuned_config("flash_attn_varlen_mthreads")
            )
            table = cache_table()
            cache = libcache[table]
            saved = cache.get(key)
            if saved is not None:
                selected = next((c for c in pool if c.values() == saved.kwargs), None)
            if selected is None:
                records = []
                best_ms = float("inf")
                reference = None
                measured = []
                for candidate in pool:
                    record = dict(config=candidate.values())
                    try:
                        record["resources"] = compile_candidate(fn, candidate)
                        latency = measure_candidate(fn, candidate)
                        if reference is None:
                            reference = candidate
                        record.update(status="measured", latency_ms=latency)
                        measured.append((latency, candidate))
                        config = triton.Config(
                            candidate.values(), num_warps=4, num_stages=1
                        )
                        libcache[(table, key)][config] = (latency, latency, latency)
                        if latency < best_ms * 0.99:
                            best_ms, selected = latency, candidate
                    except RESOURCE_ERRORS as error:
                        record.update(status="rejected", error=str(error))
                        logger.debug(
                            "Rejected attention candidate %s: %s", candidate, error
                        )
                    records.append(record)
                TUNING_RECORDS[key] = records
                if selected is None:
                    raise RuntimeError(f"No legal attention configuration: {records}")
                finalists = [
                    candidate
                    for _, candidate in sorted(measured, key=lambda item: item[0])[:3]
                ]
                selected, confirmations = confirm_selection(fn, reference, finalists)
                for candidate, samples in confirmations.items():
                    for record in records:
                        if record["config"] == candidate.values():
                            record["confirmation_ms"] = samples
                            record["confirmation_score_ms"] = sorted(samples)[1]
                    low, _, _, high = statistics.quantiles(
                        samples, n=5, method="inclusive"
                    )
                    config = triton.Config(
                        candidate.values(), num_warps=4, num_stages=1
                    )
                    libcache[(table, key)][config] = (
                        statistics.median(samples),
                        low,
                        high,
                    )
                cache[key] = triton.Config(selected.values(), num_warps=4, num_stages=1)
            _MEMORY[key] = selected
    with use_config(selected):
        result = fn()
    _WARMED.add(key)
    return result
