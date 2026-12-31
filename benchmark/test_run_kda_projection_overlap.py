# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""TP8 projection timings on NVIDIA, T-Head, MThreads, MetaX, Hygon and Ascend.

Timings exercise the public operator. T-Head reports the median of 50 PPU
Event samples against the recorded NVIDIA mean. Ascend measures device kernel
time with do_bench_npu. The reference runs outside the timed region.
"""

import hashlib
import math
import os
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, median

import pytest
import torch
import triton

import flaggems_vllm as gems
from baseline import run_kda_projection_overlap as workload
from benchmark.base import Benchmark
from benchmark.conftest import (
    NVIDIA_REFERENCE_CHIPS,
    Config,
    baseline_path,
    kda_benchmark_cases,
    update_result,
)
from benchmark.consts import _chip_matches, collector_relative_scaling_factor
from benchmark.utils import TIMED_CALLS, TIMING_PROTOCOL, WARMUP_CALLS, event_samples

EQUIVALENT_VENDORS = {
    "thead": "PPU",
    "mthreads": "MUSA",
    "metax": "MetaX",
    "hygon": "Hygon",
    "ascend": "Ascend NPU",
    "enflame": "GCU",
}
IS_MUSA = gems.vendor_name == "mthreads"
DEVICE_FN = gems.runtime.torch_device_fn

pytestmark = [
    pytest.mark.skipif(
        gems.vendor_name not in ("nvidia", *EQUIVALENT_VENDORS)
        or not DEVICE_FN.is_available()
        or (
            gems.vendor_name == "nvidia"
            and torch.cuda.get_device_capability() != (9, 0)
        ),
        reason="Hopper, T-Head PPU, MThreads MUSA, MetaX, Hygon or Ascend required",
    ),
]

OP_NAME = "run_kda_projection_overlap"
REPORT_BELOW_SPEEDUP = 0.95
PPU_TIMING_PROTOCOL = TIMING_PROTOCOL.replace("-mean", "-median")


def _positive(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _spec(tensor):
    return dict(
        shape=list(tensor.shape),
        stride=list(tensor.stride()),
        dtype=str(tensor.dtype),
        storage_offset=tensor.storage_offset(),
    )


def _equivalent_baseline(m, args):
    # The operator benchmark uses fixed warmup and measurement counts.
    if Config.mode.value != "kernel" or Config.parallel:
        raise ValueError(
            "KDA equivalent timing requires serial --mode kernel, no Graph"
        )
    baseline = Config.base_data
    if not isinstance(baseline, dict):
        raise ValueError("A matching NVIDIA baseline is required")
    entry = baseline.get(OP_NAME, {})
    collection = entry.get("_collection", {})
    factors = baseline.get("_scaling_factors", {})
    collector = collection.get("reference_chip")
    scaling_reference = factors.get("reference_chip")
    if (
        collector not in NVIDIA_REFERENCE_CHIPS
        or scaling_reference not in NVIDIA_REFERENCE_CHIPS
    ):
        raise ValueError(
            f"Unsupported KDA latency collector {collector!r} or scaling reference {scaling_reference!r}"
        )
    # Merged files can describe a different GPU at the top level. Use the
    # operator's own collection metadata for its latency provenance.
    environment = collection.get("environment", entry.get("collection_environment"))
    if environment is None:
        environment = baseline.get("_environment", {})
        expected_gpus = (collector, scaling_reference)
    else:
        expected_gpus = (collector,)
    gpu_name = environment.get("hardware", {}).get("gpu", {}).get("name")
    if not any(_chip_matches(chip, gpu_name) for chip in expected_gpus):
        raise ValueError(
            f"KDA baseline GPU {gpu_name!r} does not match {expected_gpus}"
        )
    record = entry.get("shapes", {}).get(str([m, 7168]), {}).get("torch.bfloat16")
    if (
        not record
        or record.get("status") != "success"
        or record.get("error")
        or record.get("error_msg")
        or not _positive(record.get("latency_ms"))
    ):
        raise ValueError(f"Missing or invalid NVIDIA Event latency for M={m}")
    for source in (collection, record):
        expected = dict(
            timing_protocol=TIMING_PROTOCOL,
            graph=False,
            warmup_calls=WARMUP_CALLS,
            timed_calls=TIMED_CALLS,
            aggregation="mean",
            timing_device="CUDA Event",
        )
        if any(source.get(key) != value for key, value in expected.items()):
            raise ValueError(
                "KDA NVIDIA baseline must use the no-Graph CUDA Event mean protocol"
            )
    config = record.get("config", {})
    inputs = dict(
        zip(("hidden_states", "packed_weight", "f_b_weight"), map(_spec, args[:3]))
    )
    if (
        config.get("inputs") != inputs
        or config.get("dims") != dict(tokens=m, hidden_size=7168)
        or config.get("dtype") != "torch.bfloat16"
        or config.get("layout") != "contiguous inputs"
        or config.get("aux_stream") is not True
        or collection.get("aux_stream") is not True
        or args[3] is None
    ):
        raise ValueError(
            "KDA inputs differ from the baseline shape/stride/dtype/aux-stream workload"
        )
    gpu = DEVICE_FN.get_device_name()
    chips = [
        c
        for c in factors.get("chips", [])
        if c.get("vendor") == gems.vendor_name
        and (gems.vendor_name == "enflame" or _chip_matches(c.get("chip"), gpu))
    ]
    if len(chips) != 1:
        raise ValueError(f"Expected one exact hardware factor for {gpu}")
    unit = record.get("bottle_neck_unit")
    if (
        collector != scaling_reference
        and sum(
            c.get("vendor") == "nvidia" and c.get("chip") == collector
            for c in factors["chips"]
        )
        != 1
    ):
        raise ValueError(f"Expected one NVIDIA hardware factor for {collector}")
    factor = collector_relative_scaling_factor(
        factors, chips[0], collector, unit, torch.bfloat16
    )
    return record, factor, collection, gpu


def _report_speedup(tokens, speedup):
    if not _positive(speedup):
        raise ValueError(f"Invalid KDA equivalent speedup: {speedup}")
    summary = Config.performance_summaries.setdefault(
        OP_NAME,
        dict(
            threshold=REPORT_BELOW_SPEEDUP,
            measured_points=0,
            cases=[],
            below_threshold=[],
        ),
    )
    case = dict(tokens=tokens, normalized_speedup=speedup)
    summary["cases"].append(case)
    summary["measured_points"] += 1
    if speedup < REPORT_BELOW_SPEEDUP:
        summary["below_threshold"].append(case)
    print(f"M={tokens}  等效加速比={speedup:.6f}")


def _measure_projection(args):
    def run():
        return gems.run_kda_projection_overlap(*args)

    if gems.vendor_name == "ascend":
        from triton.backends.ascend.testing import do_bench_npu

        def run_on_npu():
            outputs = run()
            # Each measured call starts with the auxiliary stream idle. MSPTI
            # can otherwise enqueue the next call while this one is in flight.
            DEVICE_FN.synchronize()
            return outputs

        latency = do_bench_npu(run_on_npu, warmup=WARMUP_CALLS, active=TIMED_CALLS)
        if not _positive(latency):
            raise ValueError(f"do_bench_npu returned an invalid KDA latency: {latency}")
        return latency, dict(aggregation="mean")

    label = EQUIVALENT_VENDORS[gems.vendor_name]
    samples = event_samples(run, DEVICE_FN)
    if len(samples) != TIMED_CALLS or not all(map(_positive, samples)):
        raise ValueError(
            f"KDA requires {TIMED_CALLS} positive finite {label} Event samples"
        )
    use_median = gems.vendor_name == "thead"
    latency = median(samples) if use_median else fmean(samples)
    return latency, dict(
        aggregation="median" if use_median else "mean",
        timing_protocol=PPU_TIMING_PROTOCOL if use_median else TIMING_PROTOCOL,
        timing_device=f"{label} Event (torch.{gems.device}.Event)",
        event_samples_ms=samples,
    )


def _equivalent_run(m, args, baseline_file):
    record, factor, collection, gpu = _equivalent_baseline(m, args)
    outputs = gems.run_kda_projection_overlap(*args)
    if (
        dict(zip(("qkvg", "g1", "beta"), map(_spec, outputs)))
        != record["config"]["outputs"]
    ):
        raise ValueError(
            "KDA output shape/stride/dtype differs from the baseline workload"
        )
    # Validate every performance shape outside the timed region, including M=64
    # and M=128. This reference never supplies the performance denominator.
    for actual, expected in zip(outputs, workload.reference(*args[:3]), strict=True):
        torch.testing.assert_close(
            actual.float(),
            expected.float(),
            rtol=0.012,
            atol=max(0.01, 0.015 * expected.abs().max().item()),
        )
    latency, timing = _measure_projection(args)
    raw = record["latency_ms"] / latency
    repo = Path(__file__).resolve().parents[1]
    sources = (
        Path(__file__),
        Path(workload.__file__),
        repo / "benchmark/utils.py",
        repo / "src/flaggems_vllm/ops/run_kda_projection_overlap.py",
        repo
        / "src/flaggems_vllm/runtime/backend"
        / f"_{gems.vendor_name}/ops/{OP_NAME}.py",
    )
    reference_chip = collection["reference_chip"]
    runtime_versions = (
        dict(
            musa_sdk_version=getattr(torch.version, "musa", None),
            torch_musa=getattr(DEVICE_FN, "__version__", None),
        )
        if IS_MUSA
        else dict(cuda=torch.version.cuda)
    )
    if gems.vendor_name == "metax":
        runtime_versions["maca"] = getattr(torch.version, "maca", None)
    if gems.vendor_name == "hygon":
        runtime_versions = dict(hip=torch.version.hip, reported_device=gpu)
        if gpu.strip().upper() == "BW":
            gpu = os.environ["HYGON_CHIP_MODEL"].strip()
    if gems.vendor_name == "ascend":
        runtime_versions = dict(
            torch_npu=version("torch-npu"), cann=getattr(torch.version, "cann", None)
        )
        collection = {
            key: value
            for key, value in collection.items()
            if key not in ("timing_device", "timing_protocol", "event_samples_sha256")
        }
    details = dict(
        tokens=m,
        dims=dict(tokens=m, hidden_size=7168),
        dtype="torch.bfloat16",
        baseline_key=str([m, 7168]),
        mode="eager",
        graph=False,
        reference_chip=reference_chip,
        scaling_reference_chip=Config.base_data["_scaling_factors"]["reference_chip"],
        performance_reference=f"{reference_chip} hardware-normalized",
        backend=gems.vendor_name,
        target_chip=gpu,
        baseline_latency_ms=record["latency_ms"],
        gems_latency_ms=latency,
        hardware_factor=factor,
        raw_speedup=raw,
        baseline_bottleneck=record["bottle_neck_unit"],
        baseline_collection=collection,
        **timing,
        warmup_calls=WARMUP_CALLS,
        timed_calls=TIMED_CALLS,
        config=record["config"],
        baseline_file=str(baseline_file),
        baseline_sha256=hashlib.sha256(baseline_file.read_bytes()).hexdigest(),
        environment=dict(
            torch=torch.__version__,
            triton=triton.__version__,
            **runtime_versions,
            device_properties=str(
                DEVICE_FN.get_device_properties(DEVICE_FN.current_device())
            ),
            source_sha256={
                str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sources
            },
        ),
    )
    if reference_chip == "H100":
        details.update(h100_latency_ms=record["latency_ms"], h100_collection=collection)
    if gems.vendor_name != "thead":
        op = gems.run_kda_projection_overlap
        details["dispatch"] = dict(path=f"{op.__module__}.{op.__name__}")
        if gems.vendor_name == "ascend":
            details["dispatch"]["implementation"] = "ascend_triton"
    elif m >= 15:
        from flaggems_vllm.runtime.backend._thead.ops.run_kda_projection_overlap import (
            _decode_schedule,
        )

        bm, bn, bk, gm, gn, mode, runtime, stages = _decode_schedule(m)
        details["dispatch"] = dict(
            path="triton_fused_projection",
            block_m=bm,
            block_n=bn,
            block_k=bk,
            gate_rows=gm,
            gate_cols=gn,
            gate_splits=56,
            async_load_mode=mode,
            runtime_loop=runtime,
            num_stages=stages,
        )
    else:
        details["dispatch"] = dict(
            path="triton_fused_decode",
            block_m=16,
            block_n=64,
            block_k=64 if m <= 8 else 128,
            gate_rows=min(1 << (m - 1).bit_length(), 8) if m <= 8 else 4,
        )
    return details


def _device_inputs(m):
    if gems.device == "cuda":
        return workload.inputs(m)
    options = {"device": gems.device, "dtype": torch.bfloat16}
    return (
        torch.randn((m, 7168), **options),
        torch.randn((6288, 7168), **options),
        torch.randn((1536, 128), **options),
        DEVICE_FN.Stream(),
        (DEVICE_FN.Event(), DEVICE_FN.Event()),
    )


class ProjectionBenchmark(Benchmark):
    def __init__(self, m, baseline_file=None):
        native = None if gems.vendor_name in EQUIVALENT_VENDORS else workload.native()
        super().__init__(
            op_name=OP_NAME,
            torch_op=native,
            gems_op=gems.run_kda_projection_overlap,
            dtypes=[torch.bfloat16],
        )
        self.tokens = m
        self.baseline_file = baseline_file

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(self.tokens,)]
        self.shape_desc = "tokens"

    def get_input_iter(self, dtype):
        torch.manual_seed(42)
        # Keep the auxiliary stream and its events together with the tensors.
        yield (_device_inputs(self.tokens),)

    def record_shapes(self, args):
        shape = {"dims": {"tokens": self.tokens, "hidden_size": 7168}}
        if self.torch_op is None:
            shape["baseline_key"] = str(list(args[0].shape))
        return shape

    def get_latency(self, op, args):
        if self.torch_op is None:
            self.measurement = _equivalent_run(self.tokens, args, self.baseline_file)
            return self.measurement["gems_latency_ms"]
        samples = event_samples(lambda: op(*args), torch.cuda)
        if len(samples) != TIMED_CALLS or not all(map(_positive, samples)):
            raise ValueError(
                f"KDA requires {TIMED_CALLS} positive finite Event samples"
            )
        return fmean(samples)

    def get_baseline_scaling_factor(self, record, dtype):
        # The collector can differ from the merged file's reference chip.
        if self.torch_op is None:
            return self.measurement["hardware_factor"]
        return super().get_baseline_scaling_factor(record, dtype)

    def record_result(self, data):
        (row,) = data["result"]
        if self.torch_op is None:
            if row["compared_speedup"] is None:
                raise ValueError("KDA equivalent timing requires a measured latency")
            # optest displays only speedup in its dtype and operator averages.
            row["speedup"] = row["compared_speedup"]
            row["kda_measurement"] = self.measurement
        else:
            row["kda_measurement"] = dict(
                tokens=self.tokens,
                mode="eager",
                dtype="bfloat16",
                native_ms=row["latency_base"],
                gems_ms=row["latency"],
                performance_reference="live native vLLM on the same GPU",
                hardware_factor=1.0,
                warmup_calls=WARMUP_CALLS,
                timed_calls=TIMED_CALLS,
            )
        speedup = row["speedup"]
        if speedup is not None:
            _report_speedup(self.tokens, speedup)
            row["kda_measurement"].update(speedup=speedup, normalized_speedup=speedup)
        update_result(self.op_name, data, merge_by_dtype=True)


# optest looks for op_timeout and the operator marker on the same function.
@pytest.mark.op_timeout(12600)
@pytest.mark.run_kda_projection_overlap
@pytest.mark.parametrize("m", kda_benchmark_cases())
def test_run_kda_projection_overlap(m, request):
    baseline_file = (
        baseline_path(OP_NAME, request.config.getoption("--base-data"))
        if gems.vendor_name in EQUIVALENT_VENDORS
        else None
    )
    if gems.vendor_name == "enflame" and Config.base_data is None:
        from benchmark.conftest import read_baseline

        Config.base_data = read_baseline(baseline_file)
    bench = ProjectionBenchmark(m, baseline_file)
    bench.run()
