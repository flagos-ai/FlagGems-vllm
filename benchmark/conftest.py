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

import csv
import hashlib
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import pytest
import torch
import yaml

# Enable vllm-ascend custom ops BEFORE importing flaggems_vllm below: that
# import probes the NPU device/backend, and CANN nnopbase snapshots
# ASCEND_CUSTOM_OPP_PATH at that moment. The lazy enable_custom_op() inside
# individual baselines comes after it, i.e. too late, and custom ops then
# fail with "The tiling function does not exist" (EZ1008).
try:
    from vllm_ascend.utils import enable_custom_op

    enable_custom_op()
except ImportError:
    pass

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn

from . import consts

device = flaggems_vllm.device
vendor_name = flaggems_vllm.vendor_name
recordLogger = logging.getLogger("flag_gems_benchmark")
recordLogger.propagate = False
Config = None

BUILTIN_MARKS = (
    "parametrize",
    "skip",
    "skipif",
    "usefixtures",
    "filterwarnings",
    "op_timeout",
    "timeout",
    "tryfirst",
    "trylast",
)
REGISTERED_MARKS = []
TEST_RESULTS = {}
REPORT_FILE = "benchmark_result.json"


_METAX_EXCLUDED_BENCHMARKS = {
    Path(__file__).parent / name
    for name in (
        "test_FLA/test_chunk_kda.py",
        "test_deepseek_v4_attention_fused_q_kv_rmsnorm.py",
        "test_gemma_rms_norm.py",
    )
}


class _ExcludedBenchmarkFile(pytest.File):
    def collect(self):
        return ()


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makemodule(module_path, parent):
    # Explicit pytest file arguments bypass collect_ignore. An empty file
    # collector handles both directory discovery and explicit file selection.
    if vendor_name == "metax" and module_path in _METAX_EXCLUDED_BENCHMARKS:
        return _ExcludedBenchmarkFile.from_parent(parent, path=module_path)
    return None


def update_result(op, data, *, merge_by_dtype=False):
    if not Config.record_json:
        return

    groups = TEST_RESULTS.setdefault(op, {}).setdefault("details", [])
    if merge_by_dtype:
        # The report reader expects all shapes for a dtype in a single result list.
        for group in groups:
            if group["dtype"] == data["dtype"]:
                group["result"].extend(data["result"])
                return
    groups.append(data)


def emit_record_logger(message: str) -> None:
    if not Config.record_log:
        return

    if recordLogger.handlers:
        handler = recordLogger.handlers[0]
        if getattr(handler, "stream", None) is None:
            handler.acquire()
            try:
                handler.stream = handler._open()
            finally:
                handler.release()

    recordLogger.info(message)


class BenchConfig:
    def __init__(self):
        self.mode = consts.BenchMode.KERNEL
        self.bench_level = consts.BenchLevel.COMPREHENSIVE
        self.warm_up = consts.DEFAULT_WARMUP_TIME
        self.repetition = consts.DEFAULT_ITER_TIME

        # Speed Up Benchmark Test, Big Shape Will Cause Timeout
        if vendor_name == "kunlunxin":
            self.warm_up = 1
            self.repetition = 1

        self.record_log = False
        self.record_json = False
        self.user_desired_dtypes = None
        self.user_desired_metrics = None
        self.shape_file = os.path.join(os.path.dirname(__file__), "core_shapes.yaml")
        self.query = False
        self.parallel = 0
        # Selected per test so mixed benchmark sessions use the correct reference.
        self.base_data = None
        # Model profiling YAML loaded from --model-profile; None means disabled.
        # When set, each op's profiling.prefill/decode metadata is attached to
        # BenchmarkMetrics.time_share so it appears as an extra column.
        self.model_profile = None
        self.performance_summaries = {}


H100_DATA_DIR = Path(__file__).resolve().parent / "base_data"
H100_OPERATORS = (
    "chunk_kda_fwd",
    "chunk_kda_fwd_with_cumulative_g",
    "chunk_kda_with_fused_gate_fwd",
    "fused_kda_gate_beta",
    "fused_mla_kv_concat",
    "fused_q_cutedsl",
    "fused_qk_norm_rope",
    "fused_qk_rmsnorm_rope_gate",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
    "mamba_mixer2",
    "moe_permute",
    "moe_unpermute",
    "quantize_and_insert_k_cache",
    "run_kda_projection_overlap",
    "silu_and_mul_quant",
)


@lru_cache(maxsize=None)
def read_baseline(path):
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a baseline JSON object in {path}")

    # Large collections store identical timing and workload fields once per op.
    # Expand them into the same record format as the NVIDIA collector.
    for op in H100_OPERATORS:
        entry = data.get(op, {})
        if not isinstance(entry, dict):
            continue
        defaults = entry.pop("record_defaults", {})
        config_defaults = entry.pop("config_defaults", {})
        if not (defaults or config_defaults):
            continue
        for variants in entry["shapes"].values():
            for record in variants.values():
                for key, value in defaults.items():
                    record.setdefault(key, value)
                for key, value in config_defaults.items():
                    record["config"].setdefault(key, value)
    return data


def baseline_path(op, override=None):
    """Keep the selected file's own chip factors and collection metadata."""
    if override:
        path = Path(override)
        if op in read_baseline(path):
            return path
    return H100_DATA_DIR / f"{op}_h100.json"


NVIDIA_REFERENCE_CHIPS = ("H100", "H800")


def check_h100_baseline(vendor, override, op):
    path = baseline_path(op, override)
    data = read_baseline(path)
    factors = data["_scaling_factors"]
    references = NVIDIA_REFERENCE_CHIPS if op in H100_OPERATORS else ("H100",)
    if factors.get("reference_chip") not in references or not any(
        chip["vendor"] == vendor for chip in factors["chips"]
    ):
        raise ValueError(
            f"{path} needs {'/'.join(references)} scaling factors for {vendor}"
        )
    shapes = data[op]["shapes"]
    if not shapes:
        raise ValueError(f"{path} has no baseline records for {op}")
    print(
        f"{op}: {len(shapes)} shape keys, {path}, SHA256 {hashlib.sha256(path.read_bytes()).hexdigest()}"
    )
    return data


@lru_cache(maxsize=None)
def _load_base_data(path):
    """Load the NVIDIA baseline JSON for the optional 'vs Base' column.

    Returns the parsed dict, or None when no path is given or the file cannot
    be read/parsed. Never raises: a missing or malformed baseline must not
    break the benchmark run (silent degradation to N/A).
    """
    if not path:
        print("[base-data] 未指定 --base-data，'vs Base' 列关闭。")
        return None
    try:
        data = read_baseline(path)
        n_ops = sum(1 for k in data if not k.startswith("_"))
        has_sf = "_scaling_factors" in data
        print(
            f"[base-data] 已加载基线 {path}："
            f"{n_ops} 个算子，_scaling_factors={'有' if has_sf else '无'}。"
        )
        return data
    except (OSError, ValueError) as e:
        print(f"[base-data] 加载失败 {path}: {e}；'vs Base' 列关闭。")
        return None


def _load_model_profile(path):
    """Load a model-profiling shapes YAML for the optional 'Time Share' column.

    Returns a dict  {op_name: {"prefill": {...}, "decode": {...}}}  extracted
    from each op's ``profiling:`` sub-block, or None on error.  Never raises.
    """
    if not path:
        return None
    try:
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            print(f"[model-profile] {path} 不是有效的 mapping，'Time Share' 列关闭。")
            return None
        result = {}
        for op_name, entry in data.items():
            if not isinstance(entry, dict):
                continue
            profiling = entry.get("profiling")
            if isinstance(profiling, dict):
                result[op_name] = profiling
        return result or None
    except (OSError, ValueError, Exception) as e:
        print(f"[model-profile] 加载失败 {path}: {e}；'Time Share' 列关闭。")
        return None


def pytest_addoption(parser):
    parser.addoption(
        "--kda-case-table",
        type=Path,
        metavar="TSV",
        help="Write the complete selected KDA performance matrix as a TSV.",
    )
    parser.addoption(
        "--moe-model-config",
        default=None,
        help="Local model config.json for MoE permute/unpermute vLLM batch sweeps; default: Mixtral-8x7B.",
    )
    parser.addoption(
        (
            "--mode" if vendor_name != "kunlunxin" else "--fg_mode"
        ),  # TODO: fix pytest-* common --mode args
        action="store",
        default="kernel",
        required=False,
        choices=[mode.value for mode in consts.BenchMode],
        help=(
            "Specify how to measure latency, 'kernel' for device kernel, "
            "'operator' for end2end operator, 'wrapper' for runtime wrapper, "
            "or 'cudagraph' for CUDA Graph captured execution."
        ),
    )

    parser.addoption(
        "--level",
        action="store",
        default="comprehensive",
        required=False,
        choices=[level.value for level in consts.BenchLevel],
        help="Specify the benchmark level: comprehensive, or core.",
    )

    parser.addoption(
        "--warmup",
        default=consts.DEFAULT_WARMUP_TIME,
        help=(
            "Warmup budget in ms for generic benchmarks. Mamba2, MoE permute/"
            "unpermute and quantize_and_insert_k_cache use fixed call counts "
            "(10 warmups, or 5 on Ascend), except Hygon MoE unpermute uses ms."
        ),
    )

    parser.addoption(
        "--iter",
        default=consts.DEFAULT_ITER_TIME,
        help=(
            "Sampling budget in ms for generic benchmarks. Mamba2, MoE permute/"
            "unpermute and quantize_and_insert_k_cache use fixed call counts "
            "(50 timed calls, or 30 on Ascend), except Hygon MoE unpermute uses ms."
        ),
    )

    parser.addoption(
        "--query", action="store_true", default=False, help="Enable query mode"
    )

    try:
        parser.addoption(
            "--nproc",
            action="store",
            type=int,
            default=None,
            required=False,
            help=(
                "Number of NPUs for multi-rank benchmarks that spawn their own "
                "torchrun workers (e.g. mega_gdr). Default: all devices, capped at 8."
            ),
        )
    except ValueError:
        # A mixed tests+benchmark run may already register --nproc in
        # tests/conftest.py; reuse that option instead.
        pass

    parser.addoption(
        "--metrics",
        action="append",
        default=None,
        required=False,
        choices=consts.ALL_AVAILABLE_METRICS,
        help=(
            "Specify the metrics we want to benchmark. "
            "If not specified, the metric items will vary according to the specified operation's category and name."
        ),
    )

    parser.addoption(
        "--dtypes",
        action="append",
        default=None,
        required=False,
        choices=[
            str(ele).split(".")[-1]
            for ele in consts.FLOAT_DTYPES
            + consts.INT_DTYPES
            + consts.BOOL_DTYPES
            + [torch.cfloat]
        ],
        help=(
            "Specify the data types for benchmarks. "
            "If not specified, the dtype items will vary according to the specified operation's category and name."
        ),
    )

    parser.addoption(
        "--shape_file",
        action="store",
        default=os.path.join(os.path.dirname(__file__), "core_shapes.yaml"),
        required=False,
        help="Specify the shape file name for benchmarks. If not specified, a default shape list will be used.",
    )

    parser.addoption(
        "--base-data",
        action="store",
        default=None,
        required=False,
        help=(
            "Path to an NVIDIA baseline JSON (e.g. op_perf_baseline.json). "
            "Cross-platform H100 comparisons use the supplied file when it covers "
            "the operator, otherwise they use benchmark/base_data/<operator>_h100.json. "
            "MThreads and T-Head use live vLLM for mamba_mixer2 and "
            "quantize_and_insert_k_cache. "
            "Other benchmarks use this option for the optional 'vs Base' column."
        ),
    )

    parser.addoption(
        "--model-profile",
        action="store",
        default=None,
        required=False,
        help=(
            "Path to a model-profiling shapes YAML "
            "(e.g. benchmark/model_shapes/285B.yaml). "
            "When provided: (1) --shape_file is overridden with this path, "
            "so only shapes defined in the YAML are benchmarked; "
            "(2) each op's profiling.prefill/decode metadata (kernel_pct, "
            "kernel_calls) is loaded and shown as a 'Time Share' column. "
            "Ops not present in the YAML are silently skipped."
        ),
    )

    try:
        parser.addoption(
            "--record",
            action="store",
            default="none",
            required=False,
            choices=["none", "log", "json"],
            help="Benchmark info recorded in log/json files or not",
        )
        parser.addoption(
            "--output",
            default=REPORT_FILE,
            help="Path to report file for JSON output",
        )
    except ValueError:
        # Mixed test+benchmark pytest runs may already register --record in
        # tests/conftest.py. Reuse the existing option in that case.
        pass

    parser.addoption(
        "--parallel",
        action="store",
        type=int,
        default=0,
        help=(
            "Enable multi-GPU parallel benchmark execution across shapes. "
            "Example: --parallel 8 uses the first eight visible GPUs. "
            "Default 0 means serial execution."
        ),
    )

    try:
        parser.addoption(
            "--collect-marks",
            default=None,
            help="Collect the tests with marker information and write to the specified file",
        )
    except ValueError:
        pass


def pytest_configure(config):
    global Config  # noqa: F824
    global REPORT_FILE
    global REGISTERED_MARKS

    # Register op_timeout marker for per-operator timeout control
    config.addinivalue_line(
        "markers",
        "op_timeout(seconds): specify timeout in seconds for this operator benchmark",
    )

    Config = BenchConfig()

    REGISTERED_MARKS = {
        marker.split(":")[0].strip() for marker in config.getini("markers")
    }

    mode_value = config.getoption(
        "--mode" if vendor_name != "kunlunxin" else "--fg_mode"
    )
    Config.mode = consts.BenchMode(mode_value)

    Config.query = config.getoption("--query")

    level_value = config.getoption("--level")
    Config.bench_level = consts.BenchLevel(level_value)

    warmup_value = config.getoption("--warmup")
    Config.warm_up = int(warmup_value)

    iter_value = config.getoption("--iter")
    Config.repetition = int(iter_value)

    types_str = config.getoption("--dtypes")
    dtypes = [getattr(torch, dtype) for dtype in types_str] if types_str else types_str
    Config.user_desired_dtypes = dtypes

    metrics = config.getoption("--metrics")
    Config.user_desired_metrics = metrics

    shape_file_str = config.getoption("--shape_file")
    Config.shape_file = shape_file_str

    # Load after collection: some benchmarks compare only live native kernels.
    # They must never open a historical baseline, even if --base-data is passed.

    # --model-profile: load profiling YAML and force --shape_file to it so
    # only the ops/shapes defined there are benchmarked.
    model_profile_path = config.getoption("--model-profile")
    if model_profile_path:
        loaded = _load_model_profile(model_profile_path)
        if loaded is not None:
            Config.model_profile = loaded
            Config.shape_file = model_profile_path
            print(
                f"[model-profile] 已加载 {model_profile_path}："
                f"{len(loaded)} 个算子；--shape_file 已覆盖为该文件。"
            )

    Config.record_log = config.getoption("--record") == "log"
    Config.record_json = config.getoption("--record") == "json"

    Config.parallel = int(config.getoption("--parallel") or 0)
    if Config.record_json:
        Config.output = config.getoption("--output")
        REPORT_FILE = Config.output

    if Config.record_log:
        cmd_args = [
            arg.replace(".py", "").replace("=", "_").replace("/", "_")
            for arg in config.invocation_params.args
        ]

        log_file = "result_{}.log".format("_".join(cmd_args)).replace("_-", "-")

        for h in list(recordLogger.handlers):
            recordLogger.removeHandler(h)
            try:
                h.close()
            except Exception as e:
                import warnings

                warnings.warn(f"Failed to close handler: {e}")

        handler = logging.FileHandler(log_file, mode="w", encoding="utf-8", delay=False)
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        recordLogger.addHandler(handler)
        recordLogger.setLevel(logging.INFO)
        emit_record_logger("Benchmark record logger enabled")


@pytest.fixture(scope="session", autouse=True)
def setup_once(request):
    if request.config.getoption("--query"):
        print("\nThis is query mode; all benchmark functions will be skipped.")


@pytest.fixture(scope="function", autouse=True)
def clear_function_cache():
    yield
    torch_device_fn.empty_cache()


@pytest.fixture(scope="module", autouse=True)
def clear_module_cache():
    yield
    torch_device_fn.empty_cache()


@pytest.fixture()
def extract_and_log_op_attributes(request):
    print("")
    op_attributes = []

    # Extract the 'recommended_shapes' attribute from the pytest marker decoration.
    for mark in request.node.iter_markers():
        if mark.name in BUILTIN_MARKS:
            continue
        op_specified_shapes = mark.kwargs.get("recommended_shapes")
        shape_desc = mark.kwargs.get("shape_desc", "M, N")
        rec_core_shapes = consts.get_recommended_shapes(mark.name, op_specified_shapes)

        if rec_core_shapes:
            attri = consts.OperationAttribute(
                op_name=mark.name,
                recommended_core_shapes=rec_core_shapes,
                shape_desc=shape_desc,
            )
            print(attri)
            op_attributes.append(attri.to_dict())

    if request.config.getoption("--query"):
        # Skip the real benchmark functions
        pytest.skip("Skipping benchmark due to the query parameter.")

    yield
    if Config.record_log and op_attributes:
        emit_record_logger(json.dumps(op_attributes, indent=2))


# When several tests share one operator mark, a failure stays visible and a
# skipped test never hides a passed one.
_RESULT_PRIORITY = {"skipped": 0, "passed": 1, "failed": 2}


def _record_outcome(op, outcome, test_case, reason):
    entry = TEST_RESULTS[op]
    previous = entry.get("result")
    if _RESULT_PRIORITY.get(previous, -1) > _RESULT_PRIORITY.get(outcome, -1):
        return
    entry["result"] = outcome
    entry["test_case"] = test_case
    entry["reason"] = reason


def get_reason(report):
    """Get reason for skipped or failed test."""

    if hasattr(report.longrepr, "reprcrash"):
        return report.longrepr.reprcrash.message

    if isinstance(report.longrepr, tuple):
        return report.longrepr[2]

    return str(report.longrepr)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    out = yield
    report = out.get_result()
    all_marks = [mark.name for mark in item.iter_markers()]
    # exclude builtin marks
    marks = [mark for mark in all_marks if mark not in BUILTIN_MARKS]
    # Assume the first mark is the operator's ID
    opid = marks[0] if marks else item.nodeid
    # Set the operator ID for the next function to use
    report.opid = opid


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_logreport(report):
    if not Config.record_json:
        return

    op = report.opid
    TEST_RESULTS.setdefault(op, {})

    if report.failed or (report.when == "setup" and report.skipped):
        _record_outcome(op, report.outcome, report.nodeid, get_reason(report))
    elif report.when == "call":
        reason = None
        if report.skipped:
            reason = get_reason(report)
        _record_outcome(op, report.outcome, report.nodeid, reason)


def kda_benchmark_cases():
    from baseline.run_kda_projection_overlap import BENCHMARK_TOKEN_COUNTS

    path = Path(Config.shape_file)
    if (
        Config.bench_level == consts.BenchLevel.CORE
        or path.resolve() != Path(__file__).with_name("core_shapes.yaml").resolve()
    ):
        with path.open() as stream:
            shapes = yaml.safe_load(stream)["run_kda_projection_overlap"]["shapes"]
            return [m for (m,) in shapes]
    return BENCHMARK_TOKEN_COUNTS


def pytest_sessionfinish(session, exitstatus):
    table = session.config.getoption("--kda-case-table")
    if table is None or exitstatus != pytest.ExitCode.OK:
        return
    summary = Config.performance_summaries.get("run_kda_projection_overlap", {})
    rows = summary.get("cases", [])
    if sorted(row["tokens"] for row in rows) != sorted(kda_benchmark_cases()):
        pytest.exit("KDA performance cases are missing or duplicated", returncode=1)
    with table.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("tokens", "equivalent_speedup"))
        writer.writerows((row["tokens"], row["normalized_speedup"]) for row in rows)


def _write_performance_summaries(terminalreporter):
    for op, summary in Config.performance_summaries.items():
        threshold = summary["threshold"]
        ratio = summary.get("speedup_key", "normalized_speedup")
        native = ratio == "raw_speedup"
        label = "同卡" if native else "等效"
        rows = sorted(summary["below_threshold"], key=lambda row: row[ratio])
        terminalreporter.section(f"{op} {label}性能汇总（提示阈值 {threshold:g}）")
        terminalreporter.write_line(
            f"测量点数：{summary['measured_points']}；"
            f"{label}加速比低于 {threshold:g} 的 case：{len(rows)}"
        )
        for index, row in enumerate(rows, 1):
            if op == "run_kda_projection_overlap":
                terminalreporter.write_line(
                    f"  M={row['tokens']}  等效加速比={row['normalized_speedup']:.6f}"
                )
                continue
            dims = row["dims"]
            mode = (
                f" | {'scratch' if row['scratch'] else 'allocate'}"
                if "scratch" in row
                else ""
            )
            terminalreporter.write_line(
                f"{index}. {row['baseline_key']} | {row['dtype']}{mode}"
            )
            dimensions = (
                f"T={dims['T']} H={dims['H']} E={dims['E']} "
                f"Top-K={dims['K']} EP={dims['EP']}"
                if "T" in dims
                else " ".join(f"{key}={value}" for key, value in dims.items())
            )
            reference = row.get("reference_chip", "H100")
            base_ms = row.get("baseline_latency_ms", row.get("h100_latency_ms"))
            factor = "" if native else f"factor={row['hardware_factor']:.6f} "
            terminalreporter.write_line(
                f"   {dimensions} | "
                f"{reference}={base_ms:.6f}ms "
                f"{summary.get('backend_label', 'PPU')}={row['gems_latency_ms']:.6f}ms "
                f"{factor}{label}加速比={row[ratio]:.6f}"
            )


@pytest.hookimpl(trylast=True)
def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Combine and dump the result into JSON."""
    _write_performance_summaries(terminalreporter)
    if not Config.record_json:
        return

    data = TEST_RESULTS
    for op, summary in Config.performance_summaries.items():
        data.setdefault(op, {})["performance_summary"] = summary
    if os.path.exists(REPORT_FILE):
        with open(REPORT_FILE, "r") as f:
            existing_data = json.load(f)
        existing_data.update(TEST_RESULTS)
        data = existing_data

    with open(REPORT_FILE, "w") as f:
        json.dump(data, f, indent=2, default=str)


def _configure_baseline(config, item_path):
    path = Path(item_path)
    op = path.stem[5:] if path.name.startswith("test_") else None
    is_benchmark = path.parent == Path(__file__).resolve().parent
    # Live same-device comparisons must not load or inherit an NVIDIA file.
    if is_benchmark and (vendor_name, op) in (
        ("nvidia", "moe_unpermute"),
        ("nvidia", "run_kda_projection_overlap"),
        ("hygon", "quantize_and_insert_k_cache"),
        ("mthreads", "mamba_mixer2"),
        ("mthreads", "quantize_and_insert_k_cache"),
        ("thead", "mamba_mixer2"),
        ("thead", "quantize_and_insert_k_cache"),
    ):
        Config.base_data = None
        return

    selected = config.getoption("--base-data")
    if (
        is_benchmark
        and op in H100_OPERATORS
        and vendor_name in ("ascend", "hygon", "metax", "mthreads", "thead")
    ):
        # Fail visibly when a required baseline is unreadable. Only an absent
        # operator in a valid override falls back to the bundled records.
        Config.base_data = read_baseline(baseline_path(op, selected))
    else:
        Config.base_data = _load_base_data(selected)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    _configure_baseline(item.config, item.path)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(session, config, items):
    # The vLLM 0.32 sweeps belong to comprehensive runs. Deselect out-of-scope
    # suites before setup so core and dtype-filtered runs only execute matches.
    deselected = []
    for item in items:
        name = getattr(item, "originalname", None)
        if name not in ("test_moe_permute_vllm032", "test_moe_unpermute_vllm032"):
            continue
        if Config.bench_level == consts.BenchLevel.CORE:
            deselected.append(item)
            continue
        if name == "test_moe_unpermute_vllm032" and Config.mode not in (
            consts.BenchMode.KERNEL,
            consts.BenchMode.CUDAGRAPH,
        ):
            deselected.append(item)
            continue
        if Config.user_desired_dtypes:
            from baseline import moe_permute

            config_path = config.getoption("--moe-model-config")
            if name == "test_moe_unpermute_vllm032":
                dtypes = [moe_permute.model_config(config_path)["dtype"]]
            else:
                params = item.callspec.params
                binding = moe_permute.benchmark_bindings(
                    params["suite"], params["reuse"], config_path
                )[0]
                dtypes = moe_permute.dtypes_for(binding)
            if not set(dtypes).intersection(Config.user_desired_dtypes):
                deselected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        excluded = set(deselected)
        items[:] = [item for item in items if item not in excluded]

    collect_marks_file = config.getoption("--collect-marks")
    if not collect_marks_file:
        return

    report = []
    for item in items:
        data = {}

        # Collect some general information
        if item.cls:
            data["class"] = item.cls.__name__
        data["test_case"] = item.name
        if item.originalname:
            data["function"] = item.originalname
        data["file"] = item.location[0]

        all_marks = list(item.iter_markers())
        op_marks = [
            mark.name
            for mark in all_marks
            if mark.name not in BUILTIN_MARKS and mark.name not in REGISTERED_MARKS
        ]

        data["marks"] = op_marks
        report.append(data)

    with open(collect_marks_file, "w") as f:
        yaml.dump(report, f, indent=2)

    # Skip all tests
    items.clear()
