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

import json
import logging
import os

import pytest
import torch
import yaml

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
    "timeout",
    "tryfirst",
    "trylast",
)
REGISTERED_MARKS = []
TEST_RESULTS = {}
REPORT_FILE = "benchmark_result.json"


def update_result(op, data):
    if not Config.record_json:
        return

    TEST_RESULTS.setdefault(op, {})
    TEST_RESULTS[op].setdefault("details", [])
    TEST_RESULTS[op]["details"].append(data)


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
        # NVIDIA baseline data loaded from --base-data; None means "not enabled",
        # in which case behavior is identical to before this option existed.
        self.base_data = None
        # Model profiling YAML loaded from --model-profile; None means disabled.
        # When set, each op's profiling.prefill/decode metadata is attached to
        # BenchmarkMetrics.time_share so it appears as an extra column.
        self.model_profile = None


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
        with open(path, "r") as f:
            data = json.load(f)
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
        help="Time(ms) of warmup runs before benchmark run.",
    )

    parser.addoption(
        "--iter",
        default=consts.DEFAULT_ITER_TIME,
        help="Time(ms) of reps for each benchmark run.",
    )

    parser.addoption(
        "--query", action="store_true", default=False, help="Enable query mode"
    )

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
            "When provided, an extra 'vs Base' column comparing each result "
            "against the baseline latency is shown. If omitted or unreadable, "
            "the column is silently N/A and behavior is unchanged."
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
            "Example: --parallel 8 means using GPU 0~7 in parallel. "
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

    Config.base_data = _load_base_data(config.getoption("--base-data"))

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

    if report.when == "setup":
        if report.outcome == "skipped":
            _record_outcome(op, "skipped", report.nodeid, get_reason(report))

    elif report.when == "call":
        reason = None
        if report.outcome in ["skipped", "failed"]:
            reason = get_reason(report)
        _record_outcome(op, report.outcome, report.nodeid, reason)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Combine and dump the result into JSON."""
    if not Config.record_json:
        return

    data = TEST_RESULTS
    if os.path.exists(REPORT_FILE):
        with open(REPORT_FILE, "r") as f:
            existing_data = json.load(f)
        existing_data.update(TEST_RESULTS)
        data = existing_data

    with open(REPORT_FILE, "w") as f:
        json.dump(data, f, indent=2, default=str)


def pytest_collection_modifyitems(session, config, items):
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
