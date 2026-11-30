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

import gc
import importlib
import math
import os
import time
from dataclasses import asdict
from typing import Any, Generator, List, Optional, Tuple

import pytest
import torch
import triton
import yaml

import flaggems_vllm
from flaggems_vllm.utils import shape_utils

from . import consts
from .conftest import Config, emit_record_logger, update_result
from .consts import (
    BenchmarkMetrics,
    BenchmarkResult,
    OperationAttribute,
    check_metric_dependencies,
    lookup_base_record_ex,
    lookup_scaling_factor,
    model_shapes,
)

torch_backend_device = flaggems_vllm.runtime.torch_backend_device
torch_device_fn = flaggems_vllm.runtime.torch_device_fn
device = flaggems_vllm.device
vendor_name = flaggems_vllm.vendor_name
if device == "musa":
    torch.backends.mudnn.allow_tf32 = False
elif device == "npu":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
else:
    # Attempt to disallow tf32
    try:
        torch_backend_device.matmul.allow_tf32 = False
    except Exception:
        pass


def import_vllm_benchmark_baseline(module_name):
    """Skip a benchmark when its vLLM baseline module is unavailable."""
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name and (
            exc.name == module_name or module_name.startswith(f"{exc.name}.")
        ):
            pytest.skip(f"installed vLLM does not provide {module_name}")
        raise


def get_iter_count(fn):
    if Config.mode == consts.BenchMode.OPERATOR:
        torch_device_fn.synchronize()
        start = time.time()
        for _ in range(5):
            fn()
        torch_device_fn.synchronize()
        end = time.time()
        latency = (end - start) / 5 * 1000
    elif Config.mode == consts.BenchMode.WRAPPER:
        torch_device_fn.synchronize()
        start = time.time()
        for _ in range(5):
            fn()
        end = time.time()
        torch_device_fn.synchronize()
        latency = (end - start) / 5 * 1000
    else:
        raise ValueError("Unsupport Benchmark Mode.")
    return max(1, int(Config.warm_up / latency)), max(
        1, int(Config.repetition / latency)
    )


def do_bench_cudagraph(
    fn,
    *,
    rep=20,
    return_mode="median",
    grad_to_none=None,
    replay_count=None,
    warmup_replay_count=0,
    rank_barrier=None,
):
    """Time CUDA Graphs, or ACL Graphs on Ascend with a fixed replay count.

    ``replay_count`` gives distributed collectives an identical replay count
    on every rank. The default keeps Triton's duration-based behavior.
    """
    if replay_count is None:
        return triton.testing.do_bench_cudagraph(
            fn,
            rep=rep,
            return_mode=return_mode,
            grad_to_none=grad_to_none,
        )
    if replay_count < 1 or warmup_replay_count < 0:
        raise ValueError(
            "replay_count must be positive and warmup_replay_count nonnegative"
        )
    if grad_to_none is not None:
        raise ValueError("fixed Graph replay does not support gradients")
    if return_mode != "mean":
        raise ValueError("fixed Graph replay reports mean latency")

    fn()
    torch_device_fn.synchronize()
    if rank_barrier is not None:
        rank_barrier()
    backend = torch.npu if device == "npu" else torch.cuda
    graph = backend.NPUGraph() if device == "npu" else backend.CUDAGraph()
    stream = None
    if device == "npu" and backend.current_stream() != backend.default_stream():
        # Prepared NPU operators must capture on the stream that owns their workspace.
        stream = backend.current_stream()
    with backend.graph(graph, stream=stream):
        outputs = fn()  # Keep captured outputs alive through replay.
    torch_device_fn.synchronize()
    if rank_barrier is not None:
        rank_barrier()

    for _ in range(warmup_replay_count):
        graph.replay()
    torch_device_fn.synchronize()
    if rank_barrier is not None:
        rank_barrier()

    start = backend.Event(enable_timing=True)
    end = backend.Event(enable_timing=True)
    start.record()
    for _ in range(replay_count):
        graph.replay()
    end.record()
    end.synchronize()
    latency = start.elapsed_time(end) / replay_count
    if rank_barrier is not None:
        rank_barrier()
    graph.reset()
    del outputs
    return latency


class Benchmark:
    device: str = device
    DEFAULT_METRICS = consts.DEFAULT_METRICS
    DEFAULT_DTYPES = consts.FLOAT_DTYPES
    DEFAULT_SHAPES = consts.DEFAULT_SHAPES
    DEFAULT_SHAPE_DESC = "M, N"
    DEFAULT_SHAPE_FILES = "core_shapes.yaml"
    """
    the base class for the operations benchmark
    """

    def __init__(
        self,
        op_name,
        torch_op,
        dtypes=None,
        is_backward=False,
        is_inplace=False,
        **kwargs,
    ):
        self.op_name = op_name
        if is_backward and self.op_name.find("_backward") == -1:
            self.op_name += "_backward"
        self.torch_op = torch_op
        self.gems_op = kwargs.get("gems_op", None)
        self.is_backward = is_backward
        self.is_inplace = is_inplace
        self._input_iter = None
        # Baseline sub-entry for kanban operators that merge several precisions.
        self.base_variant = None
        # Precision used when picking the hardware scaling factor for the
        # "vs Base" column. None means "same as the benchmarked io dtype";
        # ops whose kernels compute in another precision (e.g. INT8 transport
        # of FP8 weights) set this to that compute dtype.
        self.scaling_dtype = None

        # Theoretical supported dtypes, metrics for the operation.
        # These are set by default.
        self.dtypes = dtypes if dtypes is not None else self.DEFAULT_DTYPES
        self.metrics = self.DEFAULT_METRICS
        self.shapes = self.DEFAULT_SHAPES
        self.shape_desc = self.DEFAULT_SHAPE_DESC
        self.shape_file = self.DEFAULT_SHAPE_FILES

        # Actual dtypes and metrics to be used in the benchmark,
        # can be influenced by user input.
        self.to_bench_dtypes = self.dtypes
        self.to_bench_metrics = self.metrics

        # additional properties
        for k in kwargs:
            if hasattr(self, k):
                setattr(self, k, kwargs[k])

    def set_metrics(self, user_desired_metrics: Optional[List[str]]):
        # Validate user-specified metrics
        if user_desired_metrics:
            invalid_metrics = [
                metric for metric in user_desired_metrics if metric not in self.metrics
            ]
            if invalid_metrics:
                raise ValueError(
                    f"Invalid metrics: {', '.join(invalid_metrics)} for operation: '{self.op_name}'"
                )
            unsatisfied_metrics = check_metric_dependencies(user_desired_metrics)
            if unsatisfied_metrics:
                raise ValueError(
                    f"Unsatisfied metric dependencies: {', '.join(unsatisfied_metrics)}"
                )

        self.to_bench_metrics = user_desired_metrics or self.metrics
        if (
            hasattr(self, "set_more_metrics")
            and callable(getattr(self, "set_more_metrics"))
            and Config.bench_level == consts.BenchLevel.COMPREHENSIVE
            and not Config.query
        ):
            for metric in self.set_more_metrics():
                if metric not in self.to_bench_metrics:
                    self.to_bench_metrics.append(metric)

    def set_more_metrics(self):
        """Base method (optional to override in subclasses). Returns additional shapes if applicable."""
        return []

    def set_dtypes(self, user_desired_dtypes: Optional[List[torch.dtype]]):
        # Validate user-specified dtypes
        if user_desired_dtypes and not all(
            dtype in self.dtypes for dtype in user_desired_dtypes
        ):
            invalid_dtypes = [
                dtype for dtype in user_desired_dtypes if dtype not in self.dtypes
            ]
            raise ValueError(
                f"Given dtype(s) '{', '.join(str(dtype) for dtype in invalid_dtypes)}'"
                f"can't be supported by this op '{self.op_name}'"
            )
        self.to_bench_dtypes = (
            user_desired_dtypes if user_desired_dtypes else self.dtypes
        )

    def set_shapes(self, shape_file_path: Optional[List[Any]] = None):
        # Validate user-spicified shapes files

        if not os.path.isfile(shape_file_path):
            raise FileNotFoundError(f"Shape file '{shape_file_path}' does not exist.")

        try:
            with open(shape_file_path, "r") as file:
                yaml_config = yaml.safe_load(file)
                if self.op_name in yaml_config:
                    self.shapes = yaml_config[self.op_name].get(
                        "shapes", self.DEFAULT_SHAPES
                    )
                    self.shape_desc = yaml_config[self.op_name].get(
                        "shape_desc", self.DEFAULT_SHAPE_DESC
                    )
                else:
                    for cls in type(self).__mro__:
                        class_name = cls.__name__
                        if class_name in yaml_config:
                            self.shapes = yaml_config[class_name].get(
                                "shapes", self.DEFAULT_SHAPES
                            )
                            self.shape_desc = yaml_config[class_name].get(
                                "shape_desc", self.DEFAULT_SHAPE_DESC
                            )
                            break
                        if "DEFAULT_SHAPES" in cls.__dict__:
                            # Preserve subclass-specific default shapes instead
                            # of falling through to generic Benchmark entries.
                            self.shapes = self.DEFAULT_SHAPES
                            self.shape_desc = self.DEFAULT_SHAPE_DESC
                            break
                    else:
                        self.shapes = self.DEFAULT_SHAPES

            self.shapes = [tuple(shape) for shape in self.shapes]
            if vendor_name == "kunlunxin":
                if self.op_name in ["isin", "nonzero"]:
                    # isin oom  # nonzero oot
                    self.shapes = [
                        shape for shape in self.shapes if math.prod(shape) < 1024 * 1024
                    ]

            # merge shapes from subclass If subclass has `set_more_shapes`,
            # call it to merge shapes
            if (
                hasattr(self, "set_more_shapes")
                and callable(getattr(self, "set_more_shapes"))
                and Config.bench_level == consts.BenchLevel.COMPREHENSIVE
                and not Config.query
            ):
                # Merge shapes using subclass-specific logic
                additional_shapes = self.set_more_shapes()
                if vendor_name == "kunlunxin":
                    if self.op_name in ["cummax"]:
                        additional_shapes = []

                # self.shapes = additional_shapes
                if additional_shapes:
                    self.shapes = list(dict.fromkeys(self.shapes + additional_shapes))

                if vendor_name == "enflame":
                    if self.op_name in ["isin"]:
                        self.shapes = [
                            shape for shape in self.shapes if math.prod(shape) < 2**28
                        ]
        except yaml.YAMLError as e:
            raise ValueError(
                f"Shape file '{shape_file_path}' is not a valid YAML file. Error: {e}"
            )

    def set_more_shapes(self) -> Optional[list[list[Any] | tuple[Any]]]:
        """Base method (optional to override in subclasses).
        Returns additional shapes if applicable."""
        return []

    def record_shapes(self, *args, **kwargs):
        def deep_parse(item):
            if isinstance(item, torch.Tensor):
                return item.size()
            elif isinstance(item, (int, float, str, torch.dtype)):
                return item
            elif isinstance(item, (list, tuple)):
                return [deep_parse(sub_item) for sub_item in item]
            elif isinstance(item, dict):
                return {key: deep_parse(value) for key, value in item.items()}
            return None

        parsed_args = [deep_parse(arg) for arg in args]
        parsed_kwargs = {key: deep_parse(value) for key, value in kwargs.items()}
        if parsed_args and parsed_kwargs:
            return parsed_args, parsed_kwargs
        return parsed_args if parsed_args else parsed_kwargs

    def init_default_config(self):
        self.set_shapes(self.DEFAULT_SHAPE_FILES)

    def init_user_config(self):
        # TODO: device setting
        self.mode = Config.mode
        self.set_dtypes(Config.user_desired_dtypes)
        self.set_metrics(Config.user_desired_metrics)
        if vendor_name == "kunlunxin":
            Config.shape_file = os.path.join(
                os.path.dirname(__file__),
                "../src/flaggems_vllm/runtime/backend/_kunlunxin/core_shapes.yaml",
            )  # Speed Up Benchmark Test, Big Shape Will Cause Timeout
        elif vendor_name == "enflame":
            Config.shape_file = os.path.join(
                os.path.dirname(__file__),
                "../src/flaggems_vllm/runtime/backend/_enflame/core_shapes.yaml",
            )
        self.set_shapes(Config.shape_file)

    def set_gems(self, gems_op):
        self.gems_op = gems_op

    def get_latency(self, op, *args, **kwargs):
        fn = lambda: op(*args, **kwargs)
        if self.is_backward:
            out = fn()
            dout = torch.randn_like(out)
            # fn = lambda: out.backward(dout, retain_graph=True)
            xs = list(filter(lambda x: torch.is_tensor(x) and x.requires_grad, args))
            fn = lambda: torch.autograd.grad(
                (out,), xs, grad_outputs=(dout,), retain_graph=True
            )
        if Config.mode == consts.BenchMode.OPERATOR:
            n_warm, n_rep = get_iter_count(fn)
            for i in range(n_warm):
                fn()
            torch_device_fn.synchronize()
            start = time.time()
            for i in range(n_rep):
                fn()
            torch_device_fn.synchronize()
            end = time.time()
            latency = (end - start) / n_rep * 1000
        elif Config.mode == consts.BenchMode.KERNEL:
            if vendor_name == "ascend":
                do_bench = triton.backends.ascend.testing.do_bench_npu
                latency = do_bench(
                    fn,
                    # do_bench_npu requires iterations, rather than duration
                    # warmup=Config.warm_up,
                    # active=Config.repetition,
                )
            else:
                do_bench = triton.testing.do_bench
                latency = do_bench(
                    fn,
                    warmup=Config.warm_up,
                    rep=Config.repetition,
                    return_mode="median",
                    grad_to_none=xs if self.is_backward else None,
                )
        elif Config.mode == consts.BenchMode.WRAPPER:
            n_warm, n_rep = get_iter_count(fn)
            for i in range(n_warm):
                fn()
            torch_device_fn.synchronize()
            start = time.time()
            for i in range(n_rep):
                fn()
            end = time.time()
            latency = (end - start) / n_rep * 1000
        elif Config.mode == consts.BenchMode.CUDAGRAPH:
            acl_graph = device == "npu"
            latency = do_bench_cudagraph(
                fn,
                rep=Config.repetition,
                replay_count=Config.repetition if acl_graph else None,
                warmup_replay_count=Config.warm_up if acl_graph else 0,
                return_mode="mean" if acl_graph else "median",
                grad_to_none=xs if self.is_backward else None,
            )
        else:
            raise ValueError("Undefined Value of Benchmark Mode.")
        # average latency in ms
        return latency

    def get_gbps(self, args, latency=None):
        # """Return the dynamic input iterator for each Operator."""
        raise NotImplementedError(
            "Each Benchmark must implement its own input iterator."
        )

    def get_tflops(self, op, *args, **kwargs):
        """This method is currently not really implemented and serves as a placeholder.
        A proper implementation will be developed in the future."""
        from torch.utils.flop_counter import FlopCounterMode

        fn = lambda: op(*args, **kwargs)
        with FlopCounterMode(display=False) as flop_counter:
            fn()
        return flop_counter.get_total_flops()

    def get_input_iter(self, dtype) -> Generator:
        """Return the dynamic input iterator for each Operator."""
        raise NotImplementedError(
            "Each Benchmark must implement its own input iterator."
        )

    def get_inputs(self, dtype):
        if self._input_iter is None:
            self._input_iter = self.get_input_iter(dtype)

        try:
            return next(self._input_iter)
        except StopIteration:
            return None

    def unpack_to_args_kwargs(self, input_tuple: Tuple[Any, ...]):
        args = []
        kwargs = {}
        for item in input_tuple:
            if (
                isinstance(item, torch.Tensor)
                or isinstance(item, (int, float))
                or item is None
                or isinstance(item, (list, tuple))
                or isinstance(item, torch.dtype)
            ):
                args.append(item)
            elif isinstance(item, dict):
                kwargs.update(item)
        if self.is_backward:
            args = [
                (
                    a.clone().requires_grad_()
                    if torch.is_tensor(a) and torch.is_floating_point(a)
                    else a
                )
                for a in args
            ]
        return args, kwargs

    def run(self):
        if Config.query:
            self.init_default_config()
            attri = OperationAttribute(
                op_name=self.op_name,
                recommended_core_shapes=self.shapes,
                shape_desc=self.shape_desc,
            )
            print(attri)
            emit_record_logger(attri.to_dict())
            return

        self.init_user_config()
        for dtype in self.to_bench_dtypes:
            metrics = []
            input_iter = self.get_input_iter(dtype)

            done = False
            while not done:
                try:
                    input = next(input_iter)
                except StopIteration:
                    done = True
                    continue
                except (RuntimeError, Exception) as e:
                    print(
                        f"\033[31mFAILED\033[0m: Operator={self.op_name} "
                        "dtype={dtype} err=<<<{e}>>>"
                    )
                    pytest.fail(str(e))

                metric = BenchmarkMetrics()
                # Attach profiling time-share metadata when --model-profile
                # was supplied.  The same metadata applies to every shape
                # inside this op because it comes from op-level profiling.
                if Config.model_profile and self.op_name in Config.model_profile:
                    metric.time_share = Config.model_profile[self.op_name]
                try:
                    args, kwargs = self.unpack_to_args_kwargs(input)
                    metric.shape_detail = self.record_shapes(*args, **kwargs)
                    if (
                        "latency_base" in self.to_bench_metrics
                        and self.torch_op is not None
                    ):
                        metric.latency_base = self.get_latency(
                            self.torch_op, *args, **kwargs
                        )
                    if "latency" in self.to_bench_metrics:
                        if self.gems_op:
                            metric.latency = self.get_latency(
                                self.gems_op, *args, **kwargs
                            )
                        else:
                            metric.latency = self.get_latency(
                                self.torch_op, *args, **kwargs
                            )
                    if (
                        "speedup" in self.to_bench_metrics
                        and metric.latency_base is not None
                        and metric.latency
                    ):
                        metric.speedup = metric.latency_base / metric.latency
                    if Config.base_data is not None and metric.latency:
                        base_rec, miss_reason = lookup_base_record_ex(
                            Config.base_data,
                            self.op_name,
                            dtype,
                            metric.shape_detail,
                            self.base_variant,
                        )
                        base_ms = base_rec.get("latency_ms") if base_rec else None
                        if base_ms is not None:
                            # Both baseline (latency_ms) and metric.latency are in
                            # ms, so the raw ratio is dimensionless. Divide by this
                            # chip's scaling factor for the baseline's bottleneck
                            # resource (bandwidth for mem, compute peak for tensor
                            # points, using the precision the kernels actually run
                            # in when the op overrides scaling_dtype) to normalize
                            # away the hardware peak gap; missing factor -> raw
                            # ratio.
                            speedup = base_ms / metric.latency
                            factor = lookup_scaling_factor(
                                Config.base_data,
                                vendor_name,
                                base_rec.get("bottle_neck_unit"),
                                self.scaling_dtype or dtype,
                            )
                            if factor:
                                speedup /= factor
                            metric.compared_speedup = speedup
                            print(
                                f"[vs Base] {self.op_name} shape={metric.shape_detail} "
                                f"base={base_ms:.6f}ms gems={metric.latency:.6f}ms "
                                f"factor={factor} vs_base={speedup:.3f}"
                            )
                        else:
                            # No baseline match: record and print the precise
                            # reason (op / shape / dtype missing) so it can be
                            # aggregated later.
                            metric.base_miss_reason = miss_reason
                            print(f"[vs Base][未匹配] {miss_reason}")
                            # Method A hard error: when there is no on-machine
                            # reference (torch_op is None, i.e. the vendor has no
                            # native implementation) AND the NV baseline has no
                            # matching record, there is no usable baseline at all
                            # -> fail this case instead of silently yielding a
                            # speedup/compared_speedup that are both None.
                            if self.torch_op is None:
                                raise RuntimeError(
                                    f"no baseline available for '{self.op_name}'"
                                    f" (dtype={dtype}): vendor-native missing and"
                                    f" NV baseline unmatched ({miss_reason})"
                                )

                    if "gbps" in self.to_bench_metrics:
                        metric.gbps_base = self.get_gbps(
                            args, latency=metric.latency_base
                        )
                        metric.gbps = self.get_gbps(args, latency=metric.latency)

                    if "tflops" in self.to_bench_metrics and self.torch_op is not None:
                        metric.tflops = (
                            self.get_tflops(self.torch_op, *args, **kwargs)
                            / metric.latency
                            / 1e12
                            * 1e3
                        )
                        # utilization = metric.tflops / metric.latency / 1e12 * 1e3
                except (RuntimeError, Exception) as e:
                    metric.error_msg = str(e)
                    pytest.fail(str(e))  # raise exception again
                finally:
                    metrics.append(metric)
                    gc.collect()

            result = BenchmarkResult(
                level=Config.bench_level.value,
                op_name=self.op_name,
                dtype=str(dtype),
                mode=Config.mode.value,
                result=metrics,
            )
            print(result)
            update_result(self.op_name, asdict(result))
            emit_record_logger(result.to_json())


class GenericBenchmark(Benchmark):
    """
    A generic benchmark class for most of the operations.

    This class extends the Benchmark base class. It allows users to specify custom
    input functions and shapes, making it suitable for a wide range of tensor
    operations including both unary and binary operations.

    Usage example:
        benchmark = GenericBenchmark(op_name="add", torch_op=torch.add, input_fn=binary_input_fn)
        benchmark.run()
    """

    def __init__(self, *args, input_fn, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_fn = input_fn

    def set_more_shapes(self):
        more_shapes_1d = [
            (2**28,),
        ]
        more_shapes_2d = [(10000, 2**i) for i in (0, 8, 16)]
        more_shapes_3d = [(100, 2**i, 100) for i in (0, 8, 16)]
        return more_shapes_1d + more_shapes_2d + more_shapes_3d

    def get_input_iter(self, dtype) -> Generator:
        for shape in self.shapes:
            yield from self.input_fn(shape, dtype, self.device)


class GenericBenchmarkFilterShapes(GenericBenchmark):
    def __init__(self, exclude_dims: Optional[int] = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.exclude_dims = exclude_dims

    def set_more_shapes(self):
        shapes = super().set_more_shapes()
        if self.exclude_dims is not None:
            return [shape for shape in shapes if len(shape) != self.exclude_dims]
        return shapes


class GenericBenchmarkExcluse1D(GenericBenchmarkFilterShapes):
    """
    exclude 1d shapes
    """

    def __init__(self, *args, **kwargs):
        super().__init__(exclude_dims=1, *args, **kwargs)


class GenericBenchmarkExcluse3D(GenericBenchmarkFilterShapes):
    """
    exclude 3d shapes
    """

    def __init__(self, *args, **kwargs):
        super().__init__(exclude_dims=3, *args, **kwargs)


class GenericBenchmark4DOnly(GenericBenchmarkFilterShapes):
    """
    4d shapes only
    """

    def __init__(self, *args, **kwargs):
        super().__init__(exclude_dims=None, *args, **kwargs)

    def set_more_shapes(self):
        shapes = super().set_more_shapes()
        return [shape for shape in shapes if len(shape) == 4]


class GenericBenchmark2DOnly(GenericBenchmarkFilterShapes):
    """
    2d shapes only
    """

    def __init__(self, *args, **kwargs):
        super().__init__(exclude_dims=None, *args, **kwargs)

    def set_more_shapes(self):
        shapes = super().set_more_shapes()
        return [shape for shape in shapes if len(shape) == 2]


class UnaryReductionBenchmark(Benchmark):
    def set_more_metrics(self):
        return ["gbps"]

    def get_gbps(self, args, latency):
        inp = args[0]
        io_amount = sum([shape_utils.size_in_bytes(item) for item in [inp, inp]])
        return io_amount * 1e-9 / (latency * 1e-3)

    def set_more_shapes(self):
        more_shapes_1d = [
            (1025 * 1024,),
            (1024 * 1024 * 1024,),
        ]
        more_shapes_2d = [(1024, 2**i) for i in range(0, 21, 4)]
        more_shapes_3d = [(64, 2**i, 64) for i in range(0, 15, 4)]
        return more_shapes_1d + more_shapes_2d + more_shapes_3d

    def get_input_iter(self, cur_dtype) -> Generator:
        for shape in self.shapes:
            inp = generate_tensor_input(shape, cur_dtype, self.device)
            if inp.ndim > 1:
                yield inp, 1
            else:
                yield inp,


class TexGluBenchmark(Benchmark):
    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]
    # Triton grid_y is capped at 65535, BLOCK_SIZE_H=64 -> last dim <= 8388480.
    MAX_LAST_DIM = 2 * 64 * 65535

    def set_more_shapes(self):
        # Last dim must be even for GLU operations to split
        special_shapes_2d = [[1024, 2**i] for i in range(1, 20, 4)]
        sp_shapes_3d = [[64, 64, 2**i] for i in range(1, 15, 4)]

        return special_shapes_2d + sp_shapes_3d

    def init_user_config(self):
        super().init_user_config()
        supported = []
        for shape in self.shapes:
            last_dim = shape[-1]
            if last_dim % 2 != 0:
                continue
            if last_dim > self.MAX_LAST_DIM:
                continue
            supported.append(shape)
        if not supported:
            pytest.skip(
                "No geglu shapes satisfy the constraints of FlagGems implementation."
            )
        self.shapes = supported


class TexGluForwardBenchmark(TexGluBenchmark):
    def get_input_iter(self, dtype):
        for shape in self.shapes:
            x = generate_tensor_input(shape, dtype, self.device)
            # TE GLU APIs typically accept (input, quantizer).
            yield (x, None)

    def get_tflops(self, op, *args, **kwargs):
        # args[0] is the input tensor x
        shape = list(args[0].shape)
        return torch.tensor(shape).prod().item()


class TexGluBackwardBenchmark(TexGluBenchmark):
    def get_input_iter(self, dtype):
        for shape in self.shapes:
            inp = generate_tensor_input(shape, dtype, self.device)

            out_shape = list(shape)
            out_shape[-1] = out_shape[-1] // 2

            grad_out = torch.randn(out_shape, dtype=dtype, device=self.device)

            yield grad_out, inp, None

    def get_tflops(self, op, *args, **kwargs):
        # args[1] is the original input tensor 'inp'
        inp_shape = list(args[1].shape)
        # Proxy FLOPs estimate: forward + backward cost roughly approximated
        return torch.tensor(inp_shape).prod().item() * 2


class BlasBenchmark(Benchmark):
    """
    benchmark for blas
    """

    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]

    def __init__(self, *args, input_fn, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_fn = input_fn

    def get_input_iter(self, dtype) -> Generator:
        for b, m, n, k in self.shapes:
            yield from self.input_fn(b, m, n, k, dtype, self.device, False)

        if Config.bench_level == consts.BenchLevel.COMPREHENSIVE:
            for b, m, n, k in self.shapes:
                yield from self.input_fn(b, m, n, k, dtype, self.device, True)

    def set_more_shapes(self):
        large_k_shapes = [
            (8, 1848, 1536, 151936),
            (8, 1848, 1536, 128256),
            (8, 1848, 1536, 152064),
            (8, 4096, 1, 152064),
        ]

        model_shaps = model_shapes()
        return large_k_shapes + model_shaps

    def get_tflops(self, op, *args, **kwargs):
        total_flops = 0
        # shape(m,k)(k,n)
        # total_flops mxnx2k
        if self.op_name == "mm":
            total_flops = args[0].shape[0] * args[0].shape[1] * args[1].shape[1] * 2

        # shape(m,n)(n,p)
        # total_flops mxpx(2n+1)
        elif self.op_name == "addmm":
            total_flops = (
                args[0].shape[0] * args[1].shape[1] * (args[1].shape[0] * 2 + 1)
            )
        # total_flops bxnxpx2m
        elif self.op_name == "bmm":
            total_flops = (
                args[0].shape[0]
                * args[0].shape[1]
                * args[1].shape[2]
                * 2
                * args[0].shape[2]
            )
        return total_flops


class BinaryPointwiseBenchmark(Benchmark):
    """
    Base class for benchmarking binary pointwise operations.
    """

    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]

    def set_more_shapes(self):
        special_shapes_2d = [[1024, 2**i] for i in range(0, 20, 4)]
        shapes_3d = [[64, 64, 2**i] for i in range(0, 20, 4)]
        return special_shapes_2d + shapes_3d

    def get_input_iter(self, dtype) -> Generator:
        for shape in self.shapes:
            inp1 = generate_tensor_input(shape, dtype, self.device)
            inp2 = generate_tensor_input(shape, dtype, self.device)
            yield inp1, inp2

    def get_tflops(self, op, *args, **kwargs):
        shape1 = list(args[0].shape)
        shape2 = list(args[0].shape)
        return torch.tensor(shape1).prod().item() + torch.tensor(shape2).prod().item()


class ScalarBinaryPointwiseBenchmark(Benchmark):
    """
    Base class for benchmarking binary pointwise operations with scalar input.
    """

    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]

    def set_more_shapes(self):
        special_shapes_2d = [[1024, 2**i] for i in range(0, 20, 4)]
        shapes_3d = [[64, 64, 2**i] for i in range(0, 20, 4)]
        return special_shapes_2d + shapes_3d

    def get_input_iter(self, cur_dtype) -> Generator:
        for shape in self.shapes:
            inp1 = 0.001  # Scalar input
            inp2 = generate_tensor_input(shape, cur_dtype, self.device)
            yield inp1, inp2

    def get_tflops(self, op, *args, **kwargs):
        shape = list(args[1].shape)  # Second argument is the tensor
        return torch.tensor(shape).prod().item()


class UnaryPointwiseBenchmark(Benchmark):
    """
    Base class for benchmarking unary pointwise operations.
    """

    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]

    def set_more_shapes(self):
        special_shapes_2d = [(1024, 2**i) for i in range(0, 20, 4)]
        sp_shapes_3d = [(64, 64, 2**i) for i in range(0, 15, 4)]
        return special_shapes_2d + sp_shapes_3d

    def get_input_iter(self, cur_dtype) -> Generator:
        for shape in self.shapes:
            inp = generate_tensor_input(shape, cur_dtype, self.device)
            yield inp,

    def get_tflops(self, op, *args, **kwargs):
        shape = list(args[0].shape)
        return torch.tensor(shape).prod().item()


class UnaryPointwiseOutBenchmark(UnaryPointwiseBenchmark):
    def get_input_iter(self, cur_dtype) -> Generator:
        for shape in self.shapes:
            inp = generate_tensor_input(shape, cur_dtype, self.device)
            out = torch.empty_like(inp)
            yield inp, {"out": out}


class MarginRankingLossBenchmark(GenericBenchmark):
    """
    A benchmark class specifically for margin_ranking_loss to avoid OOM issues.

    margin_ranking_loss requires 3 input tensors (x1, x2, target) of the same shape,
    which triples memory usage compared to unary ops. This class limits both the
    base shapes and the additional shapes to avoid GPU memory exhaustion.
    """

    # Maximum number of elements per tensor to avoid OOM.
    # With 3 inputs + 1 output + backward buffers, effective memory is ~8x per shape.
    # 2**24 elements * 4 bytes (float32) * 8 tensors ~ 512MB per shape, safe for most GPUs.
    MAX_ELEMENTS = 2**24  # ~16M elements

    def set_more_shapes(self):
        # Use smaller shapes to avoid OOM since margin_ranking_loss
        # allocates 3 input tensors + 1 output tensor per shape.
        more_shapes_1d = [
            (2**20,),
        ]
        more_shapes_2d = [(1024, 2**i) for i in (0, 8, 12)]
        more_shapes_3d = [(64, 2**i, 64) for i in (0, 4, 8)]
        return more_shapes_1d + more_shapes_2d + more_shapes_3d

    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path)
        # Filter out shapes that would cause OOM with multiple tensors
        self.shapes = [
            shape for shape in self.shapes if math.prod(shape) <= self.MAX_ELEMENTS
        ]


def generate_tensor_input(shape, dtype, device):
    if dtype in consts.FLOAT_DTYPES:
        return torch.randn(shape, dtype=dtype, device=device)
    elif dtype in consts.INT_DTYPES:
        return torch.randint(
            torch.iinfo(dtype).min,
            torch.iinfo(dtype).max,
            shape,
            dtype=dtype,
            device="cpu",
        ).to(device)
    elif dtype in consts.BOOL_DTYPES:
        return torch.randint(0, 2, size=shape, dtype=dtype, device="cpu").to(device)
    elif dtype in consts.COMPLEX_DTYPES:
        return torch.randn(shape, dtype=dtype, device=device)


def binary_input_fn(shape, cur_dtype, device):
    inp1 = generate_tensor_input(shape, cur_dtype, device)
    inp2 = generate_tensor_input(shape, cur_dtype, device)
    yield inp1, inp2


def unary_input_fn(shape, cur_dtype, device):
    yield generate_tensor_input(shape, cur_dtype, device),
