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

from __future__ import annotations

import hashlib
import inspect
import logging
import math
import multiprocessing
import os
import time
from abc import abstractmethod
from collections import OrderedDict, namedtuple
from functools import cached_property
from itertools import starmap
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Final,
    Iterable,
    Iterator,
    List,
    Optional,
    Tuple,
    Type,
    Union,
    overload,
)

import triton

try:
    from torch._C import _cuda_getCurrentRawStream as _raw_stream
except ImportError:  # a torch build without CUDA
    _raw_stream = None

from flaggems_vllm import runtime
from flaggems_vllm.flagtune.inference import cost_model
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend import vendor_module
from flaggems_vllm.utils.code_cache import config_cache_dir
from flaggems_vllm.utils.models import PersistantModel, SQLPersistantModel

logger = logging.getLogger(__name__)

DEVICE_COUNT = runtime.device.device_count

version = triton.__version__.split(".")
major_version, minor_version = eval(version[0]), eval(version[1])


try:
    import triton.flagtune  # noqa: F401
except ModuleNotFoundError as exc:
    if exc.name != "triton.flagtune":
        raise
    _HAS_FLAGTREE_FLAGTUNE = False
else:
    _HAS_FLAGTREE_FLAGTUNE = True

BENCHMARK_CACHE_SCHEMA_VERSION = 2


def _supports_flagtune_cost_model(tuner: Any) -> bool:
    """Return whether one tuner can use the installed FlagTree Cost Model."""
    return (
        _HAS_FLAGTREE_FLAGTUNE
        and getattr(tuner, "_flagtune_op_id", None) is not None
        and getattr(tuner, "_flagtune_variant", None) is not None
    )


def _infer_tensor_dtypes(values: Iterable[Any]) -> Tuple[Any, ...]:
    """Return dtypes of tensor kernel arguments in their argument order.

    Only actual ``torch.Tensor`` instances and Triton ``TensorDescriptor``
    instances backed by a tensor contribute a dtype.  This deliberately avoids
    treating an arbitrary object with a ``dtype`` attribute as a tensor.  TMA
    descriptors expose their dtype through ``descriptor.base.dtype``.  The
    result is shared by FlagTune identity, LibEntry dispatch keys, and
    LibTuner's persistent cache keys.
    """
    try:
        import torch
    except ImportError:
        return ()

    try:
        from triton.tools.tensor_descriptor import TensorDescriptor
    except ImportError:
        TensorDescriptor = ()

    dtypes = []
    for value in values:
        if isinstance(value, torch.Tensor):
            dtypes.append(value.dtype)
        elif isinstance(value, TensorDescriptor) and isinstance(
            value.base, torch.Tensor
        ):
            dtypes.append(value.base.dtype)
    return tuple(dtypes)


if major_version == 2:

    def all_kwargs(self):
        return {
            **self.kwargs,
            **{
                k: getattr(self, k)
                for k in (
                    "num_warps",
                    "num_ctas",
                    "num_stages",
                    "num_buffers_warp_spec",
                    "num_consumer_groups",
                    "reg_dec_producer",
                    "reg_inc_consumer",
                    "maxnreg",
                )
                if hasattr(self, k)
            },
        }

    setattr(triton.Config, "all_kwargs", all_kwargs)

FLAGGEMS_DB_URL = os.getenv("FLAGGEMS_DB_URL", None)


class Cache(object):
    def __init__(
        self, table_name: str, model: PersistantModel, *args, **kwargs
    ) -> Cache:
        super().__init__(*args, **kwargs)
        self.table_name: Final[str] = table_name
        self.model: Final[PersistantModel] = model


class ConfigCache(Cache):
    """
    `ConfigCache` is used to store the relationship between keys and their known best configurations.
    """

    def __init__(
        self, table_name: str, model: PersistantModel, *args, **kwargs
    ) -> ConfigCache:
        super().__init__(table_name, model, *args, **kwargs)

    def __contains__(self, key: Tuple[Union[int, float, str], ...]) -> bool:
        return self.get(key) is not None

    def __getitem__(self, key: Tuple[Union[int, float, str], ...]) -> triton.Config:
        ret: Optional[triton.Config] = self.get(key)
        if ret is None:
            raise KeyError(f"Key {key} not found in ConfigCache.")
        return ret

    def __setitem__(
        self, key: Tuple[Union[int, float, str], ...], config: triton.Config
    ) -> None:
        self.set(key, config)

    def get(self, key: Tuple[Union[int, float, str], ...]) -> Optional[triton.Config]:
        return self.model.get_config(self.table_name, key)

    def set(
        self, key: Tuple[Union[int, float, str], ...], config: triton.Config
    ) -> None:
        return self.model.put_config(self.table_name, key, config)


class BenchmarkCache(Cache):
    def __init__(
        self,
        table_name: str,
        model: PersistantModel,
        key: Tuple[Union[int, float, str], ...],
        *args,
        **kwargs,
    ) -> BenchmarkCache:
        """
        `BenchmarkCache` is used to store the benchmark results for the pair of the specific key and configuration.
        """
        super().__init__(table_name, model, *args, **kwargs)
        self.key: Final[Tuple[Union[int, float, str], ...]] = key

    def __contains__(self, config: triton.Config) -> bool:
        return self.model.get_benchmark(self.key, config) is not None

    def __getitem__(self, config: triton.Config) -> Tuple[float]:
        ret: Optional[Tuple[float, float, float]] = self.get(config)
        if ret is None:
            raise KeyError(
                f"Config {config} not found in BenchmarkCache for key {self.key}."
            )
        return ret

    def __setitem__(self, config: triton.Config, benchmark: Tuple[float]) -> None:
        return self.set(config, benchmark)

    def get(self, config: triton.Config) -> Optional[Tuple[float, float, float]]:
        return self.model.get_benchmark(self.table_name, self.key, config)

    def set(self, config: triton.Config, benchmark: Tuple[float, float, float]) -> None:
        return self.model.put_benchmark(self.table_name, self.key, config, benchmark)


class LibCache(object):
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(LibCache, cls).__new__(cls)
        return cls._instance

    def __init__(self, db_url: Optional[str] = None):
        self.global_cache: Dict = {}
        self.volumn: Dict = {}
        vendor_name = vendor_module.vendor_info.vendor_name
        if db_url is None:
            cache_file_name: str = (
                f"TunedConfig_{vendor_name}_triton_{major_version}_{minor_version}.db"
            )
            cache_path: Path = config_cache_dir() / cache_file_name
            self.db_url: str = f"sqlite:///{cache_path}"
        else:
            self.db_url: str = db_url
        self.config_cache_pool: Dict[str, ConfigCache] = {}
        self.benchmark_cache_pool: Dict[
            Tuple[str, Tuple[Union[int, float, str], ...]], BenchmarkCache
        ] = {}
        self.model: PersistantModel = SQLPersistantModel(self.db_url)

    @overload
    def __getitem__(self, key: str) -> ConfigCache: ...

    @overload
    def __getitem__(self, key: Tuple[Union[int, float, str]]) -> BenchmarkCache: ...

    def __getitem__(
        self, key: Union[str, Tuple[Union[int, float, str], ...]]
    ) -> Union[BenchmarkCache, ConfigCache]:
        if isinstance(key, str):
            return self.get_config(key)
        elif isinstance(key, tuple):
            return self.get_benchmark(*key)
        else:
            assert False, f"the type of key '{key.__class__.__name__}' is unacceptable"

    def get_benchmark(
        self, table: str, key: Tuple[Union[int, float, str], ...]
    ) -> BenchmarkCache:
        ret = self.benchmark_cache_pool.get((table, key))
        if ret is None:
            ret = BenchmarkCache(table, self.model, key)
            self.benchmark_cache_pool[(table, key)] = ret
        return ret

    def get_config(self, table: str) -> ConfigCache:
        ret = self.config_cache_pool.get(table)
        if ret is None:
            ret = ConfigCache(table, self.model)
            self.config_cache_pool[table] = ret
        return ret


libcache = LibCache(FLAGGEMS_DB_URL)


class LibTuner(triton.runtime.Autotuner):
    """`LibTuner` is the base class for `FlagGems` library autotuner.

    It could be extended in two ways, overriding the `policy` or `run` method in a subclass.
    For `policy` extension, `LibTuner` provides a decorator `register_policy` to register a policy function quickly.
    Please refer to the implementation of `default_policy` for an example.
    """

    # The dispatch table for `LibTuner` subclasses. It's shared across all instances.
    _dispatch_table: Dict[str, Type[LibTuner]] = {}
    _strategy_table: Dict[str, Callable[[Any], Any]] = {}

    def __init__(
        self,
        fn,
        arg_names,
        configs,
        key,
        reset_to_zero,
        restore_value,
        pre_hook=None,
        post_hook=None,
        prune_configs_by: Optional[Dict] = None,
        warmup=None,
        rep=None,
        use_cuda_graph=False,
        do_bench=None,
        strategy=None,
        flagtune_op_name=None,
        flagtune_expand_op_name=None,
        flagtune_yaml_path=None,
        flagtune_pre_hook=None,
        flagtune_op_id=None,
        flagtune_variant=None,
        flagtune_dtype_resolver=None,
        cache_version=None,
    ):
        custom_do_bench = do_bench is not None
        # NOTE(zhengyang): See discussion in https://github.com/triton-lang/triton/pull/4496
        if major_version == 2 or (major_version == 3 and minor_version <= 1):
            if warmup is None:
                warmup = 25
            if rep is None:
                rep = 100
        if major_version == 2:
            super().__init__(
                fn,
                arg_names,
                configs,
                key,
                reset_to_zero,
                restore_value,
                prune_configs_by,
                warmup,
                rep,
            )
            self.base_fn = fn
            while not inspect.isfunction(self.base_fn):
                self.base_fn = self.base_fn.fn
        elif major_version == 3 and minor_version <= 1:
            super().__init__(
                fn,
                arg_names,
                configs,
                key,
                reset_to_zero,
                restore_value,
                pre_hook,
                post_hook,
                prune_configs_by,
                warmup,
                rep,
                use_cuda_graph,
            )
        else:
            # Triton 3.2+ removed warmup/rep/use_cuda_graph positional arguments.
            # Preserve FlagGems tuning behavior by translating them into do_bench.
            if do_bench is None:
                if use_cuda_graph:
                    from triton.testing import do_bench_cudagraph

                    def do_bench(kernel_call, quantiles):
                        if runtime.device.vendor_name == "mthreads":
                            # Delay aliases until benchmarking: installing them while
                            # importing decorators can change unrelated JIT cache keys.
                            import torchada

                            if torchada.get_backend() is not torch_device_fn:
                                raise RuntimeError(
                                    "Graph timing requires the MUSA Torch backend"
                                )
                        return do_bench_cudagraph(
                            kernel_call,
                            rep=rep if rep is not None else 100,
                            quantiles=quantiles,
                        )

                elif warmup is not None or rep is not None:

                    def do_bench(kernel_call, quantiles):
                        return triton.testing.do_bench(
                            kernel_call,
                            warmup=warmup if warmup is not None else 25,
                            rep=rep if rep is not None else 100,
                            quantiles=quantiles,
                        )

            super().__init__(
                fn,
                arg_names,
                configs,
                key,
                reset_to_zero,
                restore_value,
                pre_hook=pre_hook,
                post_hook=post_hook,
                prune_configs_by=prune_configs_by,
                do_bench=do_bench,
            )
        self.__name__ = self.base_fn.__name__
        self.keys = key
        self.strategy: List[Callable[[Any], Any]] = self._normalize_strategy(strategy)
        if (flagtune_op_id is None) != (flagtune_variant is None):
            raise ValueError(
                "flagtune_op_id and flagtune_variant must be supplied together"
            )
        if flagtune_dtype_resolver is not None and not callable(
            flagtune_dtype_resolver
        ):
            raise TypeError("flagtune_dtype_resolver must be a trusted callable")
        # Must be set before `kernel_hash` is first read.
        self.cache_version = cache_version
        self._flagtune_default_configs = self.configs
        self._flagtune_default_strategy = strategy
        self._flagtune_warned = False
        self._flagtune_op_name = flagtune_op_name
        self._flagtune_expand_op_name = flagtune_expand_op_name or flagtune_op_name
        self._flagtune_op_id = flagtune_op_id
        self._flagtune_variant = flagtune_variant
        self._flagtune_mode = runtime.TuningMode.DEFAULT
        self._flagtune_yaml_path = flagtune_yaml_path
        self._flagtune_pre_hook = flagtune_pre_hook
        self._flagtune_dtype_resolver = flagtune_dtype_resolver
        self._benchmark_protocol = (
            (
                "custom_do_bench"
                if custom_do_bench
                else (
                    "triton_do_bench_cudagraph" if use_cuda_graph else "triton_do_bench"
                )
            ),
            warmup if warmup is not None else 25,
            rep if rep is not None else 100,
        )
        self._flagtune_cache = libcache
        self.config_table_name: str = self._make_config_table_name()
        self.benchmark_table_name: str = self._make_benchmark_table_name()
        self.cache: ConfigCache = libcache[self.config_table_name]

    def _flagtune_cache_namespace(self) -> str:
        if self._flagtune_op_id is None or self._flagtune_variant is None:
            return ""
        identity = (self._flagtune_op_id, self._flagtune_variant)
        return "_identity_" + hashlib.sha256(repr(identity).encode()).hexdigest()[:12]

    def _make_benchmark_table_name(self) -> str:
        return (
            f"{self.__name__}_{self.cache_key}{self._flagtune_cache_namespace()}"
            f"_benchmark_v{BENCHMARK_CACHE_SCHEMA_VERSION}"
        )

    def _make_config_table_name(self) -> str:
        base = f"{self.__name__}_{self.kernel_hash}"
        if (
            getattr(self, "_flagtune_op_id", None) is not None
            and getattr(self, "_flagtune_variant", None) is not None
        ):
            mode = getattr(self, "_flagtune_mode", runtime.TuningMode.DEFAULT)
            base = (
                f"{base}{self._flagtune_cache_namespace()}"
                f"_flagtune_{runtime.TuningMode(mode).value}"
            )
            if mode is runtime.TuningMode.COST_MODEL:
                intent = runtime.resolve_cost_model_intent(supports_cost_model=True)
                base = f"{base}_{intent.value}_fallback_v2"
        elif self._benchmark_protocol[0] == "triton_do_bench":
            return base
        protocol_hash = hashlib.sha256(
            repr(tuple(self._benchmark_protocol)).encode("utf-8")
        ).hexdigest()[:12]
        return f"{base}_benchmark_{protocol_hash}"

    def apply_flagtune(self, arguments=None):
        supports_cost_model = _supports_flagtune_cost_model(self)
        if self._flagtune_op_name is None and not supports_cost_model:
            return False

        op_name = (
            self._flagtune_op_name or self._flagtune_expand_op_name or self.__name__
        )
        intent = runtime.resolve_cost_model_intent(
            supports_cost_model=supports_cost_model
        )
        key = cost_model.failure_key(self, arguments or {})
        self._flagtune_failure_key = key
        auto_disabled = (
            intent is runtime.CostModelIntent.AUTO and cost_model.is_auto_disabled(*key)
        )
        # A changed effective mode invalidates this entry's compiled dispatch
        # caches. REQUIRED deliberately ignores the AUTO fuse.
        mode = runtime.resolve_tuning_mode(
            op_name,
            supports_cost_model=supports_cost_model and not auto_disabled,
        )
        fallback_mode = runtime.resolve_tuning_mode(op_name, supports_cost_model=False)
        selection_token = (mode, intent, fallback_mode)
        if selection_token == getattr(self, "_flagtune_selection_token", None):
            return False

        configs, strategy = self._flagtune_configs_for_mode(op_name, mode)
        self._set_configs_and_strategy(configs, strategy, mode=mode)
        self._flagtune_selection_token = selection_token
        return True

    def _flagtune_configs_for_mode(
        self, op_name: str, mode: runtime.TuningMode
    ) -> Tuple[List[triton.Config], Any]:
        if mode is not runtime.TuningMode.EXPANDED:
            return self._flagtune_default_configs, self._flagtune_default_strategy

        if self._flagtune_expand_op_name is None:
            expand_config = -1
            configs = []
        else:
            expand_config = runtime.get_expand_config(
                self._flagtune_expand_op_name,
                yaml_path=self._flagtune_yaml_path,
            )
            configs = runtime.ops_get_configs(
                self._flagtune_expand_op_name,
                yaml_path=self._flagtune_yaml_path,
                pre_hook=self._flagtune_pre_hook,
            )
        if expand_config == -1 or not configs:
            if not self._flagtune_warned:
                logger.warning(
                    "FlagTune expand config is unavailable for %s; using default configs.",
                    self._flagtune_expand_op_name or op_name,
                )
                self._flagtune_warned = True
            return self._flagtune_default_configs, self._flagtune_default_strategy

        return configs, expand_config["strategy"]

    def get_benchmark_key(self, args):
        # SQL cache columns require scalar keys. Encode composite arguments
        # without applying the strategy's shape bucketing to measurements.
        values = (args[k] for k in self.keys if k in args)
        key = tuple(
            repr(value) if isinstance(value, (tuple, list)) else value
            for value in values
        )
        key += tuple(str(dtype) for dtype in _infer_tensor_dtypes(args.values()))
        return key + tuple(self._benchmark_protocol)

    def _normalize_strategy(self, strategy):
        if isinstance(strategy, str):
            strategy = LibTuner.get_strategy(strategy)
        if not isinstance(strategy, (list, tuple)):
            strategy = [strategy] * len(self.keys)
        assert len(strategy) == len(
            self.keys
        ), f"the length of strategy {len(strategy)} must match the length of keys {len(self.keys)}"
        return [LibTuner.get_strategy(s) if isinstance(s, str) else s for s in strategy]

    def _set_configs_and_strategy(self, configs, strategy, *, mode=None):
        self.configs = configs
        self.strategy = self._normalize_strategy(strategy)
        if mode is not None:
            self._flagtune_mode = runtime.TuningMode(mode)
        self.__dict__.pop("configs_hash", None)
        self.__dict__.pop("kernel_hash", None)
        self.config_table_name = self._make_config_table_name()
        self.benchmark_table_name = self._make_benchmark_table_name()
        self.cache = libcache[self.config_table_name]

    @cached_property
    def cache_key(self) -> str:
        jit_fn = self.fn
        while not isinstance(jit_fn, triton.runtime.JITFunction):
            jit_fn = jit_fn.fn
        return jit_fn.cache_key

    @cached_property
    def kernel_hash(self) -> str:
        # The hash covers the kernel source and the candidate list, not the
        # rules that prune the list per shape. `cache_version` lets a kernel
        # whose pruning rule changes start a new table. Left unset, the hash is
        # the same as before, so existing tuning results are kept.
        version = "" if self.cache_version is None else f"@{self.cache_version}"
        return hashlib.md5(
            f"{self.cache_key}{self.configs_hash}{version}".encode("utf-8")
        ).hexdigest()[:32]

    @cached_property
    def configs_hash(self) -> str:
        return hashlib.md5(
            ",".join(map(lambda config: str(config), self.configs)).encode("utf-8")
        ).hexdigest()[:32]

    def get_key(self, args):
        """Return the strategy-normalized key used only by ConfigCache."""
        if self.strategy is None:
            key = tuple(args[k] for k in self.keys if k in args)
        else:
            key = tuple(
                starmap(
                    lambda idx0, idx1: self.strategy[idx0](args[idx1]),
                    enumerate(self.keys),
                )
            )
        key += tuple(str(dtype) for dtype in _infer_tensor_dtypes(args.values()))
        return key

    @abstractmethod
    def policy(
        self,
        fn: Callable[[triton.Config], List[float]],
        configs: Iterator[triton.Config],
        args: Tuple[Any],
        kwargs: Dict[str, Any],
    ) -> Tuple[triton.Config, Dict[str, float]]:
        raise NotImplementedError(
            f"`policy` isn't implemented in {self.__class__.__name__}"
        )

    @classmethod
    def register(cls, name: str):
        """Register a subclass of `LibTuner` with a name.

        Args:
            name: The name of the subclass.
        Returns:
            A decorator that registers the subclass with the name.
        """

        def decorator(subclass):
            cls._dispatch_table[name] = subclass
            return subclass

        return decorator

    @classmethod
    def get(cls, name: str):
        return cls._dispatch_table[name]

    @classmethod
    def get_strategy(cls, name: str):
        return cls._strategy_table[name]

    @staticmethod
    def register_policy(
        name: str,
    ) -> Type[LibTuner]:
        """A decorator to register a policy for `LibTuner`.

        This decorator allows you to create a new `LibTuner` subclass without defining a new class explicitly.
        The new subclass will have the `policy` method set to the provided policy function and will be registered under
        the specified name in the `LibTuner` dispatch table.
        """

        def decorator(
            policy_impl: Callable[
                [
                    Callable[[triton.Config], List[float]],
                    Iterator[triton.Config],
                    Tuple[Any],
                    Dict[str, Any],
                ],
                Tuple[triton.Config, Dict[str, float]],
            ],
        ):
            takes_tuner = len(inspect.signature(policy_impl).parameters) == 5

            @LibTuner.register(name)
            class AnonymousLibTunerImpl(LibTuner):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)

                def policy(
                    self,
                    fn: Callable[[triton.Config], List[float]],
                    configs: Iterator[triton.Config],
                    args: Tuple[Any],
                    kwargs: Dict[str, Any],
                ) -> Tuple[triton.Config, Dict[str, float]]:
                    if takes_tuner:
                        return policy_impl(self, fn, configs, args, kwargs)
                    return policy_impl(fn, configs, args, kwargs)

            return AnonymousLibTunerImpl

        return decorator

    @staticmethod
    def register_strategy(name: str):
        def decorator(
            strategy: Union[Callable[[Any], Any], List[Callable[[Any], Any]]],
        ):
            LibTuner._strategy_table[name] = strategy
            return strategy

        return decorator

    def run(self, *args, **kwargs):
        self.benchmark_success_count = 0
        self.benchmark_cache_hit_count = 0
        # Bind this invocation before consulting its model's failure state.
        self.nargs = dict(zip(self.arg_names, args))
        # Direct callers must reselect when switching model identities, and
        # revisit a failed identity before a best-config cache hit bypasses it.
        if _supports_flagtune_cost_model(self) and cost_model._COST_MODEL_DISABLED_OPS:
            arguments = {**self.nargs, **kwargs}
            key = cost_model.failure_key(self, arguments)
            disabled = cost_model.is_auto_disabled(*key)
            if key != getattr(self, "_flagtune_failure_key", None) or disabled:
                self.apply_flagtune(arguments)
        run_mode = getattr(self, "_run_mode", "normal")
        self._flagtune_fallback_cache = None
        bypass_config_cache = run_mode != "normal"
        exhaustive_collection = run_mode == "exhaustive_collection"
        if hasattr(self, "seen_tuned_metas"):
            self.seen_tuned_metas = {}  # flagtree aabs: deduplicate tuned meta
        self._last_benchmark_args = tuple(args)
        self._last_benchmark_meta = dict(kwargs)
        # `arg_names` corresponds to the arguments of the `JITFunction`'s signature,
        # so please make sure the orders of `arg_names` and `args` match.
        self.nargs = dict(zip(self.arg_names, args))
        used_cached_result = True
        cost_model_mode = (
            getattr(self, "_flagtune_mode", runtime.TuningMode.DEFAULT)
            is runtime.TuningMode.COST_MODEL
        )
        # In CM mode the policy first resolves the actual runtime domain. A
        # singleton Default list says nothing about Expanded's candidate count.
        if len(self.configs) > 1 or bypass_config_cache or cost_model_mode:
            all_args = {**self.nargs, **kwargs}
            _args = {k: v for k, v in all_args.items() if k in self.arg_names}
            config_key = self.get_key(_args)
            benchmark_key = self.get_benchmark_key(_args)
            if bypass_config_cache or config_key not in self.cache:
                cache: BenchmarkCache = libcache[
                    self.benchmark_table_name, benchmark_key
                ]
                # prune configs
                used_cached_result = False
                pruned_configs = (
                    self.configs
                    if cost_model_mode and not exhaustive_collection
                    else self.prune_configs(kwargs)
                )
                bench_start = time.time()

                def bench(config: triton.Config) -> List[float]:
                    ret = cache.get(config)
                    if ret is None:
                        ret = self._bench(*args, config=config, **kwargs)
                        # Some Triton backends (e.g. tsingmicro with
                        # use_cuda_graph=True) return a scalar float from
                        # _bench instead of the standard (p50, p20, p80) tuple.
                        # Normalize to a 3-element tuple for compatibility with
                        # SQLPersistantModel.put_benchmark and other consumers.
                        if isinstance(ret, (int, float)):
                            ret = (ret, ret, ret)
                        if ret and all(math.isfinite(float(value)) for value in ret):
                            self.benchmark_success_count += 1
                        cache[config] = tuple(ret)
                    else:
                        self.benchmark_cache_hit_count += 1
                    return list(ret)

                if exhaustive_collection:
                    best_config, timings = LibTuner.get("default").policy(
                        self,
                        bench,
                        pruned_configs,
                        args,
                        kwargs,
                    )
                else:
                    best_config, timings = self.policy(
                        bench,
                        pruned_configs,
                        args,
                        kwargs,
                    )
                bench_end = time.time()
                self.bench_time = bench_end - bench_start
                config = best_config
                if not bypass_config_cache:
                    if self._flagtune_fallback_cache is None:
                        self.cache[config_key] = best_config
                        config = self.cache[config_key]
                    else:
                        fallback_cache, fallback_key = self._flagtune_fallback_cache
                        fallback_cache[fallback_key] = best_config
                full_nargs = {
                    **self.nargs,
                    **kwargs,
                    **config.all_kwargs(),
                }
                self.pre_hook(full_nargs, reset_only=True)
                self.configs_timings = timings
            else:
                config = self.cache[config_key]
            if config.pre_hook is None:
                cached_kwargs = config.all_kwargs()
                for original_config in self.configs:
                    if original_config.all_kwargs() == cached_kwargs:
                        # Use the original config which has the pre_hook
                        config = original_config
                        break
                if config.pre_hook is None and self._flagtune_pre_hook is not None:
                    # SQL config caches serialize parameters, not Python hooks.
                    # Model proposals may come from Expanded rather than self.configs.
                    config.pre_hook = self._flagtune_pre_hook
        else:
            config = self.configs[0]
        self.best_config = config
        if os.getenv("TRITON_PRINT_AUTOTUNING", None) == "1" and not used_cached_result:
            print(
                f"Triton autotuning for function {self.base_fn.__name__} finished after "
                f"{self.bench_time:.2f}s; config key: {config_key}, "
                f"benchmark key: {benchmark_key}, "
                f"best config selected: {self.best_config};"
            )
        full_nargs = {**self.nargs, **kwargs, **config.all_kwargs()}
        if (
            hasattr(self, "shared_config_pre_hook")
            and self.shared_config_pre_hook is not None
        ):
            self.shared_config_pre_hook(full_nargs)
        elif config.pre_hook is not None:
            config.pre_hook(full_nargs)
        ret = self.fn.run(
            *args,
            **kwargs,
            **config.all_kwargs(),
        )
        self.nargs = None
        return ret


def _flagtune_legacy_fallback(self, bench_fn, args, kwargs, op_name):
    """Run the existing Default/Expanded route without re-entering FlagTune."""
    self._flagtune_fallback_cache = None
    fallback_mode = runtime.resolve_tuning_mode(op_name, supports_cost_model=False)
    fallback_configs, strategy = self._flagtune_configs_for_mode(op_name, fallback_mode)
    previous = (self.configs, self.strategy, self._flagtune_mode)
    try:
        self._set_configs_and_strategy(fallback_configs, strategy, mode=fallback_mode)
        pruned = list(self.prune_configs(kwargs))
        if not pruned:
            raise RuntimeError(f"legacy fallback has no legal configs for {op_name}")
        run_mode = getattr(self, "_run_mode", "normal")
        if run_mode == "normal":
            arguments = {**(self.nargs or {}), **kwargs}
            key = self.get_key(
                {k: v for k, v in arguments.items() if k in self.arg_names}
            )
            self._flagtune_fallback_cache = (self.cache, key)
            if key in self.cache:
                cached = self.cache[key]
                # Restore the live Config's hook and do not resurrect a cached
                # candidate that the current shape's legality filter rejected.
                for candidate in pruned:
                    if candidate.all_kwargs() == cached.all_kwargs():
                        pruned = [candidate]
                        break
        return self.get("default").policy(self, bench_fn, pruned, args, kwargs)
    finally:
        configs, strategy, mode = previous
        self._set_configs_and_strategy(configs, strategy, mode=mode)


@LibTuner.register_policy("flagtune")
def flagtune_policy(
    self,
    bench_fn: Callable[[triton.Config], List[float]],
    configs: Iterator[triton.Config],
    args: Tuple[Any],
    kwargs: Dict[str, Any],
) -> Tuple[triton.Config, Dict[str, float]]:
    """Delegate Cost Model selection while keeping legacy tuner state local."""
    return cost_model.run_policy(
        self,
        bench_fn,
        configs,
        args,
        kwargs,
        supports_cost_model=_supports_flagtune_cost_model(self),
        infer_tensor_dtypes=_infer_tensor_dtypes,
        default_policy=self.get("default").policy,
        legacy_fallback=_flagtune_legacy_fallback,
    )


@LibTuner.register_strategy(None)
@LibTuner.register_strategy("default")
def default_strategy(key: Any) -> Any:
    return key


@LibTuner.register_strategy("log")
def log2_strategy(key: Union[int, float]) -> float:
    return 2 ** math.ceil(math.log2(key))


@LibTuner.register_strategy("align32")
def align32_strategy(key: Union[int, float]) -> int:
    if key == 0:
        return 0
    if key < 32:
        return 2 ** math.ceil(math.log2(key))
    return math.ceil(key / 32) * 32


@LibTuner.register_policy("default")
def default_policy(
    bench_fn: Callable[[triton.Config], List[float]],
    configs: Iterator[triton.Config],
    args: Tuple[Any],
    kwargs: Dict[str, Any],
) -> Tuple[triton.Config, Dict[str, float]]:
    """Default policy for offline autotuning.

    Args:
        bench_fn: The function to benchmark.
        configs: The collection of the configuration search space.
        args: Kernel launch arguments.
        kwargs: Kernel launch arguments.
    Returns:
        A tuple containing the best configuration and a dictionary of timings for each configuration.

    This is one way to implement a default policy for offline autotuning. It's equal to the following
    ```
    @LibTuner.register("default")
    class DefaultLibTunerImpl(LibTuner):
        def __init__(
            self,
            *args,
            **kwargs,
        ):
            super().__init__(
                *args,
                **kwargs,
            )

        @staticmethod
        def policy(
            bench_fn: Callable[[triton.Config], List[float]],
            configs: Iterator[triton.Config],
            args: Tuple[Any],
            kwargs: Dict[str, Any],
        ) -> Tuple[triton.Config, Dict[str, float]]:
            timings: Dict[triton.Config, int] = {
                config: bench_fn(config) for config in configs
            }
            best_config: triton.Config = min(timings, key=timings.get)
            return best_config, timings
    ```
    In this way policies could be extended by registering a definition function quickly,
    or by creating a new subclass of `LibTuner` and overriding the `policy` method to have
    more control over the autotuning process.
    """
    timings: Dict[triton.Config, float] = {
        config: bench_fn(config) for config in configs
    }
    best_config: triton.Config = min(timings, key=timings.get)
    return best_config, timings


def libtuner(
    configs,
    key,
    prune_configs_by=None,
    reset_to_zero=None,
    restore_value=None,
    pre_hook=None,
    post_hook=None,
    warmup=25,
    rep=100,
    use_cuda_graph=False,
    do_bench=None,
    strategy: Union[
        str, Callable[[Any], Any], List[Union[str, Callable[[Any], Any]]]
    ] = "default",
    policy: Union[str, Type[LibTuner]] = "default",
    flagtune_op_name=None,
    flagtune_expand_op_name=None,
    flagtune_yaml_path=None,
    flagtune_pre_hook=None,
    flagtune_op_id=None,
    flagtune_variant=None,
    flagtune_dtype_resolver=None,
    cache_version=None,
):
    """Decorator for triton library autotuner.

    `cache_version` is mixed into the name of the persisted tuning table. Pass
    it when `prune_configs_by` changes which candidates a shape may use: the
    pruning only runs on a cache miss, so shapes tuned under the old rule would
    otherwise keep their old result. Change the value whenever the rule changes.

    `strategy` is a function that takes a key and returns a value.
    It accepts a string, which is the name of a registered strategy, or a callable function.
    In this form it will be applied to each key in the `key` list.
    If it's a tuple or list, it should have the same length as `key`,
    and each element should be a string or a callable function that takes a key and returns a value.
    `policy` accepts a string, which is the name of a registered `LibTuner` subclass, or a `LibTuner` subclass itself.
    """

    if isinstance(policy, str):
        policy = LibTuner.get(policy)
    assert issubclass(
        policy, LibTuner
    ), f"the class of {policy.__name__} is {policy.__class__.__name__}, not a subclass of {LibTuner.__name__}"

    def decorator(fn):
        return policy(
            fn,
            fn.arg_names,
            configs,
            key,
            reset_to_zero,
            restore_value,
            pre_hook=pre_hook,
            post_hook=post_hook,
            prune_configs_by=prune_configs_by,
            warmup=warmup,
            rep=rep,
            use_cuda_graph=use_cuda_graph,
            do_bench=do_bench,
            strategy=strategy,
            flagtune_op_name=flagtune_op_name,
            flagtune_expand_op_name=flagtune_expand_op_name,
            flagtune_yaml_path=flagtune_yaml_path,
            flagtune_pre_hook=flagtune_pre_hook,
            flagtune_op_id=flagtune_op_id,
            flagtune_variant=flagtune_variant,
            flagtune_dtype_resolver=flagtune_dtype_resolver,
            cache_version=cache_version,
        )

    return decorator


class LibEntry(triton.KernelInterface):
    def __init__(
        self,
        fn,
    ):
        self.fn = fn
        self.arg_names = fn.arg_names
        self.divisibility = 16
        self.kernel_cache = tuple(dict() for _ in range(DEVICE_COUNT))
        self._has_flagtune_tuner = self._contains_flagtune_tuner(fn)
        self._cpu_cache = dict()

        while not isinstance(fn, triton.runtime.JITFunction):
            fn = fn.fn
        self.jit_function: triton.runtime.JITFunction = fn
        self.specialize_indices = [
            p.num
            for p in self.jit_function.params
            if not p.is_constexpr and not p.do_not_specialize
        ]
        self.do_not_specialize_indices = [
            p.num
            for p in self.jit_function.params
            if not p.is_constexpr and p.do_not_specialize
        ]
        self.lock = multiprocessing.Lock()
        self.signature = fn.signature
        self._kernel_params = frozenset(p.name for p in self.jit_function.params)

    @staticmethod
    def _contains_flagtune_tuner(fn):
        while not isinstance(fn, triton.runtime.JITFunction):
            if getattr(fn, "apply_flagtune", None) is not None and (
                getattr(fn, "_flagtune_op_name", None) is not None
                or (
                    getattr(fn, "_flagtune_op_id", None) is not None
                    and getattr(fn, "_flagtune_variant", None) is not None
                )
            ):
                return True
            fn = getattr(fn, "fn", None)
            if fn is None:
                break
        return False

    def _apply_flagtune(self, args=(), kwargs=None):
        arguments = {**dict(zip(self.arg_names, args)), **(kwargs or {})}
        changed = False
        failure_states = []
        fn = self.fn
        while not isinstance(fn, triton.runtime.JITFunction):
            apply_flagtune = getattr(fn, "apply_flagtune", None)
            if apply_flagtune is not None:
                if _supports_flagtune_cost_model(fn):
                    if cost_model._COST_MODEL_DISABLED_OPS:
                        key = cost_model.failure_key(fn, arguments)
                        if cost_model.is_auto_disabled(*key):
                            failure_states.append(key)
                    changed = apply_flagtune(arguments) or changed
                else:
                    changed = apply_flagtune() or changed
            fn = getattr(fn, "fn", None)
            if fn is None:
                break
        # A newly failed identity must invalidate compiled model launches.
        # Other identities can continue to select their own tuning mode.
        state = tuple(failure_states)
        changed = state != getattr(self, "_flagtune_failure_states", ()) or changed
        self._flagtune_failure_states = state
        if changed:
            for cache in self.kernel_cache:
                cache.clear()
            self._cpu_cache.clear()

    def key(self, spec_args, dns_args, const_args):
        def spec_arg(arg):
            if hasattr(arg, "data_ptr"):
                if runtime.device.vendor_name == "hygon" and hasattr(
                    triton.backends, "hcu"
                ):
                    from triton.backends.hcu.compiler import HIPBackend

                    if hasattr(HIPBackend, "get_tensor_specialization"):
                        return (
                            arg.dtype,
                            arg.data_ptr() % self.divisibility == 0,
                            HIPBackend.get_tensor_specialization(arg),
                        )
                return (arg.dtype, arg.data_ptr() % self.divisibility == 0)
            return (type(arg), arg)

        def dns_arg(arg):
            if hasattr(arg, "data_ptr"):
                return arg.dtype
            if not isinstance(arg, int):
                return type(arg)
            if -(2**31) <= arg and arg <= 2**31 - 1:
                return "i32"
            if 2**63 <= arg and arg <= 2**64 - 1:
                return "u64"
            return "i64"

        spec_key = [spec_arg(arg) for arg in spec_args]
        dns_key = [dns_arg(arg) for arg in dns_args]
        # const args passed by position
        return tuple(spec_key + dns_key + const_args)

    def _launch_options_key(self, kwargs):
        """Key the launch keywords that are compile options.

        A hit below returns the cached kernel without reaching `JITFunction`,
        whose own cache keys on these options. Leaving them out of the entry key
        hands a launch asking for one `num_stages` a kernel built with another.
        Results stay correct, but the requested option silently stops applying.

        Anything that is not a kernel parameter is an option. `grid` and
        `warmup` steer the launch rather than the build, as in `JITFunction.run`.
        Values are keyed by `repr`, the way `JITFunction` stringifies its
        options, which also keeps list-valued options hashable.
        """
        kernel_params = self._kernel_params
        options = [
            (name, repr(value))
            for name, value in kwargs.items()
            if name not in kernel_params and name != "grid" and name != "warmup"
        ]
        options.sort()
        return tuple(options)

    def run(self, *args, **kwargs):
        grid = kwargs["grid"]
        if self._has_flagtune_tuner:
            self._apply_flagtune(args, kwargs)

        # collect all the arguments
        spec_args = []  # specialize arguments
        dns_args = []  # do not specialize arguments
        const_args = []  # constexpr arguments
        k_args = OrderedDict()
        param_names = list(self.signature.parameters.keys())
        for i, arg in enumerate(args):
            hashable_arg = arg
            if (
                hasattr(arg, "__class__")
                and arg.__class__.__name__ == "TensorDescriptor"
            ):
                # Create a hashable representation of TensorDescriptor
                hashable_arg = (
                    "TensorDescriptor",
                    tuple(arg.shape) if hasattr(arg, "shape") else None,
                    tuple(arg.strides) if hasattr(arg, "strides") else None,
                    tuple(arg.block_shape) if hasattr(arg, "block_shape") else None,
                    arg.padding if hasattr(arg, "padding") else None,
                    # Add other relevant attributes
                )
            if i in self.specialize_indices:
                k_args[param_names[i]] = arg
                spec_args.append(hashable_arg)
            elif i in self.do_not_specialize_indices:
                k_args[param_names[i]] = arg
                dns_args.append(hashable_arg)
            else:
                if (3, 3) <= (major_version, minor_version) <= (3, 9):
                    k_args[param_names[i]] = arg
                const_args.append(hashable_arg)
        for p in self.jit_function.params[len(args) :]:
            if p.name in kwargs:
                val = kwargs[p.name]
            elif p.default is inspect._empty:
                continue
            else:
                val = p.default

            if p.is_constexpr:
                const_args.append(val)
                if (3, 3) <= (major_version, minor_version) <= (3, 9):
                    k_args[p.name] = val
            elif p.do_not_specialize:
                dns_args.append(val)
                k_args[p.name] = val
            else:
                spec_args.append(val)
                k_args[p.name] = val

        if self._has_flagtune_tuner:
            flagtune_dtypes = _infer_tensor_dtypes(k_args.values())
            const_args.append(
                ("flagtune_dtypes",) + tuple(str(value) for value in flagtune_dtypes)
            )

        # The options are appended here, not inside `key`, which other modules
        # call to rebuild the option-free part of an entry key.
        entry_key = self.key(
            spec_args, dns_args, const_args
        ) + self._launch_options_key(kwargs)
        device = torch_device_fn.current_device()
        # CPU has one device per process and `current_device()` returns the
        # string "cpu" (can't index into the int-keyed `kernel_cache` tuple).
        # This branch is CPU-generic — any future x86 / RISC-V CPU backend
        # reuses the same path; no ARM-specific assumption here.
        if device == "cpu":
            cache = self._cpu_cache
        else:
            cache = self.kernel_cache[device]
        while entry_key not in cache:
            # NOTE: we serialize the first run of a jit function regardless of which device to run on
            # because Triton runtime is currently not threadsafe.
            with self.lock:
                if entry_key in cache:
                    break
                kernel = self.fn.run(*args, **kwargs)
                fn = self.fn
                # collect constexpr arguments for grid computation
                constexprs = {}
                tune_constexprs = {}
                heur_constexprs = {}
                launch_pre_hooks = []
                while not isinstance(fn, triton.runtime.JITFunction):
                    if isinstance(fn, triton.runtime.Autotuner):
                        config = fn.best_config
                        constexprs["num_warps"] = config.num_warps
                        constexprs["num_stages"] = config.num_stages
                        constexprs["num_ctas"] = config.num_ctas
                        constexprs = {**constexprs, **config.kwargs}
                        tune_constexprs = {**tune_constexprs, **config.kwargs}
                        launch_hook = (
                            getattr(fn, "shared_config_pre_hook", None)
                            or config.pre_hook
                        )
                        if launch_hook is not None:
                            launch_pre_hooks.append((launch_hook, config.all_kwargs()))
                    elif isinstance(fn, triton.runtime.Heuristics):
                        for v, heur in fn.values.items():
                            heur_constexprs[v] = heur(
                                {
                                    **dict(zip(fn.arg_names, args)),
                                    **kwargs,
                                    **constexprs,
                                }
                            )
                            constexprs[v] = heur_constexprs[v]
                    else:
                        raise RuntimeError("Invalid Runtime Function")
                    fn = fn.fn
                for p in self.jit_function.params:
                    if (
                        p.is_constexpr
                        and p.name not in constexprs
                        and (p.default is not inspect._empty)
                    ):
                        constexprs[p.name] = p.default
                cache[entry_key] = (
                    kernel,
                    constexprs,
                    tune_constexprs,
                    heur_constexprs,
                    tuple(launch_pre_hooks),
                )
            return kernel, constexprs

        (
            kernel,
            constexprs,
            tune_constexprs,
            heur_constexprs,
            launch_pre_hooks,
        ) = cache[entry_key]

        if callable(grid):
            # collect all arguments to the grid fn，ie:
            # 1. args,
            # 2. kwargs,
            # 3. all all other captured arguments in CompiledKernel from Autotunner & Heuristics
            # when kwargs & captured args conflict, captured args have higher priority
            meta = {**dict(zip(self.arg_names, args)), **kwargs, **constexprs}
            grid = grid(meta)
        grid = grid + (1, 1)

        if launch_pre_hooks:
            hook_nargs = {**dict(zip(self.arg_names, args)), **kwargs}
            for pre_hook, hook_kwargs in launch_pre_hooks:
                pre_hook({**hook_nargs, **hook_kwargs})

        if (3, 3) <= (major_version, minor_version) <= (3, 9):
            all_args = []
            missing_keys = []
            for key in list(self.signature.parameters.keys()):
                if key in k_args:
                    all_args.append(k_args[key])
                elif key in tune_constexprs:
                    all_args.append(tune_constexprs[key])
                elif key in heur_constexprs:
                    all_args.append(heur_constexprs[key])
                elif key in constexprs:
                    all_args.append(constexprs[key])
                else:
                    missing_keys.append(key)
                if len(missing_keys):
                    raise RuntimeError(
                        f"[libentry]: probably a bug, the following kernel params where not captured: {missing_keys}"
                    )
            kernel[grid[0:3]](*all_args)
        else:
            kernel[grid[0:3]](*k_args.values())
        return kernel, constexprs


_CachedLaunch = namedtuple(
    "_CachedLaunch",
    "n_args kw_keys kw_values tail order grid_size launcher launch cooperative pdl "
    "scratch function packed_metadata",
)


class CachedLauncher:
    """Launch a LibEntry kernel again without the per-call work of ``LibEntry.run``.

    ``LibEntry.run`` finds the compiled kernel for a call with a key that it
    rebuilds from every argument, in Python, on every call. A caller that knows
    what its kernel depends on supplies that key itself:

        fast = CachedLauncher(kernel)
        if not fast(key, grid, *args, **kwargs):
            kernel[grid](*args, **kwargs)

    The first call for a key takes the normal path, which tunes, compiles and
    caches, and the launcher keeps what that path settled on. A later call with
    the same key launches the compiled kernel directly. That is the last step
    of ``LibEntry.run`` without the argument lists, the key and the stream
    queries in front of it.

    The key has to tell apart every pair of calls that differ in what the
    compiled kernel depends on: the scalar arguments, the constexpr arguments,
    the launch options, the device, the dtype of each tensor and whether the
    address of each tensor is divisible by ``kernel.divisibility``, which
    Triton specializes on. The addresses themselves need not be in it. The
    calls of one key have to keep the form of their first call: the same
    number of positional arguments and the same keyword arguments with the
    same values. A call that does not is left to the normal path.

    Only calls with their runtime arguments by position and a keyword for each
    constexpr parameter are launched directly. The grid is evaluated once more
    when a key is first seen. Launch options such as ``launch_pdl`` go in
    ``options``: they shape the compiled kernel and so belong in the key. The
    first call of a key hands them to the normal path, a later call launches
    without them.

    ``launch`` is the shorter form for a key that ``__call__`` has seen: the
    runtime arguments by position, as tensors or as their addresses, and the
    device. It costs a third of ``__call__``: it skips the keyword arguments,
    whose values are part of the key, and calls the launch function of the
    compiled kernel directly, which takes an address faster than a tensor.

    The direct launch is the call that ``CompiledKernel.__getitem__`` makes on
    Triton 3.3 to 3.9 with the CUDA driver. Other versions and backends are not
    checked against it and leave the launcher disabled, as FlagTune does, since
    the normal path may rewrite the arguments of a FlagTune kernel first. The
    launcher also leaves the work to the normal path while a tool is registered
    to see kernel launches, so that the tool keeps its launch metadata.
    """

    def __init__(self, kernel: LibEntry):
        self.kernel = kernel
        self.launches = 0
        self.enabled = (
            runtime.device.vendor_name == "nvidia"
            and (3, 3) <= (major_version, minor_version) <= (3, 9)
            and not kernel._has_flagtune_tuner
            and _raw_stream is not None
        )
        # Where the installed Triton keeps its launch hooks: behind triton.knobs,
        # or on CompiledKernel with Triton 3.3 to 3.5.
        from triton.compiler.compiler import CompiledKernel

        holders = []
        try:
            from triton import knobs

            holders.append(knobs.runtime)
        except (ImportError, AttributeError):
            pass
        on_class = (CompiledKernel.launch_enter_hook, CompiledKernel.launch_exit_hook)
        elsewhere = any(
            (
                getattr(holder, "launch_enter_hook", None),
                getattr(holder, "launch_exit_hook", None),
            )
            == on_class
            for holder in holders
        )
        if not elsewhere:
            holders.append(CompiledKernel)
        # A hook chain keeps its hooks in a list, called `calls` or `hooks`
        # depending on the Triton version.
        names = ("launch_enter_hook", "launch_exit_hook")
        chain = next(
            (
                getattr(holder, name)
                for holder in holders
                for name in names
                if getattr(holder, name, None) is not None
            ),
            None,
        )
        listed = next(
            (
                attribute
                for attribute in ("calls", "hooks")
                if isinstance(getattr(chain, attribute, None), list)
            ),
            "calls",
        )
        self._hook_names = tuple((name, listed) for name in names)
        self._hook_holders = holders
        self._entries = {}

    def _hooks_quiet(self):
        """Whether no tool is registered to see kernel launches."""
        for holder in self._hook_holders:
            for name, listed in self._hook_names:
                hook = getattr(holder, name, None)
                # A hook chain keeps its hooks in a list; a plain hook is a callable.
                if hook is not None and getattr(hook, listed, hook) != []:
                    return False
        return True

    def __call__(self, key, grid, *args, options=None, **kwargs) -> bool:
        """Launch the kernel. False when the caller has to launch it itself."""
        if not self.enabled or not self._hooks_quiet():
            return False
        record = self._entries.get(key)
        if record is None:
            return self._remember(key, grid, args, kwargs, options)
        if (
            len(args) != record.n_args
            or tuple(kwargs) != record.kw_keys
            or tuple(kwargs.values()) != record.kw_values
        ):
            return False
        if record.order is None:
            all_args = (*args, *record.tail)
        else:
            # A constexpr parameter comes before the end of the positional arguments.
            all_args = tuple(
                args[index] if index >= 0 else record.tail[~index]
                for index in record.order
            )
        try:
            record.launcher(
                *record.grid_size,
                _raw_stream(torch_device_fn.current_device()),
                record.function,
                record.packed_metadata,
                None,  # launch metadata, which only the hooks read
                None,  # launch enter hook
                None,  # launch exit hook
                *all_args,
            )
        except Exception:
            # The launcher of this Triton does not take the call as written. The
            # caller's normal launch repeats it, or raises the real error.
            self.enabled = False
            self._entries.clear()
            return False
        self.launches += 1
        return True

    def launch(self, key, device, *args) -> bool:
        """Launch the kernel of a known key. False when ``__call__`` has to.

        ``device`` is the index of the device of the arguments, which has to
        be the current one: the kernel was loaded and the stream is looked up
        there. False also when the key is not known, when a tool is registered
        to see kernel launches, and when the kernel needs scratch memory that
        only its launcher allocates.
        """
        if not self.enabled:
            return False
        record = self._entries.get(key)
        if (
            record is None
            or record.scratch
            or record.order is not None
            or torch_device_fn.current_device() != device
            or not self._hooks_quiet()
        ):
            return False
        try:
            record.launch(
                *record.grid_size,
                _raw_stream(device),
                record.function,
                record.cooperative,
                record.pdl,
                None,  # global scratch, which only the launcher allocates
                None,  # profile scratch
                record.packed_metadata,
                None,  # launch metadata, which only the hooks read
                None,  # launch enter hook
                None,  # launch exit hook
                *args,
                *record.tail,
            )
        except Exception:
            # The launcher of this Triton does not take the call as written. The
            # caller's normal launch repeats it, or raises the real error.
            self.enabled = False
            self._entries.clear()
            return False
        self.launches += 1
        return True

    def _remember(self, key, grid, args, kwargs, options) -> bool:
        """Take the normal path for a key and keep what it settled on."""
        params = self.kernel.jit_function.params
        tail_names = tuple(p.name for p in params[len(args) :])
        taken = all(p.is_constexpr for p in params[len(args) :]) and set(kwargs) <= set(
            tail_names
        )
        result = self.kernel[grid](*args, **kwargs, **(options or {}))
        if not taken or not (isinstance(result, tuple) and len(result) == 2):
            return True
        kernel, constexprs = result
        if not all(name in kwargs or name in constexprs for name in tail_names):
            return True
        packed_metadata = getattr(kernel, "packed_metadata", None)
        function = getattr(kernel, "function", None)
        launcher = getattr(kernel, "run", None)
        if packed_metadata is None or function is None or launcher is None:
            return True
        tail = [
            kwargs[name] if name in kwargs else constexprs[name] for name in tail_names
        ]
        tail_index = {name: index for index, name in enumerate(tail_names)}
        # For each parameter, where its value comes from: an index into args, or
        # the complement of an index into the constexpr tail. None when the
        # runtime parameters come first, because args followed by tail is then
        # the parameter order.
        order = tuple(
            p.num if p.num < len(args) else ~tail_index[p.name] for p in params
        )
        if order == tuple(range(len(args))) + tuple(
            ~index for index in range(len(tail))
        ):
            order = None
        if callable(grid):
            full = (
                (*args, *tail)
                if order is None
                else tuple(
                    args[index] if index >= 0 else tail[~index] for index in order
                )
            )
            grid = grid(dict(zip(self.kernel.arg_names, full)))
        grid_size = tuple(int(size) for size in grid) + (1, 1)
        self._entries[key] = _CachedLaunch(
            len(args),
            tuple(kwargs),
            tuple(kwargs.values()),
            tuple(tail),
            order,
            grid_size[:3],
            launcher,
            getattr(launcher, "launch", None),
            getattr(launcher, "launch_cooperative_grid", False),
            getattr(launcher, "launch_pdl", False),
            bool(
                getattr(launcher, "global_scratch_size", 0)
                or getattr(launcher, "profile_scratch_size", 0)
            ),
            function,
            packed_metadata,
        )
        return True


def libentry():
    """Decorator for triton library entries."""

    def decorator(fn):
        return LibEntry(fn)

    return decorator
