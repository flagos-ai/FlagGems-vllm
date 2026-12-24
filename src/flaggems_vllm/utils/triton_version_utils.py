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

import functools
import inspect
import os
import re
import subprocess

import triton
from packaging.version import InvalidVersion, Version


def _coerce_triton_version(version: str) -> Version:
    try:
        return Version(version)
    except InvalidVersion:
        release = []
        for part in version.split("+", 1)[0].split(".")[:3]:
            match = re.match(r"\d+", part)
            release.append(match.group(0) if match else "0")
        while len(release) < 3:
            release.append("0")
        return Version(".".join(release))


def _triton_version_at_least(major: int, minor: int, patch: int = 0) -> bool:
    version = str(getattr(triton, "__version__", "0.0.0"))
    return _coerce_triton_version(version) >= Version(f"{major}.{minor}.{patch}")


def has_triton_tle(major: int = 0, minor: int = 0, patch: int = 0) -> bool:
    if not _triton_version_at_least(major, minor, patch):
        return False
    try:
        import triton.experimental.tle.language as _tle  # noqa: F401

        return True
    # A present TLE module can still fail to load for reasons other than a
    # missing import: on a CUDA 13 host FlagTree's flagcx wrapper dlopens a
    # CUDA 12 libcudart and raises OSError. This probe decides whether the TLE
    # fast paths are reachable, so any failure must degrade to "unavailable"
    # rather than propagate and break `import flaggems_vllm` outright.
    except Exception:
        return False


def has_triton_tle_attrs(
    attrs: tuple[str, ...],
    major: int = 0,
    minor: int = 0,
    patch: int = 0,
) -> bool:
    if not _triton_version_at_least(major, minor, patch):
        return False
    try:
        import triton.experimental.tle.language as tle
    except Exception:
        return False

    for attr in attrs:
        obj = tle
        for part in attr.split("."):
            if not hasattr(obj, part):
                return False
            obj = getattr(obj, part)
    return True


def supports_tle_primitives(
    primitives: tuple[str, ...], symbols: tuple[str, ...] = ()
) -> bool:
    """Check one backend route for the complete set of required TLE primitives."""
    # Layout types and memory scopes have no entry in the primitive registry.
    if not has_triton_tle_attrs(symbols, major=3, minor=6):
        return False
    try:
        import triton.experimental.tle as tle_api

        return bool(tle_api.is_tle_supported(primitives))
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        return False


@functools.lru_cache(maxsize=None)
def has_tle_range_reorder(major: int = 0, minor: int = 0, patch: int = 0) -> bool:
    """Whether ``tle.range`` takes the FlagTree ``reorder`` hint on this backend.

    FlagTree 3.6 adds ``tle.range(..., reorder=...)``, a prefetch hint for the
    reorder-loop-loads step of LoopUnroll (flagos-ai/FlagTree#775). Plain
    Triton 3.6 ships ``tle.range`` without it, so existence of the function is
    not enough; the keyword is looked up in its signature. The backend must
    also list ``range`` in its TLE whitelist, or compiling it raises.
    """
    if not _triton_version_at_least(major, minor, patch):
        return False
    try:
        import triton.experimental.tle as tle_api
        import triton.experimental.tle.language as tle

        params = inspect.signature(tle.range.__init__).parameters
        return "reorder" in params and tle_api.is_tle_supported("range")
    except Exception:
        return False


@functools.lru_cache(maxsize=None)
def has_tle_range_loop_vectorize() -> bool:
    """Whether ``tle.range`` supports loop vectorization on this backend."""
    try:
        import triton.experimental.tle as tle_api
        import triton.experimental.tle.language as tle

        if not tle_api.is_tle_supported("range"):
            return False
        return "loop_vectorize_factor" in inspect.signature(tle.range).parameters
    except Exception:
        return False


HAS_TLE = has_triton_tle()


def has_tle_device_mesh() -> bool:
    if not HAS_TLE:
        return False
    try:
        import triton.experimental.tle.language as tle_exp

        return hasattr(tle_exp, "device_mesh")
    except Exception:
        return False


HAS_TLE_DEVICE_MESH = has_tle_device_mesh()


SMALL_LDS_LIMIT_BYTES = 65536
LARGE_SMEM_TUNING_MIN_BYTES = 166_000
_TRUTHY_ENV_VALUES = frozenset({"1", "y", "on", "yes", "true"})
_PROBE_EXCEPTIONS = (
    ImportError,
    RuntimeError,
    AttributeError,
    KeyError,
    TypeError,
    ValueError,
    AssertionError,
    OSError,
    OverflowError,
    subprocess.SubprocessError,
)
_PIPELINE_OPTION_NAMES_CACHE: dict[object, frozenset[str]] = {}
_MAX_SHARED_MEM_CACHE: dict[int, tuple[object, object, int]] = {}


def _getenv_bool(name: str, default: bool) -> bool:
    """Match FlagTree py_getenv_bool (python/src/ir.cc) boolean env semantics."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in _TRUTHY_ENV_VALUES


def _pipeline_option_names() -> frozenset[str]:
    try:
        from triton.compiler.compiler import make_backend
        from triton.runtime.driver import driver

        target = driver.active.get_current_target()
        try:
            cached = _PIPELINE_OPTION_NAMES_CACHE.get(target)
        except TypeError:
            # Some backends return an unhashable target. Probe it on every call.
            cacheable = False
        else:
            if cached is not None:
                return cached
            cacheable = True
        options = make_backend(target).parse_options({})
        names = frozenset(
            name
            for name in type(options).__dataclass_fields__
            if name.startswith("pipeline_")
        )
        if cacheable:
            _PIPELINE_OPTION_NAMES_CACHE[target] = names
        return names
    except _PROBE_EXCEPTIONS:
        return frozenset()


def _parse_positive_int(raw: object) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    if isinstance(raw, str):
        try:
            parsed = int(raw)
        except ValueError:
            return None
        return parsed if parsed > 0 else None
    return None


def max_shared_memory_bytes(device_index: int) -> int | None:
    """Cache only valid device limits per active driver so failed probes retry."""
    if (
        isinstance(device_index, bool)
        or not isinstance(device_index, int)
        or device_index < 0
    ):
        return None
    try:
        from triton.runtime.driver import driver

        active_driver = driver.active
        active_utils = active_driver.utils
        cached = _MAX_SHARED_MEM_CACHE.get(device_index)
        if (
            cached is not None
            and cached[0] is active_driver
            and cached[1] is active_utils
        ):
            return cached[2]
        props = active_utils.get_device_properties(device_index)
        limit = _parse_positive_int(props["max_shared_mem"])
    except _PROBE_EXCEPTIONS:
        return None
    if limit is None:
        return None
    _MAX_SHARED_MEM_CACHE[device_index] = (active_driver, active_utils, limit)
    return limit


def _resolve_device_index(device: object) -> int | None:
    try:
        if isinstance(device, bool):
            return None
        if isinstance(device, int):
            return device if device >= 0 else None
        if device is not None:
            import torch

            resolved = torch.device(device)
            if resolved.type in ("cpu", "meta"):
                return None
            device = resolved.index
        if device is None:
            from flaggems_vllm.runtime import torch_device_fn

            device = torch_device_fn.current_device()
    except _PROBE_EXCEPTIONS:
        return None
    if isinstance(device, bool) or not isinstance(device, int) or device < 0:
        return None
    return device


def device_max_shared_memory_bytes(device: object = None) -> int | None:
    index = _resolve_device_index(device)
    return None if index is None else max_shared_memory_bytes(index)


def _active_vendor_name() -> str | None:
    try:
        from flaggems_vllm import runtime

        vendor = runtime.device.vendor_name
    except _PROBE_EXCEPTIONS:
        return None
    return vendor if isinstance(vendor, str) and vendor else None


def _active_target_backend() -> str | None:
    try:
        from triton.runtime.driver import driver

        backend = driver.active.get_current_target().backend
    except _PROBE_EXCEPTIONS:
        return None
    return backend if isinstance(backend, str) and backend else None


def _knob_override(name: str, *groups: str) -> bool | None:
    # Read only explicit instance values. Descriptors can retain old env defaults.
    try:
        knobs = triton.knobs.__dict__
        for backend in groups:
            group = knobs.get(backend)
            if group is None:
                continue
            override = group.__dict__.get(name)
            if override is not None:
                return bool(override)
    except _PROBE_EXCEPTIONS:
        return None
    return None


def _pipeline_knob_groups(vendor: str | None, backend: str | None) -> tuple[str, ...]:
    if backend == "cuda":
        if vendor == "thead":
            return ("ppu",)
        return ("nvidia", "cuda")
    if backend == "hip":
        if vendor == "hygon":
            return ("hcu",)
        if vendor == "amd":
            return ("amd",)
        return ("hcu", "amd", "hip")
    if backend is not None:
        return {
            "ppu": ("ppu",),
            "hcu": ("hcu",),
            "maca": ("metax",),
            "musa": ("musa",),
        }.get(backend, (backend,))
    return {
        "thead": ("ppu",),
        "nvidia": ("nvidia", "cuda"),
        "hygon": ("hcu",),
        "amd": ("amd",),
        "metax": ("metax",),
        "mthreads": ("musa",),
        "iluvatar": ("iluvatar",),
    }.get(vendor or "", ())


def pipeline_enhance_enabled() -> bool:
    enabled = _getenv_bool("FLAGTREE_PIPELINE_ENHANCE", True)
    groups = _pipeline_knob_groups(_active_vendor_name(), _active_target_backend())
    override = _knob_override("pipeline_enhance", *groups)
    return enabled if override is None else override


def hip_use_async_copy_enabled() -> bool:
    vendor = _active_vendor_name()
    if vendor == "hygon":
        groups: tuple[str, ...] = ("hcu",)
    elif vendor == "amd":
        groups = ("amd",)
    else:
        groups = ("hcu", "amd")
    override = _knob_override("use_async_copy", *groups)
    if override is not None:
        return override
    return _getenv_bool("TRITON_HIP_USE_ASYNC_COPY", False)


def has_pipeline_options(*names: str) -> bool:
    available = _pipeline_option_names()
    return all(name in available for name in names) if names else bool(available)


def pipeline_options(**options) -> dict:
    """Keep the FlagTree pipeline options the active backend accepts.

    ``pipeline_*`` are per-kernel compile options of the FlagTree software
    pipeliner, read from the option class of whichever backend is active. One
    that does not have them rejects them as unknown launch keywords, so they
    are dropped and the kernel keeps its own configuration. Pass the result as
    launch keywords or into a ``triton.Config``; where an accepted option
    takes effect is the compiler's decision.
    """
    if not pipeline_enhance_enabled():
        return {}
    names = _pipeline_option_names()
    return {name: value for name, value in options.items() if name in names}


def _is_sm90_nvidia_backend(device: object) -> bool:
    try:
        from triton.runtime.driver import driver

        from flaggems_vllm import runtime

        if runtime.device.vendor_name != "nvidia":
            return False
        target = driver.active.get_current_target()
        if target.backend != "cuda":
            return False
        arch = target.arch
        if isinstance(arch, bool) or not isinstance(arch, int) or arch < 90:
            return False
        major, minor = (
            runtime.torch_device_fn.get_device_capability()
            if device is None
            else runtime.torch_device_fn.get_device_capability(device)
        )
        return (major, minor) >= (9, 0)
    except _PROBE_EXCEPTIONS:
        return False


def pipeline_tuning_applies(
    *option_names: str,
    device: object = None,
) -> bool:
    """Restrict H20 launch thresholds to compatible large-SMEM SM90 CUDA devices."""
    if not pipeline_enhance_enabled():
        return False
    if not has_pipeline_options(*option_names):
        return False
    if not _is_sm90_nvidia_backend(device):
        return False
    max_smem = device_max_shared_memory_bytes(device)
    if max_smem is None or max_smem < LARGE_SMEM_TUNING_MIN_BYTES:
        return False
    return True
