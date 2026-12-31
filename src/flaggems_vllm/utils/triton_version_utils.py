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

import functools
import inspect
import re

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


@functools.lru_cache(maxsize=None)
def _pipeline_option_names() -> frozenset:
    try:
        from triton.compiler.compiler import make_backend
        from triton.runtime.driver import driver

        options = make_backend(driver.active.get_current_target()).parse_options({})
    except Exception:
        return frozenset()
    return frozenset(
        name
        for name in type(options).__dataclass_fields__
        if name.startswith("pipeline_")
    )


def pipeline_options(**options) -> dict:
    """Keep the FlagTree pipeline options the active backend accepts.

    ``pipeline_*`` are per-kernel compile options of the FlagTree software
    pipeliner, read from the option class of whichever backend is active. One
    that does not have them rejects them as unknown launch keywords, so they
    are dropped and the kernel keeps its own configuration. Pass the result as
    launch keywords or into a ``triton.Config``; where an accepted option
    takes effect is the compiler's decision.
    """
    names = _pipeline_option_names()
    return {name: value for name, value in options.items() if name in names}


@functools.lru_cache(maxsize=None)
def _metax_flagtree_pipeline_supported() -> bool:
    try:
        from triton.runtime.driver import driver

        if driver.active.get_current_target().backend != "maca":
            return False
    except Exception:
        return False
    return "pipeline_merge_loads" in _pipeline_option_names()


def metax_flagtree_pipeline() -> dict:
    """Launch keywords that put a kernel on the MetaX FlagTree pipeline.

    Empty on every other backend, and on a MetaX build without FlagTree #1811
    whose option class has no pipeline_merge_loads field, so a backend that
    would reject an unknown launch keyword keeps its own configuration.

    The pipeline is the shared assign-latencies -> schedule-loops -> pipeline
    sequence with the loop expanded through register prefetch, instead of
    MACA's own pipeline_maca. Pass it at the launch site: it is a compiler
    option, not a kernel argument.
    """
    return {"pipeline": "flagtree"} if _metax_flagtree_pipeline_supported() else {}
