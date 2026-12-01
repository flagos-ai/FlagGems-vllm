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


@functools.lru_cache(maxsize=None)
def has_tle_range_reorder(major: int = 0, minor: int = 0, patch: int = 0) -> bool:
    """Whether ``tle.range(..., reorder=True | k)`` will be honored by the compiler.

    Asks FlagTree (``tle.is_range_reorder_supported``) rather than inferring it
    from the version or the signature of ``tle.range``: the keyword exists in
    builds that do not contain the reorder-loop-loads step, and a FlagTree that
    predates ``reorder=k`` has the keyword but reads ``reorder=1`` as ``True``,
    which drops the bound on the prefetched registers that callers rely on.
    Both read as unsupported, and so does a ``FLAGTREE_REORDER_LOOP_LOADS=0``
    run. ``tle.range`` must also be in the TLE whitelist of the backend the
    kernel routes to (``tle.is_tle_supported``), otherwise compiling it raises.
    Upstream Triton has neither function and reads as unsupported too.
    """
    if not _triton_version_at_least(major, minor, patch):
        return False
    try:
        import triton.experimental.tle as tle_api
    except Exception:
        return False

    reorder_supported = getattr(tle_api, "is_range_reorder_supported", None)
    tle_supported = getattr(tle_api, "is_tle_supported", None)
    if not callable(reorder_supported) or not callable(tle_supported):
        return False
    try:
        return bool(reorder_supported()) and bool(tle_supported("range"))
    except Exception:
        return False


def tle_range_reorder_language(major: int = 3, minor: int = 6, patch: int = 0):
    """``triton.experimental.tle.language`` if ``tle.range`` honors ``reorder``, else None.

    A kernel binds the result to a module-level ``tle`` and uses ``tle.range``
    only on the branch that a ``tl.constexpr`` flag (set from ``tle is not None``)
    selects, so upstream Triton compiles the plain loop.
    """
    if not has_tle_range_reorder(major, minor, patch):
        return None
    try:
        import triton.experimental.tle.language as tle
    except Exception:
        return None
    return tle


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
