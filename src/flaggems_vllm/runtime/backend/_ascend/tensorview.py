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

"""Private availability gate and Unified Buffer budget for Ascend TensorView.

Availability is decided in two stages, because neither stage alone is enough.

``HAS_TENSORVIEW`` is the static question: does this FlagTree expose the
TensorView surface these kernels actually use? Name probing is not sufficient
there -- a FlagTree that predates a keyword still passes ``hasattr`` and then
fails when the kernel is traced, as a plain ``TypeError`` rather than a Triton
compile error. So the probe checks the keyword names too, and when it comes up
short no TV kernel is defined at all and every op stays on its generic path.

``tensorview_call`` is the dynamic question: can this FlagTree plus CANN
actually lower the views? That one can only be answered by compiling once, so
the first failure is memoized and the process degrades to generic.
"""

import inspect
import logging
import os

from flaggems_vllm.runtime import device

logger = logging.getLogger(__name__)

# Keyword arguments the Ascend TV kernels in this package pass. A FlagTree
# missing any of them cannot trace those kernels, so TV must stay off rather
# than fail at launch. Keep in sync with the ops under _ascend/ops/.
_REQUIRED_TLE = {
    "make_partition_view": ("shape", "strides", "tile"),
    "make_gather_scatter_view": (
        "shape",
        "strides",
        "tile",
        "sparse_dim",
        "bounds_check",
    ),
    "make_strided_view": ("shape", "strides", "tile", "traversal_strides"),
    "tile_load": ("index", "dst_space"),
    "tile_store": ("value", "index", "src_space"),
}

_DISABLE_VALUES = {"0", "off", "false", "no", "disable", "disabled"}


def _env_disabled():
    """Let an environment opt out of TV without editing the ops.

    Useful for a test host whose FlagTree does carry the API but is not the
    build these kernels were tuned against, and for A/B timing of the two
    paths.
    """
    value = os.environ.get("FLAGGEMS_ASCEND_TENSORVIEW")
    return value is not None and value.strip().lower() in _DISABLE_VALUES


def _missing_keywords(fn, required):
    """Which of `required` this build's `fn` does not accept.

    Returns () when the signature cannot be read: an unverifiable signature is
    left to the compile-time stage rather than treated as missing.
    """
    target = getattr(fn, "fn", fn)  # tl builtins wrap the real function
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return ()
    if any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        return ()
    return tuple(name for name in required if name not in parameters)


def _probe_tensorview():
    """Return (tle module, reason it is unusable). Exactly one is None."""
    if device.vendor_name != "ascend":
        return None, "vendor is %s, not ascend" % device.vendor_name
    if _env_disabled():
        return None, "disabled by FLAGGEMS_ASCEND_TENSORVIEW"
    try:
        import triton.experimental.tle as module
        import triton.experimental.tle.language  # noqa: F401
        from triton.experimental.tle import tile_load, tile_store  # noqa: F401
        from triton.experimental.tle.language.dsa.ascend import UB  # noqa: F401
    # Not just ImportError: a present TLE can fail to load for other reasons
    # (flaggems_vllm.utils.triton_version_utils documents FlagTree's flagcx
    # wrapper raising OSError on a mismatched CUDA runtime). This probe decides
    # whether a fast path is reachable, so any failure has to mean "no" instead
    # of breaking `import flaggems_vllm`.
    except Exception as exc:  # noqa: BLE001
        return None, "triton.experimental.tle is unusable (%r)" % (exc,)

    missing = []
    for name, required in _REQUIRED_TLE.items():
        # FlagTree lazily resolves backend extensions and can raise instead
        # of returning the default for an unavailable primitive.
        try:
            entry = getattr(module, name, None)
        except RuntimeError as exc:
            return None, f"cannot resolve {name} ({exc})"
        if entry is None:
            missing.append(name)
            continue
        absent = _missing_keywords(entry, required)
        if absent:
            missing.append("%s(%s)" % (name, ", ".join(absent)))
    if missing:
        return None, "this FlagTree lacks: %s" % ", ".join(missing)
    return module, None


tle, _unavailable_reason = _probe_tensorview()
HAS_TENSORVIEW = tle is not None

if not HAS_TENSORVIEW and device.vendor_name == "ascend":
    logger.info(
        "GEMS_ASCEND TensorView fast paths are off: %s. Using generic kernels.",
        _unavailable_reason,
    )

_UNKNOWN, _GOOD, _BAD = 0, 1, 2
_state = _UNKNOWN

# Re-raise instead of degrading, so a broken TV kernel fails loudly rather than
# being measured as its own fallback.
_STRICT = os.environ.get("FLAGGEMS_ASCEND_TENSORVIEW_STRICT", "").strip().lower() in {
    "1",
    "on",
    "true",
    "yes",
}


def tensorview_available():
    return HAS_TENSORVIEW and _state != _BAD


def _is_compile_error(exc):
    return any(
        getattr(cls, "__module__", "").startswith("triton.")
        and cls.__name__ in ("MLIRCompilationError", "CompilationError")
        for cls in type(exc).__mro__
    )


def _raised_inside_triton(exc):
    """Did this exception come out of Triton itself rather than our own code?

    A FlagTree that is close to but not the expected build rejects a kernel
    while tracing it, and not every such rejection is a CompilationError: a
    renamed keyword surfaces as TypeError, a moved attribute as AttributeError.
    Those mean "this toolchain cannot build our kernel", which is the same
    outcome as a compile error. The test is where the deepest frame lives, so a
    failure in the op's own host code still propagates.
    """
    if not isinstance(exc, (TypeError, AttributeError, KeyError, NotImplementedError)):
        return False
    frame = exc.__traceback__
    deepest = None
    while frame is not None:
        deepest = frame.tb_frame
        frame = frame.tb_next
    if deepest is None:
        return False
    module_name = deepest.f_globals.get("__name__", "")
    return module_name.startswith("triton.") or module_name == "triton"


def tensorview_call(op_name, fast_fn, generic_fn, *args, **kwargs):
    """Memoize a toolchain incompatibility, never hide runtime/semantic errors."""
    global _state
    if not tensorview_available():
        return generic_fn(*args, **kwargs)
    try:
        result = fast_fn(*args, **kwargs)
    except Exception as exc:
        compile_error = _is_compile_error(exc)
        if not compile_error and not _raised_inside_triton(exc):
            raise
        if _STRICT:
            raise
        _state = _BAD
        logger.warning(
            "GEMS_ASCEND %s TensorView %s against this FlagTree/CANN (%r); "
            "using the generic path for the rest of this process. Set "
            "FLAGGEMS_ASCEND_TENSORVIEW_STRICT=1 to raise instead.",
            op_name,
            "failed to compile" if compile_error else "was rejected by Triton",
            exc,
            exc_info=not compile_error,
        )
        return generic_fn(*args, **kwargs)
    _state = _GOOD
    return result


# DAV_2201 UB is 192 KiB. Keep half for compiler intermediates/buffering.
UB_BYTES = 192 * 1024
MIN_TILE_ROWS = 2


def next_pow2(n):
    """Host-side next_power_of_2.

    `triton.next_power_of_2` and `triton.cdiv` are ConstexprFunction objects, so
    a host-side call goes through Triton's constexpr machinery: measured at 3.0
    and 3.4 us each on FlagTree 3.5.1, against 0.2 us here. A host dispatch that
    makes a few of these calls pays more for them than for the launch, which is
    what put the TensorView unpack path 0.017 ms per call behind the generic one
    before this. Use this and `-(-a // b)` in host code; inside a kernel the
    Triton versions are the right ones.
    """
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def tile_rows_for_ub(row_bytes, live_tiles, max_rows):
    budget = (UB_BYTES // 2) // (max(row_bytes, 1) * max(live_tiles, 1))
    if budget < 1:
        return 1
    return max(1, min(max_rows, 1 << (budget.bit_length() - 1)))


def tile_fits_ub(row_bytes, live_tiles):
    return (UB_BYTES // 2) // (max(row_bytes, 1) * max(live_tiles, 1)) >= MIN_TILE_ROWS
