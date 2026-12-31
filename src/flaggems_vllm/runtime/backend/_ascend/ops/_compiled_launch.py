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

"""Shared gates and helpers for Ascend CompiledKernel fast-launch paths.

The fast path binds to private FlagTree launcher internals, so it is enabled
only for the tested Triton version and feature set. Other installations fall
back to the normal Triton launch on every call.
"""

from __future__ import annotations

import inspect
from functools import lru_cache

import torch
import triton

# Bind only the tested FlagTree launcher ABI.
USE_BOUND_LAUNCH = False
TensorGuards = None
knobs = None
NPULauncher = None
GET_RAW_STREAM_NO_WAIT = None
GET_DEVICE = None
backend_utils = None

if triton.__version__ == "3.5.1":
    try:
        from torch._C._dynamo.guards import TensorGuards as _TensorGuards
        from torch_npu._C import _npu_getCurrentRawStreamNoWait as _get_raw_stream
        from torch_npu._C import _npu_getDevice as _get_device
        from triton import knobs as _knobs
        from triton.backends.ascend import utils as _backend_utils
        from triton.backends.ascend.driver import NPULauncher as _NPULauncher
    except (ImportError, AttributeError):
        pass
    else:
        try:
            has_alignment_option = (
                "do_not_specialize_on_alignment"
                in inspect.signature(triton.jit).parameters
            )
        except (TypeError, ValueError):
            has_alignment_option = False
        if (
            has_alignment_option
            and hasattr(_knobs, "HookChain")
            and hasattr(torch._C, "_len_torch_dispatch_stack")
            and hasattr(torch._C, "_is_torch_function_mode_enabled")
        ):
            USE_BOUND_LAUNCH = True
            TensorGuards = _TensorGuards
            knobs = _knobs
            NPULauncher = _NPULauncher
            GET_RAW_STREAM_NO_WAIT = _get_raw_stream
            GET_DEVICE = _get_device
            backend_utils = _backend_utils


@lru_cache(maxsize=128)
def address_type(shape):
    # The Ascend launcher accepts a device address. Its profiler reads size()
    # to describe the argument even when profiling starts after compilation.
    class Pointer(int):
        __slots__ = ()

        def size(self):
            return shape

    return Pointer


def hooks_idle() -> bool:
    """Return whether Triton launch hooks are absent or empty HookChains."""
    if not USE_BOUND_LAUNCH:
        return False
    runtime = knobs.runtime
    enter, leave = runtime.launch_enter_hook, runtime.launch_exit_hook
    hook_type = knobs.HookChain
    return (
        type(enter) is hook_type
        and not enter.calls
        and type(leave) is hook_type
        and not leave.calls
    )


def mark_profiler_registered(registered) -> None:
    """Publish the vendor launcher's profiler registration result."""
    backend_utils.TRITON_PROFILER_REGISTERED = registered == 1
