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

"""Worker-local access to the optional FlagGems-vllm HCU extension."""

import os
import sys
from functools import lru_cache

import triton

ENABLED = os.environ.get("FLAGGEMS_MEGAMHC_SHIFTED_CPP", "1") == "1"


@lru_cache(maxsize=1)
def extension():
    try:
        from flaggems_vllm import _cpp_ops
    except (ImportError, OSError):
        return None
    if getattr(_cpp_ops, "backend", None) == "HCU" and hasattr(
        _cpp_ops, "_MegaMHCShifted"
    ):
        return _cpp_ops
    return None


def hooks_clear(entries):
    """An instrumentation hook can be installed after a cache hit."""
    knobs = triton.knobs
    if getattr(knobs.runtime, "debug", True) or getattr(
        knobs.compilation, "instrumentation_mode", True
    ):
        return False
    prism = sys.modules.get("flagtree._flagprism")
    if prism is not None and getattr(prism, "_components", None):
        return False
    return not (
        getattr(entries[0].jit_function, "pre_run_hooks", True)
        or getattr(entries[1].jit_function, "pre_run_hooks", True)
        or getattr(entries[2].jit_function, "pre_run_hooks", True)
    )
