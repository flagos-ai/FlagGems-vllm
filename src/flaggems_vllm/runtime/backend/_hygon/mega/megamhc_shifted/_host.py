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

"""Bind already executed HCU kernels for warm Eager submissions only."""

import hashlib
import logging
import os
import sys
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import triton

logger = logging.getLogger(__name__)
ENABLED = os.environ.get("FLAGGEMS_MEGAMHC_SHIFTED_CPP", "1") == "1"

# The final, non-constexpr argument is a runtime int32 in all three ABIs.
_B = "*bf16"
_F = "*fp32"
_POST = (
    "X Residual Post Comb Pre Weight Updated Layer Scratch Fn partial_width",
    (_B, _B, _F, _F, _F, _B, _B, _B, _F, _F, "i32"),
)
_PROJECT = ("Updated Fn Partials n", (_B, _F, _F, "i32"))
_MIX = (
    "Scratch Scale Base Pre Post Comb Layer Weight n",
    (_F, _F, _F, _F, _F, _F, _B, _B, "i32"),
)


@lru_cache(maxsize=1)
def extension():
    """One host extension per build. No device code or row count in the source."""
    try:
        from torch.utils.cpp_extension import ROCM_HOME, load_inline

        sdk = Path(ROCM_HOME)
        source = Path(__file__).with_name("host.cpp").read_text(encoding="utf-8")
        suffix = hashlib.sha256(source.encode()).hexdigest()[:16]
        return load_inline(
            name=f"_fgv_hygon_megamhc_shifted_{suffix}",
            cpp_sources=source,
            with_cuda=False,
            no_implicit_headers=True,
            extra_include_paths=[str(sdk / "include")],
            extra_cflags=["-O3", "-D__HIP_PLATFORM_AMD__"],
            extra_ldflags=["-ltorch_hip", f"-L{sdk / 'lib'}", "-lamdhip64"],
        )
    except Exception as exc:
        logger.debug("MegaMHC Shifted host extension unavailable: %s", exc)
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


@lru_cache(maxsize=1)
def _fixed_global_scratch():
    # HCU 0.7 hardwires global_scratch to null in the C launcher.
    # Only profile_scratch_size is visible on its HIPLauncher.
    return version("flagtree").startswith("0.7.0+hcu")


def _abi(plan, signature):
    kernel, y, z, _, launcher, function, packed = plan
    md = kernel.metadata
    target = md.target
    if (
        type(launcher).__module__ != "triton.backends.hcu.driver"
        or type(launcher).__name__ != "HIPLauncher"
        or (target.backend, target.arch, target.warp_size) != ("hip", "gfx938", 64)
        or not function
        or md.num_ctas != 1
        or packed != (md.num_warps, 1, md.shared)
        or launcher.launch_cooperative_grid
        or launcher.profile_scratch_size
        or getattr(launcher, "global_scratch_size", 0)
        or (
            not hasattr(launcher, "global_scratch_size") and not _fixed_global_scratch()
        )
        or any(
            getattr(md, key, None)
            for key in (
                "global_scratch_size",
                "profile_scratch_size",
                "debug",
                "debug_enabled",
                "debug_launch_hidden_arg",
                "instrumentation_mode",
                "tensordesc_meta",
                "tle_node_buffer_bindings",
                "hcu_tle_raw",
                "kernel_init_hooks",
            )
        )
    ):
        return None

    names, types = signature
    params = list(kernel.src.signature.items())
    if params[: len(types)] != list(zip(names.split(), types)) or any(
        t != "constexpr" for _, t in params[len(types) :]
    ):
        return None
    # host.cpp checks the strongest supported contract for every pointer.
    for index, attrs in kernel.src.attrs.items():
        if len(index) != 1 or not 0 <= index[0] < len(types) - 1:
            return None
        for attr, value in attrs:
            if attr == "tt.divisibility" and value in (1, 2, 4, 8, 16):
                continue
            if attr != "tt.pointer_range" or value != 32:
                return None
    return kernel, y, z, md.num_warps * target.warp_size, md.shared


def bind(first, second, third, device, schedule):
    """Binding runs after LibEntry has submitted all kernels. Never replay here."""
    try:
        tiles, splits, _, gemm = schedule
        post = _abi(first, _POST)
        mix = _abi(third, _MIX)
        project = _abi(second, _PROJECT) if second is not None else None
        if post is None or mix is None or (second is not None and project is None):
            return None
        if (project is None) != (gemm is None) or post[1] != tiles:
            return None
        ext = extension()
        if ext is not None:
            return ext.Plan(post, project, mix, device, splits, gemm[0] if gemm else 0)
    except Exception as exc:
        logger.debug("Incompatible MegaMHC Shifted HIP launch: %s", exc)
    return None
