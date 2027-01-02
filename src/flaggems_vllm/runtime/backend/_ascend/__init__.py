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

import logging
import os
from contextlib import contextmanager

from flaggems_vllm.runtime.backend.backend_utils import VendorDescriptor

logger = logging.getLogger(__name__)

ARCH_MAP = {"a5": "a5"}


def get_arch_key(torch_device_object, device=0):
    """Identify Ascend 950 (A5) without classifying older 910 devices as A5."""
    arch = os.environ.get("ARCH", "").lower()
    if arch in {"a5", "ascend_a5", "950", "ascend_950"}:
        return "a5"
    try:
        name = torch_device_object.get_device_name(device)
    except Exception:
        try:
            name = torch_device_object.get_device_properties(device).name
        except Exception:
            return None
    name = name.lower()
    return "a5" if "ascend950" in name or "ascend 950" in name else None


def get_triton_extra_name():
    try:
        import triton
        from packaging import version

        if version.parse(triton.__version__) < version.parse("3.2.0"):
            return "ascend"
        else:
            return "cann"
    except Exception:
        return "ascend"


def _supports_per_kernel_auto_blockify() -> bool:
    """Return whether running on Ascend with FlagTree >= 0.7.2 (includes #1660)."""
    try:
        from importlib.metadata import PackageNotFoundError, version

        import torch
        from packaging.version import Version

        if not hasattr(torch, "npu"):
            import torch_npu  # noqa: F401
        if not hasattr(torch, "npu"):
            return False
        return Version(version("flagtree")) >= Version("0.7.2")
    except (ImportError, PackageNotFoundError):
        return False
    except Exception as exc:
        logger.warning("Failed to check FlagTree auto-blockify support: %s", exc)
        return False


def is_ascend_910_triton_35() -> bool:
    """Return whether running on Ascend 910 (A2/A3) with Triton 3.5.x."""
    try:
        import acl
        import triton

        soc_name = acl.get_soc_name() or ""
        return triton.__version__.startswith("3.5.") and soc_name.startswith(
            ("Ascend910B", "Ascend910_93")
        )
    except Exception:
        return False


SUPPORTS_PER_KERNEL_AUTO_BLOCKIFY = _supports_per_kernel_auto_blockify()
DISABLE_AUTO_BLOCKIFY = (
    {"enable_auto_blockify": False} if SUPPORTS_PER_KERNEL_AUTO_BLOCKIFY else {}
)

_IS_ASCEND_910_TRITON_35 = is_ascend_910_triton_35()
try:
    import triton.language as _tl

    IS_ASCEND_910_TRITON_35 = _tl.constexpr(_IS_ASCEND_910_TRITON_35)
except Exception:
    IS_ASCEND_910_TRITON_35 = False

ENABLE_AUTO_BLOCKIFY_BY_DEFAULT = (
    SUPPORTS_PER_KERNEL_AUTO_BLOCKIFY and _IS_ASCEND_910_TRITON_35
)


def is_auto_blockify_env_enabled() -> bool:
    """Return whether TRITON_ALL_BLOCKS_PARALLEL is truthy at runtime."""
    return os.environ.get("TRITON_ALL_BLOCKS_PARALLEL", "0").lower() in (
        "1",
        "true",
        "yes",
    )


@contextmanager
def disable_all_blocks_parallel_env():
    """Temporarily unset TRITON_ALL_BLOCKS_PARALLEL when per-kernel opt-out is absent."""
    if DISABLE_AUTO_BLOCKIFY or not is_auto_blockify_env_enabled():
        yield
        return
    saved = os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
    try:
        yield
    finally:
        if saved is not None:
            os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = saved


vendor_info = VendorDescriptor(
    vendor_name="ascend",
    device_name="npu",
    device_query_cmd="npu-smi info",
    dispatch_key="PrivateUse1",
    triton_extra_name=get_triton_extra_name(),
    fp64_enabled=False,
)

CUSTOMIZED_UNUSED_OPS = ()

__all__ = ["*"]
