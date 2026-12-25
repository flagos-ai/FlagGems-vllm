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

"""Shared utilities for Ascend BSND FlashAttention implementations."""

from __future__ import annotations

import os
import re
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Optional

import torch

MIN_RAW_CANN_VERSION = (9, 1, 0)
SUPPORTED_HEAD_DIM = 128


def _parse_version(value: object) -> Optional[tuple[int, int, int]]:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", str(value))
    return tuple(map(int, match.groups())) if match else None


@lru_cache(maxsize=1)
def detect_cann_version() -> Optional[tuple[int, int, int]]:
    """Return installed CANN (major, minor, patch) tuple, or None if unknown."""
    try:
        from torch_npu.utils import get_cann_version

        version = _parse_version(get_cann_version(module="CANN"))
    except (
        ImportError,
        AttributeError,
        TypeError,
        RuntimeError,
        OSError,
        ValueError,
    ):
        version = None
    if version is not None:
        return version

    for key in ("ASCEND_CANN_PACKAGE_PATH", "ASCEND_HOME_PATH"):
        directory = os.getenv(key)
        if not directory:
            continue
        root = Path(directory)
        for info in (
            root / "ascend_toolkit_install.info",
            *sorted(root.glob("*/ascend_toolkit_install.info")),
        ):
            try:
                content = info.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            field = re.search(r"(?m)^version\s*=\s*(.*)$", content)
            version = _parse_version(field[1]) if field else None
            if version is not None:
                return version
        version = _parse_version(root.resolve().name)
        if version is not None:
            return version
    return None


def _has_ccec() -> bool:
    if shutil.which("ccec") is not None:
        return True
    for key in ("ASCEND_HOME_PATH", "ASCEND_CANN_PACKAGE_PATH"):
        base = os.getenv(key)
        if not base:
            continue
        root = Path(base)
        for candidate in (
            root / "compiler" / "ccec_compiler" / "bin" / "ccec",
            root / "aarch64-linux" / "ccec_compiler" / "bin" / "ccec",
            root / "x86_64-linux" / "ccec_compiler" / "bin" / "ccec",
        ):
            if candidate.is_file():
                return True
    return False


@lru_cache(maxsize=1)
def resolve_cann_template_include() -> Optional[str]:
    """Locate the AscendNPU-IR Template/include directory containing Utils.h."""
    candidates: list[Path] = []
    env_dir = os.getenv("TLE_CANN_TEMPLATE_INCLUDE")
    if env_dir:
        candidates.append(Path(env_dir))

    try:
        import triton

        triton_root = Path(triton.__file__).resolve().parent.parent.parent
        candidates.extend(
            [
                triton_root
                / "third_party"
                / "ascend"
                / "AscendNPU-IR"
                / "bishengir"
                / "lib"
                / "Template"
                / "include",
                triton_root
                / "third_party"
                / "ascend"
                / "FlagTree-AscendNPU-IR"
                / "bishengir"
                / "lib"
                / "Template"
                / "include",
            ]
        )
    except Exception:
        pass

    # Probe sibling FlagTree checkout next to FlagGems-vllm if present.
    here = Path(__file__).resolve()
    for ancestor in here.parents:
        flagtree = ancestor / "FlagTree"
        if flagtree.is_dir():
            candidates.extend(
                [
                    flagtree
                    / "third_party"
                    / "ascend"
                    / "AscendNPU-IR"
                    / "bishengir"
                    / "lib"
                    / "Template"
                    / "include",
                    flagtree
                    / "third_party"
                    / "ascend"
                    / "FlagTree-AscendNPU-IR"
                    / "bishengir"
                    / "lib"
                    / "Template"
                    / "include",
                ]
            )
            break

    for candidate in candidates:
        if (candidate / "Utils.h").is_file():
            resolved = str(candidate.resolve())
            os.environ.setdefault("TLE_CANN_TEMPLATE_INCLUDE", resolved)
            return resolved
    return None


@lru_cache(maxsize=1)
def supports_cann_raw() -> tuple[bool, str]:
    """Check whether custom CANN C++ TLE raw primitives can be JIT-compiled."""
    try:
        import triton.experimental.tle.language.raw  # noqa: F401
        from triton.experimental.tle.raw import dialect  # noqa: F401
    except Exception as exc:
        return False, f"triton.experimental.tle.raw is unavailable: {exc}"

    version = detect_cann_version()
    if version is not None and version < MIN_RAW_CANN_VERSION:
        return (
            False,
            f"CANN >= {MIN_RAW_CANN_VERSION} required for raw CANN kernels "
            f"(detected {version})",
        )

    if not _has_ccec():
        return False, "ccec compiler not found in PATH or ASCEND_HOME_PATH"

    include_dir = resolve_cann_template_include()
    if include_dir is None:
        return (
            False,
            "AscendNPU-IR Template/include/Utils.h not found; "
            "set TLE_CANN_TEMPLATE_INCLUDE",
        )

    return True, include_dir


def validate_bsnd_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    learnable_sink: Optional[torch.Tensor] = None,
) -> tuple[int, int, int, int, int, int]:
    """Validate BSND inputs and return (B, Sq, Skv, Hq, Hkv, D)."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise NotImplementedError(
            "flash_attention_bsnd requires 4D BSND tensors, "
            f"got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )

    b, sq, hq, d = q.shape
    bk, skv, hkv, dk = k.shape
    bv, sv, hv, dv = v.shape

    if bk != b or bv != b or sv != skv or hv != hkv:
        raise ValueError(
            f"Incompatible Q/K/V shapes: q={tuple(q.shape)}, "
            f"k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if d != SUPPORTED_HEAD_DIM or dk != SUPPORTED_HEAD_DIM or dv != SUPPORTED_HEAD_DIM:
        raise NotImplementedError(
            f"flash_attention_bsnd currently supports head_dim={SUPPORTED_HEAD_DIM}, "
            f"got q={d}, k={dk}, v={dv}"
        )
    if hkv <= 0 or hq <= 0 or (hq % hkv) != 0:
        raise ValueError(f"Hq ({hq}) must be a positive multiple of Hkv ({hkv})")
    if sq <= 0 or skv <= 0 or b <= 0:
        raise NotImplementedError(
            f"Empty batch/sequence not supported: B={b}, Sq={sq}, Skv={skv}"
        )

    if q.dtype not in (torch.bfloat16, torch.float16):
        raise NotImplementedError(
            f"flash_attention_bsnd supports bfloat16/float16, got {q.dtype}"
        )
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(
            f"Q/K/V dtypes must match: q={q.dtype}, k={k.dtype}, v={v.dtype}"
        )
    if q.device != k.device or q.device != v.device:
        raise ValueError("Q/K/V tensors must reside on the same device")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise NotImplementedError(
            "Q/K/V tensors must have contiguous last dimension (stride(-1) == 1)"
        )

    if learnable_sink is not None:
        if learnable_sink.ndim != 1 or learnable_sink.shape[0] != hq:
            raise ValueError(
                f"learnable_sink must have shape ({hq},), "
                f"got {tuple(learnable_sink.shape)}"
            )
        if learnable_sink.device != q.device:
            raise ValueError("learnable_sink must reside on the same device as Q")

    return b, sq, skv, hq, hkv, d
