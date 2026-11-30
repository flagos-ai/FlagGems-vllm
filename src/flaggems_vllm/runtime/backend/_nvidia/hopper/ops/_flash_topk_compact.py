# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

"""Load the optional workspace-free SM90 score selector."""

import os
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def load_compact_selector():
    from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available, load

    if CUDA_HOME is None or not is_ninja_available():
        return None
    nvcc = Path(CUDA_HOME) / "bin" / "nvcc"
    if not nvcc.is_file() or not os.access(nvcc, os.X_OK):
        return None
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up the FlashTopK selector before CUDA Graph capture")

    here = Path(__file__).parent
    return load(
        name="flaggems_vllm_flash_topk_sm90",
        sources=[
            str(here / "flash_topk_compact_sm90.cpp"),
            str(here / "flash_topk_compact_sm90.cu"),
        ],
        extra_cflags=["-O2"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90,code=sm_90"],
    )
