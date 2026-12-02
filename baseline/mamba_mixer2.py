# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Frozen Mamba2 workloads and the installed vLLM native performance entry.

Correctness and performance both use the installed vLLM entry unchanged.
The native adapter supports vLLM 0.24.0 and vLLM 0.32.0 align/checkpoint and
ReplaySSM protocols. Workload geometry retains its recorded upstream source;
obsolete cache-mode "all" workloads are excluded.
Production kernels never import this module.
"""

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import subprocess
import sys
import tempfile
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import torch
import triton

OP_NAME = "mamba_mixer2"
DTYPES = [torch.float32, torch.bfloat16, torch.float16]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None
MUTATED_INPUTS = ("projected_states", "output", "conv_state", "ssm_state")
_NATIVE_032_APC_REASON = (
    "vLLM 0.32.0 removed the 0.24.0 cache_mode='all' protocol; "
    "use cache_mode='align' with checkpoint metadata"
)


@dataclass(frozen=True)
class PerfCase:
    name: str
    source: str
    dtype: torch.dtype
    nd: int
    lengths: tuple
    parameters: dict
    core: bool = False
    unsupported_reason: str = ""


@dataclass
class CheckpointMetadata:
    """Fixture fields consumed by both kernels; constructing inputs needs no vLLM."""

    checkpoint_offsets: torch.Tensor
    state_indices: torch.Tensor
    offsets: list = None
    request_rows: torch.Tensor = None
    block_cols: torch.Tensor = None


# Frozen vLLM 0.24.0 workload parameters and upstream test axes.
# Keep case IDs and parameters aligned with the corresponding H100 baseline.
_WORKLOAD_CONFIG = {
    "schema_version": 1,
    "vllm_version": "0.24.0",
    "source_commit": "ee0da84ab9e04ac7610e28580af62c365e898389",
    "source_files": {
        "test_mamba_ssm.py": "23f530c430af46071cf8e8afdd1c44bcc95bc8e20ea6cc32342566b694a3133d",
        "test_mamba_ssm_ssd.py": "51be7adabbdc0cdc3374bfbb5fab29cac031beef3489f03169d647ce9fc1ac9e",
        "test_causal_conv1d.py": "b989f128406a65fb76aa13efcb2a89108eb3319b5411734da1a2cdefeafa89a6",
    },
    "cases": [
        {
            "name": "ssu_b3_h32_p64_n16_g1_float32",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.float32,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 16,
                "groups": 1,
                "state_dtype": torch.float32,
                "state_pool_size": 30,
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h32_p64_n16_g4_float32",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.float32,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 16,
                "groups": 4,
                "state_dtype": torch.float32,
                "state_pool_size": 30,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h32_p64_n64_g1_float32",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.float32,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 64,
                "groups": 1,
                "state_dtype": torch.float32,
                "state_pool_size": 30,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h32_p64_n64_g4_float32",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.float32,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 64,
                "groups": 4,
                "state_dtype": torch.float32,
                "state_pool_size": 30,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h64_p64_n16_g1_float32",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.float32,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 16,
                "groups": 1,
                "state_dtype": torch.float32,
                "state_pool_size": 30,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h64_p64_n16_g4_float32",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.float32,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 16,
                "groups": 4,
                "state_dtype": torch.float32,
                "state_pool_size": 30,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h64_p64_n64_g1_float32",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.float32,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 64,
                "groups": 1,
                "state_dtype": torch.float32,
                "state_pool_size": 30,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h64_p64_n64_g4_float32",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.float32,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 64,
                "groups": 4,
                "state_dtype": torch.float32,
                "state_pool_size": 30,
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h32_p64_n16_g1_bfloat16",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.bfloat16,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 16,
                "groups": 1,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 30,
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h32_p64_n16_g4_bfloat16",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.bfloat16,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 16,
                "groups": 4,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 30,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h32_p64_n64_g1_bfloat16",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.bfloat16,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 64,
                "groups": 1,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 30,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h32_p64_n64_g4_bfloat16",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.bfloat16,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 64,
                "groups": 4,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 30,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h64_p64_n16_g1_bfloat16",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.bfloat16,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 16,
                "groups": 1,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 30,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h64_p64_n16_g4_bfloat16",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.bfloat16,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 16,
                "groups": 4,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 30,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h64_p64_n64_g1_bfloat16",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.bfloat16,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 64,
                "groups": 1,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 30,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssu_b3_h64_p64_n64_g4_bfloat16",
            "source": (
                "tests/kernels/mamba/test_mamba_ssm.py::"
                "test_selective_state_update_with_heads_with_batch_indices"
            ),
            "dtype": torch.bfloat16,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 64,
                "groups": 4,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 30,
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p5_t112_c16_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 16,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p5_t128_c32_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p8_t112_c16_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 4,
                "head_dim": 8,
                "state_size": 8,
                "groups": 4,
                "chunk_size": 16,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p8_t128_c32_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 4,
                "head_dim": 8,
                "state_size": 8,
                "groups": 4,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p32_t112_c16_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 16,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p32_t128_c32_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p128_t112_c16_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 4,
                "head_dim": 128,
                "state_size": 128,
                "groups": 4,
                "chunk_size": 16,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p128_t128_c32_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 4,
                "head_dim": 128,
                "state_size": 128,
                "groups": 4,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p5_t112_c16_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 16,
                "head_dim": 5,
                "state_size": 5,
                "groups": 16,
                "chunk_size": 16,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p5_t128_c32_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 16,
                "head_dim": 5,
                "state_size": 5,
                "groups": 16,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p8_t112_c16_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 16,
                "head_dim": 8,
                "state_size": 8,
                "groups": 16,
                "chunk_size": 16,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p8_t128_c32_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 16,
                "head_dim": 8,
                "state_size": 8,
                "groups": 16,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p32_t112_c16_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 16,
                "head_dim": 32,
                "state_size": 32,
                "groups": 16,
                "chunk_size": 16,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p32_t128_c32_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 16,
                "head_dim": 32,
                "state_size": 32,
                "groups": 16,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p128_t112_c16_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 16,
                "head_dim": 128,
                "state_size": 128,
                "groups": 16,
                "chunk_size": 16,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p128_t128_c32_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 16,
                "head_dim": 128,
                "state_size": 128,
                "groups": 16,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p5_t112_c16_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 32,
                "head_dim": 5,
                "state_size": 5,
                "groups": 32,
                "chunk_size": 16,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p5_t128_c32_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 32,
                "head_dim": 5,
                "state_size": 5,
                "groups": 32,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p8_t112_c16_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 32,
                "head_dim": 8,
                "state_size": 8,
                "groups": 32,
                "chunk_size": 16,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p8_t128_c32_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 32,
                "head_dim": 8,
                "state_size": 8,
                "groups": 32,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p32_t112_c16_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 32,
                "head_dim": 32,
                "state_size": 32,
                "groups": 32,
                "chunk_size": 16,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p32_t128_c32_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 32,
                "head_dim": 32,
                "state_size": 32,
                "groups": 32,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p128_t112_c16_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 32,
                "head_dim": 128,
                "state_size": 128,
                "groups": 32,
                "chunk_size": 16,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p128_t128_c32_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 32,
                "head_dim": 128,
                "state_size": 128,
                "groups": 32,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p5_t112_c16_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 16,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p5_t128_c32_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 32,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p8_t112_c16_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 4,
                "head_dim": 8,
                "state_size": 8,
                "groups": 4,
                "chunk_size": 16,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p8_t128_c32_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 4,
                "head_dim": 8,
                "state_size": 8,
                "groups": 4,
                "chunk_size": 32,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p32_t112_c16_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 16,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p32_t128_c32_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 32,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p128_t112_c16_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 4,
                "head_dim": 128,
                "state_size": 128,
                "groups": 4,
                "chunk_size": 16,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h4_p128_t128_c32_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 4,
                "head_dim": 128,
                "state_size": 128,
                "groups": 4,
                "chunk_size": 32,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p5_t112_c16_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 16,
                "head_dim": 5,
                "state_size": 5,
                "groups": 16,
                "chunk_size": 16,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p5_t128_c32_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 16,
                "head_dim": 5,
                "state_size": 5,
                "groups": 16,
                "chunk_size": 32,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p8_t112_c16_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 16,
                "head_dim": 8,
                "state_size": 8,
                "groups": 16,
                "chunk_size": 16,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p8_t128_c32_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 16,
                "head_dim": 8,
                "state_size": 8,
                "groups": 16,
                "chunk_size": 32,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p32_t112_c16_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 16,
                "head_dim": 32,
                "state_size": 32,
                "groups": 16,
                "chunk_size": 16,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p32_t128_c32_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 16,
                "head_dim": 32,
                "state_size": 32,
                "groups": 16,
                "chunk_size": 32,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p128_t112_c16_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 16,
                "head_dim": 128,
                "state_size": 128,
                "groups": 16,
                "chunk_size": 16,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h16_p128_t128_c32_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 16,
                "head_dim": 128,
                "state_size": 128,
                "groups": 16,
                "chunk_size": 32,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p5_t112_c16_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 32,
                "head_dim": 5,
                "state_size": 5,
                "groups": 32,
                "chunk_size": 16,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p5_t128_c32_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 32,
                "head_dim": 5,
                "state_size": 5,
                "groups": 32,
                "chunk_size": 32,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p8_t112_c16_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 32,
                "head_dim": 8,
                "state_size": 8,
                "groups": 32,
                "chunk_size": 16,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p8_t128_c32_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 32,
                "head_dim": 8,
                "state_size": 8,
                "groups": 32,
                "chunk_size": 32,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p32_t112_c16_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 32,
                "head_dim": 32,
                "state_size": 32,
                "groups": 32,
                "chunk_size": 16,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p32_t128_c32_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 32,
                "head_dim": 32,
                "state_size": 32,
                "groups": 32,
                "chunk_size": 32,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p128_t112_c16_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [112],
            "parameters": {
                "heads": 32,
                "head_dim": 128,
                "state_size": 128,
                "groups": 32,
                "chunk_size": 16,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_single_h32_p128_t128_c32_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [128],
            "parameters": {
                "heads": 32,
                "head_dim": 128,
                "state_size": 128,
                "groups": 32,
                "chunk_size": 32,
                "state_dtype": torch.bfloat16,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p5_full64_t64x32_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p5_full64_t64x32_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p5_full64_t8x8_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [8, 8],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p5_full64_t8x8_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [8, 8],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p5_full64_t4x4_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [4, 4],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p5_full64_t4x4_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [4, 4],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p5_full64_t64x32x16x8x8_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32, 16, 8, 8],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 6,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p5_full64_t5_c256_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [5],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p5_full64_t1_c256_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [1],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p5_full64_t5x30_c256_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [5, 30],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p5_full64_t1x2_c256_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [1, 2],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p5_full768_t138x225_c128_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [138, 225],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 128,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p5_full768_t138x225_c128_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [138, 225],
            "parameters": {
                "heads": 4,
                "head_dim": 5,
                "state_size": 5,
                "groups": 4,
                "chunk_size": 128,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p16_full64_t64x32_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32],
            "parameters": {
                "heads": 4,
                "head_dim": 16,
                "state_size": 16,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p16_full64_t64x32_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32],
            "parameters": {
                "heads": 4,
                "head_dim": 16,
                "state_size": 16,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p16_full64_t8x8_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [8, 8],
            "parameters": {
                "heads": 4,
                "head_dim": 16,
                "state_size": 16,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p16_full64_t8x8_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [8, 8],
            "parameters": {
                "heads": 4,
                "head_dim": 16,
                "state_size": 16,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p16_full64_t4x4_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [4, 4],
            "parameters": {
                "heads": 4,
                "head_dim": 16,
                "state_size": 16,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p16_full64_t4x4_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [4, 4],
            "parameters": {
                "heads": 4,
                "head_dim": 16,
                "state_size": 16,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p16_full64_t64x32x16x8x8_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32, 16, 8, 8],
            "parameters": {
                "heads": 4,
                "head_dim": 16,
                "state_size": 16,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 6,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p16_full64_t5_c256_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [5],
            "parameters": {
                "heads": 4,
                "head_dim": 16,
                "state_size": 16,
                "groups": 4,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p16_full64_t1_c256_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [1],
            "parameters": {
                "heads": 4,
                "head_dim": 16,
                "state_size": 16,
                "groups": 4,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p16_full64_t5x30_c256_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [5, 30],
            "parameters": {
                "heads": 4,
                "head_dim": 16,
                "state_size": 16,
                "groups": 4,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p16_full64_t1x2_c256_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [1, 2],
            "parameters": {
                "heads": 4,
                "head_dim": 16,
                "state_size": 16,
                "groups": 4,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p16_full768_t138x225_c128_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [138, 225],
            "parameters": {
                "heads": 4,
                "head_dim": 16,
                "state_size": 16,
                "groups": 4,
                "chunk_size": 128,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p16_full768_t138x225_c128_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [138, 225],
            "parameters": {
                "heads": 4,
                "head_dim": 16,
                "state_size": 16,
                "groups": 4,
                "chunk_size": 128,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p32_full64_t64x32_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p32_full64_t64x32_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p32_full64_t8x8_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [8, 8],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p32_full64_t8x8_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [8, 8],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p32_full64_t4x4_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [4, 4],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p32_full64_t4x4_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [4, 4],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p32_full64_t64x32x16x8x8_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32, 16, 8, 8],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 6,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p32_full64_t5_c256_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [5],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p32_full64_t1_c256_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [1],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p32_full64_t5x30_c256_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [5, 30],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p32_full64_t1x2_c256_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [1, 2],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p32_full768_t138x225_c128_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [138, 225],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 128,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h4_p32_full768_t138x225_c128_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [138, 225],
            "parameters": {
                "heads": 4,
                "head_dim": 32,
                "state_size": 32,
                "groups": 4,
                "chunk_size": 128,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p5_full64_t64x32_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32],
            "parameters": {
                "heads": 8,
                "head_dim": 5,
                "state_size": 5,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p5_full64_t64x32_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32],
            "parameters": {
                "heads": 8,
                "head_dim": 5,
                "state_size": 5,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p5_full64_t8x8_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [8, 8],
            "parameters": {
                "heads": 8,
                "head_dim": 5,
                "state_size": 5,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p5_full64_t8x8_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [8, 8],
            "parameters": {
                "heads": 8,
                "head_dim": 5,
                "state_size": 5,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p5_full64_t4x4_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [4, 4],
            "parameters": {
                "heads": 8,
                "head_dim": 5,
                "state_size": 5,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p5_full64_t4x4_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [4, 4],
            "parameters": {
                "heads": 8,
                "head_dim": 5,
                "state_size": 5,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p5_full64_t64x32x16x8x8_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32, 16, 8, 8],
            "parameters": {
                "heads": 8,
                "head_dim": 5,
                "state_size": 5,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 6,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p5_full64_t5_c256_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [5],
            "parameters": {
                "heads": 8,
                "head_dim": 5,
                "state_size": 5,
                "groups": 8,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p5_full64_t1_c256_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [1],
            "parameters": {
                "heads": 8,
                "head_dim": 5,
                "state_size": 5,
                "groups": 8,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p5_full64_t5x30_c256_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [5, 30],
            "parameters": {
                "heads": 8,
                "head_dim": 5,
                "state_size": 5,
                "groups": 8,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p5_full64_t1x2_c256_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [1, 2],
            "parameters": {
                "heads": 8,
                "head_dim": 5,
                "state_size": 5,
                "groups": 8,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p5_full768_t138x225_c128_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [138, 225],
            "parameters": {
                "heads": 8,
                "head_dim": 5,
                "state_size": 5,
                "groups": 8,
                "chunk_size": 128,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p5_full768_t138x225_c128_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [138, 225],
            "parameters": {
                "heads": 8,
                "head_dim": 5,
                "state_size": 5,
                "groups": 8,
                "chunk_size": 128,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p16_full64_t64x32_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32],
            "parameters": {
                "heads": 8,
                "head_dim": 16,
                "state_size": 16,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p16_full64_t64x32_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32],
            "parameters": {
                "heads": 8,
                "head_dim": 16,
                "state_size": 16,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p16_full64_t8x8_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [8, 8],
            "parameters": {
                "heads": 8,
                "head_dim": 16,
                "state_size": 16,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p16_full64_t8x8_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [8, 8],
            "parameters": {
                "heads": 8,
                "head_dim": 16,
                "state_size": 16,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p16_full64_t4x4_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [4, 4],
            "parameters": {
                "heads": 8,
                "head_dim": 16,
                "state_size": 16,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p16_full64_t4x4_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [4, 4],
            "parameters": {
                "heads": 8,
                "head_dim": 16,
                "state_size": 16,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p16_full64_t64x32x16x8x8_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32, 16, 8, 8],
            "parameters": {
                "heads": 8,
                "head_dim": 16,
                "state_size": 16,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 6,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p16_full64_t5_c256_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [5],
            "parameters": {
                "heads": 8,
                "head_dim": 16,
                "state_size": 16,
                "groups": 8,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p16_full64_t1_c256_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [1],
            "parameters": {
                "heads": 8,
                "head_dim": 16,
                "state_size": 16,
                "groups": 8,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p16_full64_t5x30_c256_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [5, 30],
            "parameters": {
                "heads": 8,
                "head_dim": 16,
                "state_size": 16,
                "groups": 8,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p16_full64_t1x2_c256_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [1, 2],
            "parameters": {
                "heads": 8,
                "head_dim": 16,
                "state_size": 16,
                "groups": 8,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p16_full768_t138x225_c128_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [138, 225],
            "parameters": {
                "heads": 8,
                "head_dim": 16,
                "state_size": 16,
                "groups": 8,
                "chunk_size": 128,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p16_full768_t138x225_c128_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [138, 225],
            "parameters": {
                "heads": 8,
                "head_dim": 16,
                "state_size": 16,
                "groups": 8,
                "chunk_size": 128,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p32_full64_t64x32_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32],
            "parameters": {
                "heads": 8,
                "head_dim": 32,
                "state_size": 32,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p32_full64_t64x32_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32],
            "parameters": {
                "heads": 8,
                "head_dim": 32,
                "state_size": 32,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p32_full64_t8x8_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [8, 8],
            "parameters": {
                "heads": 8,
                "head_dim": 32,
                "state_size": 32,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p32_full64_t8x8_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [8, 8],
            "parameters": {
                "heads": 8,
                "head_dim": 32,
                "state_size": 32,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p32_full64_t4x4_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [4, 4],
            "parameters": {
                "heads": 8,
                "head_dim": 32,
                "state_size": 32,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p32_full64_t4x4_c8_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [4, 4],
            "parameters": {
                "heads": 8,
                "head_dim": 32,
                "state_size": 32,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p32_full64_t64x32x16x8x8_c8_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [64, 32, 16, 8, 8],
            "parameters": {
                "heads": 8,
                "head_dim": 32,
                "state_size": 32,
                "groups": 8,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 6,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p32_full64_t5_c256_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [5],
            "parameters": {
                "heads": 8,
                "head_dim": 32,
                "state_size": 32,
                "groups": 8,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p32_full64_t1_c256_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [1],
            "parameters": {
                "heads": 8,
                "head_dim": 32,
                "state_size": 32,
                "groups": 8,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 2,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p32_full64_t5x30_c256_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [5, 30],
            "parameters": {
                "heads": 8,
                "head_dim": 32,
                "state_size": 32,
                "groups": 8,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p32_full64_t1x2_c256_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [1, 2],
            "parameters": {
                "heads": 8,
                "head_dim": 32,
                "state_size": 32,
                "groups": 8,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p32_full768_t138x225_c128_init0_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [138, 225],
            "parameters": {
                "heads": 8,
                "head_dim": 32,
                "state_size": 32,
                "groups": 8,
                "chunk_size": 128,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_cont_h8_p32_full768_t138x225_c128_init1_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [138, 225],
            "parameters": {
                "heads": 8,
                "head_dim": 32,
                "state_size": 32,
                "groups": 8,
                "chunk_size": 128,
                "state_dtype": torch.float32,
                "initial": True,
                "state_pool_size": 3,
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_chunked_h16_p64_t16x20_c8_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch_prefill_chunking",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [16, 20],
            "parameters": {
                "heads": 16,
                "head_dim": 64,
                "state_size": 64,
                "groups": 16,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_chunked_h16_p64_t270x88x212x203_c8_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch_prefill_chunking",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [270, 88, 212, 203],
            "parameters": {
                "heads": 16,
                "head_dim": 64,
                "state_size": 64,
                "groups": 16,
                "chunk_size": 8,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 5,
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_chunked_h16_p64_t16x20_c256_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch_prefill_chunking",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [16, 20],
            "parameters": {
                "heads": 16,
                "head_dim": 64,
                "state_size": 64,
                "groups": 16,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 3,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "ssd_chunked_h16_p64_t270x88x212x203_c256_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch_prefill_chunking",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [270, 88, 212, 203],
            "parameters": {
                "heads": 16,
                "head_dim": 64,
                "state_size": 64,
                "groups": 16,
                "chunk_size": 256,
                "state_dtype": torch.float32,
                "initial": False,
                "state_pool_size": 5,
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h32_p64_n16_k2_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.float32,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 16,
                "groups": 1,
                "state_dtype": torch.float32,
                "state_pool_size": 50,
                "num_spec": 1,
                "paged_cache": True,
                "decode_lengths": [2, 1, 1, 2],
                "accepted_tokens": [1, 2, 1, 1],
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h32_p64_n16_k4_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.float32,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 16,
                "groups": 1,
                "state_dtype": torch.float32,
                "state_pool_size": 50,
                "num_spec": 3,
                "paged_cache": True,
                "decode_lengths": [4, 1, 3, 4],
                "accepted_tokens": [1, 4, 3, 1],
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h32_p64_n64_k2_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.float32,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 64,
                "groups": 1,
                "state_dtype": torch.float32,
                "state_pool_size": 50,
                "num_spec": 1,
                "paged_cache": True,
                "decode_lengths": [2, 1, 1, 2],
                "accepted_tokens": [1, 2, 1, 1],
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h32_p64_n64_k4_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.float32,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 64,
                "groups": 1,
                "state_dtype": torch.float32,
                "state_pool_size": 50,
                "num_spec": 3,
                "paged_cache": True,
                "decode_lengths": [4, 1, 3, 4],
                "accepted_tokens": [1, 4, 3, 1],
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h64_p64_n16_k2_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.float32,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 16,
                "groups": 1,
                "state_dtype": torch.float32,
                "state_pool_size": 50,
                "num_spec": 1,
                "paged_cache": True,
                "decode_lengths": [2, 1, 1, 2],
                "accepted_tokens": [1, 2, 1, 1],
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h64_p64_n16_k4_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.float32,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 16,
                "groups": 1,
                "state_dtype": torch.float32,
                "state_pool_size": 50,
                "num_spec": 3,
                "paged_cache": True,
                "decode_lengths": [4, 1, 3, 4],
                "accepted_tokens": [1, 4, 3, 1],
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h64_p64_n64_k2_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.float32,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 64,
                "groups": 1,
                "state_dtype": torch.float32,
                "state_pool_size": 50,
                "num_spec": 1,
                "paged_cache": True,
                "decode_lengths": [2, 1, 1, 2],
                "accepted_tokens": [1, 2, 1, 1],
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h64_p64_n64_k4_float32",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.float32,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 64,
                "groups": 1,
                "state_dtype": torch.float32,
                "state_pool_size": 50,
                "num_spec": 3,
                "paged_cache": True,
                "decode_lengths": [4, 1, 3, 4],
                "accepted_tokens": [1, 4, 3, 1],
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h32_p64_n16_k2_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.bfloat16,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 16,
                "groups": 1,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 50,
                "num_spec": 1,
                "paged_cache": True,
                "decode_lengths": [2, 1, 1, 2],
                "accepted_tokens": [1, 2, 1, 1],
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h32_p64_n16_k4_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.bfloat16,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 16,
                "groups": 1,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 50,
                "num_spec": 3,
                "paged_cache": True,
                "decode_lengths": [4, 1, 3, 4],
                "accepted_tokens": [1, 4, 3, 1],
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h32_p64_n64_k2_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.bfloat16,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 64,
                "groups": 1,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 50,
                "num_spec": 1,
                "paged_cache": True,
                "decode_lengths": [2, 1, 1, 2],
                "accepted_tokens": [1, 2, 1, 1],
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h32_p64_n64_k4_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.bfloat16,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 32,
                "head_dim": 64,
                "state_size": 64,
                "groups": 1,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 50,
                "num_spec": 3,
                "paged_cache": True,
                "decode_lengths": [4, 1, 3, 4],
                "accepted_tokens": [1, 4, 3, 1],
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h64_p64_n16_k2_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.bfloat16,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 16,
                "groups": 1,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 50,
                "num_spec": 1,
                "paged_cache": True,
                "decode_lengths": [2, 1, 1, 2],
                "accepted_tokens": [1, 2, 1, 1],
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h64_p64_n16_k4_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.bfloat16,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 16,
                "groups": 1,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 50,
                "num_spec": 3,
                "paged_cache": True,
                "decode_lengths": [4, 1, 3, 4],
                "accepted_tokens": [1, 4, 3, 1],
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h64_p64_n64_k2_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.bfloat16,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 64,
                "groups": 1,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 50,
                "num_spec": 1,
                "paged_cache": True,
                "decode_lengths": [2, 1, 1, 2],
                "accepted_tokens": [1, 2, 1, 1],
            },
            "core": False,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "spec_b4_h64_p64_n64_k4_bfloat16",
            "source": "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
            "dtype": torch.bfloat16,
            "nd": 4,
            "lengths": [],
            "parameters": {
                "heads": 64,
                "head_dim": 64,
                "state_size": 64,
                "groups": 1,
                "state_dtype": torch.bfloat16,
                "state_pool_size": 50,
                "num_spec": 3,
                "paged_cache": True,
                "decode_lengths": [4, 1, 3, 4],
                "accepted_tokens": [1, 4, 3, 1],
            },
            "core": True,
            "unsupported_reason": "",
            "category": "upstream",
        },
        {
            "name": "large_decode_p512_bfloat16",
            "source": "supplemental parameter sweep of vLLM "
            "MambaMixer2.conv_ssm_forward",
            "dtype": torch.bfloat16,
            "nd": 8,
            "lengths": [],
            "parameters": {
                "heads": 4,
                "groups": 2,
                "head_dim": 512,
                "state_size": 32,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "paged_cache": True,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "supplemental",
        },
        {
            "name": "large_decode_n512_bfloat16",
            "source": "supplemental parameter sweep of vLLM "
            "MambaMixer2.conv_ssm_forward",
            "dtype": torch.bfloat16,
            "nd": 8,
            "lengths": [],
            "parameters": {
                "heads": 4,
                "groups": 2,
                "head_dim": 32,
                "state_size": 512,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "paged_cache": True,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "supplemental",
        },
        {
            "name": "large_decode_p1024_n1024_bfloat16",
            "source": "supplemental parameter sweep of vLLM "
            "MambaMixer2.conv_ssm_forward",
            "dtype": torch.bfloat16,
            "nd": 2,
            "lengths": [],
            "parameters": {
                "heads": 4,
                "groups": 2,
                "head_dim": 1024,
                "state_size": 1024,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "paged_cache": True,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "supplemental",
        },
        {
            "name": "large_spec_n1024_bfloat16",
            "source": "supplemental parameter sweep of vLLM "
            "MambaMixer2.conv_ssm_forward",
            "dtype": torch.bfloat16,
            "nd": 3,
            "lengths": [],
            "parameters": {
                "heads": 4,
                "groups": 2,
                "head_dim": 32,
                "state_size": 1024,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "paged_cache": True,
                "num_spec": 7,
                "decode_lengths": [8, 1, 4],
                "accepted_tokens": [1, 8, 4],
            },
            "core": False,
            "unsupported_reason": "",
            "category": "supplemental",
        },
        {
            "name": "large_prefill_p512_bfloat16",
            "source": "supplemental parameter sweep of vLLM "
            "MambaMixer2.conv_ssm_forward",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [65, 33],
            "parameters": {
                "heads": 4,
                "groups": 2,
                "head_dim": 512,
                "state_size": 32,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "paged_cache": True,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "supplemental",
        },
        {
            "name": "large_prefill_n512_float32",
            "source": "supplemental parameter sweep of vLLM "
            "MambaMixer2.conv_ssm_forward",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [65, 33],
            "parameters": {
                "heads": 4,
                "groups": 2,
                "head_dim": 32,
                "state_size": 512,
                "chunk_size": 32,
                "state_dtype": torch.float32,
                "paged_cache": True,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "supplemental",
        },
        {
            "name": "large_prefill_c512_bfloat16",
            "source": "supplemental parameter sweep of vLLM "
            "MambaMixer2.conv_ssm_forward",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [1027],
            "parameters": {
                "heads": 4,
                "groups": 2,
                "head_dim": 64,
                "state_size": 64,
                "chunk_size": 512,
                "state_dtype": torch.float32,
                "paged_cache": True,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "supplemental",
        },
        {
            "name": "large_prefill_c1024_bfloat16",
            "source": "supplemental parameter sweep of vLLM "
            "MambaMixer2.conv_ssm_forward",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [2051],
            "parameters": {
                "heads": 4,
                "groups": 2,
                "head_dim": 64,
                "state_size": 64,
                "chunk_size": 1024,
                "state_dtype": torch.float32,
                "paged_cache": True,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "supplemental",
        },
        {
            "name": "large_prefill_c2048_bfloat16",
            "source": "supplemental parameter sweep of vLLM "
            "MambaMixer2.conv_ssm_forward",
            "dtype": torch.bfloat16,
            "nd": 0,
            "lengths": [4099],
            "parameters": {
                "heads": 4,
                "groups": 2,
                "head_dim": 64,
                "state_size": 64,
                "chunk_size": 2048,
                "state_dtype": torch.float32,
                "paged_cache": True,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "supplemental",
        },
        {
            "name": "large_prefill_n513_c512_float32",
            "source": "supplemental parameter sweep of vLLM "
            "MambaMixer2.conv_ssm_forward",
            "dtype": torch.float32,
            "nd": 0,
            "lengths": [515],
            "parameters": {
                "heads": 4,
                "groups": 2,
                "head_dim": 32,
                "state_size": 513,
                "chunk_size": 512,
                "state_dtype": torch.float32,
                "paged_cache": True,
            },
            "core": False,
            "unsupported_reason": "",
            "category": "supplemental",
        },
    ],
    "test_parameters": {
        "test_mamba_ssm.py::test_selective_state_update_with_heads_with_batch_indices": [
            {
                "itype": [torch.float32, torch.bfloat16],
                "has_z": [False, True],
                "tie_hdim": [False, True],
                "ngroups": [1, 4],
                "dstate": [16, 64],
                "dim": [2048, 4096],
            },
            {"batch_size": 3, "headdim": 64},
            "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_with_heads_with_batch_indices",
        ],
        "test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted": [
            {
                "itype": [torch.float32, torch.bfloat16],
                "has_z": [False, True],
                "dstate": [16, 64],
                "dim": [2048, 4096],
                "max_seq_len": [2, 4],
            },
            {"batch_size": 4, "total_state_slots": 50, "slot_offset": 15},
            "tests/kernels/mamba/test_mamba_ssm.py::test_selective_state_update_varlen_with_num_accepted",
        ],
        "test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example": [
            {
                "itype": [torch.float32, torch.bfloat16],
                "n_heads": [4, 16, 32],
                "d_head": [5, 8, 32, 128],
                "seq_len_chunk_size": [[112, 16], [128, 32]],
            },
            {"batch_size": 1},
            "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_single_example",
        ],
        "test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch": [
            {
                "itype": [torch.float32],
                "n_heads": [4, 8],
                "d_head": [5, 16, 32],
                "seq_len_chunk_size_cases": [
                    [64, 8, 2, [[64, 32], [64, 32]]],
                    [64, 8, 2, [[8, 8], [8, 8], [8, 8]]],
                    [64, 8, 2, [[4, 4], [4, 4], [4, 4], [4, 4]]],
                    [64, 8, 5, [[64, 32, 16, 8, 8]]],
                    [64, 256, 1, [[5], [1], [1], [1]]],
                    [64, 256, 2, [[5, 30], [1, 2], [1, 2], [1, 2]]],
                    [768, 128, 2, [[138, 225], [138, 225]]],
                ],
            },
            {"states": None},
            "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch",
        ],
        "test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch_prefill_chunking": [
            {"chunk_size": [8, 256], "seqlens": [[16, 20], [270, 88, 212, 203]]},
            {"n_heads": 16, "d_head": 64, "itype": torch.float32},
            "tests/kernels/mamba/test_mamba_ssm_ssd.py::test_mamba_chunk_scan_cont_batch_prefill_chunking",
        ],
        "test_causal_conv1d.py::test_causal_conv1d_update": [
            {
                "itype": [torch.bfloat16],
                "silu_activation": [False, True],
                "has_bias": [False, True],
                "seqlen": [1],
                "width": [4],
                "dim": [2048, 2064, 4096],
            },
            {"batch": 2},
            "tests/kernels/mamba/test_causal_conv1d.py::test_causal_conv1d_update",
        ],
        "test_causal_conv1d.py::test_causal_conv1d_update_with_batch_gather": [
            {
                "itype": [torch.float32, torch.bfloat16],
                "silu_activation": [False, True],
                "has_bias": [False, True],
                "seqlen": [1, 3],
                "width": [3, 4],
                "dim": [2064, 4096],
                "with_padding": [True, False],
                "batch_size": [3],
            },
            {},
            "tests/kernels/mamba/test_causal_conv1d.py::test_causal_conv1d_update_with_batch_gather",
        ],
        "test_causal_conv1d.py::test_causal_conv1d_varlen": [
            {
                "itype": [torch.bfloat16],
                "silu_activation": [True],
                "has_bias": [True],
                "width": [4],
                "seqlen": [8, 249, 4096],
                "dim": [64, 4096],
                "with_padding": [True, False],
                "batch": [4, 10],
            },
            {},
            "tests/kernels/mamba/test_causal_conv1d.py::test_causal_conv1d_varlen",
        ],
    },
}


@lru_cache(None)
def _fixture():
    return _WORKLOAD_CONFIG


def _test_parameters(filename, function):
    """Frozen upstream test axes; no external tests directory is needed."""
    return _fixture()["test_parameters"][filename + "::" + function]


def _cases(category):
    return tuple(
        PerfCase(
            **{
                **{k: v for k, v in row.items() if k != "category"},
                "lengths": tuple(row["lengths"]),
            }
        )
        for row in _fixture()["cases"]
        if row["category"] == category
    )


@lru_cache(None)
def perf_cases():
    return _cases("upstream")


def large_parameter_cases():
    return _cases("supplemental")


def benchmark_cases(level, shape_file=None):
    """Select existing benchmark cases, including the configured core ordering."""
    cases = (*perf_cases(), *large_parameter_cases())
    default_file = Path(__file__).resolve().parents[1] / "benchmark/core_shapes.yaml"
    shape_file = Path(shape_file).resolve() if shape_file else default_file
    if level != "core" and shape_file == default_file:
        return cases

    import yaml

    try:
        with shape_file.open() as stream:
            names = [shape[0] for shape in yaml.safe_load(stream)[OP_NAME]["shapes"]]
    except FileNotFoundError as exc:
        raise ValueError(f"Mamba2 shape file not found: {shape_file}") from exc
    by_name = {case.name: case for case in cases}
    unknown = set(names) - by_name.keys()
    if unknown:
        raise ValueError(f"Unknown Mamba2 testcase IDs: {sorted(unknown)}")
    return tuple(by_name[name] for name in names)


@lru_cache(None)
def modern_cases():
    """Shared vLLM 0.32 bindings for accuracy, performance and NV collection."""
    return (
        PerfCase(
            name="mamba032_align_checkpoint",
            source="vLLM 0.32 Mamba2 checkpoint protocol",
            dtype=torch.bfloat16,
            nd=2,
            lengths=(1025, 257),
            parameters=dict(
                heads=16,
                head_dim=64,
                state_size=128,
                groups=4,
                chunk_size=256,
                cache_mode="align",
                checkpoint_offsets=[513, 0],
            ),
            core=True,
        ),
        PerfCase(
            name="mamba032_replay_0",
            source="vLLM 0.32 Triton ReplaySSM protocol",
            dtype=torch.bfloat16,
            nd=16,
            lengths=(),
            parameters=dict(
                heads=16,
                head_dim=64,
                state_size=128,
                groups=4,
                replay_window=16,
                replay_position=0,
            ),
            core=True,
        ),
    )


@lru_cache(None)
def _collection_cases():
    return {
        case.name: case
        for case in (*perf_cases(), *large_parameter_cases(), *modern_cases())
    }


def grid():
    """Serializable case bindings, shared with the benchmark's workload matrix."""
    return [{"case": name} for name in _collection_cases()]


def key_shape(binding):
    """Use the full case ID: tensor dimensions alone omit cache/chunk semantics."""
    return binding["case"]


def unsupported_reason(binding, dtype, *, require_native=True):
    case = _collection_cases()[binding["case"]]
    if dtype != case.dtype:
        return f"case uses {case.dtype}, not {dtype}"
    if require_native and case in modern_cases():
        try:
            installed_version = importlib.metadata.version("vllm")
        except importlib.metadata.PackageNotFoundError:
            installed_version = None
        if installed_version != "0.32.0":
            return "vLLM 0.32 state protocols required"
    if case.parameters.get("cache_mode") == "all":
        try:
            installed_version = importlib.metadata.version("vllm")
        except importlib.metadata.PackageNotFoundError:
            installed_version = None
        if installed_version == "0.32.0":
            return _NATIVE_032_APC_REASON
    return case.unsupported_reason or None


def build_inputs(binding, dtype, device):
    case = _collection_cases()[binding["case"]]
    reason = unsupported_reason(binding, dtype)
    if reason:
        raise ValueError(reason)
    data = build(case.nd, case.lengths, dtype=dtype, device=device, **case.parameters)
    op = native()
    if op is None:
        raise RuntimeError(NATIVE_UNAVAILABLE_REASON or "vLLM native unavailable")
    # snapshot_inputs/restore_inputs include nested ReplaySSM buffers. The
    # prepared closure owns the same tensors and needs no per-call allocation.
    return (), dict(data, _prepared_call=op.prepare(data))


def snapshot_inputs(args, kwargs):
    """Collector hook: preserve every recurrent buffer outside timed calls."""
    return snapshot(kwargs)


def restore_inputs(args, kwargs, saved):
    """Collector hook: restore the tensors owned by the prepared native call."""
    restore(kwargs, saved)


def config(binding, dtype):
    """Describe actual tensors without allocating GPU storage or generating data."""
    case = _collection_cases()[binding["case"]]
    data = build(case.nd, case.lengths, dtype=dtype, device="meta", **case.parameters)

    def describe(value):
        if isinstance(value, torch.Tensor):
            return dict(
                shape=list(value.shape),
                dtype=str(value.dtype),
                stride=list(value.stride()),
            )
        if isinstance(value, dict):
            return {
                str(key): describe(item)
                for key, item in value.items()
                if not isinstance(key, str) or not key.startswith("_")
            }
        if isinstance(value, (tuple, list)):
            return [describe(item) for item in value]
        if hasattr(value, "__dict__"):
            return describe(vars(value))
        return {"scalar": str(value) if isinstance(value, torch.dtype) else value}

    inputs = {
        name: describe(value) for name, value in data.items() if name != "metadata"
    }
    inputs.update(
        {
            "metadata." + name: describe(value)
            for name, value in vars(data["metadata"]).items()
            if not name.startswith("_")
        }
    )
    return dict(
        inputs=inputs,
        outputs={
            name: describe(data[name]) for name in ("output", "conv_state", "ssm_state")
        },
        dims=dict(
            case=case.name,
            num_decodes=case.nd,
            sequence_lengths=list(case.lengths),
            shape_source=case.source,
        ),
    )


def provenance():
    """Record installed API and frozen-shape provenance without git/checkouts."""
    spec = importlib.util.find_spec("vllm")
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return dict(
        source=str(Path(spec.origin).parent) if spec and spec.origin else None,
        vllm_version=version,
        shape_source_vllm_version=_fixture()["vllm_version"],
        shape_source_commit=_fixture()["source_commit"],
        shape_source_sha256=hashlib.sha256(
            repr(_WORKLOAD_CONFIG).encode("utf-8")
        ).hexdigest(),
        fixture_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        candidate_sha256=hashlib.sha256(
            (
                Path(__file__).resolve().parents[1]
                / "src/flaggems_vllm/ops/mamba_mixer2.py"
            ).read_bytes()
        ).hexdigest(),
        baseline="installed vLLM mamba_mixer2 entry; original dispatch and kernels",
    )


class Metadata(SimpleNamespace):
    """Fixture carrier with the fields read by native Mamba2AttentionMetadata."""


def native():
    """Resolve the installed NV API; never fall back to extracted source bodies."""
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = _load_native()
    except (ImportError, FileNotFoundError, RuntimeError, AttributeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        logging.getLogger(__name__).warning("Mamba2 native unavailable: %s", exc)
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return op


@lru_cache(None)
def _load_native():
    mod = importlib.import_module("vllm.model_executor.layers.mamba.mamba_mixer2")
    installed_version = importlib.metadata.version("vllm")
    if installed_version not in ("0.24.0", "0.32.0"):
        raise RuntimeError(
            "Mamba2 native adapter supports vLLM 0.24.0 and 0.32.0; "
            f"found {installed_version}"
        )
    modern_api = installed_version == "0.32.0"
    from dataclasses import fields

    from vllm.config import CacheConfig
    from vllm.config.mamba import MambaConfig
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.model_executor.layers.mamba.ops import ssu_dispatch
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MambaSpec

    def prepare(data):
        if modern_api and data.get("cache_mode", "none") == "all":
            raise NotImplementedError(_NATIVE_032_APC_REASON)
        state = data["ssm_state"]
        _, h, p, n = state.shape
        dim = data["conv_weight"].shape[0]
        groups = (dim - h * p) // (2 * n)
        conv = data["conv_state"]
        replay = data.get("replay")
        if replay is not None and not modern_api:
            raise NotImplementedError("ReplaySSM fixtures require vLLM 0.32.0")
        rounding = data.get("rounding") or replay or {}
        mamba_config = MambaConfig(
            backend=rounding.get("backend", replay["backend"] if replay else "triton"),
            enable_stochastic_rounding=rounding.get(
                "enable_stochastic_rounding", False
            ),
            stochastic_rounding_philox_rounds=rounding.get(
                "stochastic_rounding_philox_rounds", 0
            ),
        )
        block = data.get("mamba_block_size") or 256
        spec = MambaSpec(
            block_size=block,
            shapes=(tuple(conv.shape[1:]), tuple(state.shape[1:]))
            + (
                tuple(
                    tuple(replay[name].shape[1:])
                    for name in ("x_cache", "dt_cache", "B_cache")
                )
                if replay
                else ()
            ),
            dtypes=(conv.dtype, state.dtype)
            + (
                tuple(replay[name].dtype for name in ("x_cache", "dt_cache", "B_cache"))
                if replay
                else ()
            ),
            mamba_cache_mode=data.get("cache_mode", "none"),
            num_speculative_blocks=data.get("num_spec", 0),
        )
        ssu_dispatch.initialize_mamba_ssu_backend(
            mamba_config,
            KVCacheConfig(
                num_blocks=state.shape[0],
                kv_cache_tensors=[],
                kv_cache_groups=[
                    KVCacheGroupSpec(layer_names=["fixture"], kv_cache_spec=spec)
                ],
            ),
            **({"use_replayssm": True} if replay else {}),
        )
        # Populate the real layer's conv+SSM fields without initializing unrelated
        # projections, model weights, distributed groups, or an inference engine.
        layer = mod.MambaMixer2.__new__(mod.MambaMixer2)
        torch.nn.Module.__init__(layer)
        attrs = dict(
            prefix="fixture",
            tped_intermediate_size=h * p,
            tped_conv_size=dim,
            tped_dt_size=h,
            num_heads=h,
            head_dim=p,
            ssm_state_size=n,
            n_groups=groups,
            tp_size=1,
            num_spec=data.get("num_spec", 0),
            kv_cache=(
                conv if is_conv_state_dim_first() else conv.transpose(-1, -2),
                state,
            ),
            conv_weights=data["conv_weight"],
            conv_kernel_size=data["conv_weight"].shape[1],
            conv1d=SimpleNamespace(bias=data["conv_bias"]),
            A=data["A"],
            D=data["D"],
            dt_bias=data["dt_bias"],
            activation=data["activation"],
            is_blackwell=mod.current_platform.is_device_capability(100),
            cache_config=CacheConfig(
                mamba_block_size=block, mamba_cache_mode=data.get("cache_mode", "none")
            ),
            _decode_state_offsets=torch.arange(
                data.get("num_spec", 0) + 1, device=state.device, dtype=torch.int32
            )[None, :],
            split_hidden_states_B_C_fn=lambda value: torch.split(
                value, [h * p, groups * n, groups * n], -1
            ),
        )
        for name, value in attrs.items():
            setattr(layer, name, value)
        if modern_api:
            layer.use_replayssm = replay is not None
            layer.replayssm_buffer_len = replay["window"] if replay else None
            layer.mamba_config = mamba_config
            if replay:
                layer.kv_cache += tuple(
                    replay[name] for name in ("x_cache", "dt_cache", "B_cache")
                )
                for attr, key in (
                    ("_replayssm_ring_start", "ring_start"),
                    ("_replayssm_prev_num_accepted", "prev_num_accepted"),
                    ("_replayssm_prev_query_len", "prev_query_len"),
                ):
                    setattr(layer, attr, replay.get(key))
                layer._commits_replayssm_trackers = replay.get("commits_trackers", True)
                layer._updates_replayssm_trackers = replay.get("updates_trackers", True)
        source = dict(vars(data["metadata"]))
        if replay and replay["backend"] == "flashinfer" and not data.get("num_spec", 0):
            # vLLM 0.32 supplies cu_seqlens without max_seqlen in this branch.
            # Fixed one-token rows have an equivalent dense FlashInfer layout.
            if source["num_decode_tokens"] != source["num_decodes"]:
                raise NotImplementedError(
                    "native FlashInfer standard decode requires fixed one-token rows"
                )
            source["query_start_loc_d"] = None
        source.setdefault("num_reqs", source["num_decodes"] + source["num_prefills"])
        # seq_lens is unused by these cache-mode "none" calls. Keep the
        # legacy placeholder for 0.24.0; populate scheduled lengths for 0.32.0.
        if modern_api:
            source.setdefault(
                "seq_lens",
                torch.cat(
                    [
                        data["metadata"].query_start_loc_d.diff(),
                        source["query_start_loc_p"].diff(),
                    ]
                ),
            )
        else:
            source.setdefault("seq_lens", None)
        # vLLM's public metadata uses a 2D decode block table, even for K=1.
        decode_indices = source.get("state_indices_tensor_d")
        if decode_indices is not None and decode_indices.ndim == 1:
            source["state_indices_tensor_d"] = decode_indices[:, None]
        metadata = mod.Mamba2AttentionMetadata(
            **{
                field.name: source[field.name]
                for field in fields(mod.Mamba2AttentionMetadata)
                if field.name in source
            }
        )
        metadata.num_reqs = metadata.num_decodes + metadata.num_prefills
        context = ForwardContext(
            no_compile_layers={"fixture": layer},
            attn_metadata={"fixture": metadata},
            slot_mapping={},
        )

        def call():
            with override_forward_context(context):
                mod.mamba_mixer2(data["projected_states"], data["output"], "fixture")

        call.context = context
        call.layer = layer
        return call

    def run(data=None, _prepared_call=None, **kwargs):
        if _prepared_call is not None:
            return _prepared_call()
        return prepare(kwargs if data is None else data)()

    run.prepare = prepare
    run.conv_update = mod.causal_conv1d_update
    run.native_api = mod.__name__ + ".mamba_mixer2"
    return run


def build(
    nd=1,
    lengths=(),
    *,
    heads=4,
    head_dim=32,
    state_size=32,
    groups=2,
    dtype=torch.float32,
    device="cuda",
    state_dtype=torch.float32,
    conv_dtype=None,
    chunk_size=32,
    width=4,
    initial=True,
    strided=False,
    conv_layout="DS",
    activation="silu",
    bias=True,
    padding=0,
    seed=17,
    state_pool_size=None,
    num_spec=0,
    decode_lengths=None,
    accepted_tokens=None,
    cache_mode="none",
    mamba_block_size=None,
    computed_tokens=None,
    paged_cache=False,
    checkpoint_offsets=None,
    replay_window=None,
    replay_backend="triton",
    replay_position=0,
    rounding=None,
):
    torch.manual_seed(seed)
    h, p, n, g = heads, head_dim, state_size, groups
    dim = h * p + 2 * g * n
    lengths = list(lengths)
    decode_lengths = [1] * nd if decode_lengths is None else list(decode_lengths)
    if len(decode_lengths) != nd or any(
        n < 0 or n > num_spec + 1 for n in decode_lengths
    ):
        raise ValueError("invalid per-request decode lengths")
    total_decode = sum(decode_lengths)
    total = total_decode + sum(lengths)
    apc = cache_mode == "all"
    block = mamba_block_size or max(8, chunk_size * 2)
    if computed_tokens is None:
        computed_tokens = [block - 1] * nd + [
            block + chunk_size // 2 if initial else 0
        ] * len(lengths)
    computed_tokens = list(computed_tokens)
    if len(computed_tokens) != nd + len(lengths):
        raise ValueError("one computed-token count per request is required")
    request_lengths = decode_lengths + lengths
    last_computed = [max(0, triton.cdiv(n, block) - 1) for n in computed_tokens]
    first_scheduled = [triton.cdiv(n + 1, block) - 1 for n in computed_tokens]
    last_scheduled = [
        max(0, triton.cdiv(n + length, block) - 1)
        for n, length in zip(computed_tokens, request_lengths)
    ]
    columns = max(last_scheduled + [0]) + num_spec + 3 if apc else num_spec + 1
    required = (nd + len(lengths)) * columns if apc else nd * columns + len(lengths)
    pool = (
        required + 4 + (len(lengths) if checkpoint_offsets is not None else 0)
        if state_pool_size is None
        else state_pool_size
    )
    if pool < required + 1:
        raise ValueError(
            "state pool needs one positive slot per request and null slot 0"
        )
    features = h * p + dim + h
    projected = torch.randn(
        (total + padding, features + (7 if strided else 0)), device=device, dtype=dtype
    )[:, :features]
    conv_dtype = dtype if conv_dtype is None else conv_dtype
    conv = torch.randn(
        (pool, dim, width - 1 + num_spec), device=device, dtype=conv_dtype
    )
    if conv_layout == "SD":
        conv = conv.transpose(-1, -2).contiguous().transpose(-1, -2)
    allocation = torch.randperm(pool - 1, device=device, dtype=torch.int32) + 1
    slots = allocation[:required]
    if apc:
        table = slots.view(nd + len(lengths), columns)
        decode_columns = max(last_scheduled[:nd] + [0]) + num_spec + 1
        decode_slots, prefill_slots = table[:nd, :decode_columns], table[nd:]
    else:
        decode_slots = slots[: nd * columns].view(nd, columns)
        prefill_slots = slots[nd * columns :]
    cu = [0]
    chunks, seq, last = [0], [], []
    batch_ptr, offsets = [], []
    for req, length in enumerate(lengths):
        start = 0
        offset = computed_tokens[nd + req] % chunk_size if apc else 0
        while start < length:
            take = min(chunk_size - offset, length - start)
            if (
                checkpoint_offsets is not None
                and start < checkpoint_offsets[req] < start + take
            ):
                take = checkpoint_offsets[req] - start
            chunks.append(cu[-1] + start + take)
            seq.append(req)
            start += take
            offset = 0
        last.append(len(seq) - 1)
        cu.append(cu[-1] + length)
        for token_block in range(triton.cdiv(length, 8)):
            batch_ptr.append(req)
            offsets.append(token_block)
    tensor = lambda values: torch.tensor(values, device=device, dtype=torch.int32)
    index_tensor = lambda values: torch.tensor(values, device=device, dtype=torch.int64)
    bp, off = tensor(batch_ptr), tensor(offsets)
    mask = torch.full((len(lengths),), initial, device=device, dtype=torch.bool)
    meta = Metadata(
        num_decodes=nd,
        num_prefills=len(lengths),
        num_decode_tokens=total_decode,
        num_prefill_tokens=sum(lengths),
        num_accepted_tokens=(
            tensor(
                accepted_tokens
                if accepted_tokens is not None
                else [1 + i % (num_spec + 1) for i in range(nd)]
            )
            if num_spec and nd
            else None
        ),
        query_start_loc_d=tensor([0, *list(accumulate(decode_lengths))]),
        query_start_loc_p=tensor(cu),
        state_indices_tensor_d=decode_slots,
        state_indices_tensor_p=prefill_slots,
        block_idx_last_computed_token=index_tensor(last_computed) if apc else None,
        block_idx_last_scheduled_token=index_tensor(last_scheduled) if apc else None,
        block_idx_last_scheduled_token_prev_step=(
            index_tensor(last_computed) if apc else None
        ),
        block_idx_first_scheduled_token_p=(
            index_tensor(first_scheduled[nd:]) if apc else None
        ),
        num_computed_tokens_p=tensor(computed_tokens[nd:]) if apc else None,
        has_initial_states_p=mask,
        prep_initial_states=initial,
        chunk_size=chunk_size,
        cu_chunk_seqlen_p=tensor(chunks),
        seq_idx_p=tensor(seq),
        last_chunk_indices_p=tensor(last),
        batch_ptr=bp,
        token_chunk_offset_ptr=off,
        nums_dict={
            8: dict(
                tot=len(batch_ptr),
                mlist=bp,
                mlist_len=len(batch_ptr),
                offsetlist=off,
                batch_ptr=bp,
                token_chunk_offset_ptr=off,
            )
        },
    )
    data = dict(
        projected_states=projected,
        output=torch.full((total + padding, h * p), 123.0, device=device, dtype=dtype),
        conv_weight=torch.randn((dim, width), device=device, dtype=dtype) * 0.2,
        conv_bias=torch.randn(dim, device=device, dtype=dtype) * 0.1 if bias else None,
        A=-torch.rand(h, device=device) - 0.1,
        D=torch.randn(h, device=device) * 0.1,
        dt_bias=torch.full((h,), -3.0, device=device),
        conv_state=conv,
        ssm_state=torch.randn((pool, h, p, n), device=device, dtype=state_dtype) * 0.1,
        metadata=meta,
        activation=activation,
        cache_mode=cache_mode,
        num_spec=num_spec,
        mamba_block_size=block if apc else mamba_block_size,
    )
    if rounding is not None:
        data["rounding"] = rounding
        if rounding.get("backend") == "flashinfer" and replay_window is None:
            # Ordinary FlashInfer SSU requires D/dt_bias to match dt. Real
            # model parameters use the model dtype; this fixture creates them
            # in FP32 by default for the legacy Triton reference matrix.
            data["D"] = data["D"].to(dtype)
            data["dt_bias"] = data["dt_bias"].to(dtype)
    if checkpoint_offsets is not None:
        if cache_mode != "align" or len(checkpoint_offsets) != len(lengths):
            raise ValueError(
                "checkpoint offsets require one entry per align-mode prefill"
            )
        if allocation.numel() < required + len(lengths):
            raise ValueError("state pool has no room for checkpoint slots")
        meta.checkpoint_meta = CheckpointMetadata(
            checkpoint_offsets=tensor(checkpoint_offsets),
            state_indices=allocation[required : required + len(lengths)],
            offsets=list(checkpoint_offsets),
        )
        meta.checkpoint_chunk_idx = tensor(
            [
                chunks.index(cu[req] + value) - 1 if value > 0 else 0
                for req, value in enumerate(checkpoint_offsets)
            ]
        )
    if replay_window is not None:
        if not 0 <= replay_position < replay_window:
            raise ValueError("ReplaySSM fixture position must be inside its window")
        length = replay_window + (1 + num_spec if replay_backend == "flashinfer" else 0)
        replay = dict(
            backend=replay_backend,
            window=replay_window,
            num_spec=num_spec,
            x_cache=torch.randn((pool, h, length, p), device=device, dtype=dtype),
            dt_cache=torch.rand((pool, h, length), device=device, dtype=torch.float32)
            * 0.1,
            B_cache=torch.randn((pool, g, length, n), device=device, dtype=dtype),
        )
        if num_spec:
            meta.state_indices_tensor_d = meta.state_indices_tensor_d[:, :1]
        if replay_backend == "flashinfer":
            # FlashInfer requires contiguous state_batch_indices. Taking the
            # first column of the speculative block table otherwise keeps the
            # multi-column row stride instead of one checkpoint slot per row.
            meta.state_indices_tensor_d = meta.state_indices_tensor_d.contiguous()
            replay.update(
                {
                    name: torch.zeros(pool, device=device, dtype=torch.int32)
                    for name in ("ring_start", "prev_num_accepted", "prev_query_len")
                }
            )
            meta.replayssm_state_indices_d = meta.state_indices_tensor_d[:, 0]
            if nd:
                from flashinfer.mamba.checkpointing_ssu import (
                    allocate_checkpointing_ssu_scratch,
                )

                meta.replayssm_scratch = allocate_checkpointing_ssu_scratch(
                    nd, h, 1 + num_spec, replay_window, dtype, device
                )
        else:
            meta.write_pos_d = torch.zeros(nd, device=device, dtype=torch.int32)
            meta.is_flush_d = torch.zeros(nd, device=device, dtype=torch.int8)
            meta.write_pos_d.fill_(replay_position)
            meta.is_flush_d.fill_(replay_position == replay_window - 1)
            meta.bc_pre_scratch = torch.full(
                (nd, g, length), 123.0, device=device, dtype=torch.float32
            )
        data["replay"] = replay
    if paged_cache:
        make_paged_cache(data)
    return data


def make_paged_cache(data):
    """Mirror gpu_model_runner's shared raw-page cache views, with sentinel gaps."""
    conv, state = data["conv_state"], data["ssm_state"]
    conv_bytes = conv[0].numel() * conv.element_size()
    state_bytes = state[0].numel() * state.element_size()
    state_offset = triton.cdiv(conv_bytes, state.element_size()) * state.element_size()
    extras = []
    cursor = state_offset + state_bytes
    if data.get("replay"):
        for name in ("x_cache", "dt_cache", "B_cache"):
            value = data["replay"][name]
            cursor = triton.cdiv(cursor, value.element_size()) * value.element_size()
            extras.append((name, value, cursor))
            cursor += value[0].numel() * value.element_size()
    page_bytes = triton.cdiv(cursor + 37, 256) * 256
    raw = torch.full(
        (state.shape[0] * page_bytes,), 165, device=state.device, dtype=torch.uint8
    )
    conv_view = raw.view(conv.dtype).as_strided(
        conv.shape, (page_bytes // conv.element_size(), *conv.stride()[1:])
    )
    state_view = raw.view(state.dtype).as_strided(
        state.shape,
        (page_bytes // state.element_size(), *state.stride()[1:]),
        storage_offset=state_offset // state.element_size(),
    )
    conv_view.copy_(conv)
    state_view.copy_(state)
    data["conv_state"], data["ssm_state"] = conv_view, state_view
    for name, value, offset in extras:
        view = raw.view(value.dtype).as_strided(
            value.shape,
            (page_bytes // value.element_size(), *value.stride()[1:]),
            storage_offset=offset // value.element_size(),
        )
        view.copy_(value)
        data["replay"][name] = view
    data["metadata"]._cache_storage = raw
    data["metadata"]._page_layout = (page_bytes, conv_bytes, state_offset, state_bytes)
    data["metadata"]._page_regions = [(0, conv_bytes), (state_offset, state_bytes)] + [
        (offset, value[0].numel() * value.element_size()) for _, value, offset in extras
    ]


def native_reference_inputs(data):
    """Build scheduler-valid reference metadata without changing candidate input.

    Zero-token requests have no work scheduled. Remove only their metadata rows;
    token tensors and existing cache destinations retain their original values.
    APC initial histories are copied to private read slots so reference kernels
    cannot overwrite their own input through intermediate checkpoint stores.
    All arithmetic still runs through the unmodified installed vLLM entry.
    This helper is for correctness checks, never performance collection.
    """
    original = data["metadata"]
    meta = Metadata(**vars(original))
    keep = {}
    for suffix in ("d", "p"):
        cu = getattr(original, "query_start_loc_" + suffix)
        selected = cu.diff().nonzero().flatten()
        keep[suffix] = selected
        starts = torch.cat([selected, cu.new_tensor([cu.numel() - 1])])
        setattr(meta, "query_start_loc_" + suffix, cu[starts])
        setattr(
            meta,
            "state_indices_tensor_" + suffix,
            getattr(original, "state_indices_tensor_" + suffix)[selected],
        )
    meta.num_decodes = keep["d"].numel()
    meta.num_prefills = keep["p"].numel()
    meta.num_reqs = meta.num_decodes + meta.num_prefills
    checkpoint = getattr(original, "checkpoint_meta", None)
    if checkpoint is not None:
        from dataclasses import replace

        selected = keep["p"]
        meta.checkpoint_chunk_idx = original.checkpoint_chunk_idx[selected]
        meta.checkpoint_meta = replace(
            checkpoint,
            checkpoint_offsets=checkpoint.checkpoint_offsets[selected],
            state_indices=checkpoint.state_indices[selected],
            offsets=(
                [checkpoint.offsets[i] for i in selected.cpu().tolist()]
                if checkpoint.offsets is not None
                else None
            ),
        )
    for name in (
        "has_initial_states_p",
        "last_chunk_indices_p",
        "num_computed_tokens_p",
        "block_idx_first_scheduled_token_p",
    ):
        value = getattr(original, name, None)
        if value is not None:
            setattr(meta, name, value[keep["p"]])
    if original.num_accepted_tokens is not None:
        meta.num_accepted_tokens = original.num_accepted_tokens[keep["d"]]
    combined = torch.cat([keep["d"], keep["p"] + original.num_decodes])
    for name in (
        "block_idx_last_computed_token",
        "block_idx_last_scheduled_token",
        "block_idx_last_scheduled_token_prev_step",
    ):
        value = getattr(original, name, None)
        if value is not None:
            setattr(meta, name, value[combined])
    remap = keep["p"].new_full((original.num_prefills,), -1)
    remap[keep["p"]] = torch.arange(meta.num_prefills, device=remap.device)
    meta.seq_idx_p = remap[original.seq_idx_p.long()].to(original.seq_idx_p.dtype)
    meta.batch_ptr = remap[original.batch_ptr.long()].to(original.batch_ptr.dtype)
    meta.nums_dict = {
        key: dict(value, mlist=meta.batch_ptr, batch_ptr=meta.batch_ptr)
        for key, value in original.nums_dict.items()
    }
    reference = dict(data, metadata=meta)
    if (
        data.get("cache_mode") == "all"
        and meta.num_prefills
        and meta.prep_initial_states
    ):
        state = data["ssm_state"]
        pool, count = state.shape[0], meta.num_prefills
        source = (
            meta.state_indices_tensor_p.gather(
                1, meta.block_idx_last_computed_token[meta.num_decodes :, None]
            )
            .squeeze(1)
            .long()
        )
        for name in ("conv_state", "ssm_state"):
            value = data[name]
            private = torch.empty_strided(
                (pool + count, *value.shape[1:]),
                value.stride(),
                device=value.device,
                dtype=value.dtype,
            )
            private[:pool].copy_(value)
            private[pool:].copy_(value.index_select(0, source))
            reference[name] = private
        table = meta.state_indices_tensor_p
        columns = table.shape[1]
        private_slots = torch.arange(
            pool, pool + count, device=table.device, dtype=table.dtype
        )[:, None]
        meta.state_indices_tensor_p = torch.cat([table, private_slots], dim=1)
        meta.block_idx_last_computed_token = meta.block_idx_last_computed_token.clone()
        # Native short-prefill updates its input history slot, not its final
        # checkpoint. Keep that destination visible in the original cache pool.
        full_history = meta.query_start_loc_p.diff() >= data["conv_weight"].shape[1] - 1
        original_reads = meta.block_idx_last_computed_token[meta.num_decodes :]
        meta.block_idx_last_computed_token[meta.num_decodes :] = torch.where(
            full_history, columns, original_reads
        )
    return reference


def snapshot(data):
    saved = {name: data[name].clone() for name in MUTATED_INPUTS}
    if data.get("replay"):
        saved.update(
            {
                "replay:" + name: value.clone()
                for name, value in data["replay"].items()
                if isinstance(value, torch.Tensor)
            }
        )
        scratch = getattr(data["metadata"], "bc_pre_scratch", None)
        if scratch is not None:
            saved["metadata:bc_pre_scratch"] = scratch.clone()
    return saved


def restore(data, saved):
    for name, value in saved.items():
        if name.startswith("replay:"):
            data["replay"][name.split(":", 1)[1]].copy_(value)
        elif name.startswith("metadata:"):
            getattr(data["metadata"], name.split(":", 1)[1]).copy_(value)
        else:
            data[name].copy_(value)


def written_state_slots(data):
    """Exact SSM write set, including speculative candidate holes and empty rows."""
    meta = data["metadata"]
    apc = data.get("cache_mode", "none") == "all"
    speculative = meta.num_accepted_tokens is not None
    written = set()
    for suffix, count in (("d", meta.num_decodes), ("p", meta.num_prefills)):
        if not count:
            continue
        cu = getattr(meta, "query_start_loc_" + suffix).cpu().tolist()
        slots = getattr(meta, "state_indices_tensor_" + suffix).cpu()
        if slots.ndim == 1:
            slots = slots[:, None]
        for req, row in enumerate(slots.tolist()):
            length = cu[req + 1] - cu[req]
            if not length:
                continue
            index = req if suffix == "d" else meta.num_decodes + req
            last = int(meta.block_idx_last_scheduled_token[index]) if apc else 0
            if suffix == "d" and speculative:
                chosen = row[last : last + length]
            elif suffix == "p" and apc:
                first = int(meta.block_idx_first_scheduled_token_p[req])
                chosen = row[first : last + 1]
            else:
                chosen = [row[last]]
            written.update(slot for slot in chosen if slot > 0)
    return written


# Same-device comparisons across the FlagGems and vLLM-MUSA environments.
_MUSA_REPLY_PREFIX = "mamba_mixer2 reply "
_MUSA_STOCHASTIC_UNAVAILABLE = (
    "Stochastic rounding for Mamba cache is only supported on NVIDIA CUDA platforms"
)
_MUSA_TOLERANCES = {
    torch.float32: (8e-3, 3e-3),
    torch.float16: (1e-2, 1e-2),
    torch.bfloat16: (5e-2, 5e-2),
}


def _musa_device_description():
    if not torch.musa.is_available():
        raise RuntimeError("Mamba2 comparison requires an available MUSA GPU")
    torch.musa.set_device(0)
    return (
        f"{torch.musa.get_device_name(0)} | torch={torch.__version__} | "
        f"triton={triton.__version__} | MUSA_VISIBLE_DEVICES="
        f"{os.getenv('MUSA_VISIBLE_DEVICES', 'all')}"
    )


def _measure_musa_case(call, data):
    from benchmark.utils import event_samples

    saved = snapshot(data)
    return fmean(event_samples(call, torch.musa, lambda: restore(data, saved)))


def _save_musa_inputs(path, data):
    tensors = dict(data)
    metadata = tensors["metadata"] = dict(vars(data["metadata"]))
    if metadata.get("checkpoint_meta") is not None:
        metadata["checkpoint_meta"] = dict(vars(metadata["checkpoint_meta"]))

    # Carry cache storage as bytes to preserve mixed-dtype aliases, including
    # partitioned tests which reuse the preceding invocation's cache tensors.
    groups = {"main": (tensors, ("conv_state", "ssm_state"))}
    if data.get("replay"):
        tensors["replay"] = dict(data["replay"])
        groups["replay"] = (tensors["replay"], ("x_cache", "dt_cache", "B_cache"))
    backings = {}
    views = {}
    for group, (fields, names) in groups.items():
        views[group] = {}
        for name in names:
            value = fields.pop(name)
            storage = value.untyped_storage()
            pointer = storage.data_ptr()
            if pointer not in backings:
                backings[pointer] = torch.empty(
                    0, dtype=torch.uint8, device=value.device
                ).set_(storage, 0, (storage.nbytes(),), (1,))
            views[group][name] = (
                pointer,
                value.dtype,
                tuple(value.shape),
                value.stride(),
                value.storage_offset(),
            )
    torch.save((tensors, views, backings), path)


def _load_musa_inputs(path):
    data, views, backings = torch.load(path, map_location="musa:0", weights_only=True)
    metadata = data["metadata"]
    if metadata.get("checkpoint_meta") is not None:
        metadata["checkpoint_meta"] = CheckpointMetadata(**metadata["checkpoint_meta"])
    data["metadata"] = Metadata(**metadata)
    for group, fields in views.items():
        target = data if group == "main" else data["replay"]
        for name, (pointer, dtype, shape, stride, offset) in fields.items():
            raw = backings[pointer]
            target[name] = torch.empty(0, dtype=dtype, device=raw.device).set_(
                raw.untyped_storage(), offset, shape, stride
            )
    return data


def _run_musa_native_case(mode, directory, native_op):
    data = _load_musa_inputs(directory / "inputs.pt")
    if mode == "accuracy":
        data = native_reference_inputs(data)
    replay = data.get("replay")
    if replay and replay["backend"] == "flashinfer":
        try:
            from flashinfer.mamba.checkpointing_ssu import (
                allocate_checkpointing_ssu_scratch,
            )
        except ImportError as exc:
            raise NotImplementedError(
                "vLLM-MUSA FlashInfer does not expose ReplaySSM checkpointing"
            ) from exc
        meta = data["metadata"]
        if meta.num_decodes and getattr(meta, "replayssm_scratch", None) is None:
            projected = data["projected_states"]
            meta.replayssm_scratch = allocate_checkpointing_ssu_scratch(
                meta.num_decodes,
                data["ssm_state"].shape[1],
                1 + data["num_spec"],
                replay["window"],
                projected.dtype,
                projected.device,
            )
    call = native_op.prepare(data)
    if mode == "perf":
        return _measure_musa_case(call, data)

    call()
    torch.musa.synchronize()
    # Native causal_conv1d_update may reuse the input slice as its output.
    states = {
        name: value.cpu()
        for name, value in snapshot(data).items()
        if name != "projected_states"
    }
    torch.save(states, directory / "reference.pt")
    return None


def _run_musa_native_convolution(directory):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn

    args, kwargs = torch.load(
        directory / "inputs.pt", map_location="musa:0", weights_only=True
    )
    output = causal_conv1d_fn(*args, **kwargs)
    torch.save((output.cpu(), args[3].cpu()), directory / "reference.pt")


def _musa_native_worker(mode, directory):
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "Set MAMBA_VLLM_MUSA_PYTHON to an interpreter with vLLM-MUSA 0.32"
        ) from exc
    from vllm.platforms import current_platform

    if version != "0.32.0" or not current_platform.is_musa():
        raise RuntimeError(
            f"Expected vLLM 0.32.0 on MUSA, found {version} on {current_platform}"
        )
    native_op = native()
    if native_op is None:
        raise RuntimeError(NATIVE_UNAVAILABLE_REASON)
    ready = {
        "device": _musa_device_description(),
        "visible": os.getenv("MUSA_VISIBLE_DEVICES"),
    }
    print(_MUSA_REPLY_PREFIX + json.dumps(ready), flush=True)
    for request in sys.stdin:
        try:
            if request.strip() == "convolution":
                _run_musa_native_convolution(directory)
                reply = {}
            else:
                reply = {
                    "latency_ms": _run_musa_native_case(mode, directory, native_op)
                }
        except Exception as exc:
            if isinstance(exc, NotImplementedError):
                reply = {"skip": str(exc)}
            elif isinstance(exc, ValueError) and _MUSA_STOCHASTIC_UNAVAILABLE in str(
                exc
            ):
                reply = {"skip": _MUSA_STOCHASTIC_UNAVAILABLE}
            else:
                traceback.print_exc()
                reply = {"error": str(exc)}
        torch.musa.empty_cache()
        print(_MUSA_REPLY_PREFIX + json.dumps(reply), flush=True)


def _read_musa_reply(worker):
    for line in worker.stdout:
        if line.startswith(_MUSA_REPLY_PREFIX):
            return json.loads(line[len(_MUSA_REPLY_PREFIX) :])
        print(line, end="", flush=True)
    raise RuntimeError("vLLM-MUSA 0.32 process exited before sending a result")


def _musa_request(worker, operation):
    worker.stdin.write(operation + "\n")
    worker.stdin.flush()
    reply = _read_musa_reply(worker)
    if "skip" in reply:
        raise NotImplementedError(reply["skip"])
    if "error" in reply:
        raise RuntimeError(f"vLLM-MUSA: {reply['error']}")
    return reply


@contextmanager
def musa_reference_session(mode, native_python=None):
    native_python = (
        native_python or os.getenv("MAMBA_VLLM_MUSA_PYTHON") or sys.executable
    )
    print(f"FlagGems: {_musa_device_description()}", flush=True)
    with tempfile.TemporaryDirectory(prefix="mamba-mixer2-") as scratch:
        command = [
            native_python,
            "-m",
            "baseline.mamba_mixer2",
            mode,
            "--worker-directory",
            scratch,
        ]
        with subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parents[1],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as worker:
            ready = _read_musa_reply(worker)
            if ready["visible"] != os.getenv("MUSA_VISIBLE_DEVICES"):
                raise RuntimeError(
                    "FlagGems and vLLM-MUSA must use the same MUSA_VISIBLE_DEVICES"
                )
            print(f"vllm-musa0.32: {ready['device']}", flush=True)
            yield worker, Path(scratch)
            worker.stdin.close()
            for line in worker.stdout:
                print(line, end="", flush=True)
            if worker.wait():
                raise RuntimeError(
                    f"vLLM-MUSA process exited with code {worker.returncode}"
                )


def musa_mixer_expected(session, data):
    worker, directory = session
    _save_musa_inputs(directory / "inputs.pt", data)
    _musa_request(worker, "mixer")
    return torch.load(directory / "reference.pt", weights_only=True)


def musa_convolution_expected(session, *args, **kwargs):
    worker, directory = session
    torch.save((args, kwargs), directory / "inputs.pt")
    _musa_request(worker, "convolution")
    output, state = torch.load(directory / "reference.pt", weights_only=True)
    args[3].copy_(state)
    return output.to(args[0].device)


def _check_musa_accuracy(data, directory):
    reference = torch.load(directory / "reference.pt", weights_only=True)
    actual = snapshot(data)
    for name, expected in reference.items():
        value = actual[name].cpu()
        rtol, atol = _MUSA_TOLERANCES[data["output"].dtype]
        if name == "conv_state" or not expected.is_floating_point():
            rtol = atol = 0
        torch.testing.assert_close(
            value,
            expected,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
            msg=lambda detail: f"{name}: {detail}",
        )


def _compare_musa_case(case, mode, directory, worker, candidate):
    if case.unsupported_reason:
        return "SKIPPED", case.unsupported_reason
    if case.parameters.get("cache_mode") == "all":
        return "SKIPPED", "vLLM 0.32 requires the align checkpoint protocol"

    data = build(
        case.nd, case.lengths, dtype=case.dtype, device="musa", **case.parameters
    )
    backend = (data.get("rounding") or data.get("replay") or {}).get(
        "backend", "triton"
    )
    label = f"vllm_backend={backend}"
    _save_musa_inputs(directory / "inputs.pt", data)
    try:
        native = _musa_request(worker, "mixer")
    except NotImplementedError as exc:
        return "SKIPPED", f"{label} | {exc}"
    if mode == "accuracy":
        candidate(**data)
        torch.musa.synchronize()
        _check_musa_accuracy(data, directory)
        return "PASSED", label

    native_ms = native["latency_ms"]
    gems_ms = _measure_musa_case(lambda: candidate(**data), data)
    return (
        "PASSED",
        f"{label} | vllm-musa0.32={native_ms:.6f} ms | "
        f"FlagGems={gems_ms:.6f} ms | 同卡加速比={native_ms / gems_ms:.6f}",
    )


def _compare_musa_cases(args, cases):
    import flaggems_vllm as gems

    if gems.vendor_name != "mthreads" or gems.device != "musa":
        raise RuntimeError(
            f"Expected FlagGems mthreads/musa, found {gems.vendor_name}/{gems.device}"
        )
    if args.mode == "perf":
        from benchmark.utils import TIMING_PROTOCOL

        print(f"Timing: {TIMING_PROTOCOL}", flush=True)
    counts = {"PASSED": 0, "SKIPPED": 0, "FAILED": 0}
    with musa_reference_session(args.mode, args.native_python) as (worker, directory):
        for case in cases:
            try:
                status, detail = _compare_musa_case(
                    case, args.mode, directory, worker, gems.mamba_mixer2_forward
                )
            except Exception as exc:
                status, detail = "FAILED", str(exc)
            counts[status] += 1
            print(f"{status} {case.name} | {detail}", flush=True)
            torch.musa.empty_cache()
            if worker.poll() is not None:
                raise RuntimeError(
                    f"vLLM-MUSA process exited with code {worker.returncode}"
                )

    print(
        " | ".join(f"{status}={count}" for status, count in counts.items()), flush=True
    )
    return int(counts["FAILED"] > 0 or counts["PASSED"] == 0)


def _musa_compare_main():
    parser = argparse.ArgumentParser(
        description="Compare existing Mamba2 workloads with vLLM-MUSA 0.32 on one MUSA device."
    )
    parser.add_argument("mode", choices=("accuracy", "perf"))
    parser.add_argument(
        "--level",
        choices=("core", "comprehensive"),
        default="comprehensive",
        help="Performance workload selection. Accuracy uses the existing pytest suite.",
    )
    parser.add_argument(
        "--case", action="append", help="Select an existing benchmark case ID"
    )
    parser.add_argument(
        "--native-python",
        default=os.getenv("MAMBA_VLLM_MUSA_PYTHON", sys.executable),
        help="Python or launcher for the vLLM-MUSA 0.32 environment",
    )
    parser.add_argument("--worker-directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_directory:
        _musa_native_worker(args.mode, args.worker_directory)
        return 0
    if args.mode == "accuracy" and not args.case:
        return subprocess.call(
            [sys.executable, "-m", "pytest", "-v", "-ra", "tests/test_mamba_mixer2.py"],
            cwd=Path(__file__).resolve().parents[1],
            env={
                **os.environ,
                "MAMBA_MUSA_NATIVE_ACCURACY": "1",
                "MAMBA_VLLM_MUSA_PYTHON": args.native_python,
            },
        )

    if args.case:
        by_name = _collection_cases()
        try:
            cases = tuple(by_name[name] for name in args.case)
        except KeyError as exc:
            parser.error(f"Unknown Mamba2 testcase ID: {exc}")
    else:
        cases = (*benchmark_cases(args.level), *modern_cases())
    return _compare_musa_cases(args, cases)


if __name__ == "__main__":
    sys.exit(_musa_compare_main())
