# EVAS Backend

This directory implements the EVAS Intelligence (`EPOCH100` LPU) backend for FlagGems-vllm.

## Overview

- **Target Hardware**: EVAS `evas-epoch100` (`EPOCH100`) PCIe accelerator card
  (dual-die architecture, 8 clusters total).
- **Compiler Backend**: FlagTree EVAS backend (`FLAGTREE_BACKEND=evas`,
  `triton.backends.evas`, `triton.language.extra.evas`).
- **PyTorch Runtime**: `torch_lpu` (`PrivateUse1` backend renamed to `"lpu"`, exposing
  `torch.lpu` and `torch.ops.lpu`).
- **Device Tooling**: EVAS SDK (`EVAS_SDK_ROOT`, `ev-smi`, multi-card physical device
  visibility via `EV_SET_DEVICES`, set before importing `torch_lpu`).

## Registration and Capabilities

`VendorDescriptor` in [`__init__.py`](./__init__.py) registers the backend with:

| Field | Value | Notes |
| --- | --- | --- |
| `vendor_name` | `"evas"` | Matches `vendors.EVAS` and `FLAGTREE_BACKEND=evas` |
| `device_name` | `"lpu"` | Matches `torch_lpu` (`torch.lpu`, `_VENDOR_TORCH_ATTR["evas"]`) |
| `device_query_cmd` | `"ev-smi"` | SDK device management CLI fallback |
| `dispatch_key` | `"PrivateUse1"` | Standard PyTorch PrivateUse1 dispatch key |
| `triton_extra_name` | `"evas"` | Resolves `triton.language.extra.evas.libdevice` |
| `fp64_enabled` / `int64_enabled` | `False` / `False` | Primary dtypes: `float16`, `bfloat16`, `float32`, `fp8`, `int8`/`uint8`/`int16`/`int32`, `bool` |

- Consistent with other PrivateUse1 backends (`musa`, `aipu`, `npu`, `txda`, `ptpu`,
  `gcu`), `"lpu"` is listed in `flaggems_vllm.runtime.backend.set_torch_backend_device_fn`,
  so `torch_backend_device` resolves cleanly to `None`.
- Operator coverage: 73 exported ops in [`ops/__init__.py`](./ops/__init__.py) covering
  FlashMLA / sparse MLA attention, MoE & DeepSeek-V4 routing/quant/dispatch, mHC, FLA /
  chunk gated delta rule, RoPE, RMSNorm, FP8/FP4 quantization, and base ops, plus 73 tuned
  operator entries in [`tune_configs.yaml`](./tune_configs.yaml).

## Environment Setup and Quick Start

Environment setup follows FlagTree's `EVAS_SDK_ROOT` convention (`EVAS_GCC_INSTALL_DIR`
is optionally passed through unchanged):

```bash
export EVAS_SDK_ROOT=/path/to/evas_sdk
export FLAGTREE_BACKEND=evas
export FLAGGEMS_VENDOR=evas
export GEMS_VENDOR=evas
export GLIBC_TUNABLES="${GLIBC_TUNABLES:-glibc.rtld.optional_static_tls=262144}"
export PATH="${EVAS_SDK_ROOT}/base_env/hgss/bin:${EVAS_SDK_ROOT}/tools/ev-smi/bin:${PATH}"
export LD_LIBRARY_PATH="${EVAS_SDK_ROOT}/base_env/hgss/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
```

Basic usage:

```python
import torch
import flaggems_vllm

x = torch.randn((16, 128), dtype=torch.bfloat16, device=flaggems_vllm.device)
w = torch.randn((32, 128), dtype=torch.bfloat16, device=flaggems_vllm.device)
out = flaggems_vllm.router_gemm(x, w)
```

## Key Design Notes

- **Automatic Dual-Die Scheduling**: Operators are written as standard single-pointer
  Triton kernels without explicit dual-die launch flags or kernel arguments. FlagTree's
  EVAS backend partitions dual-die grids and manages local staging/write-back at compile
  and launch time.
- **Pointwise Dynamic Compatibility**: `_install_evas_pointwise_compat()` in
  [`__init__.py`](./__init__.py) aligns `flaggems_vllm.utils.tensor_wrapper.StridedBuffer`
  with FlagGems so FlagTree EVAS `buffer_bridge` recognizes generated wrappers, coalesces
  multi-dimensional strides, and specializes 1D tile stride arguments to `tl.constexpr`.
- **Submodule Override Synchronization**: `_install_ops_overrides()` synchronizes EVAS
  operator implementations onto `flaggems_vllm.ops` and canonical submodules when untouched
  generic implementations are bound, ensuring direct submodule imports dispatch to EVAS
  while preserving explicit caller or test monkeypatches.
- **Read-Only Data Preparation**: Inference kernels such as `mhc_pre` and
  `hc_head_fused_kernel` integrate with `flag_gems.runtime.backend._evas.utils.readonly_data`
  (`ReadonlyDataCache`) so immutable weights reuse prepared device replicas without
  per-launch staging copies.

## Testing

Run standard FlagGems-vllm operator tests sequentially against CPU references on an idle
EPOCH100 device:

```bash
pytest tests/test_router_gemm.py --ref=cpu --quick
pytest tests/test_add_rms_norm.py --ref=cpu --quick
pytest tests/test_silu_and_mul.py --ref=cpu --quick
pytest tests/test_cross_entropy_loss.py --ref=cpu --quick
```

Note: some upstream test files (such as `tests/test_fp8_fp4_paged_mqa_logits.py`,
`tests/test_top_k_per_row_decode.py`, and `tests/test_grouped_topk.py`) construct fixtures
or run reference computations directly on the target device using native ops not supported
by `torch_lpu` (`int32` `randperm`, `int64` `bitwise_or`, or large-vocab device `torch.topk`);
validating those overrides on EPOCH100 requires generating inputs and running references on
CPU.

### Launch Configuration Notes

- Only two EVAS kernels use `@triton.autotune`: `fp8_paged_mqa_logits` and
  `add_rms_norm_loop`. Each selects a single fixed EVAS candidate from
  [`tune_configs.yaml`](./tune_configs.yaml) (which defines 73 operator entries total).
- `top_k_per_row_decode` and MoE activation select fixed tile sizes in their host wrappers.
- `mhc_pre` uses a fixed GEMM tile for both projection paths, with additional column tiles
  when the generic projection is wider than one tile.
