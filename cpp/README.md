# Optional FlagGems-vllm C++ extension

Install one `flaggems-vllm-cpp-<backend>` Linux wheel per environment.
All six wheels provide `flaggems_vllm._cpp_ops` and reuse the matching
FlagGems JIT. Python dispatch remains the default. The legacy
`USE_C_EXTENSION` switch is independent.

| FLAGGEMS_VLLM_CPP_BACKEND | SDK root | Device | Required native wheel | Enabled wrappers |
| --- | --- | --- | --- | ---: |
| CUDA | CUDA_HOME or CUDA_PATH | cuda | flag-gems-cpp-cuda | 0 |
| HCU | DTK_PATH, ROCM_PATH or HIP_PATH | cuda (HIP) | flag-gems-cpp-hcu | 0 |
| IX | COREX_HOME | cuda | flag-gems-cpp-ix | 0 |
| MUSA | MUSA_HOME | musa | flag-gems-cpp-musa | 0 |
| MLU | NEUWARE_HOME | mlu | flag-gems-cpp-mlu | 40 |
| NPU | ASCEND_HOME_PATH or ASCEND_TOOLKIT_HOME | npu | flag-gems-cpp-npu | 0 |

The count covers the optional operator registry only. HCU requires a HIP-enabled
Torch build and retains its separate MegaMHC Shifted host binding, controlled
by `FLAGGEMS_MEGAMHC_SHIFTED_CPP` (enabled by default).

## Build and run

Use the vendor SDK, a C++20 compiler, Torch and its device plugin, Triton,
setuptools, wheel, `flag-gems` and the native dependency above. On IX use
CoreX clang and clang++. On CUDA provide matching toolkit or Triton
headers and runtime libraries. The FlagGems native wheel supplies the JIT,
headers, fmt and compiler scripts. MLU wrappers require a JIT with
`triton_jit::ScopedFreeze`. Build both packages from the same checkout
and install them into the same site-packages directory.

```bash
# From the repository root, with the selected SDK environment loaded
export FLAGGEMS_VLLM_CPP_BACKEND=MLU
python -m pip install --no-build-isolation --no-deps .
python -m pip install --no-build-isolation --no-deps ./cpp
python cpp/tests/smoke.py "$FLAGGEMS_VLLM_CPP_BACKEND"
export FLAGGEMS_VLLM_USE_CPP=1
```

Set the switch before importing `flaggems_vllm`. Rebuild after changing
Torch, the JIT or ABI. Check `LD_LIBRARY_PATH` for libraries shadowing
`$ORIGIN/../flag_gems/lib`. The smoke test checks both load orders and a
non-default stream. For host tests, run `python -m unittest discover -s tests -v`
from `cpp/`.

## Dispatch and graphs

[dispatch.py](python/flaggems_vllm_cpp/dispatch.py) selects bindings by
vendor and verifies the manifest and compiled ABI. Rebuild the extension for
wrapper ABI 8. The MLU wheel enables 40 shared bindings. Of these, 34 launch
existing Triton kernels directly and six use [argument adapters](python/flaggems_vllm_cpp/adapters.py).
There are no MLU-specific compute kernels in the extension.

The following paths require dense inference inputs. Other layouts, shapes and
options use the original Python launchers with their existing device limits.

| Operator | Native path |
| --- | --- |
| `add_rms_norm` | One normalized dimension up to 4096. Returns a fresh tensor. The separate `fused_add_rms_norm` entry retains its in-place behavior. |
| `apply_rotary_pos_emb` | Rank-3 Q and K with explicit positions and head dimensions up to 256. Both split-half and interleaved rotation are out of place. |
| `cp_gather_indexer_k_quant_cache` | Packed byte pages with 128, 256 or 512 key bytes and four scale bytes per 128 key bytes. The caller supplies the destination tensors. |
| `fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert` | BF16 query and KV rows of width 512. Optional query normalization, in-place query rotation and paged cache writes. |
| `fused_kda_gate` | Flattened 2-D or 3-D inputs below the tiled threshold of 4,194,304 elements. Supports optional bias and both softplus and bounded gates. |

The original Python entries remain in use for `grouped_topk`, `gumbel_sample`,
`per_token_group_quant_fp8`, `indexer_k_quant_and_cache` and
`fused_inv_rope_fp8_quant`. Their MLU compatibility limitations still apply.

Enable additional backends in `ENABLED_OPS` after validating their device
policies and kernels.

For MLU graph capture, warm the exact specialization on the selected
device first. Keep input and output storage alive and copy new inputs
into the captured buffers before replay. A supported native call increments
`_native_calls(name)` during capture. Replay runs recorded device work
without re-entering the host wrapper. The JIT freeze guard during capture
is process-wide. Avoid concurrent cold compilation. A cold miss raises an
error. Unsupported arguments use the original Python path before launch
and inherit its graph limitations.
