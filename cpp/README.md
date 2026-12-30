# Optional FlagGems-vllm C++ extension

Install one `flaggems-vllm-cpp-<backend>` Linux wheel per environment.
All five wheels provide `flaggems_vllm._cpp_ops` and reuse the matching
FlagGems JIT. Python dispatch remains the default. The legacy
`USE_C_EXTENSION` switch is independent.

| FLAGGEMS_VLLM_CPP_BACKEND | SDK root | Device | Required native wheel | Enabled wrappers |
| --- | --- | --- | --- | ---: |
| CUDA | CUDA_HOME or CUDA_PATH | cuda | flag-gems-cpp-cuda | 0 |
| IX | COREX_HOME | cuda | flag-gems-cpp-ix | 40 |
| MUSA | MUSA_HOME | musa | flag-gems-cpp-musa | 40 |
| MLU | NEUWARE_HOME | mlu | flag-gems-cpp-mlu | 40 |
| NPU | ASCEND_HOME_PATH or ASCEND_TOOLKIT_HOME | npu | flag-gems-cpp-npu | 0 |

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
export FLAGGEMS_VLLM_CPP_BACKEND=IX  # or MUSA, MLU, CUDA, NPU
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
vendor and verifies the manifest and compiled ABI. The IX and MUSA
registries resolve each public entry independently of the kernel source.
This keeps the original vendor launcher available for unsupported layouts,
arguments and dtypes. A native call increments the calling thread's
`flaggems_vllm._cpp_ops._native_calls(name)` counter. Verify the delta for
the workload of interest. The counts above refer to distinct operator names.
The five MLU-specific implementations remain in `lib/mlu` and
`python/flaggems_vllm_cpp/mlu`.

### Native coverage on MUSA and IX

Only a subset of each public signature is accelerated. For example,
`fused_q_kv_rmsnorm` requires Q and KV widths of 2048 and 512.
`silu_and_mul_quant` requires an output width of 1024 and at most 1024 rows.
`grouped_topk` requires FP32 scores and bias. The `gumbel_sample` wrapper
requires FP32 logits and a vocabulary strictly between 1024 and 32768.
These are necessary conditions. Check the native counter for each input
layout and dtype, especially for large vocabularies and tensor parallelism.

The IX wheel targets BI-V150 with CoreX 4.4.0. The compiler does not support
`fp8e4nv` for three of the quantization paths. `per_token_group_quant_fp8`,
`fused_inv_rope_fp8_quant` and `indexer_k_quant_and_cache` retain their
Python implementations and their existing device restrictions.
The IX selection shares 37 operators with MLU and MUSA. Its three additional
wrappers call the existing Triton kernels for `fused_indexer_k_norm`
(128-wide keys and FP32 affine parameters), `mhc_post` (four BF16 residual
streams and the default transposed mix layout) and `per_token_quant_int8`
(contiguous 2D inputs with width 128–8192 divisible by 16).

For MUSA, use S5000 with the MUSA 5.2 stack and the dependencies from the
mthreads backend profile, including torchada. Each wheel contains the
common Python modules and only its own platform adapters, if needed.
The MUSA adapter uses the FlagGems mthreads BMM kernel. Verify that the
installed `flag-gems` package exports this kernel and that the JIT matches
the installed Triton. Some combinations produce a MUBIN but also report
a missing `translate_llvmir_to_mubin` API during cold compilation.

### Graph capture

For IX and MUSA, warm each specialization on the same host thread and
device before capture. The host checks the current stream using the vendor
runtime. It rejects cold kernel lookups and unseen JIT signatures during
capture. Discard a failed capture and warm up outside the graph. Keep the
input and output storage alive across replays. The Python fallback retains
the original implementation's graph limitations.

For MLU graph capture, warm the exact specialization on the selected
device first. Keep input and output storage alive and copy new inputs
into the captured buffers before replay. A supported native call increments
`_native_calls(name)` during capture. Replay runs recorded device work
without re-entering the host wrapper. The JIT freeze guard during capture
is process-wide. Avoid concurrent cold compilation. A cold miss raises an
error. Unsupported arguments use the original Python path before launch
and inherit its graph limitations.
