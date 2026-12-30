# Optional FlagGems-vllm C++ extension

Install one `flaggems-vllm-cpp-<backend>` Linux wheel per environment.
All five wheels provide `flaggems_vllm._cpp_ops` and reuse the matching
FlagGems JIT. Python dispatch remains the default. The legacy
`USE_C_EXTENSION` switch is independent.

| FLAGGEMS_VLLM_CPP_BACKEND | SDK root | Device | Required native wheel | Enabled wrappers |
| --- | --- | --- | --- | ---: |
| CUDA | CUDA_HOME or CUDA_PATH | cuda | flag-gems-cpp-cuda | 0 |
| IX | COREX_HOME | cuda | flag-gems-cpp-ix | 0 |
| MUSA | MUSA_HOME | musa | flag-gems-cpp-musa | 0 |
| MLU | NEUWARE_HOME | mlu | flag-gems-cpp-mlu | 40 |
| NPU | ASCEND_HOME_PATH or ASCEND_TOOLKIT_HOME | npu | flag-gems-cpp-npu | 40 |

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
export FLAGGEMS_VLLM_CPP_BACKEND=NPU  # or MLU, CUDA, IX, MUSA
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
vendor and verifies the manifest and compiled ABI. Of 35 shared wrappers,
29 launch original kernels directly and six use [argument adapters](python/flaggems_vllm_cpp/adapters.py).
Only the MLU wheel includes the five compatibility operators in
`lib/mlu` and `python/flaggems_vllm_cpp/mlu`. Enable additional backends
in `ENABLED_OPS` after validating their device policies and kernels.

The NPU wheel includes `lib/npu` and `python/flaggems_vllm_cpp/npu` instead
of the MLU modules. The NPU fast paths target Ascend 910B with Triton 3.6.0
and the CANN 9.2.1 runtime. At import the extension checks the active Python
entry, caches the vector core count and binds vendor launchers before shared
ones. Layout, dtype, option and shape checks are per operator. Unsupported
calls retain the effective Python implementation, including Ascend overrides.
For example, the RoPE decode specialization uses 8 query heads, 2 KV heads
and head size 128. Inspect `_cpp_ops._modules` for the bound entry points and
compare `_cpp_ops._native_calls(name)` on the calling thread before and after
an eager call to distinguish native execution from fallback.

The NPU extension also registers these three paths for validation on 910B:

- `fused_kda_gate_chunk_cumsum` launches the original Ascend scan with
  32 or 64 columns and at most 4096 elements per tile. Packed inputs can
  supply chunk pairs or use device offsets for up to 1024 sequences.
- `rejection_sample` uses the ordinary chain with up to 32 drafts and
  vocabulary size up to 262144. It reuses the existing verification kernel
  with a signed counter for the Ascend uniform sampler. Only the prefix
  indicated by each returned count is defined.
- `triton_ihc_post` computes the hidden block count on the host and uses a
  bounded grid for FP16/BF16 inputs, FP32 gates, HC up to 16 and D up to 16384.
  It accepts strided inputs via contiguous copies.

The Python-only launchers are unchanged. For graph replay, keep all input
storage alive, including draft cache values and any row mapping.

The NPU registry shares 35 names with MLU and adds five distinct entries.
Other argument combinations can still use the original Python launcher.

- `add_rms_norm` allocates a separate result for dense two-dimensional inputs with a single normalized dimension.
- `hc_gate_mix` uses the Ascend gate-mixing kernel with contiguous inputs and matching dtypes.
- `group_list_cumsum` accepts a dense int64 list of up to 1024 expert counts.
- `indexer_epilogue` accepts dense inputs, zero token offset, pool width four and up to 512 selected pools.
- `per_token_quant_int8` handles dense 2-D rows on the standard Triton path. Raw CANN tile configurations retain their vendor launcher.

For NPU graph capture, warm the same kernel specializations on the same
device and host thread first. The wrapper queries `aclmdlRICaptureGetInfo`
on the current stream and rejects cold launches before JIT compilation.
Use static buffers and refresh their contents for replay. Discard a failed
capture. Replay does not increment host counters. These checks apply to
native paths only. Python fallbacks retain their original graph limitations.

For MLU graph capture, warm the exact specialization on the selected
device first. Keep input and output storage alive and copy new inputs
into the captured buffers before replay. A supported native call increments
`_native_calls(name)` during capture. Replay runs recorded device work
without re-entering the host wrapper. The JIT freeze guard during capture
is process-wide. Avoid concurrent cold compilation. A cold miss raises an
error. Unsupported arguments use the original Python path before launch
and inherit its graph limitations.
