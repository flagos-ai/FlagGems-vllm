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
vendor and verifies the manifest and compiled ABI. Of 35 shared wrappers,
29 launch original kernels directly and six use [argument adapters](python/flaggems_vllm_cpp/adapters.py).
Only the MLU wheel includes the five compatibility operators in
`lib/mlu` and `python/flaggems_vllm_cpp/mlu`. Enable additional backends
in `ENABLED_OPS` after validating their device policies and kernels.

For MLU graph capture, warm the exact specialization on the selected
device first. Keep input and output storage alive and copy new inputs
into the captured buffers before replay. A supported native call increments
`_native_calls(name)` during capture. Replay runs recorded device work
without re-entering the host wrapper. The JIT freeze guard during capture
is process-wide. Avoid concurrent cold compilation. A cold miss raises an
error. Unsupported arguments use the original Python path before launch
and inherit its graph limitations.
