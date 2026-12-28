# Optional FlagGems-vllm C++ extension

The Python package works on its own. This separate Linux wheel adds
`flaggems_vllm._cpp_ops` for one backend. Its diagnostics exercise a small
Triton copy kernel. Existing operator dispatch and `USE_C_EXTENSION` stay
unchanged.

## Build

Use the target environment with the vendor SDK, compiler, Torch, its device
plugin where applicable, Triton, setuptools and wheel already installed.
Install matching `flag-gems` and `flag-gems-cpp-<backend>` wheels. The native
wheel must supply `backend_utils.h`, JIT and fmt headers, `libtriton_jit.so`
and compiler scripts in the same `flag_gems` tree. For MLU use a wheel built
with a JIT release that supports MLU.

| FLAGGEMS_VLLM_CPP_BACKEND | SDK root | Torch device | Native dependency |
| --- | --- | --- | --- |
| CUDA | CUDA_HOME (or CUDA_PATH) | cuda | flag-gems-cpp-cuda |
| IX | COREX_HOME | cuda | flag-gems-cpp-ix |
| MUSA | MUSA_HOME | musa | flag-gems-cpp-musa |
| MLU | NEUWARE_HOME | mlu | flag-gems-cpp-mlu |
| NPU | ASCEND_HOME_PATH (or ASCEND_TOOLKIT_HOME) | npu | flag-gems-cpp-npu |

Run from the repository root. Select one backend per environment. All native
wheels install the same module path. Use a fresh build directory when switching
toolchains. The example assumes all dependencies are present.

```bash
export FLAGGEMS_VLLM_CPP_BACKEND=CUDA
export CUDA_HOME=/usr/local/cuda
python -m pip install --no-build-isolation --no-deps .
python -m pip wheel --no-build-isolation --no-deps -w dist ./cpp
python -m pip install --no-deps dist/flaggems_vllm_cpp_cuda-*.whl
python cpp/tests/smoke.py "$FLAGGEMS_VLLM_CPP_BACKEND"
```

For IX, MUSA, MLU and NPU select the SDK, compiler and wheel filename for
that backend. For example, on IX use `CC="$COREX_HOME/bin/clang"` and
`CXX="$COREX_HOME/bin/clang++"`. Use regular installs of the Python package,
the native extension and FlagGems in the same site-packages directory.
An editable source tree may shadow the extension.

### CUDA toolkit and runtime images

The build prefers a complete CUDA toolkit. If the SDK lacks `cuda.h`,
`cuda_runtime_api.h` or `crt/host_defines.h`, it looks for a complete set
under Triton's `backends/nvidia/include`, including the FlagOS image layout
under `/opt/triton`. Use headers compatible with your runtime. On CUDA 13
images that only ship versioned libraries, the linker can use
`libcudart.so.13` and `libcuda.so.1` directly. No temporary linker symlinks
or extra `CPATH` are needed. Driver stubs are for linking only. The process
still needs a working driver and any required CUDA compatibility libraries.

### Package compatibility

The extension pins the complete Python and FlagGems native package versions,
including local build labels. Keep the image-provided Torch installation.
The wheel records the Torch distribution version, C++11 ABI, backend and
package identities in `flaggems_vllm/_cpp_build.json`. Rebuild after changing
any of these. Use the Python wheel from the same source revision.

## Verify

The smoke test starts two fresh processes outside the source directory.
Each checks the installed versions and Torch ABI against the manifest before
loading native code. One loads the extension shared object first. The other
imports `flag_gems.c_operators` first. Module initialization also checks the
compiled C++ ABI against Torch.

Both processes verify the compiler scripts and a single JIT library from
the expected wheel using `/proc/self/maps`. A non-default stream waits for
the stream that initialized the tensors. The smoke test compares the requested
stream with the raw handle passed to the JIT, waits for the copy to complete,
and checks the output and restoration of the original stream.

The extension's only JIT search path in the binary is
`$ORIGIN/../flag_gems/lib`. An older JIT in `LD_LIBRARY_PATH` can take
precedence. Remove the conflicting entry for the test process and restart it.
Keep vendor runtime and Torch plugin library paths available.

To run configuration and validation tests without a device, use
`python -m unittest discover -s tests -v` from this directory.
