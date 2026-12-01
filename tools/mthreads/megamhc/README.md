# Moore Threads MP31 MegaMHC

Build the two cooperative libraries on a Linux x86-64 host with the MUSA
5.2 SDK and Mate 0.2.4. The build uses the Mate and Mutlass headers
under the installed `mate/data` directory.

```bash
megamhc_lib_dir=$(mktemp -d)
bash tools/mthreads/megamhc/build.sh "$megamhc_lib_dir"
export FLAGGEMS_MTHREADS_MEGAMHC_FIXED_LIB="$megamhc_lib_dir/libmp31_megamhc_fixed.so"
export FLAGGEMS_MTHREADS_MEGAMHC_RANGE_LIB="$megamhc_lib_dir/libmp31_megamhc_range.so"
```

Set `MUSA_HOME` if the SDK is outside `/usr/local/musa`. Set `MATE_DATA_DIR`
to override header discovery or `PYTHON` to select the interpreter for it.
Compilation runs offline before the operator is used.

The fixed library serves `T=128` and `T=256`. The range library selects
tile size, Split-K, and CTA residency by token count. Both paths check
launch capacity against the compiled kernel and the active device.
Create the MegaMHC context on the execution stream before Graph capture
and retain it through replay.

Use the public `flaggems_vllm.create_mega_mhc_context` and
`flaggems_vllm.mega_mhc` APIs with the DeepSeek-V4-Flash Normal BF16
profile (hidden size 4096, four residual streams, 24 projection heads).
Small-token kernels require TileLang-MUSA and the vLLM-MUSA runtime.
The exact token schedules use fixed launch configurations selected
offline.

Validate on an S5000 with the native vLLM-MUSA reference available:

```bash
python -m pytest -q tests/test_megamhc.py
python -m pytest -q -s benchmark/test_megamhc.py --level core --warmup 100 --iter 12
```
