# Moore Threads MP31 MegaPreAttention sidecars

The Moore Threads backend exposes `flaggems_vllm.megapreattention` on MP31
with MUSA SymmetricMemory. Each rank launches one kernel for peer AllGather,
gated QKV projection, Gemma RMSNorm, interleaved MRoPE, and paged KV insertion.
Communication CTAs publish ready token tiles to peer ranks so compute CTAs can
project ready tiles while other tiles are still in flight.

The optional native libraries tune BF16 TP2 and TP4 on 60-multiprocessor MP31
devices for 4,096, 8,192, 16,384, and 32,768 global tokens. The two model
configurations are `(hidden, Q heads, KV heads) = (2048, 16, 2)` and
`(5120, 24, 4)`, both with head dimension 256 and rotary dimension 64. The
backend uses its Triton single-kernel path when the ranks cannot agree on a
native preset.

## Build

Build on Linux with MUSA SDK 5.3.0 and a local [MUTLASS checkout](https://github.com/MooreThreads/mutlass) at commit `435707c2f62e0ebf9067f5057412ebab14643781`. The builder verifies the dependency headers and creates the target directory after compilation succeeds.

```sh
python3 build.py \
    --musa-home /usr/local/musa \
    --mutlass-root /path/to/mutlass \
    --output-dir /path/to/megapreattention-sidecars
export FLAGGEMS_MUSA_MEGA_NATIVE_DIR=/path/to/megapreattention-sidecars
```

The output contains the preset libraries, their build manifest, and the MUTLASS license. Add `--require-reference-hashes` to check each result against the reference MUSA build. The reference build uses `/usr/local/musa` as its ELF runtime search path. The build manifest records actual and reference hashes for other installations.

Set the sidecar directory on every participating rank before the first operator call. Warm up the operator before MUSA Graph capture so it can agree on the preset and allocate its workspace.

## Verify on MP31

From the repository root, run the graph replay test with four GPUs visible.
The test and benchmark were verified with PyTorch and torch_musa
`2.13.0.post1+musa20261110` and FlagTree 3.6.0. The runtime needs MUSA
SymmetricMemory support.

```sh
python -m pytest -q tests/test_megapreattention.py -k musa_single_kernel
```

Run the paired benchmark on the same hardware to compare rank-max per-replay
timings against SymmetricMemory AllGather/GEMM followed by a Triton epilogue.

```sh
PYTHONPATH=src:. python -m benchmark.megapreattention_musa \
    --tp 2 4 --model 35B 27B --tokens 4096 8192 16384 32768
```
