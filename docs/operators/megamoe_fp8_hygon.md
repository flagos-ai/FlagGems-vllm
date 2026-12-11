# BW1101 FP8 MegaMoE

The Hygon backend exports `flaggems_vllm.megamoe_fp8` and
`flaggems_vllm.HygonFP8MegaMoEWorkspace`. The implementation targets one
BW1101 node with eight gfx938 devices, 48 contiguous physical experts per
rank, 5,120 hidden channels, 2,304 intermediate channels, and six routes per
token. All ranks use the same fixed bucket of 1–1,024 rows and a SwiGLU
clamp of 10. Initialize the process group and select the local device before
creating a workspace.

```python
import torch

from flaggems_vllm import HygonFP8MegaMoEWorkspace, megamoe_fp8

with HygonFP8MegaMoEWorkspace(hidden.shape[0], group=ep_group) as workspace:
    packed = workspace.prepare_weights(w1, w1_scale, w2, w2_scale)
    workspace.warmup(hidden, topk_ids, topk_weights, packed)
    out = megamoe_fp8(hidden, topk_ids, topk_weights, packed, workspace)
    torch.cuda.synchronize()
    if workspace.sync_status.item():
        raise RuntimeError("MegaMoE synchronization failed")
```

The launcher consumes contiguous BF16 hidden states, INT32 or INT64 route IDs,
and FP32 route weights. Supply logical row-major FP8 E4M3FN weights and FP32
per-output-channel scales for packing. W1 starts with the gate rows, followed
by the up rows. The workspace reuses its output buffer. Copy it before the
next invocation if it must outlive that invocation. Keep the workspace and
packed weights live through Graph capture and replay, serialize invocations
on the workspace, and release the graph before collectively closing the
workspace.

Call `warmup` collectively for each bucket before its first invocation.
It compiles and loads the entry points before any rank begins waiting on
peer flags. Use the inputs and options that will be used by the launch.
When using multiple buckets in one process, create their workspaces and
warm them all before running the first graph.

## Cooperative Eager prefill

`HygonFP8MegaMoEPersistentWorkspace` uses a cooperative 192-CTA tile-gather
grid. At high routing density (at least 13 expected routes per expert), W1
loads the gate and up weight panels as one N256 projection so they share
the activation load. W2 panels reuse the adjacent activation scale ratios
computed when a block is ready.

With 128-channel activation groups and up to 256 route slots per rank, input
preparation publishes route bitmaps and W2 signals completion for the valid
return slots of each expert block. Combine waits for the slots used by each
token, then preserves the final cross-rank epoch check. W2 reads the
128-channel scale ratios across contiguous rows.

Use the persistent workspace to pack weights and warm up collectively
before the first call. By default (`graph_mode=False`), it uses a cooperative
launch on an Eager HIP stream.

### Persistent HIP Graph mode, shared scratch pool, and single-W2 in-place packing

For multi-bucket serving (such as Decode Full Graph buckets `[8, 16, 24, 32]`
alternating with Prefill Persistent Eager buckets up to `1024`), construct one
`flaggems_vllm.HygonFP8MegaMoELocalScratchPool(max_tokens, device=device)` and
pass `graph_mode=True, local_scratch_pool=pool` to each
`HygonFP8MegaMoEPersistentWorkspace`. Call `prepare_weights_in_place` once per
layer at load time to permute W1 (zero-pitch MM16) and W2 (single 5-D compact
N-major layout) in place using a bounded ~22.5 MiB temporary buffer, avoiding a
second physical W2 copy.

`graph_mode=True` launches the 192/256-CTA persistent kernel with an ordinary
HIP launch so it can be captured and replayed inside HIP Graphs. Dynamic
ticket-based role claiming (leader, interleaved Dispatch/W1 producers and
consumers, and `EARLY_W2`), Weave per-token arrival counting, and GC-MoE
even/odd double-buffered routing/arrival state (`epoch & 1`) eliminate the
full-grid barrier (`_p1020_local_epoch_barrier`) and tail cross-rank barrier,
guaranteeing forward progress even when external HIP streams (such as shared
experts or HiCache transfers) preempt CUs without setting
`GPU_MAX_HW_QUEUES=1`. `HygonFP8MegaMoEPersistentWorkspace.warmup()` performs
device synchronization and a collective `dist.barrier()` before returning.
Keep IPC slabs and epoch state separate per bucket workspace.

## Compiler and tests

The implementation uses FlagTree Triton kernels for input quantization,
route discovery, peer reads, W1, SwiGLU and requantization, W2, and combine.
The W2 return path can use gfx938 inline assembly to store packed BF16
results to peer memory. HIP IPC maps the workspaces across ranks through
the installed `libamdhip64.so`, and device-side epochs advance on Graph replay.

Use stock FlagTree `0.7.0+hcu3.6` and set `AMDGCN_USE_BUFFER_OPS=0`
before starting the workers. The validation used the DTK Hygon runtime
and a single node with eight gfx938 devices.

```bash
AMDGCN_USE_BUFFER_OPS=0 python -m pytest -s tests/test_megamoe_fp8_hygon.py
AMDGCN_USE_BUFFER_OPS=0 python -m pytest -s benchmark/test_megamoe_fp8_hygon.py -k ep8
```

The functional test generates new inputs, weights and routes and samples
output rows against an independent quantization and expert math reference.
The benchmark requires the installed Hygon DeepGEMM build. It alternates two
graphs over identical input and logical weights, includes input preparation,
and reduces latency to the slowest rank for each pair. Allocation, weight
packing, graph capture and compilation happen outside the timing window.

## Real-input EP8 replay

The FP8 operator was measured on one BW1101
node with eight gfx938 devices and stock FlagTree `0.7.0+hcu3.6`. The baseline
was installed Hygon DeepGEMM `2.1.0+das.dtk26041.3f535bf`. The suite
uses captured layer-0 hidden states, routes and outputs with the same checkpoint
expert weights and physical placement on both paths. Both paths consume the
captured contiguous INT32 route IDs directly.

Each HIP Graph contains four complete operator calls, including route remapping,
input quantization, communication, both expert projections, combine and output
scaling. After four warmup pairs, 16 timed pairs alternate call order. For each
pair and implementation, timing takes the maximum event time across eight ranks
and divides by four. The speedup is the median of the paired DeepGEMM-to-FlagTree
ratios. Allocation, packing, compilation and capture are outside the timer.
All token buckets are preloaded before the first capture.

| Group | Cases | Numerically valid | FlagTree faster | At most 10% slower | Geomean speedup | Speedup range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill | 38 | 38 | 0 | 20 | 0.895× | 0.638–0.955× |
| Decode | 4 | 4 | 1 | 1 | 0.901× | 0.609–2.603× |
| Decode route controls | 2 | 2 | 1 | 2 | 1.286× | 0.995–1.662× |
| All | 44 | 44 | 2 | 23 | 0.910× | 0.609–2.603× |

The numerical check compares every output rank with the captured output and the
DeepGEMM output at NRMSE ≤ 2% and cosine similarity ≥ 0.99, or accepts exact
agreement. FlagTree eager and Graph outputs agree bitwise on every rank and all
FlagTree synchronization statuses are zero. DeepGEMM Graph outputs meet the
capture tolerance with maximum NRMSE 0.014%. The largest FlagTree-to-capture
NRMSE was
1.548%. These measurements
cover single-layer operator replay. SGLang service validation is pending.

<details>
<summary>Per-case results</summary>

| Phase | Tokens/rank | FlagTree (ms) | DeepGEMM (ms) | Paired speedup | Numerical check |
| --- | ---: | ---: | ---: | ---: | --- |
| Prefill | 16 | 1.165 | 0.779 | 0.668× | Pass |
| Prefill | 32 | 1.701 | 1.086 | 0.638× | Pass |
| Prefill | 120 | 1.306 | 1.238 | 0.944× | Pass |
| Prefill | 128 | 1.311 | 1.251 | 0.955× | Pass |
| Prefill | 232 | 1.626 | 1.548 | 0.952× | Pass |
| Prefill | 240 | 1.585 | 1.475 | 0.932× | Pass |
| Prefill | 248 | 1.584 | 1.514 | 0.955× | Pass |
| Prefill | 256 | 1.656 | 1.549 | 0.936× | Pass |
| Prefill | 296 | 2.023 | 1.694 | 0.837× | Pass |
| Prefill | 304 | 2.012 | 1.734 | 0.862× | Pass |
| Prefill | 312 | 2.051 | 1.786 | 0.869× | Pass |
| Prefill | 344 | 2.217 | 1.929 | 0.870× | Pass |
| Prefill | 352 | 2.265 | 2.015 | 0.889× | Pass |
| Prefill | 376 | 2.356 | 2.145 | 0.910× | Pass |
| Prefill | 384 | 2.385 | 2.151 | 0.901× | Pass |
| Prefill | 432 | 2.535 | 2.173 | 0.857× | Pass |
| Prefill | 488 | 2.657 | 2.517 | 0.946× | Pass |
| Prefill | 496 | 2.768 | 2.523 | 0.911× | Pass |
| Prefill | 504 | 2.771 | 2.479 | 0.893× | Pass |
| Prefill | 512 | 2.644 | 2.423 | 0.916× | Pass |
| Prefill | 560 | 2.760 | 2.439 | 0.883× | Pass |
| Prefill | 632 | 2.807 | 2.465 | 0.879× | Pass |
| Prefill | 640 | 2.804 | 2.542 | 0.906× | Pass |
| Prefill | 664 | 2.825 | 2.513 | 0.891× | Pass |
| Prefill | 672 | 2.741 | 2.605 | 0.952× | Pass |
| Prefill | 680 | 2.813 | 2.592 | 0.921× | Pass |
| Prefill | 688 | 2.754 | 2.615 | 0.948× | Pass |
| Prefill | 696 | 2.823 | 2.633 | 0.932× | Pass |
| Prefill | 744 | 2.983 | 2.843 | 0.953× | Pass |
| Prefill | 752 | 2.978 | 2.804 | 0.939× | Pass |
| Prefill | 760 | 2.996 | 2.742 | 0.915× | Pass |
| Prefill | 768 | 3.397 | 2.960 | 0.872× | Pass |
| Prefill | 888 | 3.711 | 3.251 | 0.876× | Pass |
| Prefill | 896 | 3.767 | 3.323 | 0.882× | Pass |
| Prefill | 1000 | 3.962 | 3.543 | 0.896× | Pass |
| Prefill | 1008 | 3.767 | 3.545 | 0.944× | Pass |
| Prefill | 1016 | 4.089 | 3.836 | 0.941× | Pass |
| Prefill | 1024 | 3.654 | 3.451 | 0.944× | Pass |
| Decode, effective batch 1 | 8 | 0.205 | 0.534 | 2.603× | Pass |
| Decode | 16 | 0.670 | 0.413 | 0.618× | Pass |
| Decode | 24 | 0.715 | 0.481 | 0.673× | Pass |
| Decode | 32 | 0.928 | 0.565 | 0.609× | Pass |
| Decode, effective batch 4 | 8 | 0.262 | 0.435 | 1.662× | Pass |
| Decode, effective batch 8 | 8 | 0.345 | 0.344 | 0.995× | Pass |

</details>
