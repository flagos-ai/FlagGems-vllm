<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# MThreads FP8 MegaMoE

The public `flaggems_vllm.megamoe_fp8` entry point targets Qwen3.6-35B-A3B
with 256 experts, Top-8, H=2048 and I=512. One fused kernel handles each
chunk. The kernel uses 60 resident CTAs on MTT S5000 and two math partitions
per CTA. These settings determine the barrier arrival counts and the live
scratch bounds. Do not autotune them independently.

## vLLM integration

1. Use the largest **padded per-rank token bucket** that the scheduler can
   submit, up to 16384. Call `workspace_plan(max_tokens, R)` from
   `flaggems_vllm.runtime.backend._mthreads.mega.megamoe`. Allocate the
   buffers specified by `MegaMoEContext`. Pass `max_tokens`, `CAP=plan.cap`,
   `POOL=plan.pool` and `chunk_size=plan.chunk`. The raw peer tables must
   point at live allocations of the declared size. See `make_mthreads_context`
   in the test support module for allocation and gu256 packing.
2. Initialize grid and signals to zero once. Synchronize the initialization
   streams and rendezvous the ranks before first use. Copy inputs into the
   local symmetric views. For uneven batches agree on a common T across
   ranks and fill unused Top-K slots with -1. An idle rank still participates.
   Skip an empty batch collectively. Split larger requests before submission.
3. Keep the same collective order on all ranks. Serialize layers on one
   stream to reuse a context, or give independent contexts disjoint storage.
   The two schedule-specific descriptor entries refresh when packed weights
   or input workspace move. Warm up each capture bucket, keep captured
   addresses alive and replay matching graphs on all ranks. Re-capture
   after rebinding graph storage. Concurrent use of a context is unsupported.

### Capacity and publication

For a chunk of C tokens per rank, at most 8RC routes can reach any expert,
even with repeated IDs and all ranks selecting one expert. Each valid slot
reserves one position. The queue stride covers that worst case. Invalid IDs
are skipped. Local route numbers restart in each chunk. Only the peer input
bases and the local routing and output slices advance.

For C below 1024, each nonempty expert wastes at most 31 staged rows.
With S = 8R min(C, 1023), reserve S + 31 min(S, 256/R) rows rounded
up to 128 for all possible small batches and tails. This gives at most
4 POOL tiles and fits the metadata arrays. For larger chunks a worker
finishes a tile before reusing its private 32 rows. The 120 workers need
3840 live rows, independent of skew. EP2/4 cache RC peer tokens beyond
the staged region. The planner checks 32-bit indexing bounds.

Grid slots 0 through 5 and three system-scope signals coordinate reset,
routing and partial publication. Slot 7 covers peer staging on EP2/4.
Slot 6 counts only split-schedule gathers. Slots 8 and 9 hold the device
generations for all launches and split launches respectively. CTA 0
publishes the next state after the join. Equality modulo 2^32 works
because a stream cannot begin its next kernel until local completion
and each rank must pass the other collective phases before reusing a
signal slot. This also protects partial scratch while peers combine.
Every graph replay executes these operations.

## S5000 measurements

Each entry below is a full eager operator latency in microseconds. The
benchmark used frozen Qwen layer-zero inputs and weights, MUSA 5.3,
PyTorch 2.13.0.post1+musa20261110 and FlagTree 0.7.1.dev20261207.
For each shape we warmed up 20 times, then averaged the maximum rank
event time over 100 iterations. Gloo exchanges MUSA IPC handles at setup
and synchronizes ranks outside the timed region. The previous operator
at dd121af used the same IPC allocator and its original in-call barrier.
These results compare operator revisions. The vLLM-MUSA comparison uses
the separate native baseline described below.

| T per rank | EP2 dd121af | EP2 revised | EP4 revised | EP8 revised |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 646.71 | 702.21 | 797.48 | 851.93 |
| 16 | 725.60 | 811.49 | 797.31 | 1,004.79 |
| 128 | 993.61 | 1,093.81 | 1,029.54 | 1,021.16 |
| 512 | 1,393.03 | 1,489.86 | 1,574.45 | 1,548.87 |
| 1024 | 2,368.29 | 2,491.66 | 2,530.64 | 2,643.44 |
| 2048 | 3,291.71 | 3,422.62 | 3,371.77 | 3,245.16 |
| 16384 | 15,319.35 | 16,628.31 | 17,695.34 | 15,665.24 |

Across these seven shapes EP2 eager latency increased by
7.7% comparing arithmetic means. At T=16384 the increase was
8.5%. The new implementation uses the standard JIT launcher and
two chunk launches at this size. Some runs used disjoint GPU groups
concurrently, so small timing differences may include CPU scheduling noise.
Maximum relative L2 was 0.001798 for outputs and 0.001011 for checked partials.

All 21 shape and EP combinations were checked against the FP64 oracle.
The full output is checked across all chunks. Queue membership, route
counts, BF16 partials and bitwise combine are checked for the final
resident chunk. EP2 replay checks at T=1, 1024 and 8193 cover changing
IDs, all routes to expert zero, inactive IDs, back-to-back replays,
different contexts, alternate weight addresses and counter wraparound.

### Workspace at T=16384

| Per rank, MiB | EP2 | EP4 | EP8 |
| --- | ---: | ---: | ---: |
| Previous | 2060.08 | 3341.56 | 5976.83 |
| 8192-token chunks with tile reuse | 405.23 | 475.49 | 489.17 |

These are allocation sizes calculated from tensor shapes, including
scratch, queues, counts, signals and partials. They exclude model weights,
public input and output tensors, pointer tables and allocator overhead.
EP8 input scratch falls from 4112 to 130 MiB, quantized activations from
1028 to 32.75 MiB, queues from 128 to 64 MiB and partials from 512 to
256 MiB. A 2048-token trial reduced partial storage to 64 MiB but needed
eight launches at T=16384 and took 25.11 ms on EP2.

### vLLM-MUSA baseline

For TP=1, PCP=1 and DP=EP, vLLM-MUSA 0.1.32 disables sequence parallelism.
Use the EP group's dispatch and combine_into_output entry points. With
the default allgather_reducescatter backend, AgRsAll2AllManager selects
the DP group and PyNccl calls MCCL. This benchmark times dispatch of
prequantized activations, scales and Top-K data, the adapted K64 expert
path and BF16 reduce-scatter. It excludes the router and serving scheduler.
For multi-rank runs the harness pads requests below 32 to 32 rows.
Compare equal lengths separately when reporting small-batch speedups.

This benchmark uses the same fused activation and mapped reduction APIs
as the vLLM-MUSA FP8 Triton EP path. The default path uses K128 for the
intermediate activation. To match MegaMoE, the benchmark calls
`ops.silu_and_mul_per_block_quant` with `group_size=64`, producing eight
independent scales per 512-element row. Down uses K64 blocks with the
original K128 weight scales repeated across adjacent K64 slices.
`ops.moe_sum(partials, output, ids, expert_map)` excludes nonlocal routes.
The benchmark requires both operators and provides no eager fallback.

With an unlimited startup stack on S5000, MCCL 2.30.4 topology search can
hit an inaccessible mapping immediately below the main stack. The multi-rank
baseline CLI re-executes the worker with an 8 MiB soft stack limit in that
case. Finite limits, the parent shell and MCCL transport settings are
unchanged. When importing the helper in a separate launcher with an
unlimited stack, set `ulimit -Ss 8192` before starting Python.
The JSON records the stack limit, backend, sequence parallelism and
selected MCCL environment overrides.

### Fused K64 baseline results on S5000

The primary speedup metric is `ratio_of_means`. For each iteration take
the longest full MoE device event across ranks. After 20 warmup iterations,
average 100 timed iterations per run, then average all runs for each
shape. Give each shape equal weight and divide the mean vLLM-MUSA latency
by the mean MegaMoE latency. The JSON field `speedup_mean` separately
reports the arithmetic mean of individual shape speedups.

| EP | Shapes | vLLM-MUSA mean (ms) | MegaMoE mean (ms) | Speedup | MegaMoE faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 53 | 2.2494 | 1.4890 | 1.511× | 47/53 |
| 4 | 53 | 3.0759 | 1.4494 | 2.122× | 50/53 |
| 8 | 53 | 4.7896 | 1.4607 | 3.279× | 51/53 |
| All | 159 | 3.3716 | 1.4664 | 2.299× | 148/159 |
| Equal input lengths | 141 | 3.6748 | 1.5502 | 2.370× | 132/141 |

These measurements use frozen Qwen3.6-35B-A3B-FP8 layer-zero inputs.
The K64 baseline ran once for EP2 and EP4 and three times for EP8.
EP8 run means varied from 4.7439 to 4.8285 ms. All three runs contribute
equally, giving 300 timed iterations per EP8 shape. MegaMoE timings come
from an earlier run of `896d7a6` on the same device IDs. Differences in
system load across runs can affect the ratios.

## Reproduction

Set `MEGAMOE_MODEL_DIR` to the layer-zero model directory and
`MEGAMOE_INPUT_ROOT` to the directory of frozen EP datasets.
Use `--transport mtshmem` with the corresponding shim and launcher for
an MT-SHMEM installation. The measurements above used the IPC default.

```sh
python benchmark/test_megamoe.py mthreads --mode performance \
  --devices 0,1 --tokens 1,16,128,512,1024,2048,16384 \
  --warmup 20 --iterations 100 --output-dir /tmp/megamoe-ep2
python benchmark/test_megamoe.py mthreads --mode correctness \
  --devices 0,1 --tokens 1,1024,8193 --verify-replay \
  --output-dir /tmp/megamoe-replay
```
