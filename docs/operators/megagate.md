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

# MegaGate on MetaX

`flaggems_vllm.megagate` fuses a BF16 gate projection with score-based expert
selection. The inputs are activations `[tokens, hidden]`, a gate weight
`[experts, hidden]` and an optional contiguous FP32 correction bias `[experts]`.
The result is a fresh pair of FP32 weights and integer IDs, both `[tokens, top_k]`.
The bias affects selection only. Equal scores use ascending expert ID.

## Eager inference and CUDA Graph replay

Create one context for a fixed device, hidden width, expert count and `GateSpec`.
Call `prepare` before sharing it with worker threads. Use the actual model's
router options, including the scale at the gate/router boundary.

```python
import torch
from flaggems_vllm import megagate
from flaggems_vllm.runtime.backend._metax.ops.megagate import GateSpec, MegaGateContext

# Example for a normalized softmax router with eight experts per token.
spec = GateSpec(top_k=8, index_dtype=torch.int32)
ctx = MegaGateContext(spec)
ctx.prepare(example_hidden_states, gate_weight.shape[0])

@torch.inference_mode()
def route(hidden_states, gate_weight):
    return megagate(hidden_states, gate_weight, spec=spec, context=ctx)
```

A call selects its workspace by the current device stream and the token count
before looking up either launcher. The original pair stays resident. Three more
pairs use a least-recently-used cache. Each pair owns its projection buffers,
split-K partial sums, arrival counters, ranking keys and launch plans. Work on
one stream runs in issue order. Work on different streams can overlap without
sharing those counters. Within one stream, compact, biased and contiguous panel
schedules use separate counter ranges. Candidate keys can reuse storage because
each call publishes them before reading them. The caller must make inputs
ready on the execution stream and order downstream consumers of the outputs.
Normal PyTorch stream lifetime rules apply to caller-owned tensors.

Warm each active pair and input layout before measuring latency. Cache misses
can allocate scratch, zero counters and compile, including after eviction.
A warmed, nonempty eager invocation issues one fused kernel.

For CUDA Graphs, prepare the context before capture. Warm the target shape,
layout and bias configuration on a side stream. During capture, MegaGate
allocates separate scratch and initializes counters in the graph pool, then
uses the Triton launcher. Evicting an eager cache entry cannot invalidate a
captured workspace. Keep the input, gate weight and captured outputs alive.
Update input values in place before replay. Each replay overwrites the same
output tensors, so copy them if you need to keep earlier results.

```python
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    route(example_hidden_states, gate_weight)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=stream):
    weights, ids = route(example_hidden_states, gate_weight)

example_hidden_states.copy_(next_hidden_states)
graph.replay()
```

The library does not automatically patch a
vLLM model, handle hash-based routing, mask padding, or remap logical expert IDs
for load balancing.

## Shared kernel implementation

All layouts use one projection loop. The tile plan controls operand order,
K-block traversal, row fragments and reuse across expert panels. Split-K
producers accumulate in FP32. The consumer sums the shards in split
order and rounds once to the configured logit type. A single producer can
finish a sigmoid tile in its own CTA without waiting on a persistent queue.

A shared bitonic network sorts and merges the eight- and ten-candidate lists.
The packed keys break score ties by ascending expert ID. The full-row and
panel consumers use the same bias handling and gather the original scores
for output. Group filtering and the exact retry for clipped FP32 keys remain
separate because their ranking rules differ.

The same last-arrival check handles split-K and panel publication. Three K
splits use four tickets, with the last numbered split taking two. When the
panel count is not a power of two, the consumer resets the counter explicitly.
Persistent schedules share a consumer loop and clear their counters on the
last CTA.

## Native component validation

The component check used vLLM 0.33.0 and the MetaX plugin with the models' gate
constructors and `router.select_experts`. Activations and gate weights were
seeded synthetic tensors. Each configuration ran at 1, 33 and 1,035 tokens with
two alternating inputs on two non-default streams. All 192 calls matched the
native IDs in slot order. Weight tolerances were `rtol=0.005, atol=0.0005` for
DeepSeek V4 and `rtol=atol=0.0002` for the remaining configurations.

| Model | Scoring | Gate logits | K | Router scale | ID dtype |
| --- | --- | --- | ---: | ---: | --- |
| DeepSeek V4 Flash, score layers | sqrtsoftplus | FP32 | 6 | 1.5 | int32 |
| DeepSeek V3.2 | sigmoid, 4 of 8 groups | BF16 | 8 | 1.0 | int32 |
| Qwen3.5 35B | softmax | BF16 | 8 | 1.0 | int32 |
| Qwen3.5 397B | softmax | BF16 | 10 | 1.0 | int32 |

The DeepSeek V3.2 decoder applies the factor 2.5 after the experts. Applying it
again in the router would scale the output twice. Keep the benchmark profiles
unchanged for historical comparisons. They request effective scale 2.5 for
DeepSeek V3.2 and int64 IDs for DeepSeek V4. Different BF16 accumulation
orders can change near-tied rankings on other inputs.

A separate downstream check passed the native and MegaGate routes into the
same `vllm_metax` BF16 `fused_experts` implementation. Each model ran in its
own process with one synthetic expert layer. Intermediate widths were 2,048,
2,048, 512 and 1,024 in table order. All 48 forward passes across two inputs,
two streams and three batch sizes per model passed. The largest relative L2
difference from the native route was 5.54e-05. The same input produced
identical expert outputs on both streams.

In an earlier check that switched models within a process, two consecutive
native router calls on the same Qwen3.5 35B single-token logits returned
different weights. This also occurred in a native-only control. The cause
is unresolved. To test MegaGate across model switches, we saved reference
routes in separate processes and verified the inputs, gate weights, bias
and logits before comparing outputs. All 192 routing calls and 48 expert
forwards passed against those references. The largest relative L2 difference
was 5.54e-05.

These checks used unquantized SiLU experts. They do not cover full checkpoints,
distributed inference, model-specific quantization, graph replay or serving
throughput.

All 155 MetaX MegaGate tests passed. The Split-K regression constructs
two distinct FP32 logits that round to the same BF16 value and checks both
the winning ID and its weight. The graph regression covers all four profiles
after eviction of the capture stream's eager workspace. A separate sweep
across 50 shapes compared two replays per shape with eager execution, once
with the original input and once with updated activations. All 100 pairs of
routing weights and IDs matched exactly.

The tests also cover alternating bias and strides,
group selection and both normalization settings for softmax with correction bias.
A separate two-thread test interleaved batch sizes of 1,
33 and 1,035 on two non-default streams. All 2,048 calls across the Python and
MACA native prepared launchers matched serial results bit for bit, including
reuse after eviction. All four archived gate/router fixtures passed.

The environment used FlagTree TLE for imports required by other operators.
MegaGate ran on MACA Triton. The model checks enabled the MetaX platform and
general plugins to preserve the native grouped router's slot order.

## Eager generation check

A test-only adapter deferred the gate projection and ran MegaGate inside the
router's `_compute_routing` method. This kept the vLLM scheduler, attention,
router postprocessing, experts and sampler in the `LLM.generate` path. Each
single-rank worker used one MoE layer with dummy BF16 weights, a 1,024-token
vocabulary and greedy sampling. The two Qwen3 MoE configurations matched the
hidden dimensions, expert counts and top-K values in the performance table.
Both used an expert intermediate width of 768. The DeepSeek V3.2 configuration
used tensor-copy MLA concatenation. The DeepSeek V4 configuration used a
score-based BF16 layer with startup JIT warmup disabled.

Each worker handled 33 and 1,035 prompt tokens, two requests of 17 and 23
tokens together, then a second 33-token prompt. Each batch ran once with the
native gate and router and twice with the same prepared MegaGate context.
Every request generated four tokens. The engine used the default stream for
these calls. The separate concurrency test above exercised non-default streams.

All 160 generated token IDs across 40 fused requests matched native generation.
On 124 of 128 routing calls, the expert IDs matched exactly and the weights
met the stated tolerances. The four discrepancies occurred on the first decode
step for a single request with the 512-expert Qwen configuration. The other
three configurations matched at every step.

In a separate instrumented 512-expert run, the native and fused paths saw
identical activations. Stable descending sort of the saved native BF16 logits
and softmax on the selected entries agreed with MegaGate on all 32 calls.
The largest absolute weight error against this calculation was
5.96e-08. The native router differed from the sort on four calls. The cause
remains unresolved. Matching generated tokens with dummy weights does not
establish native routing equivalence, checkpoint accuracy or serving performance.

## Comparison with the previous implementation

The kernel file went from 2,540 lines in `451da0f` to 2,296 in `ee456d8`.
The C550 comparison used identical inputs and the public operator timer.
Runs alternated between ABBA and BAAB by shape, where A is the previous
implementation and B is the revision. The ratio is mean A latency divided
by mean B latency. The 16 extended shapes are reported separately.

All 66 shapes matched exactly for weights and expert IDs. A further 36 cases
covered tile boundaries, strided gate weights, grouped routing and bias. Each
case used three inputs, including tied scores, with byte-identical outputs
on all 108 comparisons. The first pass produced the following timings.

| Profile | Shapes | Mean ratio | Geometric mean | Sum of old / sum of new |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek V4 Flash | 10 | 0.9992× | 0.9992× | 0.9981× |
| DeepSeek V3.2 | 10 | 1.0252× | 1.0225× | 1.0567× |
| Qwen3.5 35B · E256 | 18 | 1.0006× | 1.0006× | 0.9995× |
| Qwen3.5 397B · E512 | 12 | 0.9981× | 0.9981× | 0.9973× |
| Overall | 50 | 1.0046× | 1.0041× | 1.0219× |
| Extended shapes | 16 | 0.9988× | 0.9987× | 1.0005× |

The first pass included an unusually large ratio of 1.2556× for DeepSeek V3.2
at 12,292 tokens. Its two follow-up comparisons gave 1.0139× in aggregate.
We therefore repeated the full comparison in reverse shape order with the
opposite launch order for each shape. All 66 output pairs still matched.
Pooling the four samples per implementation and shape gives the following
ratios. The median column uses the sum of per-shape median latencies to
limit the influence of individual timing spikes.

| Shapes | First pass | Reverse pass | Pooled means | Pooled medians |
| --- | ---: | ---: | ---: | ---: |
| 50 standard | 1.0219× | 0.9992× | 1.0107× | 1.0107× |
| 16 extended | 1.0005× | 0.9995× | 1.0000× | 1.0000× |
| 49 standard excluding the 12,292-token case | 1.0000× | 0.9986× | 0.9993× | 0.9994× |

Across the two full passes, 46 of the 50 standard shapes were within 2%
of the previous implementation. The table below includes every shape that
was more than 1% slower across those passes, the 12,292-token outlier and
the extended 512-expert case at 2,049 tokens. The final check used both
launch orders again. Its timings are separate from the full-pass results.

| H | E | K | T | Two full passes | Final check |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7168 | 256 | 8 | 1028 | 0.9782× | 1.0035× |
| 7168 | 256 | 8 | 12292 | 1.1598× | 1.0101× |
| 7168 | 256 | 8 | 12372 | 0.9757× | 1.0032× |
| 2048 | 256 | 8 | 1034 | 0.9801× | 0.9764× |
| 2560 | 256 | 8 | 2049 | 0.9636× | 1.0172× |
| 1536 | 128 | 7 | 1039 | 0.9777× | 0.9574× |
| 1536 | 512 | 9 | 2049 | 0.9901× | 0.9841× |

Shared memory and warp count stayed fixed on all 66 shapes. Five single-producer
DeepSeek V3.2 cases used 87–103 CTAs, down from 208. The compiler reported
eight spills on the 512-expert cases at 4,434 and 4,435 tokens, up from zero.
Their pooled ratios were 1.0020× and 1.0015×, respectively.

## Eager and CUDA Graph operator latency

We measured MetaX MegaGate and native vLLM-MetaX Gate + Router on one MetaX
C550 with PyTorch 2.13.0+metax3.10.1.3 and Triton 3.6.0. Both implementations
used the same 50 shapes and seeded BF16 inputs. Each ratio divides native
latency by MegaGate latency within the same mode. A win means a ratio above
1. Each shape has equal weight in the arithmetic and geometric means.

Eager timing uses the repository operator timer with a 1,000 ms warmup budget
and a 100 ms measurement budget. It includes dispatch and output allocation.
Graph timing uses Triton's CUDA Graph timer with a 100 ms target and reports
the median per-call time across ten replays of a graph with repeated calls.
Capture and compilation are excluded. These measurements cover the operator
only. The two timers measure different costs.

| Model | Eager wins | Mean | Geo. mean | Min | Graph wins | Mean | Geo. mean | Min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4 Flash | 7/10 | 0.9918× | 0.9891× | 0.8562× | 3/10 | 0.9528× | 0.9503× | 0.8138× |
| DeepSeek V3.2 | 7/10 | 1.0734× | 1.0694× | 0.9246× | 4/10 | 0.9891× | 0.9806× | 0.8117× |
| Qwen3.5 35B · E256 | 7/18 | 1.0581× | 1.0383× | 0.8705× | 17/18 | 1.1174× | 1.1110× | 0.8453× |
| Qwen3.5 397B · E512 | 7/12 | 0.9795× | 0.9623× | 0.5434× | 7/12 | 0.9922× | 0.9869× | 0.7425× |
| Overall | 28/50 | 1.0290× | 1.0157× | 0.5434× | 31/50 | 1.0288× | 1.0208× | 0.7425× |

Seven shapes fell below 0.9× in each mode. Qwen3.5 397B at 2,048 tokens
had the lowest speedup in both modes. The native and MegaGate latencies were
58.560 and 107.771 µs in eager mode, and 81.528 and 109.800 µs during replay.

### Per-shape results

Latency is in microseconds. Ratios use unrounded values.

| Model | T | H | E | K | Eager native | Eager MegaGate | Speedup | Graph native | Graph MegaGate | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4 Flash | 1028 | 4096 | 256 | 6 | 60.375 | 57.403 | 1.0518× | 47.227 | 58.033 | 0.8138× |
| DeepSeek V4 Flash | 2048 | 4096 | 256 | 6 | 62.835 | 73.387 | 0.8562× | 60.341 | 68.192 | 0.8849× |
| DeepSeek V4 Flash | 3076 | 4096 | 256 | 6 | 98.351 | 91.696 | 1.0726× | 87.408 | 87.405 | 1.0000× |
| DeepSeek V4 Flash | 3805 | 4096 | 256 | 6 | 128.341 | 126.150 | 1.0174× | 116.801 | 119.521 | 0.9772× |
| DeepSeek V4 Flash | 4100 | 4096 | 256 | 6 | 110.936 | 126.636 | 0.8760× | 108.562 | 122.998 | 0.8826× |
| DeepSeek V4 Flash | 4835 | 4096 | 256 | 6 | 119.880 | 127.023 | 0.9438× | 117.737 | 125.110 | 0.9411× |
| DeepSeek V4 Flash | 7884 | 4096 | 256 | 6 | 212.921 | 204.542 | 1.0410× | 205.716 | 199.671 | 1.0303× |
| DeepSeek V4 Flash | 8221 | 4096 | 256 | 6 | 213.791 | 211.676 | 1.0100× | 201.259 | 207.045 | 0.9721× |
| DeepSeek V4 Flash | 13021 | 4096 | 256 | 6 | 253.513 | 252.665 | 1.0034× | 251.623 | 253.548 | 0.9924× |
| DeepSeek V4 Flash | 16384 | 4096 | 256 | 6 | 328.449 | 314.073 | 1.0458× | 326.240 | 315.570 | 1.0338× |
| DeepSeek V3.2 | 1028 | 7168 | 256 | 8 | 110.193 | 97.806 | 1.1266× | 73.330 | 89.876 | 0.8159× |
| DeepSeek V3.2 | 1756 | 7168 | 256 | 8 | 124.778 | 114.016 | 1.0944× | 104.909 | 112.346 | 0.9338× |
| DeepSeek V3.2 | 2048 | 7168 | 256 | 8 | 136.256 | 147.362 | 0.9246× | 114.533 | 141.106 | 0.8117× |
| DeepSeek V3.2 | 3076 | 7168 | 256 | 8 | 179.067 | 182.880 | 0.9792× | 161.081 | 176.558 | 0.9123× |
| DeepSeek V3.2 | 3805 | 7168 | 256 | 8 | 230.368 | 226.934 | 1.0151× | 210.744 | 221.606 | 0.9510× |
| DeepSeek V3.2 | 8276 | 7168 | 256 | 8 | 420.428 | 438.926 | 0.9579× | 402.261 | 437.137 | 0.9202× |
| DeepSeek V3.2 | 12292 | 7168 | 256 | 8 | 604.673 | 512.318 | 1.1803× | 591.199 | 515.533 | 1.1468× |
| DeepSeek V3.2 | 12372 | 7168 | 256 | 8 | 601.773 | 515.349 | 1.1677× | 593.276 | 520.088 | 1.1407× |
| DeepSeek V3.2 | 14305 | 7168 | 256 | 8 | 700.431 | 632.926 | 1.1067× | 688.198 | 634.909 | 1.0839× |
| DeepSeek V3.2 | 16384 | 7168 | 256 | 8 | 772.455 | 653.685 | 1.1817× | 766.499 | 652.513 | 1.1747× |
| Qwen3.5 35B · E256 | 1034 | 2048 | 256 | 8 | 44.017 | 30.286 | 1.4534× | 40.828 | 30.586 | 1.3349× |
| Qwen3.5 35B · E256 | 1035 | 2048 | 256 | 8 | 49.729 | 29.983 | 1.6586× | 35.371 | 30.148 | 1.1732× |
| Qwen3.5 35B · E256 | 1036 | 2048 | 256 | 8 | 43.697 | 30.546 | 1.4305× | 31.177 | 31.141 | 1.0012× |
| Qwen3.5 35B · E256 | 1352 | 2048 | 256 | 8 | 42.881 | 34.921 | 1.2279× | 41.338 | 35.840 | 1.1534× |
| Qwen3.5 35B · E256 | 2048 | 2048 | 256 | 8 | 43.050 | 45.992 | 0.9360× | 39.889 | 47.189 | 0.8453× |
| Qwen3.5 35B · E256 | 3104 | 2048 | 256 | 8 | 42.590 | 47.260 | 0.9012× | 53.252 | 48.709 | 1.0933× |
| Qwen3.5 35B · E256 | 4107 | 2048 | 256 | 8 | 54.622 | 62.750 | 0.8705× | 63.698 | 63.438 | 1.0041× |
| Qwen3.5 35B · E256 | 4108 | 2048 | 256 | 8 | 54.690 | 62.564 | 0.8741× | 63.741 | 63.446 | 1.0047× |
| Qwen3.5 35B · E256 | 4138 | 2048 | 256 | 8 | 54.772 | 62.590 | 0.8751× | 63.768 | 63.427 | 1.0054× |
| Qwen3.5 35B · E256 | 4434 | 2048 | 256 | 8 | 58.496 | 62.677 | 0.9333× | 68.287 | 63.629 | 1.0732× |
| Qwen3.5 35B · E256 | 4435 | 2048 | 256 | 8 | 58.121 | 62.738 | 0.9264× | 68.249 | 63.671 | 1.0719× |
| Qwen3.5 35B · E256 | 4436 | 2048 | 256 | 8 | 58.701 | 62.574 | 0.9381× | 68.310 | 63.607 | 1.0739× |
| Qwen3.5 35B · E256 | 9309 | 2048 | 256 | 8 | 107.503 | 109.488 | 0.9819× | 128.594 | 109.033 | 1.1794× |
| Qwen3.5 35B · E256 | 9330 | 2048 | 256 | 8 | 106.948 | 109.178 | 0.9796× | 128.572 | 108.607 | 1.1838× |
| Qwen3.5 35B · E256 | 11469 | 2048 | 256 | 8 | 123.745 | 119.192 | 1.0382× | 141.114 | 117.644 | 1.1995× |
| Qwen3.5 35B · E256 | 13421 | 2048 | 256 | 8 | 142.385 | 140.633 | 1.0125× | 177.513 | 139.898 | 1.2689× |
| Qwen3.5 35B · E256 | 13422 | 2048 | 256 | 8 | 142.332 | 140.716 | 1.0115× | 177.340 | 140.049 | 1.2663× |
| Qwen3.5 35B · E256 | 16384 | 2048 | 256 | 8 | 160.086 | 160.493 | 0.9975× | 188.745 | 159.919 | 1.1803× |
| Qwen3.5 397B · E512 | 1035 | 4096 | 512 | 10 | 75.446 | 72.255 | 1.0442× | 65.289 | 72.094 | 0.9056× |
| Qwen3.5 397B · E512 | 1036 | 4096 | 512 | 10 | 75.265 | 71.910 | 1.0467× | 65.336 | 71.976 | 0.9078× |
| Qwen3.5 397B · E512 | 2048 | 4096 | 512 | 10 | 58.560 | 107.771 | 0.5434× | 81.528 | 109.800 | 0.7425× |
| Qwen3.5 397B · E512 | 4107 | 4096 | 512 | 10 | 170.244 | 153.253 | 1.1109× | 159.779 | 154.757 | 1.0324× |
| Qwen3.5 397B · E512 | 4108 | 4096 | 512 | 10 | 170.652 | 153.522 | 1.1116× | 159.903 | 154.840 | 1.0327× |
| Qwen3.5 397B · E512 | 4434 | 4096 | 512 | 10 | 179.663 | 159.401 | 1.1271× | 169.920 | 161.239 | 1.0538× |
| Qwen3.5 397B · E512 | 4435 | 4096 | 512 | 10 | 180.030 | 159.511 | 1.1286× | 169.941 | 160.722 | 1.0574× |
| Qwen3.5 397B · E512 | 5240 | 4096 | 512 | 10 | 142.604 | 177.426 | 0.8037× | 177.495 | 177.733 | 0.9987× |
| Qwen3.5 397B · E512 | 8214 | 4096 | 512 | 10 | 229.272 | 215.216 | 1.0653× | 243.677 | 216.516 | 1.1254× |
| Qwen3.5 397B · E512 | 13421 | 4096 | 512 | 10 | 375.272 | 405.390 | 0.9257× | 424.767 | 405.076 | 1.0486× |
| Qwen3.5 397B · E512 | 13422 | 4096 | 512 | 10 | 375.235 | 403.674 | 0.9295× | 425.698 | 405.814 | 1.0490× |
| Qwen3.5 397B · E512 | 16384 | 4096 | 512 | 10 | 432.180 | 471.211 | 0.9172× | 453.523 | 476.195 | 0.9524× |

## Repository checks

```bash
PYTHONPATH=src python -m pytest -q tests/test_metax_megagate.py
PYTHONPATH=src python -m pytest -q -s benchmark/test_metax_megagate.py --mode operator --level comprehensive --warmup 1000 --iter 100
PYTHONPATH=src python -m pytest -q -s benchmark/test_metax_megagate.py --mode cudagraph --level comprehensive --iter 100
```
