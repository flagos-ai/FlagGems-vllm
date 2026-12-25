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

All 149 MegaGate tests passed. The tests cover alternating bias and strides,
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

## Eager operator latency

The comparison uses two new optimized runs on a single MetaX C550 (104 SMs),
PyTorch `2.13.0+metax3.10.1.3` and MACA Triton `3.6.0`. The native values are
the two archived vLLM-MetaX Gate + Router runs on the same hardware model.
The repository's `Benchmark.get_latency` operator timer uses a 1,000 ms warmup
budget and a 100 ms measurement budget. Timed calls include the public API,
fresh output allocation and the fused launch. Setup and compilation are
excluded. Each batch ends with a device synchronization.

Match on `(H, E, K, T)`. Divide mean native latency by mean optimized latency
for each shape. The table gives each shape equal weight. Values greater than
1 indicate faster execution. These historical comparisons do not predict
end-to-end throughput or the cost of frequent cache misses.

The measured implementation is `ee456d8`. The kernel file has SHA256
`f40cf465ab9deb71e1155d90be65f92477116af16b6e8b2f328ca09bf6373809`.
Mean speedup was 1.0654×, compared with 1.0605× for the previous measurements.
The ratio of summed native to summed optimized latencies was 1.0496×.
MegaGate was slower than native on 20 of 50 shapes. The 512-expert Qwen
profile averaged 0.9809×, with the lowest ratio at 2,048 tokens (0.5406×).
Measure the actual batch mix before enabling this operator for that workload.

| Model | Wins | Mean | Geometric mean | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4 Flash | 7/10 | 1.0551× | 1.0407× | 0.8733× | 1.5889× |
| DeepSeek V3.2 | 8/10 | 1.1657× | 1.1474× | 0.9577× | 1.8189× |
| Qwen3.5 35B · E256 | 8/18 | 1.0716× | 1.0502× | 0.8669× | 1.6672× |
| Qwen3.5 397B · E512 | 7/12 | 0.9809× | 0.9633× | 0.5406× | 1.1292× |
| Overall | 30/50 | 1.0654× | 1.0451× | 0.5406× | 1.8189× |

### Per-shape results

All latencies are in microseconds. Ratios use the unrounded values.

| Model | T | H | E | K | Historical native | Optimized 1 | Optimized 2 | Optimized mean | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4 Flash | 1028 | 4096 | 256 | 6 | 91.434 | 57.457 | 57.633 | 57.545 | 1.5889× |
| DeepSeek V4 Flash | 2048 | 4096 | 256 | 6 | 62.544 | 69.798 | 73.439 | 71.619 | 0.8733× |
| DeepSeek V4 Flash | 3076 | 4096 | 256 | 6 | 99.076 | 88.499 | 92.822 | 90.661 | 1.0928× |
| DeepSeek V4 Flash | 3805 | 4096 | 256 | 6 | 128.590 | 121.710 | 125.384 | 123.547 | 1.0408× |
| DeepSeek V4 Flash | 4100 | 4096 | 256 | 6 | 110.367 | 124.015 | 127.207 | 125.611 | 0.8786× |
| DeepSeek V4 Flash | 4835 | 4096 | 256 | 6 | 119.239 | 124.142 | 126.806 | 125.474 | 0.9503× |
| DeepSeek V4 Flash | 7884 | 4096 | 256 | 6 | 213.695 | 200.000 | 203.546 | 201.773 | 1.0591× |
| DeepSeek V4 Flash | 8221 | 4096 | 256 | 6 | 214.171 | 207.312 | 210.711 | 209.012 | 1.0247× |
| DeepSeek V4 Flash | 13021 | 4096 | 256 | 6 | 253.896 | 253.006 | 253.249 | 253.127 | 1.0030× |
| DeepSeek V4 Flash | 16384 | 4096 | 256 | 6 | 327.046 | 314.586 | 314.827 | 314.707 | 1.0392× |
| DeepSeek V3.2 | 1028 | 7168 | 256 | 8 | 172.496 | 92.452 | 97.222 | 94.837 | 1.8189× |
| DeepSeek V3.2 | 1756 | 7168 | 256 | 8 | 126.505 | 112.223 | 116.010 | 114.116 | 1.1086× |
| DeepSeek V3.2 | 2048 | 7168 | 256 | 8 | 135.428 | 120.864 | 122.318 | 121.591 | 1.1138× |
| DeepSeek V3.2 | 3076 | 7168 | 256 | 8 | 181.089 | 178.991 | 185.489 | 182.240 | 0.9937× |
| DeepSeek V3.2 | 3805 | 7168 | 256 | 8 | 229.356 | 222.902 | 228.501 | 225.702 | 1.0162× |
| DeepSeek V3.2 | 8276 | 7168 | 256 | 8 | 421.103 | 438.940 | 440.478 | 439.709 | 0.9577× |
| DeepSeek V3.2 | 12292 | 7168 | 256 | 8 | 600.414 | 509.793 | 509.493 | 509.643 | 1.1781× |
| DeepSeek V3.2 | 12372 | 7168 | 256 | 8 | 602.053 | 513.920 | 513.670 | 513.795 | 1.1718× |
| DeepSeek V3.2 | 14305 | 7168 | 256 | 8 | 700.203 | 633.404 | 631.872 | 632.638 | 1.1068× |
| DeepSeek V3.2 | 16384 | 7168 | 256 | 8 | 774.352 | 650.351 | 648.961 | 649.656 | 1.1919× |
| Qwen3.5 35B · E256 | 1034 | 2048 | 256 | 8 | 45.218 | 30.125 | 30.409 | 30.267 | 1.4940× |
| Qwen3.5 35B · E256 | 1035 | 2048 | 256 | 8 | 49.935 | 30.307 | 29.596 | 29.951 | 1.6672× |
| Qwen3.5 35B · E256 | 1036 | 2048 | 256 | 8 | 45.438 | 30.475 | 31.129 | 30.802 | 1.4752× |
| Qwen3.5 35B · E256 | 1352 | 2048 | 256 | 8 | 44.795 | 35.237 | 35.258 | 35.247 | 1.2709× |
| Qwen3.5 35B · E256 | 2048 | 2048 | 256 | 8 | 44.979 | 47.244 | 47.254 | 47.249 | 0.9520× |
| Qwen3.5 35B · E256 | 3104 | 2048 | 256 | 8 | 44.765 | 47.297 | 47.414 | 47.355 | 0.9453× |
| Qwen3.5 35B · E256 | 4107 | 2048 | 256 | 8 | 54.602 | 62.723 | 62.813 | 62.768 | 0.8699× |
| Qwen3.5 35B · E256 | 4108 | 2048 | 256 | 8 | 54.611 | 62.561 | 62.562 | 62.561 | 0.8729× |
| Qwen3.5 35B · E256 | 4138 | 2048 | 256 | 8 | 54.409 | 62.757 | 62.762 | 62.759 | 0.8669× |
| Qwen3.5 35B · E256 | 4434 | 2048 | 256 | 8 | 58.165 | 62.658 | 62.786 | 62.722 | 0.9273× |
| Qwen3.5 35B · E256 | 4435 | 2048 | 256 | 8 | 57.996 | 62.854 | 62.852 | 62.853 | 0.9227× |
| Qwen3.5 35B · E256 | 4436 | 2048 | 256 | 8 | 58.167 | 62.723 | 62.703 | 62.713 | 0.9275× |
| Qwen3.5 35B · E256 | 9309 | 2048 | 256 | 8 | 108.484 | 108.819 | 109.354 | 109.087 | 0.9945× |
| Qwen3.5 35B · E256 | 9330 | 2048 | 256 | 8 | 108.562 | 109.341 | 109.541 | 109.441 | 0.9920× |
| Qwen3.5 35B · E256 | 11469 | 2048 | 256 | 8 | 123.561 | 117.269 | 117.314 | 117.292 | 1.0534× |
| Qwen3.5 35B · E256 | 13421 | 2048 | 256 | 8 | 143.697 | 141.435 | 139.752 | 140.593 | 1.0221× |
| Qwen3.5 35B · E256 | 13422 | 2048 | 256 | 8 | 143.637 | 139.629 | 139.269 | 139.449 | 1.0300× |
| Qwen3.5 35B · E256 | 16384 | 2048 | 256 | 8 | 161.705 | 160.923 | 160.636 | 160.780 | 1.0058× |
| Qwen3.5 397B · E512 | 1035 | 4096 | 512 | 10 | 75.796 | 71.435 | 71.327 | 71.381 | 1.0618× |
| Qwen3.5 397B · E512 | 1036 | 4096 | 512 | 10 | 76.008 | 72.225 | 71.744 | 71.985 | 1.0559× |
| Qwen3.5 397B · E512 | 2048 | 4096 | 512 | 10 | 58.193 | 107.668 | 107.631 | 107.650 | 0.5406× |
| Qwen3.5 397B · E512 | 4107 | 4096 | 512 | 10 | 171.075 | 153.531 | 153.538 | 153.534 | 1.1142× |
| Qwen3.5 397B · E512 | 4108 | 4096 | 512 | 10 | 170.735 | 154.068 | 154.147 | 154.107 | 1.1079× |
| Qwen3.5 397B · E512 | 4434 | 4096 | 512 | 10 | 179.745 | 159.047 | 159.732 | 159.389 | 1.1277× |
| Qwen3.5 397B · E512 | 4435 | 4096 | 512 | 10 | 180.142 | 159.551 | 159.502 | 159.526 | 1.1292× |
| Qwen3.5 397B · E512 | 5240 | 4096 | 512 | 10 | 142.497 | 177.233 | 176.981 | 177.107 | 0.8046× |
| Qwen3.5 397B · E512 | 8214 | 4096 | 512 | 10 | 230.393 | 215.468 | 215.282 | 215.375 | 1.0697× |
| Qwen3.5 397B · E512 | 13421 | 4096 | 512 | 10 | 373.939 | 403.344 | 405.964 | 404.654 | 0.9241× |
| Qwen3.5 397B · E512 | 13422 | 4096 | 512 | 10 | 374.440 | 402.871 | 402.816 | 402.844 | 0.9295× |
| Qwen3.5 397B · E512 | 16384 | 4096 | 512 | 10 | 432.461 | 474.090 | 480.510 | 477.300 | 0.9061× |

## Repository checks

```bash
PYTHONPATH=src python -m pytest -q tests/test_megagate.py
PYTHONPATH=src python -m pytest -q -s benchmark/test_megagate.py --mode operator --level core
PYTHONPATH=src python -m pytest -q -s benchmark/test_megagate.py --mode operator --level comprehensive
```

The standard benchmark remeasures both operators. To reproduce the historical
comparison, retain the archived native values and use only the new optimized
latencies from two comprehensive runs.
