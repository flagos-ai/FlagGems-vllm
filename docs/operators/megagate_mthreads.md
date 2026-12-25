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

# MegaGate on Moore Threads S5000

`flaggems_vllm.megagate` fuses the router projection, stable expert selection
and weight normalization in one MP31 Triton/TLE kernel. Call
`context.prepare` once per device and token count before graph capture.
The default profile is `dsv4_flash`, matching the NVIDIA Hopper backend.

```python
import flaggems_vllm

context = flaggems_vllm.create_megagate_context()
context.prepare(x, gate_weight, correction_bias)
weights, ids = flaggems_vllm.megagate(
    x, gate_weight, correction_bias, context=context
)
```

## Routing contracts

The input and gate weights are contiguous BF16 matrices. Projection uses
FP32 accumulation and rounds the logits to BF16 before computing FP32
routing scores. This matches the biased, non-hash DeepSeek V4 Flash route
in vLLM-MUSA 0.32.0, where `GateLinear(out_dtype=None)` returns BF16 logits
and the router widens them to FP32. Rounding after expert selection can
change the selected IDs. Tests include projections that tie only after
BF16 rounding.

| Profile | Hidden | Experts | Top-k | Routing | Scale | ID type |
|---|---:|---:|---:|---|---:|---|
| `dsv4_flash` | 4096 | 256 | 6 | Square root of softplus with correction bias | 1.5 | int64 |
| `dsv32` | 7168 | 256 | 8 | Sigmoid with correction bias, select 4 of 8 groups | 2.5 | int32 |
| `qwen_h2048_e256_k8` | 2048 | 256 | 8 | Softmax over selected logits | 1 | int32 |
| `qwen_h4096_e512_k10` | 4096 | 512 | 10 | Softmax over selected logits | 1 | int32 |

DeepSeek uses the FP32 correction bias for ranking only. Qwen takes no
bias. Ties favor lower indices. Each context accepts the exact token
counts listed below. The output weights are FP32.

## Operator-library benchmark

The results below were measured at commit `0fe3e544` on one MTT S5000 with MUSA 5.3, Torch-MUSA 2.13, vLLM 0.32.0+musa and FlagTree 0.7.1.dev20261207. The baseline runs vLLM GateLinear followed by the corresponding vLLM-MUSA router. Each graph replay runs one operator call. That revision alternated the baseline and candidate, taking the median of ten event samples of 100 calls each after warmup. Speedup is baseline time divided by MegaGate time. Each shape contributes equally to the arithmetic mean.

| Profile | Shapes | Graph | Eager | Graph repeat |
|---|---:|---:|---:|---:|
| DeepSeek V4 Flash | 10 | 1.084× | 0.992× | 1.085× |
| DeepSeek V3.2 | 10 | 1.001× | 1.669× | 0.998× |
| Qwen H2048 | 18 | 1.083× | 0.855× | 1.082× |
| Qwen H4096 | 12 | 1.031× | 0.941× | 1.038× |
| **All shapes** | 50 | 1.054× | 1.066× | 1.055× |

Graph and eager use seed 2026. The independent graph repeat uses seed 42. The Qwen profiles improved on average in graph mode and were slower on average in eager mode.

Four graph cases fell below 0.90× with seed 2026. They were DeepSeek V4 Flash T=16384 (0.896×), DeepSeek V3.2 T=16384 (0.815×), Qwen H4096 T=5240 (0.894×), and Qwen H4096 T=16384 (0.864×).

The [shared MegaGate benchmark](../../benchmark/test_megagate.py) now uses
`Benchmark.get_latency` for both vLLM-MUSA and MegaGate. In `kernel` mode,
Triton measures eager calls and reports the median. In `cudagraph` mode,
the library captures one call per graph and reports the mean replay latency.
`--warmup` and `--iter` set time budgets in milliseconds for `kernel` and
replay counts for `cudagraph`. The second command records the eager
results in `performance.json`.

```sh
MEGAGATE_BENCH_SEED=2026 python -m pytest -q -s benchmark/test_megagate.py --mode cudagraph
MEGAGATE_BENCH_SEED=2026 python -m pytest -q -s benchmark/test_megagate.py --level core --record json --output performance.json
MEGAGATE_BENCH_SEED=42 python -m pytest -q -s benchmark/test_megagate.py --mode cudagraph
```

## Real model-inference shapes

The 50 cases cover the `T > 512` subset of the four profiles in the pinned FlagOSTune inference shape logs. `T` is the number of token rows in an operator call, `H` is hidden size, `E` is the number of experts, and `K` is top-k. The projection inputs are `[T, H]` and `[E, H]`. The benchmark uses model-derived dimensions and seeded synthetic tensor values for operator-level timing. Both sections use the same measurements. [Shape-log collection method](https://github.com/Vincent-Xiao/FlagOSTune/blob/f4f65a7d779a0df3b017e9a80b75a7b9d651c639/README.md#L35-L53)

- **DeepSeek V4 Flash, H4096/E256/K6.** All 10 token sizes appear in matching gate projection records. [1024 workload](https://github.com/Vincent-Xiao/FlagOSTune/blob/f4f65a7d779a0df3b017e9a80b75a7b9d651c639/shape-config/DeepSeek-V4-Flash-p1024d1024.txt#L63-L92) · [4096 workload](https://github.com/Vincent-Xiao/FlagOSTune/blob/f4f65a7d779a0df3b017e9a80b75a7b9d651c639/shape-config/DeepSeek-V4-Flash-p4096d1024.txt#L63-L166)
- **DeepSeek V3.2, H7168/E256/K8.** Eight sizes appear in matching gate projections. The `T=1756` and `T=12372` dimensions come from matching grouped-topk records, using the model's gate dimensions. [T1756 record](https://github.com/Vincent-Xiao/FlagOSTune/blob/f4f65a7d779a0df3b017e9a80b75a7b9d651c639/shape-config/Deepseek-3.2-p65536d1024.txt#L656) · [T12372 record](https://github.com/Vincent-Xiao/FlagOSTune/blob/f4f65a7d779a0df3b017e9a80b75a7b9d651c639/shape-config/Deepseek-3.2-p32768d1024.txt#L684)
- **Qwen H2048, E256/K8.** All 18 sizes appear in the combined projection records of Qwen3.5-35B-A3B and Qwen3.6-35B-A3B. [Qwen3.5 example](https://github.com/Vincent-Xiao/FlagOSTune/blob/f4f65a7d779a0df3b017e9a80b75a7b9d651c639/shape-config/Qwen3.5-35B-A3B-p1024d1024.txt#L393) · [Qwen3.6 example](https://github.com/Vincent-Xiao/FlagOSTune/blob/f4f65a7d779a0df3b017e9a80b75a7b9d651c639/shape-config/Qwen3.6-35B-A3B-p1024d1024.txt#L1029)
- **Qwen H4096, E512/K10.** All 12 sizes appear in Qwen3.5-397B-A17B gate projection records. [1024 workload](https://github.com/Vincent-Xiao/FlagOSTune/blob/f4f65a7d779a0df3b017e9a80b75a7b9d651c639/shape-config/Qwen3.5-397B-A17B-p1024d1024.txt) · [4096 workload](https://github.com/Vincent-Xiao/FlagOSTune/blob/f4f65a7d779a0df3b017e9a80b75a7b9d651c639/shape-config/Qwen3.5-397B-A17B-p4096d1024.txt)

Latency columns show µs per call for seed 2026.

<details>
<summary>DeepSeek V4 Flash</summary>

| T | Graph vLLM | Graph MegaGate | Graph speedup | Eager vLLM | Eager MegaGate | Eager speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1028 | 71.90 | 66.00 | 1.089× | 91.59 | 88.11 | 1.040× |
| 2048 | 78.93 | 78.89 | 1.000× | 93.02 | 88.62 | 1.050× |
| 3076 | 86.77 | 74.98 | 1.157× | 87.61 | 88.24 | 0.993× |
| 3805 | 92.72 | 75.42 | 1.229× | 105.30 | 99.73 | 1.056× |
| 4100 | 106.41 | 96.21 | 1.106× | 89.23 | 97.63 | 0.914× |
| 4835 | 106.88 | 91.26 | 1.171× | 93.18 | 97.59 | 0.955× |
| 7884 | 151.89 | 137.92 | 1.101× | 126.27 | 117.09 | 1.078× |
| 8221 | 151.56 | 138.36 | 1.095× | 126.36 | 127.68 | 0.990× |
| 13021 | 184.60 | 185.63 | 0.994× | 156.56 | 160.98 | 0.973× |
| 16384 | 222.40 | 248.24 | 0.896× | 196.74 | 225.12 | 0.874× |

</details>

<details>
<summary>DeepSeek V3.2</summary>

| T | Graph vLLM | Graph MegaGate | Graph speedup | Eager vLLM | Eager MegaGate | Eager speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1028 | 95.99 | 94.44 | 1.016× | 216.40 | 90.15 | 2.400× |
| 1756 | 104.75 | 88.28 | 1.187× | 218.19 | 91.67 | 2.380× |
| 2048 | 109.06 | 107.56 | 1.014× | 218.18 | 91.71 | 2.379× |
| 3076 | 102.56 | 101.73 | 1.008× | 214.45 | 91.14 | 2.353× |
| 3805 | 115.38 | 105.59 | 1.093× | 212.46 | 90.97 | 2.336× |
| 8276 | 220.41 | 229.24 | 0.961× | 226.53 | 200.12 | 1.132× |
| 12292 | 254.85 | 267.81 | 0.952× | 233.10 | 243.79 | 0.956× |
| 12372 | 252.06 | 267.03 | 0.944× | 232.76 | 247.45 | 0.941× |
| 14305 | 282.87 | 277.19 | 1.020× | 255.51 | 250.23 | 1.021× |
| 16384 | 319.37 | 391.82 | 0.815× | 290.21 | 366.23 | 0.792× |

</details>

<details>
<summary>Qwen H2048</summary>

| T | Graph vLLM | Graph MegaGate | Graph speedup | Eager vLLM | Eager MegaGate | Eager speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1034 | 54.53 | 47.76 | 1.142× | 88.74 | 86.47 | 1.026× |
| 1035 | 55.37 | 48.63 | 1.139× | 87.34 | 86.31 | 1.012× |
| 1036 | 55.42 | 48.54 | 1.142× | 89.25 | 118.25 | 0.755× |
| 1352 | 57.79 | 47.84 | 1.208× | 87.42 | 117.70 | 0.743× |
| 2048 | 59.41 | 55.30 | 1.074× | 87.61 | 86.66 | 1.011× |
| 3104 | 66.30 | 53.94 | 1.229× | 87.85 | 86.32 | 1.018× |
| 4107 | 75.75 | 68.20 | 1.111× | 88.82 | 96.26 | 0.923× |
| 4108 | 75.73 | 68.19 | 1.111× | 88.04 | 126.51 | 0.696× |
| 4138 | 76.31 | 68.33 | 1.117× | 87.78 | 127.74 | 0.687× |
| 4434 | 76.16 | 68.03 | 1.119× | 88.23 | 127.67 | 0.691× |
| 4435 | 76.07 | 68.28 | 1.114× | 88.55 | 127.49 | 0.695× |
| 4436 | 76.33 | 68.43 | 1.115× | 87.38 | 126.68 | 0.690× |
| 9309 | 106.96 | 116.93 | 0.915× | 88.29 | 94.86 | 0.931× |
| 9330 | 107.00 | 115.42 | 0.927× | 94.04 | 95.10 | 0.989× |
| 11469 | 119.14 | 119.28 | 0.999× | 94.92 | 117.69 | 0.807× |
| 13421 | 125.18 | 120.43 | 1.039× | 103.62 | 114.83 | 0.902× |
| 13422 | 124.93 | 120.59 | 1.036× | 104.09 | 117.85 | 0.883× |
| 16384 | 149.51 | 157.62 | 0.949× | 127.84 | 135.92 | 0.940× |

</details>

<details>
<summary>Qwen H4096</summary>

| T | Graph vLLM | Graph MegaGate | Graph speedup | Eager vLLM | Eager MegaGate | Eager speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1035 | 91.02 | 91.72 | 0.992× | 88.21 | 86.84 | 1.016× |
| 1036 | 90.79 | 91.42 | 0.993× | 87.80 | 87.13 | 1.008× |
| 2048 | 105.90 | 107.44 | 0.986× | 88.58 | 87.45 | 1.013× |
| 4107 | 143.24 | 120.98 | 1.184× | 115.53 | 100.99 | 1.144× |
| 4108 | 144.73 | 120.46 | 1.201× | 115.56 | 131.60 | 0.878× |
| 4434 | 144.08 | 120.28 | 1.198× | 118.62 | 137.44 | 0.863× |
| 4435 | 144.37 | 120.56 | 1.197× | 118.85 | 138.01 | 0.861× |
| 5240 | 158.88 | 177.62 | 0.894× | 134.44 | 154.09 | 0.872× |
| 8214 | 208.18 | 216.49 | 0.962× | 179.57 | 192.94 | 0.931× |
| 13421 | 301.44 | 318.36 | 0.947× | 263.60 | 286.34 | 0.921× |
| 13422 | 300.86 | 316.50 | 0.951× | 262.66 | 280.79 | 0.935× |
| 16384 | 359.14 | 415.81 | 0.864× | 325.99 | 384.27 | 0.848× |

</details>

## Validation

- All 114 functional tests passed on S5000 with both the pinned MUSA 5.2 / FlagTree 0.7.0 stack and the MUSA 5.3 / FlagTree 0.7.1.dev stack. These cover exact expert IDs, weight accuracy, stable ties, rebinding, streams and graph replay.
- MUPTI recorded one kernel and zero GPU memcpy or memset activities in every prepared call across all 50 shapes on each stack.
- Stress-tested graph replay on both stacks for 12 shapes. All 710 replays per stack matched the eager outputs exactly.
- All three 50-shape benchmark runs passed on the MUSA 5.3 stack.

```sh
MEGAGATE_PROFILE_LAUNCHES=1 python -m pytest -q -s tests/test_megagate_mthreads.py tests/test_megagate_mthreads_launches.py
```
