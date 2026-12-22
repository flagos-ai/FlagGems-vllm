# MetaX C550 FA2 W8A8 INT8 replay

[measurements.csv](measurements.csv) contains 2,248 rows from four complete replays of [July-h5kf3/FlagGems-vllm#33 at 1338cec1](https://github.com/July-h5kf3/FlagGems-vllm/commit/1338cec176f5f932804a09a6a9a9095ea111cdd3). Each group contains the same 562 D256 shapes and 14,420 recorded invocations. The port in #1201 uses the same three TLE kernel modules and keeps #1201's earlier tuned fallback. The v030 row measures the source PR's fallback only.

| CSV environment | vLLM | FlagTree MetaX | BF16 FA2 entry | INT8 path | Weighted mean | Total time ratio | Faster |
|---|---|---|---|---|---:|---:|---:|
| v032 | 0.32.0+flagos | 0.7.1.dev20261215 | Native | TLE | 1.83391× | 1.53099× | 549/562 |
| ft1215 | 0.30.0 | 0.7.1.dev20261215 | Native | TLE | 1.77424× | 1.58299× | 549/562 |
| via032 | 0.32.0+flagos | 0.7.1.dev20261215 | vLLM | TLE | 2.43234× | 1.54199× | 560/562 |
| v030 | 0.30.0 | 0.7.1.dev20261209 | Native | Original #33 fallback | 0.50051× | 0.17927× | 59/562 |

The vLLM 0.32 image was `harbor.baai.ac.cn/flaggems/vllm0.32.0-metax-c550-maca3.10.1.11:20261216-92a8fadd` with Torch `2.10.0+metax3.10.3.3` and flash-attn `2.6.3+metax3.10.3.3torch2.10`. Both runs used GPU 5. The 0.30 image was `harbor.baai.ac.cn/flaggems/vllm0.30.0-metax-c550-maca3.10.1.11:20261209-ea1d2e18` with Torch `2.10.0+metax3.9.0.8` and the compatible flash-attn `2.6.3+metax3.9.0.8torch2.10` in place of the incompatible Torch 2.13 build. The ft1215 run loaded the compiler from the 0.32 image on GPU 1. The v030 run used GPU 6. Device and CPU placement vary across these runs.

## Replay and accuracy

- Input file `flash_attn_varlen_func_w8a8_fp8__int8/shapes.json` has SHA-256 `543386162d804b4f142a2b385510c51303f0e5c62dced45cc60ae2b54093ee7f`. Zero-based indices preserve file order. Dimensions, actual per-request query and KV lengths and counts come from the capture. The page map, INT8 Q/K/V and per-head FP32 scales use seed `20261015 + index`. BF16 receives the same values dequantized before timing.
- Native BF16 uses `flash_attn.flash_attn_interface.flash_attn_varlen_func` with prepared cumulative KV lengths. The vLLM wrapper accepts `seqused_k` and builds cumulative lengths in the timed region with FA2 selected. The INT8 side uses the public FlagGems-vllm entry. Four warmups precede six alternating GPU-event batches per shape, targeting 20 ms with at least two calls per batch. Latencies are medians in microseconds, with CUDA Graph disabled.
- For each environment, compute `speedup = bf16_us / pr33_us`, then `sum(count * speedup) / sum(count)`. The total time ratio is `sum(count * bf16_us) / sum(count * pr33_us)`. Both include every shape and describe operator performance only.
- The CSV reports the dispatched path, maximum absolute error and element counts exceeding `0.03 + 0.03 * abs(BF16)` and `0.15 + 0.01 * abs(BF16)`. Each TLE run dispatched 213 decode and 349 prefill shapes. All 562 passed the second check. The first check flagged 60 elements across 15 shapes, with a maximum absolute error of 0.0546875. The original #33 fallback passed both checks on all shapes. These BF16 replay comparisons are separate from the FP32 reference tests.
