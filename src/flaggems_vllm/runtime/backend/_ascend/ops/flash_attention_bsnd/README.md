# Ascend BSND FlashAttention (`flash_attention_bsnd`)

Ascend 910C optimized BSND FlashAttention implementations built on FlagTree Triton/TLE, automatically registered on Ascend via `flaggems_vllm.flash_attention_bsnd` and `flaggems_vllm.flash_attention_forward`.

## Implementations

| `impl` | Source | Precision / Design | Supported Dtype | Recommended Use |
|---|---|---|---|---|
| `pure_tle` | `pure_tle.py` | 100% pure Triton/TLE (zero custom C++), decoupled Cube/Vector pipeline (`BM=128, BS=512`), FP32 Softmax | `bf16`, `fp16` | Pure-Triton baseline, `fp16` inputs, or environments without CANN raw template headers |
| `cann_fp32` | `cann_fp32.py` + `kernels/fa_{cube,vec}_fp32.cpp` | Persistent Cube/Vector AscendC primitives (`BM=128, BS=512`), full FP32 `SCORES` & online Softmax, BF16 `Q/K/V/P/O` | `bf16` | High-precision / large-logit scenarios where FP16 score range (`±65504`) could saturate |
| `cann_fp16_bm256` | `cann_fp16_bm256.py` + `kernels/fa_{cube,vec}_fp16_bm256.cpp` | Persistent `BM=256` (`2×128` Q-tiles sharing K/V in 480 KB L1), contiguous `[4,128,128]` FP16 `SCORES/PROBS`, zero-conversion `VM=32` FP16 Softmax, FP16 `V` | `bf16` | Default fastest path on Ascend 910C (`auto` selects this for `bf16` when CANN raw is available) |

All three implementations support:
- Layout: BSND `(B, Sq, Hq, 128)` / `(B, Skv, Hkv, 128)` with GQA (`Hq % Hkv == 0`) and non-contiguous BSND views (`stride(-1) == 1`)
- Non-causal and bottom-right causal masking (`causal=True`, with wave-folded 24-core load balancing)
- Optional per-head `learnable_sink` of shape `(Hq,)`
- Optional exact FP32 log-sum-exp output (`return_lse=True`, shape `(B, Hq, Sq)`)

## Routing & Environment Variables

- **Top-level APIs** (auto-routed on Ascend via `_ascend/ops/__init__.py` and `SpecOpRegistrar`):
  - `flaggems_vllm.flash_attention_bsnd(q, k, v, learnable_sink=None, scale=None, causal=False, impl="auto", return_lse=False)`
  - `flaggems_vllm.flash_attention_forward(...)` (routes eligible `D=128` BSND calls here; delegates other shapes/features to the generic Triton `flaggems_vllm.ops.attention.flash_attention_forward`)
- **`FLAGGEMS_ASCEND_FA_BSND_IMPL`**: overrides `impl="auto"` with `pure_tle`, `cann_fp32`, or `cann_fp16_bm256`.
- **`TLE_CANN_TEMPLATE_INCLUDE`**: optional override for AscendNPU-IR `Template/include` (containing `Utils.h`). Auto-detected from editable `triton` or sibling `FlagTree` checkouts; when unavailable, `impl="auto"` falls back to `pure_tle`.

## Quick Commands

```bash
# 运行精度测试
pytest tests/test_flash_attention_bsnd.py -v

# 运行性能对比（可导出 CSV）
PYTHONPATH=src python3 benchmark/bench_flash_attention_bsnd.py \
  --seqlen 4096,16384,32768,57619 --causal both --sink 1 --csv fa_bsnd_bench.csv

# 通过环境变量指定默认实现（pure_tle / cann_fp32 / cann_fp16_bm256）
FLAGGEMS_ASCEND_FA_BSND_IMPL=cann_fp32 python3 ...
```

## Reference Performance (Ascend 910C, B=1, Hq=Hkv=3, D=128, BF16, `sink=1`)

| Mode | SeqLen | AscendC FIA | `pure_tle` | `cann_fp32` | `cann_fp16_bm256` |
|---|---|---|---|---|---|
| Non-Causal | 16384 | 2.477 ms (166.5 T) | 3.156 ms (0.785×) | 2.522 ms (0.982×) | **1.875 ms (219.9 T, 1.321×)** |
| Non-Causal | 32768 | 9.497 ms (173.7 T) | 11.703 ms (0.811×) | 9.358 ms (1.015×) | **6.730 ms (245.0 T, 1.411×)** |
| Non-Causal | 57619 | 29.361 ms (173.7 T) | 36.082 ms (0.814×) | 29.041 ms (1.011×) | **22.691 ms (224.7 T, 1.294×)** |
| Causal | 32768 | 5.044 ms (163.5 T) | 6.245 ms (0.808×) | 5.808 ms (0.868×) | **5.263 ms (156.7 T, 0.958×)** |
| Causal | 57619 | 14.975 ms (170.3 T) | 18.720 ms (0.800×) | 16.397 ms (0.913×) | **13.612 ms (187.3 T, 1.100×)** |
