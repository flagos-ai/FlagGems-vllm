# MetaX C550 FA2 W8A8 INT8 validation, 2026-12-12

The public `flash_attn_varlen_func` entry accepts INT8 Q/K/V and FP32 descales. The default output is BF16, with caller-supplied FP16/BF16 buffers and optional FP32 LSE supported. This update targets forward FA2. It does not extend the dtype matrix, unsupported modes or backward support.

## What changed

- Keep the probability residual when cancellation is possible. The device-side bound uses the value scale and actual key length, with the same 0.01 threshold. Use highest FP32 matmul precision only inside the reference calculation. For a single visible key, account for the BF16 store of V. The main tests keep output absolute tolerance 0.025 and LSE absolute tolerance 0.00002.
- Keep empty-partition skipping, the single-key V path, short decode scheduling, residual-head flags, the mixed short-query split, head ordering and guarded BM64 short prefill from the [November snapshot](../metax_fa2_w8a8_20261122/README.md).
- Extend streaming PV to eligible packed D256 mixed main tiles with broadcast V scales. Load V in two D128 slices with FP32 accumulation in MMA order. Keep the compensated path separate.
- Cache up to 512 validated launch configurations for eligible paged D256 split decode with default output and no LSE. Check input constraints on every call. Pass device pointers, lengths, page tables and fresh buffers at execution. Split workspace stays within 256 MiB.
- Use the tuned schedule for native MetaX Triton 3.6.0+metax3.9.* and the validated FlagTree MetaX 0.7.1.dev20261209 build. Other compiler builds retain the general dispatch. No new tuning keys, package requirements, benchmark changes or NVIDIA tuning changes.

## Measurement

C550, MACA 3.10.1.11, vLLM 0.30.0, Torch 2.10.0+metax3.9.0.8, FlagTree MetaX 0.7.1.dev20261209, flag-gems 5.5.0.dev20261206, native MetaX flash-attn 2.6.3+metax3.9.0.8torch2.10. Image `harbor.baai.ac.cn/flaggems/vllm0.30.0-metax-c550-maca3.10.1.11:20261211-a26adef1`. Local execution of optest revision `204ad8a`.

```bash
flagos-optest --gpus all --ops flash_attn_varlen_func_w8a8 \
    --base-data "$OPTEST/data/op_vllm_perf_baseline.json" \
    --timeout 1800 --dump-output --output-dir "$RESULTS/optest"
PYTHONHASHSEED=0 python tools/benchmark_metax_int8_real_shapes_steady.py \
    --shapes "$CAPTURE/shapes.json" --output "$RESULTS/forward" \
    --timing event --batches 6 --repeat 2 --warmup 4
```

Capture SHA256 `543386162d804b4f142a2b385510c51303f0e5c62dced45cc60ae2b54093ee7f`. The capture supplies request lengths and invocation counts. Fixed seeds generate input values, scales and physical pages. Native BF16 FA2 receives the same inputs dequantized outside timing. One forward sweep, six alternating event batches, 20 ms target, median per shape, no graph replay. Public-entry timing includes launch overhead, packing, flags and merge. Full-output checks use `atol=rtol=0.03`. The unit tests cover LSE separately.

## optest

- Accuracy on GPU 2 passed with **668 passed, 0 failed, 361 skipped** in the operator JSON. All 837 original IDs were present. All 281 previously failing cases and all 192 additional cases passed. The same 361 cases were skipped. Pytest separately reported 14 collection skips.
- [Core benchmark](core.csv) passed with **18/18 valid latency pairs**. Arithmetic mean BF16/INT8 was **1.207286×**. The ratio of summed latencies with one invocation per shape was **0.642283×**. INT8 was faster on 9 of 18 shapes. These core timings use no captured call weights.

## Real-shape replay

[Per-shape timings](real562.csv). BF16/INT8 above 1 means INT8 is faster. The weighted mean is `sum(count * BF16_us / INT8_us) / sum(count)`. The total-time ratio is `sum(count * BF16_us) / sum(count * INT8_us)`. Neither is model throughput.

| Workload | Shapes | Calls | Weighted mean | Total-time ratio | Faster INT8 shapes |
|---|---:|---:|---:|---:|---:|
| All | 562 | 14,420 | 0.926732× | 0.824298× | 87 |
| Single request | 20 | 990 | 0.801090× | 0.855080× | 1 |
| Multi-request decode | 208 | 8,320 | 1.027595× | 0.927566× | 81 |
| Multi-request mixed/prefill | 334 | 5,110 | 0.786851× | 0.816785× | 5 |

All 562 output checks passed. Maximum absolute difference was 0.015625. Weighted total times were 111.068 s for BF16 and 134.742 s for INT8. Overall INT8 remains slower than native BF16, especially on mixed/prefill. This run does not meet the historical 1.3× target.

## Incremental effects

[Paired timings](paired180.csv) from a separate run on GPU 5. The control uses the `ecf4fea` direct kernel, the current compiler gate and main-branch compatibility changes, without the new decode cache. The candidate uses both changes. Both use the same tuned schedule. The two paths are disjoint. For each shape we compared both public INT8 calls and native BF16 on identical tensors, covering all six orders in six Event batches. These subset comparisons isolate increments and cannot be added to the full replay result on GPU 6.

| Path | Shapes / calls | Weighted INT8 before → after | Total before / after | Faster shapes |
|---|---:|---:|---:|---:|
| Paged split decode | 106 / 4,240 | 111.27 → 93.37 µs | 1.191717× | 105 |
| D256 mixed PV | 74 / 1,900 | 46.135 → 44.480 ms | 1.037199× | 72 |

The two INT8 outputs were bitwise identical on all 180 inputs and both passed the BF16 check. The cache was hit for 104 multi-request and two single-request decode shapes. In this sweep, indices 110, 278 and 315 were slightly slower (less than 2% each). Individual differences this small may be timing noise.

Earlier C550 profiling attributed the decode overhead primarily to host dispatch. The PV change reduces live V conversion state. Long-KV prefetch and two-stage pipeline variants, explicit compiler layout hints and a smaller empty-split grid did not show consistent improvements in earlier trials and are excluded. No local compiler patch is required.

## Production audit

The launcher uses Torch for dtype/device metadata and buffer allocation. `torch.empty` allocates outputs, LSE, split buffers and flags. `torch.empty_strided` allocates packed KV. All `.to(...)` calls in the modified direct kernels are Triton casts. No Torch compute fallback or external library call was added to the INT8 path. The THead change only guards the optional AIU import when loading shared attention helpers.
