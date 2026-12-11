# BW1101 FP8 MegaMoE

The Hygon backend exports `flaggems_vllm.megamoe_fp8`,
`flaggems_vllm.HygonFP8MegaMoEWorkspace`, and
`flaggems_vllm.HygonFP8MegaMoELocalScratchPool`. The operator implements a
single lock-free persistent Triton/TLE kernel targeting one BW1101 node with
eight `gfx938` devices, 48 contiguous physical experts per rank (384 global
experts), 5,120 hidden channels, 2,304 intermediate channels, and six routes
per token. All ranks use the same fixed bucket of 1–1,024 rows and a SwiGLU
clamp of 10. Initialize the EP8 process group and select the local device
before creating a workspace.

## Quick start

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

## Architecture: single lock-free persistent kernel (Eager & HIP Graph)

`HygonFP8MegaMoEWorkspace` runs one fused persistent kernel (`_p1020_fp8_megamoe`)
plus one input-preparation kernel (`_bw_prepare_bitmaps` for compact buckets
`tokens * 6 <= 256` and `_bw_prepare_routed` otherwise) via ordinary HIP
launches (`launch_cooperative_grid=False`):

- **Dynamic CTA role claiming** assigns interleaved Dispatch producers and W1
  consumers via device-side atomic tickets so forward progress never depends on
  100% CTA grid co-residency on 64-CU `gfx938`.
- **Weave per-token arrival-driven combine** counts remote W2 partial arrivals
  per `(parity, token)` and dispatches dynamic H-sliced combine work as soon as
  a token completes, removing full-grid barriers and the tail all-rank barrier.
- **GC-MoE even/odd parity double buffering** (`epoch & 1`) isolates consecutive
  epochs across `send_counts`, `route_bits`, `route_inbox`, and `token_arrived`,
  enabling zero-host-reset HIP Graph capture and replay alongside Eager prefill
  with zero deployment serialization glue (no `GPU_MAX_HW_QUEUES=1` and no
  `forward_mega_moe` override).
- **`warmup()` collective stream alignment** compiles the exact launcher
  specialization and executes `torch.cuda.synchronize(self.device)` +
  `dist.barrier(group=...)` before returning.

## Numerical contract for `output_scale`

`megamoe_fp8(..., output_scale=s)` fuses post-combine scaling to avoid an extra
`y.mul_(s)` kernel launch. Its numerical semantics are **bitwise identical** to
`megamoe_fp8(..., output_scale=1.0).mul_(s)`:

```python
if OUTPUT_SCALE != 1.0:
    acc = acc.to(tl.bfloat16).to(tl.float32) * OUTPUT_SCALE
tl.store(output + row * H + cols, acc, cols < H)
```

This matches the installed `deepgemm.mega.fp8_mega_moe` +
`y.mul_(routed_scaling_factor)` serving path. Callers that require
SM90/SM100-style single FP32 rounding (`bf16(acc_fp32 * s)`) should pre-multiply
`routed_scaling_factor` into FP32 `topk_weights` and pass `output_scale=1.0`.

## Weight layout and memory management

- **Single universal W2 layout**: both `prepare_weights()` and
  `prepare_weights_in_place()` pack zero-pitch MM16 W1 (12-D) and a single 5-D
  compact N-major W2 (`[48, 40, 18, 128, 128]`), eliminating duplicate W2
  copies (-540 MiB/rank/layer) and sharing one `HygonFP8MegaMoEWeights` object
  across all buckets `1..1024`.
- **In-place packing + shared scratch pool**: for multi-layer serving, allocate
  one `HygonFP8MegaMoELocalScratchPool(max_tokens, device=device)` across
  mutually exclusive prefill and decode buckets and call
  `workspace.prepare_weights_in_place(w1, w1_scale, w2, w2_scale, scratch=buf)`
  with a single ~22.5 MiB reusable temporary buffer (0 MiB net weight spike).
- **Phase-trimmed default scratch**: sparse buckets (`tokens <= 103`,
  `GROUP == 128`) fuse W1 and intermediate FP8 quantization in registers and do
  not allocate `activation` or `w1_piece_peaks` scratch; compact decode buckets
  (`tokens <= 96`, `M == 16`) compute W2 scale ratios on the fly from `a2_scale`
  and do not allocate `activation_peaks`.

### Single-rank VRAM profile on 148 (8×BW1101 `gfx938`)

| Mode / Bucket | Workspace PyTorch VRAM | Packed Weights Resident | Extra Prepare Temp | Total (Workspace + Weights) |
|---|---:|---:|---:|---:|
| Default `HygonFP8MegaMoEWorkspace(32)` + `prepare_weights()` | 25.86 MiB | 1,621.78 MiB | 1,620.00 MiB (transient) | 1,647.64 MiB |
| Default `HygonFP8MegaMoEWorkspace(1024)` + `prepare_weights()` | 212.88 MiB | 1,621.78 MiB | 1,620.00 MiB (transient) | 1,834.65 MiB |
| `LocalScratchPool(32)` + `prepare_weights_in_place()` (`T=32`) | 26.03 MiB (pool 25.83 MiB) | 1,621.78 MiB | 0.00 MiB net | 1,647.79 MiB |
| `LocalScratchPool(1024)` + `prepare_weights_in_place()` (`T=1024`) | 212.83 MiB (pool 212.73 MiB) | 1,621.78 MiB | 0.00 MiB net | 1,834.60 MiB |

## Validation and 148 EP8 measurements

Run the test and benchmark suites with `AMDGCN_USE_BUFFER_OPS=0`:

```bash
AMDGCN_USE_BUFFER_OPS=0 python -m pytest -s tests/test_megamoe_fp8_hygon.py
AMDGCN_USE_BUFFER_OPS=0 python -m pytest -s benchmark/test_megamoe_fp8_hygon.py -k ep8
```

### Paired single-operator latency on 148 EP8 (slowest rank P50, 12 rounds × 8 repeats)

Identical fixed-seed FP8 weights, BF16 hidden states, and valid top-6 routes;
Decode buckets `[8, 16, 24, 32]` timed under HIP Graph replay and Prefill
buckets `[256, 512, 1024]` timed in Eager mode against installed DeepGEMM:

| Bucket (Mode) | `megamoe_fp8` (ms) | Installed DeepGEMM (ms) | Speedup vs DeepGEMM | Sync Status |
|---|---:|---:|---:|---|
| `T=8` (Graph) | 0.795 | 1.058 | 1.332× | 0 (8/8 ranks) |
| `T=16` (Graph) | 1.016 | 1.035 | 1.020× | 0 (8/8 ranks) |
| `T=24` (Graph) | 1.104 | 1.093 | 0.991× | 0 (8/8 ranks) |
| `T=32` (Graph) | 1.106 | 1.094 | 0.990× | 0 (8/8 ranks) |
| `T=256` (Eager) | 1.231 | 1.264 | 1.029× | 0 (8/8 ranks) |
| `T=512` (Eager) | 1.673 | 2.014 | 1.205× | 0 (8/8 ranks) |
| `T=1024` (Eager) | 2.454 | 2.956 | 1.204× | 0 (8/8 ranks) |

### Eight-card SGLang zero-glue end-to-end serving on 148 (DeepSeek V4.1 Flash, 95 requests)

- **Configuration**: TP8/EP8/CP8 (`--moe-a2a-backend megamoe`, Decode Full Graph
  `bs=[8, 16, 24, 32]`, Prefill Persistent Eager, `sbo_overlap_flag=True`,
  HiCache `write_through`, unset `GPU_MAX_HW_QUEUES`).
- **Completion & fidelity**: 95/95 (100%) requests succeeded, 0 zero-token
  outputs, 8/8 fail-closed rank receipts verified (`Decode cuda graph: True = 64/64`,
  `Prefill cuda graph: False = 200/200`), 4/4 Suite A long-context (1K–12K) and
  8/8 Suite B multi-turn outputs matched installed DeepGEMM token-for-token.
- **Per-rank VRAM**: steady-state max **118.97 GiB** vs installed DeepGEMM
  125.56 GiB (**-6.59 GiB/rank**); overall peak max **119.89 GiB** vs 125.79 GiB
  (**-5.90 GiB/rank**).
- **Concurrency throughput (Suite C)**: C=1 **32.10 tok/s** (TPOT 26.55 ms),
  C=8 **155.19 tok/s** (TPOT 29.67 ms), C=16 **335.48 tok/s** (TPOT 35.25 ms),
  C=24 **420.06 tok/s** (TPOT 42.69 ms), C=32 **524.06 tok/s** (TPOT 44.57 ms)
  — exceeding installed DeepGEMM across all five concurrency levels.
