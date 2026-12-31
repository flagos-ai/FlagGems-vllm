# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Standalone benchmark: Ascend BSND FlashAttention vs AscendC FIA.

Compares the three Ascend BSND implementations exported by
``flaggems_vllm.flash_attention_bsnd`` (``pure_tle``, ``cann_fp32``,
``cann_fp16_bm256``) against ``torch_npu.npu_fused_infer_attention_score_v2``
across sequence lengths, causal modes, and optional learnable_sink.

Usage:
    PYTHONPATH=src python3 benchmark/bench_flash_attention_bsnd.py
    PYTHONPATH=src python3 benchmark/bench_flash_attention_bsnd.py \\
        --seqlen 4096,16384,32768,57619 --causal both --csv fa_bsnd_bench.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
from typing import Optional

import torch
import torch_npu  # noqa: F401

import flaggems_vllm

_HERE = os.path.dirname(os.path.abspath(__file__))
_ALL_IMPLS = ("pure_tle", "cann_fp32", "cann_fp16_bm256")


def _build_causal_mask_2048(device: torch.device) -> torch.Tensor:
    return torch.triu(
        torch.ones((2048, 2048), dtype=torch.bool, device=device), diagonal=1
    )


def _run_fia_baseline(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: Optional[torch.Tensor],
    scale: float,
    causal: bool,
    causal_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    _, _, hq, _ = q.shape
    _, _, hkv, _ = k.shape
    kwargs = dict(
        num_query_heads=hq,
        num_key_value_heads=hkv,
        input_layout="BSND",
        softmax_scale=scale,
        sparse_mode=3 if causal else 0,
    )
    if causal:
        kwargs["atten_mask"] = causal_mask
    if sink is not None:
        kwargs["learnable_sink"] = sink
    out, _ = torch_npu.npu_fused_infer_attention_score_v2(q, k, v, **kwargs)
    return out


def _bench_npu_ms(fn, warmup: int, rep: int) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()

    times: list[float] = []
    for _ in range(rep):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _compute_tflops(
    b: int, sq: int, skv: int, hq: int, d: int, causal: bool, ms: float
) -> float:
    flops = 4.0 * b * hq * sq * skv * d
    if causal and sq == skv:
        flops *= 0.5
    return flops / (ms * 1e-3) / 1e12


def _compare_with_fia(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    a = actual.float()
    r = ref.float()
    max_abs = (a - r).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(
        a.reshape(-1), r.reshape(-1), dim=0
    ).item()
    return cos, max_abs


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Ascend BSND FlashAttention vs AscendC FIA."
    )
    parser.add_argument(
        "--impl",
        type=str,
        default="all",
        help="Comma-separated impls: all, pure_tle, cann_fp32, cann_fp16_bm256",
    )
    parser.add_argument(
        "--causal",
        type=str,
        default="both",
        choices=("both", "0", "1"),
        help="Run non-causal (0), causal (1), or both.",
    )
    parser.add_argument(
        "--sink",
        type=str,
        default="1",
        choices=("0", "1", "both"),
        help="Whether to attach learnable_sink.",
    )
    parser.add_argument(
        "--seqlen",
        type=str,
        default="4096,16384,32768,57619",
        help="Comma-separated sequence lengths (Sq == Skv).",
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--hq", type=int, default=3)
    parser.add_argument("--hkv", type=int, default=3)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=("bf16", "fp16"),
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rep", type=int, default=30)
    parser.add_argument("--no-check", action="store_true")
    parser.add_argument("--csv", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    device = torch.device(flaggems_vllm.device)

    if args.impl == "all":
        impls = list(_ALL_IMPLS) if dtype == torch.bfloat16 else ["pure_tle"]
    else:
        impls = [x.strip() for x in args.impl.split(",") if x.strip()]

    causal_modes = [False, True] if args.causal == "both" else [args.causal == "1"]
    sink_modes = [False, True] if args.sink == "both" else [args.sink == "1"]
    seqlens = [int(x.strip()) for x in args.seqlen.split(",") if x.strip()]
    d = 128
    scale = 1.0 / math.sqrt(d)
    causal_mask = _build_causal_mask_2048(device)

    rows: list[dict[str, object]] = []
    header = (
        f"{'mode':<11} {'sink':<4} {'S':>6} {'impl':<16} "
        f"{'ms':>8} {'TFLOPS':>8} {'vs_FIA':>8} {'cos':>9} {'max_abs':>9}"
    )
    print(header)
    print("-" * len(header))

    for causal in causal_modes:
        mode_name = "causal" if causal else "non-causal"
        for use_sink in sink_modes:
            for seqlen in seqlens:
                torch.manual_seed(42)
                q = torch.randn(
                    (args.batch, seqlen, args.hq, d), device=device, dtype=dtype
                )
                k = torch.randn(
                    (args.batch, seqlen, args.hkv, d), device=device, dtype=dtype
                )
                v = torch.randn(
                    (args.batch, seqlen, args.hkv, d), device=device, dtype=dtype
                )
                sink = (
                    torch.randn((args.hq,), device=device, dtype=dtype)
                    if use_sink
                    else None
                )

                def _fia_fn():
                    return _run_fia_baseline(q, k, v, sink, scale, causal, causal_mask)

                fia_out = _fia_fn()
                fia_ms = _bench_npu_ms(_fia_fn, args.warmup, args.rep)
                fia_tflops = _compute_tflops(
                    args.batch, seqlen, seqlen, args.hq, d, causal, fia_ms
                )
                print(
                    f"{mode_name:<11} {int(use_sink):<4} {seqlen:>6} "
                    f"{'ascendc_fia':<16} "
                    f"{fia_ms:>8.3f} {fia_tflops:>8.1f} {'1.000x':>8} "
                    f"{'-':>9} {'-':>9}"
                )
                rows.append(
                    {
                        "mode": mode_name,
                        "sink": int(use_sink),
                        "B": args.batch,
                        "S": seqlen,
                        "Hq": args.hq,
                        "Hkv": args.hkv,
                        "D": d,
                        "dtype": args.dtype,
                        "impl": "ascendc_fia",
                        "ms": round(fia_ms, 4),
                        "tflops": round(fia_tflops, 2),
                        "speedup_vs_fia": 1.0,
                        "cos": "",
                        "max_abs": "",
                    }
                )

                for impl in impls:

                    def _op_fn(impl_name=impl):
                        return flaggems_vllm.flash_attention_bsnd(
                            q,
                            k,
                            v,
                            learnable_sink=sink,
                            scale=scale,
                            causal=causal,
                            impl=impl_name,
                        )

                    try:
                        out = _op_fn()
                    except NotImplementedError as exc:
                        print(
                            f"{mode_name:<11} {int(use_sink):<4} {seqlen:>6} "
                            f"{impl:<16} SKIP ({exc})"
                        )
                        continue

                    ms = _bench_npu_ms(_op_fn, args.warmup, args.rep)
                    tflops = _compute_tflops(
                        args.batch, seqlen, seqlen, args.hq, d, causal, ms
                    )
                    speedup = fia_ms / ms
                    if args.no_check:
                        cos_s, max_s = "-", "-"
                        cos_v, max_v = "", ""
                    else:
                        cos, max_abs = _compare_with_fia(out, fia_out)
                        cos_s, max_s = f"{cos:.6f}", f"{max_abs:.5f}"
                        cos_v, max_v = round(cos, 6), round(max_abs, 6)

                    print(
                        f"{mode_name:<11} {int(use_sink):<4} {seqlen:>6} {impl:<16} "
                        f"{ms:>8.3f} {tflops:>8.1f} {speedup:>7.3f}x "
                        f"{cos_s:>9} {max_s:>9}"
                    )
                    rows.append(
                        {
                            "mode": mode_name,
                            "sink": int(use_sink),
                            "B": args.batch,
                            "S": seqlen,
                            "Hq": args.hq,
                            "Hkv": args.hkv,
                            "D": d,
                            "dtype": args.dtype,
                            "impl": impl,
                            "ms": round(ms, 4),
                            "tflops": round(tflops, 2),
                            "speedup_vs_fia": round(speedup, 4),
                            "cos": cos_v,
                            "max_abs": max_v,
                        }
                    )

    if args.csv:
        csv_path = (
            args.csv if os.path.isabs(args.csv) else os.path.join(_HERE, args.csv)
        )
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved CSV to {csv_path}")


if __name__ == "__main__":
    main()
