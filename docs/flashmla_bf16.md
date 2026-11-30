# T-Head BF16 sparse FlashMLA decode

This implementation extends the registered T-Head `flash_mla_with_kvcache`
entry on top of the FP8 implementation merged in PR #911. It does not quantize
the KV cache. The generic entry and the existing MODEL1/V32 FP8 kernels retain
their upstream behavior.

## Supported interface

| Argument | Supported contract |
| --- | --- |
| `q` | BF16, contiguous `[B, 1, 64, 576]`, `B > 0` |
| `k_cache` | BF16 `[pages, 64, 1, 576]`; contiguous tokens, optional page padding |
| `indices` | INT32, contiguous `[B, 1, 2048]`, same device as Q |
| `head_dim_v` | 512 |
| `is_fp8_kvcache`, `causal` | Both `False` |
| `attn_sink` | Optional contiguous FP32 `[64]` |
| `out` | Optional contiguous BF16 `[B, 1, 64, 512]`, no input aliasing |
| Output LSE | FP32 `[B, 64, 1]`, natural logarithm |

Dynamic `topk_length`, extra KV/indices, caller-provided `num_splits`, other
shapes, and autograd inputs are unsupported. They raise before entering a
kernel. `scale_fmt` applies only to the existing FP8 routes and is ignored for
BF16. Supply the model's actual softmax scale (GLM-5.2 uses `0.0625`).

Call the registered package export, not the generic implementation module:

```python
import flaggems_vllm
from flaggems_vllm.ops.flash_mla_with_kvcache import get_mla_metadata

metadata, _ = get_mla_metadata()
out, lse = flaggems_vllm.flash_mla_with_kvcache(
    q, kv, None, None, 512, metadata,
    softmax_scale=0.0625, causal=False, is_fp8_kvcache=False,
    indices=indices,
)
```

The shared metadata contract includes batch, head count, head dimension,
page layout, and TOPK. Reuse metadata only when that contract is unchanged.
The BF16 backend validates its own schedule ownership as well.

## Implementation and compiler

For B=8 or B>=12, contiguous and 16-byte-aligned Q/KV/output use the QK/PV
warp-group pipeline. Other supported layouts and batches use the retained
BF16 kernel, including its static small-batch schedules. Switching between
aligned and unaligned B8 calls preserves bufferless schedule ownership.

The pipeline adapts the sparse-prefill work in FlagGems-vllm #1049 to the
decode interface and caller-owned output. It preserves BF16 input, FP32
accumulation, eager online-softmax rescaling, and true negative infinity for
masked/empty blocks. The BF16 implementation initially derived from #911's
FP8 V32 implementation; attribution is retained in the source.

Probability calculation follows the native PPU kernel's arithmetic: round the
scaled row maximum, then use an explicit fused multiply-add for score scaling
and subtraction before `exp2`. Separately rounding the score product can move
the probability across a BF16 midpoint before the PV multiplication. For large
finite common offsets, a cancellation-residual guard uses subtraction before
scaling instead. Partial denominators are stored directly: eager maximum
updates make the two tracked maxima identical, so another exponential
correction would be redundant and could reintroduce cancellation.

Pipeline compilation requires the PPU TLE capabilities introduced by FlagTree
#1502. The migrated code was checked with its isolated `1d662515` build; this
does not establish compatibility with every compiler version. Missing pipeline
capabilities raise explicitly. No native or torch-compute fallback implements
the result. PPU shape-based schedules use measured fixed configurations and a
host plan; NVIDIA autotuning is out of scope for this vendor-only extension.

## Validation and benchmarking

For a native-compatibility acceptance objective, run the separately named suite:

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/path/to/compatible/runtime:src:. python -m pytest -q -s \
  tests/test_flash_mla_with_kvcache_bf16_native.py \
  --record json --output /path/to/new/native-results.json
```

It uses native FlashMLA as the acceptance reference with unchanged numerical
tolerances, checks both all returned heads and the effective-head subset, and
requires graph/eager agreement. It still records the independent BF16-reference
results without relabeling unsuccessful checks as passing. This qualification
establishes compatibility on the tested inputs, not universally higher numerical
accuracy. The full suite retains zero and negative scale edges; GLM-5.2's recorded
TP16 deployment uses the positive scale `0.0625`, so model-scope and general-edge
results must be reported separately. No production operator behavior changes
when choosing either test suite.

The PR911 independent-reference accuracy gate is:

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/path/to/compatible/runtime:src:. python -m pytest -q -s \
  tests/test_flash_mla_with_kvcache_bf16_pr911.py \
  --record json --output /path/to/new/pr911-results.json
```

This suite uses the pinned upstream FP32 QK/logsumexp/exp/PV reference, rounds
only its final output to BF16, and compares FP32 LSE separately. It retains the
upstream elementwise OR threshold, energy-cosine threshold and nonfinite-mask
checks. Native comparisons are separate diagnostics. A failed independent
candidate check fails pytest without an environment switch, xfail, or a native
error waiver. PR911's special FP8-scale exceptions are not applied to BF16.

The full matrix is 59 cases: 20 captured tensor geometries times two synthetic
head-activity variants (4 and 64), six historical path/head regressions with
same-address input mutation, and 13 supported boundary cases. Of the 20
geometries, eight were observed during request replay and twelve only during
startup graph capture. Inputs are seeded synthetic values, not model tensor
dumps. All 64 returned heads are checked; active4 cases additionally gate the
four effective heads separately so padded heads cannot dilute cosine error.
Every case checks eager execution, poisoned-output graph replay, and fresh
metadata; reused metadata and caller-owned output are also exercised.

The test-only oracle and comparator have portable CPU tests. To additionally
verify bitwise/reference-check parity with the recorded upstream files:

```bash
FLASHMLA_PR911_REFERENCE_ROOT=/path/to/pinned/FlashMLA \
  python -m unittest tools.tests.test_flashmla_bf16_pr911_reference -v
```

The source root must match the hashes recorded in
`tests/flashmla_bf16_pr911_utils.py`; omitting it skips only the two upstream
file-parity tests. Existing native-equivalence, interface and layout regressions
remain useful as additional checks:

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/path/to/compatible/runtime:src python -m pytest -q \
  tests/test_flash_mla_with_kvcache_bf16_ppu.py \
  tests/test_flash_mla_with_kvcache_bf16_pool_route.py \
  tests/test_flash_mla_with_kvcache_bf16_precision.py

python tools/run_glm_flashmla_benchmark.py \
  --device 1 --compiler-runtime /path/to/compatible/runtime \
  --kv-format bf16 --implementation compare \
  --batches 1,8,12,64 --pages 3296 --schedule reuse \
  --rounds 5 --iter-ms 100 --output-dir /path/to/new/results
```

The compiler import root contains `triton/`. Omit `--compiler-runtime` to use
the active installation. The launcher records actual source and binary
fingerprints, checks real public dispatch, and requires the native FlashMLA
baseline. `--schedule fresh` checks the alternative metadata lifecycle.
These CUDA Graph timings are distinct from PR911's cold-cache timer and from
end-to-end serving throughput.

The numerical suite gates native equivalence and separately records strict
FP32 diagnostics; some strict-reference cases fail for both native and BF16
implementations. Passing native equivalence does not mean bitwise identity or
universal FP32 agreement. The historical B8/pages3296 changed-input case with
64 active heads is covered by a regression that freezes the original inputs,
uses unchanged tolerances, and checks repeated eager calls and CUDA Graph
replay on the pipeline, legacy, and optional pipe paths. The numerical fix
passes that case; shared native/FP32 discrepancies remain separate diagnostics.
The precision suite also covers neighboring inputs, extreme finite logits,
and zero/negative scales. GLM-5.2 TP16 uses four active heads padded to 64;
performance measurements for that configuration do not establish performance
for every H64 input. Re-run benchmarks after numerical changes rather than
reusing speedups from an older kernel.

Independent-reference accuracy qualification is not complete. The frozen
upstream sparse-decode reference returns BF16 output and FP32 LSE; this is
different from comparing directly against an unrounded FP32 output. With the
unchanged upstream error thresholds, the B8/pages3296 short-row stress input
still fails that BF16-output reference for both native and candidate kernels,
including a four-active-head variant. The failure is explained by BF16 rounding
of intermediate probabilities, but that explanation does not waive the error
threshold. Passing the native-equivalence suite is therefore not an unqualified
independent-accuracy pass. Setting `FLAGGEMS_BF16_REQUIRE_FP32=1` also makes the
unrounded FP32 diagnostic failures fail pytest, including the known H64 case.

## Recorded validation and end-to-end results

The tested acceptance scope is native compatibility for GLM-5.2 TP16, with
four effective query heads padded to 64 and `softmax_scale=0.0625`. The broader
suites retain their failures as ordinary assertions; this branch does not
claim that every supported input passes independent-reference qualification.

| Check | Recorded result |
| --- | --- |
| Native compatibility at the model's positive scale | 57 passed, 0 failed |
| Full native-compatibility suite, including other scales | 58 passed, 1 failed |
| PR911 independent BF16-reference suite | 53 passed, 6 failed |
| Existing interface/layout/native-equivalence regressions | 283 passed |
| CPU oracle/comparator tests, including pinned upstream parity | 14 passed |

The native-suite failure is the negative-scale edge (`-0.0625`), outside the
recorded GLM deployment. Its pairwise energy-cosine difference is about
`5.20619e-6` versus the `5e-6` threshold; output elementwise checks and LSE pass.
The six independent-reference failures are the preserved historical short-row
inputs across asm, legacy and pipe paths, with 4/64 effective heads. Both native
and candidate have the recorded independent-reference discrepancies. They are
not waived or marked as expected failures.

End-to-end measurements used PPU-ZW810E, SGLang, GLM-5.2-W8A8-INT8, TP16,
16,384 input tokens, 1,024 output tokens, concurrency 8, BF16 KV, and decode
CUDA Graphs. Ten rounds were run; rounds 1-2 were warmup and the means below
use rounds 3-10. The comparison uses the same isolated FlagTree compiler for
native and candidate, with only the BF16 decode implementation replaced;
native prefill and the other deployed operators remain unchanged.

| Metric | Prior same-compiler native control | Current BF16 candidate | Change |
| --- | ---: | ---: | ---: |
| TTFT (ms) | 40,524.95 | 40,533.21 | +0.02% |
| ITL (ms) | 62.150 | 60.816 | -2.15% |
| Total throughput (tokens/s) | 1,337.55 | 1,355.18 | +1.32% |

The native control is an earlier separate service run, not an interleaved
contemporary baseline. ITL was reconstructed from actual token intervals.
All 16 ranks verified the current implementation, 19 short natural-answer
smoke checks passed, and persisted non-target tuning choices remained stable.
A pre-existing GPU0 allocation remained resident with no observed compute;
these measurements do not claim exclusive hardware or complete model-quality
validation. The precision limitations above remain applicable.
