#!/usr/bin/env bash
set -euo pipefail

: "${FLAGGEMS_ROOT:?set FLAGGEMS_ROOT to the FlagGems-vllm checkout}"
: "${OPTEST_ROOT:?set OPTEST_ROOT to optest 23535c4 or newer}"

RUN="${RUN:-insert-context-kv-$(date -u +%Y%m%d-%H%M%S)-$$}"
OUTPUT_DIR="${OUTPUT_DIR:-$FLAGGEMS_ROOT/results/$RUN}"
mkdir -p "$OUTPUT_DIR"

GPU_ARGS=()
if [[ -n "${OPTEST_GPUS:-}" ]]; then
    GPU_ARGS=(--gpus "$OPTEST_GPUS")
fi

flagos-optest "$FLAGGEMS_ROOT" \
    --ops insert_context_kv \
    "${GPU_ARGS[@]}" \
    --timeout 1200 \
    --dump-output \
    --base-data "$OPTEST_ROOT/data/op_vllm_perf_baseline.json" \
    --output-dir "$OUTPUT_DIR"

cat "$OUTPUT_DIR/summary.json"
