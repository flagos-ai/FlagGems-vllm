#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

set -uo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir" || exit 1

export GEMS_VENDOR=nvidia
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONUNBUFFERED=1
export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"

# Use the existing complete CUDA toolkit for FlashInfer native references.
cached_cuda="${XDG_CACHE_HOME:-$HOME/.cache}/flaggems-vllm/cuda-13.0-validation/nvidia/cu13"
if [[ -z "${CUDA_HOME:-}" && -x "$cached_cuda/bin/nvcc" ]]; then
    export CUDA_HOME="$cached_cuda"
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

mkdir -p "$repo_dir/logs" || exit 1
log_file="${1:-$repo_dir/logs/nvidia_four_ops_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S).log}"
level="${LEVEL:-comprehensive}"
step_results=()

run_step() {
    local label="$1" step_rc
    shift
    printf '\n===== %s | %s =====\n' "$label" "$(TZ=Asia/Shanghai date --iso-8601=seconds)"
    printf 'Command: '
    printf '%q ' "$@"
    printf '\n'
    if "$@"; then
        step_rc=0
    else
        step_rc=$?
    fi
    step_results+=("$label: exit_code=$step_rc")
    printf '\n===== %s: exit_code=%s =====\n' "$label" "$step_rc"
    return "$step_rc"
}

run_all() {
    local result=0 op
    printf 'Repository: %s\nLog: %s\nBenchmark level: %s\n' "$repo_dir" "$log_file" "$level"
    nvidia-smi
    if ! run_step environment python -c 'import importlib.metadata as m; import torch, triton, flaggems_vllm as g; print("torch:", torch.__version__, "triton:", triton.__version__, "vllm:", m.version("vllm")); print("vendor:", g.vendor_name, "GPU:", torch.cuda.get_device_name()); assert g.vendor_name == "nvidia" and torch.cuda.is_available()'; then
        return 1
    fi

    for op in mamba_mixer2 moe_permute moe_unpermute quantize_and_insert_k_cache; do
        if ! run_step "correctness/$op" python -m pytest -v -ra "tests/test_$op.py"; then
            result=1
        fi
    done

    for op in mamba_mixer2 moe_permute moe_unpermute quantize_and_insert_k_cache; do
        local warmup=10 iterations=50
        if ! run_step "performance/$op" python -m pytest -v -s -ra \
            "benchmark/test_$op.py" --mode kernel --level "$level" \
            --warmup "$warmup" --iter "$iterations"; then
            result=1
        fi
    done

    printf '\n===== Exit-code summary (see pytest reports for passed/skipped counts) =====\n'
    printf '%s\n' "${step_results[@]}"
    printf 'Overall exit code: %s\nLog: %s\n' "$result" "$log_file"
    return "$result"
}

run_all 2>&1 | tee "$log_file"
