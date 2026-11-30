#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the repository benchmark timer with explicit GLM-5.2 sparse-decode inputs."""

import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_KIND = "ppu_v32_bf16_pr_derived"
FRAMEWORK_PATHS = ["benchmark/base.py", "benchmark/conftest.py", "benchmark/consts.py"]
ADAPTER_PATHS = [
    "benchmark/flashmla_glm_inputs.py",
    "benchmark/glm52_flashmla_cases.json",
    "benchmark/test_glm_flash_mla_with_kvcache.py",
    "tools/run_glm_flashmla_benchmark.py",
]
PUBLIC_SOURCE = "src/flaggems_vllm/runtime/backend/_thead/ops/flash_mla_with_kvcache.py"
KERNEL_SOURCE = (
    "src/flaggems_vllm/runtime/backend/_thead/ops/flash_mla_with_kvcache_v32_bf16.py"
)
# Check the native compiler as well as the Python TLE whitelist: copying newer
# Python sources over an older libtriton does not provide the required lowering.
PIPELINE_COMPILER_SYMBOLS = (
    "ir.builder.create_warp_specialize",
    "ir.builder.create_warp_specialize_partitions",
    "ir.builder.create_barrier_alloc",
    "ir.builder.create_barrier_wait_named",
    "ir.builder.create_barrier_arrive_named",
    "ir.builder.create_local_alloc",
    "ir.builder.create_local_pointers",
    "ir.builder.create_memdesc_index",
    "ir.builder.create_memdesc_subslice",
    "tle.passes.add_lower_barriers",
    "tle.passes.add_allocate_named_barriers",
    "ppu.passes.ttppugpuir.add_tle_lower_pipe",
    "ppu.passes.ttgpuir.add_warp_specialize_to_llvm",
)
PIPE_COMPILER_SYMBOLS = (
    "ir.builder.create_pipe_create",
    "ir.builder.create_pipe_writer_acquire",
    "ir.builder.create_pipe_writer_commit",
    "ir.builder.create_pipe_reader_wait",
    "ir.builder.create_pipe_reader_release",
)


def load_inputs_helper():
    spec = importlib.util.spec_from_file_location(
        "glm_inputs_cpu", ROOT / "benchmark/flashmla_glm_inputs.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def command(args):
    return subprocess.check_output(
        args, text=True, stderr=subprocess.STDOUT, timeout=30
    ).strip()


def file_ref(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        digest = digest.hexdigest()
    return {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}


def write_new(path, packet):
    with Path(path).open("x") as stream:
        json.dump(packet, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def verify_checkout(root=ROOT):
    """Record the current checkout without imposing a historical development base."""
    return {
        "head": command(["git", "-C", str(root), "rev-parse", "HEAD"]),
        "status": command(
            [
                "git",
                "-C",
                str(root),
                "status",
                "--porcelain",
                "--untracked-files=all",
                "--",
                "src",
                "conf/operators.yaml",
                *FRAMEWORK_PATHS,
                *ADAPTER_PATHS,
            ]
        ).splitlines(),
    }


def native_fingerprints():
    """Fingerprint the modules Python actually imports, including editable wheels."""
    refs = {}
    for key, name in (
        ("native", "flash_mla.flash_mla_interface"),
        ("native_extension", "flash_mla_cuda"),
    ):
        try:
            module = importlib.import_module(name)
        except ImportError as error:
            raise RuntimeError(
                "The benchmark needs an installed native FlashMLA baseline; "
                f"cannot import {name}. No precision-changing baseline is substituted."
            ) from error
        refs[key] = file_ref(module.__file__)
    return refs


def compiler_capabilities(libtriton, pipeline):
    """Check selected ring primitives and native compiler hooks without launching kernels."""
    ring = pipeline._flash_mla_sparse_ring()
    symbols = PIPELINE_COMPILER_SYMBOLS + (
        PIPE_COMPILER_SYMBOLS if ring == "pipe" else ()
    )
    missing = []
    for symbol in symbols:
        value = libtriton
        for part in symbol.split("."):
            value = getattr(value, part, None)
        if not callable(value):
            missing.append(symbol)
    primitives_supported = bool(pipeline._tle_ring_supported(ring))
    enabled = bool(pipeline._flash_mla_sparse_tle_enabled(ring))
    report = {
        "ring": ring,
        "required_compiler_symbols": list(symbols),
        "missing_compiler_symbols": missing,
        "tle_primitives_supported": primitives_supported,
        "tle_enabled": enabled,
        "supported": not missing and primitives_supported and enabled,
        "validation_scope": "capability preflight; runtime correctness checked before timing",
    }
    if not report["supported"]:
        raise RuntimeError(
            "The selected benchmark requires the complete PPU TLE pipeline compiler. "
            "Select a compatible installation with --compiler-runtime PATH. "
            + json.dumps(report, sort_keys=True)
        )
    return report


def configure_import_paths(compiler_runtime):
    """Use the active compiler unless an explicit import root was requested."""
    paths = [str(ROOT / "src"), str(ROOT)]
    if compiler_runtime is not None:
        runtime = compiler_runtime.resolve()
        if not (runtime / "triton/__init__.py").is_file():
            raise ValueError("--compiler-runtime must contain triton/__init__.py")
        if "triton" in sys.modules:
            raise RuntimeError("Select --compiler-runtime before importing triton")
        paths.insert(0, str(runtime))
    existing = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + ([existing] if existing else []))
    sys.path[:0] = paths


def source_snapshot(compiler, native, root=ROOT):
    """Freeze production/config and adapter bytes, including uncommitted BF16 code."""
    checkout = verify_checkout(root)
    paths = {
        path
        for path in (root / "src").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }
    paths.update(
        root / name
        for name in FRAMEWORK_PATHS + ADAPTER_PATHS + ["conf/operators.yaml"]
    )
    compiler_path = Path(compiler["path"])
    paths.add(compiler_path)
    compiler_package = compiler_path.parent.parent
    if compiler_package.name == "triton":
        paths.update(compiler_package.rglob("*.py"))
    paths.update(Path(value["path"]) for value in native.values())
    files = {str(path.resolve()): file_ref(path) for path in sorted(paths)}
    for reference in [compiler, *native.values()]:
        if files[reference["path"]] != reference:
            raise RuntimeError("Compiler/native source changed before snapshot")
    return {
        "schema_version": 2,
        "type": "glm_flashmla_source_snapshot",
        "repository_root": str(root.resolve()),
        "base_commit": checkout["head"],
        "checkout_status": checkout["status"],
        "files": files,
        "framework_paths": FRAMEWORK_PATHS,
    }


def snapshot_unchanged(snapshot, compiler, native, root=ROOT):
    try:
        return source_snapshot(compiler, native, root) == snapshot
    except (OSError, RuntimeError):
        return False


def select_cases(args, helper):
    if args.shape_file:
        if args.pages is None:
            raise ValueError(
                "Exported TXT omits KV pool size; --pages must be supplied explicitly"
            )
        cases, seen = [], set()
        for line in args.shape_file.read_text().splitlines():
            match = re.search(
                r"flash_mla_with_kvcache,\s*\[shape info\]:\s*(\[[^\]]+\])", line
            )
            if not match:
                continue
            shape = ast.literal_eval(match.group(1))
            if (
                not isinstance(shape, list)
                or len(shape) != 7
                or any(type(x) is not int for x in shape)
            ):
                raise ValueError("Expected seven integer shape fields in exported TXT")
            if tuple(shape) in seen:
                continue
            seen.add(tuple(shape))
            batch, sq, heads, dqk, dv, topk, page = shape
            cases.append(
                helper.validate_case(
                    {
                        "id": f"txt-b{batch}-topk{topk}",
                        "batch": batch,
                        "seq_q": sq,
                        "heads": heads,
                        "head_dim_qk": dqk,
                        "head_dim_v": dv,
                        "topk": topk,
                        "page_size": page,
                        "num_pages": args.pages,
                        "pool_provenance": "User-specified --pages; TXT contains shapes, not runtime tensor values",
                    }
                )
            )
        if not cases:
            raise ValueError("No flash_mla_with_kvcache shapes found in TXT")
    else:
        cases = helper.load_cases(args.cases)
    if args.batches:
        batches = list(dict.fromkeys(int(value) for value in args.batches.split(",")))
        if not batches or any(x <= 0 for x in batches):
            raise ValueError("--batches must be positive integers")
        if args.shape_file:
            cases = [case for case in cases if case["batch"] in batches]
        else:
            expanded = []
            for case in cases:
                for batch in batches:
                    if case["valid_counts"] is not None and batch != case["batch"]:
                        raise ValueError(
                            "Cannot change batch for a case with explicit valid_counts"
                        )
                    expanded.append(
                        dict(case, batch=batch, id=f"{case['id']}-b{batch}")
                    )
            cases = expanded
    if args.pages is not None:
        cases = [
            dict(
                case,
                num_pages=args.pages,
                pool_provenance="Explicit --pages synthetic benchmark pool",
            )
            for case in cases
        ]
    if not cases:
        raise ValueError("Case selection is empty")
    normalized = [helper.validate_case(case) for case in cases]
    if len({case["id"] for case in normalized}) != len(normalized):
        raise ValueError("Duplicate case ids")
    # This driver certifies the GLM route only; helper tests may use smaller topk.
    if any(
        case["topk"] != 2048 or case["softmax_scale"] != 0.0625 for case in normalized
    ):
        raise ValueError("GLM benchmark requires TOPK2048 and softmax_scale=0.0625")
    return normalized


class GLMOptions:
    def pytest_addoption(self, parser):
        parser.addoption(
            "--glm-spec", default=None, help="Frozen GLM benchmark run specification"
        )


def markdown_report(directory, result):
    lines = [
        "# GLM-5.2 FlashMLA 单算子测试",
        "",
        "合成输入；复现指定 shape 和 KV 池大小，不代表真实模型张量。",
        "耗时来自原仓库 Benchmark.get_latency。单卡冒烟不作为端到端收益。",
        "",
        "| 用例 | 格式 / 调度 | 原生 μs | 候选 μs | 加速比 | 原生等价 | 严格 FP32 参考 |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in result.get("cases", []):
        times = row.get("timings", {})
        native = (
            f"{times['native']['median_ms'] * 1000:.3f}"
            if "native" in times
            else "未计时"
        )
        candidate = (
            f"{times['candidate']['median_ms'] * 1000:.3f}"
            if "candidate" in times
            else "—"
        )
        speedup = f"{row['speedup']:.4f}x" if row.get("speedup") else "—"
        equivalent = row.get("native_equivalence")
        equivalent_text = (
            ("通过" if equivalent["passed"] else "失败")
            if equivalent
            else "仅原生，无候选"
        )
        strict = row.get("fp32_reference", {})
        strict_text = " / ".join(
            f"{name}: {'通过' if value['passed'] else '失败'}"
            for name, value in strict.items()
        )
        scope = result["scope"]
        lines.append(
            f"| {row['case']['id']} | {scope['kv_format']} / {scope['schedule']} | "
            f"{native} | {candidate} | {speedup} | {equivalent_text} | {strict_text} |"
        )
    lines.extend(
        [
            "",
            "BF16 候选为 PR-derived V32 BF16 新实现；FP8 旧 PR911 比较使用原独立适配器。不同 KV 格式不作同精度加速比比较。",
            "计时前检查输出/LSE和变化输入图重放；严格 FP32 失败单独保留，不用 pytest 通过替代。",
            "",
            "完整逐轮时间、输入哈希、路径和精度检查见 result.json。",
            "",
        ]
    )
    with (directory / "summary.md").open("x") as stream:
        stream.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", type=int, default=0, help="Physical PPU ordinal; must be idle"
    )
    parser.add_argument("--kv-format", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--implementation", choices=("native", "compare"), default=None)
    parser.add_argument("--schedule", choices=("fresh", "reuse"), default="fresh")
    parser.add_argument(
        "--cases", type=Path, default=ROOT / "benchmark/glm52_flashmla_cases.json"
    )
    parser.add_argument(
        "--shape-file",
        type=Path,
        help="Existing FlagTune TXT; requires explicit --pages",
    )
    parser.add_argument(
        "--batches", help="Comma-separated batches; default uses case file"
    )
    parser.add_argument(
        "--pages", type=int, help="Explicit KV pool size in 64-token pages"
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--mode", choices=("cudagraph", "kernel", "operator"), default="cudagraph"
    )
    parser.add_argument("--iter-ms", type=int, default=100)
    parser.add_argument("--warmup-calls", type=int, default=10)
    parser.add_argument(
        "--warmup-ms",
        type=int,
        default=100,
        help="Framework non-cudagraph warmup budget",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--require-fp32",
        action="store_true",
        help="Also refuse timing if strict FP32 diagnostics fail",
    )
    parser.add_argument(
        "--compiler-runtime",
        "--runtime",
        dest="compiler_runtime",
        type=Path,
        help="Optional import root containing triton/; default uses the active compiler",
    )
    parser.add_argument("--output-dir", type=Path, help="Must not already exist")
    parser.add_argument(
        "--describe",
        action="store_true",
        help="CPU-only: print configuration without launching GPU",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Import and collect on selected GPU; no kernel benchmark",
    )
    args = parser.parse_args()
    if (
        args.device < 0
        or min(args.rounds, args.iter_ms, args.warmup_calls, args.warmup_ms) <= 0
    ):
        parser.error("--device must be nonnegative; timing budgets must be positive")
    implementation = args.implementation or (
        "compare" if args.kv_format == "bf16" else "native"
    )
    if args.kv_format == "fp8" and implementation == "compare":
        parser.error(
            "Main does not contain the PR911 FP8 candidate; use the original FP8 benchmark adapter"
        )
    helper = load_inputs_helper()
    cases = select_cases(args, helper)
    spec = {
        "physical_device": args.device,
        "compiler_runtime": (
            str(args.compiler_runtime.resolve()) if args.compiler_runtime else None
        ),
        "kv_format": args.kv_format,
        "implementation": implementation,
        "candidate_kind": CANDIDATE_KIND if implementation == "compare" else None,
        "schedule": args.schedule,
        "rounds": args.rounds,
        "mode": args.mode,
        "iter_ms": args.iter_ms,
        "warmup_calls": args.warmup_calls,
        "warmup_ms": args.warmup_ms,
        "seed": args.seed,
        "require_fp32": args.require_fp32,
        "input_source": file_ref(args.shape_file or args.cases),
        "cases": cases,
        "data_scope": "synthetic input tensors; not captured model values",
        "timing_admission": (
            "native-only baseline or candidate/native equivalence plus changed-input graph check; "
            "FP32 failures always reported"
        ),
    }
    if args.describe:
        print(json.dumps({"gpu_started": False, **spec}, ensure_ascii=False, indent=2))
        return 0
    if implementation == "compare" and not (ROOT / KERNEL_SOURCE).is_file():
        raise RuntimeError("BF16 production candidate is missing")
    before = command(
        [
            "ppu-smi",
            "-i",
            str(args.device),
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader",
        ]
    )
    if before.strip():
        raise RuntimeError(f"PPU {args.device} is occupied: {before}")
    gpu = command(
        [
            "ppu-smi",
            "-i",
            str(args.device),
            "--query-ppu=index,uuid,name,memory.used,utilization.gpu",
            "--format=csv,noheader",
        ]
    )
    directory = (
        args.output_dir
        or ROOT.parent
        / "results"
        / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            + f"-{args.kv_format}-{args.schedule}"
        )
    ).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    for key, child in (
        ("TRITON_CACHE_DIR", "triton-cache"),
        ("FLAGGEMS_CACHE_DIR", "flaggems-cache"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor-cache"),
    ):
        os.environ[key] = str(directory / child)
    configure_import_paths(args.compiler_runtime)
    import torch
    import triton
    import triton._C.libtriton as libtriton

    torch.set_num_threads(4)
    compiler = file_ref(libtriton.__file__)
    compiler_root = Path(triton.__file__).resolve().parent
    if (
        args.compiler_runtime
        and compiler_root != args.compiler_runtime.resolve() / "triton"
    ):
        raise RuntimeError("The requested compiler runtime was not imported")
    native_pins = native_fingerprints()
    pipeline_capabilities = None
    if implementation == "compare" and any(
        case["batch"] == 8 or case["batch"] >= 12 for case in cases
    ):
        vendor = importlib.import_module(
            "flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_v32_bf16"
        )
        pipeline_capabilities = compiler_capabilities(
            libtriton, vendor._load_pr1049_pipeline()
        )
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible device is required")
    frozen_sources = source_snapshot(compiler, native_pins)
    snapshot_path = directory / "source-snapshot.json"
    write_new(snapshot_path, frozen_sources)
    snapshot_ref = file_ref(snapshot_path)
    spec.update(
        cases_file=str(directory / "cases.json"),
        result_file=str(directory / "result.json"),
        source_snapshot=snapshot_ref,
        native_fingerprints=native_pins,
        compiler_capabilities=pipeline_capabilities,
    )
    write_new(directory / "cases.json", cases)
    write_new(directory / "spec.json", spec)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "physical_device": args.device,
        "gpu_before": gpu,
        "processes_before": before,
        "checkout": str(ROOT),
        "head": frozen_sources["base_commit"],
        "checkout_status": frozen_sources["checkout_status"],
        "compiler": compiler,
        "compiler_python": file_ref(triton.__file__),
        "compiler_capabilities": pipeline_capabilities,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "timing_code": file_ref(ROOT / "benchmark/base.py"),
        "benchmark": file_ref(ROOT / "benchmark/test_glm_flash_mla_with_kvcache.py"),
        "input_helper": file_ref(ROOT / "benchmark/flashmla_glm_inputs.py"),
        "launcher": file_ref(__file__),
        "source_snapshot": snapshot_ref,
        "spec": spec,
    }
    write_new(directory / "manifest.json", manifest)
    print(f"RUN_DIRECTORY={directory}", flush=True)
    import pytest

    pytest_args = [
        "-q",
        "-s",
        str(ROOT / "benchmark/test_glm_flash_mla_with_kvcache.py"),
        "--glm-spec",
        str(directory / "spec.json"),
        "--mode",
        args.mode,
        "--iter",
        str(args.iter_ms),
        "--warmup",
        str(args.warmup_ms),
        "--record",
        "json",
        "--output",
        str(directory / "framework-result.json"),
    ]
    if args.collect_only:
        pytest_args.append("--collect-only")
    status = int(pytest.main(pytest_args, plugins=[GLMOptions()]))
    if not args.collect_only:
        if not (directory / "result.json").exists():
            status = status or 1
        else:
            result = json.loads((directory / "result.json").read_text())
            if result.get("status") != "measured" or not result.get("cases"):
                status = status or 1
            markdown_report(directory, result)
    protected_unchanged = snapshot_unchanged(frozen_sources, compiler, native_pins)
    adapter_unchanged = all(
        file_ref(manifest[key]["path"]) == manifest[key]
        for key in ("timing_code", "benchmark", "input_helper", "launcher")
    )
    input_unchanged = file_ref(args.shape_file or args.cases) == spec["input_source"]
    snapshot_file_unchanged = file_ref(snapshot_path) == snapshot_ref
    if (
        not protected_unchanged
        or not adapter_unchanged
        or not input_unchanged
        or not snapshot_file_unchanged
    ):
        status = status or 1
    write_new(
        directory / "completion.json",
        {
            "pytest_exit_code": status,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "collect_only": args.collect_only,
            "gpu_after": command(
                [
                    "ppu-smi",
                    "-i",
                    str(args.device),
                    "--query-ppu=index,uuid,memory.used,utilization.gpu",
                    "--format=csv,noheader",
                ]
            ),
            "production_and_framework_unchanged": protected_unchanged,
            "adapter_unchanged_during_run": adapter_unchanged,
            "candidate_sources_unchanged_during_run": protected_unchanged,
            "input_source_unchanged_during_run": input_unchanged,
            "source_snapshot_file_unchanged": snapshot_file_unchanged,
            "source_snapshot": snapshot_ref,
        },
    )
    return status


if __name__ == "__main__":
    raise SystemExit(main())
