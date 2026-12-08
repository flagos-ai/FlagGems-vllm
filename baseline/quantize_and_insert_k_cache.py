# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Shared vLLM 0.32 insertion workloads; all construction is outside timing."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import traceback
from contextlib import contextmanager
from pathlib import Path
from statistics import fmean

import torch

OP_NAME = "quantize_and_insert_k_cache"
EQUIVALENT_VENDORS = ("mthreads", "thead", "metax", "hygon", "ascend")
SUPPORTED_VENDORS = ("nvidia", *EQUIVALENT_VENDORS)
DTYPES = [torch.bfloat16]
MUSA_SPEEDUP_REPORT_THRESHOLD = 0.9
IS_INPLACE = True
# The fixed grid has unique valid slots and immutable K/slot inputs. Repeated
# calls overwrite identical bytes, so no per-sample restore is needed.
IDEMPOTENT_MUTATION = True
# Every native call in this workload launches exactly one insertion kernel.
NCU_BATCH_SINGLE_KERNEL = True
NCU_KERNEL_NAME = "quantize_and_insert_k_kernel"
MUTATED_INPUTS = ("k_cache",)
NATIVE_UNAVAILABLE_REASON = None


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        from vllm.models.deepseek_v4.common.ops.cache_utils import (
            quantize_and_insert_k_cache,
        )

        return quantize_and_insert_k_cache
    except ImportError as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None


def synthetic_grid():
    return [
        dict(n=n, block_size=b, random=random)
        for n in (1, 17, 64, 65, 1024, 4096, 16384)
        for b in (16, 64)
        for random in (False, True)
    ]


def _synthetic_build_inputs(binding, dtype, device):
    n, b = binding["n"], binding["block_size"]
    blocks = (n + b - 1) // b + 1
    width = cache_block_bytes(b)
    gen = torch.Generator(device=device).manual_seed(2026)
    k = torch.randn(n + 3, 512, dtype=dtype, device=device, generator=gen)
    slots = (
        torch.randperm(blocks * b, device=device, generator=gen)[:n]
        if binding["random"]
        else torch.arange(n, device=device)
    )
    slots[6::7] = -1
    cache = torch.full((blocks, width), 165, dtype=torch.uint8, device=device)
    return (), dict(k=k, k_cache=cache, slot_mapping=slots, block_size=b)


def cache_block_bytes(block_size):
    return ((block_size * 584 + 575) // 576) * 576


def _synthetic_key_shape(binding):
    return f"n{binding['n']}_b{binding['block_size']}_random{int(binding['random'])}"


def _synthetic_config(binding, dtype):
    n, b = binding["n"], binding["block_size"]
    return dict(
        **binding,
        dtype=str(dtype),
        k_shape=[n + 3, 512],
        cache_shape=[(n + b - 1) // b + 1, cache_block_bytes(b)],
        slot_shape=[n],
        invalid_every=7,
        initial_cache_byte=165,
        vllm_version="0.32.0",
        is_ue8m0=True,
        use_fnuz=False,
    )


def upstream_cases():
    """V4 insertion inputs projected from vLLM v0.32.0 tests.

    Original standalone assertions and their 11-case inventory are embedded
    in tests/test_quantize_and_insert_k_cache.py (VLLM032_REFERENCE_CASES).

    Q-only dimensions are retained in binding IDs but are not allocated or
    timed: Q norm/rotation/fusion is outside this operator's scope. V4.1
    MXFP8/NVFP4 record tests and ROCm-only attention tests are excluded.
    """
    cases = []
    for n in (1, 4, 8, 17):
        for b in (16, 64):
            cases.append(dict(suite="roundtrip", n=n, block_size=b, pad=0))
    for n in (1, 4, 17, 64, 2048):
        for b in (16, 64):
            cases.append(dict(suite="kv_reference", n=n, block_size=b, pad=0))
    for n in (4, 17, 2048):
        for pad in (1, 5):
            for b in (16, 64):
                cases.append(dict(suite="dp_padding", n=n, block_size=b, pad=pad))
    for n in (1, 4, 17, 2048):
        for heads, padded in (
            (1, 8),
            (8, 8),
            (8, 16),
            (16, 16),
            (16, 32),
            (32, 32),
            (8, 64),
            (64, 64),
            (64, 128),
        ):
            for b in (16, 64):
                cases.append(
                    dict(
                        suite="combined",
                        n=n,
                        block_size=b,
                        pad=0,
                        heads=heads,
                        padded_heads=padded,
                    )
                )
    for seqs, gathers, offset in (
        ([9, 23, 7], None, 0),
        ([19, 8, 257], [6, 8, 129], 5),
    ):
        cases.append(
            dict(
                suite="paged_gather",
                n=sum(seqs),
                block_size=64,
                pad=0,
                seq_lens=seqs,
                gather_lens=gathers,
                offset=offset,
            )
        )
    cases.append(dict(suite="magnitude", n=4, block_size=16, pad=0))
    return cases


# Preserve the original supplemental workload grid, and expose upstream input
# projections to the native collector and comprehensive benchmark as well.


def grid():
    return synthetic_grid() + upstream_cases()


def benchmark_cases(level, shape_file=None):
    if level != "core":
        return grid()

    import yaml

    path = (
        shape_file or Path(__file__).resolve().parents[1] / "benchmark/core_shapes.yaml"
    )
    with open(path, encoding="utf-8") as stream:
        shapes = yaml.safe_load(stream)[OP_NAME]["shapes"]
    return [dict(n=n, block_size=b, random=r) for n, b, r in shapes]


def key_shape(binding):
    if "suite" not in binding:
        return _synthetic_key_shape(binding)
    suffix = (
        f"_h{binding['heads']}_p{binding['padded_heads']}" if "heads" in binding else ""
    )
    return f"upstream_{binding['suite']}_n{binding['n']}_b{binding['block_size']}_pad{binding['pad']}{suffix}"


def _rotated_k(k, n):
    """Upstream GPT-J RoPE reference on the BF16 tail, outside measurement."""
    positions = torch.arange(n, device=k.device, dtype=torch.float32)
    inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=k.device).float() / 64))
    angles = torch.outer(positions, inv)
    cos, sin = angles.cos(), angles.sin()
    tail = k[:n, 448:].float().reshape(n, 32, 2)
    even, odd = tail[..., 0], tail[..., 1]
    rotated = torch.stack(
        (torch.addcmul(-odd * sin, even, cos), torch.addcmul(odd * cos, even, sin)), -1
    ).reshape(n, 64)
    k[:n, 448:] = rotated.to(torch.bfloat16)
    return k


def build_inputs(binding, dtype, device):
    if "suite" not in binding:
        return _synthetic_build_inputs(binding, dtype, device)
    n, b, suite = binding["n"], binding["block_size"], binding["suite"]
    gen = torch.Generator(device=device).manual_seed(3 if suite == "dp_padding" else 1)
    k = torch.randn(n + binding["pad"], 512, dtype=dtype, device=device, generator=gen)
    if suite in ("kv_reference", "dp_padding", "combined"):
        k = _rotated_k(k, n)
    if suite == "magnitude":
        k[0].fill_(0.001)
        k[1].fill_(1.0)
        k[2].fill_(100.0)
    if suite == "paged_gather":
        seqs = binding["seq_lens"]
        blocks = sum((s + b - 1) // b for s in seqs)
        pages = torch.randperm(blocks, device=device, generator=gen)
        parts, page_start = [], 0
        for length in seqs:
            pos = torch.arange(length, device=device, dtype=torch.int64)
            parts.append(pages[page_start + pos // b] * b + pos % b)
            page_start += (length + b - 1) // b
        slots = torch.cat(parts)
    else:
        blocks = (n + b - 1) // b + 1
        slots = torch.arange(n, device=device, dtype=torch.int64)
    # All upstream V4 cases use compact 584-byte/token block storage.
    cache = torch.zeros(blocks, b * 584, dtype=torch.uint8, device=device)
    return (), dict(k=k, k_cache=cache, slot_mapping=slots, block_size=b)


def _workload_config(binding, dtype):
    if "suite" not in binding:
        return _synthetic_config(binding, dtype)
    b, n = binding["block_size"], binding["n"]
    blocks = (
        sum((s + b - 1) // b for s in binding["seq_lens"])
        if "seq_lens" in binding
        else (n + b - 1) // b + 1
    )
    return dict(
        **binding,
        dtype=str(dtype),
        k_shape=[n + binding["pad"], 512],
        slot_shape=[n],
        cache_shape=[blocks, b * 584],
        initial_cache_byte=0,
        vllm_version="0.32.0",
        provenance="vLLM V4 insertion input projection; excludes fused Q computation",
        is_ue8m0=True,
        use_fnuz=False,
    )


def config(binding, dtype):
    """Full argument contract shared by collector and benchmark matching."""
    details = _workload_config(binding, dtype)
    k_shape, cache_shape = details["k_shape"], details["cache_shape"]
    inputs = {
        "k": {"shape": k_shape, "stride": [512, 1], "dtype": str(dtype)},
        "k_cache": {
            "shape": cache_shape,
            "stride": [cache_shape[1], 1],
            "dtype": "torch.uint8",
            "mutation": "inplace",
        },
        "slot_mapping": {
            "shape": details["slot_shape"],
            "stride": [1],
            "dtype": "torch.int64",
        },
        "block_size": {"scalar": binding["block_size"]},
        "is_ue8m0": {"scalar": True},
        "use_fnuz": {"scalar": False},
    }
    details.update(
        inputs=inputs,
        outputs={
            "k_cache": dict(inputs["k_cache"], alias_of="k_cache"),
            "return": None,
        },
        dims={
            "num_tokens": binding["n"],
            "input_dim": 512,
            "fp8_dim": 448,
            "bf16_dim": 64,
            "scale_slots": 8,
        },
    )
    return details


_MUSA_REPLY_PREFIX = f"{OP_NAME} reply "
MUSA_REFERENCE_ENV = "FLAGGEMS_QUANTIZE_K_CACHE_REF"


def _native_python():
    return (
        os.getenv("VLLM_MUSA_PYTHON")
        or os.getenv("MAMBA_VLLM_MUSA_PYTHON")
        or sys.executable
    )


def _musa_event_mean(op, data):
    from benchmark.utils import event_samples

    # These workloads overwrite identical cache bytes on every call.
    return fmean(event_samples(lambda: op(**data), torch.musa))


def _storage_bytes(tensor):
    storage = tensor.untyped_storage()
    return torch.empty(0, device=tensor.device, dtype=torch.uint8).set_(
        storage, 0, (storage.nbytes(),), (1,)
    )


def _save_reference_inputs(path, tensors, options, cache_pages):
    # Save each allocation once. The test inputs can share a storage across
    # dtypes and may use bytes outside their logical view.
    indices, storages, views = {}, [], []
    cache = tensors[1]
    cache_address = cache.untyped_storage().data_ptr()
    for tensor in tensors:
        address = tensor.untyped_storage().data_ptr()
        if address not in indices:
            indices[address] = len(storages)
            raw = _storage_bytes(tensor)
            if cache_pages is not None and address == cache_address:
                # Copy the two initialized pages, leaving the >2 GiB gap alone.
                width = options["block_size"] * 584
                offsets = [
                    cache.storage_offset() + page * cache.stride(0)
                    for page in cache_pages
                ]
                parts = [(i, raw[i : i + width].cpu()) for i in offsets]
            else:
                parts = [(0, raw.cpu())]
            storages.append((raw.numel(), parts))
        views.append(
            (
                indices[address],
                tensor.dtype,
                tensor.storage_offset(),
                tensor.shape,
                tensor.stride(),
            )
        )
    torch.save((storages, views, options), path)


def _run_reference_op(op, scratch):
    storages, views, options = torch.load(scratch / "inputs.pt", weights_only=True)
    buffers = []
    for size, parts in storages:
        if len(parts) == 1 and parts[0][1].numel() == size:
            buffers.append(parts[0][1].to("musa"))
        else:
            raw = torch.empty(size, dtype=torch.uint8, device="musa")
            for offset, data in parts:
                raw[offset : offset + data.numel()].copy_(data)
            buffers.append(raw)

    tensors = [
        torch.empty(0, dtype=dtype, device="musa").set_(
            buffers[index].untyped_storage(), offset, shape, stride
        )
        for index, dtype, offset, shape, stride in views
    ]
    if op(*tensors, **options) is not None:
        raise RuntimeError("Expected the in-place vLLM writer to return None")
    cache_index = views[1][0]
    raw = buffers[cache_index]
    parts = [
        (offset, raw[offset : offset + data.numel()].cpu())
        for offset, data in storages[cache_index][1]
    ]
    torch.save(parts, scratch / "expected.pt")


def _musa_native_worker(mode, scratch):
    try:
        import vllm
    except ModuleNotFoundError as exc:
        if exc.name != "vllm":
            raise
        raise RuntimeError("Set VLLM_MUSA_PYTHON to a vLLM-MUSA 0.32 launcher") from exc
    from vllm.platforms import current_platform

    if vllm.__version__ != "0.32.0" or not current_platform.is_musa():
        raise RuntimeError(
            f"Expected vLLM 0.32.0 on MUSA, found {vllm.__version__} on {current_platform}"
        )
    op = native()
    if op is None:
        raise RuntimeError(NATIVE_UNAVAILABLE_REASON)

    torch.musa.set_device(0)
    ready = {
        "device": torch.musa.get_device_name(0),
        "visible": os.getenv("MUSA_VISIBLE_DEVICES"),
        "op": f"{op.__module__}.{op.__name__}",
    }
    print(_MUSA_REPLY_PREFIX + json.dumps(ready), flush=True)
    for _ in sys.stdin:
        try:
            if mode == "accuracy":
                _run_reference_op(op, scratch)
                reply = {}
            else:
                data = torch.load(
                    scratch / "inputs.pt", map_location="musa:0", weights_only=True
                )
                reply = {"latency_ms": _musa_event_mean(op, data)}
        except Exception as exc:
            if mode == "perf" or not isinstance(exc, (AssertionError, ValueError)):
                traceback.print_exc()
            reply = {"error": str(exc), "error_type": type(exc).__name__}
        print(_MUSA_REPLY_PREFIX + json.dumps(reply), flush=True)


def _read_musa_reply(worker):
    for line in worker.stdout:
        if line.startswith(_MUSA_REPLY_PREFIX):
            return json.loads(line[len(_MUSA_REPLY_PREFIX) :])
        print(line, end="", flush=True)
    raise RuntimeError("vLLM-MUSA worker exited before sending a result")


def _request_musa_case(worker):
    worker.stdin.write("run\n")
    worker.stdin.flush()
    reply = _read_musa_reply(worker)
    if "error" in reply:
        errors = {"AssertionError": AssertionError, "ValueError": ValueError}
        error = errors.get(reply["error_type"], RuntimeError)
        raise error(f"vLLM-MUSA: {reply['error']}")
    return reply


def _compare_musa_case(worker, scratch, op, data):
    cpu_data = {
        name: value.cpu() if torch.is_tensor(value) else value
        for name, value in data.items()
    }
    torch.save(cpu_data, scratch / "inputs.pt")
    native_ms = _request_musa_case(worker)["latency_ms"]
    gems_ms = _musa_event_mean(op, data)
    return native_ms, gems_ms


@contextmanager
def _musa_worker(mode, native_python):
    device_name = torch.musa.get_device_name(0)
    with tempfile.TemporaryDirectory(prefix="k-cache-musa-") as directory:
        scratch = Path(directory)
        command = [
            native_python,
            "-m",
            f"baseline.{OP_NAME}",
            mode,
            "--worker-directory",
            directory,
        ]
        with subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            cwd=Path(__file__).resolve().parents[1],
        ) as worker:
            ready = _read_musa_reply(worker)
            if (ready["device"], ready["visible"]) != (
                device_name,
                os.getenv("MUSA_VISIBLE_DEVICES"),
            ):
                raise RuntimeError(
                    "FlagGems and vLLM-MUSA must use the same MUSA device"
                )
            print(f"vllm-musa0.32: {ready['device']} | {ready['op']}", flush=True)
            yield worker, scratch
            worker.stdin.close()
            for line in worker.stdout:
                print(line, end="", flush=True)
            if worker.wait():
                raise RuntimeError(
                    f"vLLM-MUSA worker exited with code {worker.returncode}"
                )


@contextmanager
def musa_accuracy_reference():
    with _musa_worker("accuracy", _native_python()) as (worker, scratch):

        def reference(
            k,
            k_cache,
            slot_mapping,
            block_size=64,
            is_ue8m0=True,
            use_fnuz=False,
            *,
            cache_pages=None,
        ):
            options = dict(block_size=block_size, is_ue8m0=is_ue8m0, use_fnuz=use_fnuz)
            _save_reference_inputs(
                scratch / "inputs.pt", (k, k_cache, slot_mapping), options, cache_pages
            )
            _request_musa_case(worker)
            raw = _storage_bytes(k_cache)
            for offset, data in torch.load(scratch / "expected.pt", weights_only=True):
                raw[offset : offset + data.numel()].copy_(data)

        yield reference


def _compare_musa_cases(args):
    import flaggems_vllm as gems
    from benchmark.utils import TIMING_PROTOCOL

    if (gems.vendor_name, gems.device) != (
        "mthreads",
        "musa",
    ) or not torch.musa.is_available():
        raise RuntimeError("FlagGems comparison requires an available MUSA GPU")
    device = torch.device("musa:0")
    torch.musa.set_device(device)
    device_name = torch.musa.get_device_name(device)
    candidate = gems.quantize_and_insert_k_cache
    print(f"FlagGems: {device_name} | {candidate.__module__}", flush=True)
    print(f"Timing: torch.musa.Event | {TIMING_PROTOCOL}", flush=True)

    cases = benchmark_cases(args.level)
    failures = 0
    below_threshold = []
    with _musa_worker("perf", args.native_python) as (worker, scratch):
        for binding in cases:
            case = key_shape(binding)
            try:
                _, data = build_inputs(binding, torch.bfloat16, device)
                native_ms, gems_ms = _compare_musa_case(
                    worker, scratch, candidate, data
                )
                speedup = native_ms / gems_ms
                detail = (
                    f"vllm-musa0.32={native_ms:.6f} ms | FlagGems={gems_ms:.6f} ms | "
                    f"同卡加速比={speedup:.6f}"
                )
                if speedup < MUSA_SPEEDUP_REPORT_THRESHOLD:
                    below_threshold.append((speedup, case, detail))
                status = "PASSED"
            except Exception as exc:
                failures += 1
                status, detail = "FAILED", str(exc)
            print(f"{status} {case} | {detail}", flush=True)
            if worker.poll() is not None:
                raise RuntimeError(
                    f"vLLM-MUSA worker exited with code {worker.returncode}"
                )
    measured = len(cases) - failures
    print(f"PASSED={measured} | FAILED={failures}", flush=True)
    print(
        f"测量点数：{measured}；"
        f"同卡加速比低于 {MUSA_SPEEDUP_REPORT_THRESHOLD:g} 的 case：{len(below_threshold)}",
        flush=True,
    )
    for index, (_, case, detail) in enumerate(sorted(below_threshold), 1):
        print(f"{index}. {case} | {detail}", flush=True)
    return int(bool(failures) or not cases)


def _musa_compare_main():
    parser = argparse.ArgumentParser(
        description=f"Compare {OP_NAME} with vLLM-MUSA 0.32 on one GPU."
    )
    parser.add_argument("mode", choices=("accuracy", "perf"))
    parser.add_argument(
        "--level",
        choices=("core", "comprehensive"),
        default="comprehensive",
        help="Performance workload size. Accuracy runs the full pytest suite.",
    )
    parser.add_argument(
        "--native-python",
        default=_native_python(),
        help="Python or launcher for the vLLM-MUSA 0.32 environment",
    )
    parser.add_argument("--worker-directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_directory:
        _musa_native_worker(args.mode, args.worker_directory)
        return 0
    if args.mode == "accuracy":
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-v",
                "-s",
                "-ra",
                f"tests/test_{OP_NAME}.py",
            ],
            cwd=Path(__file__).resolve().parents[1],
            env={
                **os.environ,
                MUSA_REFERENCE_ENV: "vllm-musa",
                "VLLM_MUSA_PYTHON": args.native_python,
            },
            check=False,
        ).returncode
    return _compare_musa_cases(args)


if __name__ == "__main__":
    sys.exit(_musa_compare_main())
