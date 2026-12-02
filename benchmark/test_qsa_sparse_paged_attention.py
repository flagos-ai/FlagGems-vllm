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

"""QSA performance against a vendor-native op or collected NVIDIA baseline."""

import inspect
import sys
from base64 import urlsafe_b64encode
from functools import partial
from hashlib import sha256
from importlib import import_module, metadata
from itertools import accumulate, groupby
from pathlib import Path

import pytest
import torch
import triton

import flaggems_vllm
from baseline import _qsa_workload as workload
from baseline import qsa_sparse_paged_attention as qsa_baseline

from . import base

VENDOR = flaggems_vllm.vendor_name


def _get_baseline_op():
    """Select the vendor-native baseline when one is configured."""
    if VENDOR == "nvidia":
        module = base.import_vllm_benchmark_baseline(
            "vllm.models.qwen4_exp.nvidia.ops.qsa"
        )
        return module.qsa_sparse_paged_attention
    return None


def _installed_module(name):
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name == name or name.startswith(f"{exc.name}.")):
            return None
        raise


def metax_vendor_entry():
    module = _installed_module("vllm_metax.models.qwen4_exp.metax.ops.qsa")
    return getattr(module, qsa_baseline.OP_NAME, None)


def metax_uses_small_interface(op):
    parameters = inspect.signature(op).parameters
    return {"compress_ratio", "selection_count_hint"} <= parameters.keys()


def _metax_complete(
    op, *args, use_prefill_config, out=None, k_scale=None, v_scale=None, output_gate
):
    from flaggems_vllm.runtime.backend._metax.ops.qsa_sparse_paged_attention import (
        apply_output_gate,
    )

    if args[1].dtype != torch.bfloat16:
        raise ValueError("The installed MetaX QSA small interface requires BF16 KV")
    raw = op(*args, use_prefill_config, out=out, compress_ratio=4)
    return apply_output_gate(raw, output_gate)


def _vendor_native(vendor):
    """Resolve installed vendor QSA to the packed vLLM call contract.

    Add vendor providers here as their baseline packages become available.
    """
    if vendor == "metax":
        op = metax_vendor_entry()
        if callable(op) and metax_uses_small_interface(op):
            return partial(_metax_complete, op)
        return op

    if vendor == "thead":
        patch = _installed_module("vllm_sail.patch.performance.qsa_select_config")
        module = _installed_module("vllm.models.qwen4_exp.nvidia.ops.qsa")
        if patch is None or module is None:
            return None
        # The baseline environment must activate the vendor policy before pytest.
        for rows in (1, 8, 128, 512, 2369):
            for prefill in (True, False):
                for fp8 in (True, False):
                    args = (rows, 1, prefill, 2051, fp8)
                    if module._select_config(*args) != patch.ppu_select_config(*args):
                        raise RuntimeError(
                            "vLLM-SAIL QSA configuration patch is not active"
                        )
        return getattr(module, qsa_baseline.OP_NAME, None)

    if vendor == "mthreads":
        module = _installed_module("vllm.models.qwen4_exp.nvidia.ops.qsa")
        if module is None:
            return None
        source = Path(module.__file__)
        # vLLM-MUSA PR #347, vendor patches 0207 and 0215.
        # https://github.com/MooreThreads/vllm-musa/pull/347
        expected = "14075e12d62b1c0fd732f11a7e532e5a370a398fe7d6a55e2ed25a668640cb50"
        if sha256(source.read_bytes()).hexdigest() != expected:
            return None
        return getattr(module, qsa_baseline.OP_NAME, None)

    return None


class QSASparsePagedAttentionBenchmark(base.Benchmark):
    def __init__(self, reference):
        super().__init__(
            qsa_baseline.OP_NAME,
            reference,
            qsa_baseline.DTYPES,
            gems_op=flaggems_vllm.qsa_sparse_paged_attention,
        )

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            args, kwargs = qsa_baseline.build_inputs(
                {"shape": shape}, dtype, flaggems_vllm.device
            )
            yield (*args, kwargs)


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(
    VENDOR == "ascend" or VENDOR in workload.VENDOR_FP8_DTYPES,
    reason="Uses the vendor workload",
)
@torch.inference_mode()
def test_qsa_sparse_paged_attention_benchmark():
    baseline_op = _get_baseline_op()
    if VENDOR == "nvidia":
        assert callable(baseline_op), "vLLM native QSA attention is not available"
    QSASparsePagedAttentionBenchmark(baseline_op).run()


class _RecordedQSABenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        core = base.Config.bench_level == base.consts.BenchLevel.CORE
        self.shapes = workload.REPRESENTATIVE_RECORDS if core else workload.RECORDS
        self.shape_desc = "query rows, physical KV pages, requests, recorded call count"


class VendorQSASparsePagedAttentionBenchmark(_RecordedQSABenchmark):
    def __init__(self, reference, prefill, dtypes=None, *, small_op=None):
        self.prefill = prefill
        self.small_op = small_op
        name = (
            f"{qsa_baseline.OP_NAME}_thead_small" if small_op else qsa_baseline.OP_NAME
        )
        super().__init__(
            name,
            reference,
            dtypes or [torch.bfloat16, workload.VENDOR_FP8_DTYPES[VENDOR]],
            gems_op=small_op or flaggems_vllm.qsa_sparse_paged_attention,
        )

    def get_input_iter(self, dtype):
        for record in self.shapes:
            args, kwargs = workload.build_inputs(
                record,
                dtype,
                self.device,
                prefill=self.prefill,
                byte_fp8=VENDOR == "thead" and dtype != torch.bfloat16,
            )
            if self.small_op is not None:
                kwargs["output_gate"] = None
            kwargs["out"] = torch.empty_like(args[0])
            # Compare the full output outside the timed calls.
            baseline_kwargs = dict(kwargs, out=torch.empty_like(args[0]))
            expected = self.torch_op(*args, **baseline_kwargs)
            actual = self.gems_op(*args, **kwargs)
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.016)
            yield (*args, kwargs)


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(
    VENDOR not in workload.VENDOR_FP8_DTYPES or VENDOR in {"hygon", "metax"},
    reason="Requires the shared vendor QSA interface",
)
@pytest.mark.parametrize("prefill", [True, False], ids=["prefill", "decode"])
@torch.inference_mode()
def test_qsa_vendor_benchmark(prefill):
    reference = _vendor_native(VENDOR)
    if not callable(reference):
        if VENDOR == "mthreads":
            pytest.skip("Install the vLLM-MUSA QSA with PR #347 patches 0207 and 0215")
        pytest.skip(f"Install the vendor QSA baseline for {VENDOR}")
    VendorQSASparsePagedAttentionBenchmark(reference, prefill).run()


def _check_metax_compiler():
    path = Path(triton.__file__).resolve()
    try:
        installed = metadata.distribution("flagtree")
    except metadata.PackageNotFoundError:
        installed = None
    version = installed.version if installed else None
    record = (
        next(
            (
                file
                for file in installed.files or ()
                if file.as_posix() == "triton/__init__.py"
            ),
            None,
        )
        if installed
        else None
    )
    active = any(part.lower() == "flagtree" for part in path.parts)
    if record is not None and installed.locate_file(record).resolve() == path:
        if record.hash is not None and record.hash.mode == "sha256":
            actual = urlsafe_b64encode(sha256(path.read_bytes()).digest()).decode()
            active = active or actual.rstrip("=") == record.hash.value
    print(
        f"MetaX QSA compiler: Triton {triton.__version__} ({path}), FlagTree {version}"
    )
    if not active:
        pytest.fail("Load the MetaX build of FlagTree Triton to run this benchmark")


_METAX_PATH_SYMBOL = {
    "flash": "_qsa_flash_subpage_attention",
    "fma": "_qsa_sparse_paged_fma_kernel",
    "mma": "_qsa_sparse_paged_mma_reverse_prefill_kernel",
}


def _check_metax_vendor_path(op, path, call):
    namespace = op.__globals__
    seen = set()
    flash = namespace[_METAX_PATH_SYMBOL["flash"]].__code__
    previous = sys.getprofile()
    kernels = {
        name: namespace[symbol]
        for name, symbol in _METAX_PATH_SYMBOL.items()
        if name != "flash"
    }

    class RecordLaunch:
        def __init__(self, name, kernel):
            self.name, self.kernel = name, kernel

        def __getitem__(self, grid):
            seen.add(self.name)
            return self.kernel[grid]

    def record(frame, event, arg):
        if event == "call" and frame.f_code is flash:
            seen.add("flash")
        if previous:
            previous(frame, event, arg)

    try:
        for name, kernel in kernels.items():
            namespace[_METAX_PATH_SYMBOL[name]] = RecordLaunch(name, kernel)
        sys.setprofile(record)
        result = call()
    finally:
        sys.setprofile(previous)
        for name, kernel in kernels.items():
            namespace[_METAX_PATH_SYMBOL[name]] = kernel
    assert seen == {path}, f"Expected MetaX baseline {path}, observed {seen}"
    return result


class MetaXQSABenchmark(_RecordedQSABenchmark):
    def __init__(self, vendor, reference, candidate, phase, path, complete):
        self.vendor = vendor
        self.prefill = phase == "prefill"
        self.path = path
        self.complete = complete
        scope = "complete" if complete else "small"
        super().__init__(
            f"{qsa_baseline.OP_NAME}_metax_{path}_{phase}_{scope}",
            reference,
            [torch.bfloat16],
            gems_op=candidate,
        )

    def get_input_iter(self, dtype):
        for record in self.shapes:
            args, kwargs = workload.build_inputs(
                record, dtype, self.device, prefill=self.prefill, grouped=True
            )
            if not self.complete:
                kwargs = {
                    "use_prefill_config": self.prefill,
                    "compress_ratio": 4,
                    "selection_count_hint": 2048 if self.path == "mma" else None,
                }
            kwargs["out"] = torch.empty_like(args[0])
            baseline_kwargs = dict(kwargs, out=torch.empty_like(args[0]))
            expected = _check_metax_vendor_path(
                self.vendor, self.path, partial(self.torch_op, *args, **baseline_kwargs)
            )
            actual = self.gems_op(*args, **kwargs)
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.016)
            yield (*args, kwargs)


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "metax", reason="Requires the MetaX backend")
@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize(
    "path,complete",
    [("flash", True), ("flash", False), ("fma", False), ("mma", False)],
    ids=["flash-complete", "flash-small", "fma-small", "mma-small"],
)
@torch.inference_mode()
def test_qsa_metax_bf16_benchmark(phase, path, complete, monkeypatch):
    monkeypatch.setenv("VLLM_METAX_QSA_FLASH_SUBPAGES", "1" if path == "flash" else "0")
    monkeypatch.setenv("VLLM_METAX_QSA_FUSED_GQA", "1")
    vendor = metax_vendor_entry()
    if not callable(vendor):
        pytest.skip("Install the vendor MetaX QSA baseline")
    if not metax_uses_small_interface(vendor):
        pytest.skip("This benchmark requires the MetaX v0.29 small interface")
    if not base.Config.query:
        _check_metax_compiler()
        assert (
            base.Config.mode == base.consts.BenchMode.CUDAGRAPH
        ), "Use --mode cudagraph"
    source = Path(inspect.getsourcefile(vendor))
    print(
        f"MetaX QSA baseline: {source} sha256={sha256(source.read_bytes()).hexdigest()}"
    )
    if complete:
        reference = _vendor_native(VENDOR)
        candidate = flaggems_vllm.qsa_sparse_paged_attention
    else:
        candidates = import_module(
            "flaggems_vllm.runtime.backend._metax.ops.qsa_sparse_paged_attention"
        )
        reference = vendor
        candidate = getattr(candidates, f"qsa_sparse_paged_attention_{path}")
        vendor_params, candidate_params = (
            [
                param.replace(annotation=inspect.Parameter.empty)
                for param in inspect.signature(op).parameters.values()
            ]
            for op in (reference, candidate)
        )
        assert vendor_params == candidate_params
    MetaXQSABenchmark(vendor, reference, candidate, phase, path, complete).run()


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "metax", reason="Requires the MetaX backend")
@pytest.mark.parametrize("prefill", [True, False], ids=["prefill", "decode"])
@torch.inference_mode()
def test_qsa_metax_fp8_benchmark(prefill):
    vendor = metax_vendor_entry()
    if not callable(vendor) or metax_uses_small_interface(vendor):
        pytest.skip("The installed MetaX QSA does not provide an FP8 baseline")
    if not base.Config.query:
        _check_metax_compiler()
        assert (
            base.Config.mode == base.consts.BenchMode.CUDAGRAPH
        ), "Use --mode cudagraph"
    VendorQSASparsePagedAttentionBenchmark(
        vendor, prefill, dtypes=[workload.VENDOR_FP8_DTYPES[VENDOR]]
    ).run()


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "thead", reason="Requires the T-Head backend")
@pytest.mark.parametrize("prefill", [True, False], ids=["prefill", "decode"])
@torch.inference_mode()
def test_qsa_thead_small_benchmark(prefill):
    reference = _vendor_native("thead")
    module = inspect.getmodule(reference) if callable(reference) else None
    kernel = getattr(module, "_qsa_sparse_paged_gqa_splitk_kernel", None)
    if "HAS_OUTPUT_GATE" not in getattr(kernel, "arg_names", ()):
        pytest.skip(
            "Install the SAIL-dispatched Triton QSA with ungated benchmark support"
        )
    backend = import_module("flaggems_vllm.runtime.backend._thead.fused.qsa_attention")

    def candidate(q, k, v, *args, **kwargs):
        if k.dtype == torch.uint8:
            implementation = backend._fp8_attention
        else:
            implementation = (
                backend._bf16_small_attention
                if q.shape[0] <= 8
                else backend._bf16_attention
            )
        return implementation(q, k, v, *args, **kwargs)

    VendorQSASparsePagedAttentionBenchmark(reference, prefill, small_op=candidate).run()


class HygonNativeQSABenchmark(_RecordedQSABenchmark):
    def __init__(self, reference, candidate, dtype):
        super().__init__(
            f"{qsa_baseline.OP_NAME}_hygon_small",
            reference,
            [dtype],
            gems_op=candidate,
        )

    def get_input_iter(self, dtype):
        for record in self.shapes:
            args, outer = workload.build_inputs(
                record, dtype, self.device, prefill=False
            )
            q, k, v, packed, table, token_to_req = args
            indices = packed[:, :-1].contiguous()
            columns = torch.arange(indices.shape[1], device=indices.device)
            indices.masked_fill_(columns >= packed[:, -1:], -1)
            args = (q, k, v, indices, table, token_to_req)
            kwargs = {}
            if dtype != torch.bfloat16:
                kwargs = {
                    name: torch.tensor(
                        [outer[name]], dtype=torch.float32, device=q.device
                    )
                    for name in ("k_scale", "v_scale")
                }
            expected = self.torch_op(*args, **kwargs, out=torch.empty_like(q))
            out = torch.empty_like(q)
            actual = self.gems_op(*args, **kwargs, out=out)
            torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)
            kwargs["out"] = out
            yield (*args, kwargs)


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "hygon", reason="Requires the Hygon backend")
@pytest.mark.parametrize(
    "dtype, suffix",
    [(torch.bfloat16, ""), (torch.float8_e5m2, "_fp8")],
    ids=["bf16", "fp8"],
)
@torch.inference_mode()
def test_qsa_hygon_native_benchmark(dtype, suffix):
    flash_attn = _installed_module("flash_attn")
    reference = getattr(flash_attn, f"sparse_gqa_paged_attn{suffix}_func", None)
    if not callable(reference):
        pytest.skip(
            f"Install Hygon FlashAttention with sparse_gqa_paged_attn{suffix}_func"
        )
    backend = import_module(
        "flaggems_vllm.runtime.backend._hygon.ops.qsa_sparse_paged_attention"
    )
    candidate = getattr(backend, f"_native_qsa_sparse_paged_attention{suffix}")
    HygonNativeQSABenchmark(reference, candidate, dtype).run()


def _vendor_fia(model, mask_ops, npu):
    def apply(q, k, v, compact, table, visible, q_lengths, kv_lengths, out):
        starts = tuple(accumulate(q_lengths, initial=0))
        first = 0
        for (q_len, kv_len), same_length in groupby(zip(q_lengths, kv_lengths)):
            count = sum(1 for _ in same_length)
            width = triton.cdiv(kv_len, 128) * 128
            capacity = max(
                1,
                min(
                    32,
                    model.QSA_FIA_QUERY_TILE // q_len,
                    model.QSA_FIA_MASK_BUDGET_BYTES // (q_len * width),
                ),
            )
            for start in range(first, first + count, capacity):
                stop = min(first + count, start + capacity)
                batch = stop - start
                sl = slice(starts[start], starts[stop])
                key, value, pages, width = model.prepare_qsa_fia_paged_kv(
                    k, v, table[start:stop], kv_len
                )
                if batch == 1 or q_len == 1:
                    kwargs = (
                        {"kv_lengths": list(kv_lengths[start:stop])}
                        if batch != 1
                        else {}
                    )
                    model.qsa_fia_attention(
                        q[sl],
                        key,
                        value,
                        compact[sl],
                        visible[sl],
                        kv_len,
                        out[sl],
                        block_table=pages,
                        **kwargs,
                    )
                    continue
                columns = compact.shape[1]
                workspace = mask_ops.get_qsa_fia_mask_workspace(
                    q.device,
                    model.QSA_FIA_QUERY_TILE,
                    model.QSA_FIA_MASK_BUDGET_BYTES,
                    triton.cdiv(columns - 2, 8) * 8,
                )
                mask, selection = mask_ops.build_qsa_fia_mask(
                    compact[sl], visible[sl], kv_len, width, workspace
                )
                result, _ = npu.npu_fused_infer_attention_score_v2(
                    query=q[sl].reshape(batch, q_len, 6 * 256),
                    key=key,
                    value=value,
                    atten_mask=mask.reshape(batch, 1, q_len, width),
                    actual_seq_qlen=[q_len] * batch,
                    actual_seq_kvlen=[kv_len] * batch,
                    num_query_heads=6,
                    num_key_value_heads=1,
                    softmax_scale=0.0625,
                    input_layout="BSH",
                    sparse_mode=0,
                    inner_precise=0,
                    block_table=pages,
                    block_size=128,
                    return_softmax_lse=False,
                )
                mask_ops.copy_qsa_fia_output(
                    result.reshape_as(q[sl]), selection, out[sl]
                )
            first += count
        return out

    return apply


def _ascend_vendor_attention(path):
    if path not in ("fia", "gbsa"):
        raise ValueError(f"Unknown Ascend QSA path {path}")
    try:
        model = import_module(f"vllm_ascend.models.qwen4_exp.{path}")
        if path == "gbsa":
            from vllm_ascend.utils import enable_custom_op

            if not enable_custom_op():
                raise RuntimeError("Could not register the Ascend GBSA extension")
            return model.qsa_gbsa_attention
        mask_ops = import_module("vllm_ascend.ops.triton.qwen4_exp.fia")
        npu = import_module("torch_npu")
    except ImportError:
        return None
    return _vendor_fia(model, mask_ops, npu)


def _run_fia_small(q, k, v, compact, table, visible, q_lengths, kv_lengths, out):
    from flaggems_vllm.runtime.backend._ascend.ops.qsa_sparse_paged_attention import (
        qsa_fia_paged_attention,
    )

    return qsa_fia_paged_attention(
        q, k, v, compact, visible, q_lengths, kv_lengths, out, block_table=table
    )


class AscendQSASmallBenchmark(base.Benchmark):
    def __init__(self, path, reference, candidate):
        super().__init__(
            qsa_baseline.OP_NAME, reference, [torch.bfloat16], gems_op=candidate
        )
        self.path = path
        self.current_case = None

    def record_shapes(self, *args, **kwargs):
        case, rows, blocks, requests, calls = self.current_case
        return {
            "path": self.path,
            "case": case,
            "T": rows,
            "old_blocks": blocks,
            "requests": requests,
            "calls": calls,
            "page_size": 128,
            "gate": False,
        }

    def get_input_iter(self, dtype):
        suite = workload.ASCEND_RECORDS
        core = {1, 38, 103, 104, 105, 160, 164}
        if base.Config.bench_level != base.consts.BenchLevel.COMPREHENSIVE:
            suite = tuple(case for case in suite if case[0] in core)
        for case in suite:
            self.current_case = case
            inputs = workload.build_ascend_case(self.path, case, flaggems_vllm.device)
            q = inputs[0]
            reference = torch.empty_like(q)
            output = torch.empty_like(q)
            print(
                f"QSA {self.path} case={case[0]} T={case[1]} requests={case[3]}",
                flush=True,
            )
            self.torch_op(*inputs, reference)
            self.gems_op(*inputs, output)
            torch.testing.assert_close(output, reference, atol=0.02, rtol=0.016)
            yield (*inputs, output)

    def get_latency(self, op, *args, **kwargs):
        if base.Config.mode != base.consts.BenchMode.KERNEL:
            return super().get_latency(op, *args, **kwargs)
        import math
        from tempfile import TemporaryDirectory

        from triton.backends.ascend.testing import do_bench_npu

        for attempt in range(2):
            with TemporaryDirectory(prefix="qsa_capture_") as profile:
                latency = do_bench_npu(
                    lambda: op(*args, **kwargs),
                    warmup=0,
                    active=1,
                    prof_dir=profile,
                )
            if math.isfinite(latency) and latency > 0:
                return latency
            print(
                f"QSA {self.path} invalid profiler capture {attempt + 1}: {latency}",
                flush=True,
            )
        raise RuntimeError("No valid NPU kernel timing")


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "ascend", reason="Requires the vLLM-Ascend baseline")
@pytest.mark.parametrize("path", ("fia", "gbsa"))
@torch.inference_mode()
def test_qsa_ascend_vendor_benchmark(path):
    from flaggems_vllm.runtime.backend._ascend.ops.qsa_sparse_paged_attention import (
        qsa_gbsa_attention,
    )

    reference = _ascend_vendor_attention(path)
    if reference is None:
        pytest.skip(f"Installed vendor QSA {path} baseline is unavailable")
    candidate = _run_fia_small if path == "fia" else qsa_gbsa_attention
    AscendQSASmallBenchmark(path, reference, candidate).run()
