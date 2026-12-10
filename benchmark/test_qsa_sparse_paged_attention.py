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
import math
import sys
from base64 import urlsafe_b64encode
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from importlib import import_module, metadata
from itertools import accumulate, groupby
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import torch
import triton

import flaggems_vllm
from baseline import _qsa_ungated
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


def _vendor_native(vendor):
    """Resolve the installed QSA baseline for the selected backend."""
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
        if (
            sha256(source.read_bytes()).hexdigest()
            != _qsa_ungated.MTHREADS_SOURCE_SHA256
        ):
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
    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))
    DEFAULT_SHAPES = workload.REPRESENTATIVE_RECORDS
    DEFAULT_SHAPE_DESC = "query rows, physical KV pages, requests, recorded call count"

    def set_shapes(self, shape_file_path=None):
        path = Path(shape_file_path or self.DEFAULT_SHAPE_FILES)
        super().set_shapes(str(path))
        if (
            path.resolve() == Path(self.DEFAULT_SHAPE_FILES).resolve()
            and base.Config.bench_level == base.consts.BenchLevel.COMPREHENSIVE
            and not base.Config.query
        ):
            self.shapes = workload.RECORDS
        if any(
            len(shape) != 4
            or any(not isinstance(dim, int) or dim < 1 for dim in shape)
            or shape[2] > shape[0]
            for shape in self.shapes
        ):
            raise ValueError(f"Expected QSA shapes as {self.DEFAULT_SHAPE_DESC}")


class AscendQSARecordedBenchmark(_RecordedQSABenchmark):
    def ascend_cases(self):
        recorded_ids = {tuple(case[1:]): case[0] for case in workload.ASCEND_RECORDS}
        for index, shape in enumerate(self.shapes, len(workload.RECORDS) + 1):
            yield (recorded_ids.get(shape, index), *shape)


class VendorQSASparsePagedAttentionBenchmark(_RecordedQSABenchmark):
    def __init__(self, reference, candidate, prefill):
        self.prefill = prefill
        super().__init__(
            f"{qsa_baseline.OP_NAME}_{VENDOR}_small",
            reference,
            [torch.bfloat16, workload.VENDOR_FP8_DTYPES[VENDOR]],
            gems_op=candidate,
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
            kwargs.pop("output_gate")
            kwargs["out"] = torch.empty_like(args[0])
            # Compare the full output outside the timed calls.
            baseline_kwargs = dict(kwargs, out=torch.empty_like(args[0]))
            expected = self.torch_op(*args, **baseline_kwargs)
            actual = self.gems_op(*args, **kwargs)
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.016)
            yield (*args, kwargs)


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "mthreads", reason="Requires the MThreads backend")
@pytest.mark.parametrize("prefill", [True, False], ids=["prefill", "decode"])
@torch.inference_mode()
def test_qsa_mthreads_small_benchmark(prefill):
    vendor = _vendor_native(VENDOR)
    if vendor is None:
        pytest.skip("Install the vLLM-MUSA QSA with PR #347 patches 0207 and 0215")
    candidate = partial(flaggems_vllm.qsa_sparse_paged_attention, output_gate=None)
    source = Path(inspect.getsourcefile(vendor))
    with _qsa_ungated.ungated_baseline(
        source, _qsa_ungated.MTHREADS_SOURCE_SHA256
    ) as reference:
        VendorQSASparsePagedAttentionBenchmark(reference, candidate, prefill).run()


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


def _observe_metax_vendor_path(op, call):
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
    return result, sorted(seen)


def _metax_bf16_candidate(
    candidate,
    q,
    k_cache,
    v_cache,
    logical_indices,
    block_table,
    token_to_req,
    use_prefill_config,
    out=None,
    compress_ratio=None,
    selection_count_hint=None,
):
    """Expose the vendor's BF16 signature for the timed candidate."""
    return candidate(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config=use_prefill_config,
        out=out,
        compress_ratio=compress_ratio,
        selection_count_hint=selection_count_hint,
    )


class MetaXQSABenchmark(_RecordedQSABenchmark):
    def __init__(self, vendor, candidate, select_path, prefill):
        self.prefill = prefill
        self.select_path = select_path
        self.routes = {}
        super().__init__(
            f"{qsa_baseline.OP_NAME}_metax_small",
            vendor,
            [torch.bfloat16],
            gems_op=candidate,
        )

    def record_shapes(self, *args, **kwargs):
        return {"inputs": super().record_shapes(*args, **kwargs), **self.routes}

    def get_input_iter(self, dtype):
        for record in self.shapes:
            args, kwargs = workload.build_inputs(
                record, dtype, self.device, prefill=self.prefill, grouped=True
            )
            # The synthetic workload uses four-token groups. The v0.29 model
            # supplies a compression ratio and leaves the count hint unset.
            kwargs = dict(
                use_prefill_config=kwargs["use_prefill_config"],
                compress_ratio=4,
                out=torch.empty_like(args[0]),
            )
            baseline_kwargs = dict(kwargs, out=torch.empty_like(args[0]))
            expected, vendor_routes = _observe_metax_vendor_path(
                self.torch_op, partial(self.torch_op, *args, **baseline_kwargs)
            )
            actual = self.gems_op(*args, **kwargs)
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.016)
            self.routes = {
                "vendor_paths": vendor_routes,
                "candidate_path": self.select_path(*args[:4], 4, None),
            }
            yield (*args, kwargs)


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "metax", reason="Requires the MetaX backend")
@pytest.mark.parametrize("prefill", [True, False], ids=["prefill", "decode"])
@torch.inference_mode()
def test_qsa_metax_small_benchmark(prefill):
    vendor = metax_vendor_entry()
    if not callable(vendor) or not metax_uses_small_interface(vendor):
        pytest.skip("Install the MetaX v0.29/v0.30 BF16 QSA baseline")
    if not base.Config.query:
        _check_metax_compiler()
        assert (
            base.Config.mode == base.consts.BenchMode.CUDAGRAPH
        ), "Use --mode cudagraph"
    source = Path(inspect.getsourcefile(vendor))
    print(
        f"MetaX QSA baseline: {source} sha256={sha256(source.read_bytes()).hexdigest()}"
    )
    backend = import_module(
        "flaggems_vllm.runtime.backend._metax.ops.qsa_sparse_paged_attention"
    )
    candidate = partial(_metax_bf16_candidate, backend.qsa_sparse_paged_attention)
    vendor_params, candidate_params = (
        [
            param.replace(annotation=inspect.Parameter.empty)
            for param in inspect.signature(op).parameters.values()
        ]
        for op in (vendor, candidate)
    )
    assert vendor_params == candidate_params
    MetaXQSABenchmark(vendor, candidate, backend._select_bf16_path, prefill).run()


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "thead", reason="Requires the T-Head backend")
@pytest.mark.parametrize("prefill", [True, False], ids=["prefill", "decode"])
@torch.inference_mode()
def test_qsa_thead_small_benchmark(prefill):
    reference = _vendor_native("thead")
    if not callable(reference):
        pytest.skip("Install vLLM QSA and activate the SAIL scheduling patch")
    module = inspect.getmodule(reference)
    kernel = getattr(module, "_qsa_sparse_paged_gqa_splitk_kernel", None)
    candidate = partial(flaggems_vllm.qsa_sparse_paged_attention, output_gate=None)
    if "HAS_OUTPUT_GATE" in getattr(kernel, "arg_names", ()):
        reference = partial(reference, output_gate=None)
        VendorQSASparsePagedAttentionBenchmark(reference, candidate, prefill).run()
        return

    path = Path(inspect.getsourcefile(reference))
    source_sha256 = _qsa_ungated.THEAD_SOURCE_SHA256
    if sha256(path.read_bytes()).hexdigest() != source_sha256:
        pytest.skip("Install the vLLM 8b10bda QSA source or its ungated SAIL version")
    with _qsa_ungated.ungated_baseline(
        path, source_sha256, select_config=module._select_config
    ) as reference:
        VendorQSASparsePagedAttentionBenchmark(reference, candidate, prefill).run()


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
    candidate = getattr(backend, f"sparse_gqa_paged_attn{suffix}_func")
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


class AscendQSASmallBenchmark(AscendQSARecordedBenchmark):
    def __init__(self, path, reference, candidate):
        super().__init__(
            f"{qsa_baseline.OP_NAME}_ascend_{path}",
            reference,
            [torch.bfloat16],
            gems_op=candidate,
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
        for case in self.ascend_cases():
            if (case[1] == case[3]) != (self.path == "gbsa"):
                continue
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


def _ascend_vendor_dispatch(inputs, starts, phases, kv_lengths):
    """Run the request planner and QSA entry from the installed vendor image."""
    from vllm_ascend.utils import enable_custom_op

    if not enable_custom_op():
        raise RuntimeError("Could not register the Ascend QSA extensions")
    from vllm_ascend.models.qwen4_exp import attention_dispatch as dispatch

    q, k, v, table, position, lengths = (*inputs[:3], inputs[4], *inputs[6:])
    union = hasattr(dispatch, "prepare_qsa_union_batches")
    starts_cpu = torch.tensor(starts, device="cpu")
    phases_cpu = torch.tensor(phases, device="cpu")
    if union:
        plan = (
            dispatch.build_qsa_request_plan(starts_cpu, len(q), phases_cpu)
            if any(phases)
            else None
        )
        fia_phases = phases
        entries = (
            ("qsa_union_gbsa_attention", "union_gbsa"),
            ("qsa_union_gbsa_attention_batch", "union_gbsa_batch"),
            ("qsa_gbsa_attention", "gbsa"),
        )

        def apply(out):
            prepared_plan = plan
            if plan is not None:
                visible = (position + 1).clamp_min(0)
                prepared_plan = dispatch.prepare_qsa_union_batches(
                    plan, visible, lengths, table
                )
            return dispatch.dispatch_qsa_attention(*inputs, out, prepared_plan)

    else:
        plan = (
            dispatch.build_qsa_request_plan(
                starts_cpu, torch.tensor(kv_lengths, device="cpu"), len(q), phases_cpu
            )
            if any(phases)
            else None
        )
        fia_requests = plan.fia_requests if plan is not None else ()
        fia_ids = {entry.request_index for entry in fia_requests}
        fia_phases = tuple(index in fia_ids for index in range(len(phases)))
        entries = (("qsa_fia_attention", "fia"), ("qsa_gbsa_attention", "gbsa"))

        # The model normally supplies this separate dense view for a first chunk.
        # Construct it outside timing only for cases whose vendor plan uses it.
        dense_k, dense_v = None, None
        dense_requests = tuple(
            entry for entry in fia_requests if not entry.use_paged_kv
        )
        if dense_requests:
            layout = (len(q), *k.shape[2:])
            dense_k, dense_v = k.new_empty(layout), v.new_empty(layout)
            for entry in dense_requests:
                rows = slice(entry.query_start, entry.fia_query_end)
                loc = position[rows].long()
                pages = table[entry.request_index, loc // k.shape[1]].long()
                offsets = loc % k.shape[1]
                dense_k[rows], dense_v[rows] = k[pages, offsets], v[pages, offsets]

        def apply(out):
            return dispatch.dispatch_qsa_attention(
                q, dense_k, dense_v, *inputs[1:], out, plan
            )

    def observe(out):
        calls = []

        def record(op, name):
            def wrapper(query, *args, **kwargs):
                calls.append((name, len(query)))
                return op(query, *args, **kwargs)

            return wrapper

        with ExitStack() as hooks:
            for method, name in entries:
                hooks.enter_context(
                    patch.object(
                        dispatch, method, record(getattr(dispatch, method), name)
                    )
                )
            apply(out)
        return calls

    return apply, observe, fia_phases


class AscendQSAAutoBenchmark(AscendQSARecordedBenchmark):
    def __init__(self):
        super().__init__(
            f"{qsa_baseline.OP_NAME}_ascend_auto",
            lambda out, **ops: ops["vendor"](out),
            [torch.bfloat16],
            gems_op=lambda out, **ops: ops["candidate"](out),
        )

    def record_shapes(self, *args, **kwargs):
        return self.current_case

    def get_input_iter(self, dtype):
        from flaggems_vllm.runtime.backend._ascend.ops.qsa_sparse_paged_attention import (
            QSAModelMetadata,
            QSARequestLayout,
            run_compact_attention,
        )

        layout_factory = (
            QSARequestLayout.for_vllm_ascend_032
            if metadata.version("vllm-ascend") == "0.32.0rc1"
            else QSARequestLayout
        )
        for case in self.ascend_cases():
            case_id, rows, blocks, requests, calls = case
            phases = (rows != requests,) * requests
            inputs, q_lengths, kv_lengths = workload.build_auto_inputs(
                case, None, phases, self.device
            )
            q, k, v, compact, table, request, position, lengths = inputs
            starts = tuple(accumulate(q_lengths, initial=0))
            vendor, observe_vendor, fia_phases = _ascend_vendor_dispatch(
                inputs, starts, phases, kv_lengths
            )
            layout = layout_factory(starts, kv_lengths, phases, rows)
            request_metadata = QSAModelMetadata(
                compact, position, lengths, None, layout
            )

            def candidate(out, trace=None):
                return run_compact_attention(
                    q, k, v, table, request, out, request_metadata, trace=trace
                )

            reference = torch.full_like(q, float("nan"))
            output = torch.full_like(q, float("nan"))
            vendor_trace = observe_vendor(reference)
            candidate_trace = []
            assert candidate(output, candidate_trace) == rows
            torch.testing.assert_close(output, reference, atol=0.02, rtol=0.016)
            indices = sorted({0, rows // 2, rows - 1})
            independent = workload.reference_sample(inputs, indices)
            for actual in (reference, output):
                torch.testing.assert_close(
                    actual[indices].cpu().float(), independent, atol=0.02, rtol=0.016
                )

            prefill_rows = sum(
                length for length, phase in zip(q_lengths, phases) if phase
            )
            expected_fia_rows = [
                row
                for start, stop, use_fia in zip(starts, starts[1:], fia_phases)
                if use_fia
                for row in range(start, stop)
            ]
            candidate_fia_rows = [
                row
                for path, start, stop in candidate_trace
                if path == "fia"
                for row in range(start, stop)
            ]
            assert candidate_fia_rows == expected_fia_rows
            fia_rows = len(candidate_fia_rows)
            assert (
                sum(count for path, count in vendor_trace if path != "gbsa") == fia_rows
            )
            assert sum(count for _, count in vendor_trace) == rows
            self.current_case = {
                "case": case_id,
                "T": rows,
                "requests": requests,
                "old_blocks": blocks,
                "calls": calls,
                "page_size": 128,
                "gate": False,
                "metadata": "synthetic_from_recorded_shape",
                "prefill_requests": sum(phases),
                "prefill_rows": prefill_rows,
                "candidate_fia_rows": fia_rows,
                "kv_min": min(kv_lengths),
                "kv_max": max(kv_lengths),
                "q_max": max(q_lengths),
                "vendor_paths": vendor_trace,
                "candidate_paths": candidate_trace,
                "correctness": "matched_vendor_and_fp32_sample",
                "timing_boundary": "device_preparation_attention_and_merge",
            }
            print(
                f"QSA routes {case_id}: {vendor_trace} vs {candidate_trace}", flush=True
            )
            yield output, {"vendor": vendor, "candidate": candidate}

    def get_latency(self, op, *args, **kwargs):
        if base.Config.mode != base.consts.BenchMode.KERNEL:
            return super().get_latency(op, *args, **kwargs)
        from triton.backends.ascend.testing import do_bench_npu

        samples = []
        for _ in range(5):
            with TemporaryDirectory(prefix="qsa_auto_capture_") as profile:
                latency = do_bench_npu(
                    lambda: op(*args, **kwargs), warmup=0, active=1, prof_dir=profile
                )
            if latency is not None and math.isfinite(latency) and latency > 0:
                samples.append(latency)
                if len(samples) == 2:
                    return median(samples)
        raise RuntimeError(f"Insufficient valid NPU kernel timing samples: {samples}")


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "ascend", reason="Requires the vLLM-Ascend baseline")
@torch.inference_mode()
def test_qsa_ascend_auto_benchmark():
    if _installed_module("vllm_ascend.models.qwen4_exp.attention_dispatch") is None:
        pytest.skip("Install the vLLM-Ascend QSA dispatcher")
    AscendQSAAutoBenchmark().run()
