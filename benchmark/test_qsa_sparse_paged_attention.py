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
from base64 import urlsafe_b64encode
from functools import partial
from hashlib import sha256
from importlib import import_module, metadata
from itertools import accumulate
from pathlib import Path

import pytest
import torch
import triton

import flaggems_vllm
from baseline import qsa_sparse_paged_attention as qsa_baseline

from . import _qsa_ungated
from . import _qsa_workload as workload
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
    DEFAULT_SHAPES = ()
    DEFAULT_SHAPE_DESC = "query rows, physical KV pages, requests, recorded call count"

    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path or self.DEFAULT_SHAPE_FILES)
        if not self.shapes or any(
            len(shape) != 4
            or any(not isinstance(dim, int) or dim < 1 for dim in shape)
            or shape[2] > shape[0]
            for shape in self.shapes
        ):
            raise ValueError(f"Expected QSA shapes as {self.DEFAULT_SHAPE_DESC}")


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
    if not active:
        pytest.fail("Load the MetaX build of FlagTree Triton to run this benchmark")


class MetaXQSABenchmark(_RecordedQSABenchmark):
    def __init__(self, vendor, candidate, prefill):
        self.prefill = prefill
        super().__init__(
            f"{qsa_baseline.OP_NAME}_metax_small",
            vendor,
            [torch.bfloat16],
            gems_op=candidate,
        )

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
            expected = self.torch_op(*args, **baseline_kwargs)
            actual = self.gems_op(*args, **kwargs)
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.016)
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
    backend = import_module(
        "flaggems_vllm.runtime.backend._metax.ops.qsa_sparse_paged_attention"
    )
    MetaXQSABenchmark(vendor, backend.qsa_sparse_paged_attention, prefill).run()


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
            # Historical BF16/E5M2 full-suite results bound the vendor/candidate
            # absolute difference below 0.0033 with the same FP32 reference.
            flaggems_vllm.testing.assert_close(actual, expected, q.dtype, atol=0.005)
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


def _ascend_vendor_dispatch(dispatch, inputs, starts, phases, kv_lengths):
    """Adapt the benchmark inputs to the vLLM-Ascend v0.32 dispatcher."""
    q, k, v, _, table, _, position, _ = inputs
    plan = None
    if any(phases):
        plan = dispatch.build_qsa_request_plan(
            torch.tensor(starts, device="cpu"),
            torch.tensor(kv_lengths, device="cpu"),
            len(q),
            torch.tensor(phases, device="cpu"),
        )

    # As in the model, supply a dense view only for first-chunk requests.
    dense_k, dense_v = None, None
    if plan is not None:
        dense_requests = [req for req in plan.fia_requests if not req.use_paged_kv]
        if dense_requests:
            layout = (len(q), *k.shape[2:])
            dense_k, dense_v = k.new_empty(layout), v.new_empty(layout)
            for req in dense_requests:
                rows = slice(req.query_start, req.fia_query_end)
                loc = position[rows].long()
                pages = table[req.request_index, loc // k.shape[1]].long()
                offsets = loc % k.shape[1]
                dense_k[rows], dense_v[rows] = k[pages, offsets], v[pages, offsets]

    def apply(out):
        return dispatch.dispatch_qsa_attention(
            q, dense_k, dense_v, *inputs[1:], out, plan
        )

    return apply


class AscendQSAAutoBenchmark(_RecordedQSABenchmark):
    def __init__(self, dispatch):
        self.dispatch = dispatch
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

        for case_id, shape in enumerate(self.shapes, 1):
            rows, blocks, requests, calls = shape
            phases = (rows != requests,) * requests
            inputs, q_lengths, kv_lengths = workload.build_auto_inputs(
                (case_id, *shape), None, phases, self.device
            )
            q, k, v, compact, table, request, position, lengths = inputs
            starts = tuple(accumulate(q_lengths, initial=0))
            vendor = _ascend_vendor_dispatch(
                self.dispatch, inputs, starts, phases, kv_lengths
            )
            layout = QSARequestLayout.for_vllm_ascend_032(
                starts, kv_lengths, phases, rows
            )
            request_metadata = QSAModelMetadata(
                compact, position, lengths, None, layout
            )

            candidate = partial(
                run_compact_attention,
                q,
                k,
                v,
                table,
                request,
                metadata=request_metadata,
            )

            reference = torch.full_like(q, float("nan"))
            output = torch.full_like(q, float("nan"))
            vendor(reference)
            assert candidate(output) == rows
            torch.testing.assert_close(output, reference, atol=0.02, rtol=0.016)
            indices = sorted({0, rows // 2, rows - 1})
            independent = workload.reference_sample(inputs, indices)
            for actual in (reference, output):
                torch.testing.assert_close(
                    actual[indices].cpu().float(), independent, atol=0.02, rtol=0.016
                )

            self.current_case = {
                "case": case_id,
                "T": rows,
                "requests": requests,
                "old_blocks": blocks,
                "calls": calls,
                "page_size": 128,
                "gate": False,
                "prefill_requests": sum(phases),
                "correctness": "matched_vendor_and_fp32_sample",
                "timing_boundary": "device_preparation_attention_and_merge",
            }
            yield output, {"vendor": vendor, "candidate": candidate}


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "ascend", reason="Requires the vLLM-Ascend baseline")
@torch.inference_mode()
def test_qsa_ascend_auto_benchmark():
    dispatch = _installed_module("vllm_ascend.models.qwen4_exp.attention_dispatch")
    if dispatch is None or hasattr(dispatch, "prepare_qsa_union_batches"):
        pytest.skip("Install the vLLM-Ascend v0.32.0rc1 QSA baseline")
    from vllm_ascend.utils import enable_custom_op

    if not enable_custom_op():
        pytest.fail("Could not register the Ascend QSA extensions")
    AscendQSAAutoBenchmark(dispatch).run()
