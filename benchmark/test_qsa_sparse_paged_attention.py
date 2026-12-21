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

import ast
import inspect
import sys
from base64 import urlsafe_b64encode
from contextlib import contextmanager
from functools import lru_cache, partial
from hashlib import sha256
from importlib import import_module, metadata
from importlib.util import module_from_spec, spec_from_file_location
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
import triton

import flaggems_vllm
from baseline import qsa_sparse_paged_attention as qsa_baseline

from . import base

VENDOR = flaggems_vllm.vendor_name


VENDOR_FP8_DTYPES = {
    "metax": torch.float8_e4m3fn,
    "mthreads": torch.float8_e4m3fn,
    "thead": torch.float8_e4m3fn,
    "hygon": torch.float8_e5m2,
}


def build_inputs(record, kv_dtype, device, *, prefill, byte_fp8=False, grouped=False):
    """Build the same packed-index inputs for both implementations."""
    rows, blocks, requests, _ = record
    page_size, table_width, head_dim = 784, 88, 256
    selection_width, count = 2051, 2048
    torch.manual_seed(2)
    q = torch.randn((rows, 6, head_dim), dtype=torch.bfloat16, device=device)
    gate = torch.randn_like(q)
    cache_device = "cpu" if byte_fp8 else device
    kv = torch.randn(
        (blocks, page_size, 1, 2 * head_dim),
        dtype=torch.bfloat16,
        device=cache_device,
    )
    k, v = kv.split(head_dim, dim=-1)
    k_scale = v_scale = 1.0
    if kv_dtype != torch.bfloat16:
        k_scale, v_scale = 0.5, 2.0
        k.div_(k_scale)
        v.div_(v_scale)
        kv = kv.to(kv_dtype)
        if byte_fp8:
            kv = kv.view(torch.uint8).to(device)
        k, v = kv.split(head_dim, dim=-1)
        if kv_dtype == torch.float8_e5m2:
            # The Hygon FlashAttention comparison uses separate FP8 buffers.
            k, v = k.contiguous(), v.contiguous()

    row_ids = torch.arange(rows, device=device, dtype=torch.int32)
    table_positions = torch.arange(requests * table_width, device=device)
    page_order = torch.randperm(blocks, device=device)
    table = page_order[table_positions % blocks].reshape(requests, table_width)
    token_to_req = row_ids * requests // rows
    capacity = table_width * page_size
    indices = torch.full(
        (rows, selection_width + 1), -1, device=device, dtype=torch.int32
    )
    if grouped:
        subpage_count = capacity // 4
        selected = torch.randperm(subpage_count, device=device)[: count // 4]
        starts = ((selected + row_ids[:, None]) % subpage_count) * 4
        lanes = torch.arange(4, device=device)
        indices[:, :count] = (starts[:, :, None] + lanes).flatten(1)
    else:
        selected = torch.randperm(capacity, device=device)[:count]
        indices[:, :count] = (selected + row_ids[:, None]) % capacity
    indices[:, -1] = count
    return (q, k, v, indices, table.to(torch.int32), token_to_req), {
        "use_prefill_config": prefill,
        "k_scale": k_scale,
        "v_scale": v_scale,
        "output_gate": gate,
    }


@lru_cache(maxsize=1)
def _ascend_cache(blocks, device, seed):
    torch.manual_seed(seed + blocks)
    key = torch.randn((blocks, 128, 1, 256), dtype=torch.bfloat16, device=device)
    return key, torch.randn_like(key)


def build_ascend_case(path, case, device, *, request_lengths=None):
    case_id, rows, old_blocks, requests, _calls = case
    blocks = old_blocks * 784 // 128
    base_seed = 7800 if path == "fia" else 2026
    key, value = _ascend_cache(blocks, device, base_seed)
    torch.manual_seed(base_seed + case_id)
    q = torch.randn((rows, 6, 256), dtype=torch.bfloat16, device=device)
    row = torch.arange(rows, dtype=torch.int32, device=device)
    slots = torch.arange(539, dtype=torch.int32, device=device)
    groups = torch.arange(512, dtype=torch.int32, device=device)
    compact = torch.full((rows, 515), -1, dtype=torch.int32, device=device)

    if path == "gbsa":
        req = torch.arange(requests, dtype=torch.int32, device=device)
        table = ((req[:, None] * 539 + slots[None, :]) % blocks).contiguous()
        positions = torch.full((rows,), 65535, dtype=torch.int32, device=device)
        lengths = torch.full((requests,), 65536, dtype=torch.int32, device=device)
        compact[:, :512] = (groups[None, :] * 31 + row[:, None] * 37) % 16384
        return (
            q,
            key,
            value,
            compact,
            table,
            (row % requests).contiguous(),
            positions,
            lengths,
        )

    if request_lengths is None:
        base, remainder = divmod(rows, requests)
        q_lengths = tuple(base + (req < remainder) for req in range(requests))
        q_pages = sum((length + 127) // 128 for length in q_lengths)
        prefix = min(4064, (blocks - q_pages) // requests * 128)
        kv_lengths = tuple(length + prefix for length in q_lengths)
    else:
        q_lengths, kv_lengths = request_lengths
    pos = [
        i
        for q_length, kv_length in zip(q_lengths, kv_lengths)
        for i in range(kv_length - q_length + 1, kv_length + 1)
    ]
    visible = torch.tensor(pos, device=device, dtype=torch.int32)
    full = (visible // 4).clamp_min(1)[:, None]
    count = full.clamp_max(512)
    chosen = (groups[None, :] * full // count + row[:, None] * 37) % full
    compact[:, :512] = torch.where(groups[None, :] < count, chosen, -1)
    physical = torch.randperm(blocks, device=device).to(torch.int32)
    counts = torch.tensor(
        [(n + 127) // 128 for n in kv_lengths], dtype=torch.int32, device=device
    )
    logical = (counts.cumsum(0) - counts)[:, None] + slots
    table = torch.where(
        slots < counts[:, None], physical[logical.clamp_max(blocks - 1).long()], -1
    )
    return q, key, value, compact, table, visible, q_lengths, kv_lengths


def build_auto_inputs(case, request_lengths, phases, device):
    if request_lengths is None and not any(phases):
        q, key, value, compact, table, request, position, lengths = build_ascend_case(
            "gbsa", case, device
        )
        kv_lengths = (65536,) * len(phases)
        q_lengths = (1,) * len(phases)
    else:
        q, key, value, compact, table, visible, q_lengths, kv_lengths = (
            build_ascend_case("fia", case, device, request_lengths=request_lengths)
        )
        # Keep the same set of selected tokens on older candidate kernels that
        # reserve one complete-group slot when a partial causal tail is visible.
        compact[:, 511] = torch.where(visible % 4 == 0, compact[:, 511], -1)
        lengths = torch.tensor(kv_lengths, dtype=torch.int32, device=device)
        request = torch.repeat_interleave(
            torch.arange(len(phases), dtype=torch.int32, device=device),
            torch.tensor(q_lengths, device=device),
            output_size=len(q),
        )
        position = visible - 1
    return (
        (q, key, value, compact, table, request, position, lengths),
        q_lengths,
        kv_lengths,
    )


def reference_sample(inputs, rows, *, group_size=4, group_count=512):
    q, k, v, compact, table, request, position, lengths = inputs
    expected = []
    for row in rows:
        req = int(request[row].item())
        visible = min(int(position[row].item()) + 1, int(lengths[req].item()))
        full_groups = visible // group_size
        group = compact[row, :group_count].cpu().long()
        group = group[(group >= 0) & (group < full_groups)]
        tokens = (group[:, None] * group_size + torch.arange(group_size)).flatten()
        if visible % group_size:
            tokens = torch.cat(
                (tokens, torch.arange(full_groups * group_size, visible))
            )
        if not len(tokens):
            expected.append(torch.zeros(q.shape[1:], dtype=torch.float32))
            continue
        pages = table[req, (tokens // 128).to(q.device)].long()
        offsets = (tokens % 128).to(q.device)
        keys = k[pages, offsets, 0].cpu().float()
        values = v[pages, offsets, 0].cpu().float()
        scores = q[row].cpu().float() @ keys.T * (q.shape[-1] ** -0.5)
        expected.append(scores.softmax(dim=-1) @ values)
    return torch.stack(expected)


# vLLM-MUSA PR #347, patches 0207 and 0215.
# https://github.com/MooreThreads/vllm-musa/pull/347
MTHREADS_SOURCE_SHA256 = (
    "14075e12d62b1c0fd732f11a7e532e5a370a398fe7d6a55e2ed25a668640cb50"
)
# vLLM 8b10bda, with the SAIL selector injected after loading.
# https://github.com/vllm-project/vllm/blob/8b10bda57ceab3a741d2fb3718af48cef691023e/vllm/models/qwen4_exp/nvidia/ops/qsa.py
THEAD_SOURCE_SHA256 = "cac685c7b31c32064be1251570b963b360f98e323dfae3f39d4f5bb5e67f7be8"
ENTRY = "qsa_sparse_paged_attention"
KERNELS = {"_qsa_sparse_paged_gqa_splitk_kernel", "_qsa_merge_splitk_kernel"}
GATE_NAMES = {
    "output_gate",
    "output_gate_ptr",
    "output_gate_view",
    "stride_output_gate_row",
    "stride_output_gate_head",
}


def _gate_argument(node):
    return isinstance(node, ast.Name) and node.id in GATE_NAMES


class _RemoveGate(ast.NodeTransformer):
    def visit_Assign(self, node):
        if any(_gate_argument(target) for target in node.targets):
            return None
        if (
            isinstance(node.value, ast.BinOp)
            and isinstance(node.value.op, ast.Mult)
            and ast.unparse(node.value.right) == "tl.sigmoid(output_gate)"
        ):
            return None
        return self.generic_visit(node)

    def visit_Assert(self, node):
        if ast.unparse(node.test) == "output_gate.is_contiguous()":
            return None
        return self.generic_visit(node)

    def visit_Call(self, node):
        node.args = [
            arg
            for arg in node.args
            if not _gate_argument(arg)
            and not (
                isinstance(arg, ast.Call)
                and ast.unparse(arg.func) == "output_gate_view.stride"
            )
        ]
        return self.generic_visit(node)


def _ungated_source(source, expected_sha256):
    if sha256(source).hexdigest() != expected_sha256:
        raise ValueError("The ungated benchmark requires the pinned vendor QSA source")
    module = ast.parse(source)
    # The specialized module serves only the attention benchmark.
    module.body = [
        node
        for node in module.body
        if not (
            isinstance(node, ast.FunctionDef)
            and node.name == "warmup_qsa_sparse_paged_attention"
        )
        and not (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in node.targets
            )
        )
    ]
    for node in module.body:
        if not isinstance(node, ast.FunctionDef) or node.name not in KERNELS | {ENTRY}:
            continue
        node.args.args = [arg for arg in node.args.args if arg.arg not in GATE_NAMES]
        keyword_args = [
            (arg, default)
            for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults)
            if arg.arg not in GATE_NAMES
        ]
        node.args.kwonlyargs = [arg for arg, _ in keyword_args]
        node.args.kw_defaults = [default for _, default in keyword_args]
        _RemoveGate().visit(node)
        if any(_gate_argument(child) for child in ast.walk(node)):
            raise ValueError(f"Gate references remain in {node.name}")
    return ast.unparse(module) + "\n"


@contextmanager
def ungated_baseline(source, expected_sha256, *, select_config=None):
    code = _ungated_source(source.read_bytes(), expected_sha256)
    with TemporaryDirectory(prefix="qsa_ungated_") as directory:
        path = Path(directory) / "qsa.py"
        path.write_text(code, encoding="utf-8")
        spec = spec_from_file_location(Path(directory).name, path)
        module = module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            if select_config is not None:
                module._select_config = select_config
            yield module.qsa_sparse_paged_attention
        finally:
            del sys.modules[spec.name]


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
        if sha256(source.read_bytes()).hexdigest() != MTHREADS_SOURCE_SHA256:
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
    VENDOR == "ascend" or VENDOR in VENDOR_FP8_DTYPES,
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

    def record_result(self, data):
        # optest reads details from the pytest mark and expects one group per dtype.
        base.update_result(qsa_baseline.OP_NAME, data, merge_by_dtype=True)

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
            [torch.bfloat16, VENDOR_FP8_DTYPES[VENDOR]],
            gems_op=candidate,
        )

    def get_input_iter(self, dtype):
        for record in self.shapes:
            args, kwargs = build_inputs(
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
    with ungated_baseline(source, MTHREADS_SOURCE_SHA256) as reference:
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
    def __init__(self, vendor, candidate, prefill, *, packed):
        self.prefill = prefill
        self.packed = packed
        dtypes = [torch.bfloat16]
        if packed:
            dtypes.append(torch.float8_e4m3fn)
        interface = "packed" if packed else "small"
        super().__init__(
            f"{qsa_baseline.OP_NAME}_metax_{interface}",
            vendor,
            dtypes,
            gems_op=candidate,
        )

    def get_input_iter(self, dtype):
        for record in self.shapes:
            args, kwargs = build_inputs(
                record,
                dtype,
                self.device,
                prefill=self.prefill,
                grouped=not self.packed,
            )
            if not self.packed:
                # The v0.29 model supplies a compression ratio and leaves the hint unset.
                kwargs = dict(use_prefill_config=self.prefill, compress_ratio=4)
            kwargs["out"] = torch.empty_like(args[0])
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
    if not callable(vendor):
        pytest.skip("Install the vLLM-MetaX QSA baseline")
    parameters = inspect.signature(vendor).parameters.keys()
    packed = {"k_scale", "v_scale", "output_gate"} <= parameters
    if not packed and not {"compress_ratio", "selection_count_hint"} <= parameters:
        pytest.skip("Unsupported vLLM-MetaX QSA baseline signature")
    if not base.Config.query:
        _check_metax_compiler()
        if not packed:
            assert (
                base.Config.mode == base.consts.BenchMode.CUDAGRAPH
            ), "Use --mode cudagraph for the legacy MetaX QSA baseline"
    backend = import_module(
        "flaggems_vllm.runtime.backend._metax.ops.qsa_sparse_paged_attention"
    )
    candidate = (
        backend.qsa_sparse_paged_attention_vllm
        if packed
        else backend.qsa_sparse_paged_attention
    )
    MetaXQSABenchmark(vendor, candidate, prefill, packed=packed).run()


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
    source_sha256 = THEAD_SOURCE_SHA256
    if sha256(path.read_bytes()).hexdigest() != source_sha256:
        pytest.skip("Install the vLLM 8b10bda QSA source or its ungated SAIL version")
    with ungated_baseline(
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
            args, outer = build_inputs(record, dtype, self.device, prefill=False)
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


def _ascend_full_page_decode(case_id, shape, device):
    from vllm_ascend.ops import gbsa

    from flaggems_vllm.runtime.backend._ascend.ops.qsa_sparse_paged_attention import (
        QSAFullPageDecodeMetadata,
        qsa_sparse_paged_attention_vllm,
    )

    rows, old_blocks, requests, _ = shape
    assert rows == requests
    head_dim = page_size = 128
    query_heads, selected_pages = 6, 16
    visible_pages, table_width = 512, 539
    cache_pages = old_blocks * 784 // page_size
    seed = 2026 + case_id
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((rows, query_heads, head_dim), generator=generator).to(
        device, dtype=torch.bfloat16
    )
    k = torch.randn((cache_pages, page_size, 1, head_dim), dtype=q.dtype, device=device)
    v = torch.randn_like(k)
    request_cpu = torch.arange(rows, dtype=torch.int32, device="cpu")
    slots = torch.arange(table_width, dtype=torch.int32, device="cpu")
    table = ((request_cpu[:, None] * table_width + slots) % cache_pages).to(device)
    slots = torch.arange(selected_pages, dtype=torch.int32, device="cpu")
    pages = (request_cpu[:, None] * 37 + slots * 31) % visible_pages
    pages = pages.sort(dim=1).values.to(device)
    request = request_cpu.to(device)
    tokens = (
        pages[:, :, None] * page_size
        + torch.arange(page_size, dtype=torch.int32, device=device)
    ).flatten(1)
    packed = torch.cat((tokens, torch.full_like(tokens[:, :1], tokens.shape[1])), dim=1)
    visible = torch.full_like(request, visible_pages * page_size)
    counts = torch.full((1, rows), selected_pages, dtype=torch.int32, device=device)
    sparse = pages.unsqueeze(0)
    block_shape = [1, page_size]
    gate = torch.zeros(q.shape, dtype=torch.float32, device=device)
    metadata = QSAFullPageDecodeMetadata(logical_pages=pages)
    vendor_args = dict(
        cu_seqlens_q=torch.arange(rows + 1, dtype=torch.int64, device=device),
        seqused_kv=visible,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=1,
        quant_mode=0,
        softmax_precision=0,
        residual_block_mode=0,
        is_consistent_topk=False,
    )

    def vendor_attention():
        vendor_metadata = gbsa.generic_block_sparse_attention_metadata(
            sparse,
            counts,
            query_heads,
            1,
            head_dim,
            block_shape,
            max_seqlen_q=1,
            max_seqlen_kv=table_width * page_size,
            **vendor_args,
        )
        result, _ = gbsa.generic_block_sparse_attention(
            q,
            k,
            v,
            sparse,
            counts,
            block_shape,
            metadata=vendor_metadata,
            block_table=table,
            softmax_scale=head_dim**-0.5,
            **vendor_args,
        )
        return result

    def vendor(_out):
        return (vendor_attention().float() * gate.sigmoid()).to(q.dtype)

    def candidate(out):
        return qsa_sparse_paged_attention_vllm(
            q,
            k,
            v,
            packed,
            table,
            request,
            False,
            out=out,
            output_gate=gate,
            ascend_metadata=metadata,
        )

    samples = sorted({0, rows // 2, rows - 1})
    independent = reference_sample(
        (q, k, v, pages, table, request, visible - 1, visible),
        samples,
        group_size=page_size,
        group_count=selected_pages,
    )
    tolerance = dict(atol=0.02, rtol=0.016)
    reference = vendor_attention()
    torch.testing.assert_close(
        reference[samples].cpu().float(), independent, **tolerance
    )
    output = torch.empty_like(q)
    actual = candidate(output)
    torch.testing.assert_close(
        actual[samples].cpu().float(), independent * 0.5, **tolerance
    )
    torch.testing.assert_close(
        actual, (reference.float() * gate.sigmoid()).to(q.dtype), **tolerance
    )
    return output, {"vendor": vendor, "candidate": candidate}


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
            self.current_case = {
                "case": case_id,
                "T": rows,
                "requests": requests,
                "old_blocks": blocks,
                "calls": calls,
                "phase": "prefill" if any(phases) else "decode",
                "page_size": 128,
                "head_dim": 256,
                "block_shape_y": 4,
                "gate": False,
                "prefill_requests": sum(phases),
                "correctness": "matched_vendor_and_fp32_sample",
                "timing_boundary": "device_preparation_attention_and_merge",
            }
            inputs, q_lengths, kv_lengths = build_auto_inputs(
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
            fallback_reason = None
            try:
                vendor(reference)
            except RuntimeError as exc:
                # On 910B4 with the optest CANN 9.2.1 image, vendor GBSA metadata
                # accepts D128/G128 Decode and can reject the D256/G4 inputs here.
                message = str(exc)
                known_gbsa_limit = (
                    "aclnnGenericBlockSparseAttentionMetadata" in message
                    and (
                        "headDim currently only supports 128, but got 256" in message
                        or "blockShapeY currently only supports 128, but got 4"
                        in message
                    )
                )
                if any(phases) or not known_gbsa_limit:
                    raise
                fallback_reason = message
            if fallback_reason is not None:
                self.current_case.update(
                    head_dim=128,
                    block_shape_y=128,
                    gate=True,
                    selected_pages=16,
                    candidate_route="full_page_decode",
                    timing_boundary="metadata_attention_and_gate_from_prebuilt_indices",
                    fallback_reason=fallback_reason.strip(),
                )
                yield _ascend_full_page_decode(case_id, shape, self.device)
                continue
            assert candidate(output) == rows
            torch.testing.assert_close(output, reference, atol=0.02, rtol=0.016)
            indices = sorted({0, rows // 2, rows - 1})
            independent = reference_sample(inputs, indices)
            for actual in (reference, output):
                torch.testing.assert_close(
                    actual[indices].cpu().float(), independent, atol=0.02, rtol=0.016
                )

            yield output, {"vendor": vendor, "candidate": candidate}


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "ascend", reason="Requires the vLLM-Ascend baseline")
@torch.inference_mode()
def test_qsa_ascend_auto_benchmark():
    dispatch = _installed_module("vllm_ascend.models.qwen4_exp.attention_dispatch")
    if dispatch is None or hasattr(dispatch, "prepare_qsa_union_batches"):
        pytest.skip("Install the vLLM-Ascend v0.32.0rc1 QSA baseline")
    from vllm_ascend.utils import enable_custom_op

    from flaggems_vllm.runtime.backend._ascend.ops.qsa_sparse_paged_attention import (
        _load_fia_kernels,
    )

    if not enable_custom_op():
        pytest.fail("Could not register the Ascend QSA extensions")
    if not base.Config.query:
        try:
            _load_fia_kernels()
        except RuntimeError as exc:
            pytest.skip(str(exc))
    AscendQSAAutoBenchmark(dispatch).run()
