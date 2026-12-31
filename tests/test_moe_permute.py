# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Shared NVIDIA/MUSA/PPU/MetaX/Hygon/Ascend cases with independent reference outputs.

Keep every test name and parameter axis shared. Device APIs and the reference
provider vary by platform; the candidate always comes from flaggems_vllm.
Ascend, Hygon and MetaX use CPU PyTorch mapping, stable argsort and indexing as their oracle;
candidate computation, including captured graphs, runs on the real device.
"""

import importlib
import importlib.machinery
import importlib.metadata
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from types import ModuleType, SimpleNamespace

import pytest
import torch

import flaggems_vllm as gems
from baseline import moe_permute as workload
from flaggems_vllm import MoEPermuteScratch, moe_permute

# NGC vLLM 0.31 lacks the 0.32 MoE scratch API. Use the same
# independent reference as other backends while exercising the CUDA candidate.
_USE_NATIVE_REFERENCE = (
    gems.vendor_name == "nvidia"
    and importlib.metadata.version("vllm").split("+")[0] != "0.31.0"
)
_IS_METAX = gems.vendor_name == "metax"
_IS_HYGON = gems.vendor_name == "hygon"
_IS_ASCEND = gems.vendor_name == "ascend"
_TEST_DEVICE = gems.device
_device_fn = gems.runtime.torch_device_fn
_NATIVE_BUILD_INPUTS = workload.build_inputs
_NATIVE_BUILD_VLLM_INPUTS = workload.build_vllm_inputs


@pytest.fixture(scope="module", autouse=True)
def _require_accuracy_dependencies():
    if _TEST_DEVICE == "cpu" or not _device_fn.is_available():
        pytest.fail(
            "moe_permute accuracy requires an available accelerator", pytrace=False
        )
    if _USE_NATIVE_REFERENCE and workload.native() is None:
        pytest.fail(workload.NATIVE_UNAVAILABLE_REASON, pytrace=False)


def _indexed_device():
    return torch.device(_TEST_DEVICE, _device_fn.current_device())


# Test-only CPU reference for the vLLM 0.32 permutation contract. Raw
# activation/map storage is read as native does; scale indexing respects strides.
# Host workspace fixtures never provide native compute kernels.
# Contract source:
# https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/fused_moe/moe_permute_unpermute.py


def _torch_reference_storage_bytes(tensor):
    """Read storage starting at data_ptr(), preserving slices and padding."""
    storage = tensor.untyped_storage()
    start = tensor.storage_offset() * tensor.element_size()
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        storage, start, (storage.nbytes() - start,), (1,)
    )


def _torch_reference_cpu_view(tensor):
    """Copy backing storage, then restore logical layout and view bits."""
    result = _torch_reference_storage_bytes(tensor).cpu().clone().view(tensor.dtype)
    result = result.as_strided(tensor.shape, tensor.stride())
    if tensor.is_conj():
        result = result.conj()
    if tensor.is_neg():
        result = result._neg_view()
    return result


def _torch_reference_copy_tensor(destination, source):
    """Copy logical elements without requiring FP8/complex device arithmetic."""
    source = source.resolve_conj().resolve_neg().contiguous()
    if destination.is_contiguous():
        destination.reshape(-1).view(torch.uint8).copy_(
            source.reshape(-1).view(torch.uint8)
        )
    else:
        destination.copy_(source.to(destination.device))
    return destination


_torch_reference_lane = ContextVar("moe_reference_lane", default=0)


@contextmanager
def _torch_reference_use_workspace_lane(lane):
    assert lane >= 0
    token = _torch_reference_lane.set(lane)
    try:
        yield
    finally:
        _torch_reference_lane.reset(token)


class _TorchReferenceWorkspaceManager:
    def __init__(self, device, num_ubatches=1, num_lanes=1):
        self.device = device
        self.num_lanes = num_lanes
        self.resources = [{} for _ in range(num_ubatches * num_lanes)]
        self.locked = False

    def lock(self):
        self.locked = True

    def is_locked(self):
        return self.locked

    def get_persistent_resource(self, key, factory):
        owner = (
            _torch_reference_workspace.dbo_current_ubatch_id() * self.num_lanes
            + _torch_reference_lane.get()
        )
        resources = self.resources[owner]
        if key not in resources:
            assert not self.locked, "Workspace is locked; resource was not allocated"
            resources[key] = factory()
        return resources[key]


_torch_reference_workspace = ModuleType("vllm.v1.worker.workspace")
_torch_reference_workspace._manager = None
_torch_reference_workspace.dbo_current_ubatch_id = lambda: 0
_torch_reference_workspace.WorkspaceManager = _TorchReferenceWorkspaceManager
_torch_reference_workspace.use_workspace_lane = _torch_reference_use_workspace_lane
_torch_reference_workspace.is_workspace_manager_initialized = (
    lambda: _torch_reference_workspace._manager is not None
)
_torch_reference_workspace.current_workspace_manager = (
    lambda: _torch_reference_workspace._manager
)


def _torch_reference_install_workspace_context(monkeypatch):
    """Fixture-only vLLM host APIs, mirroring the Mamba2 context adapters.

    Do not register moe_permute, moe_unpermute, _custom_ops or torch.ops kernels:
    a production compute fallback must still fail. All expected mathematics is
    invoked explicitly through the local reference functions by the tests.
    """
    names = (
        "vllm",
        "vllm.v1",
        "vllm.v1.worker",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.fused_moe",
    )
    for name in names:
        module = ModuleType(name)
        module.__path__ = []
        module.__spec__ = importlib.machinery.ModuleSpec(
            name, loader=None, is_package=True
        )
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(sys.modules[parent], child, module)
    scratch_name = "vllm.model_executor.layers.fused_moe.moe_permute_unpermute"
    scratch_module = ModuleType(scratch_name)
    scratch_module.MoEPermuteScratch = _TorchReferenceTypes.MoEPermuteScratch
    scratch_module.get_moe_permute_scratch = _torch_reference_get_moe_permute_scratch
    for name, module in (
        (_torch_reference_workspace.__name__, _torch_reference_workspace),
        (scratch_name, scratch_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)
        parent, child = name.rsplit(".", 1)
        setattr(sys.modules[parent], child, module)


class _TorchReferenceTypes:
    @dataclass
    class MoEPermuteScratch:
        """Reference metadata, with the same public fields and capacity lifecycle.

        The oracle does not sort with CUB and needs zero opaque workspace bytes.
        A candidate's own opaque workspace size is not a correctness invariant on
        MUSA/PPU/MetaX; its dtype/capacity/reuse are checked by the shared tests.
        """

        num_experts: int
        num_local_experts: int
        device: torch.device
        max_expanded_rows: int = dataclass_field(init=False, default=0)
        token_expert_indices: torch.Tensor = dataclass_field(init=False)
        expert_first_token_offset: torch.Tensor = dataclass_field(init=False)
        permuted_idx: torch.Tensor = dataclass_field(init=False)
        inv_permuted_idx: torch.Tensor = dataclass_field(init=False)
        sort_workspace: torch.Tensor = dataclass_field(init=False)
        permuted_experts_id: torch.Tensor = dataclass_field(init=False)
        sorted_row_idx: torch.Tensor = dataclass_field(init=False)
        topk_ids_int32: torch.Tensor = dataclass_field(init=False)
        topk_ids_for_sort: torch.Tensor = dataclass_field(init=False)

        def __post_init__(self):
            assert self.num_experts > 0
            assert self.num_local_experts > 0
            self.expert_first_token_offset = torch.empty(
                self.num_local_experts + 1, dtype=torch.int64, device=self.device
            )
            self.device = self.expert_first_token_offset.device

        def reserve(self, expanded_rows):
            if expanded_rows <= self.max_expanded_rows:
                return
            if (
                _torch_reference_workspace._manager is not None
                and _torch_reference_workspace._manager.is_locked()
            ):
                raise AssertionError(
                    f"Workspace is locked but MoE permute scratch requires "
                    f"{expanded_rows} rows, current capacity is "
                    f"{self.max_expanded_rows} rows. Scratch growth is not allowed "
                    "after locking."
                )
            self.token_expert_indices = torch.arange(
                expanded_rows, dtype=torch.int32, device="cpu"
            ).to(self.device)
            for name in (
                "permuted_idx",
                "inv_permuted_idx",
                "permuted_experts_id",
                "sorted_row_idx",
                "topk_ids_int32",
                "topk_ids_for_sort",
            ):
                setattr(
                    self,
                    name,
                    torch.empty(expanded_rows, dtype=torch.int32, device=self.device),
                )
            self.sort_workspace = torch.empty(0, dtype=torch.int8, device=self.device)
            self.max_expanded_rows = expanded_rows

        def prepare_topk_ids(self, topk_ids):
            if topk_ids.dtype == torch.int32:
                return topk_ids
            result = self.topk_ids_int32[: topk_ids.numel()].view_as(topk_ids)
            return _torch_reference_copy_tensor(
                result, _torch_reference_cpu_view(topk_ids).to(torch.int32)
            )


def _torch_reference_get_moe_permute_scratch(*, num_experts, num_local_experts, device):
    def create():
        return _TorchReferenceTypes.MoEPermuteScratch(
            num_experts, num_local_experts, device
        )

    if _torch_reference_workspace._manager is None:
        return create()
    key = (
        _TorchReferenceTypes.MoEPermuteScratch,
        num_experts,
        num_local_experts,
        device,
    )
    return _torch_reference_workspace._manager.get_persistent_resource(key, create)


def _torch_moe_permute_reference(
    hidden_states,
    a1q_scale,
    topk_ids,
    n_expert,
    n_local_expert=-1,
    expert_map=None,
    permuted_hidden_states=None,
    scratch=None,
):
    """Stable CPU argsort oracle; return results on the input device."""
    tokens, hidden = hidden_states.size()
    topk = topk_ids.size(1)
    rows = tokens * topk
    local = n_expert if n_local_expert == -1 else n_local_expert
    # Explicit raises preserve native messages when pytest rewrites assertions
    # in this test module. Expected exception text must not gain diagnostics.
    if (hidden * hidden_states.element_size()) % 16 != 0:
        raise AssertionError("permue kernel need hidden dim align to 16B")
    output = permuted_hidden_states
    if output is None:
        output = torch.empty(
            rows, hidden, device=hidden_states.device, dtype=hidden_states.dtype
        )
    if output.size() != (rows, hidden):
        raise AssertionError(
            f"Expected permuted hidden states to be {(rows, hidden)} but got {output.size()}"
        )
    if scratch is not None:
        if not (
            hidden_states.device == scratch.device
            and topk_ids.device == scratch.device
            and topk_ids.size(0) == tokens
            and n_expert == scratch.num_experts
            and local == scratch.num_local_experts
        ):
            raise AssertionError
        scratch.reserve(rows)
        # Access also reproduces the fresh zero-capacity scratch error.
        scratch.token_expert_indices
        route_input = scratch.prepare_topk_ids(topk_ids)
    else:
        # .to(int32) preserves dense strides; native reads the resulting storage.
        route_input = _torch_reference_cpu_view(topk_ids).to(torch.int32)
    if hidden_states.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.uint8,
    ):
        raise RuntimeError("[moe permute]data type dispatch fail!")
    if expert_map is not None:
        route_input = route_input.contiguous()
    keys = (
        _torch_reference_storage_bytes(route_input)
        .cpu()
        .view(torch.int32)[:rows]
        .clone()
    )
    if expert_map is not None:
        mapping = (
            _torch_reference_storage_bytes(expert_map)
            .cpu()
            .view(torch.int32)[:n_expert]
        )
        valid = (keys >= 0) & (keys < n_expert)
        mapped = mapping[keys.clamp(0, n_expert - 1)]
        keys = torch.where(
            valid, torch.where(mapped == -1, n_expert + keys, mapped), n_expert
        )
    order = torch.argsort(keys, stable=True)
    inverse = torch.empty(rows, dtype=torch.int32)
    inverse[order] = torch.arange(rows, dtype=torch.int32)
    offsets = torch.stack([(keys < i).sum() for i in range(local + 1)])
    forward = order.to(torch.int32)
    if expert_map is not None:
        forward = torch.where(keys[order] < local, forward, rows)
    live = forward < rows
    # All activation movement is a raw byte copy, including output dtype views.
    width = hidden * hidden_states.element_size()
    xbytes = (
        _torch_reference_storage_bytes(hidden_states)
        .cpu()[: tokens * width]
        .reshape(tokens, width)
    )
    destinations = torch.nonzero(live).flatten()
    if destinations.numel() and width:
        selected = xbytes[(forward[live] // topk).long()]
        raw = _torch_reference_storage_bytes(output)
        staging = raw.cpu().clone()
        staging[: rows * width].view(rows, width)[destinations] = selected
        raw.copy_(staging)
    if scratch is None:
        off = offsets.to(hidden_states.device)
        inv = inverse.to(hidden_states.device)
        perm = forward.to(hidden_states.device)
    else:
        off = _torch_reference_copy_tensor(scratch.expert_first_token_offset, offsets)
        inv = _torch_reference_copy_tensor(scratch.inv_permuted_idx[:rows], inverse)
        perm = _torch_reference_copy_tensor(scratch.permuted_idx[:rows], forward)
        _torch_reference_copy_tensor(scratch.permuted_experts_id[:rows], keys[order])
        _torch_reference_copy_tensor(
            scratch.sorted_row_idx[:rows], order.to(torch.int32)
        )
        if expert_map is not None:
            _torch_reference_copy_tensor(scratch.topk_ids_for_sort[:rows], keys)
    scale = a1q_scale
    if scale is not None and scale.ndim > 1:
        if scale.dtype in (torch.uint16, torch.uint32, torch.uint64):
            name = {
                torch.uint16: "UInt16",
                torch.uint32: "UInt32",
                torch.uint64: "UInt64",
            }[scale.dtype]
            raise NotImplementedError(f"\"index_cuda\" not implemented for '{name}'")
        if scale.shape[0] == 0 and rows:
            raise IndexError("index is out of bounds for dimension with size 0")
        index = forward.clamp(max=rows - 1).long() // topk if rows else forward.long()
        cpu_scale = _torch_reference_cpu_view(scale).resolve_conj().resolve_neg()
        # CPU advanced indexing supplies the native output stride order. Use an
        # equal-width integer view for dtypes whose CPU index kernel is absent.
        bits = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
        # CUDA indexing copies opaque storage, including noncanonical BOOL
        # bytes. CPU BOOL indexing normalizes these bytes to 0/1, so index an
        # equal-width integer view to retain the native payload contract.
        if scale.dtype in (
            torch.bool,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
            torch.complex32,
        ):
            cpu_scale = cpu_scale.view(bits[scale.element_size()])
            selected = cpu_scale[index].view(scale.dtype)
        else:
            selected = cpu_scale[index]
        scale = torch.empty_strided(
            selected.shape, selected.stride(), dtype=selected.dtype, device=scale.device
        )
        _torch_reference_copy_tensor(scale, selected)
    return output, scale, off, inv, perm


def _torch_moe_unpermute_reference(
    out,
    permuted_hidden_states,
    topk_weights,
    inv_permuted_idx,
    expert_first_token_offset=None,
):
    """Reference weighted reduction for composition tests, outside graph capture."""
    tokens, hidden = out.shape
    inverse = _torch_reference_cpu_view(inv_permuted_idx).long().view(tokens, -1)
    weights = _torch_reference_cpu_view(topk_weights).float()
    valid = permuted_hidden_states.shape[0]
    if expert_first_token_offset is not None:
        valid = int(expert_first_token_offset[-1].item())
    x = _torch_reference_cpu_view(permuted_hidden_states).float()
    result = torch.zeros(tokens, hidden, dtype=torch.float32)
    for route in range(weights.shape[1]):
        live = inverse[:, route] < valid
        result[live] += x[inverse[live, route]] * weights[live, route, None]
    _torch_reference_copy_tensor(out, result.to(out.dtype))


def _torch_reference_build_vllm_inputs(
    tokens,
    hidden,
    experts,
    topk,
    ep=1,
    dtype=torch.bfloat16,
    device="cpu",
    ep_rank=None,
    gating_dtype=None,
    fp8=False,
):
    """Same dimensions/routing mathematics as the NVIDIA input constructor.

    CPU fixtures intentionally avoid a dependency on the native fused_topk and
    quantization operators. Each candidate and its oracle receive identical
    tensors; cross-device RNG streams are not assumed to be bit-identical.
    """
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(tokens, hidden, generator=generator).to(dtype)
    if gating_dtype is None:
        gating_dtype = (
            torch.float32
            if dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            else dtype
        )
    gating = torch.randn(tokens, experts, generator=generator).to(gating_dtype)
    weights, ids = torch.softmax(gating.float(), dim=-1).topk(topk, dim=-1)
    rank = (tokens + experts + topk) % ep if ep_rank is None else ep_rank
    local = experts // ep
    mapping = None
    if ep > 1:
        mapping = torch.full((experts,), -1, dtype=torch.int32)
        mapping[rank * local : (rank + 1) * local] = torch.arange(
            local, dtype=torch.int32
        )
        mapping = mapping.to(device)
    if fp8:
        maximum = x.float().abs().max().clamp(min=1e-12)
        scale = maximum / torch.finfo(torch.float8_e4m3fn).max
        x = (x.float() / scale).to(torch.float8_e4m3fn)
    return dict(
        hidden_states=x.to(device),
        a1q_scale=None,
        topk_ids=ids.to(device=device, dtype=torch.int32),
        n_expert=experts,
        n_local_expert=local,
        expert_map=mapping,
    ), weights.to(device)


def _torch_reference_build_inputs(workload, binding, dtype, device):
    suite = binding.get("suite", "legacy")
    if suite == "legacy":
        args, data = workload._build_legacy_inputs(binding, dtype, device)
    else:
        _, tokens, hidden, experts, topk, ep, _, _ = binding["case"]
        data, _ = _torch_reference_build_vllm_inputs(
            tokens,
            hidden,
            experts,
            topk,
            ep,
            dtype=getattr(torch, binding["input_dtype"]),
            device=device,
            gating_dtype=torch.bfloat16 if suite == "test_matrix" else torch.float32,
            fp8=suite == "fp8_w8a8",
        )
        args = ()
    if binding.get("scratch", False):
        data["scratch"] = _TorchReferenceTypes.MoEPermuteScratch(
            data["n_expert"], data["n_local_expert"], data["hidden_states"].device
        )
    return args, data


# Reference API facade keeps the native and CPU providers interchangeable.
# It contains test code only and is never exported by flaggems_vllm.
torch_reference = SimpleNamespace(
    MoEPermuteScratch=_TorchReferenceTypes.MoEPermuteScratch,
    workspace=_torch_reference_workspace,
    install_workspace_context=_torch_reference_install_workspace_context,
    get_moe_permute_scratch=_torch_reference_get_moe_permute_scratch,
    moe_permute=_torch_moe_permute_reference,
    moe_unpermute=_torch_moe_unpermute_reference,
    build_vllm_inputs=_torch_reference_build_vllm_inputs,
    build_inputs=_torch_reference_build_inputs,
)


def _reference_module():
    if _USE_NATIVE_REFERENCE:
        return importlib.import_module(
            "vllm.model_executor.layers.fused_moe.moe_permute_unpermute"
        )
    return torch_reference


def _reference_op():
    return workload.native() if _USE_NATIVE_REFERENCE else torch_reference.moe_permute


def _workspace():
    if _USE_NATIVE_REFERENCE:
        return importlib.import_module("vllm.v1.worker.workspace")
    return torch_reference.workspace


def _new_graph():
    if _IS_ASCEND:
        return _device_fn.NPUGraph()
    if gems.vendor_name == "enflame":
        return _device_fn.GCUGraph()
    return _device_fn.MUSAGraph() if _TEST_DEVICE == "musa" else _device_fn.CUDAGraph()


def _as_double(tensor):
    # A device-side .double() on 910B silently substitutes float32.
    if _IS_ASCEND:
        return tensor.cpu().double().to(tensor.device)
    return tensor.double()


def _build_inputs(binding, dtype, device):
    if _USE_NATIVE_REFERENCE:
        return _NATIVE_BUILD_INPUTS(binding, dtype, device)
    return torch_reference.build_inputs(workload, binding, dtype, device)


def _build_vllm_inputs(*args, **kwargs):
    if _USE_NATIVE_REFERENCE:
        return _NATIVE_BUILD_VLLM_INPUTS(*args, **kwargs)
    kwargs.setdefault("device", _TEST_DEVICE)
    return torch_reference.build_vllm_inputs(*args, **kwargs)


@pytest.fixture(autouse=True)
def _platform_reference_adapters(monkeypatch):
    """Supply reference fixtures and host context; never replace candidate math."""
    if _USE_NATIVE_REFERENCE:
        yield
        return
    monkeypatch.setattr(torch_reference.workspace, "_manager", None)
    if gems.vendor_name == "nvidia":
        monkeypatch.setattr(workload, "_uses_portable_inputs", lambda device: True)
    if gems.vendor_name == "enflame":
        # GCU cannot import vLLM's native fused_topk input constructor.
        monkeypatch.setattr(workload, "_uses_portable_inputs", lambda device: True)
    torch_reference.install_workspace_context(monkeypatch)
    monkeypatch.setattr(workload, "native", lambda: torch_reference.moe_permute)
    monkeypatch.setattr(workload, "build_inputs", _build_inputs)
    # config() records the reference contract's version. The target environment
    # need not install NVIDIA vLLM just to describe a frozen input binding.
    metadata_version = workload.importlib.metadata.version
    monkeypatch.setattr(
        workload,
        "importlib",
        SimpleNamespace(
            metadata=SimpleNamespace(
                version=lambda package: (
                    "0.32.0" if package == "vllm" else metadata_version(package)
                )
            )
        ),
    )
    yield


# optest looks for op_timeout and the operator marker on the same function.
@pytest.mark.op_timeout(12600)
@pytest.mark.moe_permute
@pytest.mark.parametrize("custom_model", [False, True])
def test_baseline_benchmark_coverage(monkeypatch, tmp_path, custom_model):
    """Every benchmark point must resolve its own complete baseline config."""
    import json
    from collections import Counter
    from pathlib import Path
    from types import SimpleNamespace

    from benchmark import test_moe_permute as moe_bench
    from benchmark.consts import lookup_base_record_ex
    from benchmark.test_moe_permute import (
        BenchLevel,
        MoEPermuteBenchmark,
        VLLM032MoEPermuteBenchmark,
    )
    from tools.collect_baseline_nvidia import _binding_dtypes

    # Synthetic timing probes must never look like measured performance, even
    # under pytest -s. This module-local patch is restored after each test.
    monkeypatch.setattr(moe_bench, "print", lambda *args, **kwargs: None, raising=False)
    monkeypatch.delenv("FLAGGEMS_MOE_MODEL_CONFIG", raising=False)
    path = None
    if custom_model:
        path = tmp_path / "config.json"
        path.write_text(
            json.dumps(
                dict(
                    architectures=["Qwen3MoeForCausalLM"],
                    hidden_size=1024,
                    num_experts=16,
                    num_experts_per_tok=4,
                    torch_dtype="float16",
                )
            )
        )
        monkeypatch.setenv("FLAGGEMS_MOE_MODEL_CONFIG", str(path))
        assert workload.grid() == workload.grid(path)
    monkeypatch.setattr(
        moe_bench,
        "Config",
        SimpleNamespace(
            bench_level=BenchLevel.COMPREHENSIVE,
            shape_file=str(Path(moe_bench.__file__).with_name("core_shapes.yaml")),
        ),
    )
    shapes, counts = {}, Counter()
    for binding in workload.grid():
        key = workload.key_shape(binding)
        assert key not in shapes, f"duplicate key: {key}"
        shapes[key] = {}
        for dtype in _binding_dtypes(workload, binding):
            cfg = workload.config(binding, dtype)
            assert cfg["baseline_key"] == key
            assert cfg["scratch"] == binding["scratch"]
            shapes[key][str(dtype)] = {"latency_ms": 1.0, "config": cfg}
            counts[binding["suite"]] += 1
    assert counts == dict(
        legacy=78,
        test_matrix=34,
        auto=10,
        fp8_w8a8=10,
        int8_w8a16=10,
    )
    data = {workload.OP_NAME: {"shapes": shapes}}
    seen = set()
    for reuse in (False, True):
        benches = [MoEPermuteBenchmark(reuse)] + [
            VLLM032MoEPermuteBenchmark(reuse, suite, path)
            for suite in ("test_matrix", "auto", "fp8_w8a8", "int8_w8a16")
        ]
        for bench in benches:
            bench.set_shapes()
            bench.set_dtypes(None)
            for binding in bench.shapes:
                bench.current_binding = binding
                for dtype in bench.to_bench_dtypes:
                    if dtype not in workload.dtypes_for(binding):
                        continue
                    cfg = bench.record_shapes(
                        hidden_states=SimpleNamespace(dtype=dtype)
                    )
                    rec, reason = lookup_base_record_ex(
                        data, workload.OP_NAME, dtype, cfg
                    )
                    assert reason is None
                    assert all(
                        cfg[name] == value for name, value in rec["config"].items()
                    )
                    point = (cfg["baseline_key"], str(dtype))
                    assert point not in seen
                    seen.add(point)
    assert len(seen) == 142
    assert not {key for key, _ in seen} & workload.VLLM_EXCLUDED_CASE_KEYS
    if not custom_model:
        frozen = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "benchmark/base_data/moe_permute_h100.json"
            ).read_text()
        )[workload.OP_NAME]["shapes"]
        frozen_points = {
            (key, dtype) for key, records in frozen.items() for dtype in records
        }
        assert seen == frozen_points
        from copy import deepcopy

        # Check the performance adapter with synthetic factors and Event samples
        # so the same baseline regression runs on every correctness backend.
        monkeypatch.setattr(
            moe_bench,
            "gems",
            SimpleNamespace(vendor_name="mthreads", runtime=gems.runtime),
        )
        binding = workload.benchmark_bindings("legacy", False)[0]
        dtype = torch.bfloat16
        _, inputs = _NATIVE_BUILD_INPUTS(binding, dtype, _TEST_DEVICE)
        cfg = workload.config(binding, dtype)
        key = cfg["baseline_key"]
        record = dict(
            latency_ms=1.0,
            bottle_neck_unit="mem",
            timing_protocol=moe_bench.TIMING_PROTOCOL,
            config=deepcopy(cfg),
        )
        # The fake scaling records must be independent of hardware family aliases.
        target_gpu = "TEST-GPU"
        monkeypatch.setattr(_device_fn, "get_device_name", lambda: target_gpu)
        factor_config = dict(
            reference_chip="H100",
            chips=[
                dict(
                    vendor="mthreads",
                    chip=target_gpu,
                    measured=dict(bandwidth_gbps=0.5),
                )
            ],
        )
        valid = dict(
            moe_permute=dict(shapes={key: {str(dtype): record}}),
            _scaling_factors=factor_config,
        )
        settings = SimpleNamespace(
            base_data=valid,
            mode=SimpleNamespace(value="kernel"),
            warm_up=25,
            repetition=100,
        )
        monkeypatch.setattr(moe_bench, "Config", settings)
        details = dict(cfg, gpu=target_gpu)
        assert moe_bench._equivalent_baseline(binding, dtype, inputs, details) == (
            1.0,
            0.5,
        )
        # optest packages H100 timings with an H800-relative hardware table.
        mixed = deepcopy(valid)
        mixed["moe_permute"]["_collection"] = {"reference_chip": "H100"}
        factors = mixed["_scaling_factors"]
        factors["reference_chip"] = "H800"
        collector = dict(
            vendor="nvidia", chip="H100", measured=dict(bandwidth_gbps=2.0)
        )
        factors["chips"].append(collector)
        settings.base_data = mixed
        measurement = dict(cfg, gpu=target_gpu)
        assert moe_bench._equivalent_baseline(binding, dtype, inputs, measurement) == (
            1.0,
            0.25,
        )
        assert measurement["reference_chip"] == "H100"
        assert measurement["scaling_reference_chip"] == "H800"
        assert measurement["baseline_latency_ms"] == measurement["h100_latency_ms"]
        factors["chips"].remove(collector)
        with pytest.raises(ValueError, match="H100 hardware factor"):
            moe_bench._equivalent_baseline(binding, dtype, inputs, dict(details))
        mixed["moe_permute"]["_collection"] = {"reference_chip": "H800"}
        measurement = dict(cfg, gpu=target_gpu)
        assert moe_bench._equivalent_baseline(binding, dtype, inputs, measurement) == (
            1.0,
            0.5,
        )
        assert measurement["reference_chip"] == "H800"
        assert "h100_latency_ms" not in measurement
        # Invalid baselines must fail, never silently use an unnormalized ratio.
        for field, value in (
            ("latency_ms", 0),
            ("latency_ms", float("nan")),
            ("latency_ms", True),
            ("status", "failed"),
            ("error", "collection failed"),
            ("graph", True),
            ("timing_protocol", "cuda-graph"),
            ("bottle_neck_unit", "unknown"),
        ):
            invalid = deepcopy(valid)
            invalid["moe_permute"]["shapes"][key][str(dtype)][field] = value
            settings.base_data = invalid
            with pytest.raises(ValueError):
                moe_bench._equivalent_baseline(binding, dtype, inputs, dict(details))
        for invalid in (
            {},
            dict(valid, _scaling_factors={}),
            dict(
                valid,
                _scaling_factors=dict(
                    reference_chip="H100",
                    chips=[
                        dict(
                            vendor="mthreads",
                            chip="TEST-NONMATCHING-CHIP",
                            measured=dict(bandwidth_gbps=0.5),
                        )
                    ],
                ),
            ),
        ):
            settings.base_data = invalid
            with pytest.raises((ValueError, RuntimeError)):
                moe_bench._equivalent_baseline(binding, dtype, inputs, dict(details))
        settings.base_data = valid
        invalid = dict(inputs, n_expert=inputs["n_expert"] + 1)
        with pytest.raises(ValueError, match="actual n_expert"):
            moe_bench._equivalent_baseline(binding, dtype, invalid, dict(details))
        invalid = deepcopy(valid)
        invalid["moe_permute"]["shapes"][key][str(dtype)]["config"]["seed"] += 1
        settings.base_data = invalid
        with pytest.raises(ValueError, match="config mismatch"):
            moe_bench._equivalent_baseline(binding, dtype, inputs, dict(details))
        settings.base_data = valid
        called = {}
        samples = [1.0, 2.0, 3.0]

        def fake_samples(op, device_fn):
            called["device_fn"] = device_fn
            return samples

        monkeypatch.setattr(moe_bench, "event_samples", fake_samples)
        bench = MoEPermuteBenchmark(False)
        assert bench.torch_op is None
        bench.current_binding = binding
        bench.record_shapes(**inputs)
        assert bench.get_latency(lambda **kwargs: None, **inputs) == 2.0
        assert called == dict(device_fn=_device_fn)
        assert bench.measurements[0]["normalized_speedup"] == 1.0
        assert bench.measurements[0]["performance_status"] == "PASS"
        samples[:] = [2.0, 4.0, 6.0]
        bench.record_shapes(**inputs)
        assert bench.get_latency(lambda **kwargs: None, **inputs) == 4.0
        assert bench.measurements[1]["performance_status"] == "BELOW_TARGET"
        monkeypatch.setattr(bench, "run", lambda: None)
        settings.query = False
        settings.performance_summaries = {}
        moe_bench._run_benchmark(bench)
        summary = settings.performance_summaries["moe_permute"]
        assert summary["threshold"] == 0.9
        assert summary["measured_points"] == 2
        (below_target,) = summary["below_threshold"]
        assert below_target["normalized_speedup"] == 0.5
        settings.mode.value = "operator"
        with pytest.raises(ValueError, match="without Graph"):
            bench.get_latency(lambda **kwargs: None, **inputs)

        # PPU slow points are advisory at 0.95 and appear in the session summary.
        from benchmark import conftest as bench_config

        settings.mode.value = "kernel"
        settings.performance_summaries = {}
        monkeypatch.setattr(
            moe_bench,
            "gems",
            SimpleNamespace(vendor_name="thead", runtime=gems.runtime),
        )
        valid["_scaling_factors"]["chips"][0]["vendor"] = "thead"
        bench = MoEPermuteBenchmark(False)
        bench.current_binding = binding
        bench.record_shapes(**inputs)
        samples[:] = [2.0 / 0.94] * 3
        bench.get_latency(lambda **kwargs: None, **inputs)
        assert bench.measurements[0]["performance_threshold"] == 0.95
        assert bench.measurements[0]["performance_status"] == "BELOW_TARGET"
        bench.measurements.append(
            dict(
                bench.measurements[0],
                normalized_speedup=0.95,
                performance_status="PASS",
            )
        )
        monkeypatch.setattr(bench, "run", lambda: None)
        moe_bench._run_benchmark(bench)
        summary = settings.performance_summaries["moe_permute"]
        assert summary["measured_points"] == 2
        assert len(summary["below_threshold"]) == 1
        assert summary["below_threshold"][0]["normalized_speedup"] == pytest.approx(
            0.94
        )

        class Reporter:
            def __init__(self):
                self.lines = []

            def section(self, text):
                self.lines.append(text)

            def write_line(self, text):
                self.lines.append(text)

        reporter = Reporter()
        monkeypatch.setattr(bench_config, "Config", settings)
        bench_config._write_performance_summaries(reporter)
        output = "\n".join(reporter.lines)
        assert "0.95" in output and "0.940000" in output
        assert cfg["baseline_key"] in output
        assert "failed" not in output.lower()

        # Execution errors and missing measurements still propagate normally.
        errors = []
        monkeypatch.setattr(
            moe_bench, "update_result", lambda op, row: errors.append(row)
        )

        def broken():
            raise RuntimeError("device execution error")

        broken_bench = SimpleNamespace(run=broken, measurements=[], current_details={})
        with pytest.raises(RuntimeError, match="device execution error"):
            moe_bench._run_benchmark(broken_bench)
        assert errors[-1]["performance_status"] == "ERROR"
        broken_bench.run = lambda: None
        with pytest.raises(pytest.fail.Exception, match="measured Gems latency"):
            moe_bench._run_benchmark(broken_bench)

        if _IS_METAX or _IS_HYGON or _IS_ASCEND:
            # Exercise the current backend's normalizer with synthetic samples.
            vendor = gems.vendor_name
            monkeypatch.setattr(moe_bench, "gems", gems)
            valid["_scaling_factors"]["chips"][0]["vendor"] = vendor
            settings.base_data = valid
            if _IS_ASCEND:
                # Require CUDA Event provenance even when geometry and protocol match.
                record["timing_device"] = "host timer"
                with pytest.raises(ValueError, match="CUDA Event"):
                    moe_bench._equivalent_baseline(binding, dtype, inputs, details)
                record["timing_device"] = "CUDA Event"

                from triton.backends.ascend import testing

                def fake_profiler(fn, **options):
                    fn()
                    called.update(options)
                    return sum(samples) / len(samples)

                monkeypatch.setattr(testing, "do_bench_npu", fake_profiler)
            if _IS_HYGON:
                monkeypatch.delenv("HYGON_CHIP_MODEL", raising=False)
                monkeypatch.setattr(_device_fn, "get_device_name", lambda: "BW")
                valid["_scaling_factors"]["chips"][0]["chip"] = "BW1000"
                with pytest.raises(ValueError, match="BW1000"):
                    moe_bench._equivalent_baseline(
                        binding, dtype, inputs, dict(cfg, gpu="BW2000")
                    )
            settings.performance_summaries = {}
            samples[:] = [1.0, 2.0, 3.0]
            called.clear()
            moe_bench._equivalent_environment.cache_clear()
            bench = MoEPermuteBenchmark(False)
            assert bench.torch_op is None
            bench.current_binding = binding
            bench.record_shapes(**inputs)
            assert bench.get_latency(lambda **kwargs: None, **inputs) == 2.0
            row = bench.measurements[0]
            if _IS_ASCEND:
                assert called == dict(warmup=5, active=30, clear_l2_cache=False)
                assert row["timing_device"] == "Ascend NPU profiler"
                assert (
                    row["timing_api"] == "triton.backends.ascend.testing.do_bench_npu"
                )
                assert row["warmup_calls"] == 5 and row["timed_calls"] == 30
                assert row["samples_available"] is False and "samples_ms" not in row
            else:
                assert called == dict(device_fn=_device_fn)
                assert row["warmup_calls"] == 10 and row["timed_calls"] == 50
                label = "MetaX" if _IS_METAX else "Hygon"
                assert row["timing_device"] == f"{label} Event (torch.cuda.Event)"
                assert row["timing_api"] == f"{_device_fn.__name__}.Event"
            assert row["graph"] is False
            assert row["hardware_factor"] == 0.5
            assert row["normalized_speedup"] == 1.0
            assert row["performance_threshold"] == (0.95 if _IS_ASCEND else 0.9)
            assert row["environment"]["backend"] == vendor
            if _IS_HYGON:
                assert row["gpu"] == "BW" and row["target_chip"] == "BW1000"
            samples[:] = [2.0, 4.0, 6.0]
            bench.record_shapes(**inputs)
            bench.get_latency(lambda **kwargs: None, **inputs)
            assert bench.measurements[1]["normalized_speedup"] == 0.5
            monkeypatch.setattr(bench, "run", lambda: None)
            moe_bench._run_benchmark(bench)
            if _IS_ASCEND:
                summary = settings.performance_summaries["moe_permute"]
                assert summary["backend_label"] == "Ascend"
                assert summary["measured_points"] == 2
                assert len(summary["below_threshold"]) == 1
            settings.mode.value = "operator"
            with pytest.raises(ValueError, match="without Graph"):
                bench.get_latency(lambda **kwargs: None, **inputs)
            moe_bench._equivalent_environment.cache_clear()


@pytest.mark.moe_permute
@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize(
    "suite", ["legacy", "test_matrix", "auto", "fp8_w8a8", "int8_w8a16"]
)
def test_baseline_benchmark_inputs(suite, reuse, monkeypatch):
    """Exercise shared constructors through the actual benchmark input path."""
    from benchmark.test_moe_permute import MoEPermuteBenchmark

    monkeypatch.delenv("FLAGGEMS_MOE_MODEL_CONFIG", raising=False)
    bindings = workload.benchmark_bindings(suite, reuse)
    binding = (
        next(b for b in bindings if b["case"][1:6] == (33, 2048, 64, 6, 4))
        if suite == "test_matrix"
        else bindings[0]
    )
    dtype = workload.dtypes_for(binding)[0]
    bench = MoEPermuteBenchmark(reuse)
    bench.shapes = [binding]
    (benchmark_data,) = next(bench.get_input_iter(dtype))
    _, baseline_data = _build_inputs(binding, dtype, _TEST_DEVICE)
    cfg = workload.config(binding, dtype)
    recorded = bench.record_shapes(**benchmark_data)
    assert all(recorded[name] == value for name, value in cfg.items())
    for name, spec in cfg["inputs"].items():
        a, b = benchmark_data[name], baseline_data[name]
        if spec is None:
            assert a is b is None
            continue
        assert list(b.shape) == spec["shape"]
        assert list(b.stride()) == spec["stride"]
        assert str(b.dtype) == spec["dtype"]
        torch.testing.assert_close(
            a.view(torch.uint8), b.view(torch.uint8), rtol=0, atol=0
        )
    assert ("scratch" in baseline_data) == reuse
    if reuse:
        scratch = baseline_data["scratch"]
        assert scratch.max_expanded_rows == 0
        first = _reference_op()(**baseline_data)
        capacity = scratch.max_expanded_rows
        pointers = [v.data_ptr() for v in first[2:]]
        second = _reference_op()(**baseline_data)
        assert capacity == baseline_data["topk_ids"].numel()
        assert scratch.max_expanded_rows == capacity
        assert pointers == [v.data_ptr() for v in second[2:]]
    check(baseline_data, moe_permute(**baseline_data), _reference_op()(**baseline_data))
    if not _USE_NATIVE_REFERENCE:
        # Also cover the standalone benchmark's real constructor without the
        # correctness suite's reference-fixture adapters.
        _, portable_data = _NATIVE_BUILD_INPUTS(binding, dtype, _TEST_DEVICE)
        for name, spec in cfg["inputs"].items():
            tensor = portable_data[name]
            if spec is not None:
                assert list(tensor.shape) == spec["shape"]
                assert list(tensor.stride()) == spec["stride"]
                assert str(tensor.dtype) == spec["dtype"]
        check(
            portable_data,
            moe_permute(**portable_data),
            _reference_op()(**portable_data),
        )


@pytest.mark.moe_permute
@pytest.mark.parametrize("inplace", [False, True])
def test_baseline_ncu_warmup_state(monkeypatch, inplace):
    """NCU samples warmed scratch but restores genuinely mutated inputs."""
    import sys
    from pathlib import Path
    from types import ModuleType

    from tools.collect_baseline_nvidia import _build_profile_script_ops

    module = ModuleType("_moe_profile_fixture")
    module.IS_INPLACE = inplace
    made, calls = [], []

    def build_inputs(binding, dtype, device):
        state = [0]
        made.append(state)
        return (state,), {}

    def native_call(state):
        calls.append(state[0])
        state[0] += 1

    module.build_inputs = build_inputs
    module.native = lambda: native_call
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda name: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    script = _build_profile_script_ops(
        Path("baseline"), module.__name__, {}, "torch.bfloat16", 3
    )
    exec(compile(script, "<ncu-profile>", "exec"), {})
    assert calls == ([0, 0, 0, 0] if inplace else [0, 1, 2, 3])
    assert len(made) == (5 if inplace else 1)


@pytest.mark.moe_permute
def test_baseline_dtype_selector_compatibility():
    from types import SimpleNamespace

    from tools.collect_baseline_nvidia import _binding_dtypes

    module = SimpleNamespace(OP_NAME="fixture", DTYPES=[torch.float16, torch.float32])
    assert _binding_dtypes(module, {}) == module.DTYPES
    module.dtypes_for = lambda binding: [torch.bfloat16]
    assert _binding_dtypes(module, {}) == [torch.bfloat16]
    module.dtypes_for = lambda binding: []
    with pytest.raises(ValueError, match="empty dtype profile"):
        _binding_dtypes(module, {})


@pytest.mark.moe_permute
def test_baseline_collector_profile_rows(monkeypatch):
    """The collection loop must respect suite dtype profiles, not their product."""
    from types import SimpleNamespace

    from tools import collect_baseline_nvidia as collector

    monkeypatch.delenv("FLAGGEMS_MOE_MODEL_CONFIG", raising=False)
    bindings = [
        workload.benchmark_bindings(suite, reuse)[0]
        for suite, reuse in (
            ("legacy", False),
            ("test_matrix", True),
            ("fp8_w8a8", True),
        )
    ]
    module = SimpleNamespace(
        __name__="_moe_collection_fixture",
        OP_NAME=workload.OP_NAME,
        DTYPES=workload.DTYPES,
        IS_INPLACE=False,
        native=lambda: lambda dtype: None,
        grid=lambda: bindings,
        dtypes_for=workload.dtypes_for,
        key_shape=workload.key_shape,
        config=workload.config,
        build_inputs=lambda binding, dtype, device: ((dtype,), {}),
    )
    measured, profiled = [], []

    def measure(op_module, op, args, kwargs, **options):
        measured.append(args[0])
        return 0.01

    def profile(op_name, script, shape, dtype_str, **options):
        profiled.append((shape, dtype_str))
        assert f"dtype = {dtype_str}" in script
        return collector._empty_result()

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "H100 test fixture")
    monkeypatch.setattr(collector, "_measure_latency", measure)
    monkeypatch.setattr(collector, "profile_with_ncu", profile)
    result = collector._collect_one_op_ops(module, report_dir=None)
    expected = [
        (workload.key_shape(b), str(dtype))
        for b in bindings
        for dtype in workload.dtypes_for(b)
    ]
    assert len(expected) == 8
    assert profiled == expected
    assert list(map(str, measured)) == [dtype for _, dtype in expected]
    assert sum(len(rows) for rows in result["shapes"].values()) == 8


def reference(data):
    x, ids = data["hidden_states"], data["topk_ids"]
    e, local = data["n_expert"], data["n_local_expert"]
    keys = ids.flatten().to(torch.int32)
    mapping = data["expert_map"]
    if mapping is not None:
        valid = (keys >= 0) & (keys < e)
        mapped = mapping[keys.clamp(0, e - 1)]
        keys = torch.where(valid, torch.where(mapped == -1, e + keys, mapped), e)
    order = torch.argsort(keys, stable=True)
    inverse = torch.empty_like(order, dtype=torch.int32)
    inverse[order] = torch.arange(order.numel(), device=x.device, dtype=torch.int32)
    offsets = torch.stack([(keys < i).sum() for i in range(local + 1)])
    perm = torch.where(keys[order] < local, order, order.numel()).to(torch.int32)
    return order, inverse, offsets, perm


def check(data, got, expected=None):
    if not _USE_NATIVE_REFERENCE:
        oracle_data = dict(data)
        oracle_data.pop("scratch", None)
        if data.get("permuted_hidden_states") is not None:
            oracle_data["permuted_hidden_states"] = data[
                "permuted_hidden_states"
            ].clone()
        oracle = torch_reference.moe_permute(**oracle_data)
        _same_outputs(got, oracle, int(oracle[2][-1].item()))
        if expected is not None:
            _same_outputs(got, expected, int(oracle[2][-1].item()))
        return
    order, inv, off, perm = reference(data)
    y, scale, offsets, inverse, forward = got
    torch.testing.assert_close(offsets, off, rtol=0, atol=0)
    torch.testing.assert_close(inverse, inv, rtol=0, atol=0)
    torch.testing.assert_close(forward, perm, rtol=0, atol=0)
    n = off[-1].item()
    src = order[:n] // data["topk_ids"].shape[1]
    # Byte comparison also checks FP8 payloads and signed zeros exactly.
    x = data["hidden_states"]
    torch.testing.assert_close(
        y[:n].view(torch.uint8), x.view(torch.uint8)[src], rtol=0, atol=0
    )
    a = data["a1q_scale"]
    if a is None or a.ndim <= 1:
        assert scale is a
    elif a.shape[0]:
        idx = perm.clamp(max=perm.numel() - 1) // data["topk_ids"].shape[1]
        torch.testing.assert_close(scale, a[idx], rtol=0, atol=0)
    else:
        assert scale.shape == (0, *a.shape[1:])
    if expected is not None:
        for i in (2, 3, 4):
            torch.testing.assert_close(got[i], expected[i], rtol=0, atol=0)
        torch.testing.assert_close(
            y[:n].view(torch.uint8), expected[0][:n].view(torch.uint8), rtol=0, atol=0
        )
        if scale is not None:
            torch.testing.assert_close(scale, expected[1], rtol=0, atol=0)


@pytest.mark.moe_permute
@pytest.mark.parametrize(
    "case,dtype",
    [
        (case, dtype)
        for case in workload.CASES
        if case[0] != "prefill5000"  # Covered with a narrower 5000-token input below.
        for dtype in workload.dtypes_for({"case": case})
        if case[0] != "hierarchical" or dtype == torch.bfloat16
    ],
)
def test_native_and_reference(case, dtype):
    _, data = _build_inputs({"case": case}, dtype, _TEST_DEVICE)
    native = _reference_op()
    assert native is not None, workload.NATIVE_UNAVAILABLE_REASON
    check(data, moe_permute(**data), native(**data))


@pytest.mark.moe_permute
@pytest.mark.parametrize("t", [0, 1, 33, 513, 1024])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("scale_kind", ["none", "scalar", "vector", "block", "rank3"])
def test_edges(t, id_dtype, scale_kind):
    case = ("edge", t, 32, 8, 3, 2, "uniform", 0)
    _, data = _build_inputs({"case": case}, torch.bfloat16, _TEST_DEVICE)
    data["topk_ids"] = data["topk_ids"].to(id_dtype)
    if t:
        data["topk_ids"].flatten()[::5] = -1
        data["topk_ids"].flatten()[1::5] = 99
    shapes = {"scalar": (), "vector": (1,), "block": (t, 7), "rank3": (t, 2, 3)}
    if scale_kind != "none":
        data["a1q_scale"] = torch.randn(shapes[scale_kind], device=_TEST_DEVICE)
    output = torch.full((t * 3, 32), -17, device=_TEST_DEVICE, dtype=torch.bfloat16)
    data["permuted_hidden_states"] = output
    result = moe_permute(**data)
    assert result[0] is output
    check(data, result)
    assert torch.all(output[result[2][-1].item() :] == -17)
    if t:
        check(data, result, _reference_op()(**data))


@pytest.mark.moe_permute
@pytest.mark.parametrize("tokens,vllm_scratch", [(33, False), (33, True), (2048, True)])
def test_scratch_graph_and_growth(vllm_scratch, tokens):
    if vllm_scratch:
        NativeScratch = _reference_module().MoEPermuteScratch

        cls = NativeScratch
    else:
        cls = MoEPermuteScratch
    ws = cls(64, 16, _indexed_device())
    for t in [1, 513, tokens]:
        _, data = _build_inputs(
            {"case": ("graph", t, 128, 64, 6, 4, "uniform", 4)},
            torch.bfloat16,
            _TEST_DEVICE,
        )
        data["scratch"] = ws
        moe_permute(**data)
    before = moe_permute(**data)
    pointers = [v.data_ptr() for v in before[2:]]
    graph = _new_graph()
    with _device_fn.graph(graph):
        result = moe_permute(**data)
    for _ in range(3):
        data["topk_ids"].random_(0, 64)
        graph.replay()
        check(data, result)
        assert [v.data_ptr() for v in result[2:]] == pointers


@pytest.mark.moe_permute
def test_unpermute_composition():
    moe_unpermute = _reference_module().moe_unpermute

    _, data = _build_inputs({"case": workload.CASES[5]}, torch.bfloat16, _TEST_DEVICE)
    y, _, off, inv, _ = moe_permute(**data)
    weights = torch.rand(data["topk_ids"].shape, device=_TEST_DEVICE)
    out = torch.empty_like(data["hidden_states"])
    moe_unpermute(out, y, weights, inv, off)
    local = data["expert_map"][data["topk_ids"]] >= 0
    expected = (
        data["hidden_states"].float() * (weights * local).sum(-1, keepdim=True)
    ).to(out.dtype)
    torch.testing.assert_close(out, expected, rtol=0.01, atol=0.01)


@pytest.mark.moe_permute
@pytest.mark.parametrize("kind", ["dtype", "alignment", "output", "scratch"])
def test_invalid(kind):
    _, data = _build_inputs({"case": workload.CASES[0]}, torch.bfloat16, _TEST_DEVICE)
    if kind == "dtype":
        data["hidden_states"] = _as_double(data["hidden_states"])
    elif kind == "alignment":
        data["hidden_states"] = torch.empty(
            1, 7, device=_TEST_DEVICE, dtype=torch.bfloat16
        )
    elif kind == "output":
        data["permuted_hidden_states"] = torch.empty(2, 16, device=_TEST_DEVICE)
    elif kind == "scratch":
        data["scratch"] = MoEPermuteScratch(32, 32, _indexed_device())
    with pytest.raises((RuntimeError, AssertionError)):
        moe_permute(**data)


@pytest.mark.moe_permute
def test_native_scratch_public_buffers_and_lock(monkeypatch):
    workspace = _workspace()
    NativeScratch = _reference_module().MoEPermuteScratch

    _, data = _build_inputs({"case": workload.CASES[2]}, torch.bfloat16, _TEST_DEVICE)
    ws = NativeScratch(64, 16, _indexed_device())
    data["scratch"] = ws
    result = moe_permute(**data)
    assert result[2].data_ptr() == ws.expert_first_token_offset.data_ptr()
    assert result[3].data_ptr() == ws.inv_permuted_idx.data_ptr()
    assert result[4].data_ptr() == ws.permuted_idx.data_ptr()

    manager = workspace.WorkspaceManager(_indexed_device())
    monkeypatch.setattr(workspace, "_manager", manager)
    manager.lock()
    check(data, moe_permute(**data))
    larger = {
        **data,
        "hidden_states": data["hidden_states"].repeat(2, 1),
        "topk_ids": data["topk_ids"].repeat(2, 1),
        "a1q_scale": None,
    }
    with pytest.raises(AssertionError, match="locked"):
        moe_permute(**larger)


@pytest.mark.moe_permute
def test_bit_preservation_and_scale_dtype():
    _, data = _build_inputs({"case": workload.CASES[0]}, torch.float32, _TEST_DEVICE)
    bits = data["hidden_states"].view(torch.int32)
    bits.flatten()[:5] = torch.tensor(
        [0, -2147483648, 0x7F800000, -8388608, 0x7FC01234],
        device=_TEST_DEVICE,
        dtype=torch.int32,
    )
    check(data, moe_permute(**data))
    for dt in [torch.float16, torch.bfloat16, torch.float32, torch.uint8]:
        data["a1q_scale"] = torch.ones(1, 3, device=_TEST_DEVICE, dtype=dt)
        check(data, moe_permute(**data))
    data["a1q_scale"] = _as_double(data["a1q_scale"])
    check(data, moe_permute(**data))


@pytest.mark.moe_permute
def test_scratch_unspecified_cuda_index_and_empty():
    ws = MoEPermuteScratch(64, 64, _TEST_DEVICE)
    ws.reserve(1)
    for t in [0, 1]:
        _, data = _build_inputs(
            {"case": ("empty", t, 32, 64, 2, 1, "uniform", 0)},
            torch.float16,
            _TEST_DEVICE,
        )
        data["scratch"] = ws
        check(data, moe_permute(**data))


@pytest.mark.moe_permute
def test_allocate_graph():
    _, data = _build_inputs({"case": workload.CASES[0]}, torch.float16, _TEST_DEVICE)
    moe_permute(**data)
    graph = _new_graph()
    with _device_fn.graph(graph):
        result = moe_permute(**data)
    graph.replay()
    check(data, result)


@pytest.mark.moe_permute
@pytest.mark.parametrize("experts", [1, 1024])
def test_expert_count_limits(experts):
    _, data = _build_inputs(
        {"case": ("limits", 513, 16, experts, 3, 1, "uniform", 0)},
        torch.bfloat16,
        _TEST_DEVICE,
    )
    check(data, moe_permute(**data), _reference_op()(**data))


def _snapshot(result):
    return tuple(None if v is None else v.clone() for v in result)


def _same_outputs(actual, expected, valid=None):
    for i, (a, b) in enumerate(zip(actual, expected)):
        if a is None:
            assert b is None
        else:
            if i == 0 and valid is not None:
                a, b = a[:valid], b[:valid]
            assert a.dtype == b.dtype and a.shape == b.shape
            if i == 1:
                assert a.stride() == b.stride()
            aa, bb = (
                a.resolve_conj().resolve_neg().contiguous(),
                b.resolve_conj().resolve_neg().contiguous(),
            )
            torch.testing.assert_close(
                aa.reshape(-1).view(torch.uint8),
                bb.reshape(-1).view(torch.uint8),
                rtol=0,
                atol=0,
            )


@pytest.mark.moe_permute
@pytest.mark.parametrize("experts", [1025, 2048, 4096])
@pytest.mark.parametrize("tokens", [7, 1031])
@pytest.mark.parametrize("ep", [1, 4])
def test_more_than_1024_experts(experts, tokens, ep):
    _, data = _build_inputs(
        {"case": ("experts", tokens, 16, experts, 3, 1, "uniform", 0)},
        torch.bfloat16,
        _TEST_DEVICE,
    )
    if ep > 1:
        local = experts // ep
        mapping = torch.full((experts,), -1, device=_TEST_DEVICE, dtype=torch.int32)
        selected = torch.arange(local, device=_TEST_DEVICE) * ep
        mapping[selected] = torch.arange(
            local, device=_TEST_DEVICE, dtype=torch.int32
        ).flip(0)
        data["expert_map"] = mapping
        data["n_local_expert"] = local
    native = _reference_op()(**data)
    valid = native[2][-1].item()
    _same_outputs(moe_permute(**data), native, valid)


SCALE_DTYPES = [
    torch.bool,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.complex32,
    torch.complex64,
    torch.complex128,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
]


@pytest.mark.moe_permute
@pytest.mark.parametrize(
    "dtype,tokens",
    [(dtype, 33) for dtype in SCALE_DTYPES]
    + [(torch.uint8, 1031), (torch.complex128, 1031), (torch.bfloat16, 5001)],
)
def test_scale_dtype_native_matrix(dtype, tokens):
    if gems.vendor_name == "enflame" and dtype in (torch.float64, torch.complex128):
        pytest.skip(
            "enflame GCU has no native FP64/ComplexDouble storage; the raw "
            "byte oracle cannot hold full-width elements on this backend"
        )
    _, data = _build_inputs(
        {"case": ("scale", tokens, 16, 8, 2, 2, "uniform", 0)},
        torch.bfloat16,
        _TEST_DEVICE,
    )
    scale = torch.empty(tokens, 2, 3, device=_TEST_DEVICE, dtype=dtype)
    scale.view(torch.uint8).random_(0, 256)
    data["a1q_scale"] = scale
    native = _reference_op()(**data)
    _same_outputs(moe_permute(**data), native, native[2][-1].item())


@pytest.mark.moe_permute
@pytest.mark.parametrize(
    "layout", ["transpose", "slice", "broadcast", "conjugate", "negative", "extra_rows"]
)
def test_scale_layouts(layout):
    if gems.vendor_name == "enflame" and layout == "conjugate":
        pytest.skip(
            "enflame GCU replaces complex128 storage with complex64; the "
            "raw-storage oracle output exceeds its backing allocation"
        )
    _, data = _build_inputs({"case": workload.CASES[0]}, torch.bfloat16, _TEST_DEVICE)
    # Use T=3 so every route visits multiple source rows.
    data["hidden_states"] = torch.randn(
        3, 32, device=_TEST_DEVICE, dtype=torch.bfloat16
    )
    data["topk_ids"] = torch.tensor([[0, 1], [1, 0], [0, 1]], device=_TEST_DEVICE)
    data["n_expert"] = data["n_local_expert"] = 2
    if layout == "transpose":
        scale = torch.randn(7, 3, device=_TEST_DEVICE, dtype=torch.float64).T
    elif layout == "slice":
        scale = torch.randn(3, 14, device=_TEST_DEVICE, dtype=torch.float64)[:, 1::2]
    elif layout == "broadcast":
        scale = torch.randn(1, 7, device=_TEST_DEVICE).expand(3, 7)
    elif layout == "conjugate":
        device = "cpu" if _IS_ASCEND else _TEST_DEVICE
        scale = (
            torch.randn(3, 7, device=device, dtype=torch.complex128)
            .to(_TEST_DEVICE)
            .conj()
        )
    elif layout == "negative":
        scale = torch.randn(3, 7, device=_TEST_DEVICE)._neg_view()
    else:
        scale = torch.randn(5, 7, device=_TEST_DEVICE)
    data["a1q_scale"] = scale
    _same_outputs(moe_permute(**data), _reference_op()(**data))


@pytest.mark.moe_permute
@pytest.mark.parametrize("dtype", [torch.uint16, torch.uint32, torch.uint64])
def test_scale_unsupported_dtype_matches_native(dtype):
    _, data = _build_inputs({"case": workload.CASES[0]}, torch.bfloat16, _TEST_DEVICE)
    device = "cpu" if _IS_ASCEND else _TEST_DEVICE
    data["a1q_scale"] = torch.ones(1, 4, device=device, dtype=dtype).to(_TEST_DEVICE)
    with pytest.raises(NotImplementedError) as native:
        _reference_op()(**data)
    with pytest.raises(type(native.value)) as candidate:
        moe_permute(**data)
    assert str(candidate.value) == str(native.value)


@pytest.mark.moe_permute
@pytest.mark.parametrize("shape", [(), (3,), (2, 3)])
def test_passthrough_scale_cpu_and_strides(shape):
    _, data = _build_inputs({"case": workload.CASES[0]}, torch.bfloat16, _TEST_DEVICE)
    if len(shape) > 1:
        scale = torch.arange(6, device=_TEST_DEVICE).view(2, 3).T[:1]
    elif shape:
        scale = torch.arange(6, dtype=torch.float64)[::2]
    else:
        scale = torch.tensor(1.0, dtype=torch.float64)
    data["a1q_scale"] = scale
    a, b = moe_permute(**data), _reference_op()(**data)
    _same_outputs(a, b)
    if scale.ndim <= 1:
        assert a[1] is b[1] is scale


@pytest.mark.moe_permute
@pytest.mark.parametrize(
    "layout",
    [
        "activation_slice",
        "activation_transpose",
        "output_slice",
        "output_dtype",
        "map_stride",
        "map_int64",
    ],
)
def test_native_raw_storage_layouts(layout):
    if gems.vendor_name == "enflame" and layout == "output_dtype":
        pytest.skip(
            "enflame GCU replaces float64 storage with float32; contiguous "
            "comparison of the float64 output slice is not byte-stable"
        )
    device = _TEST_DEVICE
    x = torch.arange(3 * 16, device=device, dtype=torch.float32).view(3, 16)
    ids = torch.tensor([[0, 1], [1, 0], [0, 1]], device=device)
    data = dict(hidden_states=x, a1q_scale=None, topk_ids=ids, n_expert=2)
    if layout == "activation_slice":
        data["hidden_states"] = torch.arange(
            3 * 32, device=device, dtype=torch.float32
        ).view(3, 32)[:, ::2]
    elif layout == "activation_transpose":
        data["hidden_states"] = x.T.contiguous().T
    elif layout.startswith("output"):
        dtype = torch.float64 if layout == "output_dtype" else torch.float32
        first = torch.full((6, 32), -17, device=device, dtype=dtype)
        second = first.clone()
        a = first[:, ::2] if layout == "output_slice" else first[:, :16]
        b = second[:, ::2] if layout == "output_slice" else second[:, :16]
        actual = moe_permute(**data, permuted_hidden_states=a)
        expected = _reference_op()(**data, permuted_hidden_states=b)
        assert actual[0] is a and expected[0] is b
        _same_outputs(actual, expected)
        torch.testing.assert_close(
            first.view(torch.uint8), second.view(torch.uint8), rtol=0, atol=0
        )
        return
    elif layout == "map_stride":
        data["expert_map"] = torch.tensor(
            [0, 1, 1, 0], device=device, dtype=torch.int32
        )[::2]
    else:
        data["expert_map"] = torch.tensor([0, 1], device=device, dtype=torch.int64)
    _same_outputs(moe_permute(**data), _reference_op()(**data))


@pytest.mark.moe_permute
@pytest.mark.parametrize(
    "dtype", [torch.int32, torch.int64, torch.float32, torch.float16, torch.bool]
)
@pytest.mark.parametrize("layout", ["contiguous", "slice", "transpose"])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("use_scratch", [False, True])
def test_route_cast_layouts(dtype, layout, ep, use_scratch):
    ids = torch.tensor([[0, 1], [1, 0], [0, 1]], device=_TEST_DEVICE, dtype=dtype)
    if layout == "slice":
        ids = ids.repeat_interleave(2, dim=1)[:, ::2]
    elif layout == "transpose":
        ids = ids.T.contiguous().T
    data = dict(
        hidden_states=torch.arange(48, device=_TEST_DEVICE, dtype=torch.float32).view(
            3, 16
        ),
        a1q_scale=None,
        topk_ids=ids,
        n_expert=2,
        expert_map=(
            torch.tensor([0, 1], device=_TEST_DEVICE, dtype=torch.int32) if ep else None
        ),
    )
    if use_scratch:
        NativeScratch = _reference_module().MoEPermuteScratch

        data["scratch"] = NativeScratch(2, 2, _indexed_device())
    actual = _snapshot(moe_permute(**data))
    expected = _reference_op()(**data)
    _same_outputs(actual, expected)


@pytest.mark.moe_permute
@pytest.mark.parametrize(
    "tokens,hidden,topk", [(0, 16, 2), (3, 0, 2), (3, 16, 0), (0, 0, 0)]
)
@pytest.mark.parametrize("scratch_kind", ["none", "fresh", "warmed"])
def test_empty_dimensions_native(tokens, hidden, topk, scratch_kind):
    NativeScratch = _reference_module().MoEPermuteScratch

    data = dict(
        hidden_states=torch.empty(tokens, hidden, device=_TEST_DEVICE),
        a1q_scale=None,
        topk_ids=torch.zeros(tokens, topk, device=_TEST_DEVICE, dtype=torch.int64),
        n_expert=2,
    )
    if scratch_kind != "none":
        data["scratch"] = MoEPermuteScratch(2, 2, _TEST_DEVICE)
        native_scratch = NativeScratch(2, 2, _indexed_device())
        if scratch_kind == "warmed":
            data["scratch"].reserve(16)
            native_scratch.reserve(16)
        reference_data = {**data, "scratch": native_scratch}
    else:
        reference_data = data
    if scratch_kind == "fresh" and tokens * topk == 0:
        with pytest.raises(AttributeError) as native:
            _reference_op()(**reference_data)
        with pytest.raises(AttributeError) as candidate:
            moe_permute(**data)
        assert str(candidate.value) == str(native.value)
    else:
        actual = moe_permute(**data)
        expected = _reference_op()(**reference_data)
        if _USE_NATIVE_REFERENCE and tokens * topk == 0:
            # The native zero-grid launch leaves cudaErrorInvalidValue pending
            # on this CUDA build, despite returning correct empty tensors.
            # Clear the native runtime flag before launching comparison kernels.
            import ctypes

            cudart = ctypes.CDLL(f"libcudart.so.{torch.version.cuda.split('.')[0]}")
            cudart.cudaGetLastError()
        _same_outputs(actual, expected)


@pytest.mark.moe_permute
@pytest.mark.parametrize(
    "kind",
    [
        "alignment",
        "output_shape",
        "activation_dtype",
        "rank",
        "scratch_experts",
        "scratch_local",
        "rows",
    ],
)
def test_exception_classes_native(kind):
    x = torch.randn(3, 16, device=_TEST_DEVICE)
    ids = torch.zeros(3, 2, device=_TEST_DEVICE, dtype=torch.int64)
    data = dict(hidden_states=x, a1q_scale=None, topk_ids=ids, n_expert=2)
    if kind == "alignment":
        data["hidden_states"] = x[:, :7]
    elif kind == "output_shape":
        data["permuted_hidden_states"] = torch.empty(6, 7, device=_TEST_DEVICE)
    elif kind == "activation_dtype":
        data["hidden_states"] = _as_double(x)
    elif kind == "rank":
        data["hidden_states"] = x.flatten()
    elif kind == "rows":
        data["topk_ids"] = ids[:2]
        data["scratch"] = MoEPermuteScratch(2, 2, _TEST_DEVICE)
    else:
        data["scratch"] = MoEPermuteScratch(
            3 if kind == "scratch_experts" else 2,
            1 if kind == "scratch_local" else 2,
            _TEST_DEVICE,
        )
    with pytest.raises(Exception) as native:
        _reference_op()(**data)
    with pytest.raises(type(native.value)) as candidate:
        moe_permute(**data)
    if kind != "activation_dtype":
        assert str(candidate.value) == str(native.value)
    else:
        assert "data type dispatch fail" in str(candidate.value)


@pytest.mark.moe_permute
@pytest.mark.parametrize("ep", [1, 4])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("tokens", [33, 1031, 5001])
def test_scratch_public_state_native(ep, dtype, tokens):
    from dataclasses import fields

    NativeScratch = _reference_module().MoEPermuteScratch

    _, data = _build_inputs(
        {"case": ("state", tokens, 16, 64, 2, ep, "uniform", 0)},
        torch.bfloat16,
        _TEST_DEVICE,
    )
    data["topk_ids"] = data["topk_ids"].to(dtype)
    candidate = MoEPermuteScratch(64, 64 // ep, _TEST_DEVICE)
    reference = NativeScratch(64, 64 // ep, _indexed_device())
    assert [f.name for f in fields(candidate)] == [f.name for f in fields(reference)]
    n = tokens * 2
    names = (
        "permuted_idx",
        "inv_permuted_idx",
        "permuted_experts_id",
        "sorted_row_idx",
        "topk_ids_int32",
        "topk_ids_for_sort",
    )
    for scratch in (candidate, reference):
        scratch.reserve(n + 17)
        for name in names:
            getattr(scratch, name).fill_(-99)
    pointers = {name: getattr(candidate, name).data_ptr() for name in names}
    off_ptr = candidate.expert_first_token_offset.data_ptr()
    a = moe_permute(**data, scratch=candidate)
    b = _reference_op()(**data, scratch=reference)
    _same_outputs(a, b, b[2][-1].item())
    assert candidate.max_expanded_rows == reference.max_expanded_rows == n + 17
    for name in ("token_expert_indices", *names, "expert_first_token_offset"):
        torch.testing.assert_close(
            getattr(candidate, name), getattr(reference, name), rtol=0, atol=0
        )
    if _USE_NATIVE_REFERENCE:
        assert candidate.sort_workspace.numel() >= reference.sort_workspace.numel()
    else:
        # CUB capacity is NVIDIA-specific. On MUSA/PPU/MetaX check the opaque
        # buffer's shape and ownership, not equality with the CPU sorter's size.
        assert candidate.sort_workspace.ndim == 1
        pointer = candidate.sort_workspace.data_ptr()
        candidate.reserve(n)
        assert candidate.sort_workspace.data_ptr() == pointer
    assert (
        candidate.sort_workspace.dtype == reference.sort_workspace.dtype == torch.int8
    )
    assert all(
        getattr(candidate, name).data_ptr() == ptr for name, ptr in pointers.items()
    )
    candidate.reserve(n + 33)
    assert candidate.expert_first_token_offset.data_ptr() == off_ptr
    torch.testing.assert_close(
        candidate.token_expert_indices,
        torch.arange(n + 33, device=_TEST_DEVICE, dtype=torch.int32),
    )


@pytest.mark.moe_permute
@pytest.mark.parametrize("initial", ["native", "triton"])
def test_scratch_backend_switch_after_lock(initial, monkeypatch):
    workspace = _workspace()
    NativeScratch = _reference_module().MoEPermuteScratch

    _, data = _build_inputs({"case": workload.CASES[2]}, torch.bfloat16, _TEST_DEVICE)
    cls = NativeScratch if initial == "native" else MoEPermuteScratch
    scratch = cls(64, 16, _indexed_device())
    first_op = _reference_op() if initial == "native" else moe_permute
    first_op(**data, scratch=scratch)

    manager = workspace.WorkspaceManager(_indexed_device())
    monkeypatch.setattr(workspace, "_manager", manager)
    manager.lock()
    public_ptr = scratch.permuted_idx.data_ptr()
    for op in [moe_permute, _reference_op(), moe_permute]:
        actual = _snapshot(op(**data, scratch=scratch))
        expected = _reference_op()(**data)
        _same_outputs(actual, expected, expected[2][-1].item())
        assert scratch.permuted_idx.data_ptr() == public_ptr
    # Both implementations must report the same lock exception for growth.
    with pytest.raises(AssertionError) as ref:
        NativeScratch.reserve(scratch, scratch.max_expanded_rows + 1)
    with pytest.raises(type(ref.value)) as got:
        MoEPermuteScratch.reserve(scratch, scratch.max_expanded_rows + 1)
    assert str(got.value) == str(ref.value)


@pytest.mark.moe_permute
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float32])
def test_scratch_prepare_topk_ids(dtype):
    NativeScratch = _reference_module().MoEPermuteScratch

    candidate = MoEPermuteScratch(8, 8, _TEST_DEVICE)
    native = NativeScratch(8, 8, _indexed_device())
    for ws in (candidate, native):
        ws.reserve(20)
    ids = torch.arange(12, device=_TEST_DEVICE, dtype=dtype).view(3, 4)[:, ::2]
    a, b = candidate.prepare_topk_ids(ids), native.prepare_topk_ids(ids)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    if dtype == torch.int32:
        assert a is b is ids
    else:
        assert a.data_ptr() == candidate.topk_ids_int32.data_ptr()


@pytest.mark.moe_permute
@pytest.mark.parametrize("native_first", [False, True])
def test_shared_workspace_resource_and_lanes(native_first, monkeypatch):
    workspace = _workspace()
    native_get = _reference_module().get_moe_permute_scratch

    from flaggems_vllm import get_moe_permute_scratch as gems_get

    manager = workspace.WorkspaceManager(_indexed_device(), num_ubatches=2, num_lanes=2)
    monkeypatch.setattr(workspace, "_manager", manager)
    ubatch = 0
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: ubatch)
    kwargs = dict(num_experts=8, num_local_experts=8, device=_indexed_device())
    instances = []
    for u in range(2):
        ubatch = u
        for lane in range(2):
            with workspace.use_workspace_lane(lane):
                first, second = (
                    (native_get, gems_get) if native_first else (gems_get, native_get)
                )
                a = first(**kwargs)
                NativeScratch = _reference_module().MoEPermuteScratch

                assert isinstance(a, NativeScratch)
                assert second(**kwargs) is a
                x = torch.randn(3, 16, device=_TEST_DEVICE)
                ids = torch.randint(8, (3, 2), device=_TEST_DEVICE)
                data = dict(hidden_states=x, a1q_scale=None, topk_ids=ids, n_expert=8)
                actual = _snapshot(moe_permute(**data, scratch=a))
                _same_outputs(actual, _reference_op()(**data))
                instances.append(a)
    if _USE_NATIVE_REFERENCE:

        def unexpected_query(*args):
            pytest.fail("explicit scratch reserve invoked the native size query")

        monkeypatch.setattr(
            torch.ops._moe_C, "moe_permute_sort_workspace_size", unexpected_query
        )
        for scratch in instances:
            scratch.reserve(1024)
    assert len({ws.permuted_idx.data_ptr() for ws in instances}) == 4
    manager.lock()
    for u in range(2):
        ubatch = u
        for lane in range(2):
            with workspace.use_workspace_lane(lane):
                assert gems_get(**kwargs) is instances[u * 2 + lane]
                assert native_get(**kwargs) is instances[u * 2 + lane]
    with pytest.raises(AssertionError):
        gems_get(num_experts=16, num_local_experts=16, device=_indexed_device())


@pytest.mark.moe_permute
@pytest.mark.parametrize("local", [0, 1, 2, 5])
@pytest.mark.parametrize("tokens", [3, 1031, 5001])
def test_no_map_local_count_native(local, tokens):
    data = dict(
        hidden_states=torch.randn(tokens, 16, device=_TEST_DEVICE),
        a1q_scale=None,
        topk_ids=torch.randint(2, (tokens, 2), device=_TEST_DEVICE),
        n_expert=2,
        n_local_expert=local,
    )
    _same_outputs(moe_permute(**data), _reference_op()(**data))


@pytest.mark.moe_permute
def test_identity_alias_native():
    x = torch.randn(3, 16, device=_TEST_DEVICE)
    y = x.clone()
    ids = torch.zeros(3, 1, device=_TEST_DEVICE, dtype=torch.int64)
    actual = moe_permute(x, None, ids, 1, permuted_hidden_states=x)
    expected = _reference_op()(y, None, ids, 1, permuted_hidden_states=y)
    assert actual[0] is x and expected[0] is y
    _same_outputs(actual, expected)


@pytest.mark.moe_permute
@pytest.mark.parametrize(
    "dtype",
    [
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.uint16,
        torch.uint32,
        torch.uint64,
        torch.float64,
        torch.complex64,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    ],
)
def test_additional_route_dtypes(dtype):
    if gems.vendor_name == "enflame" and dtype == torch.float64:
        pytest.skip(
            "enflame GCU replaces float64 route storage with float32; CPU "
            "raw-storage cast semantics are unreachable"
        )
    if (_IS_METAX and dtype in (torch.uint16, torch.uint32, torch.uint64)) or (
        _IS_ASCEND and dtype in (torch.float64, torch.float8_e4m3fn, torch.float8_e5m2)
    ):
        # The device's Torch build cannot construct these dtypes by casting.
        # Construct the identical payload on CPU, then copy without a cast.
        ids = torch.tensor([[0, 1], [1, 0], [0, 1]], dtype=dtype).to(_TEST_DEVICE)
    else:
        ids = torch.tensor([[0, 1], [1, 0], [0, 1]], device=_TEST_DEVICE).to(dtype)
    assert ids.dtype == dtype
    data = dict(
        hidden_states=torch.randn(3, 16, device=_TEST_DEVICE),
        a1q_scale=None,
        topk_ids=ids,
        n_expert=2,
    )
    _same_outputs(moe_permute(**data), _reference_op()(**data))


@pytest.mark.moe_permute
def test_no_native_compute_fallback(monkeypatch):
    _, data = _build_inputs({"case": workload.CASES[2]}, torch.bfloat16, _TEST_DEVICE)
    expected = _snapshot(_reference_op()(**data))
    # Warm kernels before replacing framework helpers used by test utilities.
    warm = MoEPermuteScratch(64, 16, _TEST_DEVICE)
    moe_permute(**data, scratch=warm)
    fast_cases = []
    if _IS_METAX or _IS_HYGON or _IS_ASCEND:
        # Exercise EP, scratch and dense routing with framework helpers forbidden.
        for tokens, hidden, experts, ep, reuse, dtype in (
            (1024, 32, 64, 4, False, torch.bfloat16),
            (1031, 32, 64, 4, True, torch.bfloat16),
            (4097, 512, 128, 1, False, torch.uint8),
        ):
            _, inputs = _build_inputs(
                {
                    "case": (
                        "fallback_guard",
                        tokens,
                        hidden,
                        experts,
                        2,
                        ep,
                        "uniform",
                        0,
                    )
                },
                dtype,
                _TEST_DEVICE,
            )
            target = _snapshot(_reference_op()(**inputs))
            if reuse:
                inputs["scratch"] = MoEPermuteScratch(
                    experts, experts // ep, _TEST_DEVICE
                )
            moe_permute(**inputs)
            fast_cases.append((inputs, target))

    def forbidden(*args, **kwargs):
        pytest.fail("production invoked a native/torch computation fallback")

    if _IS_METAX or _IS_HYGON or _IS_ASCEND:
        for name in ("argsort", "sort", "index_select", "gather", "cumsum"):
            monkeypatch.setattr(torch, name, forbidden)
    for name in (
        "moe_permute",
        "moe_permute_with_scratch",
        "moe_prepare_scatter",
        "moe_permute_sort_workspace_size",
    ):
        monkeypatch.setattr(
            torch.ops._moe_C, name, forbidden, raising=_USE_NATIVE_REFERENCE
        )
    monkeypatch.setattr(torch, "arange", forbidden)
    actual = moe_permute(**data, scratch=MoEPermuteScratch(64, 16, _TEST_DEVICE))
    _same_outputs(actual, expected, expected[2][-1].item())
    for inputs, target in fast_cases:
        actual = moe_permute(**inputs)
        _same_outputs(actual, target, target[2][-1].item())


@pytest.mark.moe_permute
@pytest.mark.parametrize("tokens,topk", [(3, 2), (1, 1), (1, 2), (0, 2), (3, 0)])
@pytest.mark.parametrize("tail", [(2, 4), (1, 4), (4, 1), (0, 4), (2, 0), (2, 3, 4)])
def test_scale_output_strides_native(tokens, topk, tail):
    import ctypes
    import itertools

    x = torch.randn(tokens, 16, device=_TEST_DEVICE)
    ids = torch.zeros(tokens, topk, device=_TEST_DEVICE, dtype=torch.int64)
    base = torch.randn((max(tokens, 1), *tail), device=_TEST_DEVICE)
    for permutation in itertools.permutations(range(1, base.ndim)):
        original = base.permute(0, *permutation)[:tokens]
        cases = [original, original[:1].expand(tokens, *original.shape[1:])]
        if original.ndim == 3 and original.shape[2]:
            cases.append(original[:, :, :1].expand(tokens, original.shape[1], 4))
        for scale in cases:
            a = moe_permute(x, scale, ids, 1)
            b = _reference_op()(x, scale, ids, 1)
            if _USE_NATIVE_REFERENCE and tokens * topk == 0:
                ctypes.CDLL(
                    f"libcudart.so.{torch.version.cuda.split('.')[0]}"
                ).cudaGetLastError()
            _same_outputs(a, b)


@pytest.mark.moe_permute
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_activation_all_16bit_payloads(dtype):
    # Includes every NaN payload, infinity, subnormal and both signed zeros.
    x = (
        torch.arange(65536, device=_TEST_DEVICE)
        .to(torch.int16)
        .view(dtype)
        .reshape(512, 128)
    )
    ids = torch.randint(8, (512, 2), device=_TEST_DEVICE)
    expected = _reference_op()(x, None, ids, 8)
    _same_outputs(moe_permute(x, None, ids, 8), expected)


@pytest.mark.moe_permute
@pytest.mark.parametrize("leading", [0, 1, 6, 7, 8])
@pytest.mark.parametrize(
    "tail,use_scratch,ep",
    [
        ((0,), False, False),
        ((0, 3), True, False),
        ((2, 0), False, True),
        ((1, 0, 2), True, True),
    ],
)
def test_empty_scale_tail_native(leading, tail, use_scratch, ep):
    NativeScratch = _reference_module().MoEPermuteScratch

    _, data = _build_inputs(
        {"case": ("empty_scale", 7, 16, 8, 3, 2 if ep else 1, "uniform", 0)},
        torch.bfloat16,
        _TEST_DEVICE,
    )
    data["a1q_scale"] = torch.empty((leading, *tail), device=_TEST_DEVICE)
    native_data = dict(data)
    if use_scratch:
        args = (8, data["n_local_expert"], _indexed_device())
        data["scratch"] = MoEPermuteScratch(*args)
        native_data["scratch"] = NativeScratch(*args)
    if leading == 0:
        with pytest.raises(IndexError) as expected:
            _reference_op()(**native_data)
        with pytest.raises(IndexError) as actual:
            moe_permute(**data)
        assert str(actual.value) == str(expected.value)
    else:
        expected = _reference_op()(**native_data)
        actual = moe_permute(**data)
        _same_outputs(actual, expected, expected[2][-1].item())
        assert actual[1].shape == (21, *tail)


@pytest.fixture
def vllm032_workspace(monkeypatch):
    """Fresh real workspace manager, without importing vLLM's global fixtures."""
    workspace = _workspace()

    manager = workspace.WorkspaceManager(_indexed_device())
    monkeypatch.setattr(workspace, "_manager", manager)
    return manager


def _vllm032_scratch(experts=16, local=None):
    from flaggems_vllm import get_moe_permute_scratch

    return get_moe_permute_scratch(
        num_experts=experts,
        num_local_experts=experts if local is None else local,
        device=_indexed_device(),
    )


@pytest.mark.moe_permute
@pytest.mark.parametrize(
    "tokens,hidden,experts,topk,ep,use_scratch",
    [
        pytest.param(
            t,
            h,
            e,
            k,
            ep,
            use_scratch,
            id=f"t{t}-h{h}-e{e}-k{k}-ep{ep}-{use_scratch}",
        )
        # Cross the small batches with representative routing configurations.
        # The long prefill uses a narrow row and two routes to bound oracle cost.
        for t, h, e, k, ep in [
            (1, 2048, 16, 2, 1),
            (1, 2048, 64, 6, 4),
            (1, 2048, 256, 8, 16),
            (1, 7168, 16, 8, 4),
            (1, 7168, 64, 2, 16),
            (1, 7168, 256, 6, 1),
            (33, 2048, 16, 8, 16),
            (33, 2048, 64, 6, 1),
            (33, 2048, 256, 2, 4),
            (33, 7168, 16, 2, 1),
            (33, 7168, 64, 8, 4),
            (33, 7168, 256, 6, 16),
            (1024, 2048, 16, 6, 16),
            (1024, 2048, 64, 8, 1),
            (1024, 2048, 256, 2, 4),
            (1024, 7168, 64, 2, 1),
            (5000, 2048, 64, 2, 4),
        ]
        for use_scratch in (False, True)
        if not workload.is_excluded_vllm_case(
            "test_matrix", (t, h, e, k, ep), use_scratch
        )
    ],
)
def test_vllm032_routing_cases(
    tokens, hidden, experts, topk, ep, use_scratch, vllm032_workspace
):
    """Retained upstream combinations, real routing, permute + unpermute."""
    NativeScratch = _reference_module().MoEPermuteScratch
    moe_unpermute = _reference_module().moe_unpermute

    data, weights = _build_vllm_inputs(tokens, hidden, experts, topk, ep)
    native_data = dict(data)
    if use_scratch:
        data["scratch"] = _vllm032_scratch(experts, data["n_local_expert"])
        native_data["scratch"] = NativeScratch(
            experts, data["n_local_expert"], _indexed_device()
        )
    expected = _reference_op()(**native_data)
    actual = moe_permute(**data)
    _same_outputs(actual, expected, expected[2][-1].item())
    # Match upstream's simulated grouped GEMM and downstream unpermute path.
    noise = torch.randn_like(actual[0])
    out, ref = torch.empty_like(data["hidden_states"]), torch.empty_like(
        data["hidden_states"]
    )
    moe_unpermute(out, 0.5 * actual[0] + noise, weights, actual[3], actual[2])
    moe_unpermute(ref, 0.5 * expected[0] + noise, weights, expected[3], expected[2])
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=0)


@pytest.mark.moe_permute
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tokens", [1, 33, 128])
@pytest.mark.parametrize("topk", [1, 6, 8])
def test_vllm032_scratch_reuses_buffers(dtype, tokens, topk, vllm032_workspace):
    """Upstream's 18 buffer reuse combinations, including changed graph inputs."""
    data, _ = _build_vllm_inputs(tokens, 2048, 16, topk, dtype=dtype)
    scratch = _vllm032_scratch()
    first = moe_permute(**data, scratch=scratch)
    vllm032_workspace.lock()
    assert _vllm032_scratch() is scratch
    graph = _new_graph()
    with _device_fn.graph(graph):
        second = moe_permute(**data, scratch=_vllm032_scratch())
    for _ in range(2):
        data["hidden_states"].add_(1)
        data["topk_ids"].copy_(data["topk_ids"].roll(1, 0))
        graph.replay()
        expected = _reference_op()(**data)
        _same_outputs(second, expected)
    for a, b in zip(first[2:], second[2:]):
        assert a.data_ptr() == b.data_ptr()
    assert second[3].data_ptr() == scratch.inv_permuted_idx.data_ptr()
    assert second[4].data_ptr() == scratch.permuted_idx.data_ptr()


@pytest.mark.moe_permute
def test_vllm032_scratch_across_graph_sizes(vllm032_workspace):
    scratch = _vllm032_scratch()
    scratch.reserve(128 * 6)
    vllm032_workspace.lock()
    runs = []
    for tokens in (128, 1, 33):
        data, _ = _build_vllm_inputs(tokens, 2048, 16, 6)
        moe_permute(**data, scratch=scratch)
        graph = _new_graph()
        with _device_fn.graph(graph):
            output = moe_permute(**data, scratch=scratch)
        runs.append((graph, data, output))
    for graph, data, output in runs + runs[::-1]:
        data["hidden_states"].add_(1)
        data["topk_ids"].copy_((data["topk_ids"] + 1) % 16)
        graph.replay()
        _same_outputs(output, _reference_op()(**data))


@pytest.mark.moe_permute
def test_vllm032_execution_slots(monkeypatch):
    workspace = _workspace()

    manager = workspace.WorkspaceManager(_indexed_device(), num_ubatches=2, num_lanes=2)
    monkeypatch.setattr(workspace, "_manager", manager)
    ubatch = 0
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: ubatch)
    runs = []
    for i, tokens in enumerate((1, 7, 33, 64)):
        ubatch = i // 2
        stream = _device_fn.Stream()
        stream.wait_stream(_device_fn.current_stream())
        with workspace.use_workspace_lane(i % 2), _device_fn.stream(stream):
            data, _ = _build_vllm_inputs(tokens, 2048, 16, 6)
            scratch = _vllm032_scratch()
            moe_permute(**data, scratch=scratch)
            graph = _new_graph()
            with _device_fn.graph(graph, stream=stream):
                output = moe_permute(**data, scratch=scratch)
            runs.append((stream, graph, data, output, scratch))
        _device_fn.current_stream().wait_stream(stream)
    assert len({run[-1].permuted_idx.data_ptr() for run in runs}) == 4
    manager.lock()
    for _ in range(3):
        for i, (stream, graph, data, _, scratch) in enumerate(runs):
            ubatch = i // 2
            with workspace.use_workspace_lane(i % 2), _device_fn.stream(stream):
                assert _vllm032_scratch() is scratch
                data["hidden_states"].add_(1)
                data["topk_ids"].copy_((data["topk_ids"] + 1) % 16)
                graph.replay()
        for stream, _, data, output, _ in runs:
            _device_fn.current_stream().wait_stream(stream)
            _same_outputs(output, _reference_op()(**data))


@pytest.mark.moe_permute
def test_vllm032_without_workspace_manager(monkeypatch):
    workspace = _workspace()

    monkeypatch.setattr(workspace, "_manager", None)
    first, second = _vllm032_scratch(4), _vllm032_scratch(4)
    first.reserve(8)
    second.reserve(8)
    assert (
        first.token_expert_indices.data_ptr() != second.token_expert_indices.data_ptr()
    )
    for scratch in (first, second):
        torch.testing.assert_close(
            scratch.token_expert_indices,
            torch.arange(8, dtype=torch.int32, device=_TEST_DEVICE),
        )


@pytest.mark.moe_permute
def test_vllm032_invalid_experts_with_scratch(vllm032_workspace):
    moe_unpermute = _reference_module().moe_unpermute

    x = torch.arange(5 * 16, dtype=torch.bfloat16, device=_TEST_DEVICE).view(5, 16)
    ids = torch.tensor([[0], [-1], [1], [4], [2]], device=_TEST_DEVICE)
    mapping = torch.tensor([0, 1, -1, -1], device=_TEST_DEVICE, dtype=torch.int32)
    scratch = MoEPermuteScratch(4, 2, x.device)
    actual = moe_permute(x, None, ids, 4, 2, mapping, scratch=scratch)
    _same_outputs(actual, _reference_op()(x, None, ids, 4, 2, mapping), 2)
    torch.testing.assert_close(
        actual[2], torch.tensor([0, 1, 2], device=_TEST_DEVICE, dtype=torch.int64)
    )
    assert torch.all(actual[3][[1, 3, 4]] >= actual[2][-1])
    out = torch.empty_like(x)
    moe_unpermute(
        out, actual[0], torch.ones(5, 1, device=_TEST_DEVICE), actual[3], actual[2]
    )
    ref = torch.zeros_like(x)
    ref[[0, 2]] = x[[0, 2]]
    torch.testing.assert_close(out, ref)
    # moe_prepare_scatter is a separate native operator, not implemented here.


@pytest.mark.moe_permute
def test_vllm032_scratch_growth_until_lock(vllm032_workspace):
    scratch = _vllm032_scratch()

    def run(tokens, topk, dtype):
        data, _ = _build_vllm_inputs(tokens, 64, 16, topk, dtype=dtype)
        actual = moe_permute(**data, scratch=scratch)
        _same_outputs(actual, _reference_op()(**data))

    run(8, 6, torch.bfloat16)
    run(64, 6, torch.bfloat16)
    run(384, 1, torch.float8_e4m3fn)
    assert scratch.max_expanded_rows == 384
    vllm032_workspace.lock()
    run(64, 6, torch.bfloat16)
    with pytest.raises(AssertionError, match="Scratch growth is not allowed"):
        run(65, 6, torch.bfloat16)
    assert _vllm032_scratch().max_expanded_rows == 384


@pytest.mark.moe_permute
@pytest.mark.parametrize("routes", ["mixed", "all_local", "all_remote"])
@pytest.mark.parametrize("use_scratch", [False, True])
@pytest.mark.parametrize("scale_kind", ["none", "scalar", "empty"])
def test_sparse_ep_copy_bitwise_and_tail(routes, use_scratch, scale_kind):
    NativeScratch = _reference_module().MoEPermuteScratch

    # Non-power-of-two width, including every BF16 bit pattern, exercises the
    # persistent tile tail. Prefilled output makes untouched remote rows defined.
    tokens, hidden, topk, experts, local = 2051, 4112, 6, 64, 4
    x = (
        torch.arange(tokens * hidden, device=_TEST_DEVICE)
        .to(torch.int16)
        .view(torch.bfloat16)
        .reshape(tokens, hidden)
    )
    ids = (
        torch.arange(tokens * topk, device=_TEST_DEVICE).reshape(tokens, topk) % experts
    )
    if routes == "all_local":
        ids %= local
    elif routes == "all_remote":
        ids = ids % (experts - local) + local
    mapping = torch.full((experts,), -1, device=_TEST_DEVICE, dtype=torch.int32)
    mapping[:local] = torch.arange(local, device=_TEST_DEVICE, dtype=torch.int32)
    out = torch.full((tokens * topk, hidden), -17, device=_TEST_DEVICE, dtype=x.dtype)
    scale = None
    if scale_kind == "scalar":
        scale = torch.tensor(0.5)
    elif scale_kind == "empty":
        scale = torch.empty((1, 2, 0), device=_TEST_DEVICE)
    data = dict(
        hidden_states=x,
        a1q_scale=scale,
        topk_ids=ids,
        n_expert=experts,
        n_local_expert=local,
        expert_map=mapping,
        permuted_hidden_states=out,
    )
    native_data = {**data, "permuted_hidden_states": out.clone()}
    if use_scratch:
        data["scratch"] = MoEPermuteScratch(experts, local, x.device)
        native_data["scratch"] = NativeScratch(experts, local, x.device)
    expected = _reference_op()(**native_data)
    actual = moe_permute(**data)
    _same_outputs(actual, expected)
    if use_scratch:
        for field in ("permuted_experts_id", "sorted_row_idx", "topk_ids_for_sort"):
            torch.testing.assert_close(
                getattr(data["scratch"], field),
                getattr(native_data["scratch"], field),
                rtol=0,
                atol=0,
            )


@pytest.mark.moe_permute
@pytest.mark.parametrize("hidden,ep", [(2048, 1), (2048, 4), (4112, 16)])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("layout", ["contiguous", "transpose", "slice"])
def test_direct_plan_layouts_and_bits(hidden, ep, id_dtype, layout):
    # Just beyond the old histogram threshold, with a batch size absent from
    # the benchmark. Checks the direct scan for raw/dense/strided route casts.
    data, _ = _build_vllm_inputs(4113, hidden, 16, 2, ep)
    x = (
        torch.arange(4113 * hidden, device=_TEST_DEVICE)
        .to(torch.int16)
        .view(torch.bfloat16)
        .reshape(4113, hidden)
    )
    ids = data["topk_ids"].to(id_dtype)
    if layout == "transpose":
        ids = ids.t().contiguous().t()
    elif layout == "slice":
        base = torch.zeros((4113, 4), dtype=id_dtype, device=_TEST_DEVICE)
        base[:, ::2] = ids
        ids = base[:, ::2]
    data.update(
        hidden_states=x,
        topk_ids=ids,
        permuted_hidden_states=torch.full(
            (8226, hidden), -17, device=_TEST_DEVICE, dtype=x.dtype
        ),
    )
    reference = {
        **data,
        "permuted_hidden_states": data["permuted_hidden_states"].clone(),
    }
    expected = _reference_op()(**reference)
    _same_outputs(moe_permute(**data), expected)


@pytest.mark.moe_permute
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_direct_plan_public_scratch_switch(id_dtype):
    NativeScratch = _reference_module().MoEPermuteScratch

    data, _ = _build_vllm_inputs(4113, 2048, 64, 2, 16)
    data["topk_ids"] = data["topk_ids"].to(id_dtype)
    scratch = MoEPermuteScratch(64, 4, _indexed_device())
    native_scratch = NativeScratch(64, 4, _indexed_device())
    for ws in (scratch, native_scratch):
        ws.reserve(8226 + 13)
    for hidden in (2048, 4096, 2048):
        # Switch direct -> histogram -> direct at the same reserved capacity,
        # and let native consume the public scratch between Triton calls.
        data["hidden_states"] = torch.randn(
            4113, hidden, device=_TEST_DEVICE, dtype=torch.bfloat16
        )
        data["topk_ids"] = data["topk_ids"].roll(1, 0)
        expected = _reference_op()(**data, scratch=native_scratch)
        actual = moe_permute(**data, scratch=scratch)
        valid = expected[2][-1].item()
        _same_outputs(actual, expected, valid)
        for name in ("permuted_experts_id", "sorted_row_idx", "topk_ids_for_sort"):
            torch.testing.assert_close(
                getattr(scratch, name)[:8226],
                getattr(native_scratch, name)[:8226],
                rtol=0,
                atol=0,
            )
        _same_outputs(_reference_op()(**data, scratch=scratch), expected, valid)


@pytest.mark.moe_permute
@pytest.mark.parametrize("dtype", workload.DTYPES)
@pytest.mark.parametrize("use_scratch", [False, True])
@pytest.mark.parametrize(
    "hidden,routes", [(128, "mixed"), (144, "all_remote"), (256, "all_local")]
)
def test_narrow_copy_payload_scale_and_tail(dtype, use_scratch, hidden, routes):
    # Partial row tiles, non-power-of-two widths, and EP tails exercise the
    # multi-row copy independently of the benchmark's regular geometry.
    tokens, topk, experts, local = 1031, 8, 16, 4
    x = torch.empty((tokens, hidden), dtype=dtype, device=_TEST_DEVICE)
    x.view(torch.uint8).random_(0, 256)
    ids = torch.arange(tokens * topk, device=_TEST_DEVICE).reshape(tokens, topk)
    if routes == "all_remote":
        ids = ids % (experts - local) + local
    elif routes == "all_local":
        ids = ids % local
    else:
        ids = ids % experts
    mapping = torch.full((experts,), -1, device=_TEST_DEVICE, dtype=torch.int32)
    mapping[:local] = torch.arange(local, device=_TEST_DEVICE, dtype=torch.int32)
    out = torch.empty((tokens * topk, hidden), dtype=dtype, device=_TEST_DEVICE)
    out.view(torch.uint8).fill_(0xA5)
    data = dict(
        hidden_states=x,
        a1q_scale=torch.randn((tokens, 3), device=_TEST_DEVICE),
        topk_ids=ids,
        n_expert=experts,
        n_local_expert=local,
        expert_map=mapping,
        permuted_hidden_states=out,
    )
    native_data = {**data, "permuted_hidden_states": out.clone()}
    if use_scratch:
        data["scratch"] = MoEPermuteScratch(experts, local, x.device)
        native_data["scratch"] = _reference_module().MoEPermuteScratch(
            experts, local, x.device
        )
    expected = _reference_op()(**native_data)
    _same_outputs(moe_permute(**data), expected)


@pytest.mark.moe_permute
@pytest.mark.parametrize(
    "dtype,experts,layout",
    [
        (torch.uint8, 16, "contiguous"),
        (torch.float8_e4m3fn, 16, "transpose"),
        (torch.float8_e5m2, 4096, "contiguous"),
        (torch.uint8, 4096, "transpose"),
    ],
)
def test_maps_copy_partial_width_and_hierarchical_scan(dtype, experts, layout):
    tokens, hidden, topk = 1031, 1040, 8
    x = torch.empty((tokens, hidden), dtype=dtype, device=_TEST_DEVICE)
    x.view(torch.uint8).random_(0, 256)
    ids = torch.arange(tokens * topk, device=_TEST_DEVICE).reshape(tokens, topk)
    ids = ids % experts
    if layout == "transpose":
        ids = ids.t().contiguous().t()
    data = dict(hidden_states=x, a1q_scale=None, topk_ids=ids, n_expert=experts)
    _same_outputs(moe_permute(**data), _reference_op()(**data))


# Independent CPU examples validate the reference itself.


def _torch_reference_example_inputs():
    return torch.arange(12, dtype=torch.float32).reshape(3, 4), torch.tensor(
        [[1, 0], [0, 2], [1, 0]]
    )


@pytest.mark.moe_permute
def test_reference_stable_order_and_weighted_composition():
    x, ids = _torch_reference_example_inputs()
    y, scale, offsets, inverse, forward = torch_reference.moe_permute(x, None, ids, 3)
    assert scale is None
    assert offsets.tolist() == [0, 3, 5, 6]
    assert inverse.tolist() == [3, 0, 1, 5, 4, 2]
    assert forward.tolist() == [1, 2, 5, 0, 4, 3]
    torch.testing.assert_close(y, x[[0, 1, 2, 0, 2, 1]], rtol=0, atol=0)
    out = torch.empty_like(x)
    weights = torch.tensor([[0.25, 0.75], [1.0, 2.0], [0.5, 0.5]])
    torch_reference.moe_unpermute(out, y, weights, inverse, offsets)
    torch.testing.assert_close(out, x * torch.tensor([[1], [3], [1]]))


@pytest.mark.moe_permute
def test_reference_ep_invalid_routes_scale_and_untouched_tail():
    x, _ = _torch_reference_example_inputs()
    ids = torch.tensor([[0, 2], [1, -1], [3, 99]])
    mapping = torch.tensor([1, -1, 0, -1], dtype=torch.int32)
    scale = torch.tensor([[10.0], [20.0], [30.0]])
    output = torch.full((6, 4), -17.0)
    y, scales, offsets, inverse, forward = torch_reference.moe_permute(
        x, scale, ids, 4, 2, mapping, output
    )
    assert y is output
    assert offsets.tolist() == [0, 1, 2]
    assert forward.tolist() == [1, 0, 6, 6, 6, 6]
    assert inverse.tolist() == [1, 0, 4, 2, 5, 3]
    assert scales.flatten().tolist() == [10, 10, 30, 30, 30, 30]
    torch.testing.assert_close(y[:2], x[[0, 0]], rtol=0, atol=0)
    assert (y[2:] == -17).all()
    out = torch.empty_like(x)
    torch_reference.moe_unpermute(out, y, torch.ones(3, 2), inverse, offsets)
    torch.testing.assert_close(out, torch.stack((2 * x[0], x[1] * 0, x[2] * 0)))


@pytest.mark.moe_permute
@pytest.mark.parametrize("local", [0, 1, 2, 5])
def test_reference_without_map_keeps_all_forward_indices(local):
    x, ids = _torch_reference_example_inputs()
    output = torch_reference.moe_permute(x, None, ids, 3, local)
    assert output[4].tolist() == [1, 2, 5, 0, 4, 3]
    assert output[2].tolist() == [0, 3, 5, 6, 6, 6][: local + 1]


@pytest.mark.moe_permute
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn])
def test_reference_preserves_payload_bytes(dtype):
    width = 16 // torch.empty((), dtype=dtype).element_size()
    raw = torch.arange(3 * 16, dtype=torch.uint8).reshape(3, 16)
    x = raw.view(dtype).reshape(3, width)
    ids = torch.tensor([[1], [0], [1]])
    y = torch_reference.moe_permute(x, None, ids, 2)[0]
    torch.testing.assert_close(y.view(torch.uint8), raw[[1, 0, 2]], rtol=0, atol=0)
    # Native CUDA indexing retains BOOL storage bytes rather than normalizing
    # nonzero values to 1. Use a hand-written expectation for the CPU oracle.
    scale = torch.tensor([[0, 2], [128, 255], [3, 4]], dtype=torch.uint8).view(
        torch.bool
    )
    result = torch_reference.moe_permute(x, scale, ids, 2)[1]
    torch.testing.assert_close(
        result.view(torch.uint8),
        torch.tensor([[128, 255], [0, 2], [3, 4]], dtype=torch.uint8),
        rtol=0,
        atol=0,
    )


@pytest.mark.moe_permute
@pytest.mark.parametrize("layout", ["activation", "output", "output_dtype", "map"])
def test_reference_native_raw_storage(layout):
    x = torch.arange(3 * 8, dtype=torch.float32).reshape(3, 8)[:, ::2]
    ids = torch.tensor([[1], [0], [1]])
    kwargs = {}
    if layout != "activation":
        x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    if layout in ("output", "output_dtype"):
        dtype = torch.float64 if layout == "output_dtype" else torch.float32
        backing = torch.full((3, 8), -17, dtype=dtype)
        out = backing[:, ::2]
        before = backing.view(torch.uint8).clone().flatten()
        kwargs["permuted_hidden_states"] = out
    if layout == "map":
        kwargs["expert_map"] = torch.tensor([1, 0, 0, 1], dtype=torch.int32)[::2]
    y = torch_reference.moe_permute(x, None, ids, 2, **kwargs)[0]
    order = [0, 2, 1] if layout == "map" else [1, 0, 2]
    expected = torch.arange(12, dtype=torch.float32).reshape(3, 4)[order]
    if layout in ("output", "output_dtype"):
        assert y is out
        after = backing.view(torch.uint8).flatten()
        torch.testing.assert_close(after[:48], expected.view(torch.uint8).flatten())
        torch.testing.assert_close(after[48:], before[48:])
    else:
        torch.testing.assert_close(y, expected, rtol=0, atol=0)


@pytest.mark.moe_permute
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128, torch.float8_e5m2])
def test_reference_scale_layout_and_payload(dtype):
    x, ids = _torch_reference_example_inputs()
    original = torch.empty(3, 2, 4, dtype=dtype)
    original.view(torch.uint8).random_(0, 256)
    scale = original.transpose(1, 2)
    result = torch_reference.moe_permute(x, scale, ids, 3)[1]
    assert result.shape == (6, 4, 2)
    assert result.stride() == (8, 1, 4)
    expected = scale.contiguous().view(torch.uint8)[[0, 1, 2, 0, 2, 1]]
    torch.testing.assert_close(result.contiguous().view(torch.uint8), expected)


@pytest.mark.moe_permute
def test_reference_empty_scratch_capacity_aliases_and_lock(monkeypatch):
    manager = torch_reference.workspace.WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(torch_reference.workspace, "_manager", manager)
    scratch = torch_reference.MoEPermuteScratch(3, 3, "cpu")
    with pytest.raises(AttributeError, match="token_expert_indices"):
        torch_reference.moe_permute(
            torch.empty(0, 4), None, torch.empty(0, 2), 3, scratch=scratch
        )
    scratch.reserve(9)
    for name in ("topk_ids_int32", "topk_ids_for_sort", "sorted_row_idx"):
        getattr(scratch, name).fill_(-99)
    x, ids = _torch_reference_example_inputs()
    result = torch_reference.moe_permute(x, None, ids, 3, scratch=scratch)
    assert result[2] is scratch.expert_first_token_offset
    assert result[3].data_ptr() == scratch.inv_permuted_idx.data_ptr()
    assert result[4].data_ptr() == scratch.permuted_idx.data_ptr()
    assert scratch.topk_ids_int32.tolist() == [1, 0, 0, 2, 1, 0, -99, -99, -99]
    assert (scratch.topk_ids_for_sort == -99).all()
    assert scratch.sorted_row_idx.tolist() == [1, 2, 5, 0, 4, 3, -99, -99, -99]
    pointer = result[3].data_ptr()
    manager.lock()
    torch_reference.moe_permute(x, None, ids, 3, scratch=scratch)
    assert scratch.inv_permuted_idx.data_ptr() == pointer
    with pytest.raises(AssertionError, match="growth is not allowed"):
        scratch.reserve(10)


@pytest.mark.moe_permute
def test_reference_input_constructor_routing_and_ep():
    data, weights = torch_reference.build_vllm_inputs(33, 16, 64, 6, 4)
    assert data["hidden_states"].shape == (33, 16)
    assert data["topk_ids"].shape == weights.shape == (33, 6)
    assert data["topk_ids"].dtype == torch.int32
    assert torch.all((data["topk_ids"] >= 0) & (data["topk_ids"] < 64))
    rank = (33 + 64 + 6) % 4
    assert data["n_local_expert"] == 16
    assert data["expert_map"][rank * 16 : (rank + 1) * 16].tolist() == list(range(16))
