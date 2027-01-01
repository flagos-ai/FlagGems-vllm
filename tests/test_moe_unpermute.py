# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Shared NVIDIA/MUSA/PPU/MetaX/Hygon/Ascend cases with native or CPU PyTorch oracles.

Device APIs and the reference provider vary; case names, parameter matrices,
assertions and the public Gems candidate are shared across platforms.
Hygon and MetaX compare the device candidate against CPU PyTorch indexing, weighted
FP32 reduction and output conversion, including native physical-storage cases.
Their composition fixtures use CPU PyTorch permutation to isolate unpermute.
Reference fixtures never supply a production unpermute implementation.
"""

import copy
import importlib.machinery
import importlib.metadata
import json
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

import flaggems_vllm as gems
from baseline import moe_unpermute as workload
from baseline.moe_permute import VLLM_TEST_SHAPES, build_vllm_inputs
from benchmark import test_moe_unpermute as bench
from benchmark.consts import BenchMode
from flaggems_vllm import moe_permute, moe_unpermute
from tests import conftest as cfg


# Test-only CPU PyTorch reference and platform adapters. These helpers never
# replace the public Gems candidate or serve as a performance baseline.
def _torch_reference_storage_bytes(tensor):
    """Expose bytes starting at data_ptr(), including noncontiguous padding."""
    storage = tensor.untyped_storage()
    start = tensor.storage_offset() * tensor.element_size()
    return torch.empty(0, device=tensor.device, dtype=torch.uint8).set_(
        storage, start, (storage.nbytes() - start,), (1,)
    )


def _torch_reference_cpu_view(tensor):
    raw = _torch_reference_storage_bytes(tensor).cpu().clone().view(tensor.dtype)
    result = raw.as_strided(tensor.shape, tensor.stride())
    if tensor.is_neg():
        result = result._neg_view()
    if tensor.is_conj():
        result = result.conj()
    return result


def _torch_reference_normalized_bytes(tensor):
    # Native dispatch materializes lazy view bits with a preserve-format copy.
    if tensor.is_neg() or tensor.is_conj():
        tensor = _torch_reference_cpu_view(tensor).clone(
            memory_format=torch.preserve_format
        )
    return _torch_reference_storage_bytes(tensor).cpu().clone()


def _torch_reference_output_cast(value, dtype):
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        maximum = torch.finfo(dtype).max
        return value.clamp(-maximum, maximum).to(dtype)
    if dtype == torch.uint8:
        # CUDA cvt.rzi.u32.f32 clamps to the u32 range before narrowing to u8.
        integer = (
            value.double()
            .nan_to_num(nan=0, posinf=4294967295, neginf=0)
            .trunc()
            .clamp(0, 4294967295)
            .to(torch.int64)
        )
        return (integer & 255).to(torch.uint8)
    return value.to(dtype)


def _torch_moe_unpermute_reference(
    out,
    permuted_hidden_states,
    topk_weights,
    inv_permuted_idx,
    expert_first_token_offset=None,
):
    """Independent gather/weighted reduction, writing physical output bytes.

    Sizes select N/H/K and the offsets index; strides and metadata dtypes do
    not select the raw reads. Only full 16-byte output vectors are written,
    retaining any untouched tail bytes used by the NVIDIA metadata cases.
    """
    n, h = out.size(0), out.size(1)
    k = topk_weights.size(1)
    size = out.element_size()
    width = h // (16 // size) * (16 // size)
    if n == 0 or width == 0:
        return
    yraw = _torch_reference_normalized_bytes(permuted_hidden_states)
    rows = yraw.numel() // (width * size)
    y = yraw[: rows * width * size].view(out.dtype).reshape(rows, width).float()
    weights = _torch_reference_normalized_bytes(topk_weights)[: n * k * 4].view(
        torch.float32
    )
    inverse = _torch_reference_normalized_bytes(inv_permuted_idx)[: n * k * 4].view(
        torch.int32
    )
    weights, inverse = weights.reshape(n, k), inverse.reshape(n, k).long()
    valid_rows = rows
    if expert_first_token_offset is not None:
        index = expert_first_token_offset.size(0) - 1
        valid_rows = (
            _torch_reference_normalized_bytes(expert_first_token_offset)
            .view(torch.int64)[index]
            .item()
        )
    result = torch.zeros(n, width, dtype=torch.float32)
    for route in range(k):
        indices = inverse[:, route]
        live = (indices >= 0) & (indices < valid_rows) & (indices < rows)
        # Do not evaluate remote weights/rows: NaN * 0 would corrupt output.
        selected = torch.nonzero(live, as_tuple=True)[0]
        result[selected] = (
            result[selected].double()
            + y[indices[selected]].double() * weights[selected, route, None].double()
        ).float()
    if out.is_neg() or out.is_conj():
        normalized = _torch_reference_cpu_view(out).clone(
            memory_format=torch.preserve_format
        )
        raw = _torch_reference_storage_bytes(normalized)
    else:
        raw = _torch_reference_normalized_bytes(out)
    raw = raw[: n * h * size].reshape(n, h * size)
    raw[:, : width * size] = _torch_reference_output_cast(result, out.dtype).view(
        torch.uint8
    )
    if out.is_neg() or out.is_conj():
        # Apply the inverse view transform on CPU. The device only copies plain
        # values back to the original strides, including holes in a sliced out.
        if out.is_neg():
            out = out._neg_view()
            normalized = normalized._neg_view().resolve_neg()
        if out.is_conj():
            out = out.conj()
            normalized = normalized.conj().resolve_conj()
        with torch.no_grad():
            out.copy_(normalized.to(out.device))
    else:
        _torch_reference_storage_bytes(out)[: n * h * size].copy_(raw.flatten())


def _torch_unpermute_reference(data):
    """Return a logical contiguous result for the shared mathematical tests."""
    out = torch.empty(data["out"].shape, dtype=data["out"].dtype)
    _torch_moe_unpermute_reference(**{**data, "out": out})
    return out.to(data["out"].device)


class _TorchReferenceNamespaceProxy(SimpleNamespace):
    """Override only backend APIs in a test-local namespace, never global torch."""

    def __init__(self, wrapped, **overrides):
        super().__init__(**overrides)
        self._wrapped = wrapped

    def __getattr__(self, name):
        return getattr(self._wrapped, name)


def _torch_reference_device_api(device_fn, is_nvidia):
    if is_nvidia:
        return device_fn
    if hasattr(device_fn, "MUSAGraph"):
        return _TorchReferenceNamespaceProxy(device_fn, CUDAGraph=device_fn.MUSAGraph)
    if hasattr(device_fn, "NPUGraph"):
        return _TorchReferenceNamespaceProxy(device_fn, CUDAGraph=device_fn.NPUGraph)
    if gems.vendor_name == "enflame" and hasattr(device_fn, "GCUGraph"):
        return _TorchReferenceNamespaceProxy(device_fn, CUDAGraph=device_fn.GCUGraph)
    return device_fn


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


def _torch_reference_install_input_fixtures(monkeypatch):
    """Install the local workspace, scratch and routing fixtures for one test."""
    monkeypatch.setattr(_torch_reference_workspace, "_manager", None)
    _torch_reference_install_workspace_context(monkeypatch)
    fused = sys.modules["vllm.model_executor.layers.fused_moe"]
    native = sys.modules["vllm.model_executor.layers.fused_moe.moe_permute_unpermute"]
    native.moe_permute = _torch_moe_permute_reference

    def fused_topk(hidden, gating, topk, renormalize):
        weights, indices = gating.cpu().float().softmax(-1).topk(topk, dim=-1)
        if renormalize:
            weights /= weights.sum(-1, keepdim=True)
        indices = indices.to(device=gating.device, dtype=torch.int32)
        return weights.to(gating.device), indices, torch.empty_like(indices)

    def fp8_quantize(hidden, scale, per_token):
        x = hidden.cpu().float()
        scale = x.abs().max().clamp(min=1e-12) / torch.finfo(torch.float8_e4m3fn).max
        return (x / scale).to(torch.float8_e4m3fn).to(hidden.device), scale.to(
            hidden.device
        )

    fused.fused_topk = fused_topk
    utils_name = "vllm.model_executor.layers.fused_moe.utils"
    utils = ModuleType(utils_name)
    utils._fp8_quantize = fp8_quantize
    monkeypatch.setitem(sys.modules, utils_name, utils)
    monkeypatch.setattr(fused, "utils", utils, raising=False)
    for name in ("vllm.utils", "vllm.utils.torch_utils"):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        parent, child = name.rsplit(".", 1)
        monkeypatch.setattr(sys.modules[parent], child, module, raising=False)
    sys.modules["vllm.utils.torch_utils"].set_random_seed = torch.manual_seed


_IS_NVIDIA = gems.vendor_name == "nvidia"
# The 0.31 unpermute kernel is compatible, but its scratch constructor is not.
_USE_NATIVE_FIXTURES = (
    _IS_NVIDIA and importlib.metadata.version("vllm").split("+")[0] != "0.31.0"
)
_TEST_DEVICE = gems.device
_device_fn = _torch_reference_device_api(gems.runtime.torch_device_fn, _IS_NVIDIA)
_NATIVE_BUILD_INPUTS = workload.build_inputs

pytestmark = pytest.mark.usefixtures("require_moe_unpermute_accelerator")


def _indexed_device():
    return torch.device(_TEST_DEVICE, _device_fn.current_device())


def _filled_activation(shape, value, dtype):
    if gems.vendor_name == "enflame" and dtype in (
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    ):
        # GCU fill_ has no FP8 kernel; materialize on CPU then copy.
        return torch.full(shape, value, dtype=dtype, device="cpu").to(_TEST_DEVICE)
    device = (
        "cpu"
        if gems.vendor_name == "ascend"
        and dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        else _TEST_DEVICE
    )
    return torch.full(shape, value, dtype=dtype, device=device).to(_TEST_DEVICE)


def _build_inputs(binding, dtype, device):
    if "mode" in binding:
        return (), workload.build_upstream_inputs(binding, device)
    # CPU fixtures avoid accelerator FP64 arithmetic and backend-specific RNGs.
    args, data = _NATIVE_BUILD_INPUTS(binding, dtype, "cpu")
    return args, {
        name: value.to(device) if isinstance(value, torch.Tensor) else value
        for name, value in data.items()
    }


@pytest.fixture(autouse=True)
def _platform_reference_adapters(monkeypatch):
    """Adapt fixtures only; never replace public Gems APIs or native kernels."""
    if _USE_NATIVE_FIXTURES:
        yield
        return
    if _IS_NVIDIA:
        # Keep the installed CUDA unpermute oracle while adapting input fixtures.
        from baseline import moe_permute as permute_workload

        assert workload.native() is not None, workload.NATIVE_UNAVAILABLE_REASON
        monkeypatch.setattr(
            permute_workload, "_uses_portable_inputs", lambda device: True
        )
    _torch_reference_install_input_fixtures(monkeypatch)
    if gems.vendor_name == "enflame":
        # Build upstream routing fixtures on CPU; GCU has no CUDA vLLM path.
        from baseline import moe_permute as permute_workload

        monkeypatch.setattr(
            permute_workload, "_uses_portable_inputs", lambda device: True
        )
        # Use the CPU permutation reference for fixtures; the unpermute
        # candidate stays live.
        monkeypatch.setattr(gems, "moe_permute", _torch_moe_permute_reference)
        monkeypatch.setattr(
            sys.modules[__name__], "moe_permute", _torch_moe_permute_reference
        )
        monkeypatch.setattr(
            gems,
            "MoEPermuteScratch",
            _TorchReferenceTypes.MoEPermuteScratch,
        )
    if gems.vendor_name in ("metax", "hygon"):
        # Use CPU permutation to build expert-output fixtures independently
        # of the accelerator permute kernel. The unpermute candidate stays live.
        monkeypatch.setattr(
            sys.modules[__name__], "moe_permute", _torch_moe_permute_reference
        )
    if not _IS_NVIDIA:
        monkeypatch.setattr(workload, "native", lambda: _torch_moe_unpermute_reference)
        monkeypatch.setattr(workload, "reference", _torch_unpermute_reference)
    monkeypatch.setattr(workload, "build_inputs", _build_inputs)
    portable_torch = _TorchReferenceNamespaceProxy(
        torch, cuda=_device_fn, accelerator=_device_fn, Event=_device_fn.Event
    )
    monkeypatch.setattr(workload, "torch", portable_torch)

    # Existing cases also check benchmark input/Graph/profiler protocols. Use
    # the actual device APIs in those tests without changing benchmark code.
    # The version below describes the fixture contract, not installed software.
    from benchmark import test_moe_unpermute as bench_module

    # The existing benchmark protocol cases exercise the NVIDIA contract.
    # MUSA equivalent-performance checks explicitly select their own branch.
    monkeypatch.setattr(bench_module, "vendor_name", "nvidia")
    if gems.vendor_name == "mthreads":
        # MUSA uses PrivateUse1; PPU exposes the CUDA device/profiler APIs.
        activity = _TorchReferenceNamespaceProxy(
            torch.profiler.ProfilerActivity,
            CUDA=torch.profiler.ProfilerActivity.PrivateUse1,
        )
        profiler = _TorchReferenceNamespaceProxy(
            torch.profiler, ProfilerActivity=activity
        )
        device_type = _TorchReferenceNamespaceProxy(
            torch.autograd.DeviceType, CUDA=torch.autograd.DeviceType.PrivateUse1
        )
        portable_torch.profiler = profiler
        portable_torch.autograd = _TorchReferenceNamespaceProxy(
            torch.autograd, DeviceType=device_type
        )
    monkeypatch.setattr(bench_module, "torch", portable_torch)
    installed_version = bench_module.version
    monkeypatch.setattr(
        bench_module,
        "version",
        lambda package: "0.32.0" if package == "vllm" else installed_version(package),
    )
    yield


def _check(data, native=True):
    expected = workload.reference(data)
    ref = torch.empty_like(data["out"])
    if native:
        op = workload.native()
        if op is None:
            pytest.fail(workload.NATIVE_UNAVAILABLE_REASON, pytrace=False)
        op(**{**data, "out": ref})
    assert moe_unpermute(**data) is None
    _assert_reference_close(data["out"], expected)
    if native:
        _assert_reference_close(data["out"], ref)


def _assert_reference_close(actual, expected):
    # 910B's FP32 reduction can differ by one rounding step at a final
    # FP16/BF16 midpoint. All other backends retain their exact comparison.
    tolerance = {
        torch.float16: (1e-3, 1e-6),
        torch.bfloat16: (1e-2, 1e-6),
        torch.float32: (1e-6, 2e-6),
    }
    rtol, atol = (
        tolerance.get(actual.dtype, (0, 0)) if gems.vendor_name == "ascend" else (0, 0)
    )
    if gems.vendor_name == "ascend":
        # torch-npu cannot cast FP8 tensors to FP32 on 910B. A CPU copy keeps
        # the original FP8 storage bits and leaves the candidate on the NPU.
        actual, expected = actual.cpu(), expected.cpu()
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=rtol, atol=atol, equal_nan=True
    )


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("dtype", workload.DTYPES)
@pytest.mark.parametrize(
    "shape",
    (
        workload.CASES[:3]
        if cfg.QUICK_MODE
        else [shape for shape in workload.CASES if shape != (5000, 7168, 8, 1)]
    ),
)
def test_native_and_reference(dtype, shape):
    _, data = workload.build_inputs(dict(shape=shape), dtype, _TEST_DEVICE)
    _check(data)


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("dtype", workload.DTYPES)
@pytest.mark.parametrize("topk", [1, 3] if cfg.QUICK_MODE else [1, 3, 6, 8])
@pytest.mark.parametrize("routes", ["all_local", "mixed", "all_remote"])
def test_permute_expert_unpermute(dtype, topk, routes):
    torch.manual_seed(17)
    input_device = "cpu" if gems.vendor_name == "ascend" else _TEST_DEVICE
    x = (
        torch.randint(0, 32, (33, 144), device=input_device, dtype=dtype)
        if dtype == torch.uint8
        else torch.randn(33, 144, device=input_device).to(dtype)
    ).to(_TEST_DEVICE)
    ids = torch.randint(16, (33, topk), device=_TEST_DEVICE)
    if routes == "all_local":
        ids %= 4
    elif routes == "all_remote":
        ids = ids % 12 + 4
    mapping = torch.full((16,), -1, device=_TEST_DEVICE, dtype=torch.int32)
    mapping[:4] = torch.arange(4, device=_TEST_DEVICE, dtype=torch.int32)
    y, _, offsets, inv, _ = moe_permute(x, None, ids, 16, 4, mapping)
    # A simple token-wise expert transformation; poison unread remote rows.
    valid = offsets[-1].item()
    if gems.vendor_name == "ascend" or (
        gems.vendor_name == "enflame"
        and dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    ):
        y_cpu = y.cpu()
        y_cpu[:valid] = (y_cpu[:valid].float() * 0.5 + 1).to(dtype)
        y_cpu[valid:] = 0 if dtype == torch.uint8 else float("nan")
        y.copy_(y_cpu.to(_TEST_DEVICE))
    else:
        y[:valid] = (y[:valid].float() * 0.5 + 1).to(dtype)
        y[valid:] = 0 if dtype == torch.uint8 else float("nan")
    weights = torch.rand(33, topk, device=_TEST_DEVICE)
    weights[ids >= 4] = float("nan")
    data = dict(
        out=torch.empty_like(x),
        permuted_hidden_states=y,
        topk_weights=weights,
        inv_permuted_idx=inv,
        expert_first_token_offset=offsets,
    )
    _check(data)
    expected_x = x.cpu() if gems.vendor_name == "ascend" else x
    expected_ids = ids.cpu() if gems.vendor_name == "ascend" else ids
    expected_weights = weights.cpu() if gems.vendor_name == "ascend" else weights
    expected = (
        (
            (expected_x.float() * 0.5 + 1).to(dtype).float()[:, None, :]
            * torch.where(expected_ids < 4, expected_weights, 0)[:, :, None]
        )
        .sum(1)
        .to(dtype)
    )
    actual = data["out"].cpu() if gems.vendor_name == "ascend" else data["out"]
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        rtol=1e-5 if dtype == torch.float32 else 0.02,
        atol=1e-6 if dtype == torch.float32 else 0.1,
    )


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("shape", [(0, 16, 2, 1), (3, 0, 2, 1), (3, 16, 0, 1)])
def test_empty(shape):
    _, data = workload.build_inputs(dict(shape=shape), torch.float32, _TEST_DEVICE)
    _check(data, native=False)


@pytest.mark.moe_unpermute
def test_graph_replay():
    _, data = workload.build_inputs(
        dict(shape=(33, 144, 3, 4)), torch.bfloat16, _TEST_DEVICE
    )
    moe_unpermute(**data)
    graph = _device_fn.CUDAGraph()
    with _device_fn.graph(graph):
        moe_unpermute(**data)
    for _ in range(3):
        data["topk_weights"].uniform_()
        data["permuted_hidden_states"].normal_()
        # Change the valid-row limit too: the kernel must read it on device.
        data["expert_first_token_offset"][-1] //= 2
        graph.replay()
        torch.testing.assert_close(
            data["out"], workload.reference(data), rtol=0, atol=0, equal_nan=True
        )


@pytest.mark.moe_unpermute
@pytest.mark.parametrize(
    "kind",
    [
        "dtype",
        "mismatch",
        "weight_storage",
        "inverse_storage",
        "alignment",
        "offset_storage",
    ],
)
def test_rejected_inputs(kind):
    _, data = workload.build_inputs(
        dict(shape=(7, 16, 1, 1)), torch.float32, _TEST_DEVICE
    )
    error = NotImplementedError
    if kind == "dtype":
        # torch-npu silently turns FP64 allocations into FP32 on 910B.
        unsupported = torch.int64 if gems.vendor_name == "ascend" else torch.float64
        data["out"] = data["out"].to(unsupported)
        data["permuted_hidden_states"] = data["permuted_hidden_states"].to(unsupported)
        error = RuntimeError
    elif kind == "mismatch":
        data["out"] = data["out"].half()
        error = RuntimeError
    elif kind == "weight_storage":
        data["topk_weights"] = data["topk_weights"].half()
    elif kind == "inverse_storage":
        data["inv_permuted_idx"] = torch.empty(
            1, device=_TEST_DEVICE, dtype=torch.int32
        )
    elif kind == "alignment":
        data["permuted_hidden_states"] = torch.empty(7, 15, device=_TEST_DEVICE)
        error = AssertionError
    elif kind == "offset_storage":
        data["expert_first_token_offset"] = torch.empty(
            1, device=_TEST_DEVICE, dtype=torch.int32
        )
    with pytest.raises(error):
        moe_unpermute(**data)


@pytest.mark.moe_unpermute
def test_special_values_and_matrix_inverse():
    _, data = workload.build_inputs(
        dict(shape=(7, 16, 3, 1)), torch.float32, _TEST_DEVICE
    )
    data["inv_permuted_idx"] = data["inv_permuted_idx"].view(7, 3)
    data["permuted_hidden_states"][0, :4] = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), -0.0], device=_TEST_DEVICE
    )
    data["topk_weights"][0] = 0
    _check(data)


@pytest.mark.moe_unpermute
def test_no_compute_fallback(monkeypatch):
    _, data = workload.build_inputs(
        dict(shape=(7, 16, 3, 4)), torch.float32, _TEST_DEVICE
    )
    expected = workload.reference(data)
    moe_unpermute(**data)

    def forbidden(*args, **kwargs):
        pytest.fail("native/torch compute fallback invoked")

    with monkeypatch.context() as patch:
        patch.setattr(torch.ops._moe_C, "moe_unpermute", forbidden, raising=False)
        if not _IS_NVIDIA:
            patch.setattr(workload, "native", forbidden)
            patch.setattr(
                sys.modules[__name__], "_torch_moe_unpermute_reference", forbidden
            )
        for name in ("gather", "sum", "index_select"):
            patch.setattr(torch, name, forbidden)
        moe_unpermute(**data)
    _assert_reference_close(data["out"], expected)


def _compare_native_storage(data):
    """Compare physical output, not logical strides, exactly as CUDA accesses it."""
    out = data["out"]
    n, h = out.shape[:2]
    raw = out.as_strided((n * h,), (1,))
    ref = raw.detach().clone().reshape(n, h)
    op = workload.native()
    if op is None:
        pytest.fail(workload.NATIVE_UNAVAILABLE_REASON, pytrace=False)
    op(**{**data, "out": ref})
    assert moe_unpermute(**data) is None
    _assert_reference_close(raw, ref.flatten())
    if out.dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.uint8):
        if gems.vendor_name == "ascend":
            raw, ref = raw.cpu(), ref.cpu()
        torch.testing.assert_close(
            raw.view(torch.uint8), ref.flatten().view(torch.uint8), rtol=0, atol=0
        )


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("dtype", workload.DTYPES)
def test_output_conversion_extremes(dtype):
    weights = torch.tensor(
        [
            -float("inf"),
            -1e20,
            -65537,
            -257,
            -1,
            -0.5,
            -0.0,
            0.0,
            0.5,
            1.5,
            127.5,
            255.9,
            256,
            257,
            448,
            464,
            480,
            57344,
            61440,
            65536,
            65537,
            1e20,
            float("inf"),
            float("nan"),
        ],
        device=_TEST_DEVICE,
    )
    n = weights.numel()
    _compare_native_storage(
        dict(
            out=torch.empty(n, 16, device=_TEST_DEVICE, dtype=dtype),
            permuted_hidden_states=_filled_activation((n, 16), 1, dtype),
            topk_weights=weights[:, None],
            inv_permuted_idx=torch.arange(n, device=_TEST_DEVICE, dtype=torch.int32),
        )
    )


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("dtype", workload.DTYPES)
@pytest.mark.parametrize("layout", ["transpose", "slice", "broadcast", "offset"])
def test_physical_layouts(dtype, layout):
    _, data = workload.build_inputs(dict(shape=(7, 32, 3, 4)), dtype, _TEST_DEVICE)
    # Views describe sufficient physical backing storage. Native ignores strides.
    for key in ("out", "permuted_hidden_states", "topk_weights"):
        tensor = data[key]
        if layout == "transpose":
            data[key] = tensor.t().contiguous().t()
        elif layout == "slice":
            base = torch.empty(
                tensor.shape[0],
                tensor.shape[1] * 2,
                device=_TEST_DEVICE,
                dtype=tensor.dtype,
            )
            if gems.vendor_name == "ascend" and dtype in (
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            ):
                repeated = tensor.cpu().repeat_interleave(2, dim=1).to(_TEST_DEVICE)
            else:
                repeated = tensor.repeat_interleave(2, dim=1)
            base.copy_(repeated)
            data[key] = base[:, ::2]
        elif layout == "broadcast":
            # Retain full backing allocation while exposing zero logical stride.
            data[key] = tensor.as_strided(tensor.shape, (0, 1))
        else:
            base = torch.empty(
                tensor.numel() + 16, device=_TEST_DEVICE, dtype=tensor.dtype
            )
            base[16:] = tensor.flatten()
            data[key] = base[16:].view(tensor.shape)
    # Reinterpret differently shaped/typed views of exactly the same bytes.
    data["inv_permuted_idx"] = data["inv_permuted_idx"].view(torch.uint8).reshape(3, -1)
    data["expert_first_token_offset"] = data["expert_first_token_offset"].view(
        torch.int32
    )
    # Offset index comes from size(0), so preserve its native count after reinterpret.
    data["expert_first_token_offset"] = data["expert_first_token_offset"][:5]
    _compare_native_storage(data)


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("dtype", workload.DTYPES)
@pytest.mark.parametrize(
    "mode", ["compact_ep", "disjoint", "inplace", "grad", "metadata"]
)
def test_relaxed_restrictions(dtype, mode):
    _, data = workload.build_inputs(dict(shape=(7, 32, 1, 1)), dtype, _TEST_DEVICE)
    if mode == "compact_ep":
        data["permuted_hidden_states"] = data["permuted_hidden_states"][:2].clone()
        data["expert_first_token_offset"] = torch.tensor(
            [0, 2], device=_TEST_DEVICE, dtype=torch.int64
        )
    elif mode == "disjoint":
        storage = torch.empty(
            14 if gems.vendor_name == "ascend" else 8,
            32,
            device=_TEST_DEVICE,
            dtype=dtype,
        )
        storage[:7] = data["permuted_hidden_states"]
        data["permuted_hidden_states"] = storage[:7]
        # Enough output backing storage, physically disjoint from expert input.
        if gems.vendor_name != "ascend":
            storage = torch.cat(
                (storage, torch.empty(6, 32, device=_TEST_DEVICE, dtype=dtype))
            )
        data["permuted_hidden_states"] = storage[:7]
        data["out"] = storage[7:14]
    elif mode == "inplace":
        data["inv_permuted_idx"] = torch.arange(
            7, device=_TEST_DEVICE, dtype=torch.int32
        )
        data["out"] = data["permuted_hidden_states"]
    elif mode == "grad":
        data["topk_weights"].requires_grad_()
        if dtype != torch.uint8:
            data["out"].requires_grad_()
            data["permuted_hidden_states"].requires_grad_()
    else:
        # Only sizes selected by the native wrapper/launcher matter.
        data["out"] = data["out"].view(7, 32, 1)
        data["permuted_hidden_states"] = data["permuted_hidden_states"].flatten()
        data["topk_weights"] = data["topk_weights"].view(torch.int32)
        data["inv_permuted_idx"] = data["inv_permuted_idx"].view(1, 7, 1)
    _compare_native_storage(data)


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_all_fp8_bit_patterns(dtype):
    source_device = "cpu" if gems.vendor_name == "ascend" else _TEST_DEVICE
    x = (
        torch.arange(256, device=source_device, dtype=torch.int16)
        .to(torch.uint8)
        .view(dtype)
        .reshape(16, 16)
    ).to(_TEST_DEVICE)
    _compare_native_storage(
        dict(
            out=torch.empty_like(x),
            permuted_hidden_states=x,
            topk_weights=torch.ones(16, 1, device=_TEST_DEVICE),
            inv_permuted_idx=torch.arange(16, device=_TEST_DEVICE, dtype=torch.int32),
        )
    )


def _upstream_routing_cases():
    quick_shapes = {(1, 2048, 16, 2, 1), (33, 7168, 64, 6, 4), (1024, 2048, 256, 8, 16)}
    for shape in VLLM_TEST_SHAPES:
        tokens, hidden, experts, topk, ep = shape
        if cfg.QUICK_MODE and shape not in quick_shapes:
            continue
        # Bound expert-output and CPU reference buffers for long prefills.
        if tokens == 1024 and hidden == 7168 and topk > 2:
            continue
        if tokens == 5000 and shape != (5000, 2048, 64, 2, 4):
            continue
        # Scratch belongs to permute. Compare both paths on the cheapest batch.
        for scratch in (False, True) if tokens == 1 else (False,):
            mode = "scratch" if scratch else "allocate"
            yield pytest.param(
                shape,
                scratch,
                id=f"t{tokens}-h{hidden}-e{experts}-k{topk}-ep{ep}-{mode}",
            )


# optest looks for op_timeout and the operator marker on the same function.
@pytest.mark.op_timeout(12600)
@pytest.mark.moe_unpermute
@pytest.mark.parametrize("shape,use_scratch", _upstream_routing_cases())
def test_upstream_full_matrix(shape, use_scratch):
    from flaggems_vllm import MoEPermuteScratch

    tokens, hidden, experts, topk, ep = shape
    data, weights = build_vllm_inputs(
        tokens, hidden, experts, topk, ep, device=_TEST_DEVICE
    )
    if use_scratch:
        data["scratch"] = MoEPermuteScratch(
            experts, data["n_local_expert"], data["hidden_states"].device
        )
    y, _, offsets, inverse, _ = moe_permute(**data)
    expert_output = (y.float() * 0.5 + torch.randn(y.shape, device=_TEST_DEVICE)).to(
        y.dtype
    )
    _compare_native_storage(
        dict(
            out=torch.empty_like(data["hidden_states"]),
            permuted_hidden_states=expert_output,
            topk_weights=weights,
            inv_permuted_idx=inverse,
            expert_first_token_offset=offsets,
        )
    )


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("dtype", workload.DTYPES)
def test_empty_physical_ep_buffer(dtype):
    _compare_native_storage(
        dict(
            out=torch.empty(7, 32, device=_TEST_DEVICE, dtype=dtype),
            permuted_hidden_states=torch.empty(0, 32, device=_TEST_DEVICE, dtype=dtype),
            topk_weights=torch.full((7, 3), float("nan"), device=_TEST_DEVICE),
            inv_permuted_idx=torch.zeros(21, device=_TEST_DEVICE, dtype=torch.int32),
            expert_first_token_offset=torch.zeros(
                2, device=_TEST_DEVICE, dtype=torch.int64
            ),
        )
    )


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("dtype", workload.DTYPES)
@pytest.mark.parametrize("hidden", [4, 12, 20, 36])
def test_native_output_width_metadata(dtype, hidden):
    # Native alignment checks the input's last dimension, then vectorizes using
    # the output width. One output row keeps every vector address aligned.
    _compare_native_storage(
        dict(
            out=_filled_activation((1, hidden), 123, dtype),
            permuted_hidden_states=_filled_activation((8, 16), 1, dtype),
            topk_weights=torch.ones(1, 2, device=_TEST_DEVICE),
            inv_permuted_idx=torch.arange(2, device=_TEST_DEVICE, dtype=torch.int32),
        )
    )


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("read", ["weights", "inverse", "offsets"])
def test_overlapping_metadata_snapshot(read):
    _, data = workload.build_inputs(
        dict(shape=(7, 32, 3, 4)), torch.float32, _TEST_DEVICE
    )
    flat = data["out"].flatten()
    if read == "weights":
        flat[:21] = data["topk_weights"].flatten()
        data["topk_weights"] = flat[:21].view(7, 3)
    elif read == "inverse":
        inverse = flat.view(torch.int32)[:21]
        inverse.copy_(data["inv_permuted_idx"])
        data["inv_permuted_idx"] = inverse
    else:
        offsets = flat.view(torch.int64)[:5]
        offsets.copy_(data["expert_first_token_offset"])
        data["expert_first_token_offset"] = offsets
    _compare_native_storage(data)


@pytest.mark.moe_unpermute
def test_overlapping_negative_view_is_physical():
    _, data = workload.build_inputs(
        dict(shape=(7, 32, 1, 1)), torch.float32, _TEST_DEVICE
    )
    data["inv_permuted_idx"] = torch.arange(7, device=_TEST_DEVICE, dtype=torch.int32)
    data["out"] = data["permuted_hidden_states"]
    data["permuted_hidden_states"] = data["out"]._neg_view()
    _compare_native_storage(data)


@pytest.mark.moe_unpermute
@pytest.mark.parametrize(
    "kind", ["negative_slice", "negative_transpose", "conjugate_weights"]
)
def test_native_view_bit_dispatch(kind):
    _, data = workload.build_inputs(
        dict(shape=(7, 32, 3, 1)), torch.float32, _TEST_DEVICE
    )
    if kind == "negative_slice":
        base = torch.randn(21, 64, device=_TEST_DEVICE)
        data["permuted_hidden_states"] = base[:, ::2]._neg_view()
    elif kind == "negative_transpose":
        data["permuted_hidden_states"] = (
            data["permuted_hidden_states"].t().contiguous().t()._neg_view()
        )
    else:
        weights = data["topk_weights"]
        data["topk_weights"] = torch.complex(weights, torch.ones_like(weights)).conj()
    _compare_native_storage(data)


@pytest.mark.moe_unpermute
def test_native_negative_output_dispatch():
    _, data = workload.build_inputs(
        dict(shape=(7, 32, 3, 1)), torch.float32, _TEST_DEVICE
    )
    native_base = torch.ones_like(data["out"])
    gems_base = torch.ones_like(data["out"])
    try:
        workload.native()(**{**data, "out": native_base._neg_view()})
    except RuntimeError as error:
        # PyTorch 2.13's mutable negative fallback for this void-returning
        # custom op can fail after dispatch. This is outside native's successful
        # domain; our copy-back extension still follows the mathematical result.
        if "Expected Tensor but got None" not in str(error):
            raise
        native_base.copy_(-workload.reference(data))
    moe_unpermute(**{**data, "out": gems_base._neg_view()})
    _assert_reference_close(gems_base, native_base)


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("kind", ["slice", "transpose", "output"])
def test_negative_view_after_cache_warmup(kind, monkeypatch):
    n, h, k = 7, 32, 3
    rows = n * k
    # Only the first route contributes. Its physical row is known without
    # relying on the reference adapter or on negative-view device copies.
    values = torch.arange(1, rows * h * 2 + 1, dtype=torch.float32).view(rows, 2 * h)
    if kind == "slice":
        y = values.to(_TEST_DEVICE)[:, ::2]
        physical = values[:, ::2]
    else:
        physical = values[:, :h].contiguous()
        y = physical.to(_TEST_DEVICE)
        if kind == "transpose":
            y = y.view(h, rows).t()

    weights = torch.zeros(n, k, dtype=torch.float32)
    weights[:, 0] = 1
    inv = torch.arange(rows, dtype=torch.int32, device=_TEST_DEVICE)
    out = torch.empty(n, h, dtype=torch.float32, device=_TEST_DEVICE)
    weights = weights.to(_TEST_DEVICE)
    moe_unpermute(out, y, weights, inv)

    if gems.vendor_name == "metax":
        # The MetaX raw-pointer shortcut must never see unresolved views,
        # even when a previously cached metadata check accepts the shape.
        backend = sys.modules[moe_unpermute.__module__]

        def reject_raw_launch(*args):
            pytest.fail("negative view reached the MetaX raw-pointer cache")

        monkeypatch.setattr(backend, "_try_guarded_launch", reject_raw_launch)

    if kind == "output":
        moe_unpermute(out._neg_view(), y, weights, inv)
    else:
        moe_unpermute(out, y._neg_view(), weights, inv)
    torch.testing.assert_close(out.cpu(), -physical[::k], rtol=0, atol=0)


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("profile", workload.UPSTREAM_MODES)
@pytest.mark.parametrize("custom_model", [False, True])
def test_upstream_benchmark_model_sweep(profile, custom_model, tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from baseline.moe_permute import VLLM_BATCH_SIZES
    from benchmark import test_moe_unpermute as bench_module
    from benchmark.consts import BenchLevel, BenchMode

    monkeypatch.delenv("FLAGGEMS_MOE_MODEL_CONFIG", raising=False)
    path = None
    if custom_model:
        path = tmp_path / "config.json"
        path.write_text(
            json.dumps(
                dict(
                    architectures=["Qwen3MoeForCausalLM"],
                    hidden_size=128,
                    num_experts=16,
                    num_experts_per_tok=4,
                    torch_dtype="float16",
                )
            )
        )
    bindings = workload.upstream_bindings(profile, path)
    expected_batches = VLLM_BATCH_SIZES if custom_model else [1536, 2048, 3072, 4096]
    assert [b["shape"][0] for b in bindings] == expected_batches
    expected = (128, 4, 16, "float16") if custom_model else (4096, 2, 8, "bfloat16")
    keys = []
    for binding in bindings:
        _, h, k, ep = binding["shape"]
        assert (h, k, binding["experts"], binding["dtype"]) == expected
        assert ep == 1 and binding["mode"] == profile
        config = workload.upstream_config(binding)
        assert config["timing"]["timed_replays"] == 100
        assert config["fp8_input"] == (profile == "fp8_w8a8")
        keys.append(config["baseline_key"])
    assert len(set(keys)) == len(expected_batches)
    monkeypatch.setattr(
        bench_module,
        "Config",
        SimpleNamespace(
            bench_level=BenchLevel.COMPREHENSIVE,
            mode=BenchMode.CUDAGRAPH,
        ),
    )
    benchmark = bench_module.VLLM032MoEUnpermuteBenchmark(profile, path)
    benchmark.set_shapes()
    benchmark.set_dtypes(None)
    assert benchmark.shapes == bindings
    assert benchmark.to_bench_dtypes == [getattr(torch, expected[-1])]
    bench_module.Config.mode = BenchMode.KERNEL
    benchmark.set_shapes()
    assert benchmark.shapes == bindings
    benchmark.current_binding = bindings[0]
    record = benchmark.record_shapes(out=SimpleNamespace(dtype=benchmark.suite_dtype))
    assert record == bench_module.kernel_config(bindings[0], benchmark.suite_dtype)
    bench_module.Config.mode = BenchMode.WRAPPER
    with pytest.raises(ValueError, match="kernel or cudagraph"):
        benchmark.set_shapes()
    bench_module.Config.mode = BenchMode.CUDAGRAPH
    bench_module.Config.bench_level = BenchLevel.CORE
    with pytest.raises(ValueError, match="level comprehensive"):
        benchmark.set_shapes()


@pytest.mark.moe_unpermute
def test_upstream_fixed_event_timing_protocol(monkeypatch):
    from contextlib import nullcontext

    from benchmark import test_moe_unpermute as bench_module

    calls, resets = [], []
    saved = object()
    out = SimpleNamespace(
        device=_indexed_device(),
        clone=lambda: saved,
        copy_=lambda value: resets.append(value),
    )

    def op(**data):
        assert data["out"] is out
        calls.append(data["permuted_hidden_states"])

    def sample(fn, device_fn, reset):
        assert device_fn is bench_module.device_fn
        for _ in range(10 + 50):
            reset()
            fn()
        reset()
        # Make the mean differ from the median, guarding the new protocol.
        return [1.0] * 49 + [101.0]

    monkeypatch.setattr(bench_module.device_fn, "device", lambda device: nullcontext())
    monkeypatch.setattr(bench_module, "event_samples", sample)
    latency = bench_module.vllm032_latency(
        op, dict(out=out, permuted_hidden_states="fixture")
    )
    assert latency == pytest.approx(3.0)
    assert calls == ["fixture"] * 60
    assert resets == [saved] * 61


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("profile", workload.UPSTREAM_MODES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_upstream_native_input_preparation(profile, dtype, monkeypatch):
    import vllm.model_executor.layers.fused_moe as fused_module
    import vllm.model_executor.layers.fused_moe.moe_permute_unpermute as native_module
    import vllm.model_executor.layers.fused_moe.utils as utils_module

    calls = dict(topk=[], permute=[], quant=0)
    original_topk = fused_module.fused_topk
    original_permute = native_module.moe_permute
    original_quant = utils_module._fp8_quantize

    def topk(*args, **kwargs):
        calls["topk"].append((args, kwargs))
        return original_topk(*args, **kwargs)

    def permute(*args, **kwargs):
        calls["permute"].append((args, kwargs))
        return original_permute(*args, **kwargs)

    def quant(*args, **kwargs):
        calls["quant"] += 1
        return original_quant(*args, **kwargs)

    monkeypatch.setattr(fused_module, "fused_topk", topk)
    monkeypatch.setattr(native_module, "moe_permute", permute)
    monkeypatch.setattr(utils_module, "_fp8_quantize", quant)
    binding = dict(
        shape=(33, 128, 2, 1),
        experts=8,
        model="test",
        dtype=str(dtype).split(".")[-1],
        mode=profile,
    )
    data = workload.build_upstream_inputs(binding, _indexed_device())
    assert len(calls["topk"]) == len(calls["permute"]) == 1
    assert calls["quant"] == int(profile == "fp8_w8a8")
    args, _ = calls["topk"][0]
    assert args[1].dtype == torch.float32 and args[3] is False
    assert args[0].dtype == (torch.float8_e4m3fn if profile == "fp8_w8a8" else dtype)
    _, kwargs = calls["permute"][0]
    assert isinstance(kwargs["scratch"], native_module.MoEPermuteScratch)
    assert kwargs["expert_map"] is None and kwargs["a1q_scale"] is None
    assert data["permuted_hidden_states"].dtype == data["out"].dtype == dtype
    assert data["expert_first_token_offset"][-1].item() == 33 * 2
    _compare_native_storage(data)


@pytest.mark.moe_unpermute
def test_upstream_int8_profile_matches_native_noop():
    binding = dict(shape=(7, 128, 2, 1), experts=8, model="test", dtype="bfloat16")
    auto = workload.build_upstream_inputs(
        {**binding, "mode": "auto"}, _indexed_device()
    )
    int8 = workload.build_upstream_inputs(
        {**binding, "mode": "int8_w8a16"}, _indexed_device()
    )
    for name in auto:
        if name != "out":  # Output templates are intentionally uninitialized.
            torch.testing.assert_close(auto[name], int8[name], rtol=0, atol=0)


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("custom_model", [False, True])
def test_acceptance_grid_contract_and_matching(custom_model, tmp_path, monkeypatch):
    import json
    from collections import Counter
    from types import SimpleNamespace

    import yaml

    from benchmark import test_moe_unpermute as bench_module
    from benchmark.consts import BenchMode, lookup_base_record_ex
    from tools.collect_baseline_nvidia import _binding_dtypes, _discover_ops

    monkeypatch.delenv("FLAGGEMS_MOE_MODEL_CONFIG", raising=False)
    path = None
    if custom_model:
        path = tmp_path / "config.json"
        path.write_text(
            json.dumps(
                dict(
                    architectures=["Qwen3MoeForCausalLM"],
                    hidden_size=128,
                    num_experts=16,
                    num_experts_per_tok=4,
                    torch_dtype="float16",
                )
            )
        )
        monkeypatch.setenv("FLAGGEMS_MOE_MODEL_CONFIG", str(path))
    bindings = workload.grid(path)
    assert len(bindings) == 3 + (54 if custom_model else 12)
    assert bindings == workload.grid()  # CLI/environment and direct use agree.
    shapes_path = "benchmark/core_shapes.yaml"
    if gems.vendor_name == "enflame":
        # run_tests.py invokes pytest from tests/; resolve the repo-root file.
        shapes_path = str(
            Path(__file__).resolve().parents[1] / "benchmark/core_shapes.yaml"
        )
    with open(shapes_path) as stream:
        shapes = yaml.safe_load(stream)["moe_unpermute"]["shapes"]
    assert [list(b["shape"]) for b in bindings if "mode" not in b] == shapes
    expected_rows = Counter()
    records = {}
    for binding in bindings:
        key = workload.key_shape(binding)
        assert key not in records
        records[key] = {}
        for dtype in _binding_dtypes(workload, binding):
            cfg = workload.config(binding, dtype)
            assert cfg["baseline_key"] == key
            assert cfg["timing"]["cuda_graph"] is False
            assert cfg["timing"]["protocol"] == workload.NO_GRAPH_PROTOCOL
            assert set(cfg["inputs"]) == {
                "out",
                "permuted_hidden_states",
                "topk_weights",
                "inv_permuted_idx",
                "expert_first_token_offset",
            }
            assert cfg["outputs"]["out"] == cfg["inputs"]["out"]
            records[key][str(dtype)] = dict(latency_ms=1, config=cfg)
            expected_rows[binding.get("mode", "core")] += 1
    assert expected_rows == (
        dict(core=6, auto=18, fp8_w8a8=18, int8_w8a16=18)
        if custom_model
        else dict(core=6, auto=4, fp8_w8a8=4, int8_w8a16=4)
    )
    data = {"moe_unpermute": dict(shapes=records)}
    monkeypatch.setattr(bench_module, "Config", SimpleNamespace(mode=BenchMode.KERNEL))
    core = bench_module.MoEUnpermuteBenchmark()
    for binding in bindings:
        for dtype in workload.dtypes_for(binding):
            if "mode" in binding:
                bench = bench_module.VLLM032MoEUnpermuteBenchmark(binding["mode"], path)
            else:
                bench = core
            bench.current_binding = binding
            cfg = bench.record_shapes(out=SimpleNamespace(dtype=dtype))
            actual, reason = lookup_base_record_ex(data, "moe_unpermute", dtype, cfg)
            assert actual is None and reason is not None
            assert cfg == bench_module.kernel_config(binding, dtype)
            # Historical Event intervals must not match pure-kernel timings.
            # Graph timings cannot silently match non-Graph acceptance data.
            bench_module.Config.mode = BenchMode.CUDAGRAPH
            graph_cfg = bench.record_shapes(out=SimpleNamespace(dtype=dtype))
            assert (
                lookup_base_record_ex(data, "moe_unpermute", dtype, graph_cfg)[0]
                is None
            )
            bench_module.Config.mode = BenchMode.KERNEL

    # The MUSA branch consumes the original H100 Event latency, without
    # importing native vLLM or modifying the historical baseline.
    from copy import deepcopy

    binding = dict(shape=(7, 32, 3, 4))
    dtype = torch.float16
    _, inputs = workload.build_portable_inputs(binding, dtype, _TEST_DEVICE)
    key = workload.key_shape(binding)
    record = dict(
        latency_ms=99.0,  # Deliberately different from NCU to verify the reference.
        ncu_kernel_latency_ms=1.0,
        ncu_time_us=1000.0,
        num_kernels=1,
        per_kernel=[dict(ncu_time_us=1000.0)],
        bottle_neck_unit="mem",
        timing_protocol=workload.NO_GRAPH_PROTOCOL,
        config=workload.config(binding, dtype),
    )
    baseline = {
        "moe_unpermute": dict(
            shapes={key: {str(dtype): record}},
            collection_environment=dict(hardware=dict(gpu=dict(name="NVIDIA H100"))),
        ),
        "_scaling_factors": dict(
            reference_chip="H100",
            chips=[
                dict(
                    vendor="mthreads",
                    chip="MTT-S5000",
                    measured=dict(bandwidth_gbps=0.5),
                )
            ],
        ),
    }

    def details():
        return {**workload.config(binding, dtype), "gpu": "MTT-S5000"}

    with monkeypatch.context() as patch:
        state = SimpleNamespace(
            base_data=baseline,
            mode=BenchMode.KERNEL,
            warm_up=5,
            repetition=25,
            query=False,
        )
        patch.setattr(bench_module, "Config", state)
        patch.setattr(bench_module, "vendor_name", "mthreads")
        comparison = details()
        assert bench_module._equivalent_baseline(
            binding, dtype, inputs, comparison
        ) == (
            99.0,
            0.5,
        )
        assert comparison["h100_latency_field"] == "latency_ms"
        assert comparison["h100_event_latency_ms"] == 99.0
        assert comparison["h100_ncu_kernel_latency_ms"] == 1.0
        assert comparison["comparison_timing_compatible"] is True
        # optest combines per-operator H100 timings with a common H800 table.
        mixed = deepcopy(baseline)
        state.base_data = mixed
        factors = mixed["_scaling_factors"]
        factors["reference_chip"] = "H800"
        factors["chips"].append(
            dict(vendor="nvidia", chip="H100", measured=dict(bandwidth_gbps=0.8))
        )
        comparison = details()
        assert bench_module._equivalent_baseline(
            binding, dtype, inputs, comparison
        ) == (99.0, 0.5 / 0.8)
        assert comparison["reference_chip"] == "H100"
        assert comparison["scaling_reference_chip"] == "H800"
        benchmark = bench_module.MoEUnpermuteBenchmark()
        benchmark.current_details = comparison
        assert benchmark.get_baseline_scaling_factor(record, dtype) == 0.5 / 0.8

        mixed["moe_unpermute"]["collection_environment"]["hardware"]["gpu"][
            "name"
        ] = "NVIDIA H800"
        comparison = details()
        assert bench_module._equivalent_baseline(
            binding, dtype, inputs, comparison
        ) == (99.0, 0.5)
        assert comparison["reference_chip"] == "H800"
        assert comparison["baseline_latency_ms"] == 99.0
        assert "h100_latency_ms" not in comparison
        event_only = deepcopy(baseline)
        event_record = event_only["moe_unpermute"]["shapes"][key][str(dtype)]
        for field in (
            "ncu_kernel_latency_ms",
            "ncu_time_us",
            "num_kernels",
            "per_kernel",
        ):
            event_record.pop(field)
        state.base_data = event_only
        assert bench_module._equivalent_baseline(binding, dtype, inputs, details()) == (
            99.0,
            0.5,
        )
        for fault in (
            "missing",
            "dtype",
            "missing_latency",
            "latency",
            "nan_latency",
            "infinite_latency",
            "status",
            "error",
            "graph",
            "protocol",
            "config",
            "reference",
            "collection",
            "chip",
            "factor",
            "nan_factor",
        ):
            bad = deepcopy(baseline)
            bad_record = bad["moe_unpermute"]["shapes"][key][str(dtype)]
            if fault == "missing":
                bad["moe_unpermute"]["shapes"].clear()
            elif fault == "dtype":
                bad["moe_unpermute"]["shapes"][key].clear()
            elif fault == "missing_latency":
                bad_record.pop("latency_ms")
            elif fault in ("latency", "nan_latency", "infinite_latency"):
                bad_record["latency_ms"] = {
                    "latency": 0,
                    "nan_latency": float("nan"),
                    "infinite_latency": float("inf"),
                }[fault]
            elif fault == "status":
                bad_record["status"] = "unsupported"
            elif fault == "error":
                bad_record["error_msg"] = "native collection failed"
            elif fault == "graph":
                bad_record["graph"] = True
            elif fault == "protocol":
                bad_record["timing_protocol"] = (
                    "cupti-kernel-sum-5warmup-25sample-median"
                )
            elif fault == "config":
                bad_record["config"]["dims"]["K"] += 1
            elif fault == "reference":
                bad["_scaling_factors"]["reference_chip"] = "H800"
            elif fault == "collection":
                bad["moe_unpermute"]["collection_environment"]["hardware"]["gpu"][
                    "name"
                ] = "H800"
            elif fault == "chip":
                bad["_scaling_factors"]["chips"][0]["chip"] = "MTT-S4000"
            else:
                bad["_scaling_factors"]["chips"][0]["measured"]["bandwidth_gbps"] = (
                    None if fault == "factor" else float("nan")
                )
            state.base_data = bad
            with pytest.raises((ValueError, RuntimeError)):
                bench_module._equivalent_baseline(binding, dtype, inputs, details())
        state.base_data = baseline
        with pytest.raises(ValueError, match="actual input"):
            bench_module._equivalent_baseline(
                binding,
                dtype,
                {**inputs, "topk_weights": inputs["topk_weights"].half()},
                details(),
            )

        def forbidden(*args, **kwargs):
            pytest.fail("MUSA benchmark must not resolve NVIDIA vLLM")

        patch.setattr(bench_module, "version", forbidden)
        patch.setattr(workload, "native", forbidden)
        observed, errors = [], []
        patch.setattr(
            bench_module, "update_result", lambda op, data: errors.append(data)
        )
        measured = dict(
            performance_status="PASS",
            normalized_speedup=2.0,
            baseline_key=key,
            dtype=str(dtype),
        )

        def simulated_run(bench):
            observed.append(state.base_data)
            bench.measurements.append(measured)

        patch.setattr(bench_module.Benchmark, "run", simulated_run)
        bench = bench_module.MoEUnpermuteBenchmark()
        assert bench.torch_op is None
        bench.run()
        assert len(observed) == 1 and state.base_data is baseline
        assert observed[0] is baseline
        observed_record = observed[0]["moe_unpermute"]["shapes"][key][str(dtype)]
        assert observed_record["latency_ms"] == 99.0
        assert observed_record["ncu_kernel_latency_ms"] == 1.0
        assert (
            baseline["moe_unpermute"]["shapes"][key][str(dtype)]["latency_ms"] == 99.0
        )
        patch.setattr(bench_module, "event_latency", lambda *args: (2.0, [2.0] * 50))
        patch.setattr(bench_module, "_equivalent_environment", lambda vendor: {})
        bench.current_binding = binding
        bench.current_details = details()
        assert bench.get_latency(bench.gems_op, **inputs) == 2.0
        assert bench.current_details["raw_speedup"] == 99.0 / 2.0
        assert bench.current_details["normalized_speedup"] == 99.0 / 2.0 / 0.5
        measured = {
            **measured,
            "performance_status": "BELOW_TARGET",
            "normalized_speedup": 0.1,
        }
        slow_bench = bench_module.MoEUnpermuteBenchmark()
        slow_bench.run()
        assert slow_bench.measurements[0]["normalized_speedup"] == 0.1
        state.base_data = None
        with pytest.raises(RuntimeError, match="base-data"):
            bench_module.MoEUnpermuteBenchmark().run()
        assert errors[-1]["performance_status"] == "ERROR"
        state.base_data = baseline
        state.mode = BenchMode.CUDAGRAPH
        with pytest.raises(ValueError, match="without Graph"):
            bench_module.MoEUnpermuteBenchmark().run()
        state.mode, state.warm_up = BenchMode.KERNEL, 1
        measured = {**measured, "performance_status": "PASS", "normalized_speedup": 2.0}
        # Generic CLI budgets no longer change the fixed 10/50 Event protocol.
        bench_module.MoEUnpermuteBenchmark().run()
    # Collector module discovery works outside the repository current directory.
    monkeypatch.chdir(tmp_path)
    assert "moe_unpermute" in dict(_discover_ops())


@pytest.mark.moe_unpermute
@pytest.mark.parametrize(
    "binding",
    [
        dict(shape=(7, 32, 3, 4)),
        dict(
            shape=(7, 128, 2, 1), experts=8, model="test", mode="auto", dtype="bfloat16"
        ),
    ],
)
def test_acceptance_config_matches_real_inputs(binding):
    dtype = workload.dtypes_for(binding)[0]
    _, inputs = workload.build_inputs(binding, dtype, _TEST_DEVICE)
    cfg = workload.config(binding, dtype)
    for name, tensor in inputs.items():
        info = cfg["inputs"][name]
        if tensor is None:
            assert info is None
        else:
            assert list(tensor.shape) == info["shape"]
            assert list(tensor.stride()) == info["stride"]
            assert str(tensor.dtype) == info["dtype"]
    _, repeat = workload.build_inputs(binding, dtype, _TEST_DEVICE)
    for name in inputs:
        if name != "out" and inputs[name] is not None:
            torch.testing.assert_close(inputs[name], repeat[name], rtol=0, atol=0)
    _, portable = workload.build_portable_inputs(binding, dtype, _TEST_DEVICE)
    assert {
        name: (
            None
            if tensor is None
            else dict(
                shape=list(tensor.shape),
                stride=list(tensor.stride()),
                dtype=str(tensor.dtype),
            )
        )
        for name, tensor in portable.items()
    } == cfg["inputs"]
    _compare_native_storage(portable)


@pytest.mark.moe_unpermute
def test_acceptance_no_graph_protocol(monkeypatch):
    from types import SimpleNamespace

    from benchmark import test_moe_unpermute as bench_module
    from benchmark.consts import BenchMode

    _, data = workload.build_inputs(
        dict(shape=(7, 32, 3, 4)), torch.float32, _TEST_DEVICE
    )
    monkeypatch.setattr(bench_module, "Config", SimpleNamespace(mode=BenchMode.KERNEL))
    calls = []
    original_graph = _device_fn.CUDAGraph
    core = bench_module.MoEUnpermuteBenchmark()
    model = bench_module.VLLM032MoEUnpermuteBenchmark("auto")

    def forbidden_graph(*args, **kwargs):
        pytest.fail("acceptance timing must not create a CUDA Graph")

    def run(**kwargs):
        calls.append(kwargs["out"].clone())
        kwargs["out"].fill_(42)

    data["out"].zero_()
    monkeypatch.setattr(_device_fn, "CUDAGraph", forbidden_graph)
    latency = core.get_latency(run, **data)
    assert latency > 0 and len(calls) == 10 + 50
    assert all(torch.count_nonzero(t).item() == 0 for t in calls)
    assert torch.count_nonzero(data["out"]).item() == 0
    # The same method covers the model sweep, rather than a second protocol.
    calls.clear()
    assert model.get_latency(run, **data) > 0 and len(calls) == 60
    monkeypatch.setattr(_device_fn, "CUDAGraph", original_graph)

    # Exercise the new Event protocol independently of the NVIDIA profiler.
    # A fake timeline verifies that every restoration/synchronization occurs
    # outside the Event pair and that the aggregation is mean, not median.
    from contextlib import nullcontext

    timeline = dict(active=False, events=0, samples=0)
    copy = data["out"].copy_

    def restore(source):
        assert not timeline["active"]
        return copy(source)

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing
            self.index = timeline["events"]
            timeline["events"] += 1

        def record(self):
            assert timeline["active"] == bool(self.index % 2)
            timeline["active"] = not timeline["active"]

        def synchronize(self):
            assert not timeline["active"]

        def elapsed_time(self, end):
            assert not timeline["active"]
            timeline["samples"] += 1
            return 100.0 if timeline["samples"] == 50 else 1.0

    def synchronize():
        assert not timeline["active"]

    monkeypatch.setattr(data["out"], "copy_", restore)
    monkeypatch.setattr(
        bench_module,
        "device_fn",
        SimpleNamespace(
            device=lambda device: nullcontext(),
            Event=Event,
            synchronize=synchronize,
            get_device_name=lambda: "MTT S5000",
        ),
    )
    calls.clear()
    latency, samples = bench_module.event_latency(run, (), data)
    assert (
        latency == pytest.approx(2.98)
        and len(samples) == 50
        and timeline["events"] == 2
    )
    assert len(calls) == 60 and all(torch.count_nonzero(t).item() == 0 for t in calls)
    assert torch.count_nonzero(data["out"]).item() == 0

    # The MUSA benchmark must route through Events even if profiling is unavailable.
    def forbidden_profiler(*args, **kwargs):
        pytest.fail("MUSA Event timing must not start a profiler")

    monkeypatch.setattr(bench_module.torch.profiler, "profile", forbidden_profiler)
    monkeypatch.setattr(bench_module, "vendor_name", "mthreads")
    monkeypatch.setattr(
        bench_module,
        "Config",
        SimpleNamespace(mode=BenchMode.KERNEL, warm_up=5, repetition=25),
    )
    monkeypatch.setattr(bench_module, "_equivalent_environment", lambda vendor: {})

    def baseline(binding, dtype, inputs, details):
        details.update(reference_chip="H100", hardware_factor=0.5)
        return 1.0, 0.5

    monkeypatch.setattr(bench_module, "_equivalent_baseline", baseline)
    core.current_binding = dict(shape=(7, 32, 3, 4))
    core.current_details = core.record_shapes(out=data["out"])
    core.baseline_sha256 = "unchanged-h100-reference"
    timeline["events"] = timeline["samples"] = 0
    calls.clear()
    assert core.get_latency(run, **data) == pytest.approx(2.98)
    assert len(calls) == 60 and timeline["events"] == 2
    assert torch.count_nonzero(data["out"]).item() == 0
    assert core.current_details["sample_count"] == 50
    assert core.current_details["timing_device"] == "MUSA Event"
    assert core.current_details["timing_protocol"] == workload.NO_GRAPH_PROTOCOL

    def broken(**kwargs):
        kwargs["out"].fill_(42)
        raise RuntimeError("timed call failed")

    with pytest.raises(RuntimeError, match="timed call failed"):
        bench_module.event_latency(broken, (), data)
    assert torch.count_nonzero(data["out"]).item() == 0


@pytest.mark.moe_unpermute
@pytest.mark.parametrize(
    "unit,value",
    [
        ("ns", 2500),
        ("nsecond", 2500),
        ("us", 2.5),
        ("usecond", 2.5),
        ("ms", 0.0025),
        ("second", 0.0000025),
    ],
)
def test_ncu_time_units_and_rate_units(unit, value):
    from tools.collect_baseline_nvidia import (
        DURATION,
        MEMORY_BYTES,
        _ncu_rates,
        _parse_ncu_csv,
    )

    csv = f"Kernel Name,{DURATION},{MEMORY_BYTES}\n,{unit},Kbyte\nkernel,{value},2\n"
    parsed = _parse_ncu_csv(csv, [DURATION, MEMORY_BYTES])
    assert parsed[DURATION] == pytest.approx([2.5])
    assert parsed[MEMORY_BYTES] == [2000]
    rates = _ncu_rates(parsed, 5e6, 0, 2000)
    assert rates["ncu_time_us"] == pytest.approx(2.5)
    assert rates["bandwidth_gbps"] == pytest.approx(0.8)
    assert rates["cuda_tflops"] == pytest.approx(2.0)
    assert rates["tensor_tflops"] == 0


@pytest.mark.moe_unpermute
def test_event_timing_includes_device_idle_while_host_delays():
    import time

    from benchmark.test_moe_unpermute import kernel_latency

    out = torch.zeros(32, device=_TEST_DEVICE)

    def delayed(out):
        time.sleep(0.002)
        out.fill_(1)

    latency = kernel_latency(delayed, (), dict(out=out), warmup=1, repetitions=3)
    # A start Event can execute while the host is still preparing the kernel.
    # The GPU's idle interval therefore remains inside this Event pair.
    assert latency >= 1.5
    assert torch.count_nonzero(out).item() == 0


@pytest.mark.moe_unpermute
def test_kernel_benchmark_uses_live_native_only(monkeypatch):
    from benchmark import test_moe_unpermute as bench

    historical = {"moe_unpermute": {"shapes": {}}}
    from types import SimpleNamespace

    monkeypatch.setattr(bench, "Config", SimpleNamespace(base_data=historical))
    observed = []
    monkeypatch.setattr(
        bench.Benchmark, "run", lambda self: observed.append(bench.Config.base_data)
    )
    bench.MoEUnpermuteBenchmark().run()
    assert observed == [None]
    assert bench.Config.base_data is historical
    config = bench.kernel_config(dict(shape=(1, 2048, 2, 1)), torch.float16)
    assert config["timing"]["hardware_scaling"] is False
    assert config["timing"]["cuda_graph"] is False
    assert config["baseline_key"].endswith("-event-mean-live")


@pytest.mark.moe_unpermute
def test_live_native_collection_never_loads_baseline(monkeypatch):
    from types import SimpleNamespace

    from benchmark import conftest as bench_config

    state = SimpleNamespace(base_data={"old": True})
    monkeypatch.setattr(bench_config, "Config", state)
    monkeypatch.setattr(bench_config, "vendor_name", "nvidia")

    def forbidden_load(path):
        pytest.fail("live native comparison must not read historical baselines")

    monkeypatch.setattr(bench_config, "_load_base_data", forbidden_load)
    config = SimpleNamespace(getoption=lambda name: "missing-baseline.json")
    item_path = Path(bench.__file__)
    bench_config._configure_baseline(config, item_path)
    assert state.base_data is None


@pytest.mark.moe_unpermute
def test_other_benchmark_keeps_baseline_loading(monkeypatch):
    from types import SimpleNamespace

    from benchmark import conftest as bench_config

    state = SimpleNamespace(base_data=None)
    monkeypatch.setattr(bench_config, "Config", state)
    monkeypatch.setattr(bench_config, "vendor_name", "nvidia")
    loaded = {"other": {}}
    monkeypatch.setattr(bench_config, "_load_base_data", lambda path: loaded)
    config = SimpleNamespace(getoption=lambda name: "baseline.json")
    item_path = Path(bench.__file__).with_name("test_other.py")
    bench_config._configure_baseline(config, item_path)
    assert state.base_data is loaded


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("vendor", ["ascend", "hygon", "metax", "mthreads", "thead"])
@pytest.mark.parametrize("override", ["none", "public", "partial"])
def test_mixed_operator_baseline_selection(monkeypatch, tmp_path, vendor, override):
    from benchmark import conftest as bench_config

    state = SimpleNamespace(base_data=None)
    monkeypatch.setattr(bench_config, "Config", state)
    monkeypatch.setattr(bench_config, "vendor_name", vendor)
    path = None
    if override != "none":
        path = tmp_path / "custom.json"
        custom = {"_scaling_factors": {"reference_chip": "custom"}, "other": {}}
        if override == "partial":
            custom["moe_permute"] = {"shapes": {"override": {}}}
        path.write_text(json.dumps(custom))
    config = SimpleNamespace(getoption=lambda option: path)

    def check_selection(op):
        item_path = Path(bench.__file__).with_name(f"test_{op}.py")
        bench_config._configure_baseline(config, item_path)
        # Live vLLM comparisons must clear any previous operator's baseline.
        if (vendor, op) in (
            ("hygon", "quantize_and_insert_k_cache"),
            ("mthreads", "mamba_mixer2"),
            ("mthreads", "quantize_and_insert_k_cache"),
            ("thead", "mamba_mixer2"),
            ("thead", "quantize_and_insert_k_cache"),
        ):
            assert state.base_data is None
        elif op == "other":
            assert state.base_data == (custom if path else None)
        elif op == "moe_permute" and override == "partial":
            assert state.base_data == custom
        else:
            assert state.base_data["_scaling_factors"]["reference_chip"] == "H100"
            assert state.base_data[op]["shapes"]
            bundled = bench_config.baseline_path(op)
            assert state.base_data == bench_config.read_baseline(bundled)

    for op in (*bench_config.H100_OPERATORS, "other", "moe_unpermute"):
        check_selection(op)

    # The allocating and out variants can share a bundled H100 file.
    shared_op = "silu_and_mul_quant"
    shared = {
        "_scaling_factors": {"reference_chip": "H100"},
        shared_op: {"shapes": {"allocating": {}}},
        f"{shared_op}_out": {"shapes": {"out": {}}},
    }
    (tmp_path / f"{shared_op}_h100.json").write_text(json.dumps(shared))
    monkeypatch.setattr(bench_config, "H100_DATA_DIR", tmp_path)
    monkeypatch.setattr(bench_config, "H100_OPERATORS", (shared_op,))
    check_selection(shared_op)
    assert state.base_data == shared


@pytest.mark.moe_unpermute
def test_event_timing_restores_output_after_timed_error():
    from benchmark.test_moe_unpermute import event_latency

    out = torch.zeros(32, device=_TEST_DEVICE)
    calls = 0

    def broken(out):
        nonlocal calls
        calls += 1
        out.fill_(42)
        if calls == 11:
            raise RuntimeError("first timed call failed")

    with pytest.raises(RuntimeError, match="first timed call failed"):
        event_latency(broken, (), dict(out=out))
    assert calls == 11
    assert torch.count_nonzero(out).item() == 0


@pytest.mark.moe_unpermute
@pytest.mark.parametrize("shape", [(7, 32, 3, 1), (7, 2048, 2, 1)])
def test_dispatch_rechecks_aliases_and_respects_current_stream(shape):
    # Warm the same specialization first, then change storage and stream. A
    # dispatch shortcut must not reuse an old pointer, alias decision or stream.
    binding = dict(shape=shape)
    _, warm = workload.build_inputs(binding, torch.float32, _TEST_DEVICE)
    moe_unpermute(**warm)
    _device_fn.synchronize()
    stream = _device_fn.Stream()
    with _device_fn.stream(stream):
        _, data = workload.build_inputs(binding, torch.float32, _TEST_DEVICE)
        expected = workload.reference(data)
        moe_unpermute(**data)
        dense = data["out"].clone()
        data["out"] = data["permuted_hidden_states"][:7]
        moe_unpermute(**data)
        actual = data["out"].clone()
    stream.synchronize()
    _assert_reference_close(dense, expected)
    _assert_reference_close(actual, expected)


@pytest.mark.moe_unpermute
@pytest.mark.parametrize(
    "name", ["out", "topk_weights", "inv_permuted_idx", "expert_first_token_offset"]
)
def test_cached_dispatch_rechecks_resized_storage(name):
    _, data = workload.build_inputs(
        dict(shape=(7, 32, 3, 4)), torch.float32, _TEST_DEVICE
    )
    moe_unpermute(**data)
    _device_fn.synchronize()
    # Preserve the tensor's shape while invalidating its physical capacity.
    storage = data[name].untyped_storage()
    storage.resize_(
        storage.nbytes()
        - (data[name].element_size() if gems.vendor_name == "ascend" else 1)
    )
    with pytest.raises(NotImplementedError, match="backing storage"):
        moe_unpermute(**data)


@pytest.mark.moe_unpermute
def test_cached_dispatch_accepts_changed_metadata_alignment():
    _, data = workload.build_inputs(
        dict(shape=(7, 32, 3, 1)), torch.float32, _TEST_DEVICE
    )
    moe_unpermute(**data)
    # Metadata scalar loads permit 4-byte alignment; changing a fresh pointer
    # from 16-byte to 4-byte alignment must select the matching specialization.
    for name in ("topk_weights", "inv_permuted_idx"):
        old = data[name]
        base = torch.empty(old.numel() + 1, dtype=old.dtype, device=old.device)
        base[1:].copy_(old.reshape(-1))
        data[name] = base[1:].view(old.shape)
    _compare_native_storage(data)


@pytest.mark.moe_unpermute
def test_dispatch_rejects_overflowing_offset_extent():
    _, data = workload.build_inputs(
        dict(shape=(7, 32, 3, 1)), torch.float32, _TEST_DEVICE
    )
    moe_unpermute(**data)
    data["expert_first_token_offset"] = torch.empty(
        1, device=_TEST_DEVICE, dtype=torch.int64
    ).as_strided((2**61,), (0,))
    with pytest.raises(NotImplementedError, match="backing storage"):
        moe_unpermute(**data)


@pytest.mark.moe_unpermute
class TestEquivalentPerformanceContract:
    """Check performance protocols without the correctness reference adapters."""

    @pytest.fixture(autouse=True)
    def _platform_reference_adapters(self):
        # Override the module fixture: these checks use meta tensors and mock
        # each backend explicitly, without native correctness input fixtures.
        yield

    @pytest.fixture
    def ppu_config(self, monkeypatch):
        baseline_path = (
            Path(__file__).resolve().parents[1]
            / "benchmark/base_data/moe_unpermute_h100.json"
        )
        config = SimpleNamespace(
            base_data=json.loads(baseline_path.read_text()),
            mode=BenchMode.KERNEL,
            warm_up=7,
            repetition=23,
            query=False,
            performance_summaries={},
        )
        monkeypatch.setattr(bench, "Config", config)
        monkeypatch.setattr(bench, "vendor_name", "thead")
        monkeypatch.setattr(
            bench,
            "device_fn",
            SimpleNamespace(get_device_name=lambda: "PPU-ZW810E"),
        )
        return config

    @staticmethod
    def _meta_inputs(config):
        return {
            name: (
                None
                if spec is None
                else torch.empty_strided(
                    spec["shape"],
                    spec["stride"],
                    dtype=getattr(torch, spec["dtype"].removeprefix("torch.")),
                    device="meta",
                )
            )
            for name, spec in config["inputs"].items()
        }

    @pytest.mark.parametrize(
        "vendor,gpu,expected_factor",
        [
            ("thead", "PPU-ZW810E", 0.66226),
            ("mthreads", "MTT S5000", 0.42387),
            ("metax", "MetaX C550", 0.472539),
            ("hygon", "BW", 0.473529),
            ("ascend", "Ascend910B4-1", 0.389412),
        ],
    )
    def test_ppu_complete_grid_matches_h100(
        self, ppu_config, monkeypatch, vendor, gpu, expected_factor
    ):
        monkeypatch.setattr(bench, "vendor_name", vendor)
        monkeypatch.setattr(gems, "vendor_name", vendor)
        if vendor == "hygon":
            monkeypatch.setenv("HYGON_CHIP_MODEL", "BW1000")
        shapes = ppu_config.base_data["moe_unpermute"]["shapes"]
        expected = {
            (key, dtype) for key, records in shapes.items() for dtype in records
        }
        expected -= {
            ("n5000_h7168_k8_ep1", "torch.float8_e4m3fn"),
            ("n5000_h7168_k8_ep1", "torch.float8_e5m2"),
        }
        cases = [
            (binding, dtype)
            for binding in workload.grid()
            for dtype in workload.dtypes_for(binding)
        ]
        assert len(cases) == 18
        observed = set()
        for binding, dtype in cases:
            details = {**workload.config(binding, dtype), "gpu": gpu}
            latency, factor = bench._equivalent_baseline(
                binding, dtype, self._meta_inputs(details), details
            )
            key = (details["baseline_key"], str(dtype))
            assert key not in observed
            observed.add(key)
            assert latency == shapes[key[0]][key[1]]["latency_ms"]
            assert factor == pytest.approx(expected_factor)
            assert details["baseline_geometry"] == "MATCHED"
            assert details["h100_latency_field"] == "latency_ms"
            assert details["comparison_timing_compatible"] is (
                vendor not in ("ascend", "hygon", "thead")
            )
        assert observed == expected

    @pytest.mark.parametrize(
        "vendor", ["nvidia", "mthreads", "thead", "metax", "hygon", "ascend"]
    )
    def test_core_performance_matrix_for_all_backends(self, monkeypatch, vendor):
        from tools.collect_baseline_nvidia import _binding_dtypes

        monkeypatch.setattr(bench, "vendor_name", vendor)
        benchmark = object.__new__(bench.MoEUnpermuteBenchmark)
        benchmark.shapes = workload.CASES
        benchmark._prepare = lambda dtype, binding: dict(
            shape=tuple(binding["shape"]), dtype=dtype
        )
        actual = {
            (data["shape"], data["dtype"])
            for dtype in workload.DTYPES
            for (data,) in benchmark.get_input_iter(dtype)
        }
        expected = {
            ((33, 7168, 8, 1), torch.bfloat16),
            ((33, 7168, 8, 1), torch.float32),
            ((5000, 7168, 8, 1), torch.float16),
            ((5000, 7168, 8, 1), torch.bfloat16),
            ((5000, 7168, 8, 1), torch.float32),
            ((1024, 4096, 1, 1), torch.float32),
        }
        assert actual == expected
        collected = {
            (tuple(binding["shape"]), dtype)
            for binding in workload.grid()
            if "mode" not in binding
            for dtype in _binding_dtypes(workload, binding)
        }
        assert collected == actual

    @pytest.mark.parametrize(
        "vendor,gpu",
        [
            ("thead", "PPU-ZW810E"),
            ("metax", "MetaX C550"),
            ("hygon", "BW1000"),
            ("ascend", "Ascend910B4-1"),
        ],
    )
    def test_ppu_rejects_incompatible_baseline(
        self, ppu_config, monkeypatch, vendor, gpu
    ):
        monkeypatch.setattr(bench, "vendor_name", vendor)
        original = ppu_config.base_data
        binding = dict(shape=(5000, 7168, 8, 1))
        dtype = torch.float16
        config = workload.config(binding, dtype)
        data = self._meta_inputs(config)
        faults = [
            "missing",
            "latency",
            "status",
            "graph",
            "protocol",
            "timing_device",
            "warmup_calls",
            "timed_calls",
            "aggregation",
            "config",
            "chip",
            "factor",
            "reference",
        ]
        if vendor == "ascend":
            faults.append("absent_timing_device")
        for fault in faults:
            bad = copy.deepcopy(original)
            record = bad["moe_unpermute"]["shapes"][config["baseline_key"]][str(dtype)]
            if fault == "missing":
                del bad["moe_unpermute"]["shapes"][config["baseline_key"]]
            elif fault == "latency":
                record["latency_ms"] = float("nan")
            elif fault == "status":
                record["status"] = "error"
            elif fault == "graph":
                record["graph"] = True
            elif fault == "protocol":
                record["timing_protocol"] = "ncu-kernel-only"
            elif fault == "absent_timing_device":
                del record["timing_device"]
            elif fault in (
                "timing_device",
                "warmup_calls",
                "timed_calls",
                "aggregation",
            ):
                record[fault] = "incompatible"
            elif fault == "config":
                record["config"]["inputs"]["out"]["stride"][0] += 1
            elif fault == "reference":
                bad["_scaling_factors"]["reference_chip"] = "unknown"
            else:
                chip = next(
                    c for c in bad["_scaling_factors"]["chips"] if c["vendor"] == vendor
                )
                if fault == "chip":
                    chip["chip"] = "other-chip"
                else:
                    chip["measured"]["bandwidth_gbps"] = float("nan")
            ppu_config.base_data = bad
            with pytest.raises((ValueError, RuntimeError)):
                bench._equivalent_baseline(binding, dtype, data, {**config, "gpu": gpu})
        ppu_config.base_data = original
        with pytest.raises(ValueError, match="actual input"):
            bench._equivalent_baseline(
                binding,
                dtype,
                {**data, "topk_weights": data["topk_weights"].half()},
                {**config, "gpu": gpu},
            )

    @pytest.mark.parametrize(
        "vendor,api",
        [
            ("thead", "torch.cuda.Event"),
            ("mthreads", "torch.musa.Event"),
            ("metax", "torch.cuda.Event"),
        ],
    )
    def test_event_metadata_accepts_simulated_device(
        self, ppu_config, vendor, api, monkeypatch
    ):
        monkeypatch.setattr(bench, "vendor_name", vendor)
        benchmark = bench.MoEUnpermuteBenchmark()
        benchmark.current_binding = dict(shape=workload.CASES[0])
        details = benchmark.record_shapes(out=SimpleNamespace(dtype=torch.float16))
        assert details["timing_api"] == api
        assert details["timing"]["aggregation"] == (
            "median" if vendor == "thead" else "mean"
        )
        assert details["timing_protocol"] == details["timing"]["protocol"]
        assert details["timing_protocol"] == (
            bench.PPU_EVENT_PROTOCOL
            if vendor == "thead"
            else workload.NO_GRAPH_PROTOCOL
        )
        assert details["timed_calls"] == 50
        assert details["warmup_calls"] == 10
        assert details["graph"] is False

    @pytest.mark.parametrize(
        "vendor,gpu,factor",
        [("thead", "PPU-ZW810E", 0.66226), ("ascend", "Ascend910B4-1", 0.389412)],
    )
    def test_report_only_timing_and_summary(
        self, ppu_config, monkeypatch, vendor, gpu, factor
    ):
        from contextlib import nullcontext

        monkeypatch.setattr(bench, "vendor_name", vendor)
        if vendor == "ascend":
            npu = SimpleNamespace(Event=object(), get_device_name=lambda: gpu)
            monkeypatch.setattr(
                bench, "torch", _TorchReferenceNamespaceProxy(bench.torch, npu=npu)
            )
            monkeypatch.setattr(bench, "device_fn", npu)

        def forbidden(*args, **kwargs):
            pytest.fail("Equivalent timing must not resolve NVIDIA native or profiler")

        monkeypatch.setattr(bench, "version", forbidden)
        monkeypatch.setattr(workload, "native", forbidden)
        monkeypatch.setattr(torch.profiler, "profile", forbidden)
        benchmark = bench.MoEUnpermuteBenchmark()
        assert benchmark.torch_op is None
        binding = dict(shape=(5000, 7168, 8, 1))
        benchmark.current_binding = binding
        benchmark.current_details = benchmark.record_shapes(
            out=SimpleNamespace(dtype=torch.float16)
        )
        if vendor == "ascend":
            assert benchmark.current_details["timing_api"] == bench.ASCEND_PROFILER_API
            assert benchmark.current_details["warmup_calls"] == 5
            assert benchmark.current_details["timed_calls"] == 30
        data = self._meta_inputs(benchmark.current_details)
        record = ppu_config.base_data["moe_unpermute"]["shapes"][
            workload.key_shape(binding)
        ][str(torch.float16)]
        record.update(latency_ms=1.0, ncu_kernel_latency_ms=99.0)
        monkeypatch.setattr(bench, "_equivalent_environment", lambda vendor: {})
        if vendor == "ascend":
            monkeypatch.setattr(bench, "profiler_latency", lambda *args: 3.0)
        else:
            # Sorted samples 25 and 26 are 2 and 4. The outlier must be retained.
            samples = [100.0] + [2.0] * 25 + [4.0] * 24
            monkeypatch.setattr(bench.device_fn, "device", nullcontext, raising=False)
            monkeypatch.setattr(bench, "event_samples", lambda *args: samples.copy())

        def simulate(benchmark):
            assert benchmark.get_latency(benchmark.gems_op, **data) == 3.0

        monkeypatch.setattr(bench.Benchmark, "run", simulate)
        benchmark.run()
        details = benchmark.current_details
        assert details["sample_count"] == (30 if vendor == "ascend" else 50)
        assert details["gems_latency_ms"] == 3.0
        assert details["raw_speedup"] == pytest.approx(1 / 3.0)
        assert details["normalized_speedup"] == pytest.approx(1 / 3.0 / factor)
        if vendor == "ascend":
            assert details["warmup_calls"] == 5
            assert details["timed_calls"] == 30
            assert not any("timing" in name for name in details)
            assert "comparison_sampling" not in details
            assert "environment" not in details
            assert "gems_samples_ms" not in details
            assert details["performance_threshold"] == 0.95
            assert details["target_chip"] == "Ascend910B4"
        else:
            assert details["gems_samples_ms"] == samples
            assert details["sample_max_ms"] == 100.0
            assert details["baseline_timing_protocol"] == workload.NO_GRAPH_PROTOCOL
            assert details["comparison_timing_compatible"] is False
            assert "median" in details["comparison_sampling"]
        assert details["performance_status"] == "BELOW_TARGET"
        summary = ppu_config.performance_summaries["moe_unpermute"]
        assert summary["threshold"] == 0.95
        assert summary["measured_points"] == 1
        assert len(summary["below_threshold"]) == 1

    @pytest.fixture(params=[("metax", "MetaX C550"), ("hygon", "BW1000")])
    def cuda_event_config(self, request, ppu_config, monkeypatch):
        vendor, gpu = request.param
        monkeypatch.setattr(bench, "vendor_name", vendor)
        monkeypatch.setattr(
            bench,
            "device_fn",
            SimpleNamespace(__name__="torch.cuda", get_device_name=lambda: gpu),
        )
        return ppu_config

    def test_backend_timer_normalization_and_summary(
        self, cuda_event_config, monkeypatch
    ):
        from contextlib import nullcontext

        from benchmark import conftest as bench_config

        label, factor = {"hygon": ("Hygon", 0.473529), "metax": ("MetaX", 0.472539)}[
            bench.vendor_name
        ]

        def forbidden(*args, **kwargs):
            pytest.fail("Equivalent benchmark resolved native, Graph or profiler")

        monkeypatch.setattr(bench, "version", forbidden)
        monkeypatch.setattr(workload, "native", forbidden)
        monkeypatch.setattr(torch.profiler, "profile", forbidden)
        monkeypatch.setattr(torch.cuda, "CUDAGraph", forbidden)
        benchmark = bench.MoEUnpermuteBenchmark()
        assert benchmark.torch_op is None
        binding = dict(shape=(5000, 7168, 8, 1))
        benchmark.current_binding = binding
        benchmark.current_details = benchmark.record_shapes(
            out=SimpleNamespace(dtype=torch.float16)
        )
        data = self._meta_inputs(benchmark.current_details)
        record = cuda_event_config.base_data["moe_unpermute"]["shapes"][
            workload.key_shape(binding)
        ][str(torch.float16)]
        record.update(latency_ms=1.0, ncu_kernel_latency_ms=99.0)
        if bench.vendor_name == "hygon":
            monkeypatch.setattr(bench.device_fn, "device", nullcontext, raising=False)
            monkeypatch.setattr(
                bench.device_fn, "synchronize", lambda: None, raising=False
            )
            monkeypatch.setattr(bench, "event_latency", forbidden)

            def fake_do_bench(fn, *, warmup, rep, return_mode):
                assert (warmup, rep, return_mode) == (7, 23, "median")
                assert fn() is data["out"]
                return 2.98

            benchmark.gems_op = lambda **kwargs: kwargs["out"]
            monkeypatch.setattr(bench.triton.testing, "do_bench", fake_do_bench)
        else:
            samples = [1.0] * 49 + [100.0]
            monkeypatch.setattr(bench, "event_latency", lambda *args: (2.98, samples))

        def simulate(benchmark):
            assert benchmark.get_latency(benchmark.gems_op, **data) == 2.98

        monkeypatch.setattr(bench.Benchmark, "run", simulate)
        baseline_before = copy.deepcopy(cuda_event_config.base_data)
        benchmark.run()
        assert cuda_event_config.base_data == baseline_before
        details = benchmark.current_details
        if bench.vendor_name == "hygon":
            assert details["timing_api"] == "triton.testing.do_bench"
            assert details["timing"]["aggregation"] == "median"
            assert details["timing"]["warmup_ms"] == 7
            assert details["timing"]["rep_ms"] == 23
            assert details["sample_count"] is None
            assert details["baseline_timing_protocol"] == workload.NO_GRAPH_PROTOCOL
        else:
            assert details["timing_api"] == "torch.cuda.Event"
            assert details["sample_count"] == 50
        assert details["environment"]["benchmark_api"] == details["timing_api"]
        assert details["timing_device"] == f"{label} Event (torch.cuda.Event)"
        assert details["h100_latency_ms"] == 1.0
        assert details["h100_ncu_kernel_latency_ms"] == 99.0
        assert details["raw_speedup"] == pytest.approx(1 / 2.98)
        assert details["normalized_speedup"] == pytest.approx(1 / 2.98 / factor)
        assert details["performance_status"] == "BELOW_TARGET"
        summary = cuda_event_config.performance_summaries["moe_unpermute"]
        assert summary["threshold"] == 0.9
        assert summary["backend_label"] == label
        assert summary["measured_points"] == 1
        assert len(summary["below_threshold"]) == 1

        lines = []
        monkeypatch.setattr(bench_config, "Config", cuda_event_config)
        bench_config._write_performance_summaries(
            SimpleNamespace(section=lambda title: None, write_line=lines.append)
        )
        assert any(f"{label}=" in line for line in lines)

    @pytest.mark.parametrize(
        "mode,has_baseline", [(BenchMode.CUDAGRAPH, True), (BenchMode.KERNEL, False)]
    )
    def test_requires_event_mode_and_baseline(
        self, cuda_event_config, monkeypatch, mode, has_baseline
    ):
        errors = []
        monkeypatch.setattr(
            bench, "update_result", lambda op, data: errors.append(data)
        )
        cuda_event_config.mode = mode
        if not has_baseline:
            cuda_event_config.base_data = None
        error = ValueError if has_baseline else RuntimeError
        message = "without Graph" if has_baseline else "base-data"
        with pytest.raises(error, match=message):
            bench.MoEUnpermuteBenchmark().run()
        assert errors[-1]["performance_status"] == "ERROR"
