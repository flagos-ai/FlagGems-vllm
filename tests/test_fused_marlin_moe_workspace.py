# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-only Ascend Marlin workspace regression. Also runnable directly with python3."""

import ast
import os
from math import prod
from pathlib import Path
from types import SimpleNamespace
from weakref import WeakKeyDictionary

try:
    import pytest
except ModuleNotFoundError:
    pytest = SimpleNamespace(
        mark=SimpleNamespace(
            fused_marlin_moe_w4a16=lambda fn: fn,
            fused_marlin_moe_w8a16=lambda fn: fn,
        )
    )


class _Tensor:
    """Shape and dtype only. No tensor storage is allocated."""

    device = SimpleNamespace(type="npu", index=0)
    requires_grad = False

    def __init__(self, shape, dtype="bf16"):
        self.shape = (shape,) if isinstance(shape, int) else shape
        self.ndim = len(self.shape)
        self.dtype = dtype

    def is_contiguous(self):
        return True

    def numel(self):
        return prod(self.shape)

    def stride(self, dim):
        return prod(self.shape[dim + 1 :])

    def __getitem__(self, rows):
        return _Tensor((rows.stop - rows.start, *self.shape[1:]), self.dtype)


class _Kernel:
    def __getitem__(self, grid):
        return lambda *args, **kwargs: None


def _host_functions():
    # Load the production planners and launchers without importing CANN or Triton.
    package = Path(__file__).resolve().parents[1] / "src/flaggems_vllm"
    ascend = package / "runtime/backend/_ascend"
    host = {"os": os, "torch": SimpleNamespace(device=object)}
    for path in (
        ascend / "ops/fused_marlin_moe_weights.py",
        ascend / "ops/fused_marlin_moe_gemm_ring.py",
        ascend / "ops/fused_marlin_moe_gemm_panel.py",
        ascend / "ops/fused_marlin_moe_gemm.py",
        ascend / "ops/fused_marlin_moe_route.py",
        ascend / "ops/fused_marlin_moe.py",
    ):
        tree = ast.parse(path.read_text())
        nodes = []
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id.isupper()
                and not node.targets[0].id.startswith("_")
            ):
                nodes.append(node)
            if isinstance(node, ast.FunctionDef):
                if node.decorator_list:
                    host[node.name] = _Kernel()
                elif node.name not in ("prepare_weights", "fused_marlin_moe"):
                    nodes.append(node)
        tree.body = nodes
        exec(compile(tree, str(path), "exec"), host)
    return host


@pytest.mark.fused_marlin_moe_w4a16
@pytest.mark.fused_marlin_moe_w8a16
def test_fused_marlin_moe_workspace():
    host = _host_functions()
    assert host["GROUPED_WORKSPACE_BYTES"] == 1 << 30
    # Entries disappear when the launcher releases its last reference. Reusing
    # packed_x as the down-projection output does not allocate another tensor.
    live = WeakKeyDictionary()
    plans = []
    peaks = []

    class Budget(int):
        def __ge__(self, estimate):
            # Observe the planner's accepted batches at the workspace comparison.
            if estimate > int(self):
                return False
            assert not live
            plans.append(estimate)
            peaks.append(0)
            return True

    def empty(shape, *, device, dtype):
        tensor = _Tensor(shape, dtype)
        live[tensor] = tensor.numel() * {"bf16": 2, "i32": 4}[dtype]
        peaks[-1] = max(peaks[-1], sum(live.values()))
        assert peaks[-1] <= plans[-1] <= 1 << 30
        return tensor

    def prepare_weights(weight, scale, bits, k_major=False):
        # Prepared weights and the final output are outside the batch workspace.
        e, width, groups = scale.shape
        packed_group = 128 // (8 // bits)
        if k_major:
            return _Tensor((e, groups, width // 256, 128, 256), "i8"), _Tensor(
                (e, groups, width)
            )
        return _Tensor((e, groups, width, packed_group), "u8"), _Tensor(
            (e, groups, width)
        )

    host.update(
        torch=SimpleNamespace(
            empty=empty,
            empty_like=lambda x: (
                _Tensor(x.shape)
                if x is inputs
                else empty(x.shape, device=x.device, dtype=x.dtype)
            ),
            bfloat16="bf16",
            float16="fp16",
            float32="f32",
            int32="i32",
            int64="i64",
            uint8="u8",
        ),
        triton=SimpleNamespace(
            cdiv=lambda x, y: (x + y - 1) // y,
            next_power_of_2=lambda x: 1 << (x - 1).bit_length(),
        ),
        get_device_core_counts=lambda device: (20, 40),
        supports_cann91_pipeline=lambda: True,
        supports_raw_decode=lambda: True,
        marlin_cube_available=lambda: True,
        no_auto_blockify_kwargs=lambda: {},
        resolve_device_index=lambda device: 0 if device.index is None else device.index,
        weight_cache_offset=lambda index: 1,  # Include the per-core padding.
        prepare_weights=prepare_weights,
        GROUPED_WORKSPACE_BYTES=Budget(1 << 30),
    )
    # BM128 needs two 70 MiB panels even though I=512. BM32 needs just one.
    decode = host["panel_decode_bytes"]
    assert decode(7168, 512, 128, 256, 20) == 140 << 20
    assert decode(7168, 512, 32, 256, 20) == 70 << 20
    # The down projection can dominate, or be the only double-buffered GEMM.
    assert decode(1024, 4096, 128, 256, 20) == 80 << 20
    assert decode(4096, 1024, 128, 256, 20, wide_input=True) == 40 << 20
    assert host["expert_panel_stages"](512, 7168, 128, 256, 20) == (2, True, False)
    for bits, m, e, topk, k, n in (
        (8, 16384, 256, 6, 4096, 256),  # Single batch via lifecycle-aware accounting.
        (8, 13021, 256, 6, 4096, 256),
        (8, 4096, 256, 6, 7168, 512),
        (8, 2048, 128, 6, 7168, 512),  # Both two-stage GEMMs fit at BM128.
        (4, 13021, 256, 6, 4096, 256),
        (4, 16384, 256, 6, 4096, 256),
        (8, 4096, 512, 10, 4096, 1024),
        (8, 4096, 256, 6, 4096, 2048),
        (8, 4096, 512, 6, 4096, 1024),  # 48 routes/expert stays weight-only.
    ):
        plans.clear()
        peaks.clear()
        pack = 8 // bits
        inputs = _Tensor((m, k))
        host["run_quantized_moe"](
            inputs,
            _Tensor((e, 2 * n, k // pack), "u8"),
            _Tensor((e, k, n // pack), "u8"),
            _Tensor((e, 2 * n, k // 128)),
            _Tensor((e, k, n // 128)),
            _Tensor((m, topk), "f32"),
            _Tensor((m, topk), "i32"),
            bits,
        )
        assert len(plans) == 1 and plans[0] <= 1 << 30, (bits, m, e, plans)
        assert all(peaks) and not live
        if __name__ == "__main__":
            planned_mib = [round(size / (1 << 20), 2) for size in plans]
            live_mib = [round(size / (1 << 20), 2) for size in peaks]
            print(
                f"W{bits} M={m} E={e} topk={topk} K={k} I={n}: planned {planned_mib}, peak {live_mib} MiB"
            )


if __name__ == "__main__":
    test_fused_marlin_moe_workspace()
