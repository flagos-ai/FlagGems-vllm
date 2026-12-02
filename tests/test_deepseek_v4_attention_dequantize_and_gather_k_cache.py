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

import importlib
import sys

import pytest
import torch
import triton

import flaggems_vllm
import flaggems_vllm.testing as fg_testing

pytestmark = pytest.mark.dequantize_and_gather_k_cache

try:
    from vllm.models.deepseek_v4.common.ops import (
        dequantize_and_gather_k_cache as vllm_dequantize_and_gather_k_cache,
    )

    # The vllm reference kernel does not compile on every backend (pointer bitcast on
    # Ascend), so import success alone is not enough: probe with a minimal call.
    try:
        _pr = torch.zeros((1, 1, 64), dtype=torch.bfloat16, device=flaggems_vllm.device)
        _pk = torch.zeros((1, 1024), dtype=torch.uint8, device=flaggems_vllm.device)
        vllm_dequantize_and_gather_k_cache(
            _pr,
            _pk,
            torch.full((1,), 1, dtype=torch.int32, device=flaggems_vllm.device),
            torch.full((1,), 1, dtype=torch.int32, device=flaggems_vllm.device),
            torch.zeros((1, 1), dtype=torch.int32, device=flaggems_vllm.device),
            64,
            0,
        )
        flaggems_vllm.runtime.torch_device_fn.synchronize()
        _HAS_VLLM_DEQUANTIZE_AND_GATHER_K_CACHE = True
    except Exception:
        _HAS_VLLM_DEQUANTIZE_AND_GATHER_K_CACHE = False
except Exception:
    vllm_dequantize_and_gather_k_cache = None
    _HAS_VLLM_DEQUANTIZE_AND_GATHER_K_CACHE = False


def _op_runs():
    """Probe once that this backend can actually run the operator."""
    try:
        _nope, _rope = 448, 64
        _ss = (_nope + 63) // 64 + 1
        _bs = 64
        _stride = _bs * (_nope + _rope * 2) + _bs * _ss
        out = torch.zeros(
            (1, 1, _nope + _rope), dtype=torch.bfloat16, device=flaggems_vllm.device
        )
        k_cache = torch.zeros(
            (1, _stride), dtype=torch.uint8, device=flaggems_vllm.device
        )
        flaggems_vllm.dequantize_and_gather_k_cache(
            out,
            k_cache,
            torch.full((1,), 1, dtype=torch.int32, device=flaggems_vllm.device),
            torch.full((1,), 1, dtype=torch.int32, device=flaggems_vllm.device),
            torch.zeros((1, 1), dtype=torch.int32, device=flaggems_vllm.device),
            _bs,
            rope_dim=_rope,
            nope_dim=_nope,
            scale_slots=_ss,
        )
        flaggems_vllm.runtime.torch_device_fn.synchronize()
        return True
    except Exception:
        return False


_OP_RUNS = _op_runs()


def _fill_cache(k_cache, expected_rows, block_size, nope_dim, rope_dim, scale_slots):
    token_data_size = nope_dim + rope_dim * 2
    for slot, row in expected_rows.items():
        block = slot // block_size
        pos = slot % block_size
        base = pos * token_data_size
        # Ascend rejects fp8 in aclnnInplaceCopy, so build the bytes on CPU
        # and move them as uint8.
        x = (
            (torch.arange(nope_dim, dtype=torch.float32) / 32.0 + slot / 8.0)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .to(k_cache.device)
        )
        rope = (
            (torch.arange(rope_dim, dtype=torch.float32) / 16.0 + slot)
            .to(torch.bfloat16)
            .view(torch.uint8)
            .to(k_cache.device)
        )
        k_cache[block, base : base + nope_dim] = x
        k_cache[block, base + nope_dim : base + nope_dim + rope_dim * 2] = rope
        scale_base = block_size * token_data_size + pos * scale_slots
        k_cache[block, scale_base : scale_base + scale_slots] = 127
        row[..., :nope_dim] = (
            x.cpu()
            .view(torch.float8_e4m3fn)
            .to(torch.float32)
            .to(k_cache.device)
            .to(torch.bfloat16)
        )
        row[..., nope_dim : nope_dim + rope_dim] = rope.view(torch.bfloat16)


def _check_gather(
    batch,
    seq_len,
    gather_len,
    block_size,
    nope_dim,
    rope_dim,
    init_nan=False,
):
    device = flaggems_vllm.device
    scale_slots = (nope_dim + 63) // 64 + (1 if nope_dim % 64 == 0 else 0)
    output_dim = nope_dim + rope_dim
    token_data_size = nope_dim + rope_dim * 2
    block_stride = block_size * token_data_size + block_size * scale_slots
    blocks_per_seq = (seq_len + block_size - 1) // block_size
    num_blocks = batch * blocks_per_seq
    k_cache = torch.zeros((num_blocks, block_stride), device=device, dtype=torch.uint8)
    if init_nan:
        # Unwritten rows keep this value, so a partial gather cannot pass silently.
        out = torch.full(
            (batch, gather_len, output_dim),
            float("nan"),
            device=device,
            dtype=torch.bfloat16,
        )
    else:
        out = torch.empty(
            (batch, gather_len, output_dim), device=device, dtype=torch.bfloat16
        )
    expected = torch.empty_like(out)
    rows = {}
    for req in range(batch):
        start_pos = seq_len - gather_len
        for local_i in range(gather_len):
            pos = start_pos + local_i
            physical_block = req * blocks_per_seq + pos // block_size
            slot = physical_block * block_size + pos % block_size
            rows[slot] = expected[req : req + 1, local_i : local_i + 1, :]
    _fill_cache(k_cache, rows, block_size, nope_dim, rope_dim, scale_slots)

    seq_lens = torch.full((batch,), seq_len, device=device, dtype=torch.int32)
    gather_lens = torch.full((batch,), gather_len, device=device, dtype=torch.int32)
    block_table = torch.arange(num_blocks, device=device, dtype=torch.int32).view(
        batch, blocks_per_seq
    )
    flaggems_vllm.dequantize_and_gather_k_cache(
        out,
        k_cache,
        seq_lens,
        gather_lens,
        block_table,
        block_size,
        rope_dim=rope_dim,
        nope_dim=nope_dim,
        scale_slots=scale_slots,
    )

    fg_testing.assert_close(out, expected, dtype=torch.bfloat16, equal_nan=True)


def _kernel_tuner():
    """Return the tuner that owns the kernel's configs."""
    module = importlib.import_module(
        "flaggems_vllm.ops.deepseek_v4_attention_dequantize_and_gather_k_cache"
    )
    return module._dequantize_and_gather_k_cache_kernel


@pytest.mark.parametrize(
    ("batch", "seq_len", "gather_len", "block_size", "nope_dim", "rope_dim"),
    [
        (1, 6, 3, 4, 64, 16),
        (2, 12, 5, 64, 448, 64),
        # gather_len above the legacy fixed grid of 128 workers
        (1, 2048, 512, 64, 448, 64),
        (1, 2048, 2048, 64, 448, 64),
    ],
)
@pytest.mark.skipif(
    not _OP_RUNS,
    reason="requires a backend able to run this operator",
)
def test_dequantize_and_gather_k_cache_accuracy(
    batch, seq_len, gather_len, block_size, nope_dim, rope_dim
):
    _check_gather(batch, seq_len, gather_len, block_size, nope_dim, rope_dim)


@pytest.mark.skipif(
    not _OP_RUNS,
    reason="requires a backend able to run this operator",
)
def test_dequantize_and_gather_k_cache_wide_num_workers():
    """Every gathered token must be written for any tuned num_workers.

    The launcher has to derive the grid from the tuner's meta-parameters. With
    the grid pinned to a constant 128 while ``num_workers`` is larger, only the
    tokens ``{w + k * num_workers}`` for ``w < 128`` are written, so everything
    from 128 up to ``gather_len - 1`` is skipped.
    """
    entry = _kernel_tuner()
    tuner = entry.fn
    saved_configs = tuner.configs
    # ``num_workers`` is not part of the entry key, so a compiled kernel from an
    # earlier case would be reused and the injected config would never be read.
    saved_caches = [dict(cache) for cache in entry.kernel_cache]
    try:
        tuner.configs = [triton.Config({"num_workers": 512})]
        for cache in entry.kernel_cache:
            cache.clear()
        _check_gather(1, 2048, 2048, 64, 448, 64, init_nan=True)
    finally:
        tuner.configs = saved_configs
        for cache, saved in zip(entry.kernel_cache, saved_caches):
            cache.clear()
            cache.update(saved)


def _gather_module():
    return importlib.import_module(
        "flaggems_vllm.ops.deepseek_v4_attention_dequantize_and_gather_k_cache"
    )


class _PinnedConfigKernel:
    """Stands in for the tuned kernel and launches the JIT function with one config."""

    def __init__(self, jit_fn, config):
        self.jit_fn = jit_fn
        self.config = config

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            resolved = grid(dict(self.config.kwargs)) if callable(grid) else grid
            return self.jit_fn[resolved](*args, **kwargs, **self.config.all_kwargs())

        return launch


@pytest.mark.parametrize(
    ("batch", "seq_len", "gather_len"),
    [
        (1, 2048, 2048),  # many iterations per worker
        (2, 700, 300),  # ragged tail on every worker
        (3, 640, 5),  # fewer tokens than workers
        (4, 64, 1),
    ],
)
@pytest.mark.skipif(
    not _OP_RUNS,
    reason="requires a backend able to run this operator",
)
def test_dequantize_and_gather_k_cache_every_tuner_candidate(
    batch, seq_len, gather_len, monkeypatch
):
    """Each candidate the tuner may pick must write every gathered token."""
    module = _gather_module()
    configs = module._gather_configs()
    jit_fn = _kernel_tuner().fn.fn
    for config in configs:
        monkeypatch.setattr(
            module,
            "_dequantize_and_gather_k_cache_kernel",
            _PinnedConfigKernel(jit_fn, config),
        )
        _check_gather(batch, seq_len, gather_len, 64, 448, 64, init_nan=True)


@pytest.mark.skipif(
    not _OP_RUNS or not _HAS_VLLM_DEQUANTIZE_AND_GATHER_K_CACHE,
    reason="requires a vllm dequantize_and_gather_k_cache reference to compare against",
)
def test_dequantize_and_gather_k_cache_vllm_accuracy():
    device = flaggems_vllm.device
    batch = 2
    seq_len = 12
    gather_len = 5
    block_size = 64
    nope_dim = 448
    rope_dim = 64
    scale_slots = 8
    output_dim = nope_dim + rope_dim
    token_data_size = nope_dim + rope_dim * 2
    block_stride = block_size * token_data_size + block_size * scale_slots
    blocks_per_seq = (seq_len + block_size - 1) // block_size
    num_blocks = batch * blocks_per_seq
    k_cache = torch.zeros((num_blocks, block_stride), device=device, dtype=torch.uint8)
    expected_rows = torch.empty(
        (batch, gather_len, output_dim), device=device, dtype=torch.bfloat16
    )
    rows = {}
    for req in range(batch):
        start_pos = seq_len - gather_len
        for local_i in range(gather_len):
            pos = start_pos + local_i
            physical_block = req * blocks_per_seq + pos // block_size
            slot = physical_block * block_size + pos % block_size
            rows[slot] = expected_rows[req : req + 1, local_i : local_i + 1, :]
    _fill_cache(k_cache, rows, block_size, nope_dim, rope_dim, scale_slots)

    actual = torch.empty_like(expected_rows)
    expected = torch.empty_like(expected_rows)
    seq_lens = torch.full((batch,), seq_len, device=device, dtype=torch.int32)
    gather_lens = torch.full((batch,), gather_len, device=device, dtype=torch.int32)
    block_table = torch.arange(num_blocks, device=device, dtype=torch.int32).view(
        batch, blocks_per_seq
    )

    flaggems_vllm.dequantize_and_gather_k_cache(
        actual,
        k_cache,
        seq_lens,
        gather_lens,
        block_table,
        block_size,
        rope_dim=rope_dim,
        nope_dim=nope_dim,
        scale_slots=scale_slots,
    )
    vllm_dequantize_and_gather_k_cache(
        expected,
        k_cache,
        seq_lens,
        gather_lens,
        block_table,
        block_size,
        0,
    )

    fg_testing.assert_close(actual, expected, dtype=torch.bfloat16, equal_nan=True)


@pytest.mark.parametrize("layout", ["2d", "3d", "page_padding", "inner_stride"])
@pytest.mark.parametrize("block_size", [64, 256])
@pytest.mark.parametrize("gather_mode", ["suffix", "all", "empty"])
@pytest.mark.skipif(not _OP_RUNS, reason="requires an E4M3-casting backend")
def test_strided_gather_cached_call(layout, block_size, gather_mode):
    # Physical pages contain packed data followed by a scale plane, not
    # independent interleaved token records.
    batch, length, offset = 2, 513, 3
    nope, rope, scales = 448, 64, 8
    page_bytes = block_size * 584
    blocks_per_seq = (length + block_size - 1) // block_size
    pages = batch * blocks_per_seq
    values = (
        torch.arange(pages * block_size).reshape(pages, block_size, 1) % 17
    ).float() / 8
    fp8 = values.expand(pages, block_size, nope).to(torch.float8_e4m3fn)
    rope_values = (values + 1).expand(pages, block_size, rope).to(torch.bfloat16)
    raw = torch.zeros((pages, page_bytes), dtype=torch.uint8)
    payload = raw[:, : block_size * 576].view(pages, block_size, 576)
    payload[:, :, :nope] = fp8.view(torch.uint8)
    payload[:, :, nope:] = rope_values.view(torch.uint8)
    raw[:, block_size * 576 :] = 127
    if layout == "2d":
        cache = raw.to(flaggems_vllm.device)
    elif layout == "3d":
        cache = raw.view(pages, block_size, 584).to(flaggems_vllm.device)
    elif layout == "page_padding":
        storage = torch.zeros(
            (pages, page_bytes + 64), dtype=torch.uint8, device=flaggems_vllm.device
        )
        storage[:, :page_bytes].copy_(raw)
        cache = storage[:, :page_bytes].view(pages, block_size, 584)
    else:
        storage = torch.zeros(
            (pages, block_size, 1168), dtype=torch.uint8, device=flaggems_vllm.device
        )
        cache = storage[:, :, ::2]
        cache.copy_(raw.view(pages, block_size, 584))
    lens_cpu = torch.tensor([length, length - 3], dtype=torch.int32)
    gather_cpu = (
        None
        if gather_mode == "all"
        else torch.tensor(
            [129, 257] if gather_mode == "suffix" else [0, 0], dtype=torch.int32
        )
    )
    table_cpu = torch.arange(pages - 1, -1, -1, dtype=torch.int32).view(batch, -1)
    expected = torch.full((batch, length + offset, 528), -77, dtype=torch.bfloat16)
    rows = torch.cat((fp8.float().to(torch.bfloat16), rope_values), -1)
    for b in range(batch):
        count = int(lens_cpu[b]) if gather_cpu is None else int(gather_cpu[b])
        for i in range(count):
            pos = int(lens_cpu[b]) - count + i
            expected[b, offset + i, :512] = rows[
                table_cpu[b, pos // block_size], pos % block_size
            ]
    out = torch.empty_like(expected, device=flaggems_vllm.device)
    lens = lens_cpu.to(out.device)
    gather = None if gather_cpu is None else gather_cpu.to(out.device)
    table = table_cpu.to(out.device)
    kwargs = dict(nope_dim=nope, rope_dim=rope, scale_slots=scales)
    call = lambda: flaggems_vllm.dequantize_and_gather_k_cache(
        out, cache, lens, gather, table, block_size, offset, **kwargs
    )
    call()  # Tune first: earlier configs must not hide missed stores.
    out.fill_(-77)
    call()
    assert torch.equal(out.cpu().view(torch.uint8), expected.view(torch.uint8))
    if layout in ("2d", "3d", "page_padding"):
        from flaggems_vllm.ops.deepseek_v4_attention_dequantize_and_gather_k_cache import (
            _as_cache_2d,
        )

        flat = _as_cache_2d(cache)
        assert flat.data_ptr() == cache.data_ptr()
        assert flat.stride(0) == cache.stride(0)


@pytest.mark.parametrize("missing_configs", [None, []], ids=["none", "empty"])
@pytest.mark.parametrize("full_gather", [False, True], ids=["suffix", "full"])
def test_missing_tuning_config_preserves_capacity_keys_and_graph(
    monkeypatch, missing_configs, full_gather
):
    """The default config and metadata-only keys must work together."""
    module = importlib.import_module(
        "flaggems_vllm.ops.deepseek_v4_attention_dequantize_and_gather_k_cache"
    )
    original = module.runtime.get_tuned_config

    def get_config(name, *args, **kwargs):
        if name == "dequantize_and_gather_k_cache":
            return missing_configs
        return original(name, *args, **kwargs)

    monkeypatch.setattr(module.runtime, "get_tuned_config", get_config)
    name = "flaggems_vllm.ops._gather_missing_config_test"
    spec = importlib.util.spec_from_file_location(name, module.__file__)
    isolated = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, isolated)
    spec.loader.exec_module(isolated)
    assert isolated._DEFAULT_TUNE_CONFIGS[0].kwargs["num_workers"] == 128

    device = flaggems_vllm.device
    # One packed page: 64 FP8 values/token plus two scale slots, all values zero.
    # Include physical page padding to exercise the no-copy view as well.
    storage = torch.zeros((2, 64 * 66 + 64), dtype=torch.uint8, device=device)
    cache = storage[:, : 64 * 66].view(2, 64, 66)
    flat = isolated._as_cache_2d(cache)
    assert flat.data_ptr() == cache.data_ptr()
    assert flat.stride(0) == cache.stride(0)
    lens = torch.tensor([3], dtype=torch.int32, device=device)
    gather = None if full_gather else lens.clone()
    table = torch.tensor([[1]], dtype=torch.int32, device=device)
    output = torch.full((1, 6, 64), -77, dtype=torch.bfloat16, device=device)

    def run():
        isolated.dequantize_and_gather_k_cache(
            output,
            cache,
            lens,
            gather,
            table,
            64,
            1,
            rope_dim=0,
            nope_dim=64,
            scale_slots=2,
        )

    run()
    flaggems_vllm.runtime.torch_device_fn.synchronize()
    graph = flaggems_vllm.runtime.torch_device_fn.CUDAGraph()
    with flaggems_vllm.runtime.torch_device_fn.graph(graph):
        run()
    for count in (1, 3, 0):
        lens.fill_(count)
        if gather is not None:
            gather.fill_(count)
        output.fill_(-77)
        graph.replay()
        flaggems_vllm.runtime.torch_device_fn.synchronize()
        expected = torch.full((1, 6, 64), -77, dtype=torch.bfloat16)
        expected[:, 1 : 1 + count] = 0
        assert torch.equal(output.cpu(), expected)
