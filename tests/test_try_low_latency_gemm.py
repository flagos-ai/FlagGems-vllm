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

"""Frozen coverage of try_low_latency_gemm.

The operator applies exactly where vLLM 0.32.0 applies. Two tests compare that
scope, and the outputs, with the installed vLLM and skip when it is missing.
"""

import importlib

import pytest
import torch
import triton

import flaggems_vllm
from flaggems_vllm import runtime
from flaggems_vllm.utils.device_info import get_device_capability
from flaggems_vllm.utils.libentry import CachedLauncher

from .conftest import QUICK_MODE

OP = flaggems_vllm.try_low_latency_gemm
OP_MODULE = importlib.import_module("flaggems_vllm.ops.try_low_latency_gemm")
VLLM_MODULE = "vllm.models.kimi_k3.nvidia.low_latency_gemm"

# The output is BF16 rounded from an FP32 accumulation whose order differs from
# the reference, so it may differ by one BF16 unit in the last place. That unit
# is between 2**-8 and 2**-7 of the value, which rtol = 2**-7 admits.
TOLERANCE = dict(rtol=2**-7, atol=0.05)
# The three dispatch tables of vLLM 0.32.0, by the GPU they were measured on.
TABLES = {
    "sm90": OP_MODULE._TABLE_SM90,
    "sm100": OP_MODULE._TABLE_SM100,
    "sm103": OP_MODULE._TABLE_SM103,
}
# Every binding the three tables register: the table, N, K, the token count,
# and whether a residual is added.
BINDINGS = [
    (name, n, k, m, False)
    for name, table in TABLES.items()
    for (n, k), (cute, dsv3, _) in sorted(table.items())
    for m in sorted(cute | dsv3)
] + [
    (name, n, k, m, True)
    for name, table in TABLES.items()
    for (n, k), (_, _, residual) in sorted(table.items())
    for m in sorted(residual)
]
# Shapes and token counts of --quick: one of each kind of shape, and the only
# shape with a residual config.
QUICK_SHAPES = (
    (3072, 128),
    (2304, 1536),
    (1536, 7168),
    (6288, 7168),
    (7168, 3584),
)
QUICK_TOKENS = (1, 3, 16)


def _bindings():
    if not QUICK_MODE:
        return BINDINGS
    return [
        binding
        for binding in BINDINGS
        if binding[1:3] in QUICK_SHAPES and (binding[3] in QUICK_TOKENS or binding[4])
    ]


def _reference(x, weight):
    """FP32 product of the BF16 inputs on the device, with TF32 off."""
    matmul = runtime.torch_backend_device.matmul
    saved = matmul.allow_tf32
    matmul.allow_tf32 = False
    try:
        return x.float() @ weight.float().t()
    finally:
        matmul.allow_tf32 = saved


def _bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).clone()


def _check(x, weight, residual=None):
    """Run the operator and check the result against the FP32 reference."""
    inputs = [x, weight] if residual is None else [x, weight, residual]
    snapshots = [_bytes(value) for value in inputs]
    result = OP(x, weight, residual)
    assert isinstance(
        result, torch.Tensor
    ), "vLLM applies here, so the result is a tensor"
    assert result.shape == (x.shape[0], weight.shape[0])
    assert result.dtype == torch.bfloat16
    assert result.device == x.device
    assert result.is_contiguous()
    for value in inputs:
        assert result.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
    expected = _reference(x, weight)
    if residual is not None:
        expected += residual.float()
    torch.testing.assert_close(result.float(), expected, **TOLERANCE)
    for value, before in zip(inputs, snapshots):
        assert torch.equal(_bytes(value), before), "an input was modified"
    return result


@pytest.fixture
def device():
    if flaggems_vllm.device in ("cpu", "meta"):
        pytest.skip("try_low_latency_gemm needs an accelerator device")
    return torch.device(flaggems_vllm.device)


@pytest.fixture
def vllm():
    try:
        return importlib.import_module(VLLM_MODULE)
    except Exception as exc:
        pytest.skip(f"installed vLLM does not provide {VLLM_MODULE}: {exc}")


def _use_table(monkeypatch, name):
    """Run the operator with one table, whatever the device reports."""
    monkeypatch.setattr(OP_MODULE, "_low_latency_table", lambda: TABLES[name])


@pytest.fixture
def sm90(monkeypatch):
    """The SM90 table, the one of H100 and H800."""
    _use_table(monkeypatch, "sm90")


@pytest.fixture
def sm103(monkeypatch):
    """The SM103 table, the only one with residual configs."""
    _use_table(monkeypatch, "sm103")


@pytest.fixture(params=["slim", "tiled"])
def single_config(request):
    """Leave the kernel one config of the requested path, so that the tests do
    not pay for autotuning and each path is checked on its own.

    The autotuner only runs when it has more than one candidate. BLOCK_K = 128
    divides the K of every projection, and so do BLOCK_N = 4 and 16 the N.
    With one candidate the pruning is switched off: at the largest token
    counts the slim config keeps more accumulators per thread than the pruning
    allows, which costs time and nothing else.
    """
    slim = request.param == "slim"
    block_n = 4 if slim else 16
    tuner = OP_MODULE.try_low_latency_gemm_kernel.fn
    saved = tuner.configs
    single = [
        config
        for config in saved
        if config.kwargs["SLIM"] == int(slim)
        and (config.kwargs["BLOCK_N"], config.kwargs["BLOCK_K"]) == (block_n, 128)
    ]
    assert single, "no candidate of this path with BLOCK_K = 128"
    tuner.configs = single[:1]
    prune = tuner.early_config_prune
    tuner.early_config_prune = None
    yield
    tuner.configs = saved
    tuner.early_config_prune = prune


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize("table,n,k,m,residual", _bindings())
def test_try_low_latency_gemm_bindings(
    table, n, k, m, residual, device, single_config, monkeypatch
):
    # Every binding that vLLM 0.32.0 registers in one of its tables.
    _use_table(monkeypatch, table)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    add = None
    if residual:
        add = torch.randn((m, n), dtype=torch.bfloat16, device=device)
    _check(x, weight, add)


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_table_of_the_device(device, vllm):
    # The table is picked by the compute capability, as vLLM does.
    table = OP_MODULE._low_latency_table()
    assert table is OP_MODULE._TABLES.get(get_device_capability())
    vllm_table = vllm._low_latency_table()
    assert set(table or {}) == set(vllm_table or {})


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_applies_where_vllm_applies(
    device, single_config, vllm, monkeypatch
):
    # For every table, every shape and every token count from 1 to 16, with and
    # without a residual: the operator answers exactly where vLLM 0.32.0
    # selects a backend.
    vllm_tables = {
        "sm103": vllm.KIMI_K3_PROJECTIONS,
        "sm100": vllm.KIMI_K3_PROJECTIONS_SM100,
        "sm90": vllm.KIMI_K3_PROJECTIONS_SM90,
    }
    shapes = sorted(set().union(*vllm_tables.values()))
    assert set().union(*TABLES.values()) == set(shapes)
    checked = 0
    for name, vllm_table in vllm_tables.items():
        _use_table(monkeypatch, name)
        assert set(TABLES[name]) == set(vllm_table)
        for n, k in shapes:
            spec = vllm_table.get((n, k))
            if spec is not None:
                cute, dsv3, residual = TABLES[name][(n, k)]
                assert cute == {tokens for tokens, _ in spec.cute_configs}
                assert dsv3 == set(spec.dsv3_tokens)
                assert residual == {tokens for tokens, _ in spec.residual_configs}
            weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
            for m in range(1, 17):
                x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
                add = torch.randn((m, n), dtype=torch.bfloat16, device=device)
                for with_residual in (False, True):
                    expected = spec is not None and (
                        vllm._backend_for(spec, m, has_residual=with_residual)
                        is not None
                    )
                    result = OP(x, weight, add if with_residual else None)
                    assert (result is not None) == expected, (
                        name,
                        n,
                        k,
                        m,
                        with_residual,
                    )
                    checked += 1
    assert checked > 0


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_agrees_with_vllm_native(device, single_config, vllm):
    # On this GPU, wherever vLLM answers, the two results agree.
    native = vllm.try_low_latency_gemm
    served = 0
    for (n, k), spec in sorted(vllm._low_latency_table().items()):
        if QUICK_MODE and (n, k) not in QUICK_SHAPES:
            continue
        tokens = sorted(set(spec.dsv3_tokens) | {t for t, _ in spec.cute_configs})
        for m in tokens:
            if QUICK_MODE and m not in QUICK_TOKENS:
                continue
            x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
            weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
            expected = native(x, weight)
            if expected is None:
                # vLLM falls back to its regular linear layer here, for a
                # reason of its own such as a backend it could not build.
                continue
            served += 1
            assert expected.shape == (m, n) and expected.dtype == torch.bfloat16
            actual = _check(x, weight)
            torch.testing.assert_close(actual.float(), expected.float(), **TOLERANCE)
    assert served > 0, "none of vLLM's tables covers this GPU"


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize(
    "case",
    [
        "x_fp16",
        "weight_fp16",
        "x_fp32",
        "no_tokens",
        "token_count_past_the_table",
        "shape_not_in_the_table",
        "x_rank_3",
        "weight_rank_3",
        "weight_rank_1",
        "k_mismatch",
        "weight_transposed",
        "x_transposed",
        "x_row_stride_not_multiple_of_8",
        "x_row_padded",
        "x_on_cpu",
        "weight_on_cpu",
        "meta_device",
    ],
)
def test_try_low_latency_gemm_not_applicable(case, device, sm90):
    # (1536, 7168) takes the token counts 1 to 16 in the SM90 table, so only
    # the changed argument keeps the operator from applying.
    def bf16(*shape, device=device):
        return torch.randn(shape, dtype=torch.bfloat16, device=device)

    x = bf16(4, 7168)
    weight = bf16(1536, 7168)
    if case == "x_fp16":
        x = x.to(torch.float16)
    elif case == "weight_fp16":
        weight = weight.to(torch.float16)
    elif case == "x_fp32":
        x = x.to(torch.float32)
    elif case == "no_tokens":
        x = x[:0]
    elif case == "token_count_past_the_table":
        # The SM90 table registers (6288, 7168) up to three tokens.
        x, weight = bf16(4, 7168), bf16(6288, 7168)
    elif case == "shape_not_in_the_table":
        # (8448, 7168) is in the tables of SM100 and SM103 only.
        x, weight = bf16(4, 7168), bf16(8448, 7168)
    elif case == "x_rank_3":
        x = x.unsqueeze(0)
    elif case == "weight_rank_3":
        weight = weight.unsqueeze(0)
    elif case == "weight_rank_1":
        weight = weight[0]
    elif case == "k_mismatch":
        weight = bf16(1536, 1536)
    elif case == "weight_transposed":
        weight = bf16(7168, 1536).t()
    elif case == "x_transposed":
        x = bf16(7168, 4).t()
    elif case == "x_row_stride_not_multiple_of_8":
        x = bf16(4, 7168 + 4)[:, :7168]
    elif case == "x_row_padded":
        x = bf16(4, 7168 + 8)[:, :7168]
    elif case == "x_on_cpu":
        x, weight = x.cpu(), weight.cpu()
    elif case == "weight_on_cpu":
        weight = weight.cpu()
    elif case == "meta_device":
        x = torch.empty((4, 7168), dtype=torch.bfloat16, device="meta")
        weight = torch.empty((1536, 7168), dtype=torch.bfloat16, device="meta")
    assert OP(x, weight) is None, case


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_without_a_table(device, monkeypatch):
    # A device whose compute capability has no table in vLLM gets None.
    monkeypatch.setattr(OP_MODULE, "_low_latency_table", lambda: None)
    x = torch.randn((4, 7168), dtype=torch.bfloat16, device=device)
    weight = torch.randn((1536, 7168), dtype=torch.bfloat16, device=device)
    assert OP(x, weight) is None


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_residual_needs_a_config(device, sm103):
    # Only the SM103 table registers residual configs, for (7168, 3584) up to
    # four tokens. Any other call with a residual is None, and so is every
    # such call under the two other tables.
    x = torch.randn((2, 7168), dtype=torch.bfloat16, device=device)
    weight = torch.randn((1536, 7168), dtype=torch.bfloat16, device=device)
    add = torch.randn((2, 1536), dtype=torch.bfloat16, device=device)
    assert OP(x, weight, add) is None

    x = torch.randn((2, 3584), dtype=torch.bfloat16, device=device)
    weight = torch.randn((7168, 3584), dtype=torch.bfloat16, device=device)
    add = torch.randn((2, 7168), dtype=torch.bfloat16, device=device)
    assert isinstance(OP(x, weight, add), torch.Tensor)
    x = torch.randn((5, 3584), dtype=torch.bfloat16, device=device)
    assert OP(x, weight, add[:5]) is None


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize(
    "case",
    [
        "shape_m",
        "shape_n",
        "rank_3",
        "fp16",
        "not_contiguous",
        "on_cpu",
        "x_row_padded",
    ],
)
def test_try_low_latency_gemm_residual_not_applicable(case, device, sm103):
    def bf16(*shape, device=device):
        return torch.randn(shape, dtype=torch.bfloat16, device=device)

    n, k, m = 7168, 3584, 2
    x = bf16(m, k)
    weight = bf16(n, k)
    residual = bf16(m, n)
    if case == "shape_m":
        residual = bf16(m + 1, n)
    elif case == "shape_n":
        residual = bf16(m, n + 8)
    elif case == "rank_3":
        residual = residual.unsqueeze(0)
    elif case == "fp16":
        residual = residual.to(torch.float16)
    elif case == "not_contiguous":
        residual = bf16(n, m).t()
    elif case == "on_cpu":
        residual = residual.cpu()
    elif case == "x_row_padded":
        x = bf16(m, k + 8)[:, :k]
    assert OP(x, weight, residual) is None, case


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize("num_tokens", range(1, 17))
def test_try_low_latency_gemm_row_groups(num_tokens):
    # The rows of x in groups for the slim path. A power of two below 8 has
    # no groups: its padded rows are exact and fit one group. 8 and 16 split
    # in two halves. Any other count splits into powers of two that add up to
    # it. The two counts that cannot split this way, 14 and 15, fall back to
    # the padded rows.
    padded = 1 << (num_tokens - 1).bit_length()
    first, second, single = OP_MODULE._row_groups(num_tokens, padded)
    groups = [first, second, 1 if single else 0]
    if num_tokens in (14, 15):
        assert groups == [0, 0, 0]
        assert OP_MODULE._slim_rows(num_tokens) == padded
    elif num_tokens == padded and num_tokens < 8:
        assert groups == [0, 0, 0]
        assert OP_MODULE._slim_rows(num_tokens) == num_tokens
    else:
        assert all(size & (size - 1) == 0 for size in groups)
        assert max(groups) <= 8
        assert sum(groups) == num_tokens
        assert OP_MODULE._slim_rows(num_tokens) == num_tokens


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize("m", [3, 4, 5, 6, 7, 12, 14, 15])
def test_try_low_latency_gemm_exact_integers(device, sm103, single_config, m):
    # Small integers are exact in BF16, their products and sums are exact in
    # FP32, and so is the rounded result: any indexing slip shows up, in the
    # groups of rows as in the padded ones.
    n, k = 1536, 128
    x = torch.randint(-4, 5, (m, k), device=device).to(torch.bfloat16)
    weight = torch.randint(-4, 5, (n, k), device=device).to(torch.bfloat16)
    result = OP(x, weight)
    expected = (x.float() @ weight.float().t()).to(torch.bfloat16)
    assert torch.equal(result, expected)


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_single_token_row_stride(device, sm90, single_config):
    # With one token the row stride of x takes no part in addressing, so x may
    # be a column slice of a wider buffer. vLLM accepts this as well.
    n, k = 7168, 1536
    parent = torch.randn((1, 2 * k), dtype=torch.bfloat16, device=device)
    x = parent[:, k:]
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    assert x.stride(0) == 2 * k
    _check(x, weight)


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize("stages", [3, 4, 5])
@pytest.mark.parametrize(
    "n,k,m,residual",
    [
        (1536, 7168, 5, False),
        (1536, 7168, 6, False),
        (1536, 7168, 7, False),
        (1536, 7168, 8, False),
        (2304, 1536, 6, False),
        (7168, 3584, 3, True),
    ],
)
def test_try_low_latency_gemm_exact_rows_wide_steps(device, n, k, m, residual, stages):
    # The slim configs with 512-wide steps and 4 warps are the fastest from 5
    # to 8 tokens on the shapes of K 7168, and only the autotuner picks them:
    # the single-config fixture keeps BLOCK_K = 128. Launched directly here,
    # with the rows of x in groups, and with a residual on the last binding.
    kernel = OP_MODULE.try_low_latency_gemm_kernel.jit_function
    padded_rows = 1 << (m - 1).bit_length()
    first, second, single = OP_MODULE._row_groups(m, padded_rows)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    add = torch.randn((m, n), dtype=torch.bfloat16, device=device) if residual else None
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    with runtime.torch_device_fn.device(device):
        kernel[(n // 4,)](
            x,
            weight,
            out if add is None else add,
            out,
            n,
            k,
            m,
            SLIM=True,
            FIRST_ROWS=first,
            SECOND_ROWS=second,
            SINGLE_ROW=single,
            NUM_ROWS=padded_rows,
            BLOCK_N=4,
            BLOCK_K=512,
            STAGES=stages,
            EVICT_WEIGHT=OP_MODULE._EVICT_WEIGHT,
            HAS_RESIDUAL=residual,
            num_warps=4,
            num_stages=stages,
        )
    runtime.torch_device_fn.synchronize()
    expected = _reference(x, weight)
    if add is not None:
        expected += add.float()
    torch.testing.assert_close(out.float(), expected, **TOLERANCE)


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_batch_invariant(device, sm90, monkeypatch):
    x = torch.randn((4, 7168), dtype=torch.bfloat16, device=device)
    weight = torch.randn((1536, 7168), dtype=torch.bfloat16, device=device)
    assert OP(x, weight) is not None
    monkeypatch.setattr(OP_MODULE, "_BATCH_INVARIANT", True)
    assert OP(x, weight) is None


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize("bad_argument", [0, 1, 2])
def test_try_low_latency_gemm_non_tensor(bad_argument, device, sm103):
    inputs = [
        torch.empty((2, 3584), dtype=torch.bfloat16, device=device),
        torch.empty((7168, 3584), dtype=torch.bfloat16, device=device),
        None,
    ]
    inputs[bad_argument] = 1.0
    with pytest.raises(TypeError):
        OP(*inputs)


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize("n,k,m", [(3072, 7168, 1), (1536, 7168, 4), (1536, 7168, 16)])
def test_try_low_latency_gemm_autotunes(n, k, m, device, sm90):
    # The full candidate list goes through the autotuner, for both paths.
    # 7168 = 1024 * 7 and both N are multiples of 32, so the pruning leaves
    # several configs of each path.
    tuner = OP_MODULE.try_low_latency_gemm_kernel.fn
    assert len(tuner.configs) > 1
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    _check(x, weight)
    assert tuner.best_config in tuner.configs
    assert n % tuner.best_config.kwargs["BLOCK_N"] == 0
    assert k % tuner.best_config.kwargs["BLOCK_K"] == 0


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_scores_both_measurements(monkeypatch):
    # A config is scored by the mean of its two medians, with the L2 flushed
    # before every call and back to back. The other two values are the smaller
    # and the larger median.
    measurements = []

    def flushed(kernel_call, warmup, rep, quantiles):
        measurements.append(("flushed", kernel_call))
        return [10.0, 9.0, 11.0]

    def back_to_back(kernel_call, rep, quantiles):
        measurements.append(("back to back", kernel_call))
        return [6.0, 5.9, 6.1]

    monkeypatch.setattr(triton.testing, "do_bench", flushed)
    monkeypatch.setattr(triton.testing, "do_bench_cudagraph", back_to_back)
    kernel_call = lambda: None
    score = OP_MODULE._bench_config(kernel_call, [0.5, 0.2, 0.8])
    assert score == [8.0, 6.0, 10.0]
    assert [name for name, _ in measurements] == ["flushed", "back to back"]
    assert all(call is kernel_call for _, call in measurements)
    # The tuner of the kernel is given the function on NVIDIA.
    tuner = OP_MODULE.try_low_latency_gemm_kernel.fn
    if runtime.device.vendor_name == "nvidia":
        assert tuner.do_bench is OP_MODULE._bench_config
    else:
        assert tuner.do_bench is not OP_MODULE._bench_config


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_programmatic_launch(device):
    # Programmatic dependent launch needs NVIDIA, Hopper or newer, and the two
    # instructions. Anywhere else it is off, and then no launch option is set.
    able = (
        runtime.device.vendor_name == "nvidia"
        and get_device_capability()[0] >= 9
        and OP_MODULE.gdc_wait is not None
    )
    if not able:
        assert not OP_MODULE._PDL
    assert OP_MODULE._LAUNCH_OPTIONS == ({"launch_pdl": True} if OP_MODULE._PDL else {})
    assert "PDL" not in OP_MODULE.try_low_latency_gemm_kernel.arg_names
    assert OP_MODULE._KERNEL_PDL.value == OP_MODULE._PDL


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_waits_for_the_previous_kernel(
    device, sm90, single_config
):
    # The kernel is launched while the previous one on the stream is still
    # running. It reads x only after that one has written it.
    n, k, m = 6288, 7168, 3
    x = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    results, inputs = [], []
    for _ in range(20):
        x.normal_()
        results.append(OP(x, weight))
        inputs.append(x.clone())
    runtime.torch_device_fn.synchronize()
    for result, value in zip(results, inputs):
        torch.testing.assert_close(
            result.float(), _reference(value, weight), **TOLERANCE
        )


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_in_a_cuda_graph(device, sm90, single_config):
    # vLLM's decode runs under CUDA graphs. The operator is captured after it
    # is warm, and the replay follows new inputs.
    if runtime.device.vendor_name != "nvidia":
        pytest.skip("CUDA graphs are taken on NVIDIA only here")
    n, k, m = 1536, 7168, 3
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    for _ in range(3):
        OP(x, weight)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        OP(x, weight)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = OP(x, weight)
    x.normal_()
    weight.normal_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out.float(), _reference(x, weight), **TOLERANCE)


def _direct_launch_taken():
    """The launcher, emptied, or a skip where it does not launch directly."""
    fast = OP_MODULE._fast_launch
    if not fast.enabled:
        pytest.skip("the direct launch is not taken on this backend")
    # Earlier tests may have launched with the same key. Start over, so that
    # the first call of each test here takes the normal path.
    fast._entries.clear()
    return fast


# Bindings for the launcher: valid ones of two tables, with and without a
# residual, the last one with three tokens.
LAUNCH_BINDINGS = [
    ("sm90", 1536, 7168, 1, False),
    ("sm90", 2304, 1536, 4, False),
    ("sm90", 7168, 8448, 2, False),
    ("sm90", 3072, 128, 9, False),
    ("sm103", 7168, 3584, 2, False),
    ("sm103", 7168, 3584, 2, True),
    ("sm103", 7168, 3584, 3, True),
]


@pytest.mark.try_low_latency_gemm
@pytest.mark.parametrize("table,n,k,m,residual", LAUNCH_BINDINGS)
def test_try_low_latency_gemm_repeated_call_launches_directly(
    table, n, k, m, residual, device, monkeypatch
):
    # The first call of a launch key takes the normal path, a repeated call
    # launches the compiled kernel directly. Both results are checked, and on
    # the same inputs they are equal bit for bit.
    _use_table(monkeypatch, table)
    fast = _direct_launch_taken()
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    add = (
        None
        if not residual
        else torch.randn((m, n), dtype=torch.bfloat16, device=device)
    )
    launches = fast.launches
    first = _check(x, weight, add)
    assert fast.launches == launches
    second = _check(x, weight, add)
    assert fast.launches == launches + 1
    assert torch.equal(first, second)


@pytest.mark.try_low_latency_gemm
def test_cached_launcher_keeps_launch_options(device, single_config):
    # A launch option shapes the compiled kernel and belongs in the key. The
    # first call with an option takes the normal path and hands it over; a
    # later call with the same key launches directly. A keyword argument that
    # changed under the same key is left to the normal path.
    if not OP_MODULE._PDL:
        pytest.skip("needs programmatic dependent launch")
    if not OP_MODULE._fast_launch.enabled:
        pytest.skip("the direct launch is not taken on this backend")
    fast = CachedLauncher(OP_MODULE.try_low_latency_gemm_kernel)
    n, k, m = 1536, 7168, 4
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    args = (x, weight, out, out, n, k, m)
    kwargs = {
        "FIRST_ROWS": 0,
        "SECOND_ROWS": 0,
        "SINGLE_ROW": False,
        "NUM_ROWS": 4,
        "EVICT_WEIGHT": True,
        "HAS_RESIDUAL": False,
    }
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]),)
    off, on = {"launch_pdl": False}, {"launch_pdl": True}

    assert fast("off", grid, *args, options=off, **kwargs)
    assert fast("off", grid, *args, options=off, **kwargs)
    assert fast.launches == 1 and len(fast._entries) == 1
    assert fast("on", grid, *args, options=on, **kwargs)
    assert fast.launches == 1 and len(fast._entries) == 2
    assert fast("on", grid, *args, options=on, **kwargs)
    assert fast.launches == 2
    # The option reached the compile: the two entries hold different kernels.
    assert fast._entries["on"].function != fast._entries["off"].function
    assert not fast("on", grid, *args, options=on, **dict(kwargs, NUM_ROWS=8))
    assert fast.launches == 2
    runtime.torch_device_fn.synchronize()
    torch.testing.assert_close(out.float(), _reference(x, weight), **TOLERANCE)


@pytest.mark.try_low_latency_gemm
def test_cached_launcher_launches_by_key(device, single_config):
    # launch() is the short form for a key that __call__ has seen: the
    # addresses of the tensors and the device, nothing else. It answers False
    # for a key it has not seen, for another device, and while a tool watches
    # kernel launches.
    if not OP_MODULE._fast_launch.enabled:
        pytest.skip("the direct launch is not taken on this backend")
    fast = CachedLauncher(OP_MODULE.try_low_latency_gemm_kernel)
    n, k, m = 1536, 7168, 4
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    kwargs = {
        "FIRST_ROWS": 0,
        "SECOND_ROWS": 0,
        "SINGLE_ROW": False,
        "NUM_ROWS": 4,
        "EVICT_WEIGHT": True,
        "HAS_RESIDUAL": False,
    }
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]),)
    alignment = OP_MODULE._ALIGNMENT
    addresses = (
        x.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        out.data_ptr(),
        n,
        k,
        m,
    )
    key = (
        n,
        k,
        m,
        False,
        x.device.index,
        addresses[0] % alignment,
        addresses[1] % alignment,
        addresses[3] % alignment,
        addresses[3] % alignment,
    )

    assert not fast.launch(key, x.device.index, *addresses)
    assert fast(key, grid, x, weight, out, out, n, k, m, **kwargs)
    out.zero_()
    assert fast.launch(key, x.device.index, *addresses)
    torch.testing.assert_close(out.float(), _reference(x, weight), **TOLERANCE)
    assert not fast.launch((n, k, 3, False) + key[4:], x.device.index, *addresses)
    assert not fast.launch(key, x.device.index + 1, *addresses)
    knobs = pytest.importorskip("triton.knobs")
    chain = knobs.runtime.launch_enter_hook
    seen = []
    chain.add(seen.append)
    try:
        assert not fast.launch(key, x.device.index, *addresses)
    finally:
        chain.remove(seen.append)
    assert fast.launches == 1


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_unaligned_x_is_its_own_launch_key(device, sm90):
    # Triton compiles a kernel for each pattern of 16-byte aligned and unaligned
    # tensor addresses. An x two bytes past a 16-byte boundary is such a pattern.
    fast = _direct_launch_taken()
    n, k = 1536, 7168
    buffer = torch.randn(k + 8, dtype=torch.bfloat16, device=device)
    x = buffer[1 : k + 1].view(1, k)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    assert x.data_ptr() % OP_MODULE._ALIGNMENT != 0
    launches = fast.launches
    expected = _check(x, weight)
    assert fast.launches == launches
    assert torch.equal(_check(x, weight), expected)
    assert fast.launches == launches + 1


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_residue_changes_launch_key(device, sm103):
    # With and without a residual are different launch keys: the kernel reads
    # a different constexpr argument.
    fast = _direct_launch_taken()
    n, k, m = 7168, 3584, 2
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    add = torch.randn((m, n), dtype=torch.bfloat16, device=device)
    _check(x, weight)
    _check(x, weight, add)
    launches = fast.launches
    without = _check(x, weight)
    with_residual = _check(x, weight, add)
    assert fast.launches == launches + 2
    torch.testing.assert_close(
        with_residual.float(), without.float() + add.float(), rtol=2**-7, atol=0.1
    )


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_launch_hook_takes_the_normal_path(device, sm90):
    # While a tool is registered to see kernel launches, every launch goes
    # through the normal path, which hands the tool its launch metadata.
    fast = _direct_launch_taken()
    knobs = pytest.importorskip("triton.knobs")
    chain = knobs.runtime.launch_enter_hook
    n, k, m = 1536, 7168, 4
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    # Warm the key first: tuning launches the kernel many times.
    _check(x, weight)
    seen = []
    chain.add(seen.append)
    try:
        launches = fast.launches
        _check(x, weight)
        _check(x, weight)
    finally:
        chain.remove(seen.append)
    assert fast.launches == launches
    # Each of the two launches reached the hook with its metadata.
    assert len(seen) == 2
    assert all(metadata is not None for metadata in seen)


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm_without_the_direct_launch(device, sm90, monkeypatch):
    monkeypatch.setattr(OP_MODULE._fast_launch, "enabled", False)
    n, k, m = 1536, 7168, 4
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    launches = OP_MODULE._fast_launch.launches
    first = _check(x, weight)
    assert torch.equal(_check(x, weight), first)
    assert OP_MODULE._fast_launch.launches == launches
