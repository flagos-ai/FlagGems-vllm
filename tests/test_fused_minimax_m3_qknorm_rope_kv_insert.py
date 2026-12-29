# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flaggems_vllm
from benchmark import test_fused_minimax_m3_qknorm_rope_kv_insert as minimax_bench

pytestmark = [
    pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert,
    pytest.mark.skipif(
        flaggems_vllm.device not in ("cuda", "npu", "musa")
        and flaggems_vllm.vendor_name != "enflame",
        reason="CUDA, Ascend NPU or MUSA required",
    ),
]


@pytest.mark.parametrize("tokens", [0, 1, 7, 32])
@pytest.mark.parametrize("rotary", [8, 64, 128])
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("gather", [False, True])
def test_fused_minimax_m3_cache(tokens, rotary, fp8, gather):
    device = flaggems_vllm.device
    if device == "npu" and fp8:
        pytest.skip("Ascend MiniMax supports BF16 KV cache only")
    torch.manual_seed(37)
    nq, nkv, niq = 4, 2, 2
    heads = nq + 2 * nkv + niq + 1
    qkv = torch.randn((tokens, heads * 128), device=device, dtype=torch.bfloat16)
    original = qkv.view(tokens, heads, 128).clone()
    weights = [
        torch.randn((128,), device=device, dtype=torch.bfloat16) * 0.1 for _ in range(4)
    ]
    cs = torch.randn((128, rotary), device=device, dtype=torch.bfloat16) * 0.25
    pos = torch.arange(tokens, device=device, dtype=torch.int64)
    slots = pos.clone()
    index_slots = pos.flip(0).contiguous()
    if tokens > 1:
        slots[1] = -1
        index_slots[1] = -1
    cache = torch.full(
        (4, 2, 16, nkv, 128),
        11,
        device=device,
        dtype=torch.uint8 if fp8 else torch.bfloat16,
    )
    index = torch.full((64, 128), 11, device=device, dtype=torch.bfloat16)
    qout = (
        torch.empty((tokens, nq, 128), device=device, dtype=torch.bfloat16)
        if gather
        else None
    )
    iqout = (
        torch.empty((tokens, niq, 128), device=device, dtype=torch.bfloat16)
        if gather
        else None
    )
    flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(
        qkv,
        *weights[:2],
        cs,
        pos,
        nq,
        nkv,
        rotary,
        1e-6,
        *weights[2:],
        niq,
        slots,
        index_slots,
        cache,
        index,
        16,
        qout,
        iqout,
        "fp8_e4m3" if fp8 else "auto",
    )
    expected = original.float().clone()
    for start, end, w in [
        (0, nq, weights[0]),
        (nq, nq + nkv, weights[1]),
        (nq + 2 * nkv, nq + 2 * nkv + niq, weights[2]),
        (heads - 1, heads, weights[3]),
    ]:
        expected[:, start:end] = minimax_bench.literal_norm_rope(
            original[:, start:end], w, cs, pos, rotary
        )
    rounded = expected.bfloat16()
    actual = qkv.view(tokens, heads, 128)
    if gather:
        torch.testing.assert_close(qout, rounded[:, :nq], atol=0.016, rtol=0.008)
        torch.testing.assert_close(
            iqout, rounded[:, nq + 2 * nkv : -1], atol=0.016, rtol=0.008
        )
        assert torch.equal(actual[:, :nq], original[:, :nq])
        assert torch.equal(actual[:, nq + 2 * nkv : -1], original[:, nq + 2 * nkv : -1])
        torch.testing.assert_close(
            actual[:, nq : nq + 2 * nkv],
            rounded[:, nq : nq + 2 * nkv],
            atol=0.016,
            rtol=0.008,
        )
        torch.testing.assert_close(
            actual[:, -1], rounded[:, -1], atol=0.016, rtol=0.008
        )
    else:
        torch.testing.assert_close(actual, rounded, atol=0.016, rtol=0.008)
    for t, slot in enumerate(slots.cpu().tolist()):
        if slot < 0:
            continue
        want = torch.stack(
            (expected[t, nq : nq + nkv], expected[t, nq + nkv : nq + 2 * nkv])
        )
        got = cache[slot // 16, :, slot % 16]
        if fp8:
            if device == "musa":
                got, want = got.cpu(), want.cpu()
            got = got.view(torch.float8_e4m3fn).float()
            want = want.to(torch.float8_e4m3fn).float()
            torch.testing.assert_close(got, want, atol=0.125, rtol=0.125)
        else:
            torch.testing.assert_close(got, want.bfloat16(), atol=0.016, rtol=0.008)
    for t, slot in enumerate(index_slots.cpu().tolist()):
        if slot >= 0:
            torch.testing.assert_close(
                index[slot], rounded[t, -1], atol=0.016, rtol=0.008
            )
    assert bool((cache[3] == 11).all()) and bool((index[63] == 11).all())


@pytest.mark.parametrize("compiler", ["capture", "aot_eager"])
def test_fused_minimax_m3_compile(compiler):
    assert (
        flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert
        is flaggems_vllm.ops.fused_minimax_m3_qknorm_rope_kv_insert
    )
    device = flaggems_vllm.device
    x = torch.randn((3, 8 * 128), device=device, dtype=torch.bfloat16)
    original = x.clone().view(3, 8, 128)
    w = torch.zeros((128,), device=device, dtype=torch.bfloat16)
    cs = torch.randn((16, 64), device=device, dtype=torch.bfloat16)
    pos = torch.arange(3, device=device, dtype=torch.int64)
    out = torch.empty((3, 4, 128), device=device, dtype=torch.bfloat16)
    graphs = []

    def capture(graph, inputs):
        graphs.append(graph)
        return graph.forward

    def run(qkv, weight, table, positions, q_out):
        flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(
            qkv, weight, weight, table, positions, 4, 2, 64, 1e-6, q_out=q_out
        )

    compiled = torch.compile(
        run, backend=capture if compiler == "capture" else compiler, fullgraph=True
    )
    compiled(x, w, cs, pos, out)
    torch.testing.assert_close(
        out,
        minimax_bench.literal_norm_rope(original[:, :4], w, cs, pos, 64).bfloat16(),
        atol=0.016,
        rtol=0.008,
    )
    torch.testing.assert_close(
        x.view(3, 8, 128)[:, 4:6],
        minimax_bench.literal_norm_rope(original[:, 4:6], w, cs, pos, 64).bfloat16(),
        atol=0.016,
        rtol=0.008,
    )
    assert torch.equal(x.view(3, 8, 128)[:, :4], original[:, :4])
    assert torch.equal(x.view(3, 8, 128)[:, 6:], original[:, 6:])
    if compiler == "capture":
        target = torch.ops.flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert.default
        assert len(graphs) == 1
        assert sum(node.target == target for node in graphs[0].graph.nodes) == 1


@pytest.mark.skipif(
    flaggems_vllm.device not in ("cuda", "musa"), reason="Device graph required"
)
def test_fused_minimax_m3_norm_only_graph():
    device = flaggems_vllm.device
    x = torch.randn((3, 8 * 128), device=device, dtype=torch.bfloat16)
    original = x.clone()
    w = torch.zeros((128,), device=device, dtype=torch.bfloat16)
    cs = torch.randn((16, 64), device=device, dtype=torch.bfloat16)
    pos = torch.arange(3, device=device, dtype=torch.int64)
    out = torch.empty((3, 4, 128), device=device, dtype=torch.bfloat16)

    def run():
        flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(
            x, w, w, cs, pos, 4, 2, 64, 1e-6, q_out=out
        )

    run()
    graph_api = torch.musa if device == "musa" else torch.cuda
    g = graph_api.MUSAGraph() if device == "musa" else graph_api.CUDAGraph()
    with graph_api.graph(g):
        run()
    x.copy_(original)
    pos.add_(3)
    g.replay()
    expected = minimax_bench.literal_norm_rope(
        original.view(3, 8, 128)[:, :4], w, cs, pos, 64
    ).bfloat16()
    torch.testing.assert_close(out, expected, atol=0.016, rtol=0.008)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(
            x.float(), w, w, cs, pos, 4, 2, 64, 1e-6
        )


@pytest.mark.skipif(
    flaggems_vllm.vendor_name in ("metax", "thead", "hygon")
    or flaggems_vllm.device != "cuda",
    reason="Native CUDA bitwise comparison requires the CUDA reduction order",
)
@pytest.mark.parametrize("tokens", [1, 7, 64])
@pytest.mark.parametrize("rotary", [32, 64, 128])
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("hnd", [False, True])
def test_fused_minimax_m3_native_bitwise(tokens, rotary, fp8, hnd):
    pytest.importorskip("vllm._C_stable_libtorch")
    native = getattr(torch.ops._C, "fused_minimax_m3_qknorm_rope_kv_insert", None)
    if native is None:
        pytest.skip("Pinned native M3 reference is unavailable")
    torch.manual_seed(67)
    nq, nkv, niq, block = 4, 2, 2, 16
    x = torch.randn((tokens, 11 * 128), device="cuda", dtype=torch.bfloat16)
    weights = [
        torch.randn((128,), device="cuda", dtype=torch.bfloat16) * 0.3 for _ in range(4)
    ]
    angle = torch.randn((128, rotary // 2), device="cuda")
    cs = torch.cat((angle.cos(), angle.sin()), -1).bfloat16()
    pos = torch.randperm(128, device="cuda")[:tokens].long()
    slots = torch.randperm(128, device="cuda")[:tokens].long()
    slots[::7] = -1
    isl = torch.randperm(128, device="cuda")[:tokens].long()
    isl[::5] = -1
    dtype = torch.uint8 if fp8 else torch.bfloat16
    if hnd:
        cache = torch.full(
            (8, 2, nkv, block, 128), 53, device="cuda", dtype=dtype
        ).permute(0, 1, 3, 2, 4)
    else:
        cache = torch.full((8, 2, block, nkv, 128), 53, device="cuda", dtype=dtype)
    index = torch.full((8, block, 128), 31, device="cuda", dtype=torch.bfloat16)
    qout = torch.empty((tokens, nq * 128), device="cuda", dtype=torch.bfloat16)
    iqout = torch.empty((tokens, niq * 128), device="cuda", dtype=torch.bfloat16)
    args = [
        x,
        *weights[:2],
        cs,
        pos,
        nq,
        nkv,
        rotary,
        1e-6,
        *weights[2:],
        niq,
        slots,
        isl,
        cache,
        index,
        block,
        qout,
        iqout,
        "fp8_e4m3" if fp8 else "auto",
    ]
    expected = [
        (
            a.clone(memory_format=torch.preserve_format)
            if isinstance(a, torch.Tensor)
            else a
        )
        for a in args
    ]
    # The installed vLLM ABI packs K and V into the last dimension of a
    # head-major cache. Compare its logical view with both candidate layouts.
    native_cache = torch.full((8, nkv, block, 256), 53, device="cuda", dtype=dtype)
    expected[14] = native_cache
    native(*expected)
    flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(*args)
    native_logical = native_cache.view(8, nkv, block, 2, 128).permute(0, 3, 2, 1, 4)
    assert torch.equal(cache, native_logical), "KV cache"
    for i in (0, 15, 17, 18):
        assert torch.equal(args[i], expected[i]), i


@pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX required")
@pytest.mark.parametrize("tokens", [16, 128, 192, 256])
@pytest.mark.parametrize("block", [16, 64])
def test_metax_dual_q_cache(tokens, block, caplog):
    from flaggems_vllm.runtime.backend._metax.ops.fused_minimax_m3_qknorm_rope_kv_insert import (  # noqa: E501
        use_dual_q,
    )

    assert use_dual_q(8, False)
    original = minimax_bench.metax_native()
    _, (native_args, native_outputs), (args, outputs), expected = (
        minimax_bench.make_case(
            torch,
            tokens,
            block,
            (8, 1, 1),
            flaggems_vllm.device,
            "head-major",
            native_op=original,
        )
    )
    if original is not None:
        original(*native_args)
        minimax_bench.validate("MetaX native vs CPU", native_outputs, expected)
        expected_native = tuple(t.cpu() for t in native_outputs)
    else:
        expected_native = None
    with caplog.at_level(
        "DEBUG", logger="flaggems_vllm.ops.fused_minimax_m3_qknorm_rope_kv_insert"
    ):
        flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(*args)
    assert "GEMS_METAX MINIMAX_M3 DUAL_Q" in caplog.messages
    minimax_bench.validate("MetaX Dual-Q vs CPU", outputs, expected)
    if expected_native is not None:
        minimax_bench.validate("MetaX Dual-Q vs native", outputs, expected_native)


@pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("thead", "hygon", "mthreads"),
    reason="T-Head, Hygon or Moore Threads required",
)
@pytest.mark.parametrize(
    "tokens,heads,block", [(1, 8, 16), (16, 8, 16), (128, 8, 64), (512, 16, 16)]
)
@pytest.mark.parametrize("packed", [False, True])
def test_grouped_minimax_native_cache(tokens, heads, block, packed):
    try:
        original = minimax_bench.native(flaggems_vllm.device)
    except (ImportError, OSError, NotImplementedError):
        original = None
    _, (na, no), (ga, go), expected = minimax_bench.make_case(
        torch,
        tokens,
        block,
        (heads, 1, 1),
        flaggems_vllm.device,
        "head-major",
        native_op=original,
    )
    if packed:
        ga = list(ga)
        for i in (1, 2, 9, 10):
            ga[i] = torch.nn.Parameter(ga[i], requires_grad=False)
        logical = ga[14]
        ga[14] = logical.permute(0, 3, 2, 1, 4).view(-1, 1, block, 256)
    if original is not None:
        original(*na)
        minimax_bench.validate("Native vs CPU", no, expected)
    versions = [tensor._version for tensor in go]
    flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(*ga)
    assert [tensor._version for tensor in go] == [v + 1 for v in versions]
    minimax_bench.validate("FlagGems vs CPU", go, expected)
    if original is not None:
        minimax_bench.validate("FlagGems vs native", go, tuple(x.cpu() for x in no))


@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("thead", "hygon", "mthreads"),
    reason="Grouped MiniMax launch required",
)
def test_grouped_minimax_rebind_cache():
    # Keep old storage alive. A cached launch must use the new buffers and
    # respect stride changes even when grid, block size and head counts match.
    op = flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert
    with torch.inference_mode():
        for layout in ("logical", "head-major"):
            _, _, (args, outputs), expected = minimax_bench.make_case(
                torch, 17, 16, (8, 1, 1), flaggems_vllm.device, layout
            )
            scratch = list(args)
            for i in (0, 14, 15, 17, 18):
                scratch[i] = torch.zeros_like(args[i])
            op(*scratch)
            op(*args)
            minimax_bench.validate("rebound buffers vs CPU", outputs, expected)


def _reference_kv(qkv, heads, args):
    packed = qkv.cpu().view(-1, heads + 4, 128)
    weight, table, positions = (args[i].cpu() for i in (2, 3, 4))
    key = minimax_bench.literal_norm_rope(
        packed[:, heads : heads + 1], weight, table, positions, 64
    )
    return key, packed[:, heads + 1 : heads + 2].float()


def _fp8_cache_mismatch(actual, key, value, slots, block_size):
    """Compare every cache byte and diagnose the first wrong slot or channel."""
    pre_cast = torch.cat((key, value), dim=-1).view(-1, 256)
    expected = torch.full(actual.shape, 53, dtype=torch.uint8)
    expected[slots // block_size, 0, slots % block_size] = pre_cast.to(
        torch.float8_e4m3fn
    ).view(torch.uint8)
    actual = actual.cpu()
    if torch.equal(actual, expected):
        return 0, ""
    mismatches = (actual != expected).nonzero()
    first = tuple(mismatches[0].tolist())
    block, head, offset, byte = first
    slot = block * block_size + offset
    tokens = (slots == slot).nonzero(as_tuple=True)[0]
    source = "untouched slot"
    if head == 0 and tokens.numel():
        token = tokens[0].item()
        head_dim = pre_cast.shape[-1] // 2
        kind = "K" if byte < head_dim else "V"
        source = (
            f"token={token}, {kind}[{byte % head_dim}], "
            f"reference pre-cast={pre_cast[token, byte].item():.9g}"
        )
    return mismatches.size(0), (
        f"first at {first} ({source}): "
        f"actual=0x{actual[first].item():02x}, expected=0x{expected[first].item():02x}"
    )


@pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("thead", "hygon"),
    reason="T-Head or Hygon required",
)
@pytest.mark.parametrize("tokens,heads", [(1, 8), (16, 8), (512, 16)])
def test_grouped_minimax_native_fp8_cache(tokens, heads):
    try:
        original = minimax_bench.native(kv_cache_dtype="fp8_e4m3")
    except (ImportError, OSError, NotImplementedError):
        original = None
    src, (na, _), (ga, _), bf16_ref = minimax_bench.make_case(
        torch, tokens, 16, (heads, 1, 1), flaggems_vllm.device, "head-major"
    )
    na, ga = list(na), list(ga)
    candidate_cache = torch.full(na[14].shape, 53, dtype=torch.uint8, device=src.device)
    ga[14], ga[-1] = candidate_cache, "fp8_e4m3"
    flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(*ga)
    if original is not None:
        native_cache = torch.full_like(candidate_cache, 53)
        na[14], na[-1] = native_cache, "fp8_e4m3"
        original(*na)

    if original is None or flaggems_vllm.vendor_name == "hygon":
        # The legacy PPU wrapper exposes BF16 only. Still execute its FlagGems
        # FP8 path and compare every byte against a literal CPU reference.
        # Hygon's native op rounds the key to BF16 before E4M3; its FlagGems
        # path encodes the FP32 result directly.
        key, value = _reference_kv(src, heads, na)
        slots = na[12].cpu()
        pairs = [("FlagGems FP32->FP8", candidate_cache, key)]
        if original is not None:
            pairs.append(("vLLM BF16->FP8", native_cache, key.bfloat16().float()))
        reports = []
        failed = False
        for name, actual, k in pairs:
            count, detail = _fp8_cache_mismatch(actual, k, value, slots, 16)
            report = f"{name}: {count} different bytes"
            if count:
                failed = True
                report = f"{report}; {detail}"
            reports.append(report)
        assert not failed, "\n".join(reports)
    else:
        assert torch.equal(candidate_cache, native_cache)
    if original is None:
        for arg, expected in zip((0, 17, 18, 15), (*bf16_ref[:3], bf16_ref[4])):
            torch.testing.assert_close(ga[arg].cpu(), expected, atol=0.016, rtol=0.008)
    else:
        for index in (0, 15, 17, 18):
            torch.testing.assert_close(ga[index], na[index], atol=0.016, rtol=0.008)


@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("hygon", "thead"),
    reason="Hygon or T-Head required",
)
def test_grouped_minimax_fp8_signed_rope_zero():
    # Use the same four-head grouped launch as the 512-token regression.
    tokens = 17 if flaggems_vllm.vendor_name == "hygon" else 256
    heads, block = 16, 16
    _, (na, _), (ga, _), _ = minimax_bench.make_case(
        torch, tokens, block, (heads, 1, 1), flaggems_vllm.device, "head-major"
    )
    ga = list(ga)
    qkv = ga[0].view(tokens, heads + 4, 128).zero_()
    qkv[:, heads, 3] = -0.0
    qkv[:, heads, 4] = qkv[:, heads, 36] = 1.0
    qkv[:, heads + 1, 0] = -0.0
    ga[2].zero_()
    ga[3].fill_(1)
    ga[3][:, :2] = -1
    ga[3][:, 33] = -1
    key, value = _reference_kv(qkv, heads, ga)
    pre_cast = torch.cat((key, value), dim=-1).view(tokens, 256)
    bytes_ref = pre_cast.to(torch.float8_e4m3fn).view(torch.uint8)
    cases = [0, 1, 2, 3, 4, 32, 33, 128, 129]
    assert bytes_ref[0, cases].tolist() == [128, 0, 0, 128, 0, 0, 128, 128, 0]
    cache = torch.full(na[14].shape, 53, dtype=torch.uint8, device=qkv.device)
    ga[14], ga[-1] = cache, "fp8_e4m3"
    flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(*ga)
    slots = ga[12].cpu()
    count, detail = _fp8_cache_mismatch(cache, key, value, slots, block)
    assert count == 0, f"{count} different bytes; {detail}"


@pytest.mark.skipif(flaggems_vllm.vendor_name != "mthreads", reason="MUSA required")
@pytest.mark.parametrize("tokens,heads", [(16, 8), (512, 16)])
def test_mthreads_minimax_components(tokens, heads):
    _, (na, no), (ga, go), expected = minimax_bench.make_case(
        torch, tokens, 16, (heads, 1, 1), flaggems_vllm.device, "logical"
    )
    try:
        prepared = minimax_bench.mthreads_components(na)
    except (ImportError, OSError, NotImplementedError) as exc:
        pytest.skip(f"MUSA native components unavailable: {exc}")
    prepared()
    minimax_bench.validate("MUSA components vs CPU", no, expected)
    flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(*ga)
    minimax_bench.validate("FlagGems vs CPU", go, expected)
    minimax_bench.validate(
        "FlagGems vs MUSA components", go, tuple(x.cpu() for x in no)
    )


@pytest.mark.skipif(flaggems_vllm.vendor_name != "mthreads", reason="MUSA required")
@pytest.mark.parametrize("tokens,heads", [(1, 8), (16, 8), (512, 16)])
def test_mthreads_minimax_packed_fp8(tokens, heads):
    src, (na, _), (ga, _), _ = minimax_bench.make_case(
        torch, tokens, 16, (heads, 1, 1), flaggems_vllm.device, "head-major"
    )
    ga = list(ga)
    cache = torch.full(na[14].shape, 53, dtype=torch.uint8, device="musa")
    ga[14], ga[-1] = cache, "fp8_e4m3"
    flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(*ga)

    key, value = _reference_kv(src, heads, na)
    count, detail = _fp8_cache_mismatch(cache, key, value, na[12].cpu(), 16)
    assert count == 0, f"{count} different E4M3 bytes; {detail}"


@pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX required")
@pytest.mark.parametrize("nq", [1, 3, 8, 16])
@pytest.mark.parametrize("gather", [False, True])
def test_metax_dual_q_norm_only(nq, gather):
    # Odd Q counts use the single-head path. The even path must also support
    # the optional output being None, with in-place Q mutation.
    t = 7
    nkv = 1
    x = torch.randn((t, nq + 2 * nkv, 128), device="cuda", dtype=torch.bfloat16)
    original = x.clone()
    w = torch.zeros(128, device="cuda", dtype=torch.bfloat16)
    cs = torch.randn((16, 64), device="cuda", dtype=torch.bfloat16)
    pos = torch.arange(t, device="cuda", dtype=torch.int64)
    qout = torch.empty_like(x[:, :nq].contiguous()) if gather else None
    flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(
        x.flatten(1), w, w, cs, pos, nq, nkv, 64, 1e-6, q_out=qout
    )
    expected = minimax_bench.literal_norm_rope(
        original[:, :nq], w, cs, pos, 64
    ).bfloat16()
    torch.testing.assert_close(
        qout if gather else x[:, :nq], expected, atol=0.016, rtol=0.008
    )
    if gather:
        assert torch.equal(x[:, :nq], original[:, :nq])
    expected_k = minimax_bench.literal_norm_rope(
        original[:, nq : nq + nkv], w, cs, pos, 64
    ).bfloat16()
    torch.testing.assert_close(x[:, nq : nq + nkv], expected_k, atol=0.016, rtol=0.008)
    assert torch.equal(x[:, nq + nkv :], original[:, nq + nkv :])


@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend NPU required")
@pytest.mark.parametrize("gather", [False, True])
def test_ascend_minimax_m3_norm_only(gather):
    device = flaggems_vllm.device
    x = torch.randn((3, 8, 128), device=device, dtype=torch.bfloat16)
    original = x.clone()
    w = torch.randn(128, device=device, dtype=torch.bfloat16) * 0.1
    cs = torch.randn((16, 64), device=device, dtype=torch.bfloat16)
    pos = torch.arange(3, device=device, dtype=torch.int64)
    out = torch.empty_like(x[:, :4].contiguous()) if gather else None
    flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(
        x.flatten(1), w, w, cs, pos, 4, 2, 64, 1e-6, q_out=out
    )
    expected = minimax_bench.literal_norm_rope(
        original[:, :6], w, cs, pos, 64
    ).bfloat16()
    torch.testing.assert_close(
        out if gather else x[:, :4], expected[:, :4], atol=0.016, rtol=0.008
    )
    torch.testing.assert_close(x[:, 4:6], expected[:, 4:6], atol=0.016, rtol=0.008)
    assert torch.equal(x[:, 6:], original[:, 6:])
    if gather:
        assert torch.equal(x[:, :4], original[:, :4])
    with pytest.raises(NotImplementedError, match="BF16 KV cache only"):
        flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(
            x.flatten(1), w, w, cs, pos, 4, 2, 64, 1e-6, kv_cache_dtype="fp8_e4m3"
        )
