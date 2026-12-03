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

from __future__ import annotations

from collections import OrderedDict

import torch

OP_NAME = "fused_recurrent_kda_fwd"
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
IS_INPLACE = True
MUTATED_INPUTS = ("initial_state",)
NATIVE_UNAVAILABLE_REASON = None

PERF_CASES: OrderedDict[str, dict] = OrderedDict(
    [
        (
            "kimik3_tp8_mtp1_bs1_fp32state",
            dict(
                model="Kimi-K3/TP8-MTP1-fp32state",
                num_seqs=1,
                seq_len=2,
                H=12,
                K=128,
                V=128,
                fuse_gate=True,
                lower_bound=-5.0,
                fp32_state=True,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp8_mtp1_bs8_fp32state",
            dict(
                model="Kimi-K3/TP8-MTP1-fp32state",
                num_seqs=8,
                seq_len=2,
                H=12,
                K=128,
                V=128,
                fuse_gate=True,
                lower_bound=-5.0,
                fp32_state=True,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp8_mtp3_bs16_fp32state",
            dict(
                model="Kimi-K3/TP8-MTP3-fp32state",
                num_seqs=16,
                seq_len=4,
                H=12,
                K=128,
                V=128,
                fuse_gate=True,
                lower_bound=-5.0,
                fp32_state=True,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp4_mtp1_bs1_fp32state",
            dict(
                model="Kimi-K3/TP4-MTP1-fp32state",
                num_seqs=1,
                seq_len=2,
                H=24,
                K=128,
                V=128,
                fuse_gate=True,
                lower_bound=-5.0,
                fp32_state=True,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp4_mtp2_bs16_fp32state",
            dict(
                model="Kimi-K3/TP4-MTP2-fp32state",
                num_seqs=16,
                seq_len=3,
                H=24,
                K=128,
                V=128,
                fuse_gate=True,
                lower_bound=-5.0,
                fp32_state=True,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp4_mtp1_bs32_fp32state",
            dict(
                model="Kimi-K3/TP4-MTP1-fp32state",
                num_seqs=32,
                seq_len=2,
                H=24,
                K=128,
                V=128,
                fuse_gate=True,
                lower_bound=-5.0,
                fp32_state=True,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp2_mtp1_bs16_fp32state",
            dict(
                model="Kimi-K3/TP2-MTP1-fp32state",
                num_seqs=16,
                seq_len=2,
                H=48,
                K=128,
                V=128,
                fuse_gate=True,
                lower_bound=-5.0,
                fp32_state=True,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp1_mtp3_bs8_fp32state",
            dict(
                model="Kimi-K3/TP1-MTP3-fp32state",
                num_seqs=8,
                seq_len=4,
                H=96,
                K=128,
                V=128,
                fuse_gate=True,
                lower_bound=-5.0,
                fp32_state=True,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimilinear_48b_tp1_mtp2_bs16_fp32state",
            dict(
                model="KimiLinear-48B/TP1-MTP2-softplus-fp32state",
                num_seqs=16,
                seq_len=3,
                H=32,
                K=128,
                V=128,
                fuse_gate=True,
                lower_bound=None,
                fp32_state=True,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp4_preact_decode32_fp32state",
            dict(
                model="Kimi-K3/TP4-PreActGate-Decode-fp32state",
                num_seqs=32,
                seq_len=1,
                H=24,
                K=128,
                V=128,
                fuse_gate=False,
                lower_bound=None,
                fp32_state=True,
                qkv_packed=False,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp8_preact_mtp3_bs16_fp32state",
            dict(
                model="Kimi-K3/TP8-PreActGate-MTP3-fp32state",
                num_seqs=16,
                seq_len=4,
                H=12,
                K=128,
                V=128,
                fuse_gate=False,
                lower_bound=None,
                fp32_state=True,
                qkv_packed=False,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp4_mtp2_bs16_actstate",
            dict(
                model="Kimi-K3/TP4-MTP2-actstate",
                num_seqs=16,
                seq_len=3,
                H=24,
                K=128,
                V=128,
                fuse_gate=True,
                lower_bound=-5.0,
                fp32_state=False,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp8_mtp3_bs16_actstate",
            dict(
                model="Kimi-K3/TP8-MTP3-actstate",
                num_seqs=16,
                seq_len=4,
                H=12,
                K=128,
                V=128,
                fuse_gate=True,
                lower_bound=-5.0,
                fp32_state=False,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp4_mtp1_bs32_actstate",
            dict(
                model="Kimi-K3/TP4-MTP1-actstate",
                num_seqs=32,
                seq_len=2,
                H=24,
                K=128,
                V=128,
                fuse_gate=True,
                lower_bound=-5.0,
                fp32_state=False,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp1_mtp3_bs8_actstate",
            dict(
                model="Kimi-K3/TP1-MTP3-actstate",
                num_seqs=8,
                seq_len=4,
                H=96,
                K=128,
                V=128,
                fuse_gate=True,
                lower_bound=-5.0,
                fp32_state=False,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp4_ragged_spec_bs32_fp32state",
            dict(
                model="Kimi-K3/TP4-RaggedSpec-fp32state",
                num_seqs=32,
                seq_len=3,
                seq_lens=(1,) * 20 + (3,) * 12,
                H=24,
                K=128,
                V=128,
                fuse_gate=True,
                lower_bound=-5.0,
                fp32_state=True,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp8_nobias_mtp2_bs16_fp32state",
            dict(
                model="Kimi-K3/TP8-MTP2-NoDtBias-fp32state",
                num_seqs=16,
                seq_len=3,
                H=12,
                K=128,
                V=128,
                fuse_gate=True,
                has_dt_bias=False,
                lower_bound=-5.0,
                fp32_state=True,
                qkv_packed=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp8_preact_decode64_fp32state",
            dict(
                model="Kimi-K3/TP8-PreActGate-Decode-OutNone-fp32state",
                num_seqs=64,
                seq_len=1,
                H=12,
                K=128,
                V=128,
                fuse_gate=False,
                lower_bound=None,
                fp32_state=True,
                qkv_packed=False,
                alloc_out=False,
            ),
        ),
    ]
)

# Ensure 100% symmetric state-precision coverage across all Kimi-K3 / KimiLinear
# shapes: every default FP32-state case (`_fp32state`) is paired with its
# explicit activation-dtype state override counterpart (`_actstate`).
for _orig_name, _orig_spec in list(PERF_CASES.items()):
    if _orig_spec["fp32_state"] and _orig_name.endswith("_fp32state"):
        _alt_name = f"{_orig_name[:-10]}_actstate"
        if _alt_name not in PERF_CASES:
            PERF_CASES[_alt_name] = {
                **_orig_spec,
                "model": _orig_spec["model"].replace("-fp32state", "-actstate"),
                "fp32_state": False,
            }


def native():
    global NATIVE_UNAVAILABLE_REASON
    mod_path = "vllm.models.kimi_k3.nvidia.ops.third_party.kda.fused_recurrent"
    try:
        mod = __import__(mod_path, fromlist=[OP_NAME])
        native_op = getattr(mod, OP_NAME)
        if callable(native_op):
            NATIVE_UNAVAILABLE_REASON = None
            return native_op
        NATIVE_UNAVAILABLE_REASON = f"{mod_path}.{OP_NAME} is not callable"
    except (ImportError, AttributeError) as exc:
        NATIVE_UNAVAILABLE_REASON = repr(exc)
    return None


def grid():
    return [{"case": name} for name in PERF_CASES]


def key_shape(binding):
    return [binding["case"]]


def _to_device_preserve_strides(
    host_tensor: torch.Tensor, dtype: torch.dtype, device: str | torch.device
) -> torch.Tensor:
    cast_host = host_tensor.to(dtype=dtype)
    dev = torch.device(device)
    if dev.type == "cpu":
        return cast_host
    out = torch.empty_strided(
        cast_host.shape, cast_host.stride(), dtype=dtype, device=dev
    )
    out.copy_(cast_host)
    return out


def _seed_key(name: str) -> str:
    if name.endswith("_actstate"):
        return f"{name[:-9]}_fp32state"
    return name


def build_inputs(binding, dtype: torch.dtype, device: str | torch.device):
    name = binding["case"]
    spec = PERF_CASES[name]
    seed_key = _seed_key(name)
    gen = torch.Generator(device="cpu").manual_seed(
        20261118 + sum(ord(ch) for ch in seed_key)
    )

    N = spec["num_seqs"]
    seq_len = spec["seq_len"]
    seq_lens = spec.get("seq_lens")
    T = sum(seq_lens) if seq_lens is not None else N * seq_len
    H = spec["H"]
    K = spec["K"]
    V = spec["V"]
    fuse_gate = bool(spec["fuse_gate"])
    has_dt_bias = bool(spec.get("has_dt_bias", True))
    state_dtype = torch.float32 if spec["fp32_state"] else dtype

    if spec.get("qkv_packed", False):
        q_dim = H * K
        v_dim = H * V
        packed_host = (
            torch.randn((T, 2 * q_dim + v_dim), generator=gen, dtype=torch.float32)
            * 0.2
        )
        packed = _to_device_preserve_strides(packed_host, dtype, device)
        q_part, k_part, v_part = torch.split(packed, [q_dim, q_dim, v_dim], dim=-1)
        q = q_part.view(1, T, H, K)
        k = k_part.view(1, T, H, K)
        v = v_part.view(1, T, H, V)

        if str(spec.get("model", "")).startswith("KimiLinear"):
            # KimiLinear-48B (use_full_rank_gate=False): [QKV, beta, f_a]
            beta_start = 2 * q_dim + v_dim
            proj_width = beta_start + H + K
        else:
            # Kimi-K3 (full-rank gate): [QKV, g_proj, beta], aligned up to 16
            beta_start = 3 * q_dim + v_dim + K
            local_width = beta_start + H
            proj_width = local_width + (-local_width % 16)
        beta_proj_host = (
            torch.randn((T, proj_width), generator=gen, dtype=torch.float32) * 0.5
        )
        beta_proj = _to_device_preserve_strides(beta_proj_host, dtype, device)
        beta = beta_proj[:, beta_start : beta_start + H].unsqueeze(0)
        if not fuse_gate:
            beta = torch.sigmoid(beta.to(torch.float32)).to(dtype=dtype)
    else:
        q = _to_device_preserve_strides(
            torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.2,
            dtype,
            device,
        )
        k = _to_device_preserve_strides(
            torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.2,
            dtype,
            device,
        )
        v = _to_device_preserve_strides(
            torch.randn((1, T, H, V), generator=gen, dtype=torch.float32) * 0.2,
            dtype,
            device,
        )
        raw_b = torch.randn((1, T, H), generator=gen, dtype=torch.float32) * 0.5
        if not fuse_gate:
            raw_b = torch.sigmoid(raw_b)
        beta = _to_device_preserve_strides(raw_b, dtype, device)

    g_host = torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.3
    if not fuse_gate:
        g_host = -torch.abs(g_host)
    g = _to_device_preserve_strides(
        g_host, dtype if fuse_gate else torch.float32, device
    )

    if fuse_gate:
        A_log = _to_device_preserve_strides(
            torch.randn((H,), generator=gen, dtype=torch.float32) - 2.0,
            torch.float32,
            device,
        )
        dt_bias = (
            _to_device_preserve_strides(
                torch.randn((H * K,), generator=gen, dtype=torch.float32) * 0.2,
                torch.float32,
                device,
            )
            if has_dt_bias
            else None
        )
        lower_bound = spec["lower_bound"]
    else:
        A_log = None
        dt_bias = None
        lower_bound = None

    if seq_lens is not None:
        max_len = max(seq_lens)
        pool = N * max_len + 16
        initial_state = _to_device_preserve_strides(
            torch.randn((pool, H, V, K), generator=gen, dtype=torch.float32) * 0.05,
            state_dtype,
            device,
        )
        starts = [0]
        for length in seq_lens:
            starts.append(starts[-1] + length)
        cu_seqlens = torch.tensor(starts, dtype=torch.int32, device=device)
        perm = torch.randperm(N * max_len, generator=gen, dtype=torch.int32) + 1
        table = perm.view(N, max_len).clone()
        accepted_list = []
        for idx_seq, length in enumerate(seq_lens):
            if length < max_len:
                table[idx_seq, length:] = 0
            if length == 1:
                accepted_list.append(1)
            else:
                accepted_list.append(
                    int(torch.randint(1, length + 1, (1,), generator=gen).item())
                )
        ssm_state_indices = table.to(device=device)
        num_accepted_tokens = torch.tensor(
            accepted_list, dtype=torch.int32, device=device
        )
    else:
        pool = T + 16
        initial_state = _to_device_preserve_strides(
            torch.randn((pool, H, V, K), generator=gen, dtype=torch.float32) * 0.05,
            state_dtype,
            device,
        )
        cu_seqlens = torch.arange(0, T + 1, seq_len, dtype=torch.int32, device=device)
        perm = torch.randperm(T, generator=gen, dtype=torch.int32) + 1
        if seq_len == 1:
            ssm_state_indices = perm[:N].to(device=device)
            num_accepted_tokens = None
        else:
            ssm_state_indices = perm.view(N, seq_len).to(device=device)
            num_accepted_tokens = (
                torch.randint(
                    1, seq_len + 1, (N,), generator=gen, dtype=torch.int32
                ).to(device=device)
                if fuse_gate
                else None
            )

    out = (
        torch.empty((1, T, H, V), dtype=dtype, device=torch.device(device))
        if spec.get("alloc_out", True)
        else None
    )

    kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=K**-0.5,
        initial_state=initial_state,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=True,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        use_gate_in_kernel=fuse_gate,
        use_beta_sigmoid_in_kernel=fuse_gate,
        out=out,
    )
    return (), kwargs


def config(binding, dtype: torch.dtype) -> dict:
    _, kwargs = build_inputs(binding, dtype, "cpu")
    name = binding["case"]
    spec = PERF_CASES[name]

    def _describe(val):
        if isinstance(val, torch.Tensor):
            return {
                "shape": list(val.shape),
                "stride": list(val.stride()),
                "dtype": str(val.dtype),
            }
        return {"scalar": val}

    return {
        "case": name,
        "dims": dict(spec),
        "inputs": {
            "_case": {"scalar": name},
            **{k: _describe(v) for k, v in kwargs.items() if v is not None},
        },
        "mutation": ["initial_state"],
        "graph": False,
    }
