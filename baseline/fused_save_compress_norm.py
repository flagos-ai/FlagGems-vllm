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

"""Shared workload contract and Torch reference for fused_save_compress_norm."""

import torch

OP_NAME = "fused_save_compress_norm"
DTYPES = [torch.float32]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None
ASCEND_STATE_BLOCK = 32

BASE_SHAPES = [
    (1, 1),
    (8, 8),
    (512, 128),
    (1024, 64),
    (2048, 512),
    (4096, 1),
    (8192, 64),
    (16384, 256),
    (32768, 512),
]

SHAPE_TRIPLES = [
    (num_tokens, num_reqs, 2 * num_reqs) for num_tokens, num_reqs in BASE_SHAPES
]

SHAPE_IDS = [
    f"t{num_tokens}_r{num_reqs}_b{block_nums}"
    for num_tokens, num_reqs, block_nums in SHAPE_TRIPLES
]


def _tensor_signature(tensor, *, track_version=False):
    if tensor is None:
        return None
    signature = (
        id(tensor),
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
    )
    if not track_version:
        return signature
    try:
        version = tensor._version
    except RuntimeError:
        # Inference tensors do not maintain a version counter.
        version = None
    return signature + (version,)


class _VllmAscendFusedSaveCompressNorm:
    """Ascend production sequence: projection result pool plus RMSNorm."""

    def __init__(
        self,
        compressor_from_projected,
        rms_norm_cls,
        cube_core_num,
        vllm_config_cls,
        set_current_vllm_config,
    ):
        self._compressor_from_projected = compressor_from_projected
        self._rms_norm_cls = rms_norm_cls
        self._cube_core_num = cube_core_num
        self._vllm_config_cls = vllm_config_cls
        self._set_current_vllm_config = set_current_vllm_config
        self._vllm_config = None
        self._plan = None
        self._plan_key = None

    @staticmethod
    def _publication_plan(valid):
        all_valid = bool(valid.all().item()) if valid.numel() else True
        valid_indices = None if all_valid else valid.nonzero().flatten()
        return {
            "all_valid": all_valid,
            "valid_indices": valid_indices,
        }

    def _make_plan(
        self,
        kv_score,
        positions,
        state_cache,
        slot_mapping,
        query_start_loc,
        rms_norm_weight,
        rms_norm_eps,
        compress_ratio,
    ):
        if self._vllm_config is None:
            self._vllm_config = self._vllm_config_cls()
        with self._set_current_vllm_config(self._vllm_config):
            norm = self._rms_norm_cls(
                kv_score.shape[1] // compress_ratio,
                eps=float(rms_norm_eps),
                dtype=torch.bfloat16,
            )
            # RMSNorm reads Parameter.data in forward; alias the benchmark
            # weight instead of copying it during every timed invocation.
            norm.weight = torch.nn.Parameter(
                rms_norm_weight,
                requires_grad=False,
            )

        num_tokens = slot_mapping.numel()
        if compress_ratio == 1:
            valid = slot_mapping >= 0
            return {
                "norm": norm,
                "kv_bf16": kv_score[:, :512].to(torch.bfloat16),
                "num_tokens": num_tokens,
                **self._publication_plan(valid),
            }

        if state_cache is None or query_start_loc is None:
            raise ValueError("Ascend CR2 baseline requires compressor metadata")
        if state_cache.shape[1:] != (ASCEND_STATE_BLOCK, 1024):
            raise ValueError(
                "Ascend CR2 baseline requires state_cache shape "
                f"[blocks, {ASCEND_STATE_BLOCK}, 1024], got "
                f"{tuple(state_cache.shape)}"
            )

        starts = query_start_loc[:-1].to(torch.int64)
        lengths = query_start_loc[1:] - query_start_loc[:-1]
        num_reqs = query_start_loc.numel() - 1
        metadata = torch.empty(
            (5, num_reqs),
            dtype=torch.int32,
            device=kv_score.device,
        )
        metadata[0].copy_(positions.index_select(0, starts))
        metadata[1].copy_(lengths)
        metadata[2].copy_(starts)
        metadata[3].copy_(starts)
        start_slots = slot_mapping.index_select(0, starts)
        block_ids = torch.div(
            start_slots,
            ASCEND_STATE_BLOCK,
            rounding_mode="floor",
        )
        metadata[4].copy_(block_ids.clamp_min(0))

        valid = (slot_mapping >= 0) & (positions % 2 == 1)
        return {
            "norm": norm,
            # The fused API packs both projections in one matrix row. Ascend
            # consumes separate contiguous matrices, so prepare those views
            # once per immutable benchmark input rather than in timed calls.
            "kv": kv_score[:, :512].contiguous(),
            "scores": kv_score[:, 512:].contiguous(),
            "metadata": metadata,
            "pooled_out": torch.empty(
                (kv_score.shape[0], kv_score.shape[1] // 2),
                dtype=torch.bfloat16,
                device=kv_score.device,
            ),
            "max_query_len": int(lengths.max().item()) if num_reqs else 0,
            "num_cores": self._cube_core_num(),
            "num_tokens": num_tokens,
            **self._publication_plan(valid),
        }

    @staticmethod
    def _publish(latent_out, normalized, plan):
        num_tokens = plan["num_tokens"]
        if num_tokens == 0:
            return
        destination = latent_out[:num_tokens]
        source = normalized[:num_tokens]
        if plan["all_valid"]:
            destination.copy_(source)
            return
        valid_indices = plan["valid_indices"]
        if valid_indices.numel():
            destination.index_copy_(
                0,
                valid_indices,
                source.index_select(0, valid_indices),
            )

    def __call__(
        self,
        kv_score,
        positions,
        state_cache,
        slot_mapping,
        query_start_loc,
        token_to_req_indices,
        rms_norm_weight,
        rms_norm_eps,
        compress_ratio,
        latent_out,
    ):
        del token_to_req_indices
        plan_key = (
            _tensor_signature(kv_score, track_version=True),
            _tensor_signature(positions, track_version=True),
            _tensor_signature(state_cache),
            _tensor_signature(slot_mapping, track_version=True),
            _tensor_signature(query_start_loc, track_version=True),
            _tensor_signature(rms_norm_weight, track_version=True),
            float(rms_norm_eps),
            compress_ratio,
        )
        if plan_key != self._plan_key:
            self._plan = self._make_plan(
                kv_score,
                positions,
                state_cache,
                slot_mapping,
                query_start_loc,
                rms_norm_weight,
                rms_norm_eps,
                compress_ratio,
            )
            self._plan_key = plan_key

        plan = self._plan
        if compress_ratio == 1:
            normalized = plan["norm"](plan["kv_bf16"])
            self._publish(latent_out, normalized, plan)
            return

        pooled = self._compressor_from_projected(
            plan["kv"],
            plan["scores"],
            state_cache,
            plan["metadata"],
            plan["pooled_out"],
            max_query_len=plan["max_query_len"],
            num_cores=plan["num_cores"],
        )
        normalized = plan["norm"](pooled)
        self._publish(latent_out, normalized, plan)


def _is_ascend_backend():
    try:
        import flaggems_vllm
    except Exception:
        return False
    return getattr(flaggems_vllm, "vendor_name", None) == "ascend"


def _is_metax_backend():
    try:
        import flaggems_vllm
    except Exception:
        return False
    return getattr(flaggems_vllm, "vendor_name", None) == "metax"


def native():
    """Resolve the backend-native performance baseline."""
    global NATIVE_UNAVAILABLE_REASON

    if _is_ascend_backend():
        try:
            from vllm.config import VllmConfig, set_current_vllm_config
            from vllm.model_executor.layers.layernorm import RMSNorm
            from vllm_ascend.ops.triton.compressor.compressor_triton import (
                _cube_core_num,
                compressor_from_projected,
            )
        except Exception as exc:
            NATIVE_UNAVAILABLE_REASON = f"{type(exc).__name__}: {exc}"
            return None
        NATIVE_UNAVAILABLE_REASON = None
        return _VllmAscendFusedSaveCompressNorm(
            compressor_from_projected,
            RMSNorm,
            _cube_core_num,
            VllmConfig,
            set_current_vllm_config,
        )

    try:
        if _is_metax_backend():
            from vllm_metax.models.deepseek_v41.common.ops.fused_compress_quant_cache import (  # noqa: E501
                fused_save_compress_norm,
            )
        else:
            from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
                fused_save_compress_norm,
            )
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{type(exc).__name__}: {exc}"
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return fused_save_compress_norm


_ASCEND_REFERENCE = None


def _ascend_reference(
    kv_score,
    positions,
    state_cache,
    slot_mapping,
    query_start_loc,
    token_to_req_indices,
    rms_norm_weight,
    rms_norm_eps,
    compress_ratio,
    latent_out,
):
    """Run the Ascend compressor and RMSNorm without mutating caller tensors."""
    global _ASCEND_REFERENCE
    if _ASCEND_REFERENCE is None:
        _ASCEND_REFERENCE = native()
    if _ASCEND_REFERENCE is None:
        raise RuntimeError(f"Ascend reference unavailable: {NATIVE_UNAVAILABLE_REASON}")

    reference_args = list(
        value.clone() if isinstance(value, torch.Tensor) else value
        for value in (
            kv_score,
            positions,
            state_cache,
            slot_mapping,
            query_start_loc,
            token_to_req_indices,
            rms_norm_weight,
            rms_norm_eps,
            compress_ratio,
            latent_out,
        )
    )
    reference_args[-1].fill_(float("nan"))
    _ASCEND_REFERENCE(*reference_args)
    return reference_args[2], reference_args[-1]


def _can_use_ascend_reference(
    state_cache,
    slot_mapping,
    query_start_loc,
    compress_ratio,
    latent_out,
):
    if not _is_ascend_backend() or latent_out.device.type != "npu":
        return False
    if compress_ratio == 1:
        return True
    if state_cache is None or query_start_loc is None:
        return False
    if state_cache.shape[1:] != (ASCEND_STATE_BLOCK, 1024):
        return False
    starts = query_start_loc[:-1].to(torch.int64)
    start_slots = slot_mapping.index_select(0, starts)
    return bool((start_slots > 0).all().item())


def _pool_rows(rows):
    stacked = torch.stack(rows)
    kv = stacked[:, :512]
    score = stacked[:, 512:]
    return (kv * torch.softmax(score, dim=0)).sum(dim=0)


def _normalize(pooled, weight, eps):
    variance = pooled.square().mean()
    return pooled * torch.rsqrt(variance + eps) * weight.float()


def torch_reference(
    kv_score,
    positions,
    state_cache,
    slot_mapping,
    query_start_loc,
    token_to_req_indices,
    rms_norm_weight,
    rms_norm_eps,
    compress_ratio,
    latent_out,
    *,
    use_ascend=True,
):
    """Reference implementation of ``fused_save_compress_norm``.

    Returns ``(expected_state_cache, expected_latent_out)``. ``latent_out`` is
    used only for its shape, dtype and device; the supplied tensors are not
    modified.
    """
    if use_ascend and _is_ascend_backend():
        if not _can_use_ascend_reference(
            state_cache,
            slot_mapping,
            query_start_loc,
            compress_ratio,
            latent_out,
        ):
            raise RuntimeError(
                "Ascend composite reference is not applicable to this input"
            )
        return _ascend_reference(
            kv_score,
            positions,
            state_cache,
            slot_mapping,
            query_start_loc,
            token_to_req_indices,
            rms_norm_weight,
            rms_norm_eps,
            compress_ratio,
            latent_out,
        )

    expected_latent = torch.full(
        latent_out.shape,
        float("nan"),
        dtype=torch.float32,
        device=latent_out.device,
    )
    expected_state = state_cache.clone() if state_cache is not None else None
    num_slots = slot_mapping.numel()

    if compress_ratio == 1:
        for token in range(num_slots):
            if slot_mapping[token].item() < 0:
                continue
            pooled = kv_score[token, :512]
            expected_latent[token] = _normalize(pooled, rms_norm_weight, rms_norm_eps)
        return expected_state, expected_latent

    history = state_cache
    capacity = history.shape[1]
    num_reqs = query_start_loc.numel() - 1
    actual_tokens = int(query_start_loc[-1].item())

    # Request programs close a group crossing the chunk boundary, then retain
    # only the newest capacity rows in each request's ring block.
    for req in range(num_reqs):
        start = int(query_start_loc[req].item())
        end = int(query_start_loc[req + 1].item())
        if start >= end or slot_mapping[start].item() < 0:
            continue

        position = int(positions[start].item())
        if (position + 1) % 2 == 0:
            current_slot = int(slot_mapping[start].item())
            block = current_slot // capacity
            previous = history[block, (position - 1) % capacity]
            pooled = _pool_rows([previous, kv_score[start]])
            expected_latent[start] = _normalize(pooled, rms_norm_weight, rms_norm_eps)

        num_rows = min(end - start, capacity)
        for token in range(end - num_rows, end):
            slot = int(slot_mapping[token].item())
            if slot < 0:
                continue
            block = slot // capacity
            offset = slot % capacity
            expected_state[block, offset] = kv_score[token]

    # Group programs handle pairs wholly inside the current chunk. The first
    # token of each request chunk belongs to its request program.
    for base in range(0, actual_tokens, compress_ratio):
        token = base + (int(positions[base].item()) + 1) % compress_ratio
        if token >= actual_tokens or slot_mapping[token].item() < 0:
            continue
        req = int(token_to_req_indices[token].item())
        if token == int(query_start_loc[req].item()):
            continue
        pooled = _pool_rows([kv_score[token - 1], kv_score[token]])
        expected_latent[token] = _normalize(pooled, rms_norm_weight, rms_norm_eps)

    return expected_state, expected_latent


def grid():
    ascend = _is_ascend_backend()
    bindings = []
    for num_tokens, num_reqs, block_nums in SHAPE_TRIPLES:
        for compress_ratio in (1, 2):
            binding = {
                "num_tokens": num_tokens,
                "num_reqs": num_reqs,
                "block_nums": block_nums,
                "compress_ratio": compress_ratio,
            }
            if ascend and compress_ratio == 2:
                binding.update(
                    {
                        "capacity": ASCEND_STATE_BLOCK,
                        "reserve_block_zero": True,
                    }
                )
            bindings.append(binding)
    return bindings


def _packed_requests(num_tokens, num_reqs):
    # Uniformly sample a positive composition of T with R parts. Deriving the
    # seed from T/R keeps the functional and benchmark workloads reproducible.
    if num_reqs == 1:
        boundaries = [0, num_tokens]
    else:
        generator = torch.Generator(device="cpu").manual_seed(
            num_tokens * 1009 + num_reqs * 9176
        )
        cuts = torch.randperm(num_tokens - 1, generator=generator)[: num_reqs - 1]
        boundaries = [
            0,
            *(int(cut) + 1 for cut in cuts.sort().values),
            num_tokens,
        ]
    lengths = [boundaries[index + 1] - boundaries[index] for index in range(num_reqs)]

    query_start_loc = torch.tensor(boundaries, dtype=torch.int32, device="cpu")
    token_to_req = torch.repeat_interleave(
        torch.arange(num_reqs, dtype=torch.int32),
        torch.tensor(lengths, dtype=torch.int64),
    )
    return lengths, query_start_loc, token_to_req


def build_inputs(binding, dtype, device, *, invalid_slot_every=0):
    """Create positional arguments shared by functional and performance tests."""
    del dtype  # kv_score is fixed FP32 by the vLLM operator contract.
    num_tokens = binding["num_tokens"]
    num_reqs = binding["num_reqs"]
    block_nums = binding.get("block_nums", num_reqs)
    compress_ratio = binding["compress_ratio"]
    capacity = binding.get("capacity", 8)
    reserve_block_zero = binding.get("reserve_block_zero", False)
    if compress_ratio not in (1, 2):
        raise ValueError("compress_ratio must be 1 or 2")
    if not 1 <= num_reqs <= num_tokens:
        raise ValueError("num_reqs must be in [1, num_tokens]")
    min_blocks = num_reqs + int(reserve_block_zero)
    if block_nums < min_blocks:
        raise ValueError(f"block_nums must be at least {min_blocks}")

    lengths, query_start_loc_cpu, token_to_req_cpu = _packed_requests(
        num_tokens,
        num_reqs,
    )
    query_start_loc = query_start_loc_cpu.to(device)
    token_to_req = token_to_req_cpu.to(device)
    positions = torch.empty(num_tokens, dtype=torch.int64, device=device)
    slot_mapping = torch.empty(num_tokens, dtype=torch.int64, device=device)
    if reserve_block_zero:
        request_blocks = torch.randperm(block_nums - 1, device=device)[:num_reqs] + 1
    else:
        request_blocks = torch.randperm(block_nums, device=device)[:num_reqs]

    cursor = 0
    for req, length in enumerate(lengths):
        req_positions = torch.arange(
            length,
            dtype=torch.int64,
            device=device,
        )
        rows = slice(cursor, cursor + length)
        positions[rows] = req_positions
        slot_mapping[rows] = request_blocks[req] * capacity + req_positions % capacity
        cursor += length

    if invalid_slot_every > 0:
        slot_mapping[::invalid_slot_every] = -1

    kv_score = torch.randn(
        num_tokens,
        512 * compress_ratio,
        dtype=torch.float32,
        device=device,
    )
    rms_norm_weight = torch.randn(512, dtype=torch.bfloat16, device=device)
    latent_out = torch.empty(
        num_tokens,
        512,
        dtype=torch.bfloat16,
        device=device,
    )

    if compress_ratio == 2:
        state_cache = torch.randn(
            block_nums,
            capacity,
            1024,
            dtype=torch.float32,
            device=device,
        )
        args = (
            kv_score,
            positions,
            state_cache,
            slot_mapping,
            query_start_loc,
            token_to_req,
            rms_norm_weight,
            1e-20,
            compress_ratio,
            latent_out,
        )
    else:
        args = (
            kv_score,
            positions,
            None,
            slot_mapping,
            None,
            None,
            rms_norm_weight,
            1e-20,
            compress_ratio,
            latent_out,
        )
    return args, {}


def key_shape(binding):
    return (
        f"tokens{binding['num_tokens']}_reqs{binding['num_reqs']}_"
        f"blocks{binding.get('block_nums', binding['num_reqs'])}_"
        f"cr{binding['compress_ratio']}"
    )


def config(binding, dtype):
    compress_ratio = binding["compress_ratio"]
    num_tokens = binding["num_tokens"]
    num_reqs = binding["num_reqs"]
    block_nums = binding.get("block_nums", num_reqs)
    outputs = {
        "latent_out": {
            "shape": [num_tokens, 512],
            "dtype": "torch.bfloat16",
        }
    }
    if compress_ratio == 2:
        outputs["state_cache"] = {
            "shape": [block_nums, binding.get("capacity", 8), 1024],
            "dtype": "torch.float32",
        }

    inputs = {
        "kv_score": {
            "shape": [num_tokens, 512 * compress_ratio],
            "dtype": str(dtype),
        },
        "positions": {"shape": [num_tokens], "dtype": "torch.int64"},
        "slot_mapping": {"shape": [num_tokens], "dtype": "torch.int64"},
        "rms_norm_weight": {"shape": [512], "dtype": "torch.bfloat16"},
        "rms_norm_eps": {"scalar": 1e-20},
        "compress_ratio": {"scalar": compress_ratio},
        "latent_out": dict(outputs["latent_out"]),
    }
    if compress_ratio == 2:
        inputs.update(
            {
                "state_cache": dict(outputs["state_cache"]),
                "query_start_loc": {
                    "shape": [num_reqs + 1],
                    "dtype": "torch.int32",
                },
                "token_to_req_indices": {
                    "shape": [num_tokens],
                    "dtype": "torch.int32",
                },
            }
        )
    return {
        "inputs": inputs,
        "outputs": outputs,
        "dims": dict(binding),
    }
