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

"""Benchmark fused_save_compress_norm against the vendor-native baseline."""

import pytest
import torch

import flaggems_vllm

from . import base

VENDOR = flaggems_vllm.vendor_name

# Vendors whose vLLM build exposes the native CUDA implementation.
VLLM_NATIVE_VENDORS = {
    "nvidia",
    "hygon",
    "mthreads",
    "thead",
}
ASCEND_STATE_BLOCK = 32
OP_NAME = "fused_save_compress_norm"
DTYPES = [torch.float32]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None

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


_SHAPES = [
    (num_tokens, num_reqs, block_nums, compress_ratio)
    for num_tokens, num_reqs, block_nums in SHAPE_TRIPLES
    for compress_ratio in (1, 2)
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


def _resolve_ascend_baseline():
    global NATIVE_UNAVAILABLE_REASON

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


def _resolve_vllm_baseline():
    global NATIVE_UNAVAILABLE_REASON

    try:
        if VENDOR == "metax":
            from vllm_metax.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
                fused_save_compress_norm,
            )
        else:
            from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
                fused_save_compress_norm,
            )
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{type(exc).__name__}: {exc}"
        return None
    if not callable(fused_save_compress_norm):
        NATIVE_UNAVAILABLE_REASON = "vllm fused_save_compress_norm is not callable"
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return fused_save_compress_norm


def _get_baseline_op():
    if VENDOR == "ascend":
        return _resolve_ascend_baseline()
    if VENDOR == "metax" or VENDOR in VLLM_NATIVE_VENDORS:
        return _resolve_vllm_baseline()
    return None


def _get_supported_dtypes():
    return list(DTYPES)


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


def _build_inputs(binding, dtype, device):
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


def _key_shape(binding):
    return (
        f"tokens{binding['num_tokens']}_reqs{binding['num_reqs']}_"
        f"blocks{binding.get('block_nums', binding['num_reqs'])}_"
        f"cr{binding['compress_ratio']}"
    )


def _binding_from_args(args):
    kv_score = args[0]
    compress_ratio = int(args[8])
    num_tokens = int(kv_score.shape[0])
    if compress_ratio == 2:
        state_cache = args[2]
        query_start_loc = args[4]
        num_reqs = int(query_start_loc.numel()) - 1
        block_nums = int(state_cache.shape[0])
    else:
        for tokens, reqs, blocks in SHAPE_TRIPLES:
            if tokens == num_tokens:
                num_reqs, block_nums = reqs, blocks
                break
        else:
            raise ValueError(f"unexpected fused_save_compress_norm shape: {num_tokens}")
    return {
        "num_tokens": num_tokens,
        "num_reqs": num_reqs,
        "block_nums": block_nums,
        "compress_ratio": compress_ratio,
    }


def _input_fn(shape, dtype, device):
    num_tokens, num_reqs, block_nums, compress_ratio = shape
    binding = {
        "num_tokens": int(num_tokens),
        "num_reqs": int(num_reqs),
        "block_nums": int(block_nums),
        "compress_ratio": int(compress_ratio),
    }
    if VENDOR == "ascend" and compress_ratio == 2:
        binding.update(
            {
                "capacity": ASCEND_STATE_BLOCK,
                "reserve_block_zero": True,
            }
        )
    args, _ = _build_inputs(binding, dtype, device)
    yield args


class FusedSaveCompressNormBenchmark(base.GenericBenchmarkExcluse1D):
    DEFAULT_SHAPE_DESC = "num_tokens, num_reqs, block_nums, compress_ratio"
    BASELINE_METRICS = ("latency_base", "speedup")

    def init_user_config(self):
        super().init_user_config()
        if self.torch_op is None:
            self.to_bench_metrics = [
                metric
                for metric in self.to_bench_metrics
                if metric not in self.BASELINE_METRICS
            ]

    def set_shapes(self, shape_file_path=None):
        _ = shape_file_path
        self.shapes = list(_SHAPES)

    def record_shapes(self, *args, **kwargs):
        return dict(
            baseline_key=_key_shape(_binding_from_args(args)),
            inputs=super().record_shapes(*args, **kwargs),
        )

    def get_latency(self, op, *args, **kwargs):
        # The operator is in-place. Give each implementation an independent
        # copy so baseline state updates cannot affect the FlagGems timing.
        isolated_args = tuple(
            value.clone() if isinstance(value, torch.Tensor) else value
            for value in args
        )
        return super().get_latency(op, *isolated_args, **kwargs)


@pytest.mark.fused_save_compress_norm
def test_fused_save_compress_norm():
    baseline_op = _get_baseline_op()

    bench = FusedSaveCompressNormBenchmark(
        input_fn=_input_fn,
        op_name=OP_NAME,
        torch_op=baseline_op,
        gems_op=flaggems_vllm.fused_save_compress_norm,
        dtypes=_get_supported_dtypes(),
        is_inplace=IS_INPLACE,
    )

    bench.run()
