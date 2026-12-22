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

from enum import Enum


class vendors(Enum):
    NVIDIA = 0
    CAMBRICON = 1
    METAX = 2
    ILUVATAR = 3
    MTHREADS = 4
    KUNLUNXIN = 5
    HYGON = 6
    AMD = 7
    AIPU = 8
    ASCEND = 9
    TSINGMICRO = 10
    SUNRISE = 11
    ENFLAME = 12
    SPACEMIT = 13
    THEAD = 14
    ARM = 15
    BIREN = 16
    EVAS = 17

    @classmethod
    def get_all_vendors(cls) -> dict:
        vendorDict = {}
        for member in cls:
            vendorDict[member.name.lower()] = member
        return vendorDict


DEFAULT_STRATEGIES = {
    "addmm": ["align32", "align32", "align32"],
    "addmm_sqmma": ["align32", "align32", "align32"],
    "baddbmm": ["align32", "align32", "align32"],
    "bmm": ["align32", "align32", "align32", "align32", "align32"],
    "bmm_sqmma": ["align32", "align32", "align32"],
    "compute_global_topk_indices_and_lens": ["align32", "align32"],
    "fused_marlin_moe_w4a16_int4": [
        "align32",
        "align32",
        "align32",
        "align32",
        "default",
        "default",
    ],
    "fused_marlin_moe_w4a16_int4_gemm_silu": [
        "align32",
        "align32",
        "align32",
        "align32",
        "default",
        "default",
        "default",
    ],
    "fused_marlin_moe_w4a16_mxfp4": [
        "align32",
        "align32",
        "align32",
        "align32",
        "default",
    ],
    "fused_marlin_moe_w4a16_mxfp4_gemm_silu": [
        "align32",
        "align32",
        "align32",
        "default",
    ],
    "gemv": ["align32", "align32", "align32", "default"],
    "mm": ["align32", "align32", "align32", "align32", "align32"],
    "mm_sqmma": ["align32", "align32", "align32", "default"],
    "mm_general_tma": [
        "align32",
        "align32",
        "align32",
        "align32",
        "align32",
        "default",
    ],
    "mv": ["align32", "align32"],
    "mul": ["align32", "default"],
    "sparse_attention": ["align32", "align32", "align32"],
    "w8a8_block_fp8_general": [
        "align32",
        "align32",
        "align32",
        "align32",
        "align32",
    ],
    "w8a8_block_fp8_general_splitk": [
        "align32",
        "align32",
        "align32",
        "align32",
        "align32",
    ],
    "w8a8_block_fp8_general_tma": [
        "align32",
        "align32",
        "align32",
        "align32",
        "align32",
        "default",
    ],
    "w8a8_block_fp8_bmm": ["default", "align32", "align32", "align32"],
    "w8a8_block_fp8_bmm_general": [
        "default",
        "align32",
        "align32",
        "align32",
        "align32",
        "align32",
    ],
    "w8a8_block_fp8_bmm_splitk": [
        "default",
        "align32",
        "align32",
        "align32",
        "align32",
        "align32",
    ],
    "w8a8_block_fp8_matmul": ["align32", "align32", "align32", "align32", "align32"],
    "w8a8_block_fp8_swap_ab": ["default", "default", "default", "default", "default"],
    "w8a8_block_fp8_swap_ab_splitk": [
        "default",
        "default",
        "default",
        "default",
        "default",
    ],
    "w8a8_block_fp8_short_k256": [
        "default",
        "default",
        "default",
        "default",
        "default",
    ],
    "w8a8_block_int8_matmul": [
        "default",
        "default",
        "default",
        "default",
        "default",
        "default",
    ],
    "w8a8_block_int8_swap": [
        "default",
        "default",
        "default",
        "default",
        "default",
        "default",
    ],
    "w8a8_block_int8_gemv": ["default", "default"],
    "w8a8_block_int8_general": ["default"] * 5,
    "w8a8_block_int8_gemv_block": ["default"] * 4,
    "w8a8_block_int8_splitk": ["default"] * 5,
    "w8a8_block_int8_pipeline": ["default"] * 6,
    "w8a8_block_int8_group_reduce": ["default"] * 6,
    "w8a8_block_int8_stream": ["default"] * 5,
    "mm_splitk": ["align32", "align32", "align32", "align32", "align32"],
}

OP_KEY_ORDERS = {
    "addmm": ["M", "N", "K"],
    "addmm_sqmma": ["M", "N", "K"],
    "bmm": ["M", "N", "K", "stride_am", "stride_bk"],
    "bmm_sqmma": ["M", "N", "K"],
    "baddbmm": ["M", "N", "K"],
    "compute_global_topk_indices_and_lens": ["topk", "num_tokens"],
    "fused_marlin_moe_w4a16_int4": [
        "N",
        "K",
        "EM",
        "BLOCK_SIZE_M",
        "MUL_ROUTED_WEIGHT",
        "top_k",
    ],
    "fused_marlin_moe_w4a16_int4_gemm_silu": [
        "N",
        "K",
        "EM",
        "BLOCK_SIZE_M",
        "APPLY_ROUTER_WEIGHT_BEFORE_SILU",
        "APPLY_ROUTER_WEIGHT_AFTER_SILU",
        "top_k",
    ],
    "fused_marlin_moe_w4a16_mxfp4": [
        "N",
        "K",
        "EM_BUCKET",
        "BLOCK_SIZE_M",
        "SWAP_AB",
    ],
    "fused_marlin_moe_w4a16_mxfp4_gemm_silu": [
        "N",
        "K",
        "BLOCK_SIZE_M",
        "SWAP_AB",
    ],
    "gemv": ["M", "K", "stride_am", "stride_bk"],
    "mm": ["M", "N", "K", "stride_am", "stride_bk"],
    "mm_sqmma": ["M", "N", "K", "dtype"],
    "mm_general_tma": ["M", "N", "K", "stride_am", "stride_bk", "dtype"],
    "mv": ["M", "N"],
    "mul": ["n_elements", "dtype"],
    "sparse_attention": ["topk", "H_ACTUAL", "D"],
    "w8a8_block_fp8_general": ["M", "N", "K", "stride_am", "stride_bk"],
    "w8a8_block_fp8_general_splitk": ["M", "N", "K", "stride_am", "stride_bk"],
    "w8a8_block_fp8_general_tma": ["M", "N", "K", "stride_am", "stride_bk", "dtype"],
    "w8a8_block_fp8_bmm": ["B", "M_aligned", "N", "K"],
    "w8a8_block_fp8_bmm_general": ["B", "M", "N", "K", "stride_xm", "stride_yk"],
    "w8a8_block_fp8_bmm_splitk": ["B", "M", "N", "K", "stride_xm", "stride_yk"],
    "w8a8_block_fp8_matmul": ["M", "N", "K", "stride_am", "stride_bk"],
    "w8a8_block_fp8_swap_ab": ["M", "N", "K", "stride_am", "stride_bk"],
    "w8a8_block_fp8_swap_ab_splitk": ["M", "N", "K", "stride_am", "stride_bk"],
    "w8a8_block_fp8_short_k256": ["M", "N", "K", "stride_am", "stride_bk"],
    "w8a8_block_int8_matmul": ["M", "N", "K", "GROUP_N", "GROUP_K", "SPLITS"],
    "w8a8_block_int8_swap": ["M", "N", "K", "GROUP_N", "GROUP_K", "SPLITS"],
    "w8a8_block_int8_gemv": ["N", "K"],
    "w8a8_block_int8_general": ["M", "N", "K", "GROUP_N", "GROUP_K"],
    "w8a8_block_int8_gemv_block": ["N", "K", "GROUP_N", "GROUP_K"],
    "w8a8_block_int8_splitk": ["M", "N", "K", "GROUP_N", "GROUP_K"],
    "w8a8_block_int8_pipeline": [
        "MR",
        "NR",
        "K",
        "SCALE_MAJOR",
        "DIRECT_A",
        "DIRECT_B",
    ],
    "w8a8_block_int8_group_reduce": ["M", "N", "G", "BM", "BN", "RG"],
    "w8a8_block_int8_stream": ["MR", "NR", "K", "PRELOAD", "M"],
    "mm_splitk": ["M", "N", "K", "stride_am", "stride_bk"],
}


# Mapping from vendor name to torch attribute for quick detection
_VENDOR_TORCH_ATTR = {
    "ascend": "npu",
    "cambricon": "mlu",
    "enflame": "gcu",
    "hygon": "__hcu_version__",
    "iluvatar": "corex",
    "mthreads": "musa",
    "sunrise": "ptpu",
    "biren": "supa",
    "evas": "lpu",
}

__all__ = [
    "vendors",
    "DEFAULT_STRATEGIES",
    "OP_KEY_ORDERS",
    "_VENDOR_TORCH_ATTR",
]
