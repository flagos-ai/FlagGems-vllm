"""Tunable launch parameters for the fused Q/K operators (A4 switch).

The four vLLM fused kernels pick their tile sizes and warp counts from the
shape alone, which is what made them pass the cross-chip acceptance line on
NVIDIA H100 and PPU-ZW810E without an autotuner. Vendor teams that need to
re-tune per chip can override each choice through the environment instead of
editing kernel code:

* ``FGV_QK_NORM_ROPE_HEAD_ROWS``      -- op2 rows-per-program cap (default 16)
* ``FGV_QK_NORM_ROPE_NUM_WARPS``      -- op2 num_warps (default: shape-derived)
* ``FGV_GATE_HEAD_BLOCK``             -- op4 HEAD_BLOCK (default: pow2(head_dim))
* ``FGV_GATE_ROT_HALF_BLOCK``         -- op4 ROT_HALF_BLOCK (default: pow2(rot/2))
* ``FGV_GATE_NUM_WARPS``              -- op4 num_warps (default: head_block // 64)
* ``FGV_MLA_HEAD_BLOCK``              -- op1 q-heads per program (default min(pow2(n), 16))
* ``FGV_MLA_Q_PE_NUM_WARPS``            -- op1 q_pe kernel warps (default 4)
* ``FGV_MLA_K_PE_CACHE_NUM_WARPS``      -- op1 k_pe/cache kernel warps (default 4)
* ``FGV_MLA_LORA_BLOCK``              -- op1 LORA_BLOCK (default: pow2(min(rank, 512)))
* ``FGV_FUSED_Q_QL_NOPE_BLOCK``       -- op3 QL_NOPE_BLOCK (default: pow2(nope_dim))
* ``FGV_FUSED_Q_NUM_WARPS``           -- op3 num_warps (default 1; occupancy-bound)
* ``FGV_QK_NORM_ROPE_NUM_STAGES``     -- op2 num_stages (default 2)
* ``FGV_GATE_NUM_STAGES``             -- op4 num_stages (default 2)
* ``FGV_GATE_SPLIT_QK``               -- op4 q/k launches: 1 = two
  constexpr-specialized launches (q, k), 0 = one merged launch; default keeps
  the historical behaviour (split on ``npu``, merged elsewhere)

Values are read once at import time. Anything unparseable falls back to the
default with a warning so a stray environment cannot silently mis-shape a
kernel. Keep defaults equal to the validated numbers unless the vendor pack
records its own evidence.
"""

import logging
import os

logger = logging.getLogger(__name__)


def _env_int(name: str, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("ignoring %s=%r (not an integer); using %r", name, raw, default)
        return default
    if value <= 0:
        logger.warning(
            "ignoring %s=%r (must be positive); using %r", name, raw, default
        )
        return default
    logger.debug("tunable override %s=%d (default %r)", name, value, default)
    return value


def token_heads_cap(default: int) -> int:
    """op2: max rows one program owns before shrinking for padding."""
    return _env_int("FGV_QK_NORM_ROPE_HEAD_ROWS", default)


def norm_rope_warps(computed: int) -> int:
    return _env_int("FGV_QK_NORM_ROPE_NUM_WARPS", computed)


def gate_head_block(computed: int) -> int:
    return _env_int("FGV_GATE_HEAD_BLOCK", computed)


def gate_rot_half_block(computed: int) -> int:
    return _env_int("FGV_GATE_ROT_HALF_BLOCK", computed)


def gate_warps(computed: int) -> int:
    return _env_int("FGV_GATE_NUM_WARPS", computed)


def mla_q_pe_warps(computed: int) -> int:
    """op1: num_warps for the q_pe rope kernel (default 4)."""
    return _env_int("FGV_MLA_Q_PE_NUM_WARPS", computed)


def mla_k_pe_cache_warps(computed: int) -> int:
    """op1: num_warps for the k_pe/cache kernel (default 4)."""
    return _env_int("FGV_MLA_K_PE_CACHE_NUM_WARPS", computed)


def norm_rope_stages(computed: int) -> int:
    """op2: num_stages for both rope kernels (default 2)."""
    return _env_int("FGV_QK_NORM_ROPE_NUM_STAGES", computed)


def gate_stages(computed: int) -> int:
    """op4: num_stages for the fused gate kernel (default 2)."""
    return _env_int("FGV_GATE_NUM_STAGES", computed)


def gate_split_qk(device_type: str) -> bool:
    """op4: use two constexpr-specialized launches (q, k) instead of one merged.

    Default reproduces the pre-existing behaviour exactly: split on Ascend
    (``npu``; the production path there is the token-tiled launch pair) and
    merged everywhere else.  ``FGV_GATE_SPLIT_QK=1/0`` overrides the default so
    the split form of the per-head kernel can be measured on other backends;
    the override never changes which kernel Ascend launches.
    """
    default = device_type == "npu"
    raw = os.environ.get("FGV_GATE_SPLIT_QK")
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "ignoring FGV_GATE_SPLIT_QK=%r (not an integer); using %r",
            raw,
            default,
        )
        return default
    if value not in (0, 1):
        logger.warning(
            "ignoring FGV_GATE_SPLIT_QK=%r (must be 0 or 1); using %r",
            raw,
            default,
        )
        return default
    return bool(value)


def mla_head_block(computed: int) -> int:
    return _env_int("FGV_MLA_HEAD_BLOCK", computed)


def mla_lora_block(computed: int) -> int:
    return _env_int("FGV_MLA_LORA_BLOCK", computed)


def fused_q_ql_nope_block(computed: int) -> int:
    return _env_int("FGV_FUSED_Q_QL_NOPE_BLOCK", computed)


def fused_q_warps(computed: int) -> int:
    return _env_int("FGV_FUSED_Q_NUM_WARPS", computed)
