# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP4 MLA storage constants, backend selection, and kernel tuning policy."""

import functools
import importlib.util
import inspect
import os
import threading
from typing import TYPE_CHECKING, Any, Literal, Optional

from tensorrt_llm._errors import UnsupportedError
from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from .cache_layout import Fp4MlaCacheLayout

HP_BLOCK_SIZE: int = 16


FP4_BLOCK_SIZE: int = 16


FP4_MLA_TOKENS_PER_BLOCK: int = 128


FP4_MLA_SCALE_ROW_GROUP: int = 128


FP4_MLA_SCALE_COL_GROUP: int = 4


FP4_MLA_P_GLOBAL_SCALE: float = 448.0 * 6.0


FP4_MLA_Q_STATIC_AMAX: float = 400.0


FP4_MLA_KV_STATIC_AMAX: float = 30.0


FP4_MLA_Q_GLOBAL_SCALE: float = FP4_MLA_P_GLOBAL_SCALE / FP4_MLA_Q_STATIC_AMAX


FP4_MLA_KV_GLOBAL_SCALE: float = FP4_MLA_P_GLOBAL_SCALE / FP4_MLA_KV_STATIC_AMAX


# Max finite e4m3 magnitude for FP4 MLA block-scale clamping.
FP4_MLA_E4M3_MAX: float = 448.0


FP4_MLA_Q_RESIDUAL_DIM: int = 64


FP4_MLA_K_RESIDUAL_DIM: int = FP4_MLA_Q_RESIDUAL_DIM


FP4_MLA_Q_PREFIX_DIM: int = 512


FP4_MLA_Q_PREFIX_BLOCK_DIM: int = 256


FP4_MLA_Q1_PREFIX_BLOCK_DIM: int = 512


FP4_MLA_Q_LOGICAL_DIM: int = FP4_MLA_Q_PREFIX_DIM + 2 * FP4_MLA_Q_RESIDUAL_DIM


FP4_MLA_Q_PACKED_DIM: int = FP4_MLA_Q_LOGICAL_DIM // 2


FP4_MLA_Q_SF_GROUPS: int = FP4_MLA_Q_LOGICAL_DIM // FP4_BLOCK_SIZE


FP4_MLA_ATTENTION_BACKEND_ENV = "TRTLLM_FP4_MLA_ATTENTION_BACKEND"

_FP4_MLA_RETIRED_TRITON_ENV = (
    "TRTLLM_FP4_MLA_PREPACK_V",
    "TRTLLM_FP4_MLA_TRITON_PREPACK_V",
    "TRTLLM_FP4_MLA_SHARE_V_PACK_STORAGE",
)

_FP8_CONTEXT_SUPPORTED_SMS = frozenset((90, 100, 103, 107, 120))


FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE_ENV = "TRTLLM_FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE"


FP4_MLA_FOLD_Q_ENV = "TRTLLM_FP4_MLA_FOLD_Q"
FP4_MLA_BLOCK_V_ENV = "TRTLLM_FP4_MLA_BLOCK_V"
FP4_MLA_PAGE_STATS_NUM_WARPS_ENV = "TRTLLM_FP4_MLA_PAGE_STATS_NUM_WARPS"
FP4_MLA_PV_NUM_WARPS_ENV = "TRTLLM_FP4_MLA_PV_NUM_WARPS"
FP4_MLA_LAZY_ANCHOR_LOG2_ENV = "TRTLLM_FP4_MLA_LAZY_ANCHOR_LOG2"
CUTEDSL_VERBOSE_COMPILE_ENV = "TRTLLM_CUTEDSL_VERBOSE_COMPILE"


_FP4_MLA_CUTEDSL_BACKEND = "cutedsl"


_FP4_MLA_K_RESIDUAL_BACKENDS = ("triton", _FP4_MLA_CUTEDSL_BACKEND)


_FP4_MLA_Q1_KV_BLOCKS_SMALL_BATCH = 4


_FP4_MLA_Q1_KV_BLOCKS_MEDIUM_BATCH = 16


_FP4_MLA_Q1_KV_BLOCKS_LARGE_BATCH = 32


_FP4_MLA_Q1_KV_MEDIUM_BATCH_THRESHOLD = 256


_FP4_MLA_Q1_KV_LARGE_BATCH_THRESHOLD = 512


_FP4_MLA_Q1_PREFIX_PAIR_BATCH_THRESHOLD = 640


_FP4_MLA_Q1_PREFIX_GROUP4_BATCH_THRESHOLD = 768


_HPUpdatePhase = Literal["context", "generation"]


_FP4_MLA_PAGE_TABLE_TILE_SIZE = 128


_FP4_MLA_MAX_GRID_Z = 65_535
_FP4_MLA_MAX_REDUCE_GROUPS = 64


# Environment helpers


def _env_enabled_default(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _env_flag_not_disabled(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def fp4_mla_cache_layout(kv_cache_manager: object) -> Optional["Fp4MlaCacheLayout"]:
    """The FP4 MLA cache layout a KV cache manager holds; None for a manager without one."""
    return getattr(kv_cache_manager, "fp4_mla_layout", None)


def has_fp4_mla_cache_layout(kv_cache_manager: object) -> bool:
    """Whether ``kv_cache_manager`` stores its MLA latent cache in the FP4 MLA layout."""
    return fp4_mla_cache_layout(kv_cache_manager) is not None


def _fp4_mla_cutedsl_fused_v_transpose_enabled() -> bool:
    return _env_enabled_default(FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE_ENV, False)


def _cutedsl_verbose_compile_enabled() -> bool:
    """Whether a CuTe DSL compilation leaves the PyIR status lines on stdout."""
    return _env_enabled_default(CUTEDSL_VERBOSE_COMPILE_ENV, False)


# Held by a CuTe DSL compilation of the FP4 MLA kernels: it switches the DSL's
# process-wide PyIR frontend and may filter sys.stdout while it runs, and both
# are restored correctly only when compilations do not overlap.
_CUTEDSL_COMPILE_LOCK = threading.RLock()


FP4_MLA_PACKED_Q_ENV = "TRTLLM_FP4_MLA_PACKED_Q"
# four-CTA-cluster (4x) decode (fp4_mla_cutedsl_4x.py): the four-CTA-cluster variant of the FP4 MLA decode kernel
# (256 packed [token, head] rows of one request per cluster, two CTA pairs splitting the KV tiles and exchanging P
# over DSMEM; same FP4 operands as the two-CTA packed kernel). Opt-in sub-selection of the cutedsl backend for even-q
# MTP shapes (see fp4_mla_cutedsl_4x_host.envelope_reason_static). Default off.
FP4_MLA_CUTEDSL_4X_ENV = "TRTLLM_FP4_MLA_CUTEDSL_4X"
# Packed decode: each request owns a 128-row-padded block of [query token, head]
# Q rows, the kernel splits KV across grid.z tasks and reads per-row causal
# bounds, so no Q padding/copies, no Q replication, and Helix stays split.
_FP4_MLA_PACKED_MAX_M = 1024
_FP4_MLA_PACKED_MAX_SPLITS = 16
_FP4_MLA_PACKED_MIN_TILES_PER_SPLIT = 2
_FP4_MLA_SPLIT_KV_ENV = "TRTLLM_FP4_MLA_SPLIT_KV"
FP4_MLA_PACKED_WAVE_PLAN_ENV = "TRTLLM_FP4_MLA_PACKED_WAVE_PLAN"


def _fp4_mla_packed_wave_plan_enabled() -> bool:
    """Enable the optional wave simulation only when explicitly requested."""
    return _env_enabled_default(FP4_MLA_PACKED_WAVE_PLAN_ENV, False)


# Packed decode launches its split budget (grid.z slots past one per request) only for steps whose balanced
# plan splits a request; an even step launches one task per request, without plan, reduction or empty slots.
# Decode graphs are keyed by that decision (packed_plan.packed_split_variants). 0 restores the budget always.
FP4_MLA_SPLIT_ON_DEMAND_ENV = "TRTLLM_FP4_MLA_SPLIT_ON_DEMAND"


def _fp4_mla_split_on_demand_enabled() -> bool:
    """Whether the packed decode launches its split budget only for steps that split (default on)."""
    return _env_enabled_default(FP4_MLA_SPLIT_ON_DEMAND_ENV, True)


def _fp4_mla_cutedsl_4x_enabled() -> bool:
    """Whether the 4x kernel may replace the packed 2x decode inside its envelope (default off)."""
    return _env_enabled_default(FP4_MLA_CUTEDSL_4X_ENV, False)


def _fp4_mla_packed_q_enabled() -> bool:
    """Whether decode uses the packed per-request Q layout (mufu16 CuTe DSL only)."""
    return (
        _env_enabled_default(FP4_MLA_PACKED_Q_ENV, True)
        and _fp4_mla_attention_backend() == _FP4_MLA_CUTEDSL_BACKEND
        and not _fp4_mla_cutedsl_fused_v_transpose_enabled()
    )


def _fp4_mla_packed_rows_per_seq(num_heads: int, query_len: int) -> int:
    """Rows one request owns in the packed Q layout, or 0 when packing is off."""
    if not _fp4_mla_packed_q_enabled() or num_heads <= 0 or query_len <= 0:
        return 0
    rows = _ceil_div(num_heads * query_len, FP4_MLA_SCALE_ROW_GROUP) * FP4_MLA_SCALE_ROW_GROUP
    return rows if rows <= _FP4_MLA_PACKED_MAX_M else 0


def _fp4_mla_fold_q_enabled() -> bool:
    return os.environ.get(FP4_MLA_FOLD_Q_ENV, "1") != "0"


def _fp4_mla_split_kv_override() -> str:
    return os.getenv(_FP4_MLA_SPLIT_KV_ENV, "auto")


def _env_int(name: str, default: Optional[int] = None) -> Optional[int]:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return float(value)


def resolve_fp4_mla_lazy_anchor_rebase_log2(default: float) -> float:
    threshold = _env_float(FP4_MLA_LAZY_ANCHOR_LOG2_ENV, default)
    if not 0.0 <= threshold <= 8.0:
        raise ValueError(f"{FP4_MLA_LAZY_ANCHOR_LOG2_ENV} must be in [0, 8], got {threshold}")
    return threshold


def _fp4_mla_attention_backend() -> str:
    backend = os.getenv(FP4_MLA_ATTENTION_BACKEND_ENV)
    if backend:
        return backend.lower()
    if get_sm_version() == 107 and _cutedsl_backend_available():
        return _FP4_MLA_CUTEDSL_BACKEND
    return "triton"


def fp4_mla_generation_backend_supported(sm_version: int, backend: str) -> bool:
    """Static hardware/backend eligibility shared by validation and generation."""
    return backend in _FP4_MLA_K_RESIDUAL_BACKENDS and (
        sm_version == 107 or (backend == "triton" and is_blackwell_datacenter(sm_version))
    )


def require_fp4_mla_fp8_context_support(sm_version: int | None = None) -> None:
    """Validate the worker's FP8 context FMHA support for an NVFP4 MLA cache."""
    sm_version = get_sm_version() if sm_version is None else sm_version
    if sm_version not in _FP8_CONTEXT_SUPPORTED_SMS:
        supported_sms = ", ".join(str(version) for version in sorted(_FP8_CONTEXT_SUPPORTED_SMS))
        raise UnsupportedError(
            f"NVFP4 MLA context does not support SM{sm_version}. Supported SM versions: "
            f"{supported_sms}. Change kv_cache_config.dtype to a supported KV-cache precision."
        )


def validate_fp4_mla_backend(sm_version: int, *, context_only: bool, helix: bool) -> None:
    """Validate the attention path used by this worker's NVFP4 KV cache."""
    retired_variables = [name for name in _FP4_MLA_RETIRED_TRITON_ENV if name in os.environ]
    if retired_variables:
        logger.warning_once(
            "Triton V prepacking was removed; these variables have no effect: "
            + ", ".join(retired_variables),
            key="fp4_mla_retired_triton_prepack",
        )
    if context_only:
        require_fp4_mla_fp8_context_support(sm_version)
        return
    backend = _fp4_mla_attention_backend()
    if not fp4_mla_generation_backend_supported(sm_version, backend):
        override = os.getenv(FP4_MLA_ATTENTION_BACKEND_ENV)
        selected = f" ({FP4_MLA_ATTENTION_BACKEND_ENV}={override})" if override else ""
        raise UnsupportedError(
            f"NVFP4 KV cache selects FP4 MLA generation, which does not support "
            f"SM{sm_version} with {backend}{selected}. Use Triton on SM100/SM103, "
            "or Triton/CuTe DSL on SM107."
        )
    if helix and backend != _FP4_MLA_CUTEDSL_BACKEND:
        raise UnsupportedError("FP4 MLA Helix generation requires the CuTe DSL backend.")
    if backend == _FP4_MLA_CUTEDSL_BACKEND and not _cutedsl_backend_available():
        raise UnsupportedError(
            "FP4 MLA CuTe DSL backend is unavailable. Install a CuTe DSL build with "
            "the tcgen05 descriptor K-segment offset and cuda-python, or select "
            f"{FP4_MLA_ATTENTION_BACKEND_ENV}=triton."
        )


# Modules the FP4 MLA CuTe DSL kernels import.
_CUTEDSL_REQUIRED_MODULES = (
    "cutlass.cute",
    "cutlass.experimental",
    "cuda.bindings.driver",
)


def _cutedsl_dsl_supports_fp4_mla_kernels() -> bool:
    """Whether the installed CuTe DSL has the descriptor API the kernels use.

    The kernels build tcgen05 shared-memory descriptors with a K-segment
    offset, which the public nvidia-cutlass-dsl release does not provide.
    """
    from cutlass.experimental.primitives import Tcgen05SmemDesc

    return "k_segment_offset" in inspect.signature(Tcgen05SmemDesc.build).parameters


@functools.cache
def _cutedsl_backend_available() -> bool:
    try:
        if not all(
            importlib.util.find_spec(module) is not None for module in _CUTEDSL_REQUIRED_MODULES
        ):
            return False
        return _cutedsl_dsl_supports_fp4_mla_kernels()
    except ImportError:
        return False


def _fp4_mla_cutedsl_kernel_module() -> Any:
    if _fp4_mla_cutedsl_fused_v_transpose_enabled():
        from . import fp4_mla_cutedsl_mufu16_fused_v_transpose

        return fp4_mla_cutedsl_mufu16_fused_v_transpose

    from . import fp4_mla_cutedsl_mufu16

    return fp4_mla_cutedsl_mufu16


def _ceil_div(lhs: int, rhs: int) -> int:
    return (lhs + rhs - 1) // rhs


def _fp4_mla_q1_kv_blocks_per_program(num_gen: int, v_head_dim: int) -> int:
    """Select the Q1 KV work per program without changing the launch boundary."""
    large_batch_block_dim = _FP4_MLA_Q1_KV_BLOCKS_LARGE_BATCH * FP4_BLOCK_SIZE
    if num_gen >= _FP4_MLA_Q1_KV_LARGE_BATCH_THRESHOLD and v_head_dim % large_batch_block_dim == 0:
        return _FP4_MLA_Q1_KV_BLOCKS_LARGE_BATCH
    medium_batch_block_dim = _FP4_MLA_Q1_KV_BLOCKS_MEDIUM_BATCH * FP4_BLOCK_SIZE
    if (
        num_gen >= _FP4_MLA_Q1_KV_MEDIUM_BATCH_THRESHOLD
        and v_head_dim % medium_batch_block_dim == 0
    ):
        return _FP4_MLA_Q1_KV_BLOCKS_MEDIUM_BATCH
    small_batch_block_dim = _FP4_MLA_Q1_KV_BLOCKS_SMALL_BATCH * FP4_BLOCK_SIZE
    if v_head_dim % small_batch_block_dim == 0:
        return _FP4_MLA_Q1_KV_BLOCKS_SMALL_BATCH
    return 1


def _fp4_mla_q1_prefix_blocks_per_program(
    num_gen: int,
    q1_kv_blocks_per_program: int,
) -> int:
    """Select rolled Q-prefix work only when the batch keeps it efficient."""
    max_prefix_blocks = FP4_MLA_Q_PREFIX_DIM // FP4_MLA_Q1_PREFIX_BLOCK_DIM
    if (
        num_gen >= _FP4_MLA_Q1_PREFIX_PAIR_BATCH_THRESHOLD
        and q1_kv_blocks_per_program == _FP4_MLA_Q1_KV_BLOCKS_LARGE_BATCH
    ):
        if num_gen >= _FP4_MLA_Q1_PREFIX_GROUP4_BATCH_THRESHOLD:
            return min(4, max_prefix_blocks)
        return min(2, max_prefix_blocks)
    return 1
