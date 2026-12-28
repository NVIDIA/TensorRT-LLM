# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Target-local kernel: specialized for 8-GPU (Ulysses=8) SM100 BF16 ragged-delegation / direct-P2P path.

"""Direct zero-overhead cuBLASLt BF16 tactic-pinned matmul & exhaustive SM100 autotuner.

Targets MiniMax-H3 BF16 TN projections ``Y = X @ W^T`` (column-major ``D = op(A) @ op(B)`` with
``A = W [K, N]`` col-major ``OP_T``, ``B = X [K, M]`` col-major ``OP_N``, ``D = Y [N, M]`` col-major):
  - FFN DownProj: ``K = 14336, N = 5376``
  - Attn OutProj: ``K = 7168,  N = 5376``

Design highlights:
  1. Direct ``ctypes`` binding to ``libcublasLt.so`` (already loaded by PyTorch) with verified
     CUDA 12.6..13.5 C ABI types and struct layouts (96-byte ``cublasLtMatmulHeuristicResult_t``,
     64-byte ``cublasLtMatmulAlgo_t``, 2-byte ``uint16_t`` inner/cluster shape config attrs).
  2. Zero per-call descriptor/workspace allocations and zero host-device synchronization on the
     hot path: handles, workspaces, ``MatmulDesc``, ``MatrixLayout``, and validated
     ``cublasLtMatmulAlgo_t`` descriptors are cached per ``(device, M, N, K)``.
  3. Submits asynchronously onto ``torch.cuda.current_stream(device).cuda_stream``, making the
     kernel 100% CUDA-graph capture compatible and Dynamo/Inductor fullgraph-safe via
     ``torch.library.custom_op("trtllm::minimax_h3_v2_cublaslt_pinned_bf16_u8")``.
  4. Supports both exhaustive offline discovery (``requestedAlgoCount=128`` heuristics +
     cross-``M`` seed transfer + ``cublasLtMatmulAlgoGetIds`` & ``AlgoCapGetAttribute`` sweep over
     tile IDs, stages, 2-CTA cluster shapes, split-K, swizzle, and custom options up to 3) and
     zero-stall production lookup via exact-``M`` / range / optional padded-``M`` JSON tactic
     tables with graceful ``F.linear`` fallback.
"""

from __future__ import annotations

import ctypes
import glob
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from ..ops.target_policy import get_target_policy

try:
    from tensorrt_llm._utils import get_sm_version as _trtllm_get_sm_version
except Exception:  # noqa: BLE001
    _trtllm_get_sm_version = None

try:
    from tensorrt_llm.logger import logger as _trtllm_logger
except Exception:  # noqa: BLE001
    import logging

    _trtllm_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# MiniMax-H3 projection geometry & dispatch constants
# ---------------------------------------------------------------------------
H3_DOWN_PROJ_K = 14336
H3_DOWN_PROJ_N = 5376
H3_OUT_PROJ_K = 7168
H3_OUT_PROJ_N = 5376

H3_CUBLASLT_PIN_MIN_ROWS = 1024
H3_CUBLASLT_PIN_MAX_ROWS = 8192

SUPPORTED_PROJECTION_SHAPES: dict[tuple[int, int], str] = {
    (H3_DOWN_PROJ_K, H3_DOWN_PROJ_N): "down_proj",
    (H3_OUT_PROJ_K, H3_OUT_PROJ_N): "out_proj",
}

DEFAULT_WORKSPACE_BYTES = 32 * 1024 * 1024  # 32 MiB (matches PyTorch cuBLASLt workspace)
DEFAULT_CONFIG_PATH: Path | None = None

# ---------------------------------------------------------------------------
# Verified CUDA 12.6..13.5 cuBLAS / cuBLASLt C ABI enums
# ---------------------------------------------------------------------------
CUBLAS_STATUS_SUCCESS = 0

# cudaDataType_t
CUDA_R_32F = 0
CUDA_R_16F = 2
CUDA_R_16BF = 14

# cublasComputeType_t
CUBLAS_COMPUTE_32F = 68

# cublasOperation_t
CUBLAS_OP_N = 0
CUBLAS_OP_T = 1

# cublasLtMatmulDescAttributes_t
CUBLASLT_MATMUL_DESC_COMPUTE_TYPE = 0
CUBLASLT_MATMUL_DESC_SCALE_TYPE = 1
CUBLASLT_MATMUL_DESC_POINTER_MODE = 2
CUBLASLT_MATMUL_DESC_TRANSA = 3
CUBLASLT_MATMUL_DESC_TRANSB = 4
CUBLASLT_MATMUL_DESC_EPILOGUE = 7

# cublasLtEpilogue_t
CUBLASLT_EPILOGUE_DEFAULT = 1

# cublasLtPointerMode_t
CUBLASLT_POINTER_MODE_HOST = 0
CUBLASLT_POINTER_MODE_DEVICE = 1
CUBLASLT_POINTER_MODE_DEVICE_VECTOR = 2
CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO = 3
CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST = 4

# cublasLtMatmulPreferenceAttributes_t
CUBLASLT_MATMUL_PREF_SEARCH_MODE = 0
CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1

# cublasLtMatmulSearch_t
CUBLASLT_SEARCH_BEST_FIT = 0
CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID = 1

# cublasLtMatmulAlgoConfigAttributes_t
CUBLASLT_ALGO_CONFIG_ID = 0  # int32_t (read-only)
CUBLASLT_ALGO_CONFIG_TILE_ID = 1  # uint32_t
CUBLASLT_ALGO_CONFIG_SPLITK_NUM = 2  # int32_t / uint32_t
CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME = 3  # uint32_t
CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING = 4  # uint32_t
CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION = 5  # uint32_t
CUBLASLT_ALGO_CONFIG_STAGES_ID = 6  # uint32_t
CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID = 7  # uint16_t (2 bytes!)
CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID = 8  # uint16_t (2 bytes!)

# cublasLtMatmulAlgoCapAttributes_t
CUBLASLT_ALGO_CAP_SPLITK_SUPPORT = 0  # int32_t
CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK = 1  # uint32_t
CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT = 2  # uint32_t
CUBLASLT_ALGO_CAP_TILE_IDS = 6  # uint32_t[]
CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX = 7  # int32_t
CUBLASLT_ALGO_CAP_POINTER_MODE_MASK = 11  # uint32_t
CUBLASLT_ALGO_CAP_STAGES_IDS = 13  # uint32_t[]

# cublasLtReductionScheme_t
CUBLASLT_REDUCTION_SCHEME_NONE = 0
CUBLASLT_REDUCTION_SCHEME_INPLACE = 1
CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE = 2
CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE = 4

# cublasLtClusterShape_t (uint16_t)
CUBLASLT_CLUSTER_SHAPE_AUTO = 0
CUBLASLT_CLUSTER_SHAPE_1x1x1 = 2
CUBLASLT_CLUSTER_SHAPE_2x1x1 = 3
CUBLASLT_CLUSTER_SHAPE_4x1x1 = 4
CUBLASLT_CLUSTER_SHAPE_1x2x1 = 5
CUBLASLT_CLUSTER_SHAPE_2x2x1 = 6
CUBLASLT_CLUSTER_SHAPE_4x2x1 = 7
CUBLASLT_CLUSTER_SHAPE_1x4x1 = 8
CUBLASLT_CLUSTER_SHAPE_2x4x1 = 9
CUBLASLT_CLUSTER_SHAPE_4x4x1 = 10

MULTI_CTA_CLUSTER_SHAPES: frozenset[int] = frozenset(
    {
        CUBLASLT_CLUSTER_SHAPE_2x1x1,
        CUBLASLT_CLUSTER_SHAPE_4x1x1,
        CUBLASLT_CLUSTER_SHAPE_1x2x1,
        CUBLASLT_CLUSTER_SHAPE_2x2x1,
        CUBLASLT_CLUSTER_SHAPE_4x2x1,
        CUBLASLT_CLUSTER_SHAPE_1x4x1,
        CUBLASLT_CLUSTER_SHAPE_2x4x1,
        CUBLASLT_CLUSTER_SHAPE_4x4x1,
    }
)

CLUSTER_SHAPE_NAMES: dict[int, str] = {
    CUBLASLT_CLUSTER_SHAPE_AUTO: "auto",
    CUBLASLT_CLUSTER_SHAPE_1x1x1: "1x1x1",
    CUBLASLT_CLUSTER_SHAPE_2x1x1: "2x1x1",
    CUBLASLT_CLUSTER_SHAPE_4x1x1: "4x1x1",
    CUBLASLT_CLUSTER_SHAPE_1x2x1: "1x2x1",
    CUBLASLT_CLUSTER_SHAPE_2x2x1: "2x2x1",
    CUBLASLT_CLUSTER_SHAPE_4x2x1: "4x2x1",
    CUBLASLT_CLUSTER_SHAPE_1x4x1: "1x4x1",
    CUBLASLT_CLUSTER_SHAPE_2x4x1: "2x4x1",
    CUBLASLT_CLUSTER_SHAPE_4x4x1: "4x4x1",
}

DEFAULT_SEARCH_CLUSTER_SHAPES: tuple[int, ...] = (
    CUBLASLT_CLUSTER_SHAPE_2x2x1,
    CUBLASLT_CLUSTER_SHAPE_2x1x1,
    CUBLASLT_CLUSTER_SHAPE_1x2x1,
    CUBLASLT_CLUSTER_SHAPE_4x1x1,
    CUBLASLT_CLUSTER_SHAPE_1x4x1,
    CUBLASLT_CLUSTER_SHAPE_4x2x1,
    CUBLASLT_CLUSTER_SHAPE_2x4x1,
    CUBLASLT_CLUSTER_SHAPE_AUTO,
    CUBLASLT_CLUSTER_SHAPE_1x1x1,
)

_TACTIC_NAME_RE = re.compile(
    r"^Gemm_Cublaslt_id_(?P<algo_id>-?\d+)"
    r"_tile_(?P<tile_id>\d+)"
    r"_stages_(?P<stages_id>\d+)"
    r"_splitk_(?P<splitk_num>\d+)"
    r"_red_(?P<reduction_scheme>\d+)"
    r"_swizzle_(?P<cta_swizzling>\d+)"
    r"_custom_(?P<custom_option>\d+)"
    r"_inner_(?P<inner_shape_id>\d+)"
    r"_cluster_(?P<cluster_shape_id>\d+)$"
)


# ---------------------------------------------------------------------------
# C struct definitions (64-bit x86_64 & aarch64 ABI exact)
# ---------------------------------------------------------------------------
class CublasLtMatmulAlgo(ctypes.Structure):
    """Opaque 64-byte ``cublasLtMatmulAlgo_t`` descriptor."""

    _fields_ = [("data", ctypes.c_uint64 * 8)]


class CublasLtMatmulHeuristicResult(ctypes.Structure):
    """Exact 96-byte ``cublasLtMatmulHeuristicResult_t`` descriptor."""

    _fields_ = [
        ("algo", CublasLtMatmulAlgo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


assert ctypes.sizeof(CublasLtMatmulAlgo) == 64
assert ctypes.sizeof(CublasLtMatmulHeuristicResult) == 96


# ---------------------------------------------------------------------------
# Algorithm specification, padded route & JSON serialization
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AlgoSpec:
    """Canonical 9-attribute identifier for a ``cublasLtMatmulAlgo_t`` tactic."""

    algo_id: int
    tile_id: int
    stages_id: int
    splitk_num: int = 1
    reduction_scheme: int = 0
    cta_swizzling: int = 0
    custom_option: int = 0
    inner_shape_id: int = 0
    cluster_shape_id: int = 0

    @property
    def tactic_name(self) -> str:
        return (
            f"Gemm_Cublaslt_id_{self.algo_id}"
            f"_tile_{self.tile_id}"
            f"_stages_{self.stages_id}"
            f"_splitk_{self.splitk_num}"
            f"_red_{self.reduction_scheme}"
            f"_swizzle_{self.cta_swizzling}"
            f"_custom_{self.custom_option}"
            f"_inner_{self.inner_shape_id}"
            f"_cluster_{self.cluster_shape_id}"
        )

    @property
    def cluster_label(self) -> str:
        return CLUSTER_SHAPE_NAMES.get(self.cluster_shape_id, f"cluster_{self.cluster_shape_id}")

    @property
    def is_2cta(self) -> bool:
        """Return True when the tactic uses an explicit SM100 multi-CTA cluster shape (>1 CTA)."""
        return int(self.cluster_shape_id) in MULTI_CTA_CLUSTER_SHAPES

    def to_dict(self) -> dict[str, Any]:
        return {
            "tactic_name": self.tactic_name,
            "algo_id": int(self.algo_id),
            "tile_id": int(self.tile_id),
            "stages_id": int(self.stages_id),
            "splitk_num": int(self.splitk_num),
            "reduction_scheme": int(self.reduction_scheme),
            "cta_swizzling": int(self.cta_swizzling),
            "custom_option": int(self.custom_option),
            "inner_shape_id": int(self.inner_shape_id),
            "cluster_shape_id": int(self.cluster_shape_id),
            "cluster_label": self.cluster_label,
            "is_2cta": self.is_2cta,
        }

    @classmethod
    def from_tactic_name(cls, name: str) -> "AlgoSpec":
        m = _TACTIC_NAME_RE.match(name.strip())
        if not m:
            raise ValueError(f"Unrecognized cuBLASLt tactic name: {name!r}")
        return cls(**{k: int(v) for k, v in m.groupdict().items()})

    @classmethod
    def from_any(cls, raw: "AlgoSpec | str | Mapping[str, Any]") -> "AlgoSpec":
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, str):
            return cls.from_tactic_name(raw)
        if isinstance(raw, Mapping):
            if "spec" in raw and "algo_id" not in raw:
                spec_val = raw["spec"]
                if spec_val is None:
                    raise ValueError(f"Route entry has null spec: {raw!r}")
                return cls.from_any(spec_val)
            if "algo_id" in raw and "tile_id" in raw:
                return cls(
                    algo_id=int(raw["algo_id"]),
                    tile_id=int(raw["tile_id"]),
                    stages_id=int(raw.get("stages_id", 0)),
                    splitk_num=int(raw.get("splitk_num", 1)),
                    reduction_scheme=int(raw.get("reduction_scheme", 0)),
                    cta_swizzling=int(raw.get("cta_swizzling", 0)),
                    custom_option=int(raw.get("custom_option", 0)),
                    inner_shape_id=int(raw.get("inner_shape_id", 0)),
                    cluster_shape_id=int(raw.get("cluster_shape_id", 0)),
                )
            if "tactic_name" in raw:
                return cls.from_tactic_name(str(raw["tactic_name"]))
        raise ValueError(f"Cannot parse AlgoSpec from {raw!r}")


@dataclass(frozen=True)
class PinnedRoute:
    """Resolved execution route for ``(M, N, K)``, optionally padding ``M -> pad_to_m``."""

    spec: AlgoSpec | None
    pad_to_m: int | None = None

    @property
    def is_padded(self) -> bool:
        return self.pad_to_m is not None


def _parse_route_entry(raw: Any, m: int) -> PinnedRoute:
    """Parse a JSON ``exact_m`` or ``ranges`` entry into ``PinnedRoute``.

    Supported formats:
      - ``None`` -> ``PinnedRoute(None, None)`` (stock ``F.linear``)
      - ``str`` or ``AlgoSpec`` -> ``PinnedRoute(spec, None)``
      - ``{"spec": <str|dict|None>, "pad_to_m": <int|None>}`` -> optional padded-M route
      - ``{"algo_id": ..., "tile_id": ...}`` or ``{"tactic_name": ...}`` -> direct ``AlgoSpec``
    """
    if raw is None:
        return PinnedRoute(spec=None, pad_to_m=None)
    if isinstance(raw, PinnedRoute):
        return raw
    if isinstance(raw, (AlgoSpec, str)):
        return PinnedRoute(spec=AlgoSpec.from_any(raw), pad_to_m=None)
    if isinstance(raw, Mapping):
        pad_raw = raw.get("pad_to_m")
        pad_to_m: int | None = None
        if pad_raw is not None:
            pad_val = int(pad_raw)
            if pad_val > int(m):
                pad_to_m = pad_val
        if "spec" in raw and "algo_id" not in raw:
            spec_raw = raw["spec"]
            spec = None if spec_raw is None else AlgoSpec.from_any(spec_raw)
            return PinnedRoute(spec=spec, pad_to_m=pad_to_m)
        return PinnedRoute(spec=AlgoSpec.from_any(raw), pad_to_m=pad_to_m)
    raise ValueError(f"Cannot parse pinned route from {raw!r}")


# Known SM100 GB200 2-CTA reference seeds (always injected into exhaustive sweeps)
KNOWN_SM100_OUT_PROJ_TILE_511 = AlgoSpec.from_tactic_name(
    "Gemm_Cublaslt_id_66_tile_511_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3"
)
KNOWN_SM100_OUT_PROJ_TILE_32 = AlgoSpec.from_tactic_name(
    "Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3"
)
KNOWN_SM100_OUT_PROJ_TILE_570_C0_CL6 = AlgoSpec.from_tactic_name(
    "Gemm_Cublaslt_id_66_tile_570_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_6"
)
KNOWN_SM100_OUT_PROJ_TILE_554_C1_CL6 = AlgoSpec.from_tactic_name(
    "Gemm_Cublaslt_id_66_tile_554_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_6"
)
KNOWN_SM100_OUT_PROJ_TILE_554_C3_CL5 = AlgoSpec.from_tactic_name(
    "Gemm_Cublaslt_id_66_tile_554_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_5"
)
KNOWN_SM100_OUT_PROJ_TILE_23_C1_CL3 = AlgoSpec.from_tactic_name(
    "Gemm_Cublaslt_id_66_tile_23_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3"
)

KNOWN_SM100_DOWN_PROJ_TILE_570_C2_CL5 = AlgoSpec.from_tactic_name(
    "Gemm_Cublaslt_id_66_tile_570_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5"
)
KNOWN_SM100_DOWN_PROJ_TILE_570_C0_CL6 = AlgoSpec.from_tactic_name(
    "Gemm_Cublaslt_id_66_tile_570_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_6"
)
KNOWN_SM100_DOWN_PROJ_TILE_428_C1_CL3 = AlgoSpec.from_tactic_name(
    "Gemm_Cublaslt_id_66_tile_428_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3"
)
KNOWN_SM100_DOWN_PROJ_TILE_535_C2_CL5 = AlgoSpec.from_tactic_name(
    "Gemm_Cublaslt_id_66_tile_535_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5"
)
KNOWN_SM100_DOWN_PROJ_TILE_554_C3_CL6 = AlgoSpec.from_tactic_name(
    "Gemm_Cublaslt_id_66_tile_554_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_6"
)
KNOWN_SM100_DOWN_PROJ_TILE_447_C3_CL6 = AlgoSpec.from_tactic_name(
    "Gemm_Cublaslt_id_66_tile_447_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_6"
)

KNOWN_SM100_SEEDS: dict[tuple[int, int], tuple[AlgoSpec, ...]] = {
    (H3_OUT_PROJ_K, H3_OUT_PROJ_N): (
        KNOWN_SM100_OUT_PROJ_TILE_511,
        KNOWN_SM100_OUT_PROJ_TILE_32,
        KNOWN_SM100_OUT_PROJ_TILE_570_C0_CL6,
        KNOWN_SM100_OUT_PROJ_TILE_554_C1_CL6,
        KNOWN_SM100_OUT_PROJ_TILE_554_C3_CL5,
        KNOWN_SM100_OUT_PROJ_TILE_23_C1_CL3,
    ),
    (H3_DOWN_PROJ_K, H3_DOWN_PROJ_N): (
        KNOWN_SM100_DOWN_PROJ_TILE_570_C2_CL5,
        KNOWN_SM100_DOWN_PROJ_TILE_570_C0_CL6,
        KNOWN_SM100_DOWN_PROJ_TILE_428_C1_CL3,
        KNOWN_SM100_DOWN_PROJ_TILE_535_C2_CL5,
        KNOWN_SM100_DOWN_PROJ_TILE_554_C3_CL6,
        KNOWN_SM100_DOWN_PROJ_TILE_447_C3_CL6,
    ),
}


# ---------------------------------------------------------------------------
# Environment & hardware helpers
# ---------------------------------------------------------------------------
def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _get_sm_version() -> int:
    if _trtllm_get_sm_version is not None:
        try:
            return int(_trtllm_get_sm_version())
        except Exception:  # noqa: BLE001
            pass
    if not torch.cuda.is_available():
        return 0
    major, minor = torch.cuda.get_device_capability()
    return int(major) * 10 + int(minor)


def _get_workspace_bytes() -> int:
    raw = os.environ.get("H3_CUBLASLT_WORKSPACE_MB", "").strip()
    if raw:
        try:
            mb = max(0, int(raw))
            return mb * 1024 * 1024
        except ValueError:
            pass
    return DEFAULT_WORKSPACE_BYTES


def cublaslt_pin_env_enabled(in_features: int, out_features: int) -> bool:
    """Return True when env switches enable direct cuBLASLt pinning for ``(in_features, out_features)``."""
    proj = SUPPORTED_PROJECTION_SHAPES.get((int(in_features), int(out_features)))
    policy = get_target_policy()
    if proj == "down_proj":
        return _env_flag("H3_CUBLASLT_PIN_DOWN", policy.default_cublaslt_pin_down)
    if proj == "out_proj":
        return _env_flag("H3_CUBLASLT_PIN_OUT", policy.default_cublaslt_pin_out)
    return False


def cublaslt_autotune_enabled() -> bool:
    """Opt-in runtime warmup autotuning for unseen ``M`` values (default off: zero cold-M stalls)."""
    return _env_flag("H3_CUBLASLT_AUTOTUNE", False)


# ---------------------------------------------------------------------------
# libcublasLt.so ctypes binding singleton
# ---------------------------------------------------------------------------
class _CublasLtLib:
    """Typed ``ctypes`` wrapper around ``libcublasLt.so``."""

    def __init__(self, cdll: ctypes.CDLL, path: str) -> None:
        self.cdll = cdll
        self.path = path
        self.version: int | None = None
        self._bind()

    def _bind(self) -> None:
        c = self.cdll
        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        c_uint64 = ctypes.c_uint64
        c_int64 = ctypes.c_int64
        c_size_t = ctypes.c_size_t
        p_void_p = ctypes.POINTER(c_void_p)
        p_int = ctypes.POINTER(c_int)
        p_size_t = ctypes.POINTER(c_size_t)
        p_algo = ctypes.POINTER(CublasLtMatmulAlgo)
        p_heur = ctypes.POINTER(CublasLtMatmulHeuristicResult)

        if hasattr(c, "cublasLtGetVersion"):
            c.cublasLtGetVersion.argtypes = []
            c.cublasLtGetVersion.restype = c_size_t
            try:
                self.version = int(c.cublasLtGetVersion())
            except Exception:  # noqa: BLE001
                self.version = None

        c.cublasLtCreate.argtypes = [p_void_p]
        c.cublasLtCreate.restype = c_int

        c.cublasLtDestroy.argtypes = [c_void_p]
        c.cublasLtDestroy.restype = c_int

        c.cublasLtMatmulDescCreate.argtypes = [p_void_p, c_int, c_int]
        c.cublasLtMatmulDescCreate.restype = c_int

        c.cublasLtMatmulDescDestroy.argtypes = [c_void_p]
        c.cublasLtMatmulDescDestroy.restype = c_int

        c.cublasLtMatmulDescSetAttribute.argtypes = [c_void_p, c_int, c_void_p, c_size_t]
        c.cublasLtMatmulDescSetAttribute.restype = c_int

        c.cublasLtMatrixLayoutCreate.argtypes = [p_void_p, c_int, c_uint64, c_uint64, c_int64]
        c.cublasLtMatrixLayoutCreate.restype = c_int

        c.cublasLtMatrixLayoutDestroy.argtypes = [c_void_p]
        c.cublasLtMatrixLayoutDestroy.restype = c_int

        c.cublasLtMatmulPreferenceCreate.argtypes = [p_void_p]
        c.cublasLtMatmulPreferenceCreate.restype = c_int

        c.cublasLtMatmulPreferenceDestroy.argtypes = [c_void_p]
        c.cublasLtMatmulPreferenceDestroy.restype = c_int

        c.cublasLtMatmulPreferenceSetAttribute.argtypes = [c_void_p, c_int, c_void_p, c_size_t]
        c.cublasLtMatmulPreferenceSetAttribute.restype = c_int

        c.cublasLtMatmulAlgoGetHeuristic.argtypes = [
            c_void_p,  # lightHandle
            c_void_p,  # operationDesc
            c_void_p,  # Adesc
            c_void_p,  # Bdesc
            c_void_p,  # Cdesc
            c_void_p,  # Ddesc
            c_void_p,  # preference
            c_int,  # requestedAlgoCount
            p_heur,  # heuristicResultsArray
            p_int,  # returnAlgoCount
        ]
        c.cublasLtMatmulAlgoGetHeuristic.restype = c_int

        c.cublasLtMatmulAlgoGetIds.argtypes = [
            c_void_p,  # lightHandle
            c_int,  # computeType
            c_int,  # scaleType
            c_int,  # Atype
            c_int,  # Btype
            c_int,  # Ctype
            c_int,  # Dtype
            c_int,  # requestedAlgoCount
            p_int,  # algoIdsArray
            p_int,  # returnAlgoCount
        ]
        c.cublasLtMatmulAlgoGetIds.restype = c_int

        c.cublasLtMatmulAlgoInit.argtypes = [
            c_void_p,  # lightHandle
            c_int,  # computeType
            c_int,  # scaleType
            c_int,  # Atype
            c_int,  # Btype
            c_int,  # Ctype
            c_int,  # Dtype
            c_int,  # algoId
            p_algo,  # algo
        ]
        c.cublasLtMatmulAlgoInit.restype = c_int

        c.cublasLtMatmulAlgoCapGetAttribute.argtypes = [
            p_algo,  # algo
            c_int,  # attr
            c_void_p,  # buf
            c_size_t,  # sizeInBytes
            p_size_t,  # sizeWritten
        ]
        c.cublasLtMatmulAlgoCapGetAttribute.restype = c_int

        c.cublasLtMatmulAlgoConfigGetAttribute.argtypes = [
            p_algo,  # algo
            c_int,  # attr
            c_void_p,  # buf
            c_size_t,  # sizeInBytes
            p_size_t,  # sizeWritten
        ]
        c.cublasLtMatmulAlgoConfigGetAttribute.restype = c_int

        c.cublasLtMatmulAlgoConfigSetAttribute.argtypes = [
            p_algo,  # algo
            c_int,  # attr
            c_void_p,  # buf
            c_size_t,  # sizeInBytes
        ]
        c.cublasLtMatmulAlgoConfigSetAttribute.restype = c_int

        c.cublasLtMatmulAlgoCheck.argtypes = [
            c_void_p,  # lightHandle
            c_void_p,  # operationDesc
            c_void_p,  # Adesc
            c_void_p,  # Bdesc
            c_void_p,  # Cdesc
            c_void_p,  # Ddesc
            p_algo,  # algo
            p_heur,  # result
        ]
        c.cublasLtMatmulAlgoCheck.restype = c_int

        c.cublasLtMatmul.argtypes = [
            c_void_p,  # lightHandle
            c_void_p,  # computeDesc
            c_void_p,  # alpha
            c_void_p,  # A
            c_void_p,  # Adesc
            c_void_p,  # B
            c_void_p,  # Bdesc
            c_void_p,  # beta
            c_void_p,  # C
            c_void_p,  # Cdesc
            c_void_p,  # D
            c_void_p,  # Ddesc
            p_algo,  # algo
            c_void_p,  # workspace
            c_size_t,  # workspaceSizeInBytes
            c_void_p,  # stream
        ]
        c.cublasLtMatmul.restype = c_int

    # --- Attribute helpers -------------------------------------------------
    def read_algo_spec(self, algo: CublasLtMatmulAlgo) -> AlgoSpec:
        c = self.cdll
        written = ctypes.c_size_t(0)
        p_algo = ctypes.byref(algo)

        def _get_u32(attr: int) -> int:
            val = ctypes.c_uint32(0)
            st = c.cublasLtMatmulAlgoConfigGetAttribute(
                p_algo, attr, ctypes.byref(val), ctypes.sizeof(val), ctypes.byref(written)
            )
            return int(val.value) if st == CUBLAS_STATUS_SUCCESS else 0

        def _get_i32(attr: int) -> int:
            val = ctypes.c_int32(0)
            st = c.cublasLtMatmulAlgoConfigGetAttribute(
                p_algo, attr, ctypes.byref(val), ctypes.sizeof(val), ctypes.byref(written)
            )
            return int(val.value) if st == CUBLAS_STATUS_SUCCESS else 0

        def _get_u16(attr: int) -> int:
            val = ctypes.c_uint16(0)
            st = c.cublasLtMatmulAlgoConfigGetAttribute(
                p_algo, attr, ctypes.byref(val), ctypes.sizeof(val), ctypes.byref(written)
            )
            return int(val.value) if st == CUBLAS_STATUS_SUCCESS else 0

        return AlgoSpec(
            algo_id=_get_i32(CUBLASLT_ALGO_CONFIG_ID),
            tile_id=_get_u32(CUBLASLT_ALGO_CONFIG_TILE_ID),
            stages_id=_get_u32(CUBLASLT_ALGO_CONFIG_STAGES_ID),
            splitk_num=max(1, _get_i32(CUBLASLT_ALGO_CONFIG_SPLITK_NUM)),
            reduction_scheme=_get_u32(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME),
            cta_swizzling=_get_u32(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING),
            custom_option=_get_u32(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION),
            inner_shape_id=_get_u16(CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID),
            cluster_shape_id=_get_u16(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID),
        )

    def init_algo_from_spec(
        self,
        handle: ctypes.c_void_p,
        spec: AlgoSpec,
    ) -> CublasLtMatmulAlgo | None:
        c = self.cdll
        algo = CublasLtMatmulAlgo()
        st = c.cublasLtMatmulAlgoInit(
            handle,
            CUBLAS_COMPUTE_32F,
            CUDA_R_32F,
            CUDA_R_16BF,
            CUDA_R_16BF,
            CUDA_R_16BF,
            CUDA_R_16BF,
            int(spec.algo_id),
            ctypes.byref(algo),
        )
        if st != CUBLAS_STATUS_SUCCESS:
            return None
        p_algo = ctypes.byref(algo)

        def _set(attr: int, cval: Any, required: bool = True) -> bool:
            rc = c.cublasLtMatmulAlgoConfigSetAttribute(
                p_algo, attr, ctypes.byref(cval), ctypes.sizeof(cval)
            )
            return rc == CUBLAS_STATUS_SUCCESS or not required

        if not _set(CUBLASLT_ALGO_CONFIG_TILE_ID, ctypes.c_uint32(spec.tile_id)):
            return None
        if not _set(CUBLASLT_ALGO_CONFIG_STAGES_ID, ctypes.c_uint32(spec.stages_id)):
            return None
        if not _set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, ctypes.c_int32(max(1, spec.splitk_num))):
            return None
        if not _set(
            CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
            ctypes.c_uint32(spec.reduction_scheme if spec.splitk_num > 1 else 0),
        ):
            return None
        if not _set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, ctypes.c_uint32(spec.cta_swizzling)):
            return None
        if not _set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, ctypes.c_uint32(spec.custom_option)):
            return None
        if not _set(
            CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,
            ctypes.c_uint16(spec.inner_shape_id),
            required=spec.inner_shape_id != 0,
        ):
            return None
        if not _set(
            CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,
            ctypes.c_uint16(spec.cluster_shape_id),
            required=spec.cluster_shape_id != 0,
        ):
            return None
        return algo

    def query_algo_caps(self, algo: CublasLtMatmulAlgo) -> dict[str, Any]:
        c = self.cdll
        p_algo = ctypes.byref(algo)
        written = ctypes.c_size_t(0)

        def _cap_i32(attr: int) -> int:
            v = ctypes.c_int32(0)
            st = c.cublasLtMatmulAlgoCapGetAttribute(
                p_algo, attr, ctypes.byref(v), ctypes.sizeof(v), ctypes.byref(written)
            )
            return int(v.value) if st == CUBLAS_STATUS_SUCCESS else 0

        def _cap_u32(attr: int) -> int:
            v = ctypes.c_uint32(0)
            st = c.cublasLtMatmulAlgoCapGetAttribute(
                p_algo, attr, ctypes.byref(v), ctypes.sizeof(v), ctypes.byref(written)
            )
            return int(v.value) if st == CUBLAS_STATUS_SUCCESS else 0

        def _cap_u32_array(attr: int) -> list[int]:
            sz = ctypes.c_size_t(0)
            st = c.cublasLtMatmulAlgoCapGetAttribute(p_algo, attr, None, 0, ctypes.byref(sz))
            if st != CUBLAS_STATUS_SUCCESS or sz.value == 0:
                return [0]
            count = int(sz.value // ctypes.sizeof(ctypes.c_uint32))
            if count <= 0:
                return [0]
            arr = (ctypes.c_uint32 * count)()
            st = c.cublasLtMatmulAlgoCapGetAttribute(
                p_algo, attr, arr, ctypes.sizeof(arr), ctypes.byref(sz)
            )
            if st != CUBLAS_STATUS_SUCCESS:
                return [0]
            actual = min(count, int(sz.value // ctypes.sizeof(ctypes.c_uint32)))
            return [int(arr[i]) for i in range(actual)] or [0]

        return {
            "splitk_support": _cap_i32(CUBLASLT_ALGO_CAP_SPLITK_SUPPORT),
            "reduction_scheme_mask": _cap_u32(CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK),
            "cta_swizzling_support": _cap_u32(CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT),
            "custom_option_max": _cap_i32(CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX),
            "pointer_mode_mask": _cap_u32(CUBLASLT_ALGO_CAP_POINTER_MODE_MASK),
            "tile_ids": _cap_u32_array(CUBLASLT_ALGO_CAP_TILE_IDS),
            "stages_ids": _cap_u32_array(CUBLASLT_ALGO_CAP_STAGES_IDS),
        }


_LIB_SINGLETON: _CublasLtLib | None = None
_LIB_LOAD_ATTEMPTED = False


def _candidate_cublaslt_paths() -> list[str]:
    paths: list[str] = ["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"]
    search_dirs: list[Path] = []
    torch_root = Path(torch.__file__).resolve().parent
    search_dirs.append(torch_root / "lib")
    site_root = torch_root.parent
    search_dirs.append(site_root / "nvidia" / "cublas" / "lib")
    search_dirs.append(Path("/usr/local/cuda/lib64"))
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_var)
        if val:
            search_dirs.append(Path(val) / "lib64")
    for raw_dir in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if raw_dir:
            search_dirs.append(Path(raw_dir))
    seen = set(paths)
    for d in search_dirs:
        if not d.is_dir():
            continue
        for pat in ("libcublasLt.so.13*", "libcublasLt.so.12*", "libcublasLt.so"):
            for hit in sorted(glob.glob(str(d / pat))):
                if hit not in seen:
                    seen.add(hit)
                    paths.append(hit)
    return paths


def get_cublaslt_lib() -> _CublasLtLib | None:
    """Lazily load and cache ``libcublasLt.so`` with bound ctypes signatures."""
    global _LIB_SINGLETON, _LIB_LOAD_ATTEMPTED
    if _LIB_LOAD_ATTEMPTED:
        return _LIB_SINGLETON
    _LIB_LOAD_ATTEMPTED = True
    try:
        default_cdll = ctypes.CDLL(None)
        if hasattr(default_cdll, "cublasLtMatmul") and hasattr(
            default_cdll, "cublasLtMatmulAlgoGetHeuristic"
        ):
            _LIB_SINGLETON = _CublasLtLib(default_cdll, "<RTLD_DEFAULT>")
            return _LIB_SINGLETON
    except OSError:
        pass
    for candidate in _candidate_cublaslt_paths():
        try:
            cdll = ctypes.CDLL(candidate)
            if hasattr(cdll, "cublasLtMatmul") and hasattr(cdll, "cublasLtMatmulAlgoGetHeuristic"):
                _LIB_SINGLETON = _CublasLtLib(cdll, candidate)
                return _LIB_SINGLETON
        except OSError:
            continue
    return None


def cublaslt_pinned_bf16_available() -> bool:
    """Return True when SM100+ CUDA and ``libcublasLt.so`` are ready."""
    return bool(
        torch.cuda.is_available() and _get_sm_version() >= 100 and get_cublaslt_lib() is not None
    )


# ---------------------------------------------------------------------------
# Per-device handles, shared workspaces, and cached execution plans
# ---------------------------------------------------------------------------
_DEVICE_HANDLES: dict[int, ctypes.c_void_p] = {}
_DEVICE_WORKSPACES: dict[tuple[int, int], torch.Tensor] = {}


def _get_device_handle(dev_idx: int) -> ctypes.c_void_p:
    handle = _DEVICE_HANDLES.get(dev_idx)
    if handle is not None:
        return handle
    lib = get_cublaslt_lib()
    if lib is None:
        raise RuntimeError("libcublasLt.so is unavailable")
    h = ctypes.c_void_p()
    with torch.cuda.device(dev_idx):
        st = lib.cdll.cublasLtCreate(ctypes.byref(h))
    if st != CUBLAS_STATUS_SUCCESS or not h.value:
        raise RuntimeError(f"cublasLtCreate failed on cuda:{dev_idx} with status {st}")
    _DEVICE_HANDLES[dev_idx] = h
    return h


def _get_device_workspace(dev_idx: int, min_bytes: int) -> tuple[int, int]:
    if min_bytes <= 0:
        return 0, 0
    alloc_bytes = max(int(min_bytes), _get_workspace_bytes())
    key = (dev_idx, alloc_bytes)
    buf = _DEVICE_WORKSPACES.get(key)
    if buf is None:
        # Reuse any larger already-allocated workspace for this device first.
        for (d, sz), existing in _DEVICE_WORKSPACES.items():
            if d == dev_idx and sz >= min_bytes:
                return int(existing.data_ptr()), int(sz)
        buf = torch.empty((alloc_bytes,), dtype=torch.uint8, device=torch.device("cuda", dev_idx))
        _DEVICE_WORKSPACES[key] = buf
    return int(buf.data_ptr()), int(buf.numel())


def _create_tn_bf16_descriptors(
    lib: _CublasLtLib,
    m: int,
    n: int,
    k: int,
    *,
    pointer_mode: int = CUBLASLT_POINTER_MODE_HOST,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]:
    """Create cuBLASLt descriptors for row-major ``Y[M, N] = X[M, K] @ W[N, K]^T``.

    Column-major equivalent:
      - ``A = W`` stored ``[K, N]`` col-major, ``transA = OP_T`` -> ``op(A)`` is ``[N, K]``
      - ``B = X`` stored ``[K, M]`` col-major, ``transB = OP_N`` -> ``op(B)`` is ``[K, M]``
      - ``C = D = Y`` stored ``[N, M]`` col-major
    """
    c = lib.cdll
    matmul_desc = ctypes.c_void_p()
    a_desc = ctypes.c_void_p()
    b_desc = ctypes.c_void_p()
    c_desc = ctypes.c_void_p()

    st = c.cublasLtMatmulDescCreate(ctypes.byref(matmul_desc), CUBLAS_COMPUTE_32F, CUDA_R_32F)
    if st != CUBLAS_STATUS_SUCCESS:
        raise RuntimeError(f"cublasLtMatmulDescCreate failed: status={st}")

    trans_a = ctypes.c_int32(CUBLAS_OP_T)
    trans_b = ctypes.c_int32(CUBLAS_OP_N)
    epilogue = ctypes.c_uint32(CUBLASLT_EPILOGUE_DEFAULT)
    pmode = ctypes.c_int32(pointer_mode)
    for attr, val in (
        (CUBLASLT_MATMUL_DESC_TRANSA, trans_a),
        (CUBLASLT_MATMUL_DESC_TRANSB, trans_b),
        (CUBLASLT_MATMUL_DESC_EPILOGUE, epilogue),
        (CUBLASLT_MATMUL_DESC_POINTER_MODE, pmode),
    ):
        st = c.cublasLtMatmulDescSetAttribute(
            matmul_desc, attr, ctypes.byref(val), ctypes.sizeof(val)
        )
        if st != CUBLAS_STATUS_SUCCESS:
            c.cublasLtMatmulDescDestroy(matmul_desc)
            raise RuntimeError(f"cublasLtMatmulDescSetAttribute(attr={attr}) failed: status={st}")

    for desc_ref, rows, cols, ld in (
        (a_desc, k, n, k),
        (b_desc, k, m, k),
        (c_desc, n, m, n),
    ):
        st = c.cublasLtMatrixLayoutCreate(
            ctypes.byref(desc_ref), CUDA_R_16BF, int(rows), int(cols), int(ld)
        )
        if st != CUBLAS_STATUS_SUCCESS:
            for d in (a_desc, b_desc, c_desc):
                if d.value:
                    c.cublasLtMatrixLayoutDestroy(d)
            c.cublasLtMatmulDescDestroy(matmul_desc)
            raise RuntimeError(f"cublasLtMatrixLayoutCreate({rows}x{cols}, ld={ld}) failed: {st}")

    return matmul_desc, a_desc, b_desc, c_desc


def _destroy_descriptors(
    lib: _CublasLtLib,
    matmul_desc: ctypes.c_void_p | None,
    a_desc: ctypes.c_void_p | None,
    b_desc: ctypes.c_void_p | None,
    c_desc: ctypes.c_void_p | None,
) -> None:
    c = lib.cdll
    for d in (a_desc, b_desc, c_desc):
        if d is not None and d.value:
            c.cublasLtMatrixLayoutDestroy(d)
    if matmul_desc is not None and matmul_desc.value:
        c.cublasLtMatmulDescDestroy(matmul_desc)


class CachedPlan:
    """Zero-allocation cached cuBLASLt execution plan for one ``(device, M, N, K)``.

    Supports optional padded-``M`` execution (``pad_to_m > m``) where ``x2d`` is copied into
    the leading ``m`` rows of a pre-zeroed ``(pad_to_m, K)`` scratch tensor, executed at
    ``pad_to_m`` via a wave-aligned 2-CTA tactic, and sliced back to ``out[:m]``.
    """

    __slots__ = (
        "lib",
        "device_index",
        "m",
        "exec_m",
        "n",
        "k",
        "handle",
        "matmul_desc",
        "a_desc",
        "b_desc",
        "c_desc",
        "algo",
        "algo_ptr",
        "alpha",
        "beta",
        "alpha_ptr",
        "beta_ptr",
        "workspace_ptr",
        "workspace_size",
        "spec",
        "waves_count",
        "fallback_to_stock",
        "pad_to_m",
        "_x_pad_buf",
    )

    def __init__(
        self,
        *,
        lib: _CublasLtLib | None,
        device_index: int,
        m: int,
        n: int,
        k: int,
        handle: ctypes.c_void_p | None = None,
        matmul_desc: ctypes.c_void_p | None = None,
        a_desc: ctypes.c_void_p | None = None,
        b_desc: ctypes.c_void_p | None = None,
        c_desc: ctypes.c_void_p | None = None,
        algo: CublasLtMatmulAlgo | None = None,
        workspace_ptr: int = 0,
        workspace_size: int = 0,
        spec: AlgoSpec | None = None,
        waves_count: float = 0.0,
        fallback_to_stock: bool = False,
        beta_val: float = 0.0,
        pad_to_m: int | None = None,
        x_pad_buf: torch.Tensor | None = None,
    ) -> None:
        self.lib = lib
        self.device_index = int(device_index)
        self.m = int(m)
        self.pad_to_m = int(pad_to_m) if (pad_to_m is not None and int(pad_to_m) > int(m)) else None
        self.exec_m = self.pad_to_m if self.pad_to_m is not None else self.m
        self.n = int(n)
        self.k = int(k)
        self.handle = handle
        self.matmul_desc = matmul_desc
        self.a_desc = a_desc
        self.b_desc = b_desc
        self.c_desc = c_desc
        self.algo = algo
        self.algo_ptr = ctypes.byref(algo) if algo is not None else None
        self.alpha = ctypes.c_float(1.0)
        self.beta = ctypes.c_float(float(beta_val))
        self.alpha_ptr = ctypes.byref(self.alpha)
        self.beta_ptr = ctypes.byref(self.beta)
        self.workspace_ptr = int(workspace_ptr)
        self.workspace_size = int(workspace_size)
        self.spec = spec
        self.waves_count = float(waves_count)
        self.fallback_to_stock = bool(fallback_to_stock)
        self._x_pad_buf = x_pad_buf

    def _prepare_input(self, x2d: torch.Tensor) -> torch.Tensor:
        if self.pad_to_m is None:
            return x2d
        buf = self._x_pad_buf
        if buf is None:
            buf = torch.zeros((self.pad_to_m, self.k), dtype=torch.bfloat16, device=x2d.device)
            self._x_pad_buf = buf
        buf[: self.m].copy_(x2d)
        return buf

    def _exec_raw(
        self,
        x_exec: torch.Tensor,
        weight: torch.Tensor,
        out_exec: torch.Tensor,
        c_ptr: int,
    ) -> None:
        stream_ptr = torch.cuda.current_stream(x_exec.device).cuda_stream
        st = self.lib.cdll.cublasLtMatmul(
            self.handle,
            self.matmul_desc,
            self.alpha_ptr,
            weight.data_ptr(),
            self.a_desc,
            x_exec.data_ptr(),
            self.b_desc,
            self.beta_ptr,
            c_ptr,
            self.c_desc,
            out_exec.data_ptr(),
            self.c_desc,
            self.algo_ptr,
            self.workspace_ptr,
            self.workspace_size,
            stream_ptr,
        )
        if st != CUBLAS_STATUS_SUCCESS:
            raise RuntimeError(
                f"cublasLtMatmul failed (status={st}) for M={self.m} (exec_m={self.exec_m}), "
                f"N={self.n}, K={self.k}, spec={self.spec.tactic_name if self.spec else None}"
            )

    def run_out(
        self,
        x2d: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        *,
        c_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute ``out = alpha * (x2d @ weight^T) + beta * c_tensor`` asynchronously on current stream."""
        if self.fallback_to_stock or self.lib is None:
            if self.pad_to_m is not None:
                x_exec = self._prepare_input(x2d)
                res = F.linear(x_exec, weight)[: self.m]
            else:
                res = F.linear(x2d, weight)
            if self.beta.value != 0.0 and c_tensor is not None:
                res = res + self.beta.value * c_tensor
            out.copy_(res)
            return out
        if self.pad_to_m is not None:
            x_exec = self._prepare_input(x2d)
            out_pad = torch.empty((self.pad_to_m, self.n), dtype=torch.bfloat16, device=x2d.device)
            if self.beta.value != 0.0 and c_tensor is not None:
                c_pad = torch.zeros(
                    (self.pad_to_m, self.n), dtype=torch.bfloat16, device=x2d.device
                )
                c_pad[: self.m].copy_(c_tensor)
                c_ptr = c_pad.data_ptr()
            else:
                c_ptr = out_pad.data_ptr()
            self._exec_raw(x_exec, weight, out_pad, c_ptr)
            out.copy_(out_pad[: self.m])
            return out
        c_ptr = out.data_ptr() if c_tensor is None else c_tensor.data_ptr()
        self._exec_raw(x2d, weight, out, c_ptr)
        return out

    def run(self, x2d: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.fallback_to_stock or self.lib is None:
            if self.pad_to_m is not None:
                x_exec = self._prepare_input(x2d)
                return F.linear(x_exec, weight)[: self.m]
            return F.linear(x2d, weight)
        if self.pad_to_m is not None:
            x_exec = self._prepare_input(x2d)
            out_pad = torch.empty((self.pad_to_m, self.n), dtype=torch.bfloat16, device=x2d.device)
            self._exec_raw(x_exec, weight, out_pad, out_pad.data_ptr())
            return out_pad[: self.m]
        out = torch.empty((self.m, self.n), dtype=torch.bfloat16, device=x2d.device)
        return self.run_out(x2d, weight, out)

    def destroy(self) -> None:
        self._x_pad_buf = None
        if self.lib is not None and not self.fallback_to_stock:
            _destroy_descriptors(self.lib, self.matmul_desc, self.a_desc, self.b_desc, self.c_desc)
            self.matmul_desc = None
            self.a_desc = None
            self.b_desc = None
            self.c_desc = None


def build_plan_for_spec(
    *,
    m: int,
    n: int,
    k: int,
    spec: AlgoSpec,
    device: torch.device | int = 0,
    max_workspace_bytes: int | None = None,
    beta_val: float = 0.0,
    raw_algo: CublasLtMatmulAlgo | None = None,
    pad_to_m: int | None = None,
) -> CachedPlan | None:
    """Validate ``spec`` via ``cublasLtMatmulAlgoCheck`` and construct a ``CachedPlan``."""
    lib = get_cublaslt_lib()
    if lib is None:
        return None
    dev_idx = device.index if isinstance(device, torch.device) else int(device)
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    eff_pad = int(pad_to_m) if (pad_to_m is not None and int(pad_to_m) > int(m)) else None
    exec_m = eff_pad if eff_pad is not None else int(m)
    ws_limit = _get_workspace_bytes() if max_workspace_bytes is None else int(max_workspace_bytes)
    handle = _get_device_handle(dev_idx)
    matmul_desc, a_desc, b_desc, c_desc = _create_tn_bf16_descriptors(lib, exec_m, n, k)

    algo = raw_algo if raw_algo is not None else lib.init_algo_from_spec(handle, spec)
    if algo is None:
        _destroy_descriptors(lib, matmul_desc, a_desc, b_desc, c_desc)
        return None

    check_res = CublasLtMatmulHeuristicResult()
    st = lib.cdll.cublasLtMatmulAlgoCheck(
        handle,
        matmul_desc,
        a_desc,
        b_desc,
        c_desc,
        c_desc,
        ctypes.byref(algo),
        ctypes.byref(check_res),
    )
    if st != CUBLAS_STATUS_SUCCESS or check_res.state != CUBLAS_STATUS_SUCCESS:
        _destroy_descriptors(lib, matmul_desc, a_desc, b_desc, c_desc)
        return None
    req_ws = int(check_res.workspaceSize)
    if req_ws > ws_limit:
        _destroy_descriptors(lib, matmul_desc, a_desc, b_desc, c_desc)
        return None

    ws_ptr, ws_size = _get_device_workspace(dev_idx, req_ws)
    decoded_spec = lib.read_algo_spec(algo)
    x_pad_buf: torch.Tensor | None = None
    if eff_pad is not None:
        x_pad_buf = torch.zeros(
            (eff_pad, int(k)), dtype=torch.bfloat16, device=torch.device("cuda", dev_idx)
        )
    return CachedPlan(
        lib=lib,
        device_index=dev_idx,
        m=m,
        n=n,
        k=k,
        handle=handle,
        matmul_desc=matmul_desc,
        a_desc=a_desc,
        b_desc=b_desc,
        c_desc=c_desc,
        algo=algo,
        workspace_ptr=ws_ptr,
        workspace_size=ws_size if req_ws > 0 else 0,
        spec=decoded_spec,
        waves_count=float(check_res.wavesCount),
        fallback_to_stock=False,
        beta_val=beta_val,
        pad_to_m=eff_pad,
        x_pad_buf=x_pad_buf,
    )


# ---------------------------------------------------------------------------
# Heuristic & Exhaustive Algorithm Enumeration
# ---------------------------------------------------------------------------
@dataclass
class AlgoCandidate:
    """Validated cuBLASLt candidate discovered by heuristic or exhaustive sweep."""

    spec: AlgoSpec
    workspace_bytes: int
    waves_count: float
    source: str
    heuristic_rank: int | None = None
    raw_algo: CublasLtMatmulAlgo | None = None


def enumerate_heuristic_algos(
    *,
    m: int,
    n: int,
    k: int,
    device: torch.device | int = 0,
    max_algos: int = 128,
    max_workspace_bytes: int | None = None,
) -> list[AlgoCandidate]:
    """Query ``cublasLtMatmulAlgoGetHeuristic(requestedAlgoCount=max_algos)`` for BF16 TN matmul."""
    lib = get_cublaslt_lib()
    if lib is None:
        return []
    dev_idx = device.index if isinstance(device, torch.device) else int(device)
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    ws_limit = _get_workspace_bytes() if max_workspace_bytes is None else int(max_workspace_bytes)
    handle = _get_device_handle(dev_idx)
    matmul_desc, a_desc, b_desc, c_desc = _create_tn_bf16_descriptors(lib, m, n, k)
    pref = ctypes.c_void_p()
    try:
        st = lib.cdll.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
        if st != CUBLAS_STATUS_SUCCESS:
            raise RuntimeError(f"cublasLtMatmulPreferenceCreate failed: {st}")
        ws_val = ctypes.c_uint64(ws_limit)
        lib.cdll.cublasLtMatmulPreferenceSetAttribute(
            pref,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            ctypes.byref(ws_val),
            ctypes.sizeof(ws_val),
        )
        search_mode = ctypes.c_uint32(CUBLASLT_SEARCH_BEST_FIT)
        lib.cdll.cublasLtMatmulPreferenceSetAttribute(
            pref,
            CUBLASLT_MATMUL_PREF_SEARCH_MODE,
            ctypes.byref(search_mode),
            ctypes.sizeof(search_mode),
        )
        req_count = max(1, int(max_algos))
        results_arr = (CublasLtMatmulHeuristicResult * req_count)()
        ret_count = ctypes.c_int(0)
        st = lib.cdll.cublasLtMatmulAlgoGetHeuristic(
            handle,
            matmul_desc,
            a_desc,
            b_desc,
            c_desc,
            c_desc,
            pref,
            req_count,
            results_arr,
            ctypes.byref(ret_count),
        )
        if st != CUBLAS_STATUS_SUCCESS:
            return []
        found: list[AlgoCandidate] = []
        seen: set[AlgoSpec] = set()
        for idx in range(int(ret_count.value)):
            r = results_arr[idx]
            if r.state != CUBLAS_STATUS_SUCCESS or int(r.workspaceSize) > ws_limit:
                continue
            algo_copy = CublasLtMatmulAlgo()
            ctypes.memmove(ctypes.byref(algo_copy), ctypes.byref(r.algo), ctypes.sizeof(algo_copy))
            spec = lib.read_algo_spec(algo_copy)
            if spec in seen:
                continue
            seen.add(spec)
            found.append(
                AlgoCandidate(
                    spec=spec,
                    workspace_bytes=int(r.workspaceSize),
                    waves_count=float(r.wavesCount),
                    source="heuristic",
                    heuristic_rank=idx,
                    raw_algo=algo_copy,
                )
            )
        return found
    finally:
        if pref.value:
            lib.cdll.cublasLtMatmulPreferenceDestroy(pref)
        _destroy_descriptors(lib, matmul_desc, a_desc, b_desc, c_desc)


def _select_reduction_scheme(mask: int) -> int:
    for scheme in (
        CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE,
        CUBLASLT_REDUCTION_SCHEME_INPLACE,
        CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE,
    ):
        if (mask & scheme) == scheme:
            return scheme
    return CUBLASLT_REDUCTION_SCHEME_NONE


def enumerate_exhaustive_algos(
    *,
    m: int,
    n: int,
    k: int,
    device: torch.device | int = 0,
    max_heuristic: int = 128,
    max_workspace_bytes: int | None = None,
    seed_specs: Sequence[AlgoSpec] = (),
    include_id_sweep: bool = True,
    splitk_values: Sequence[int] = (1, 2, 3, 4),
    cluster_shapes: Sequence[int] = DEFAULT_SEARCH_CLUSTER_SHAPES,
    include_swizzle: bool = True,
    max_custom_option: int = 3,
    max_total_candidates: int = 512,
) -> list[AlgoCandidate]:
    """Discover all valid SM100 cuBLASLt BF16 candidates via heuristics, seeds, and capability sweep.

    Prioritizes SM100 2-CTA cluster shapes (``2x2``, ``2x1``, ``1x2``, ``4x1``, ``1x4``,
    ``4x2``, ``2x4``) and ``custom_option`` up to ``3`` (needed for ``tile_554_c3_cl6`` and
    ``tile_447_c3_cl6``).
    """
    lib = get_cublaslt_lib()
    if lib is None:
        return []
    dev_idx = device.index if isinstance(device, torch.device) else int(device)
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    ws_limit = _get_workspace_bytes() if max_workspace_bytes is None else int(max_workspace_bytes)
    handle = _get_device_handle(dev_idx)

    # 1. Start with top-128 heuristics.
    candidates: list[AlgoCandidate] = enumerate_heuristic_algos(
        m=m,
        n=n,
        k=k,
        device=dev_idx,
        max_algos=max_heuristic,
        max_workspace_bytes=ws_limit,
    )
    seen: set[AlgoSpec] = {c.spec for c in candidates}
    heur_algo_ids: set[int] = {c.spec.algo_id for c in candidates}
    heur_stages_by_id: dict[int, set[int]] = {}
    heur_tiles_by_id: dict[int, set[int]] = {}
    for c in candidates:
        heur_stages_by_id.setdefault(c.spec.algo_id, set()).add(c.spec.stages_id)
        heur_tiles_by_id.setdefault(c.spec.algo_id, set()).add(c.spec.tile_id)

    matmul_desc, a_desc, b_desc, c_desc = _create_tn_bf16_descriptors(lib, m, n, k)
    try:

        def _try_add(spec: AlgoSpec, source: str) -> bool:
            if spec in seen or len(candidates) >= max_total_candidates:
                return False
            algo = lib.init_algo_from_spec(handle, spec)
            if algo is None:
                return False
            check = CublasLtMatmulHeuristicResult()
            st = lib.cdll.cublasLtMatmulAlgoCheck(
                handle,
                matmul_desc,
                a_desc,
                b_desc,
                c_desc,
                c_desc,
                ctypes.byref(algo),
                ctypes.byref(check),
            )
            if st != CUBLAS_STATUS_SUCCESS or check.state != CUBLAS_STATUS_SUCCESS:
                return False
            req_ws = int(check.workspaceSize)
            if req_ws > ws_limit:
                return False
            canonical = lib.read_algo_spec(algo)
            if canonical in seen:
                return False
            seen.add(canonical)
            candidates.append(
                AlgoCandidate(
                    spec=canonical,
                    workspace_bytes=req_ws,
                    waves_count=float(check.wavesCount),
                    source=source,
                    heuristic_rank=None,
                    raw_algo=algo,
                )
            )
            return True

        # 2. Inject cross-M seeds and known SM100 2-CTA reference seeds.
        all_seeds = list(seed_specs) + list(KNOWN_SM100_SEEDS.get((int(k), int(n)), ()))
        for s in all_seeds:
            _try_add(s, "seed")
            heur_algo_ids.add(s.algo_id)
            heur_stages_by_id.setdefault(s.algo_id, set()).add(s.stages_id)
            heur_tiles_by_id.setdefault(s.algo_id, set()).add(s.tile_id)

        if not include_id_sweep or len(candidates) >= max_total_candidates:
            return candidates

        # 3. Perturb top heuristic & seed tactics across all 2-CTA cluster shapes, swizzle, custom_option.
        top_specs = [c.spec for c in candidates[:32]]
        for base in top_specs:
            if len(candidates) >= max_total_candidates:
                break
            for cl in cluster_shapes:
                if cl != base.cluster_shape_id:
                    _try_add(
                        AlgoSpec(
                            algo_id=base.algo_id,
                            tile_id=base.tile_id,
                            stages_id=base.stages_id,
                            splitk_num=base.splitk_num,
                            reduction_scheme=base.reduction_scheme,
                            cta_swizzling=base.cta_swizzling,
                            custom_option=base.custom_option,
                            inner_shape_id=base.inner_shape_id,
                            cluster_shape_id=cl,
                        ),
                        "cluster_sweep",
                    )
            for cust in range(max(0, int(max_custom_option)) + 1):
                if cust != base.custom_option:
                    _try_add(
                        AlgoSpec(
                            algo_id=base.algo_id,
                            tile_id=base.tile_id,
                            stages_id=base.stages_id,
                            splitk_num=base.splitk_num,
                            reduction_scheme=base.reduction_scheme,
                            cta_swizzling=base.cta_swizzling,
                            custom_option=cust,
                            inner_shape_id=base.inner_shape_id,
                            cluster_shape_id=base.cluster_shape_id,
                        ),
                        "custom_sweep",
                    )
            if include_swizzle:
                for swz in (0, 1):
                    if swz != base.cta_swizzling:
                        _try_add(
                            AlgoSpec(
                                algo_id=base.algo_id,
                                tile_id=base.tile_id,
                                stages_id=base.stages_id,
                                splitk_num=base.splitk_num,
                                reduction_scheme=base.reduction_scheme,
                                cta_swizzling=swz,
                                custom_option=base.custom_option,
                                inner_shape_id=base.inner_shape_id,
                                cluster_shape_id=base.cluster_shape_id,
                            ),
                            "swizzle_sweep",
                        )

        # 4. Full cublasLtMatmulAlgoGetIds + AlgoCapGetAttribute sweep.
        max_ids = 128
        ids_arr = (ctypes.c_int * max_ids)()
        ret_ids = ctypes.c_int(0)
        st = lib.cdll.cublasLtMatmulAlgoGetIds(
            handle,
            CUBLAS_COMPUTE_32F,
            CUDA_R_32F,
            CUDA_R_16BF,
            CUDA_R_16BF,
            CUDA_R_16BF,
            CUDA_R_16BF,
            max_ids,
            ids_arr,
            ctypes.byref(ret_ids),
        )
        if st != CUBLAS_STATUS_SUCCESS:
            return candidates

        algo_ids = [int(ids_arr[i]) for i in range(int(ret_ids.value))]
        # Prioritize SM100 heuristic algo IDs first (e.g. algo_id=66 nvjet SM100).
        algo_ids.sort(key=lambda aid: (0 if aid in heur_algo_ids else 1, aid))

        for aid in algo_ids:
            if len(candidates) >= max_total_candidates:
                break
            probe_algo = CublasLtMatmulAlgo()
            st = lib.cdll.cublasLtMatmulAlgoInit(
                handle,
                CUBLAS_COMPUTE_32F,
                CUDA_R_32F,
                CUDA_R_16BF,
                CUDA_R_16BF,
                CUDA_R_16BF,
                CUDA_R_16BF,
                aid,
                ctypes.byref(probe_algo),
            )
            if st != CUBLAS_STATUS_SUCCESS:
                continue
            caps = lib.query_algo_caps(probe_algo)
            tile_ids: list[int] = caps["tile_ids"]
            stages_ids: list[int] = caps["stages_ids"]
            is_heur_id = aid in heur_algo_ids

            stage_pool: list[int] = []
            for stg in sorted(heur_stages_by_id.get(aid, set())):
                if stg not in stage_pool:
                    stage_pool.append(stg)
            for stg in stages_ids:
                if stg not in stage_pool:
                    stage_pool.append(stg)
                if len(stage_pool) >= (6 if is_heur_id else 2):
                    break
            if not stage_pool:
                stage_pool = [0]

            heur_t = heur_tiles_by_id.get(aid, set())
            ordered_tiles = sorted(tile_ids, key=lambda t: (0 if t in heur_t else 1, t))
            if not is_heur_id:
                ordered_tiles = ordered_tiles[:24]

            cl_pool = (
                list(cluster_shapes[:8])
                if is_heur_id
                else [
                    CUBLASLT_CLUSTER_SHAPE_2x2x1,
                    CUBLASLT_CLUSTER_SHAPE_2x1x1,
                    CUBLASLT_CLUSTER_SHAPE_1x2x1,
                    CUBLASLT_CLUSTER_SHAPE_AUTO,
                ]
            )
            cust_max = min(int(caps["custom_option_max"]), int(max_custom_option))
            cust_pool = list(range(max(0, cust_max) + 1)) if is_heur_id else [0]
            swz_pool = (
                [0, 1]
                if (include_swizzle and caps["cta_swizzling_support"] and is_heur_id)
                else [0]
            )

            splitk_pool = [1]
            red_scheme = CUBLASLT_REDUCTION_SCHEME_NONE
            if caps["splitk_support"] and is_heur_id:
                red_scheme = _select_reduction_scheme(int(caps["reduction_scheme_mask"]))
                if red_scheme != CUBLASLT_REDUCTION_SCHEME_NONE:
                    splitk_pool = [int(sk) for sk in splitk_values if int(sk) >= 1]

            for tid in ordered_tiles:
                if len(candidates) >= max_total_candidates:
                    break
                for stg in stage_pool:
                    if len(candidates) >= max_total_candidates:
                        break
                    for cl in cl_pool:
                        if len(candidates) >= max_total_candidates:
                            break
                        for cust in cust_pool:
                            for swz in swz_pool:
                                _try_add(
                                    AlgoSpec(
                                        algo_id=aid,
                                        tile_id=tid,
                                        stages_id=stg,
                                        splitk_num=1,
                                        reduction_scheme=0,
                                        cta_swizzling=swz,
                                        custom_option=cust,
                                        inner_shape_id=0,
                                        cluster_shape_id=cl,
                                    ),
                                    "id_cap_sweep",
                                )
                        if (
                            tid in heur_t
                            and len(splitk_pool) > 1
                            and cl
                            in (
                                CUBLASLT_CLUSTER_SHAPE_AUTO,
                                CUBLASLT_CLUSTER_SHAPE_2x2x1,
                                CUBLASLT_CLUSTER_SHAPE_2x1x1,
                                CUBLASLT_CLUSTER_SHAPE_1x2x1,
                            )
                        ):
                            for sk in splitk_pool:
                                if sk <= 1:
                                    continue
                                _try_add(
                                    AlgoSpec(
                                        algo_id=aid,
                                        tile_id=tid,
                                        stages_id=stg,
                                        splitk_num=sk,
                                        reduction_scheme=red_scheme,
                                        cta_swizzling=0,
                                        custom_option=0,
                                        inner_shape_id=0,
                                        cluster_shape_id=cl,
                                    ),
                                    "splitk_sweep",
                                )
        return candidates
    finally:
        _destroy_descriptors(lib, matmul_desc, a_desc, b_desc, c_desc)


# ---------------------------------------------------------------------------
# Diagnostic: probe CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST (beta=1)
# ---------------------------------------------------------------------------
def probe_alpha_device_vector_beta1(
    x2d: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    alpha_vec_f32: torch.Tensor,
    *,
    max_algos: int = 32,
) -> dict[str, Any]:
    """Check whether SM100 cuBLASLt supports BF16 channelwise-alpha + beta=1.0 residual add."""
    lib = get_cublaslt_lib()
    if lib is None:
        return {"supported": False, "reason": "libcublasLt.so unavailable"}
    m, k = int(x2d.shape[0]), int(x2d.shape[1])
    n = int(weight.shape[0])
    dev_idx = x2d.device.index if x2d.device.index is not None else torch.cuda.current_device()
    ws_limit = _get_workspace_bytes()
    handle = _get_device_handle(dev_idx)

    matmul_desc = a_desc = b_desc = c_desc = pref = None
    try:
        matmul_desc, a_desc, b_desc, c_desc = _create_tn_bf16_descriptors(
            lib, m, n, k, pointer_mode=CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST
        )
        pref = ctypes.c_void_p()
        lib.cdll.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
        ws_val = ctypes.c_uint64(ws_limit)
        lib.cdll.cublasLtMatmulPreferenceSetAttribute(
            pref,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            ctypes.byref(ws_val),
            ctypes.sizeof(ws_val),
        )
        results_arr = (CublasLtMatmulHeuristicResult * max_algos)()
        ret_count = ctypes.c_int(0)
        st = lib.cdll.cublasLtMatmulAlgoGetHeuristic(
            handle,
            matmul_desc,
            a_desc,
            b_desc,
            c_desc,
            c_desc,
            pref,
            max_algos,
            results_arr,
            ctypes.byref(ret_count),
        )
        if st != CUBLAS_STATUS_SUCCESS or int(ret_count.value) == 0:
            return {
                "supported": False,
                "status": int(st),
                "heuristic_count": int(ret_count.value),
                "reason": "cublasLtMatmulAlgoGetHeuristic returned 0 BF16 ALPHA_DEVICE_VECTOR_BETA_HOST algos",
            }
        alpha_f32 = alpha_vec_f32.to(device=x2d.device, dtype=torch.float32).contiguous()
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x2d.device)
        beta = ctypes.c_float(1.0)
        stream_ptr = torch.cuda.current_stream(x2d.device).cuda_stream
        valid_specs: list[dict[str, Any]] = []
        first_exec_ok = False
        first_rel_l2: float | None = None
        for idx in range(int(ret_count.value)):
            r = results_arr[idx]
            if r.state != CUBLAS_STATUS_SUCCESS or int(r.workspaceSize) > ws_limit:
                continue
            spec = lib.read_algo_spec(r.algo)
            ws_ptr, ws_size = _get_device_workspace(dev_idx, int(r.workspaceSize))
            rc = lib.cdll.cublasLtMatmul(
                handle,
                matmul_desc,
                alpha_f32.data_ptr(),
                weight.data_ptr(),
                a_desc,
                x2d.data_ptr(),
                b_desc,
                ctypes.byref(beta),
                residual.data_ptr(),
                c_desc,
                out.data_ptr(),
                c_desc,
                ctypes.byref(r.algo),
                ws_ptr,
                ws_size if int(r.workspaceSize) > 0 else 0,
                stream_ptr,
            )
            valid_specs.append(
                {
                    "heuristic_rank": idx,
                    "tactic_name": spec.tactic_name,
                    "workspace_bytes": int(r.workspaceSize),
                    "waves_count": float(r.wavesCount),
                    "exec_status": int(rc),
                }
            )
            if rc == CUBLAS_STATUS_SUCCESS and not first_exec_ok:
                torch.cuda.synchronize(x2d.device)
                prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    mm_f32 = F.linear(x2d.float(), weight.float())
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                ref = (residual.float() + alpha_f32.unsqueeze(0) * mm_f32).bfloat16()
                diff = (out.float() - ref.float()).norm().item()
                denom = ref.float().norm().item() + 1e-12
                first_rel_l2 = float(diff / denom)
                first_exec_ok = True
        return {
            "supported": first_exec_ok,
            "heuristic_count": int(ret_count.value),
            "first_rel_l2_vs_fp32": first_rel_l2,
            "algos": valid_specs[:8],
        }
    except Exception as exc:  # noqa: BLE001
        return {"supported": False, "reason": f"{type(exc).__name__}: {exc}"}
    finally:
        if pref is not None and pref.value:
            lib.cdll.cublasLtMatmulPreferenceDestroy(pref)
        if matmul_desc is not None:
            _destroy_descriptors(lib, matmul_desc, a_desc, b_desc, c_desc)


# ---------------------------------------------------------------------------
# Pinned tactic lookup table (JSON config + runtime overrides)
# ---------------------------------------------------------------------------
_CONFIG_LOADED = False
_CONFIG_LOADED_PATH: Path | None = None
_CONFIG_DATA: dict[str, Any] = {}
_RUNTIME_ROUTE_OVERRIDES: dict[tuple[int, int, int | None], PinnedRoute] = {}
_PLAN_CACHE: dict[tuple[int, int, int, int], CachedPlan] = {}


def _resolve_config_path() -> Path | None:
    override = os.environ.get("H3_CUBLASLT_PIN_CONFIG", "").strip()
    if override:
        return Path(override)
    return get_target_policy().cublaslt_pin_config_path


def _apply_r5_route_guard(route: PinnedRoute) -> PinnedRoute:
    return route


def load_pinned_config(path: str | Path | None = None, *, force: bool = False) -> dict[str, Any]:
    """Load the JSON pinned-tactic table (cached per resolved path unless ``force=True``)."""
    global _CONFIG_LOADED, _CONFIG_DATA, _CONFIG_LOADED_PATH
    cfg_path = Path(path) if path is not None else _resolve_config_path()
    if _CONFIG_LOADED and not force and path is None and _CONFIG_LOADED_PATH == cfg_path:
        return _CONFIG_DATA
    data: dict[str, Any] = {}
    if cfg_path is not None and cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception as exc:  # noqa: BLE001
            _trtllm_logger.warning(
                f"cublaslt_pinned_bf16: failed to parse config {cfg_path}: {exc}"
            )
    _CONFIG_DATA = data
    _CONFIG_LOADED = True
    _CONFIG_LOADED_PATH = cfg_path
    return _CONFIG_DATA


def clear_plan_cache() -> None:
    """Destroy cached descriptors and clear ``_PLAN_CACHE`` (call between benchmark runs)."""
    for plan in _PLAN_CACHE.values():
        try:
            plan.destroy()
        except Exception:  # noqa: BLE001
            pass
    _PLAN_CACHE.clear()


def reload_pinned_config(path: str | Path | None = None) -> dict[str, Any]:
    clear_plan_cache()
    return load_pinned_config(path=path, force=True)


def set_runtime_pinned_spec(
    in_features: int,
    out_features: int,
    spec: AlgoSpec | str | Mapping[str, Any] | None,
    *,
    m: int | None = None,
    pad_to_m: int | None = None,
) -> None:
    """Programmatically pin ``spec`` (and optional ``pad_to_m``) for ``(K, N[, M])`` and clear cache."""
    parsed_spec = None if spec is None else AlgoSpec.from_any(spec)
    eff_pad = int(pad_to_m) if pad_to_m is not None else None
    if eff_pad is not None and m is not None and eff_pad <= int(m):
        eff_pad = None
    _RUNTIME_ROUTE_OVERRIDES[
        (int(in_features), int(out_features), None if m is None else int(m))
    ] = PinnedRoute(spec=parsed_spec, pad_to_m=eff_pad)
    clear_plan_cache()


def clear_runtime_pinned_specs() -> None:
    _RUNTIME_ROUTE_OVERRIDES.clear()
    clear_plan_cache()


def _projection_entry(in_features: int, out_features: int) -> dict[str, Any] | None:
    proj = SUPPORTED_PROJECTION_SHAPES.get((int(in_features), int(out_features)))
    if proj is None:
        return None
    cfg = load_pinned_config()
    projections = cfg.get("projections")
    if isinstance(projections, dict):
        entry = projections.get(proj)
        if isinstance(entry, dict):
            return entry
    return None


def _entry_has_active_route(raw: Any) -> bool:
    if raw is None:
        return False
    if isinstance(raw, Mapping):
        return raw.get("spec") is not None or raw.get("pad_to_m") is not None or "algo_id" in raw
    return True


def has_active_pin_config(in_features: int, out_features: int) -> bool:
    """Return True when ``(in_features, out_features)`` has calibrated specs or runtime overrides."""
    k, n = int(in_features), int(out_features)
    for (rk, rn, _), route in _RUNTIME_ROUTE_OVERRIDES.items():
        if rk == k and rn == n and (route.spec is not None or route.pad_to_m is not None):
            return True
    entry = _projection_entry(k, n)
    if entry is None or not entry.get("enabled", False):
        return False
    if _entry_has_active_route(entry.get("default_spec")):
        return True
    if any(_entry_has_active_route(r) for r in (entry.get("ranges") or []) if isinstance(r, dict)):
        return True
    exact = entry.get("exact_m") or {}
    return any(_entry_has_active_route(v) for v in exact.values())


def h3_cublaslt_pin_active(in_features: int, out_features: int) -> bool:
    """Return True when direct cuBLASLt pinning should actively handle ``(in_features, out_features)``."""
    return bool(
        cublaslt_pin_env_enabled(in_features, out_features)
        and cublaslt_pinned_bf16_available()
        and (has_active_pin_config(in_features, out_features) or cublaslt_autotune_enabled())
    )


def resolve_pinned_route(m: int, n: int, k: int) -> PinnedRoute:
    """Resolve the pinned ``PinnedRoute(spec, pad_to_m)`` for ``(M, N, K)``.

    Resolution priority:
      1. Runtime exact-``M`` override ``(K, N, M)``.
      2. Runtime projection-wide override ``(K, N, None)``.
      3. Config JSON ``exact_m[str(M)]`` (explicit ``null`` means stock ``F.linear`` wins at ``M``).
      4. Config JSON ``ranges`` (first matching ``min_m <= M <= max_m``).
      5. Config JSON nearest calibrated ``exact_m`` within ``nearest_m_max_dist`` (default 64).
      6. Config JSON ``default_spec``.
    """
    mi, ni, ki = int(m), int(n), int(k)
    if (ki, ni, mi) in _RUNTIME_ROUTE_OVERRIDES:
        route = _RUNTIME_ROUTE_OVERRIDES[(ki, ni, mi)]
        pad = route.pad_to_m if (route.pad_to_m is not None and route.pad_to_m > mi) else None
        return PinnedRoute(spec=route.spec, pad_to_m=pad)
    if (ki, ni, None) in _RUNTIME_ROUTE_OVERRIDES:
        route = _RUNTIME_ROUTE_OVERRIDES[(ki, ni, None)]
        pad = route.pad_to_m if (route.pad_to_m is not None and route.pad_to_m > mi) else None
        return PinnedRoute(spec=route.spec, pad_to_m=pad)

    entry = _projection_entry(ki, ni)
    if entry is None or not entry.get("enabled", False):
        return PinnedRoute(spec=None, pad_to_m=None)

    min_rows = int(entry.get("min_rows", H3_CUBLASLT_PIN_MIN_ROWS))
    max_rows = int(entry.get("max_rows", H3_CUBLASLT_PIN_MAX_ROWS))
    if mi < min_rows or mi > max_rows:
        return PinnedRoute(spec=None, pad_to_m=None)

    exact_map = entry.get("exact_m") or {}
    m_key = str(mi)
    if m_key in exact_map:
        return _apply_r5_route_guard(_parse_route_entry(exact_map[m_key], mi))

    for rng in entry.get("ranges") or []:
        if not isinstance(rng, dict):
            continue
        lo = int(rng.get("min_m", min_rows))
        hi = int(rng.get("max_m", max_rows))
        if lo <= mi <= hi:
            return _apply_r5_route_guard(_parse_route_entry(rng, mi))

    nearest_max = int(entry.get("nearest_m_max_dist", 64))
    if exact_map and nearest_max > 0:
        parsed_ms: list[tuple[int, int, Any]] = []
        for k_str, raw_val in exact_map.items():
            try:
                em = int(k_str)
            except ValueError:
                continue
            dist = abs(em - mi)
            if dist <= nearest_max:
                parsed_ms.append((dist, em, raw_val))
        if parsed_ms:
            parsed_ms.sort(key=lambda t: (t[0], t[1]))
            return _apply_r5_route_guard(_parse_route_entry(parsed_ms[0][2], mi))

    default_raw = entry.get("default_spec")
    return _apply_r5_route_guard(_parse_route_entry(default_raw, mi))


def resolve_pinned_spec(m: int, n: int, k: int) -> AlgoSpec | None:
    """Resolve the pinned ``AlgoSpec`` for ``(M, N, K)`` (or ``None`` to use stock ``F.linear``)."""
    return resolve_pinned_route(m, n, k).spec


def build_calibrated_config(
    *,
    down_proj_exact: Mapping[int, str | Mapping[str, Any] | None],
    out_proj_exact: Mapping[int, str | Mapping[str, Any] | None],
    gpu_name: str = "NVIDIA GB200",
    gpu_arch: str = "sm_100",
    sm_count: int = 152,
    pacing_uuid: str = "",
    cublaslt_version: int = 130800,
    workspace_bytes: int = DEFAULT_WORKSPACE_BYTES,
    note: str = "",
    nearest_m_max_dist: int = 0,
) -> dict[str, Any]:
    """Construct a schema-valid ``h3.cublaslt_pinned_bf16/1`` config from per-``M`` sweep results.

    Emits exact entries for every calibrated ``M`` and also builds contiguous non-overlapping
    ``ranges`` only between adjacent identical unpadded tactics (gap <= 16) so non-multiple-of-16
    ``M`` values inherit safe surrounding tactics without bridging across tile cliffs.
    """

    def _serialize_proj(
        in_features: int,
        out_features: int,
        exact_by_m: Mapping[int, str | Mapping[str, Any] | None],
        seeds: Sequence[AlgoSpec],
    ) -> dict[str, Any]:
        sorted_ms = sorted(int(m) for m in exact_by_m.keys())
        exact_json: dict[str, Any] = {}
        ranges: list[dict[str, Any]] = []
        run_lo: int | None = None
        run_hi: int | None = None
        run_spec: str | None = None

        def _flush_run() -> None:
            nonlocal run_lo, run_hi, run_spec
            if (
                run_lo is not None
                and run_hi is not None
                and run_spec is not None
                and run_hi > run_lo
            ):
                ranges.append({"min_m": int(run_lo), "max_m": int(run_hi), "spec": run_spec})
            run_lo = run_hi = run_spec = None

        for m in sorted_ms:
            raw = exact_by_m[m]
            route = _parse_route_entry(raw, m)
            if route.pad_to_m is not None:
                exact_json[str(m)] = {
                    "spec": route.spec.tactic_name if route.spec is not None else None,
                    "pad_to_m": int(route.pad_to_m),
                }
                _flush_run()
            elif route.spec is None:
                exact_json[str(m)] = None
                _flush_run()
            else:
                tname = route.spec.tactic_name
                exact_json[str(m)] = tname
                if run_spec == tname and run_hi is not None and (m - run_hi) <= 16:
                    run_hi = m
                else:
                    _flush_run()
                    run_lo = run_hi = m
                    run_spec = tname
        _flush_run()

        seed_map: dict[str, str] = {}
        for s in seeds:
            key = f"tile_{s.tile_id}_c{s.custom_option}_cl{s.cluster_shape_id}"
            seed_map[key] = s.tactic_name

        return {
            "in_features": int(in_features),
            "out_features": int(out_features),
            "enabled": True,
            "min_rows": H3_CUBLASLT_PIN_MIN_ROWS,
            "max_rows": H3_CUBLASLT_PIN_MAX_ROWS,
            "nearest_m_max_dist": int(nearest_m_max_dist),
            "default_spec": None,
            "ranges": ranges,
            "exact_m": exact_json,
            "known_reference_seeds": seed_map,
        }

    return {
        "schema": "h3.cublaslt_pinned_bf16/1",
        "status": "calibrated",
        "calibrated_utc": datetime.now(timezone.utc).isoformat(),
        "note": note
        or (
            "Round-4 perfkit.power steady-state SwPowerCap-calibrated SM100 BF16 cuBLASLt "
            "tactics for MiniMax-H3 down_proj (K=14336, N=5376) and out_proj (K=7168, N=5376)."
        ),
        "gpu_arch": str(gpu_arch),
        "gpu_name": str(gpu_name),
        "sm_count": int(sm_count),
        "pacing_uuid": str(pacing_uuid),
        "cublaslt_version": int(cublaslt_version),
        "workspace_bytes": int(workspace_bytes),
        "projections": {
            "down_proj": _serialize_proj(
                H3_DOWN_PROJ_K,
                H3_DOWN_PROJ_N,
                down_proj_exact,
                KNOWN_SM100_SEEDS[(H3_DOWN_PROJ_K, H3_DOWN_PROJ_N)],
            ),
            "out_proj": _serialize_proj(
                H3_OUT_PROJ_K,
                H3_OUT_PROJ_N,
                out_proj_exact,
                KNOWN_SM100_SEEDS[(H3_OUT_PROJ_K, H3_OUT_PROJ_N)],
            ),
        },
    }


def validate_pinned_config(
    cfg: Mapping[str, Any],
    *,
    required_ms: Sequence[int] = (),
) -> list[str]:
    """Validate a pinned cuBLASLt config dictionary on CPU; returns a list of error strings."""
    errors: list[str] = []
    if cfg.get("schema") != "h3.cublaslt_pinned_bf16/1":
        errors.append(f"Unexpected schema: {cfg.get('schema')!r}")
    projs = cfg.get("projections")
    if not isinstance(projs, Mapping):
        return errors + ["Missing 'projections' mapping"]
    expected_shapes = {
        "down_proj": (H3_DOWN_PROJ_K, H3_DOWN_PROJ_N),
        "out_proj": (H3_OUT_PROJ_K, H3_OUT_PROJ_N),
    }
    for pname, (exp_k, exp_n) in expected_shapes.items():
        entry = projs.get(pname)
        if not isinstance(entry, Mapping):
            errors.append(f"Missing projection entry '{pname}'")
            continue
        if (
            int(entry.get("in_features", -1)) != exp_k
            or int(entry.get("out_features", -1)) != exp_n
        ):
            errors.append(
                f"{pname}: expected (K={exp_k}, N={exp_n}), got "
                f"(K={entry.get('in_features')}, N={entry.get('out_features')})"
            )
        exact_m = entry.get("exact_m") or {}
        if not isinstance(exact_m, Mapping):
            errors.append(f"{pname}: exact_m is not a mapping")
            continue
        for k_str, raw_val in exact_m.items():
            try:
                mi = int(k_str)
                _parse_route_entry(raw_val, mi)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{pname}: invalid exact_m[{k_str!r}]: {exc}")
        for idx, rng in enumerate(entry.get("ranges") or []):
            if not isinstance(rng, Mapping):
                errors.append(f"{pname}: ranges[{idx}] is not a mapping")
                continue
            try:
                lo = int(rng["min_m"])
                hi = int(rng["max_m"])
                if lo > hi:
                    errors.append(f"{pname}: ranges[{idx}] has min_m={lo} > max_m={hi}")
                _parse_route_entry(rng, lo)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{pname}: invalid ranges[{idx}]: {exc}")
        for req_m in required_ms:
            if str(int(req_m)) not in exact_m:
                errors.append(f"{pname}: missing required exact_m[{int(req_m)}]")
    return errors


def _quick_autotune_best_plan(
    x2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    max_heuristics: int = 32,
    iters: int = 6,
) -> CachedPlan:
    """Fast warmup autotuner (only called if ``H3_CUBLASLT_AUTOTUNE=1`` for an unseen ``M``)."""
    m, k = int(x2d.shape[0]), int(x2d.shape[1])
    n = int(weight.shape[0])
    dev_idx = x2d.device.index if x2d.device.index is not None else torch.cuda.current_device()
    cands = enumerate_heuristic_algos(m=m, n=n, k=k, device=dev_idx, max_algos=max_heuristics)
    if not cands:
        return CachedPlan(lib=None, device_index=dev_idx, m=m, n=n, k=k, fallback_to_stock=True)

    out_buf = torch.empty((m, n), dtype=torch.bfloat16, device=x2d.device)
    for _ in range(2):
        F.linear(x2d, weight)
    torch.cuda.synchronize(x2d.device)
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    s_ev.record()
    for _ in range(iters):
        F.linear(x2d, weight)
    e_ev.record()
    torch.cuda.synchronize(x2d.device)
    best_ms = s_ev.elapsed_time(e_ev) / max(iters, 1)
    best_plan: CachedPlan | None = None

    for cand in cands[:max_heuristics]:
        plan = build_plan_for_spec(
            m=m, n=n, k=k, spec=cand.spec, device=dev_idx, raw_algo=cand.raw_algo
        )
        if plan is None:
            continue
        try:
            for _ in range(2):
                plan.run_out(x2d, weight, out_buf)
            torch.cuda.synchronize(x2d.device)
            s_ev.record()
            for _ in range(iters):
                plan.run_out(x2d, weight, out_buf)
            e_ev.record()
            torch.cuda.synchronize(x2d.device)
            ms = s_ev.elapsed_time(e_ev) / max(iters, 1)
        except Exception:  # noqa: BLE001
            plan.destroy()
            continue
        if ms < best_ms:
            if best_plan is not None:
                best_plan.destroy()
            best_ms = ms
            best_plan = plan
        else:
            plan.destroy()

    if best_plan is not None:
        return best_plan
    return CachedPlan(lib=None, device_index=dev_idx, m=m, n=n, k=k, fallback_to_stock=True)


def _get_or_create_plan(x2d: torch.Tensor, weight: torch.Tensor) -> CachedPlan:
    m, k = int(x2d.shape[0]), int(x2d.shape[1])
    n = int(weight.shape[0])
    dev_idx = x2d.device.index if x2d.device.index is not None else torch.cuda.current_device()
    key = (dev_idx, m, n, k)
    plan = _PLAN_CACHE.get(key)
    if plan is not None:
        return plan

    if m < H3_CUBLASLT_PIN_MIN_ROWS or m > H3_CUBLASLT_PIN_MAX_ROWS:
        plan = CachedPlan(lib=None, device_index=dev_idx, m=m, n=n, k=k, fallback_to_stock=True)
        _PLAN_CACHE[key] = plan
        return plan

    route = resolve_pinned_route(m, n, k)
    if route.spec is not None:
        built = build_plan_for_spec(
            m=m, n=n, k=k, spec=route.spec, device=dev_idx, pad_to_m=route.pad_to_m
        )
        if built is not None:
            _PLAN_CACHE[key] = built
            return built
        _trtllm_logger.warning(
            f"cublaslt_pinned_bf16: pinned spec {route.spec.tactic_name} "
            f"(pad_to_m={route.pad_to_m}) failed AlgoCheck for (M={m}, N={n}, K={k}); "
            "falling back to stock F.linear."
        )
    elif route.pad_to_m is not None:
        x_pad = torch.zeros(
            (route.pad_to_m, k), dtype=torch.bfloat16, device=torch.device("cuda", dev_idx)
        )
        plan = CachedPlan(
            lib=None,
            device_index=dev_idx,
            m=m,
            n=n,
            k=k,
            fallback_to_stock=True,
            pad_to_m=route.pad_to_m,
            x_pad_buf=x_pad,
        )
        _PLAN_CACHE[key] = plan
        return plan

    if cublaslt_autotune_enabled():
        plan = _quick_autotune_best_plan(x2d, weight)
        _PLAN_CACHE[key] = plan
        return plan

    plan = CachedPlan(lib=None, device_index=dev_idx, m=m, n=n, k=k, fallback_to_stock=True)
    _PLAN_CACHE[key] = plan
    return plan


# ---------------------------------------------------------------------------
# Opaque torch.library custom_op (Dynamo fullgraph & CUDA-graph safe)
# ---------------------------------------------------------------------------
_OP_NAME = "minimax_h3_v2_cublaslt_pinned_bf16_u8"
if hasattr(torch.ops.trtllm, _OP_NAME):
    _cublaslt_pinned_bf16_op = getattr(torch.ops.trtllm, _OP_NAME)
else:

    @torch.library.custom_op(
        f"trtllm::{_OP_NAME}",
        mutates_args=(),
        device_types="cuda",
    )
    def _cublaslt_pinned_bf16_op(x2d: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        plan = _get_or_create_plan(x2d, weight)
        return plan.run(x2d, weight)

    @_cublaslt_pinned_bf16_op.register_fake
    def _(x2d: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return x2d.new_empty((x2d.shape[0], weight.shape[0]))


def cublaslt_pinned_bf16_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``Y = X @ W^T`` (BF16) via cached pinned ``cuBLASLt`` tactic with exact fallback.

    Preserves arbitrary leading batch dimensions ``(..., K) -> (..., N)`` and introduces zero
    Dynamo graph breaks or cold-``M`` SymInt guard recompiles.
    """
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    out = _cublaslt_pinned_bf16_op(x2d, w)
    if len(orig_shape) == 2:
        return out
    return out.reshape(*orig_shape[:-1], w.shape[0])


def get_cached_plan_summary() -> list[dict[str, Any]]:
    """Return diagnostic summary of active cached plans (for probes/tests)."""
    rows: list[dict[str, Any]] = []
    for (dev_idx, m, n, k), plan in sorted(_PLAN_CACHE.items()):
        rows.append(
            {
                "device": dev_idx,
                "M": m,
                "exec_M": plan.exec_m,
                "pad_to_m": plan.pad_to_m,
                "N": n,
                "K": k,
                "fallback_to_stock": plan.fallback_to_stock,
                "tactic_name": plan.spec.tactic_name if plan.spec else None,
                "is_2cta": plan.spec.is_2cta if plan.spec else False,
                "workspace_bytes": plan.workspace_size,
                "waves_count": plan.waves_count,
            }
        )
    return rows
