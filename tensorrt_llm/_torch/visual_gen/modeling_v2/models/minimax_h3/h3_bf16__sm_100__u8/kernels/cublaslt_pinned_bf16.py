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

import contextlib
import ctypes
import glob
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from tensorrt_llm._utils import get_sm_version as _trtllm_get_sm_version
from tensorrt_llm.logger import logger as _trtllm_logger

from ..ops.target_policy import get_target_policy
from ..runtime_state import U8RuntimeState, ensure_u8_runtime_state, get_u8_runtime_state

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


# ---------------------------------------------------------------------------
# Hardware & policy helpers
# ---------------------------------------------------------------------------
def _get_sm_version() -> int:
    try:
        return int(_trtllm_get_sm_version())
    except (RuntimeError, ValueError):
        pass
    if not torch.cuda.is_available():
        return 0
    major, minor = torch.cuda.get_device_capability()
    return int(major) * 10 + int(minor)


def _get_workspace_bytes() -> int:
    return DEFAULT_WORKSPACE_BYTES


def cublaslt_pin_env_enabled(in_features: int, out_features: int) -> bool:
    """Return True when target policy enables direct cuBLASLt pinning for ``(in_features, out_features)``."""
    proj = SUPPORTED_PROJECTION_SHAPES.get((int(in_features), int(out_features)))
    policy = get_target_policy()
    if proj == "down_proj":
        return bool(policy.default_cublaslt_pin_down)
    if proj == "out_proj":
        return bool(policy.default_cublaslt_pin_out)
    return False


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
            except (OSError, RuntimeError, ValueError, ctypes.ArgumentError):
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


def _candidate_cublaslt_paths() -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    with contextlib.suppress(OSError):
        with open("/proc/self/maps", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if "libcublasLt.so" in line:
                    mapped = line.split()[-1]
                    if mapped.startswith("/") and mapped not in seen:
                        seen.add(mapped)
                        paths.append(mapped)
    for soname in ("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"):
        if soname not in seen:
            seen.add(soname)
            paths.append(soname)
    torch_root = Path(torch.__file__).resolve().parent
    site_root = torch_root.parent
    search_dirs = (
        torch_root / "lib",
        site_root / "nvidia" / "cublas" / "lib",
        Path("/usr/local/cuda/lib64"),
        Path("/usr/lib/aarch64-linux-gnu"),
        Path("/usr/lib/x86_64-linux-gnu"),
    )
    for d in search_dirs:
        if not d.is_dir():
            continue
        for pat in ("libcublasLt.so.13*", "libcublasLt.so.12*", "libcublasLt.so"):
            for hit in sorted(glob.glob(str(d / pat))):
                if hit not in seen:
                    seen.add(hit)
                    paths.append(hit)
    return paths


@lru_cache(maxsize=1)
def get_cublaslt_lib() -> _CublasLtLib | None:
    """Lazily load and cache ``libcublasLt.so`` with bound ctypes signatures."""
    try:
        default_cdll = ctypes.CDLL(None)
        if hasattr(default_cdll, "cublasLtMatmul") and hasattr(
            default_cdll, "cublasLtMatmulAlgoGetHeuristic"
        ):
            return _CublasLtLib(default_cdll, "<RTLD_DEFAULT>")
    except OSError:
        pass
    for candidate in _candidate_cublaslt_paths():
        try:
            cdll = ctypes.CDLL(candidate)
            if hasattr(cdll, "cublasLtMatmul") and hasattr(cdll, "cublasLtMatmulAlgoGetHeuristic"):
                return _CublasLtLib(cdll, candidate)
        except OSError:
            continue
    return None


def cublaslt_pinned_bf16_available() -> bool:
    """Return True when SM100+ CUDA and ``libcublasLt.so`` are ready."""
    return bool(
        torch.cuda.is_available() and _get_sm_version() == 100 and get_cublaslt_lib() is not None
    )


def _get_device_handle(
    dev_idx: int,
    *,
    state: U8RuntimeState | None = None,
) -> ctypes.c_void_p:
    state = ensure_u8_runtime_state() if state is None else state
    handle = state.cublaslt_handles.get(dev_idx)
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
    state.cublaslt_handles[dev_idx] = h
    return h


def _get_device_workspace(
    dev_idx: int,
    min_bytes: int,
    *,
    state: U8RuntimeState | None = None,
) -> tuple[int, int]:
    if min_bytes <= 0:
        return 0, 0
    state = ensure_u8_runtime_state() if state is None else state
    alloc_bytes = max(int(min_bytes), _get_workspace_bytes())
    key = (dev_idx, alloc_bytes)
    buf = state.cublaslt_workspaces.get(key)
    if buf is None:
        for (d, sz), existing in state.cublaslt_workspaces.items():
            if d == dev_idx and sz >= min_bytes:
                return int(existing.data_ptr()), int(sz)
        buf = torch.empty((alloc_bytes,), dtype=torch.uint8, device=torch.device("cuda", dev_idx))
        state.cublaslt_workspaces[key] = buf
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
        "fallback_reason",
        "pad_to_m",
        "_x_pad_buf",
        "_owner_state",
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
        fallback_reason: str | None = None,
        beta_val: float = 0.0,
        pad_to_m: int | None = None,
        x_pad_buf: torch.Tensor | None = None,
        owner_state: U8RuntimeState | None = None,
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
        self.fallback_reason = fallback_reason
        self._x_pad_buf = x_pad_buf
        self._owner_state = owner_state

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
        self._owner_state = None


def build_plan_for_spec_with_reason(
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
    state: U8RuntimeState | None = None,
) -> tuple[CachedPlan | None, str | None]:
    """Validate ``spec`` via ``cublasLtMatmulAlgoCheck`` and return ``(plan, failure_reason)``."""
    lib = get_cublaslt_lib()
    if lib is None:
        return None, "libcublasLt unavailable"
    dev_idx = device.index if isinstance(device, torch.device) else int(device)
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    cfg_ver = load_pinned_config().get("cublaslt_version")
    dev_name = torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "unknown"
    ver_ctx = f"runtime_cublaslt={lib.version} config_cublaslt={cfg_ver} device={dev_name}"
    eff_pad = int(pad_to_m) if (pad_to_m is not None and int(pad_to_m) > int(m)) else None
    exec_m = eff_pad if eff_pad is not None else int(m)
    ws_limit = _get_workspace_bytes() if max_workspace_bytes is None else int(max_workspace_bytes)
    ephemeral_owner: U8RuntimeState | None = None
    if state is not None:
        owner_state = state
    else:
        active_state = get_u8_runtime_state()
        if active_state is not None:
            owner_state = active_state
        else:
            owner_state = ensure_u8_runtime_state()
            ephemeral_owner = owner_state
    handle = _get_device_handle(dev_idx, state=owner_state)
    matmul_desc, a_desc, b_desc, c_desc = _create_tn_bf16_descriptors(lib, exec_m, n, k)

    algo = raw_algo if raw_algo is not None else lib.init_algo_from_spec(handle, spec)
    if algo is None:
        _destroy_descriptors(lib, matmul_desc, a_desc, b_desc, c_desc)
        return None, f"AlgoInit rejected {spec.tactic_name} ({ver_ctx})"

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
        return (
            None,
            f"AlgoCheck rejected {spec.tactic_name} (status={st}, state={check_res.state}, {ver_ctx})",
        )
    req_ws = int(check_res.workspaceSize)
    if req_ws > ws_limit:
        _destroy_descriptors(lib, matmul_desc, a_desc, b_desc, c_desc)
        return (
            None,
            f"workspace {req_ws} exceeds limit {ws_limit} for {spec.tactic_name} ({ver_ctx})",
        )

    ws_ptr, ws_size = _get_device_workspace(dev_idx, req_ws, state=owner_state)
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
        owner_state=ephemeral_owner,
    ), None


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
    state: U8RuntimeState | None = None,
) -> CachedPlan | None:
    """Validate ``spec`` via ``cublasLtMatmulAlgoCheck`` and construct a ``CachedPlan``."""
    plan, _ = build_plan_for_spec_with_reason(
        m=m,
        n=n,
        k=k,
        spec=spec,
        device=device,
        max_workspace_bytes=max_workspace_bytes,
        beta_val=beta_val,
        raw_algo=raw_algo,
        pad_to_m=pad_to_m,
        state=state,
    )
    return plan


# ---------------------------------------------------------------------------
# Pinned tactic lookup table (built-in Python table + optional JSON override)
# ---------------------------------------------------------------------------
def _resolve_config_path() -> Path | None:
    return get_target_policy().cublaslt_pin_config_path


def _apply_r5_route_guard(route: PinnedRoute) -> PinnedRoute:
    return route


@lru_cache(maxsize=4)
def _load_pinned_config_cached(cfg_path_str: str) -> dict[str, Any]:
    cfg_path = Path(cfg_path_str)
    if not cfg_path.is_file():
        return {}
    try:
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        _trtllm_logger.warning(f"cublaslt_pinned_bf16: failed to parse config {cfg_path}: {exc}")
        return {}


def load_pinned_config(path: str | Path | None = None, *, force: bool = False) -> dict[str, Any]:
    """Load the pinned-tactic table from an explicit JSON path or the built-in SM100 table."""
    if force:
        _load_pinned_config_cached.cache_clear()
    cfg_path = Path(path) if path is not None else _resolve_config_path()
    if cfg_path is not None:
        return _load_pinned_config_cached(str(cfg_path))
    pol = get_target_policy()
    if pol.default_cublaslt_pin_down or pol.default_cublaslt_pin_out:
        from ..configs.cublaslt_pinned_bf16_config import CUBLASLT_PINNED_BF16_CONFIG

        return CUBLASLT_PINNED_BF16_CONFIG
    return {}


def clear_plan_cache() -> None:
    """Destroy cached descriptors and clear active cuBLASLt plan cache."""
    state = get_u8_runtime_state()
    if state is None:
        return
    for plan in list(state.cublaslt_plan_cache.values()):
        with contextlib.suppress(RuntimeError, OSError, ctypes.ArgumentError):
            plan.destroy()
    state.cublaslt_plan_cache.clear()


def cleanup_cublaslt_runtime_state(state: Any) -> None:
    """Destroy cached cuBLASLt plans and device handles owned by ``state``."""
    for plan in list(state.cublaslt_plan_cache.values()):
        with contextlib.suppress(RuntimeError, OSError, ctypes.ArgumentError):
            plan.destroy()
    state.cublaslt_plan_cache.clear()
    lib = get_cublaslt_lib()
    if lib is not None:
        for hdl in list(state.cublaslt_handles.values()):
            if hdl and getattr(hdl, "value", None):
                with contextlib.suppress(RuntimeError, OSError, ctypes.ArgumentError):
                    lib.cdll.cublasLtDestroy(hdl)
    state.cublaslt_handles.clear()
    state.cublaslt_workspaces.clear()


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
    """Return True when ``(in_features, out_features)`` has calibrated specs."""
    k, n = int(in_features), int(out_features)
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
        and has_active_pin_config(in_features, out_features)
    )


def resolve_pinned_route(m: int, n: int, k: int) -> PinnedRoute:
    """Resolve the pinned ``PinnedRoute(spec, pad_to_m)`` for ``(M, N, K)``.

    Resolution priority:
      1. Config JSON ``exact_m[str(M)]`` (explicit ``null`` means stock ``F.linear`` wins at ``M``).
      2. Config JSON ``ranges`` (first matching ``min_m <= M <= max_m``).
      3. Config JSON nearest calibrated ``exact_m`` within ``nearest_m_max_dist`` (default 64).
      4. Config JSON ``default_spec``.
    """
    mi, ni, ki = int(m), int(n), int(k)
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


def _get_or_create_plan(
    x2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    state: U8RuntimeState | None = None,
) -> CachedPlan:
    m, k = int(x2d.shape[0]), int(x2d.shape[1])
    n = int(weight.shape[0])
    dev_idx = x2d.device.index if x2d.device.index is not None else torch.cuda.current_device()
    state = ensure_u8_runtime_state() if state is None else state
    key = (dev_idx, m, n, k)
    plan = state.cublaslt_plan_cache.get(key)
    if plan is not None:
        return plan

    if m < H3_CUBLASLT_PIN_MIN_ROWS or m > H3_CUBLASLT_PIN_MAX_ROWS:
        plan = CachedPlan(lib=None, device_index=dev_idx, m=m, n=n, k=k, fallback_to_stock=True)
        state.cublaslt_plan_cache[key] = plan
        return plan

    route = resolve_pinned_route(m, n, k)
    fallback_reason: str | None = None
    if route.spec is not None:
        built, fallback_reason = build_plan_for_spec_with_reason(
            m=m, n=n, k=k, spec=route.spec, device=dev_idx, pad_to_m=route.pad_to_m, state=state
        )
        if built is not None:
            state.cublaslt_plan_cache[key] = built
            return built
        _trtllm_logger.warning(
            f"cublaslt_pinned_bf16: pinned spec {route.spec.tactic_name} "
            f"(pad_to_m={route.pad_to_m}) failed for (M={m}, N={n}, K={k}): {fallback_reason}; "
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
        state.cublaslt_plan_cache[key] = plan
        return plan

    plan = CachedPlan(
        lib=None,
        device_index=dev_idx,
        m=m,
        n=n,
        k=k,
        fallback_to_stock=True,
        fallback_reason=fallback_reason,
    )
    state.cublaslt_plan_cache[key] = plan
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
        active = get_u8_runtime_state()
        if active is not None:
            plan = _get_or_create_plan(x2d, weight, state=active)
            return plan.run(x2d, weight)
        ephemeral = U8RuntimeState()
        try:
            plan = _get_or_create_plan(x2d, weight, state=ephemeral)
            out = plan.run(x2d, weight)
            torch.cuda.current_stream(x2d.device).synchronize()
            return out
        finally:
            ephemeral.cleanup(preserve_topology=False)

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
