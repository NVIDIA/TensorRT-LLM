# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM100 cuBLASLt tactic pinning for MiniMax-H3 Video VAE FP16+bias linear projections.

Targets the two dominant Video VAE decoder projections (36 blocks each, FP16 + bias):
  - ``attn.to_out[0]``: ``[M, 2048] @ [2048, 2048]^T + bias``
    GB200 verified winner (M=89850, CUDA graph, parity_pass=True):
    ``tile=232, cluster=6, splitk=1`` -> 0.5963 ms vs 0.6833 ms stock
    (-12.7% latency, -12.1% energy, -3.13 ms/req over 36 layers).
  - ``ff.net[2]`` (``ffn_down``): ``[M, 8192] @ [2048, 8192]^T + bias``
    GB200 verified winner (M=89850, CUDA graph, parity_pass=True):
    ``tile=513, cluster=6, splitk=1`` -> 2.2233 ms vs 2.4299 ms stock
    (-8.5% latency, -8.0% energy, -7.43 ms/req over 36 layers).
  - Combined verified gain: ``-10.56 ms/req`` with zero custom math changes.

Provides two disjoint integration entrypoints (keeping this file 100% disjoint from
``ops/linear.py``, ``ops/vae.py``, ``components/vae.py``, and ``components/tiled_vae.py``):
  1. ``install_pinned_vae_projections(decoder)`` — installs ``MiniMaxH3VaePinnedLinear``
     (cached CUDA-graph-safe ``cublasLtMatmul`` with ``CUBLASLT_EPILOGUE_BIAS``) on all 36
     decoder blocks' ``attn.to_out[0]`` and ``ff.net[2]``. Hook in
     ``components/vae.py:_prepare_vae_decoder`` right after ``install_fused_vae_ffn(...)``.
  2. ``register_h3_vae_gemm_tunable_tactics(m)`` — registers the resolved cuBLASLt tactics
     via ``torch.cuda.tunable`` (``GemmAndBiasTunableOp_Half_TN``) without touching DiT BF16
     entries in ``ops/linear.py``. Hook in ``components/tiled_vae.py:_ensure_decoder_graphs``
     right after ``h3_vae_attention.warmup(device, b_sz)``.
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import glob
import itertools
import os
import sys
import tempfile
import weakref
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

# Video VAE decoder projection geometry (36 transformer blocks, FP16 + bias)
H3_VAE_TO_OUT_N = 2048
H3_VAE_TO_OUT_K = 2048
H3_VAE_FFN_DOWN_N = 2048
H3_VAE_FFN_DOWN_K = 8192

H3_VAE_GEMM_MIN_ROWS = 4096
H3_VAE_GEMM_MAX_ROWS = 262144
H3_VAE_MAX_WORKSPACE_BYTES = 32 * 1024 * 1024

# Verified GB200 SM100 cuBLASLt heuristic preferences: (tile_id, cluster_shape_id, splitk_num)
H3_VAE_TO_OUT_PREFERRED_CONFIGS: tuple[tuple[int, int, int], ...] = (
    (232, 6, 1),
    (513, 6, 1),
)
H3_VAE_FFN_DOWN_PREFERRED_CONFIGS: tuple[tuple[int, int, int], ...] = (
    (513, 6, 1),
    (232, 6, 1),
)

# cuBLASLt ABI constants (CUDA 12.8 / 13.x SM100, verified against <cublasLt.h> on GB200)
_CUDA_R_16F = 2
_CUDA_R_32F = 0
_CUBLAS_COMPUTE_32F = 68
_CUBLAS_OP_N = 0
_CUBLAS_OP_T = 1
_CUBLASLT_MATMUL_DESC_TRANSA = 3
_CUBLASLT_MATMUL_DESC_TRANSB = 4
_CUBLASLT_MATMUL_DESC_EPILOGUE = 7
_CUBLASLT_MATMUL_DESC_BIAS_POINTER = 8
_CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE = 26
_CUBLASLT_EPILOGUE_BIAS = 4
_CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1
_CUBLASLT_ALGO_CONFIG_ID = 0
_CUBLASLT_ALGO_CONFIG_TILE_ID = 1
_CUBLASLT_ALGO_CONFIG_SPLITK_NUM = 2
_CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME = 3
_CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING = 4
_CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION = 5
_CUBLASLT_ALGO_CONFIG_STAGES_ID = 6
_CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID = 7
_CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID = 8


class _CublasLtMatmulAlgo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _CublasLtMatmulHeuristicResult(ctypes.Structure):
    _fields_ = [
        ("algo", _CublasLtMatmulAlgo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


_CUBLASLT_LIB: ctypes.CDLL | None = None
_CUBLASLT_LOAD_FAILED = False
_DEVICE_HANDLES: dict[int, ctypes.c_void_p] = {}
_DEVICE_WORKSPACES: dict[int, torch.Tensor] = {}
_HEURISTIC_TACTIC_CACHE: dict[
    tuple[int, int, int, int, bool, tuple[tuple[int, int, int], ...]], dict[str, Any] | None
] = {}

_REGISTERED_VAE_TUNABLE_SHAPES: dict[tuple[str, int, int, int], str] = {}
_TUNABLE_UNAVAILABLE = False

_PINNED_MODULE_ID_COUNTER = itertools.count(1)
_PINNED_MODULES: weakref.WeakValueDictionary[int, "MiniMaxH3VaePinnedLinear"] = (
    weakref.WeakValueDictionary()
)
_TRACKED_PINNED_LINEARS: weakref.WeakSet["MiniMaxH3VaePinnedLinear"] = weakref.WeakSet()


def _load_cublaslt() -> ctypes.CDLL | None:
    """Locate and bind the exact ``libcublasLt.so`` loaded by PyTorch once per process."""
    global _CUBLASLT_LIB, _CUBLASLT_LOAD_FAILED
    if _CUBLASLT_LIB is not None:
        return _CUBLASLT_LIB
    if _CUBLASLT_LOAD_FAILED:
        return None

    # Prefer the exact libcublasLt DSO already mapped by PyTorch to avoid dual-library handles.
    cands: list[str | None] = []
    if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
        with contextlib.suppress(Exception), torch.inference_mode():
            dev = torch.device("cuda", torch.cuda.current_device())
            z = torch.zeros((16, 16), device=dev, dtype=torch.float16)
            _ = F.linear(z, z, torch.zeros((16,), device=dev, dtype=torch.float16))
    with contextlib.suppress(OSError):
        with open("/proc/self/maps", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if "libcublasLt.so" in line:
                    path = line.split()[-1]
                    if path.startswith("/") and path not in cands:
                        cands.append(path)
    cands.append(None)
    found = ctypes.util.find_library("cublasLt")
    if found:
        cands.append(found)
    for base in (
        os.path.dirname(os.path.dirname(torch.__file__)),
        *sys.path,
        "/usr/local/cuda/lib64",
        "/usr/lib/aarch64-linux-gnu",
        "/usr/lib/x86_64-linux-gnu",
    ):
        if not base or not os.path.isdir(base):
            continue
        cands.extend(sorted(glob.glob(os.path.join(base, "nvidia/cublas/lib/libcublasLt.so*"))))
        cands.extend(sorted(glob.glob(os.path.join(base, "libcublasLt.so*"))))
    cands.extend(("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"))

    lib: ctypes.CDLL | None = None
    seen: set[str | None] = set()
    for path in cands:
        if path in seen:
            continue
        seen.add(path)
        try:
            cand = ctypes.CDLL(path)
            _ = cand.cublasLtCreate
            _ = cand.cublasLtMatmul
            lib = cand
            break
        except (OSError, AttributeError):
            continue

    if lib is None:
        _CUBLASLT_LOAD_FAILED = True
        logger.warning("H3VaeLinear: libcublasLt.so not found; falling back to stock F.linear.")
        return None

    vp, p_vp = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    c_int, c_u64, c_sz = ctypes.c_int, ctypes.c_uint64, ctypes.c_size_t
    p_sz = ctypes.POINTER(ctypes.c_size_t)

    lib.cublasLtCreate.argtypes = [p_vp]
    lib.cublasLtCreate.restype = c_int
    lib.cublasLtDestroy.argtypes = [vp]
    lib.cublasLtDestroy.restype = c_int
    lib.cublasLtMatmulDescCreate.argtypes = [p_vp, c_int, c_int]
    lib.cublasLtMatmulDescCreate.restype = c_int
    lib.cublasLtMatmulDescDestroy.argtypes = [vp]
    lib.cublasLtMatmulDescDestroy.restype = c_int
    lib.cublasLtMatmulDescSetAttribute.argtypes = [vp, c_int, vp, c_sz]
    lib.cublasLtMatmulDescSetAttribute.restype = c_int
    lib.cublasLtMatrixLayoutCreate.argtypes = [p_vp, c_int, c_u64, c_u64, ctypes.c_int64]
    lib.cublasLtMatrixLayoutCreate.restype = c_int
    lib.cublasLtMatrixLayoutDestroy.argtypes = [vp]
    lib.cublasLtMatrixLayoutDestroy.restype = c_int
    lib.cublasLtMatmulPreferenceCreate.argtypes = [p_vp]
    lib.cublasLtMatmulPreferenceCreate.restype = c_int
    lib.cublasLtMatmulPreferenceDestroy.argtypes = [vp]
    lib.cublasLtMatmulPreferenceDestroy.restype = c_int
    lib.cublasLtMatmulPreferenceSetAttribute.argtypes = [vp, c_int, vp, c_sz]
    lib.cublasLtMatmulPreferenceSetAttribute.restype = c_int
    lib.cublasLtMatmulAlgoGetHeuristic.argtypes = [
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        c_int,
        ctypes.POINTER(_CublasLtMatmulHeuristicResult),
        ctypes.POINTER(c_int),
    ]
    lib.cublasLtMatmulAlgoGetHeuristic.restype = c_int
    lib.cublasLtMatmulAlgoConfigGetAttribute.argtypes = [
        ctypes.POINTER(_CublasLtMatmulAlgo),
        c_int,
        vp,
        c_sz,
        p_sz,
    ]
    lib.cublasLtMatmulAlgoConfigGetAttribute.restype = c_int
    lib.cublasLtMatmul.argtypes = [
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        ctypes.POINTER(_CublasLtMatmulAlgo),
        vp,
        c_sz,
        vp,
    ]
    lib.cublasLtMatmul.restype = c_int

    _CUBLASLT_LIB = lib
    return lib


def _get_device_handle(lib: ctypes.CDLL, dev_idx: int) -> ctypes.c_void_p:
    handle = _DEVICE_HANDLES.get(dev_idx)
    if handle is not None and handle.value:
        return handle
    prev = torch.cuda.current_device()
    try:
        torch.cuda.set_device(dev_idx)
        h = ctypes.c_void_p(0)
        status = int(lib.cublasLtCreate(ctypes.byref(h)))
        if status != 0 or not h.value:
            raise RuntimeError(f"cublasLtCreate failed on cuda:{dev_idx} (status={status})")
        _DEVICE_HANDLES[dev_idx] = h
        return h
    finally:
        if prev != dev_idx:
            torch.cuda.set_device(prev)


def _get_device_workspace(dev_idx: int) -> torch.Tensor:
    """Return a fixed, immutable per-device 32 MiB workspace buffer for CUDA graph safety."""
    ws = _DEVICE_WORKSPACES.get(dev_idx)
    if ws is None:
        ws = torch.empty(
            (H3_VAE_MAX_WORKSPACE_BYTES,),
            dtype=torch.uint8,
            device=torch.device("cuda", dev_idx),
        )
        _DEVICE_WORKSPACES[dev_idx] = ws
    return ws


def _decode_algo(lib: ctypes.CDLL, algo: _CublasLtMatmulAlgo) -> tuple[str, dict[str, int]]:
    vals: dict[str, int] = {}
    for key, attr, ctype in (
        ("id", _CUBLASLT_ALGO_CONFIG_ID, ctypes.c_int32),
        ("tile", _CUBLASLT_ALGO_CONFIG_TILE_ID, ctypes.c_uint32),
        ("stages", _CUBLASLT_ALGO_CONFIG_STAGES_ID, ctypes.c_uint32),
        ("splitk", _CUBLASLT_ALGO_CONFIG_SPLITK_NUM, ctypes.c_int32),
        ("red", _CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, ctypes.c_uint32),
        ("swizzle", _CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, ctypes.c_uint32),
        ("custom", _CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, ctypes.c_uint32),
        ("inner", _CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, ctypes.c_uint16),
        ("cluster", _CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, ctypes.c_uint16),
    ):
        buf, written = ctype(0), ctypes.c_size_t(0)
        rc = int(
            lib.cublasLtMatmulAlgoConfigGetAttribute(
                ctypes.byref(algo),
                attr,
                ctypes.byref(buf),
                ctypes.sizeof(buf),
                ctypes.byref(written),
            )
        )
        vals[key] = int(buf.value) if rc == 0 else 0
    tactic_name = (
        f"Gemm_Cublaslt_id_{vals['id']}_tile_{vals['tile']}_stages_{vals['stages']}"
        f"_splitk_{vals['splitk']}_red_{vals['red']}_swizzle_{vals['swizzle']}"
        f"_custom_{vals['custom']}_inner_{vals['inner']}_cluster_{vals['cluster']}"
    )
    return tactic_name, vals


def _make_matmul_descriptors(
    lib: ctypes.CDLL,
    m: int,
    n: int,
    k: int,
    *,
    has_bias: bool,
    bias_ptr: int = 0,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]:
    op_desc = ctypes.c_void_p(0)
    a_desc = ctypes.c_void_p(0)
    b_desc = ctypes.c_void_p(0)
    c_desc = ctypes.c_void_p(0)
    try:
        if (
            lib.cublasLtMatmulDescCreate(ctypes.byref(op_desc), _CUBLAS_COMPUTE_32F, _CUDA_R_32F)
            != 0
        ):
            raise RuntimeError("cublasLtMatmulDescCreate failed")
        op_t, op_n = ctypes.c_int32(_CUBLAS_OP_T), ctypes.c_int32(_CUBLAS_OP_N)
        if (
            lib.cublasLtMatmulDescSetAttribute(
                op_desc, _CUBLASLT_MATMUL_DESC_TRANSA, ctypes.byref(op_t), ctypes.sizeof(op_t)
            )
            != 0
        ):
            raise RuntimeError("TRANSA SetAttribute failed")
        if (
            lib.cublasLtMatmulDescSetAttribute(
                op_desc, _CUBLASLT_MATMUL_DESC_TRANSB, ctypes.byref(op_n), ctypes.sizeof(op_n)
            )
            != 0
        ):
            raise RuntimeError("TRANSB SetAttribute failed")
        if has_bias:
            epi = ctypes.c_uint32(_CUBLASLT_EPILOGUE_BIAS)
            bdt = ctypes.c_int32(_CUDA_R_16F)
            bp = ctypes.c_void_p(int(bias_ptr))
            if (
                lib.cublasLtMatmulDescSetAttribute(
                    op_desc, _CUBLASLT_MATMUL_DESC_EPILOGUE, ctypes.byref(epi), ctypes.sizeof(epi)
                )
                != 0
            ):
                raise RuntimeError("EPILOGUE SetAttribute failed")
            if (
                lib.cublasLtMatmulDescSetAttribute(
                    op_desc,
                    _CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                    ctypes.byref(bdt),
                    ctypes.sizeof(bdt),
                )
                != 0
            ):
                raise RuntimeError("BIAS_DATA_TYPE SetAttribute failed")
            if (
                lib.cublasLtMatmulDescSetAttribute(
                    op_desc, _CUBLASLT_MATMUL_DESC_BIAS_POINTER, ctypes.byref(bp), ctypes.sizeof(bp)
                )
                != 0
            ):
                raise RuntimeError("BIAS_POINTER SetAttribute failed")
        # Row-major Y[M, N] = X[M, K] @ W[N, K]^T  <=>  Col-major Y^T[N, M] = W[K, N]^T @ X^T[K, M]
        if lib.cublasLtMatrixLayoutCreate(ctypes.byref(a_desc), _CUDA_R_16F, k, n, k) != 0:
            raise RuntimeError("LayoutA failed")
        if lib.cublasLtMatrixLayoutCreate(ctypes.byref(b_desc), _CUDA_R_16F, k, m, k) != 0:
            raise RuntimeError("LayoutB failed")
        if lib.cublasLtMatrixLayoutCreate(ctypes.byref(c_desc), _CUDA_R_16F, n, m, n) != 0:
            raise RuntimeError("LayoutC failed")
        return op_desc, a_desc, b_desc, c_desc
    except Exception:
        _destroy_descriptors(lib, op_desc, a_desc, b_desc, c_desc)
        raise


def _destroy_descriptors(
    lib: ctypes.CDLL,
    op_desc: ctypes.c_void_p,
    a_desc: ctypes.c_void_p,
    b_desc: ctypes.c_void_p,
    c_desc: ctypes.c_void_p,
) -> None:
    for fn, ptr in (
        (lib.cublasLtMatrixLayoutDestroy, c_desc),
        (lib.cublasLtMatrixLayoutDestroy, b_desc),
        (lib.cublasLtMatrixLayoutDestroy, a_desc),
        (lib.cublasLtMatmulDescDestroy, op_desc),
    ):
        if ptr.value:
            with contextlib.suppress(Exception):
                fn(ptr)
            ptr.value = 0


def resolve_vae_cublaslt_tactic(
    m: int,
    n: int,
    k: int,
    *,
    preferred_configs: tuple[tuple[int, int, int], ...],
    has_bias: bool = True,
    device: int | torch.device = 0,
    max_workspace_bytes: int = H3_VAE_MAX_WORKSPACE_BYTES,
) -> dict[str, Any] | None:
    """Resolve the matching SM100 cuBLASLt heuristic entry for ``(m, n, k)``.

    Queries ``cublasLtMatmulAlgoGetHeuristic`` once per unique shape and matches the
    verified GB200 winning ``(tile, cluster, splitk)`` tuple, returning both the exact
    ``algo_data`` (8x uint64) and PyTorch ``Gemm_Cublaslt_*`` tactic string.
    """
    if not torch.cuda.is_available() or get_sm_version() < 100:
        return None
    dev_idx = device.index if isinstance(device, torch.device) else int(device)
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()

    cache_key = (int(m), int(n), int(k), dev_idx, bool(has_bias), tuple(preferred_configs))
    if cache_key in _HEURISTIC_TACTIC_CACHE:
        return _HEURISTIC_TACTIC_CACHE[cache_key]

    lib = _load_cublaslt()
    if lib is None:
        _HEURISTIC_TACTIC_CACHE[cache_key] = None
        return None

    op_desc = a_desc = b_desc = c_desc = ctypes.c_void_p(0)
    pref = ctypes.c_void_p(0)
    try:
        handle = _get_device_handle(lib, dev_idx)
        # Dummy aligned pointer for heuristic query (cuBLASLt inspects alignment only).
        op_desc, a_desc, b_desc, c_desc = _make_matmul_descriptors(
            lib, int(m), int(n), int(k), has_bias=has_bias, bias_ptr=256 if has_bias else 0
        )
        if lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)) != 0:
            raise RuntimeError("cublasLtMatmulPreferenceCreate failed")

        candidates: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        budgets = (0, int(max_workspace_bytes)) if max_workspace_bytes > 0 else (0,)
        for budget in budgets:
            ws_val = ctypes.c_uint64(budget)
            lib.cublasLtMatmulPreferenceSetAttribute(
                pref,
                _CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                ctypes.byref(ws_val),
                ctypes.sizeof(ws_val),
            )
            arr = (_CublasLtMatmulHeuristicResult * 64)()
            ret = ctypes.c_int(0)
            rc = int(
                lib.cublasLtMatmulAlgoGetHeuristic(
                    handle,
                    op_desc,
                    a_desc,
                    b_desc,
                    c_desc,
                    c_desc,
                    pref,
                    64,
                    arr,
                    ctypes.byref(ret),
                )
            )
            if rc != 0:
                continue
            for idx in range(int(ret.value)):
                r = arr[idx]
                if int(r.state) != 0 or int(r.workspaceSize) > int(max_workspace_bytes):
                    continue
                tname, cfg = _decode_algo(lib, r.algo)
                if tname in seen_names:
                    continue
                seen_names.add(tname)
                candidates.append(
                    {
                        "tactic_name": tname,
                        "config": cfg,
                        "workspace_bytes": int(r.workspaceSize),
                        "algo_data": tuple(int(r.algo.data[i]) for i in range(8)),
                    }
                )

        matched: dict[str, Any] | None = None
        for pref_tile, pref_cluster, pref_splitk in preferred_configs:
            for c in candidates:
                cfg = c["config"]
                if (
                    cfg["tile"] == pref_tile
                    and cfg["cluster"] == pref_cluster
                    and cfg["splitk"] == pref_splitk
                ):
                    matched = c
                    break
            if matched is not None:
                break
        if matched is None:
            # Fallback: match tile + splitk even if cuBLASLt minor version encodes cluster differently.
            for pref_tile, _pref_cluster, pref_splitk in preferred_configs:
                for c in candidates:
                    cfg = c["config"]
                    if cfg["tile"] == pref_tile and cfg["splitk"] == pref_splitk:
                        matched = c
                        break
                if matched is not None:
                    break

        _HEURISTIC_TACTIC_CACHE[cache_key] = matched
        return matched
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"H3VaeLinear: heuristic resolution failed for ({m},{n},{k}): {exc}")
        _HEURISTIC_TACTIC_CACHE[cache_key] = None
        return None
    finally:
        if pref.value:
            with contextlib.suppress(Exception):
                lib.cublasLtMatmulPreferenceDestroy(pref)
        _destroy_descriptors(lib, op_desc, a_desc, b_desc, c_desc)


# ---------------------------------------------------------------------------
# Path A: CUDA-Graph-Safe Cached cuBLASLt Module (Zero TunableOp Fallback Risk)
# ---------------------------------------------------------------------------


@dataclass
class _CachedLtPlan:
    lib: ctypes.CDLL
    handle: ctypes.c_void_p
    op_desc: ctypes.c_void_p
    a_desc: ctypes.c_void_p
    b_desc: ctypes.c_void_p
    c_desc: ctypes.c_void_p
    algo: _CublasLtMatmulAlgo
    ws_buf: torch.Tensor | None
    ws_bytes: int
    tactic_name: str

    def close(self) -> None:
        _destroy_descriptors(self.lib, self.op_desc, self.a_desc, self.b_desc, self.c_desc)


class MiniMaxH3VaePinnedLinear(nn.Module):
    """Drop-in replacement for Video VAE FP16+bias ``nn.Linear`` using pinned SM100 cuBLASLt tactics.

    Preserves the exact ``weight`` and ``bias`` ``nn.Parameter`` attributes of the wrapped
    ``nn.Linear`` so ``state_dict()`` and weight loading remain 100% compatible.

    CUDA-graph safety invariants:
      - Heuristic lookup, descriptor creation, and fixed per-device workspace allocation occur
        strictly outside CUDA graph capture (during the pre-capture warmup pass).
      - Inside ``forward()`` on cache hit, the ONLY CUDA call is ``cublasLtMatmul`` on
        ``torch.cuda.current_stream(x.device).cuda_stream`` (zero ``SetAttribute``, zero
        descriptor mutation, zero workspace realloc/free).
      - If a previously unseen ``M`` arrives while ``torch.cuda.is_current_stream_capturing()``
        is ``True``, falls back immediately to ``F.linear`` without touching descriptors.
    """

    def __init__(
        self,
        linear: nn.Linear,
        *,
        preferred_configs: tuple[tuple[int, int, int], ...],
        label: str = "vae_linear",
    ) -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.weight = linear.weight
        self.bias = linear.bias
        self._preferred_configs = tuple(preferred_configs)
        self._label = label
        self._alpha = ctypes.c_float(1.0)
        self._beta = ctypes.c_float(0.0)
        self._plans: dict[tuple[int, int, int], _CachedLtPlan | None] = {}
        self._module_id = next(_PINNED_MODULE_ID_COUNTER)
        _PINNED_MODULES[self._module_id] = self
        _TRACKED_PINNED_LINEARS.add(self)

    def _get_or_build_plan(
        self, m: int, dev_idx: int, bias_ptr: int, has_bias: bool
    ) -> _CachedLtPlan | None:
        key = (m, dev_idx, bias_ptr)
        if key in self._plans:
            return self._plans[key]

        # Never query cuBLASLt heuristics or allocate descriptors/workspaces inside graph capture.
        if torch.cuda.is_current_stream_capturing():
            return None

        resolved = resolve_vae_cublaslt_tactic(
            m,
            self.out_features,
            self.in_features,
            preferred_configs=self._preferred_configs,
            has_bias=has_bias,
            device=dev_idx,
            max_workspace_bytes=H3_VAE_MAX_WORKSPACE_BYTES,
        )
        if resolved is None:
            self._plans[key] = None
            return None

        lib = _load_cublaslt()
        if lib is None:
            self._plans[key] = None
            return None

        try:
            handle = _get_device_handle(lib, dev_idx)
            op_desc, a_desc, b_desc, c_desc = _make_matmul_descriptors(
                lib, m, self.out_features, self.in_features, has_bias=has_bias, bias_ptr=bias_ptr
            )
            algo = _CublasLtMatmulAlgo()
            for i, v in enumerate(resolved["algo_data"]):
                algo.data[i] = int(v)
            ws_bytes = int(resolved["workspace_bytes"])
            ws_buf = _get_device_workspace(dev_idx) if ws_bytes > 0 else None
            plan = _CachedLtPlan(
                lib=lib,
                handle=handle,
                op_desc=op_desc,
                a_desc=a_desc,
                b_desc=b_desc,
                c_desc=c_desc,
                algo=algo,
                ws_buf=ws_buf,
                ws_bytes=ws_bytes,
                tactic_name=str(resolved["tactic_name"]),
            )
            self._plans[key] = plan
            return plan
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"H3VaeLinear({self._label}): plan build failed for M={m}: {exc}")
            self._plans[key] = None
            return None

    def warmup_rows(self, m: int, device: torch.device | int | None = None) -> bool:
        """Pre-build the cached cuBLASLt plan for ``m`` rows outside CUDA graph capture."""
        if self.weight.dtype != torch.float16 or not self.weight.is_cuda:
            return False
        if m < H3_VAE_GEMM_MIN_ROWS or m > H3_VAE_GEMM_MAX_ROWS:
            return False
        dev = (
            self.weight.device
            if device is None
            else (torch.device("cuda", device) if isinstance(device, int) else device)
        )
        dev_idx = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
        has_bias = self.bias is not None and self.bias.dtype == torch.float16
        bias_ptr = int(self.bias.data_ptr()) if has_bias else 0
        return self._get_or_build_plan(int(m), dev_idx, bias_ptr, has_bias) is not None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        b = self.bias
        if (
            not x.is_cuda
            or x.dim() < 2
            or x.dtype != torch.float16
            or w.dtype != torch.float16
            or (b is not None and b.dtype != torch.float16)
            or x.shape[-1] != self.in_features
            or (
                torch.is_grad_enabled()
                and (x.requires_grad or w.requires_grad or (b is not None and b.requires_grad))
            )
        ):
            return F.linear(x, w, b)
        return torch.ops.trtllm.minimax_h3_v2_vae_pinned_linear_u4(x, w, self._module_id, b)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, label={self._label!r}, "
            f"preferred_configs={self._preferred_configs}"
        )

    def clear_plans(self) -> None:
        for plan in self._plans.values():
            if plan is not None:
                plan.close()
        self._plans.clear()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.clear_plans()


def cleanup_vae_pinned_linear_caches(vae: nn.Module | None = None) -> None:
    """Release cached cuBLASLt plans and device workspaces for pinned Video VAE linear layers."""
    if vae is None:
        for mod in list(_TRACKED_PINNED_LINEARS):
            with contextlib.suppress(Exception):
                mod.clear_plans()
        _DEVICE_WORKSPACES.clear()
        return
    if hasattr(vae, "modules"):
        for mod in vae.modules():
            if isinstance(mod, MiniMaxH3VaePinnedLinear):
                with contextlib.suppress(Exception):
                    mod.clear_plans()
    if not any(bool(mod._plans) for mod in list(_TRACKED_PINNED_LINEARS)):
        _DEVICE_WORKSPACES.clear()


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_pinned_linear_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_pinned_linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    module_id: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Opaque torch.compile- and CUDA-graph-safe pinned SM100 cuBLASLt FP16+bias Linear."""
    mod = _PINNED_MODULES.get(int(module_id))
    if mod is None or not weight.is_contiguous() or (bias is not None and not bias.is_contiguous()):
        return F.linear(x, weight, bias)

    x_2d = x if x.is_contiguous() else x.contiguous()
    m = int(x_2d.numel() // mod.in_features)
    if m < H3_VAE_GEMM_MIN_ROWS or m > H3_VAE_GEMM_MAX_ROWS:
        return F.linear(x, weight, bias)

    has_bias = bias is not None
    bias_ptr = int(bias.data_ptr()) if has_bias else 0
    dev_idx = (
        int(x_2d.device.index)
        if x_2d.device.index is not None
        else int(torch.cuda.current_device())
    )
    plan = mod._get_or_build_plan(m, dev_idx, bias_ptr, has_bias)
    if plan is None:
        return F.linear(x, weight, bias)

    out = torch.empty((*x.shape[:-1], mod.out_features), dtype=torch.float16, device=x.device)
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(x.device).cuda_stream))
    ws_ptr = (
        ctypes.c_void_p(int(plan.ws_buf.data_ptr()))
        if (plan.ws_buf is not None and plan.ws_bytes > 0)
        else ctypes.c_void_p(0)
    )
    status = int(
        plan.lib.cublasLtMatmul(
            plan.handle,
            plan.op_desc,
            ctypes.byref(mod._alpha),
            ctypes.c_void_p(int(weight.data_ptr())),
            plan.a_desc,
            ctypes.c_void_p(int(x_2d.data_ptr())),
            plan.b_desc,
            ctypes.byref(mod._beta),
            ctypes.c_void_p(int(out.data_ptr())),
            plan.c_desc,
            ctypes.c_void_p(int(out.data_ptr())),
            plan.c_desc,
            ctypes.byref(plan.algo),
            ws_ptr,
            plan.ws_bytes,
            stream_ptr,
        )
    )
    if status != 0:
        return F.linear(x, weight, bias)
    return out


@_vae_pinned_linear_op.register_fake
def _vae_pinned_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    module_id: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def install_pinned_vae_projections(
    decoder: nn.Module,
    *,
    include_to_out: bool | None = None,
) -> int:
    """Install ``MiniMaxH3VaePinnedLinear`` on Video VAE ``to_out`` and ``ffn_down`` projections.

    Safe to call from ``components/vae.py:_prepare_vae_decoder`` right after
    ``install_fused_vae_ffn(...)``. Idempotent; no-op on SM < 100, when
    ``H3_VAE_PINNED_GEMM=0`` / ``off``, or if ``libcublasLt`` is unavailable.
    Set ``H3_VAE_PINNED_TO_OUT=0`` (or ``include_to_out=False``) to pin ``ffn_down`` only.
    Returns the number of replaced ``nn.Linear`` modules (expected: 72 = 36 * 2, or 36 if ``ffn_down``-only).
    """
    if os.environ.get("H3_VAE_PINNED_GEMM", "1").strip().lower() in ("0", "false", "off", "no"):
        return 0
    if include_to_out is None:
        include_to_out = os.environ.get("H3_VAE_PINNED_TO_OUT", "1").strip().lower() not in (
            "0",
            "false",
            "off",
            "no",
        )
    if getattr(decoder, "_pinned_vae_projections_installed", False):
        return 0
    if not torch.cuda.is_available() or get_sm_version() < 100:
        return 0
    if _load_cublaslt() is None:
        return 0

    blocks = getattr(decoder, "transformer_blocks", None)
    if not blocks:
        return 0

    installed = 0
    for block in blocks:
        orig = getattr(block, "_orig_mod", block)
        if include_to_out:
            attn = getattr(orig, "attn", None)
            to_out = getattr(attn, "to_out", None) if attn is not None else None
            if to_out is not None and len(to_out) > 0 and isinstance(to_out[0], nn.Linear):
                lin = to_out[0]
                if (
                    lin.in_features == H3_VAE_TO_OUT_K
                    and lin.out_features == H3_VAE_TO_OUT_N
                    and lin.weight.dtype == torch.float16
                ):
                    to_out[0] = MiniMaxH3VaePinnedLinear(
                        lin,
                        preferred_configs=H3_VAE_TO_OUT_PREFERRED_CONFIGS,
                        label="vae_to_out",
                    )
                    installed += 1

        ff = getattr(orig, "ff", None)
        net = getattr(ff, "net", None) if ff is not None else None
        if net is not None and len(net) > 2 and isinstance(net[2], nn.Linear):
            lin = net[2]
            if (
                lin.in_features == H3_VAE_FFN_DOWN_K
                and lin.out_features == H3_VAE_FFN_DOWN_N
                and lin.weight.dtype == torch.float16
            ):
                net[2] = MiniMaxH3VaePinnedLinear(
                    lin,
                    preferred_configs=H3_VAE_FFN_DOWN_PREFERRED_CONFIGS,
                    label="vae_ffn_down",
                )
                installed += 1

    decoder._pinned_vae_projections_installed = installed > 0
    if installed > 0:
        targets = "to_out=t232/t513+c6, ffn_down=t513/c6" if include_to_out else "ffn_down=t513/c6"
        logger.info(
            f"MiniMax-H3 Video VAE: installed pinned SM100 cuBLASLt projections "
            f"({targets}) on {installed} Linear layers."
        )
    return installed


def warmup_pinned_vae_projections(
    decoder: nn.Module,
    m: int,
    device: torch.device | int | None = None,
) -> int:
    """Pre-warm all installed ``MiniMaxH3VaePinnedLinear`` modules for row count ``m``."""
    count = 0
    for mod in decoder.modules():
        if isinstance(mod, MiniMaxH3VaePinnedLinear) and mod.warmup_rows(m, device=device):
            count += 1
    return count


# ---------------------------------------------------------------------------
# Path B: PyTorch torch.cuda.tunable Registration (Mirrors ops/linear.py)
# ---------------------------------------------------------------------------


def h3_vae_gemm_params_signature(n: int, m: int, k: int) -> str:
    """Return PyTorch TunableOp params signature for ``[m, k] @ [n, k]^T``."""
    n_i, m_i, k_i = int(n), int(m), int(k)
    return f"tn_{n_i}_{m_i}_{k_i}_ld_{k_i}_{k_i}_{n_i}"


def register_h3_vae_gemm_tunable_tactic(
    n: int,
    m: int,
    k: int,
    *,
    tactic_name: str,
    op_cls: str = "GemmAndBiasTunableOp_Half_TN",
    min_rows: int = H3_VAE_GEMM_MIN_ROWS,
    max_rows: int = H3_VAE_GEMM_MAX_ROWS,
    label: str = "H3VaeGemmTunable",
) -> bool:
    """Pin an SM100 cuBLASLt FP16+bias tactic via ``torch.cuda.tunable``.

    Leaves DiT BF16 entries registered by ``ops/linear.py`` untouched and keeps
    online tuning disabled (``tuning_enable(False)``).
    """
    global _TUNABLE_UNAVAILABLE
    n_i, rows, k_i = int(n), int(m), int(k)
    if not tactic_name or rows < int(min_rows) or rows > int(max_rows):
        return False
    key = (op_cls, n_i, rows, k_i)
    prev = _REGISTERED_VAE_TUNABLE_SHAPES.get(key)
    if prev is not None:
        return prev == tactic_name
    if _TUNABLE_UNAVAILABLE or not torch.cuda.is_available() or get_sm_version() < 100:
        return False
    tun = getattr(torch.cuda, "tunable", None)
    if tun is None or not hasattr(tun, "read_file") or not hasattr(tun, "get_validators"):
        _TUNABLE_UNAVAILABLE = True
        return False

    try:
        already_enabled = bool(tun.is_enabled()) if hasattr(tun, "is_enabled") else False
        tun.tuning_enable(False)
        tun.enable(True)
        validators = tun.get_validators()
        val_items = validators.items() if isinstance(validators, dict) else validators
        lines = [f"Validator,{vk},{vv}" for vk, vv in val_items]
        lines.append(f"{op_cls},{h3_vae_gemm_params_signature(n_i, rows, k_i)},{tactic_name},0.1")
        fd, tmp_path = tempfile.mkstemp(prefix="h3_vae_gemm_tunable_", suffix=".csv")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            if not already_enabled and hasattr(tun, "set_filename"):
                tun.set_filename(tmp_path, False)
            ok = tun.read_file(tmp_path) is not False
            if not already_enabled and hasattr(tun, "get_results"):
                tun.get_results()
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
        if ok:
            _REGISTERED_VAE_TUNABLE_SHAPES[key] = tactic_name
            logger.info(
                f"{label}: registered {op_cls} {tactic_name} for M={rows} (N={n_i}, K={k_i})."
            )
            return True
        logger.warning(
            f"{label}: read_file rejected {op_cls} {tactic_name} for M={rows} (N={n_i}, K={k_i})."
        )
        return False
    except Exception as exc:  # noqa: BLE001
        _TUNABLE_UNAVAILABLE = True
        logger.warning(f"{label}: unavailable ({type(exc).__name__}: {exc}).")
        return False


def register_h3_vae_gemm_tunable_tactics(
    m: int,
    *,
    to_out_tactic: str | None = None,
    ffn_down_tactic: str | None = None,
    op_cls: str = "GemmAndBiasTunableOp_Half_TN",
    device: int | torch.device = 0,
) -> dict[str, bool]:
    """Resolve and register SM100 cuBLASLt tactics for Video VAE ``to_out`` and ``ffn_down``.

    When explicit tactic strings are omitted, auto-resolves the exact cuBLASLt tactic string
    matching the GB200 verified winners (``to_out``: ``t232/c6/sk1``, ``ffn_down``: ``t513/c6/sk1``).
    """
    rows = int(m)
    if rows < H3_VAE_GEMM_MIN_ROWS or rows > H3_VAE_GEMM_MAX_ROWS:
        return {"to_out": False, "ffn_down": False}

    t_out = to_out_tactic
    if t_out is None:
        res_out = resolve_vae_cublaslt_tactic(
            rows,
            H3_VAE_TO_OUT_N,
            H3_VAE_TO_OUT_K,
            preferred_configs=H3_VAE_TO_OUT_PREFERRED_CONFIGS,
            has_bias=True,
            device=device,
        )
        t_out = str(res_out["tactic_name"]) if res_out else None

    t_ffn = ffn_down_tactic
    if t_ffn is None:
        res_ffn = resolve_vae_cublaslt_tactic(
            rows,
            H3_VAE_FFN_DOWN_N,
            H3_VAE_FFN_DOWN_K,
            preferred_configs=H3_VAE_FFN_DOWN_PREFERRED_CONFIGS,
            has_bias=True,
            device=device,
        )
        t_ffn = str(res_ffn["tactic_name"]) if res_ffn else None

    return {
        "to_out": (
            register_h3_vae_gemm_tunable_tactic(
                H3_VAE_TO_OUT_N,
                rows,
                H3_VAE_TO_OUT_K,
                tactic_name=t_out,
                op_cls=op_cls,
                label="H3VaeToOutTunable",
            )
            if t_out
            else False
        ),
        "ffn_down": (
            register_h3_vae_gemm_tunable_tactic(
                H3_VAE_FFN_DOWN_N,
                rows,
                H3_VAE_FFN_DOWN_K,
                tactic_name=t_ffn,
                op_cls=op_cls,
                label="H3VaeFfnDownTunable",
            )
            if t_ffn
            else False
        ),
    }
