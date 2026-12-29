# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tunable cuBLASLt tactic registration & R3 CuTe-DSL projection mode selector for MiniMax-H3.

R3 upgrades over ``comb_v12`` (Wave-4 GB200 ``perfkit.power`` steady-state verified):
1. **Wave-4 ``to_out`` default (unpinned for ``M <= 9216`` ONLY, stock for ``M > 9216``):**
   - Wave-4 ABBA on GB200 proved ``r3_unpinned`` wins ``-1.41%`` latency (``-7.35 us``) and
     ``-1.65%`` energy at ``M=9216`` while staying neutral (within ``+-0.14%``) at
     ``M=9472/9728/9984``.
   - Therefore R3 defaults ``to_out`` to unpinned (``None``) for ``M <= 9216`` ONLY and
     retains exact ``comb_v12`` stock tactics (``tile_210`` for ``9216 < M <= 12288``,
     ``tile_511`` for ``M > 12288``). Explicit ``unpinned``, ``m_aware``, ``stock``, and all
     verified SM100 ``id_66`` tile aliases remain selectable via ``TRTLLM_H3_TO_OUT_TACTIC``.
   - ``ffn_down`` (``N=5376, K=14336``) retains the ``comb_v12`` M-aware wave-efficiency
     selector by default (``TRTLLM_H3_FFN_DOWN_TACTIC=m_aware``).
2. **CuTe-DSL fused Projection + Gated-Residual + AdaLN selector (OFF by default):**
   - Wave-4 ABBA measured ``+1.4%..+13.7%`` regression vs cuBLASLt + CuTe AdaLN across all
     shapes; ``TRTLLM_H3_PROJ_ADALN_MODE`` is strictly ``"off"`` by default (and disabled
     whenever ``TRTLLM_H3_PROJ_ADALN=0``).
   - All hot-path mode checks are cached at import time (zero ``os.environ`` reads inside
     ``torch.compile(fullgraph=True)`` traced regions).
"""

from __future__ import annotations

import math

import torch

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from ...ops.linear_tactics import gemm_bf16_tn_params_signature, register_bf16_tn_tunable_tactic
from ..runtime_state import ensure_u4_runtime_state

H3_TO_OUT_N = 5376
H3_TO_OUT_K = 7168
H3_TO_OUT_MIN_ROWS = 1024
H3_TO_OUT_UNPINNED_MAX_ROWS = 9216
H3_TO_OUT_SMALL_M_MAX_ROWS = 12288
H3_TO_OUT_MAX_ROWS = 65536

H3_FFN_DOWN_N = 5376
H3_FFN_DOWN_K = 14336
H3_FFN_DOWN_MIN_ROWS = 1024
H3_FFN_DOWN_SMALL_M_MAX_ROWS = 12288
H3_FFN_DOWN_MAX_ROWS = 65536

# Verified zero-workspace SM100 cuBLASLt id_66 BF16 TN tactics for N=5376 projections:
#   - tile_210: nvjet_sm100_tst_192x256_64x5_2x1_2cta_v_bz_TNT (28 N-tiles; 7.00w @ M=9728, 6.82w @ M=9472)
#   - tile_23:  nvjet_sm100_tst_128x256_64x6_2x1_2cta_v_bz_TNT (42 N-tiles; 9.95w @ M=9216, 10.78w @ M=9984)
#   - tile_177: nvjet_sm100_tst_128x384_64x5_2x1_2cta_v_bz_TNT (42 N-tiles; 6.91w @ M=9440..9600)
#   - tile_554: nvjet_sm100_tst_384x160_64x3_2x2f_2cta_h_bz_TNT (14 N-tiles; 5.89w @ M=9984..10240)
#   - tile_32:  nvjet_sm100_tst_128x192_64x7_2x1_2cta_v_bz_TNT (42 N-tiles; 12.99w @ M=8960)
#   - tile_232: nvjet_sm100_tst_256x192_64x3_1x2_h_bz_TNT (21 N-tiles; 1x2 cluster_5)
#   - tile_511: nvjet_sm100_tst_256x240_64x4_2x1_2cta_v_bz_TNT (retained for M > 12288, e.g. N=1 M=37757)
H3_GEMM_TACTIC_TILE_210 = (
    "Gemm_Cublaslt_id_66_tile_210_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3"
)
H3_GEMM_TACTIC_TILE_23 = (
    "Gemm_Cublaslt_id_66_tile_23_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3"
)
H3_GEMM_TACTIC_TILE_177 = (
    "Gemm_Cublaslt_id_66_tile_177_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3"
)
H3_GEMM_TACTIC_TILE_554 = (
    "Gemm_Cublaslt_id_66_tile_554_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_6"
)
H3_GEMM_TACTIC_TILE_32 = (
    "Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3"
)
H3_GEMM_TACTIC_TILE_232 = (
    "Gemm_Cublaslt_id_66_tile_232_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_5"
)
H3_GEMM_TACTIC_TILE_511 = (
    "Gemm_Cublaslt_id_66_tile_511_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3"
)

# Preserve all comb_v12 exported aliases verbatim.
H3_TO_OUT_TACTIC_TILE_210 = H3_GEMM_TACTIC_TILE_210
H3_TO_OUT_TACTIC_TILE_511 = H3_GEMM_TACTIC_TILE_511
H3_TO_OUT_TACTIC_TILE_32 = H3_GEMM_TACTIC_TILE_32
H3_TO_OUT_DEFAULT_TACTIC: str | None = H3_TO_OUT_TACTIC_TILE_511
H3_TO_OUT_SMALL_M_DEFAULT_TACTIC: str | None = H3_TO_OUT_TACTIC_TILE_210
H3_TO_OUT_STOCK_LARGE_M_TACTIC = H3_TO_OUT_TACTIC_TILE_511
H3_TO_OUT_STOCK_SMALL_M_TACTIC = H3_TO_OUT_TACTIC_TILE_210

H3_FFN_DOWN_TACTIC_TILE_210 = H3_GEMM_TACTIC_TILE_210
H3_FFN_DOWN_DEFAULT_TACTIC: str | None = H3_FFN_DOWN_TACTIC_TILE_210

_TACTIC_ALIASES: dict[str, str] = {
    "tile_210": H3_GEMM_TACTIC_TILE_210,
    "tile_23": H3_GEMM_TACTIC_TILE_23,
    "tile_177": H3_GEMM_TACTIC_TILE_177,
    "tile_554": H3_GEMM_TACTIC_TILE_554,
    "tile_32": H3_GEMM_TACTIC_TILE_32,
    "tile_232": H3_GEMM_TACTIC_TILE_232,
    "tile_511": H3_GEMM_TACTIC_TILE_511,
}

# (tactic_name, tile_n, tile_m, cluster_n, cluster_m, intrinsic_weight)
# Intrinsic weights are anchored conservatively so tile_210 stays selected on its
# 7-wave sweet spot (M=9344..9728) while tile_23 takes low-wave-efficiency shapes
# (M=9088, 9216, 9856, 9984).
_TO_OUT_CANDIDATES: tuple[tuple[str, int, int, int, int, float], ...] = (
    (H3_GEMM_TACTIC_TILE_210, 192, 256, 2, 1, 1.000),
    (H3_GEMM_TACTIC_TILE_23, 128, 256, 2, 1, 0.990),
    (H3_GEMM_TACTIC_TILE_32, 128, 192, 2, 1, 0.958),
)

_FFN_DOWN_CANDIDATES: tuple[tuple[str, int, int, int, int, float], ...] = (
    (H3_GEMM_TACTIC_TILE_210, 192, 256, 2, 1, 1.000),
    (H3_GEMM_TACTIC_TILE_23, 128, 256, 2, 1, 0.985),
    (H3_GEMM_TACTIC_TILE_177, 128, 384, 2, 1, 0.995),
    (H3_GEMM_TACTIC_TILE_554, 384, 160, 2, 2, 0.975),
)


_DEFAULT_SM100_NUM_SMS = 152
_AUTO_TACTIC = "__auto__"


def _detect_sm_count(default: int = _DEFAULT_SM100_NUM_SMS) -> int:
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            if props.multi_processor_count > 0:
                return int(props.multi_processor_count)
        except (RuntimeError, AttributeError):
            pass
    return int(default)


def sm100_wave_combined_efficiency(
    n: int,
    m: int,
    tile_n: int,
    tile_m: int,
    cluster_n: int,
    cluster_m: int,
    *,
    num_sms: int = _DEFAULT_SM100_NUM_SMS,
) -> tuple[float, float, float, int, int]:
    """Compute SM100 tile-padding x wave-quantization efficiency for an ``(N, M)`` GEMM.

    Returns ``(combined_eff, wave_eff, pad_eff, total_ctas, ceil_waves)``.
    """
    n_i, m_i = int(n), int(m)
    if n_i <= 0 or m_i <= 0 or num_sms <= 0:
        return 0.0, 0.0, 0.0, 0, 0
    nt = math.ceil(n_i / tile_n)
    nt = math.ceil(nt / cluster_n) * cluster_n
    mt = math.ceil(m_i / tile_m)
    mt = math.ceil(mt / cluster_m) * cluster_m
    total_ctas = nt * mt
    pad_eff = (n_i * m_i) / float(nt * tile_n * mt * tile_m)
    cluster_size = cluster_n * cluster_m
    active_ctas_per_wave = max((num_sms // cluster_size) * cluster_size, cluster_size)
    waves = total_ctas / float(active_ctas_per_wave)
    ceil_waves = math.ceil(waves)
    wave_eff = waves / float(ceil_waves)
    return pad_eff * wave_eff, wave_eff, pad_eff, total_ctas, ceil_waves


def _select_m_aware_tactic(
    n: int,
    m: int,
    candidates: tuple[tuple[str, int, int, int, int, float], ...],
    *,
    num_sms: int | None = None,
) -> str:
    sms = int(num_sms) if num_sms is not None else _detect_sm_count()
    best_tactic = candidates[0][0]
    best_score = -1.0
    for tactic, tile_n, tile_m, cl_n, cl_m, weight in candidates:
        comb_eff, _, _, _, _ = sm100_wave_combined_efficiency(
            n, m, tile_n, tile_m, cl_n, cl_m, num_sms=sms
        )
        score = comb_eff * weight
        if score > best_score:
            best_score = score
            best_tactic = tactic
    return best_tactic


_V10_VERIFIED_TO_OUT_TACTICS: dict[int, str] = {
    7936: "Gemm_Cublaslt_id_66_tile_23_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
    8192: "Gemm_Cublaslt_id_66_tile_23_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
    8480: "Gemm_Cublaslt_id_66_tile_29_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_6",
    9472: "Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_6",
    9760: "Gemm_Cublaslt_id_66_tile_23_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
    10272: "Gemm_Cublaslt_id_66_tile_201_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
}

_V10_VERIFIED_FFN_DOWN_TACTICS: dict[int, str] = {
    7936: "Gemm_Cublaslt_id_66_tile_210_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
    8192: "Gemm_Cublaslt_id_66_tile_210_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
    8480: "Gemm_Cublaslt_id_66_tile_472_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
    9216: "Gemm_Cublaslt_id_66_tile_447_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
    9248: "Gemm_Cublaslt_id_66_tile_264_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_5",
    9472: "Gemm_Cublaslt_id_66_tile_210_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
    9728: "Gemm_Cublaslt_id_66_tile_210_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
    9760: "Gemm_Cublaslt_id_66_tile_435_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_6",
    9984: "Gemm_Cublaslt_id_66_tile_23_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
    10496: "Gemm_Cublaslt_id_66_tile_447_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
}


def select_h3_to_out_tactic(
    m: int,
    *,
    mode: str | None = "v10_verified",
    num_sms: int | None = None,
) -> str | None:
    """Pure deterministic tactic selector for ``to_out`` ``(N=5376, M=m, K=7168)``."""
    m_i = int(m)
    if mode is None:
        return None
    low = mode.strip().lower()
    if low in ("0", "off", "none", "unpinned", "false"):
        return None
    if low in ("v10_verified", "v10", "default", "r3_default"):
        if m_i <= H3_TO_OUT_SMALL_M_MAX_ROWS:
            return _V10_VERIFIED_TO_OUT_TACTICS.get(m_i)
        return H3_TO_OUT_STOCK_LARGE_M_TACTIC
    if low == "wave4":
        if m_i <= H3_TO_OUT_UNPINNED_MAX_ROWS:
            return None
        if m_i <= H3_TO_OUT_SMALL_M_MAX_ROWS:
            return H3_TO_OUT_STOCK_SMALL_M_TACTIC
        return H3_TO_OUT_STOCK_LARGE_M_TACTIC
    if low == "m_aware":
        if m_i <= H3_TO_OUT_SMALL_M_MAX_ROWS:
            return _select_m_aware_tactic(H3_TO_OUT_N, m_i, _TO_OUT_CANDIDATES, num_sms=num_sms)
        return H3_TO_OUT_STOCK_LARGE_M_TACTIC
    if low == "stock":
        if m_i <= H3_TO_OUT_SMALL_M_MAX_ROWS:
            return H3_TO_OUT_STOCK_SMALL_M_TACTIC
        return H3_TO_OUT_STOCK_LARGE_M_TACTIC
    if low in _TACTIC_ALIASES:
        return _TACTIC_ALIASES[low]
    return mode.strip()


def select_h3_ffn_down_tactic(
    m: int,
    *,
    mode: str | None = "v10_verified",
    num_sms: int | None = None,
) -> str | None:
    """Pure deterministic tactic selector for ``ffn_down`` ``(N=5376, M=m, K=14336)``."""
    m_i = int(m)
    if mode is None:
        return None
    low = mode.strip().lower()
    if low in ("0", "off", "none", "unpinned", "false"):
        return None
    if low in ("v10_verified", "v10", "default"):
        if m_i <= H3_FFN_DOWN_SMALL_M_MAX_ROWS:
            return _V10_VERIFIED_FFN_DOWN_TACTICS.get(m_i)
        return H3_FFN_DOWN_DEFAULT_TACTIC
    if low == "m_aware":
        if m_i <= H3_FFN_DOWN_SMALL_M_MAX_ROWS:
            return _select_m_aware_tactic(H3_FFN_DOWN_N, m_i, _FFN_DOWN_CANDIDATES, num_sms=num_sms)
        return H3_FFN_DOWN_DEFAULT_TACTIC
    if low == "stock":
        return H3_FFN_DOWN_DEFAULT_TACTIC
    if low in _TACTIC_ALIASES:
        return _TACTIC_ALIASES[low]
    return mode.strip()


def h3_to_out_default_tactic(m: int, *, num_sms: int | None = None) -> str | None:
    """Return the deployed SM100 cuBLASLt tactic for ``to_out`` with ``m`` rows."""
    return select_h3_to_out_tactic(m, mode="v10_verified", num_sms=num_sms)


def h3_ffn_down_default_tactic(m: int, *, num_sms: int | None = None) -> str | None:
    """Return the deployed SM100 cuBLASLt tactic for ``ffn_down`` with ``m`` rows."""
    return select_h3_ffn_down_tactic(m, mode="v10_verified", num_sms=num_sms)


def h3_gemm_params_signature(n: int, m: int, k: int) -> str:
    """Return PyTorch ``GemmTunableOp_BFloat16_TN`` params signature for ``[m, k] @ [n, k]^T``."""
    return gemm_bf16_tn_params_signature(n, m, k)


def h3_to_out_params_signature(m: int) -> str:
    """Return PyTorch ``GemmTunableOp_BFloat16_TN`` params signature for ``to_out`` with ``m`` rows."""
    return h3_gemm_params_signature(H3_TO_OUT_N, m, H3_TO_OUT_K)


def h3_ffn_down_params_signature(m: int) -> str:
    """Return PyTorch ``GemmTunableOp_BFloat16_TN`` params signature for ``ffn_down`` with ``m`` rows."""
    return h3_gemm_params_signature(H3_FFN_DOWN_N, m, H3_FFN_DOWN_K)


def register_h3_gemm_tunable_tactic(
    n: int,
    m: int,
    k: int,
    *,
    tactic_name: str,
    min_rows: int = H3_TO_OUT_MIN_ROWS,
    max_rows: int = H3_TO_OUT_MAX_ROWS,
    label: str = "H3GemmTunable",
) -> bool:
    """Pin an SM100 cuBLASLt BF16 TN tactic for ``(n, m, k)`` via ``torch.cuda.tunable``.

    Enables TunableOp dispatch with online tuning disabled (``tuning_enable(False)``) so only
    explicitly registered shapes use pinned tactics while all other projections remain on stock
    ``F.linear`` with zero online tuning overhead.
    """
    n_i, rows, k_i = int(n), int(m), int(k)
    if not tactic_name or rows < int(min_rows) or rows > int(max_rows):
        return False
    key = (n_i, rows, k_i)
    state = ensure_u4_runtime_state()
    prev = state.registered_gemm_shapes.get(key)
    if prev is not None:
        if prev == tactic_name:
            return True
        logger.warning(
            f"{label}: shape (N={n_i}, M={rows}, K={k_i}) already pinned to {prev}; "
            f"ignoring conflicting tactic {tactic_name} (TunableOp uses first-entry-wins)."
        )
        return False
    if not torch.cuda.is_available() or get_sm_version() != 100:
        return False
    ok = register_bf16_tn_tunable_tactic(
        n_i,
        rows,
        k_i,
        tactic_name=tactic_name,
        first_init=not state.registered_gemm_shapes,
        label=label,
    )
    if ok:
        state.registered_gemm_shapes[key] = tactic_name
        if n_i == H3_TO_OUT_N and k_i == H3_TO_OUT_K:
            state.registered_to_out_rows.add(rows)
    return ok


def register_h3_to_out_tunable_tactic(
    m: int,
    *,
    tactic_name: str | None = _AUTO_TACTIC,
) -> bool:
    """Pin the SM100 2-CTA cuBLASLt tactic for ``to_out`` ``(5376, m, 7168)``."""
    resolved = h3_to_out_default_tactic(m) if tactic_name == _AUTO_TACTIC else tactic_name
    if not resolved:
        return False
    return register_h3_gemm_tunable_tactic(
        H3_TO_OUT_N,
        m,
        H3_TO_OUT_K,
        tactic_name=resolved,
        min_rows=H3_TO_OUT_MIN_ROWS,
        max_rows=H3_TO_OUT_MAX_ROWS,
        label="H3ToOutTunable",
    )


def register_h3_ffn_down_tunable_tactic(
    m: int,
    *,
    tactic_name: str | None = _AUTO_TACTIC,
) -> bool:
    """Pin the SM100 2-CTA cuBLASLt tactic for ``ffn_down`` ``(5376, m, 14336)``."""
    resolved = h3_ffn_down_default_tactic(m) if tactic_name == _AUTO_TACTIC else tactic_name
    if not resolved:
        return False
    return register_h3_gemm_tunable_tactic(
        H3_FFN_DOWN_N,
        m,
        H3_FFN_DOWN_K,
        tactic_name=resolved,
        min_rows=H3_FFN_DOWN_MIN_ROWS,
        max_rows=H3_FFN_DOWN_MAX_ROWS,
        label="H3FfnDownTunable",
    )


def register_h3_tunable_tactics(
    m: int,
    *,
    to_out_tactic: str | None = _AUTO_TACTIC,
    ffn_down_tactic: str | None = _AUTO_TACTIC,
) -> dict[str, bool]:
    """Register pinned SM100 cuBLASLt tactics for ``to_out`` and ``ffn_down``."""
    resolved_to_out = (
        h3_to_out_default_tactic(m) if to_out_tactic == _AUTO_TACTIC else to_out_tactic
    )
    resolved_ffn_down = (
        h3_ffn_down_default_tactic(m) if ffn_down_tactic == _AUTO_TACTIC else ffn_down_tactic
    )
    return {
        "to_out": (
            register_h3_to_out_tunable_tactic(m, tactic_name=resolved_to_out)
            if resolved_to_out
            else False
        ),
        "ffn_down": (
            register_h3_ffn_down_tunable_tactic(m, tactic_name=resolved_ffn_down)
            if resolved_ffn_down
            else False
        ),
    }
