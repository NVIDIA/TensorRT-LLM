# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 low-M BF16 GEMM dispatch and vectorized 3D GPU trtllm-gen NVFP4 MoE weight repacking."""

from __future__ import annotations

import functools
from typing import Dict, Optional, Tuple

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modules import low_m_mma_gemm
from tensorrt_llm._torch.moe.core.trtllm_gen.row_permutation import (
    trtllmgen_maybe_get_cached_w2_permute_indices,
    trtllmgen_maybe_get_cached_w3_w1_permute_indices,
)

# Use the engine PDL policy for all launches, including CUDA graph replay.
_ENABLE_PDL = get_env_enable_pdl()

# --------------------------------------------------------------------------------------
# 1. SM103 Low-M BF16 GEMM Dispatch
#
# Per-(N, K, out_is_fp32) tactic table measured cold-L2 on GB300 (SM103) against
# `cublas_mm` across all Step-5 decoder projections (`M <= 32`). Each entry is a sorted
# tuple of `(max_m, backend, tactic)` where `backend` is one of:
#   - "direct": FlashInfer `run_direct_dense` with `DirectTactic(*tactic)` (bf16 out)
#   - "splitk": FlashInfer `run_splitk_dense` with `SplitKTactic(*tactic)` (bf16 out)
#   - "warp_mma": TRT-LLM `low_m_mma_gemm` with `tactic_bf16=tactic` (bf16 or fp32 out)
# Shapes or M values outside the table, non-SM100/103 devices, or unavailable backends
# fall back cleanly to `cublas_mm`.
# --------------------------------------------------------------------------------------

LOW_M_MAX = 32

_CHOICES: Dict[Tuple[int, int, bool], Tuple[Tuple[int, str, tuple], ...]] = {
    # --- Shared across TP4 / TEP4 / DEP4 / DEP2 ---
    # MoE router (BF16 x BF16 -> FP32): +24% at M<=16, +10% at M<=32 across 88 layers.
    (352, 4096, True): (
        (16, "warp_mma", (16, 1, 1, 0, 1)),
        (32, "warp_mma", (8, 2, 4, 0, 1)),
    ),
    # --- TP4 / TEP4 projections ---
    # qkvg (3472, 4096)
    (3472, 4096, False): (
        (1, "direct", (256, 2, 1)),
        (8, "splitk", (64, 8, 2, 12)),
        (16, "splitk", (64, 16, 2, 11)),
    ),
    # o_proj (4096, 3072)
    (4096, 3072, False): (
        (1, "direct", (192, 2, 1)),
        (8, "warp_mma", (16, 2, 1, 0, 1)),
    ),
    # idx (1544, 4096)
    (1544, 4096, False): (
        (1, "direct", (256, 2, 1)),
        (8, "splitk", (128, 8, 4, 6)),
        (16, "splitk", (128, 16, 4, 5)),
        (32, "splitk", (64, 32, 2, 9)),
    ),
    # shared_gu (768, 4096): +24%..+45% across 88 layers.
    (768, 4096, False): (
        (1, "warp_mma", (8, 2, 2, 0, 1)),
        (16, "warp_mma", (16, 1, 1, 0, 1)),
    ),
    # shared_dn (4096, 384): +3%..+23% across 88 layers.
    (4096, 384, False): ((16, "warp_mma", (2, 2, 1, 0, 1)),),
    # dense_gu (6912, 4096)
    (6912, 4096, False): ((1, "direct", (256, 2, 1)),),
    # dense_dn (4096, 3456)
    (4096, 3456, False): ((8, "splitk", (64, 8, 1, 12)),),
    # --- DEP4 / DEP2 projections (full unsharded attention & shared expert) ---
    # qkvg (13888, 4096): +33% at M=1, +14% at M<=8 across 69 sliding layers.
    (13888, 4096, False): (
        (1, "direct", (256, 2, 1)),
        (8, "warp_mma", (16, 2, 1, 0, 1)),
    ),
    # fused qkvg+idx (18512, 4096): +11% over fused cublas at M<=8 across 23 sparse layers.
    (18512, 4096, False): ((8, "warp_mma", (16, 2, 1, 0, 1)),),
    # o_proj (4096, 12288): +35% at M=1, +7%..+15% at M<=32 across 92 layers.
    (4096, 12288, False): (
        (1, "direct", (256, 2, 1)),
        (8, "splitk", (64, 8, 2, 12)),
        (16, "splitk", (64, 16, 2, 11)),
        (32, "splitk", (64, 32, 2, 9)),
    ),
    # idx (4624, 4096)
    (4624, 4096, False): (
        (1, "direct", (256, 2, 1)),
        (16, "splitk", (64, 16, 2, 11)),
    ),
    # shared_gu (3072, 4096): +14%..+19% across 88 layers.
    (3072, 4096, False): (
        (1, "direct", (256, 2, 1)),
        (8, "warp_mma", (16, 2, 1, 0, 1)),
        (16, "splitk", (128, 16, 4, 5)),
    ),
    # shared_dn (4096, 1536): +11%..+24% across 88 layers.
    (4096, 1536, False): (
        (1, "direct", (96, 2, 1)),
        (8, "warp_mma", (4, 2, 1, 1, 1)),
        (16, "warp_mma", (8, 2, 1, 0, 1)),
    ),
    # dense_gu (27648, 4096)
    (27648, 4096, False): (
        (1, "direct", (256, 2, 1)),
        (8, "warp_mma", (16, 2, 1, 0, 1)),
    ),
    # dense_dn (4096, 13824)
    (4096, 13824, False): (
        (1, "direct", (192, 2, 1)),
        (8, "splitk", (64, 8, 2, 12)),
        (16, "splitk", (64, 16, 2, 11)),
        (32, "splitk", (64, 32, 2, 9)),
    ),
}


@functools.lru_cache(maxsize=1)
def _fi_direct_ops():
    try:
        from flashinfer.gemm.kernels.dense_bf16_gemm_direct import DirectTactic, run_direct_dense

        return DirectTactic, run_direct_dense
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def _fi_splitk_ops():
    try:
        from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import (
            SplitKTactic,
            run_splitk_dense,
        )

        return SplitKTactic, run_splitk_dense
    except Exception:
        return None


@functools.lru_cache(maxsize=8)
def _is_sm10x_device(device_index: int) -> bool:
    major, _ = torch.cuda.get_device_capability(device_index)
    return major == 10


def _pick_low_m_choice(m: int, n: int, k: int, out_is_fp32: bool) -> Optional[Tuple[str, tuple]]:
    for bound, backend, tactic in _CHOICES.get((n, k, out_is_fp32), ()):
        if m > bound:
            continue
        if backend == "direct" and (tactic[2] > m or m % tactic[2] != 0 or n % tactic[1] != 0):
            continue
        return backend, tactic
    return None


def _bf16_mm_fallback(
    x: torch.Tensor,
    w_t: torch.Tensor,
    out_dtype: Optional[torch.dtype],
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and w_t is not None
        and w_t.dtype == torch.bfloat16
        and x.ndim == 2
        and w_t.ndim == 2
        and (out_dtype is None or out_dtype == torch.bfloat16)
    ):
        if x.shape[0] == 0:
            return (
                out
                if out is not None
                else torch.empty((0, w_t.shape[1]), dtype=x.dtype, device=x.device)
            )
        return torch.mm(x, w_t, out=out) if out is not None else torch.mm(x, w_t)
    res = cublas_mm(x, w_t, None, out_dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def step5_bf16_mm(
    x: torch.Tensor,
    w_t: torch.Tensor,
    out_dtype: Optional[torch.dtype] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """SM103 low-M BF16 GEMM dispatch (`[M, K] @ [K, N]`) with low-overhead `torch.mm` fallback.

    `w_t` is the transposed view of a contiguous `[N, K]` BF16 weight (as stored in `_Layer`).
    """
    if w_t is None or not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2 or w_t.ndim != 2:
        res = cublas_mm(x, w_t, None, out_dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    m, k = x.shape
    n = w_t.shape[1]
    out_is_fp32 = out_dtype == torch.float32
    if m <= 0 or m > LOW_M_MAX or out is not None or not _is_sm10x_device(x.device.index or 0):
        return _bf16_mm_fallback(x, w_t, out_dtype, out=out)

    choice = _pick_low_m_choice(m, n, k, out_is_fp32)
    if choice is None or not x.is_contiguous():
        return _bf16_mm_fallback(x, w_t, out_dtype)

    w_nk = w_t.t().detach()
    if not w_nk.is_contiguous():
        return _bf16_mm_fallback(x, w_t, out_dtype)

    backend, tactic = choice
    if backend == "warp_mma":
        if low_m_mma_gemm.warp_mma_supported():
            target_dtype = torch.float32 if out_is_fp32 else torch.bfloat16
            return low_m_mma_gemm.low_m_mma_gemm(
                x16=x.detach(), w_bf16=w_nk, out_dtype=target_dtype, tactic_bf16=tactic
            )
    elif backend == "direct":
        ops = _fi_direct_ops()
        if ops is not None:
            direct_tactic, run_direct_dense = ops
            out = torch.empty((m, n), dtype=x.dtype, device=x.device)
            return run_direct_dense(x.detach(), w_nk.t(), out, _ENABLE_PDL, direct_tactic(*tactic))
    elif backend == "splitk":
        ops = _fi_splitk_ops()
        if ops is not None:
            splitk_tactic, run_splitk_dense = ops
            out = torch.empty((m, n), dtype=x.dtype, device=x.device)
            return run_splitk_dense(
                x.detach(), w_nk.t(), None, out, _ENABLE_PDL, splitk_tactic(*tactic)
            )

    return _bf16_mm_fallback(x, w_t, out_dtype)


# --------------------------------------------------------------------------------------
# 2. Vectorized 3D GPU trtllm-gen NVFP4 MoE Weight Repacker
# --------------------------------------------------------------------------------------

_EPILOGUE_TILE_M = 128
_SCALE_GROUP = 16


def block_scale_uninterleave(swizzled: torch.Tensor) -> torch.Tensor:
    """Exact inverse of `torch.ops.trtllm.block_scale_interleave` for `[E, M, K_sf]` uint8."""
    e, m, k_sf = swizzled.shape
    assert m % 128 == 0 and k_sf % 4 == 0, (m, k_sf)
    u8 = swizzled.contiguous().view(torch.uint8)
    return torch.ops.trtllm.block_scale_interleave_reverse(u8).reshape(e, m, k_sf).contiguous()


def repack_cutlass_to_trtllm_gen_nvfp4(
    fc1_w: torch.Tensor,
    fc1_s_swizzled: torch.Tensor,
    fc2_w: torch.Tensor,
    fc2_s_swizzled: torch.Tensor,
    p_cache: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack CUTLASS-format NVFP4 MoE weights `[E, ...]` into `trtllm-gen` layout on GPU.

    Bit-exact match with `pack_trtllm_gen_nvfp4_{fc1,fc2}_{weight,scale}` while running
    vectorized across all `E` experts (~2.7 ms/layer -> ~0.23 s across all 85 layers).
    """
    fc1_s_lin = block_scale_uninterleave(fc1_s_swizzled)
    fc2_s_lin = block_scale_uninterleave(fc2_s_swizzled)

    p_w1 = trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        fc1_w[0], p_cache, _EPILOGUE_TILE_M, num_elts_per_sf=None, is_gated_act_gemm=True
    )
    p_s1 = trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        fc1_s_lin[0],
        p_cache,
        _EPILOGUE_TILE_M,
        num_elts_per_sf=_SCALE_GROUP,
        is_gated_act_gemm=True,
    )
    p_w2 = trtllmgen_maybe_get_cached_w2_permute_indices(
        fc2_w[0], p_cache, _EPILOGUE_TILE_M, num_elts_per_sf=None
    )
    p_s2 = trtllmgen_maybe_get_cached_w2_permute_indices(
        fc2_s_lin[0], p_cache, _EPILOGUE_TILE_M, num_elts_per_sf=_SCALE_GROUP
    )

    tg_w1 = torch.index_select(fc1_w, 1, p_w1).contiguous()
    tg_s1_shuf = torch.index_select(fc1_s_lin, 1, p_s1).contiguous()
    tg_s1 = (
        torch.ops.trtllm.block_scale_interleave(tg_s1_shuf)
        .reshape(tg_s1_shuf.shape)
        .view(torch.float8_e4m3fn)
    )
    tg_w2 = torch.index_select(fc2_w, 1, p_w2).contiguous()
    tg_s2_shuf = torch.index_select(fc2_s_lin, 1, p_s2).contiguous()
    tg_s2 = (
        torch.ops.trtllm.block_scale_interleave(tg_s2_shuf)
        .reshape(tg_s2_shuf.shape)
        .view(torch.float8_e4m3fn)
    )
    return tg_w1, tg_s1, tg_w2, tg_s2
