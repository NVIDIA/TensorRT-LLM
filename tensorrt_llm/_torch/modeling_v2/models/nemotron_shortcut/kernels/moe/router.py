# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Router logits, expert selection, and ATen-ordered selected weights in two launches.

``fused_router`` reproduces ``routing_weights(x @ router, bias, topk, scale)``.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

from ..rubin_tcgen05 import is_sm107

MAX_TOPK = 32
#: Rows up to which the logits come from ``_router_partials`` instead of cuBLAS.
MAX_GEMV_ROWS = 128
# Diagnostic A/B threshold (defaults to 128 rows on SM107; override to profile 212-SM GEMV router vs cuBLAS).
_SM107_MAX_GEMV_ROWS = int(os.environ.get("TLLM_SHORTCUT_SM107_ROUTER_MAX_GEMV_ROWS", "128"))
_BLOCK_E = 16
_BLOCK_K = 128
_ENABLE_PDL = get_env_enable_pdl()


@triton.jit
def _router_partials(
    x,
    w,
    part,
    rows,
    hidden,
    x_stride,
    w_stride,
    k_per_split,
    E: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    expert = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
    split = tl.program_id(1)
    row = tl.arange(0, BLOCK_T)
    acc = tl.zeros((BLOCK_T, BLOCK_E), tl.float32)
    k0 = split * k_per_split
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    for k in range(0, k_per_split, BLOCK_K):
        col = k0 + k + tl.arange(0, BLOCK_K)
        in_k = col < hidden
        xv = tl.load(
            x + row[:, None] * x_stride + col[None, :],
            mask=(row[:, None] < rows) & in_k[None, :],
            other=0.0,
        )
        wv = tl.load(w + expert[:, None] * w_stride + col[None, :], mask=in_k[None, :], other=0.0)
        acc = tl.dot(xv, tl.trans(wv), acc)
    out = part + (split * rows + row[:, None]).to(tl.int64) * E + expert[None, :]
    tl.store(out, acc, mask=row[:, None] < rows)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _select_experts(
    part,
    bias,
    weights,
    ids,
    split_stride,
    E: tl.constexpr,
    SPLITS: tl.constexpr,
    TOPK: tl.constexpr,
    HALF: tl.constexpr,
    LEVELS: tl.constexpr,
    SCALE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    expert = tl.arange(0, E)
    b_val = tl.load(bias + expert)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
        tl.extra.cuda.gdc_launch_dependents()
    logit = tl.load(part + row * E + expert)
    for split in tl.static_range(1, SPLITS):
        logit += tl.load(part + split * split_stride + row * E + expert)
    corrected = logit + b_val
    # ATen's TopKTypeConfig<float>::convert: flip all bits of negative values and the sign bit
    # of positive values; NaN becomes the largest key. Keys compare unsigned.
    bits = corrected.to(tl.uint32, bitcast=True)
    negative = (bits >> 31) != 0
    flip = tl.where(
        negative, tl.full((E,), 0xFFFFFFFF, tl.uint32), tl.full((E,), 0x80000000, tl.uint32)
    )
    key = tl.where(corrected == corrected, bits ^ flip, tl.full((E,), 0xFFFFFFFF, tl.uint32))
    kth = tl.max(
        tl.where(expert == TOPK - 1, tl.sort(key, descending=True), tl.zeros((E,), tl.uint32)),
        axis=0,
    )
    above = key > kth
    tie = key == kth
    n_above = tl.sum(above.to(tl.int32), axis=0)
    slot = tl.where(
        above,
        tl.cumsum(above.to(tl.int32), axis=0) - 1,
        n_above + tl.cumsum(tie.to(tl.int32), axis=0) - 1,
    )
    chosen = above | (tie & (slot < TOPK))
    # torch.sigmoid on FP32: 1 / (1 + expf(-x)) with an IEEE division.
    score = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-logit))
    out = row * TOPK + slot
    tl.store(ids + out, expert.to(tl.int32), mask=chosen)
    if TOPK == 1:
        tl.store(weights + out, score * SCALE, mask=chosen)
    else:
        # Write raw scores in output slot order, then reduce with ATen's HALF butterfly order so
        # normalized weights match routing_weights bitwise for identical logits.
        tl.store(weights + out, score, mask=chosen)
        tl.debug_barrier()
        lane = tl.arange(0, 2 * HALF)
        live = lane < TOPK
        s = tl.load(weights + row * TOPK + lane, mask=live, other=0.0)
        total = s
        for level in tl.static_range(LEVELS):
            total += tl.gather(total, lane ^ (HALF >> level), axis=0)
        w_out = tl.math.div_rn(s, tl.max(total, axis=0) + 1e-20) * SCALE
        tl.store(weights + row * TOPK + lane, w_out, mask=live)


def _splits(hidden: int) -> int:
    return max(1, min(8, hidden // 512))


def _sm107_router_config(rows: int, hidden: int, experts: int) -> tuple[int, int, int]:
    """Return 212-SM tuned ``(splits, block_e, num_stages)`` for SM107 ``_router_partials``."""
    if 16 < rows <= 64:
        block_e = 32 if experts % 32 == 0 else _BLOCK_E
        return max(1, min(8, hidden // 512)), block_e, 4
    if rows <= 16:
        block_e = _BLOCK_E if experts % _BLOCK_E == 0 else (32 if experts % 32 == 0 else _BLOCK_E)
        e_blocks = max(1, experts // block_e)
        max_splits = max(1, 212 // e_blocks)
        return max(1, min(max_splits, hidden // 256)), block_e, 4
    block_e = 32 if experts % 32 == 0 else _BLOCK_E
    return max(1, min(12, hidden // 512)), block_e, 3


def router_partials(
    x: torch.Tensor, w: torch.Tensor, *, enable_pdl: bool = _ENABLE_PDL
) -> torch.Tensor:
    """Compute ``[SPLITS, rows, E]`` FP32 partial logits of ``x @ w.T``.

    Note: on SM107, the standalone projection split count varies with ``rows``; ModelCore
    deterministic execution uses its fixed batch-invariant router projection instead.
    """
    rows, hidden = x.shape
    experts = w.shape[0]
    if is_sm107(x.device):
        splits, block_e, num_stages = _sm107_router_config(rows, hidden, experts)
    else:
        splits = _splits(hidden)
        block_e = 32 if experts % 32 == 0 else _BLOCK_E
        num_stages = 4
    part = torch.empty((splits, rows, experts), dtype=torch.float32, device=x.device)
    k_per_split = triton.cdiv(triton.cdiv(hidden, splits), _BLOCK_K) * _BLOCK_K
    block_t = max(16, triton.next_power_of_2(rows))
    _router_partials[(experts // block_e, splits)](
        x,
        w,
        part,
        rows,
        hidden,
        x.stride(0),
        w.stride(0),
        k_per_split,
        E=experts,
        BLOCK_T=block_t,
        BLOCK_E=block_e,
        BLOCK_K=_BLOCK_K,
        USE_PDL=enable_pdl,
        num_warps=4,
        num_stages=num_stages,
        launch_pdl=enable_pdl,
    )
    return part


def select_experts(
    part: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    scale: float,
    *,
    enable_pdl: bool = _ENABLE_PDL,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-k experts and ATen-ordered normalized weights from ``[splits, rows, E]`` logits."""
    splits, rows, experts = part.shape
    weights = torch.empty((rows, topk), dtype=torch.float32, device=part.device)
    ids = torch.empty((rows, topk), dtype=torch.int32, device=part.device)
    half = 1 << (topk.bit_length() - 1)
    _select_experts[(rows,)](
        part,
        bias,
        weights,
        ids,
        rows * experts,
        E=experts,
        SPLITS=splits,
        TOPK=topk,
        HALF=half,
        LEVELS=half.bit_length(),
        SCALE=float(scale),
        USE_PDL=enable_pdl,
        num_warps=8 if experts >= 256 else 4,
        launch_pdl=enable_pdl,
    )
    return weights, ids


def supports_fused_router(
    x: torch.Tensor, router: torch.Tensor, bias: torch.Tensor, topk: int
) -> bool:
    """Return True when ``fused_router_launch`` supports these inputs."""
    if not (
        x.ndim == 2
        and router.ndim == 2
        and bias.ndim == 1
        and x.is_cuda
        and router.device == x.device
        and bias.device == x.device
    ):
        return False
    w = router.t()
    rows, hidden = x.shape
    experts = w.shape[0]
    return bool(
        x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and w.shape[1] == hidden
        and bias.dtype == torch.float32
        and bias.is_contiguous()
        and bias.numel() == experts
        and experts >= _BLOCK_E
        and (experts & (experts - 1)) == 0
        and 1 <= topk <= min(MAX_TOPK, experts)
        and rows > 0
    )


def fused_router_launch(
    x: torch.Tensor,
    router: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    scale: float,
    *,
    enable_pdl: bool = _ENABLE_PDL,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(weights, ids)`` for ``routing_weights(x @ router, bias, topk, scale)``."""
    x_c = x.contiguous()
    max_gemv = _SM107_MAX_GEMV_ROWS if is_sm107(x_c.device) else MAX_GEMV_ROWS
    if x_c.shape[0] <= max_gemv:
        part = router_partials(x_c, router.t(), enable_pdl=enable_pdl)
    else:
        part = cublas_mm(x_c, router, out_dtype=torch.float32).unsqueeze(0)
    return select_experts(part, bias, topk, scale, enable_pdl=enable_pdl)


def fused_router(
    x: torch.Tensor,
    router: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    scale: float,
    *,
    enable_pdl: bool = _ENABLE_PDL,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``(weights, ids)`` when ``supports_fused_router`` holds, else ``None``."""
    if not supports_fused_router(x, router, bias, topk):
        return None
    return fused_router_launch(x, router, bias, topk, scale, enable_pdl=enable_pdl)
