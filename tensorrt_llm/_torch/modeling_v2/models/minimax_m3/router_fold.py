# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3 MoE router folded through the post-attention RMSNorm and o_proj (family code; the DEP target's
DEP_ROUTER_FOLD, ``minimax_m3_1_flash_nvfp4__sm_107__dep/router_fold.py``, runs it).

The router reads the normalized rows ``x = rstd * g o (o + res)`` with ``o = W_o a`` (a: o_proj's activation, g: the
norm weight, rstd per row), so ``logits = W_r x = rstd * [(W_r o g) W_o a + (W_r o g) res]``. With
``M = (W_r o g) . deq(W_o)`` [E, A] and ``W' = W_r o g`` [E, H], both built once at load in fp64, the logits are
``rstd * [M a + W' res]``: one GEMM of the operand ``[a | res]`` [R, A + H] with the folded weight ``[M | W']``
[E, A + H], which needs neither o nor the norm, so it can run beside o_proj.

The folded weight is stored as ``TERMS`` BF16 terms stacked along N (``[TERMS * E, A + H]``, term t at rows
t E..(t + 1) E, each the BF16 rounding of what the previous terms left over), so a BF16 tensor-core GEMM with fp32
accumulation gives fp32-grade partial products (BF16 x BF16 products are exact in fp32). The GEMM runs over ``SPLITS``
K-chunks into ``[SPLITS, R, TERMS * E]`` partials; the norm sums them (split-major, term-minor) and scales by its rstd.

Numerics: not bitwise the stock router (no BF16 rounding of o, h or x before it); on random operands the folded
logits are about 50x closer to the fp64 router than the stock BF16-split router (rel-L2 ~5e-5 vs ~2e-3). Its gate is
natural AL.
"""

from __future__ import annotations

from typing import Tuple

import torch

#: BF16 terms of the folded weight (24 mantissa bits, as the stock split router weight).
TERMS = 3
#: K-chunks of the fold GEMM (its partial products, reduced by the norm).
SPLITS = 8


def split_terms_stacked(weight: torch.Tensor, terms: int = TERMS) -> torch.Tensor:
    """fp32 ``weight`` [E, K] as ``terms`` BF16 terms stacked along N ([terms * E, K], term t at rows t E..(t+1) E),
    each the BF16 rounding of what the previous terms left over."""
    if weight.dim() != 2 or weight.dtype != torch.float32:
        raise ValueError("the folded weight must be a 2-D fp32 tensor")
    pieces = []
    remainder = weight
    for _ in range(terms):
        piece = remainder.to(torch.bfloat16)
        pieces.append(piece)
        remainder = remainder - piece.float()
    return torch.cat(pieces, dim=0).contiguous()


def swizzled_scale_index(rows: int, cols: int, device=None) -> torch.Tensor:
    """For each (row, 32-element block) of an [rows, cols] MXFP8 tensor, the byte index of its UE8M0 scale in the
    128x4-swizzled layout of ``mxfp8_quantize(x, True)`` ([rows, cols / 32] int64)."""
    blocks = cols // 32
    col_tiles = (blocks + 3) // 4
    r = torch.arange(rows, device=device, dtype=torch.int64).view(-1, 1)
    b = torch.arange(blocks, device=device, dtype=torch.int64).view(1, -1)
    return ((r // 128) * col_tiles + b // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (b % 4)


def mxfp8_weight_fp64(weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """fp64 values of an MXFP8 Linear weight: E4M3 ``weight`` [N, K] times 2^(scale - 127), ``weight_scale`` the
    UE8M0 scales as a [N, K / 32] tensor or the 128x4-swizzled bytes MXFP8 linears keep."""
    n, k = weight.shape
    scales = weight_scale.view(torch.uint8)
    if scales.dim() == 2 and tuple(scales.shape) == (n, k // 32):
        s = scales.long()
    else:
        s = scales.reshape(-1)[swizzled_scale_index(n, k, scales.device)].long()
    w = weight.view(torch.float8_e4m3fn).double().view(n, k // 32, 32)
    return (w * torch.exp2(s.double() - 127.0).unsqueeze(-1)).view(n, k)


@torch.no_grad()
def fold_router_weight(
    router_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    o_weight: torch.Tensor,
    o_weight_scale: torch.Tensor,
    terms: int = TERMS,
) -> torch.Tensor:
    """The folded weight ``[M | W']`` as stacked BF16 terms ([terms * E, A + H]) from the fp32 router weight [E, H],
    the BF16 post-attention norm weight [H] (the multiplier the norm applies) and o_proj's MXFP8 weight [H, A] with its
    scales. Computed in fp64 on the router weight's device."""
    e, h = router_weight.shape
    if norm_weight.shape != (h,) or o_weight.shape[0] != h:
        raise ValueError(
            f"router {tuple(router_weight.shape)}, norm {tuple(norm_weight.shape)} and o_proj "
            f"{tuple(o_weight.shape)} do not chain"
        )
    device = router_weight.device
    wg = router_weight.double() * norm_weight.to(device).double()
    m = wg @ mxfp8_weight_fp64(o_weight.to(device), o_weight_scale.to(device))
    return torch.cat(
        [split_terms_stacked(m.float(), terms), split_terms_stacked(wg.float(), terms)], dim=1
    ).contiguous()


def fold_logits_reference(
    a: torch.Tensor, res: torch.Tensor, folded: torch.Tensor, rstd: torch.Tensor, terms: int = TERMS
) -> torch.Tensor:
    """fp64 reference of the folded logits: rstd * ([a | res] @ sum_t folded_t^T) [rows, E]."""
    e = folded.shape[0] // terms
    w = folded.double().view(terms, e, -1).sum(0)
    return rstd.double().view(-1, 1) * (torch.cat([a.double(), res.double()], dim=1) @ w.t())


def fold_split(width: int, splits: int = SPLITS) -> Tuple[int, int]:
    """(splits, chunk) of a [*, width] fold operand: the K-chunks the fold GEMM runs over."""
    if width % (8 * splits) != 0:
        raise ValueError(
            f"the fold operand width {width} does not split into {splits} chunks of a multiple of 8"
        )
    return splits, width // splits
