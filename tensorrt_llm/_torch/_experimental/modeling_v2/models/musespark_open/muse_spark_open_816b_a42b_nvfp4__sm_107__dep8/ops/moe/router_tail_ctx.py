# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The context router's tail in one launch (the ctx lever ``router_tail_ctx``): split-K sum x metap scale, Torch-order
top-8 routing, BF16 scales.

What a context step runs after the large router GEMM today (a T 8,192 step):

1. the image ``_splitk_reduce_kernel`` (``splitk_reduce_triton``; 4 splits -> tile [4, 8, 32], 4 warps), 15.5 us;
2. ``logits * metap`` (dep8 ``router_bf16x3_large``), 3 us;
3. the image ``_full_routing_kernel`` in its Torch-order mode (the gen lever ``route_fused`` sets ``all_batches`` +
   ``torch_order`` on the ctx worker too), ``num_warps`` 1 at >= 512 rows, 39.5 us;
4. the MoE scheduler's cast of the FP32 weights to the expert runner's BF16, 2 us.

This kernel is one program per row, at the routing's ``num_warps`` (1 at >= 512 rows, so every [256] / [8] tensor of
the routing body has the served layout and its sum trees).
- It loads the row's 4 split partials as four [256] vectors and sums them as ``(p0 + p2) + (p1 + p3)``. Of the 15
  association patterns of 4 leaves, that is the one bit-equal to (1).
- It multiplies by the scale (one rounding, as (2)) and stores the logits.
- It runs gen ``router_tail``'s Torch-order PICK body verbatim: 8 exact max-picks are the descending sort's first 8 keys
  (keys are unique), with the Torch order rebuilt from them. That body is bitwise-proven at gen.
- It stores the ids, and the weights rounded to BF16 (RNE, as ``.to(torch.bfloat16)``).

Its domain is the served split == 4 (rows >= 1,921 on GB300; ``bf16x3_router_gemm``'s split formula). Elsewhere the
lever keeps the served chain. Measured (GB300): 18 / 18 cells bitwise (logits, ids, BF16 weights;
1,921..8,192 rows, ties and signed zeros), deterministic; T 8,192: 51.6 -> 14.0 us.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .router_tail import _of8, _pick_key

EXPERTS = 256
TOP_K = 8
#: The split count the kernel sums (its domain).
SPLITS = 4


@triton.jit
def _router_tail_ctx_kernel(
    partials, logits, bias, selected, weights, scale, size, eps, EXPERTS: tl.constexpr
):
    row = tl.program_id(0)
    expert = tl.arange(0, EXPERTS)
    b = tl.load(bias + expert)
    base = partials + row * EXPERTS + expert
    p0 = tl.load(base)
    p1 = tl.load(base + size)
    p2 = tl.load(base + 2 * size)
    p3 = tl.load(base + 3 * size)
    lg = ((p0 + p2) + (p1 + p3)) * scale  # the served _splitk_reduce_kernel's sum, then the scale
    tl.store(logits + row * EXPERTS + expert, lg)
    # gen router_tail's TORCH_ORDER + PICK body, verbatim from here
    scores = tl.sigmoid(lg)
    ranked = scores + b
    ranked = tl.where(ranked == 0.0, 0.0, ranked)
    bits = ranked.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
    keys = (ordered.to(tl.uint64) << 32) | (255 - expert).to(tl.uint64)
    keys, e0, h0 = _pick_key(keys)
    keys, e1, h1 = _pick_key(keys)
    keys, e2, h2 = _pick_key(keys)
    keys, e3, h3 = _pick_key(keys)
    keys, e4, h4 = _pick_key(keys)
    keys, e5, h5 = _pick_key(keys)
    keys, e6, h6 = _pick_key(keys)
    keys, e7, h7 = _pick_key(keys)
    slots = tl.arange(0, 8)
    ids8 = _of8(slots, e0, e1, e2, e3, e4, e5, e6, e7)
    high8 = _of8(slots, h0, h1, h2, h3, h4, h5, h6, h7)
    order8 = tl.sort(ids8 + tl.where(high8 > h7, 0, 256), descending=False) % 256
    selected_ids = tl.gather(order8, slots, axis=0)
    picked = tl.gather(scores, selected_ids, axis=0)
    normalized = tl.div_rn(picked, tl.sum(picked, axis=0) + eps)
    tl.store(selected + row * 8 + slots, selected_ids)
    tl.store(weights + row * 8 + slots, normalized.to(tl.bfloat16))


class RouterTailCtx(OpWrapper):
    """``(ids [T, 8] int32, weights [T, 8] bf16, logits [T, 256] fp32)`` from the router GEMM's FP32 split-K partials
    ``[4, T, 256]``: the served ctx chain's reduce x scale, Torch-order top-8 of ``sigmoid(logits) + bias`` and BF16
    cast, bit for bit. Only for 4 splits (raises otherwise; the lever routes other calls to the served chain).

    Fusion boundary: the router GEMM writing the partials is before; the dispatch reading ids and weights after.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"{rows} rows{' with exact top-8 ties and signed zeros' if ties else ''} ({note})",
            spec=dict(rows=rows, ties=ties),
        )
        for rows, note in (
            (1921, "the domain's first row count"),
            (2048, "the band's first lab cell"),
            (3072, "lab cell"),
            (4096, "lab cell"),
            (6144, "lab cell"),
            (7311, "the nsys window's mean rank tokens"),
            (8192, "the full step"),
        )
        for ties in (False, True)
    )

    note = """
    Bitwise the served ctx chain (splitk_reduce_triton, * scale, _full_routing_kernel TORCH_ORDER at its num_warps, the
    BF16 cast); the reference of its test is that chain itself.
    """

    def __call__(
        self, partials: torch.Tensor, scale: float, bias: torch.Tensor, eps: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if partials.dim() != 3 or partials.shape[0] != SPLITS or partials.shape[2] != EXPERTS:
            raise ValueError(
                f"router_tail_ctx takes [{SPLITS}, T, {EXPERTS}] partials, got {tuple(partials.shape)}"
            )
        rows = partials.shape[1]
        logits = partials.new_empty(rows, EXPERTS)
        ids = torch.empty(rows, TOP_K, dtype=torch.int32, device=partials.device)
        weights = torch.empty(rows, TOP_K, dtype=torch.bfloat16, device=partials.device)
        _router_tail_ctx_kernel[(rows,)](
            partials,
            logits,
            bias,
            ids,
            weights,
            scale,
            rows * EXPERTS,
            eps,
            EXPERTS=EXPERTS,
            num_warps=1 if rows >= 512 else 4,
        )
        return ids, weights, logits

    def reference(self, partials, scale, bias, eps):
        """The served chain: splitk_reduce_triton, * scale, the image Torch-order routing, the BF16 cast."""
        from tensorrt_llm._torch.cute_dsl_kernels.blackwell.bf16x3_router_gemm import (
            splitk_reduce_triton,
        )
        from tensorrt_llm._torch.models import modeling_musespark_open as builtin

        rows = partials.shape[1]
        red = partials.new_empty(rows, EXPERTS)
        splitk_reduce_triton(partials, red)
        logits = red * scale
        ids = torch.empty(rows, TOP_K, dtype=torch.int32, device=partials.device)
        w = torch.empty(rows, TOP_K, dtype=torch.float32, device=partials.device)
        builtin._full_routing_kernel[(rows,)](
            logits,
            bias,
            ids,
            w,
            eps,
            EXPERTS=EXPERTS,
            TORCH_ORDER=rows > 128,
            num_warps=1 if rows >= 512 else 4,
        )
        return ids, w.to(torch.bfloat16), logits

    def is_valid(self, partials, scale, bias, eps) -> None:
        if (
            partials.dtype != torch.float32
            or partials.dim() != 3
            or tuple(partials.shape[::2]) != (SPLITS, EXPERTS)
        ):
            raise ValueError(f"router_tail_ctx takes FP32 [{SPLITS}, T, {EXPERTS}] partials")
        if bias.dtype != torch.float32 or tuple(bias.shape) != (EXPERTS,):
            raise ValueError(f"router_tail_ctx takes the FP32 [{EXPERTS}] correction bias")


router_tail_ctx = RouterTailCtx()
