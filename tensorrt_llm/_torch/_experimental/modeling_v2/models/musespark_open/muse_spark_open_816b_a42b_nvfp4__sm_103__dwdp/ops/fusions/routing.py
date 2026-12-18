# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE routing of a DWDP context instance: sigmoid, bias for selection, top 8, renormalize, one launch per call.

The built-in ``MuseSparkOpenRoutingMethod.apply`` runs this on its fused kernels only under
``MUSESPARK_OPEN_FULL_ROUTING_ALL_BATCHES`` (above 128 rows), with ``..._TORCH_ORDER`` (the installed
``torch.topk(sorted=False)`` accumulation order above 128 rows) and ``MUSESPARK_OPEN_CTX_FUSIONS`` (that order
without the two 256-wide sorts). This op owns that composition, so the DWDP target needs no switch:

* 1..128 rows: ``_full_routing_kernel`` (sorted selection, lowest expert ID on exact ties);
* above 128 rows: ``_top8_routing_kernel`` (the torch accumulation order by eight max-extractions).

Numerics: bitwise. The kernels are the built-in ones (``modeling_musespark_open``), verbatim.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Rows above which the torch accumulation order applies (the built-in fused path's bound).
SMALL_ROWS = 128
EXPERTS = 256
TOP_K = 8


@triton.jit
def _full_routing_kernel(
    logits,
    bias,
    selected,
    weights,
    eps,
    EXPERTS: tl.constexpr,
    TORCH_ORDER: tl.constexpr = False,
):
    # The (255 - expert) tie-break key below underflows past 256 experts; the
    # call site pins EXPERTS to 256, and this keeps the invariant explicit if
    # the kernel is ever generalized.
    tl.static_assert(EXPERTS <= 256)
    row = tl.program_id(0)
    expert = tl.arange(0, EXPERTS)
    scores = tl.sigmoid(tl.load(logits + row * EXPERTS + expert))
    ranked = scores + tl.load(bias + expert)
    # Treat signed zeros as equal before adding the expert-ID tie breaker.
    ranked = tl.where(ranked == 0.0, 0.0, ranked)
    bits = ranked.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
    keys = (ordered.to(tl.uint64) << 32) | (255 - expert).to(tl.uint64)
    sorted_keys = tl.sort(keys, descending=True)
    ids = 255 - (sorted_keys & 0xFFFFFFFF).to(tl.int32)
    if TORCH_ORDER:
        # The installed CUDA topk(sorted=False) gathers values above the kth
        # threshold in expert-ID order, then fills threshold ties in ID order.
        # Preserve that accumulation order for the experimental large-T path.
        ranked_picked = tl.gather(ranked, ids, axis=0)
        threshold = tl.sum(tl.where(expert == 7, ranked_picked, 0.0), axis=0)
        gather_order = tl.where(
            expert < 8, ids + tl.where(ranked_picked > threshold, 0, 256), 512 + ids
        )
        ids = tl.sort(gather_order, descending=False) % 256
    if TORCH_ORDER:
        slots = tl.arange(0, 8)
        selected_ids = tl.gather(ids, slots, axis=0)
        picked = tl.gather(scores, selected_ids, axis=0)
        normalized = tl.div_rn(picked, tl.sum(picked, axis=0) + eps)
        tl.store(selected + row * 8 + slots, selected_ids)
        tl.store(weights + row * 8 + slots, normalized)
    else:
        picked = tl.gather(scores, ids, axis=0)
        picked = tl.where(expert < 8, picked, 0.0)
        normalized = tl.div_rn(picked, tl.sum(picked, axis=0) + eps)
        tl.store(selected + row * 8 + expert, ids, expert < 8)
        tl.store(weights + row * 8 + expert, normalized, expert < 8)


@triton.jit
def _top8_routing_kernel(
    logits,
    bias,
    selected,
    weights,
    eps,
    EXPERTS: tl.constexpr,
):
    """``_full_routing_kernel`` with TORCH_ORDER, without the two sorts.

    The keys are unique (expert-ID tie-break), so the 8 successive maxima are exactly the first 8 entries of the
    descending sort. Of the second (ascending) sort only the first 8 entries are read; they are the 8 values
    ``id + 256 * (ranked <= threshold)`` of those slots in ascending order (every other slot sorts at 512 + id), placed
    here by rank. Entries 8..255 of ``ids`` are never read. From ``slots`` on the statements are the original's.
    """
    tl.static_assert(EXPERTS == 256)
    row = tl.program_id(0)
    expert = tl.arange(0, EXPERTS)
    scores = tl.sigmoid(tl.load(logits + row * EXPERTS + expert))
    ranked = scores + tl.load(bias + expert)
    ranked = tl.where(ranked == 0.0, 0.0, ranked)
    bits = ranked.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
    keys = (ordered.to(tl.uint64) << 32) | (255 - expert).to(tl.uint64)
    m0 = tl.max(keys, axis=0)
    keys = tl.where(keys == m0, tl.zeros_like(keys), keys)
    m1 = tl.max(keys, axis=0)
    keys = tl.where(keys == m1, tl.zeros_like(keys), keys)
    m2 = tl.max(keys, axis=0)
    keys = tl.where(keys == m2, tl.zeros_like(keys), keys)
    m3 = tl.max(keys, axis=0)
    keys = tl.where(keys == m3, tl.zeros_like(keys), keys)
    m4 = tl.max(keys, axis=0)
    keys = tl.where(keys == m4, tl.zeros_like(keys), keys)
    m5 = tl.max(keys, axis=0)
    keys = tl.where(keys == m5, tl.zeros_like(keys), keys)
    m6 = tl.max(keys, axis=0)
    keys = tl.where(keys == m6, tl.zeros_like(keys), keys)
    m7 = tl.max(keys, axis=0)
    # threshold = ranked of the 8th key (decoded exactly from its upper word)
    o7 = (m7 >> 32).to(tl.uint32)
    t7 = tl.where((o7 >> 31) != 0, o7 ^ 0x80000000, ~o7).to(tl.uint32)
    threshold = t7.to(tl.float32, bitcast=True)
    v0 = _top8_order_value(m0, threshold)
    v1 = _top8_order_value(m1, threshold)
    v2 = _top8_order_value(m2, threshold)
    v3 = _top8_order_value(m3, threshold)
    v4 = _top8_order_value(m4, threshold)
    v5 = _top8_order_value(m5, threshold)
    v6 = _top8_order_value(m6, threshold)
    v7 = _top8_order_value(m7, threshold)
    ids = tl.zeros([EXPERTS], dtype=tl.int32)
    ids = tl.where(expert == _top8_rank(v0, v0, v1, v2, v3, v4, v5, v6, v7), v0 % 256, ids)
    ids = tl.where(expert == _top8_rank(v1, v0, v1, v2, v3, v4, v5, v6, v7), v1 % 256, ids)
    ids = tl.where(expert == _top8_rank(v2, v0, v1, v2, v3, v4, v5, v6, v7), v2 % 256, ids)
    ids = tl.where(expert == _top8_rank(v3, v0, v1, v2, v3, v4, v5, v6, v7), v3 % 256, ids)
    ids = tl.where(expert == _top8_rank(v4, v0, v1, v2, v3, v4, v5, v6, v7), v4 % 256, ids)
    ids = tl.where(expert == _top8_rank(v5, v0, v1, v2, v3, v4, v5, v6, v7), v5 % 256, ids)
    ids = tl.where(expert == _top8_rank(v6, v0, v1, v2, v3, v4, v5, v6, v7), v6 % 256, ids)
    ids = tl.where(expert == _top8_rank(v7, v0, v1, v2, v3, v4, v5, v6, v7), v7 % 256, ids)
    slots = tl.arange(0, 8)
    selected_ids = tl.gather(ids, slots, axis=0)
    picked = tl.gather(scores, selected_ids, axis=0)
    normalized = tl.div_rn(picked, tl.sum(picked, axis=0) + eps)
    tl.store(selected + row * 8 + slots, selected_ids)
    tl.store(weights + row * 8 + slots, normalized)


@triton.jit
def _top8_order_value(m, threshold):
    """``id + 256 * (ranked <= threshold)`` of one extracted key (the original's second-sort value for slots < 8)."""
    o = (m >> 32).to(tl.uint32)
    b = tl.where((o >> 31) != 0, o ^ 0x80000000, ~o).to(tl.uint32)
    ranked = b.to(tl.float32, bitcast=True)
    ident = 255 - (m & 0xFFFFFFFF).to(tl.int32)
    return ident + tl.where(ranked > threshold, 0, 256)


@triton.jit
def _top8_rank(v, v0, v1, v2, v3, v4, v5, v6, v7):
    """Ascending position of ``v`` among the eight distinct values."""
    return (
        (v0 < v).to(tl.int32)
        + (v1 < v).to(tl.int32)
        + (v2 < v).to(tl.int32)
        + (v3 < v).to(tl.int32)
        + (v4 < v).to(tl.int32)
        + (v5 < v).to(tl.int32)
        + (v6 < v).to(tl.int32)
        + (v7 < v).to(tl.int32)
    )


class DwdpRoute(OpWrapper):
    """``(selected [rows, 8] int32, weights [rows, 8] fp32)`` for FP32 ``[rows, 256]`` logits and a FP32 ``[256]``
    bias."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="one row", spec=dict(rows=1)),
        Cell(why="the last row count of the sorted band (128)", spec=dict(rows=128)),
        Cell(why="the first row count of the torch-order band (129)", spec=dict(rows=129)),
        Cell(why="the 16K DWDP context pass", spec=dict(rows=16384)),
    )
    note = """
    Bitwise the built-in routing under the three switches. Called by the DWDP target's ``dwdp_routing``
    fast path (``dwdp_routing.DwdpRoutingMethod.apply``) on every MoE layer.
    """

    def __call__(self, logits: torch.Tensor, bias: torch.Tensor, eps: float):
        rows = logits.shape[0]
        selected = torch.empty((rows, TOP_K), device=logits.device, dtype=torch.int32)
        weights = torch.empty_like(selected, dtype=torch.float32)
        num_warps = 1 if rows >= 512 else 4
        if rows > SMALL_ROWS:
            _top8_routing_kernel[(rows,)](
                logits, bias, selected, weights, eps, EXPERTS=EXPERTS, num_warps=num_warps
            )
        else:
            _full_routing_kernel[(rows,)](
                logits,
                bias,
                selected,
                weights,
                eps,
                EXPERTS=EXPERTS,
                TORCH_ORDER=False,
                num_warps=num_warps,
            )
        return selected, weights

    def reference(self, logits: torch.Tensor, bias: torch.Tensor, eps: float):
        """Sorted selection (lowest ID on ties) at 1..128 rows; the torch order above (selection by the same keys)."""
        scores = torch.sigmoid(logits)
        ranked = scores + bias
        keys = (
            ranked.double() * 1024
            - torch.arange(EXPERTS, device=logits.device, dtype=torch.float64) * 1e-9
        )
        ids = torch.topk(keys, TOP_K, dim=-1).indices
        if logits.shape[0] > SMALL_ROWS:
            ids = torch.sort(ids, dim=-1).values
        picked = scores.gather(1, ids)
        return ids.int(), picked / (picked.sum(-1, keepdim=True) + eps)

    def is_valid(self, logits: torch.Tensor, bias: torch.Tensor, eps: float) -> None:
        if not (
            logits.is_cuda
            and logits.dtype == torch.float32
            and logits.ndim == 2
            and logits.is_contiguous()
            and logits.shape[0] > 0
            and logits.shape[1] == EXPERTS
            and bias.is_cuda
            and bias.dtype == torch.float32
            and bias.shape == (EXPERTS,)
            and bias.is_contiguous()
        ):
            raise ValueError(
                "dwdp_route: FP32 contiguous [rows, 256] logits and a FP32 [256] bias on the GPU"
            )


dwdp_route = DwdpRoute()
