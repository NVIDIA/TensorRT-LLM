# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Muse Spark's top-8 routing at 1..128 rows in one PDL launch, with BF16 routing scales.

The routing is: sigmoid scores; the expert bias added for selection only; the 8 largest biased
scores, exact ties to the lowest expert id; the 8 unbiased scores renormalized by their sum plus
``eps``. The built-in model runs it at up to 128 rows as ``_full_routing_kernel`` -- a full
256-key sort per row -- and the MoE scheduler then casts the FP32 weights to the expert runner's
BF16 routing scales in a second kernel. This kernel is one warp per row: scores, biased ranks and
the 64-bit ``(rank, 255 - id)`` keys are the built-in expressions; the top 8 keys are taken by 8
exact max-reductions, which is the built-in's descending sort truncated to 8 (the keys are
unique, so ties in rank resolve to the lowest id exactly as there); the 8 scores are gathered by
id as there. The built-in normalizes with ``tl.sum`` over a ``[256]`` tensor whose layout puts
slots ``2t, 2t+1`` in thread ``t``: Triton adds each thread's pair, then butterflies lanes and
warps where every other term is exactly ``+0.0``, i.e. ``((p0+p1)+(p4+p5)) + ((p2+p3)+(p6+p7))``.
That tree is built here from size-2 sums, then ``+ eps`` and ``div_rn``. The quotient is stored
as BF16 (the store's implicit cast rounds to nearest even, as the scheduler's ``.to(bfloat16)``
does). The bias, a constant parameter, is loaded before ``griddepcontrol.wait``.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

EXPERTS = 256
TOP_K = 8
#: The band: the built-in model's fused routing kernel serves up to 128 rows; above it the
#: built-in torch routing runs (``torch.topk(sorted=False)``), whose k order follows the columns.
MAX_ROWS = 128


@triton.jit
def _pick(keys):
    # The largest remaining key (keys are unique: the low word is 255 - expert), its expert id,
    # and the keys with it removed.
    top = tl.max(keys, axis=0)
    return tl.where(keys == top, tl.zeros_like(keys), keys), 255 - (top & 0xFFFFFFFF).to(tl.int32)


@triton.jit
def _fast_route_kernel(
    logits, bias, selected, weights, eps, EXPERTS: tl.constexpr, USE_PDL: tl.constexpr
):
    tl.static_assert(EXPERTS == 256)
    row = tl.program_id(0)
    expert = tl.arange(0, EXPERTS)
    b = tl.load(bias + expert)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    scores = tl.sigmoid(tl.load(logits + row * EXPERTS + expert))
    ranked = scores + b
    ranked = tl.where(ranked == 0.0, 0.0, ranked)
    bits = ranked.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
    keys = (ordered.to(tl.uint64) << 32) | (255 - expert).to(tl.uint64)
    keys, e0 = _pick(keys)
    keys, e1 = _pick(keys)
    keys, e2 = _pick(keys)
    keys, e3 = _pick(keys)
    keys, e4 = _pick(keys)
    keys, e5 = _pick(keys)
    keys, e6 = _pick(keys)
    keys, e7 = _pick(keys)
    slot = tl.arange(0, 8)
    ids = tl.where(
        slot < 4,
        tl.where(slot < 2, tl.where(slot == 0, e0, e1), tl.where(slot == 2, e2, e3)),
        tl.where(slot < 6, tl.where(slot == 4, e4, e5), tl.where(slot == 6, e6, e7)),
    )
    picked = tl.gather(scores, ids, axis=0)
    # [p0+p1, p2+p3, p4+p5, p6+p7] -> [[s0, s1], [s2, s3]] -> [s0+s2, s1+s3] -> their sum.
    pairs = tl.sum(tl.reshape(picked, (4, 2)), axis=1)
    halves = tl.sum(tl.reshape(pairs, (2, 2)), axis=0)
    denominator = tl.sum(halves, axis=0) + eps
    tl.store(selected + row * 8 + slot, ids)
    tl.store(weights + row * 8 + slot, tl.div_rn(picked, denominator))


class FastRoute(OpWrapper):
    """Top-8 of ``sigmoid(logits) + bias`` (ties to the lowest id) for 1..128 rows of FP32
    ``logits [T, 256]``; returns ``(ids [T, 8] int32, weights [T, 8] bf16)``, the weights the
    unbiased scores of the picked experts divided by their sum plus ``eps``, in pick order.

    Fusion boundary: the router producing the logits is before; the dispatch consuming ids and
    weights is after.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="one row (a rank holding one request)", spec=dict(rows=1)),
        Cell(why="a decode step of 32 requests (the workload)", spec=dict(rows=32)),
        Cell(why="the band's top, 128 rows (a prefill CUDA-graph bucket)", spec=dict(rows=128)),
        Cell(
            why="exact ties in biased score at the top-8 boundary, and signed zeros",
            spec=dict(rows=32, ties=True),
        ),
    )

    note = """
    Bitwise the built-in path at 1..128 rows: ids and weights equal ``_full_routing_kernel``'s
    (TORCH_ORDER off) followed by the scheduler's cast of its FP32 weights to BF16, ties
    included; the test compares them bit for bit. The kernel stores the routing scales as BF16
    directly (the cast the scheduler would run is its store).

    Above 128 rows the target keeps the built-in torch routing: the same expert set per row,
    k order and FP32 renormalization order following the column order (a batch variance of the
    built-in's own between its two bands, at most a few FP32 ulps of a weight before the BF16
    rounding).

    PDL: the bias is loaded before ``griddepcontrol.wait`` (a constant parameter); no early
    trigger (dependents launch at completion).
    """

    def __call__(
        self, logits: torch.Tensor, bias: torch.Tensor, eps: float, pdl: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rows = logits.shape[0]
        selected = torch.empty((rows, TOP_K), device=logits.device, dtype=torch.int32)
        weights = torch.empty((rows, TOP_K), device=logits.device, dtype=torch.bfloat16)
        if rows == 0:
            return selected, weights
        _fast_route_kernel[(rows,)](
            logits,
            bias,
            selected,
            weights,
            eps,
            EXPERTS=EXPERTS,
            USE_PDL=pdl,
            num_warps=1,
            launch_pdl=pdl,
        )
        return selected, weights

    def reference(
        self, logits: torch.Tensor, bias: torch.Tensor, eps: float, pdl: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Plain torch: the biased top-8 by (rank descending, id ascending), the pick-order
        weights summed in the kernel's tree ``((p0+p1)+(p4+p5))+((p2+p3)+(p6+p7))`` in FP32,
        ``+ eps``, divided (IEEE), rounded to BF16 once. ``pdl`` is ignored."""
        scores = torch.sigmoid(logits.float())
        ranked = scores + bias.float()
        ranked = torch.where(ranked == 0.0, torch.zeros_like(ranked), ranked)
        # Stable descending sort over ids in ascending order: exact ties keep the lowest id first.
        order = torch.sort(ranked, dim=1, descending=True, stable=True).indices
        top = order[:, :TOP_K]
        picked = scores.gather(1, top)
        p = picked
        denominator = ((p[:, 0] + p[:, 1]) + (p[:, 4] + p[:, 5])) + (
            (p[:, 2] + p[:, 3]) + (p[:, 6] + p[:, 7])
        )
        weights = picked / (denominator + eps)[:, None]
        return top.to(torch.int32), weights.to(torch.bfloat16)

    def is_valid(self, logits: torch.Tensor, bias: torch.Tensor, eps: float, pdl: bool) -> None:
        """Above 128 rows the built-in routing (with its own k order) is the band; the kernel reads
        dense FP32 ``[T, 256]`` logits and a dense FP32 ``[256]`` bias."""
        if logits.shape[0] > MAX_ROWS:
            raise ValueError(f"fast_route is the band of 1..{MAX_ROWS} rows, got {logits.shape[0]}")
        if logits.dtype != torch.float32 or logits.ndim != 2 or logits.shape[1] != EXPERTS:
            raise ValueError(f"fast_route takes FP32 [T, {EXPERTS}] logits")
        if bias.dtype != torch.float32 or tuple(bias.shape) != (EXPERTS,):
            raise ValueError(f"fast_route takes an FP32 [{EXPERTS}] expert bias")
        if not (logits.is_contiguous() and bias.is_contiguous()):
            raise ValueError("fast_route reads dense logits and bias")


fast_route = FastRoute()
