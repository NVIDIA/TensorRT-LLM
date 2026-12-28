# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo's router: sigmoid scores, a bias that steers the choice, renormalized top-k weights.

    scores  = sigmoid(logits)                              logits = x @ gate_kernel, fp32
    ids     = top_k(scores + router_bias)
    weights = scores[ids] / sum(scores[ids]) * routed_scaling_factor

The bias chooses the experts and never reaches the weights: the weights are gathered from the
unbiased scores. Every rank that holds the same `x` computes the same ids, which is what lets
each rank run only its own experts on them.

The router has four entries.

* `ergo_router` starts at the logits and is one kernel a step: a program sorts one token's
  biased scores and writes its ids and weights. With a placement, it writes the slot that
  holds each chosen expert and can count the routes of each expert. With a copy table, the rows
  of an expert take its copies in turn.
* `ergo_router_logits` computes the logits, on one of two kernels by the step's row count. A
  few rows are fp32 dot products, one program per token and expert block: a decode step has
  too few rows for a GEMM library call to pay off. A larger step is `gemm/cublas_mm` at an
  fp32 output, an fp32 accumulation of the bf16 operands: at 16384 rows it is within 1.7e-5
  of an fp64 product, relative to a row's largest logit. A plain torch fp32 product is TF32
  on this hardware, about 1e-3 relative, enough to swap two experts whose scores are close.
* `ergo_prefill_router` combines routing and the shared expert's squared ReLU.
* `ergo_verify_logits` uses a CTA cluster for a nine-row TP16 verification block.
  It calls `ergo_router_logits` for all other row counts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm

from ..activation.ergo_relu2 import _relu2_kernel, ergo_relu2
from ..residual.ergo_gated_residual import _start_row

if TYPE_CHECKING:
    from ...kernels.router_projection import RouterProjectionPlan

_ROUTER_WARPS = 4
# The sort key holds `255 - id` in its low 32 bits, so an expert id is at most 255.
_MAX_EXPERTS = 256


@triton.jit
def _top_k_routes(
    logits_ptr,  # [T, EXPERTS] fp32
    bias_ptr,  # [EXPERTS] fp32
    scale,
    EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
):
    """Top-k of `sigmoid(logits) + bias` for this program's row, weighted by the unbiased scores
    renormalized to sum to `scale`: `(lane, ids, weights)`, valid where `lane < TOP_K`. Picks come
    out in descending order; an exact tie goes to the lowest id."""
    tl.static_assert(EXPERTS <= 256)
    row = tl.program_id(0)
    expert = tl.arange(0, EXPERTS)
    logits = tl.load(logits_ptr + row * EXPERTS + expert)
    scores = tl.sigmoid(logits)
    ranked = scores + tl.load(bias_ptr + expert)
    # Both signed zeros must sort as one value before the id breaks the tie.
    ranked = tl.where(ranked == 0.0, 0.0, ranked)
    bits = ranked.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
    keys = (ordered.to(tl.uint64) << 32) | (255 - expert).to(tl.uint64)
    sorted_keys = tl.sort(keys, descending=True)
    ids = 255 - (sorted_keys & 0xFFFFFFFF).to(tl.int32)
    picked = tl.gather(scores, ids, axis=0)
    picked = tl.where(expert < TOP_K, picked, 0.0)
    total = tl.sum(picked, axis=0)
    if total < 1.1754943508222875e-38:
        # Shift the selected log scores so the largest contributes one even after sigmoid underflow.
        selected = tl.gather(logits, ids, axis=0)
        log_scores = tl.minimum(selected, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(selected)))
        log_scores = tl.where(expert < TOP_K, log_scores, float("-inf"))
        picked = tl.exp(log_scores - tl.max(log_scores, axis=0))
        total = tl.sum(picked, axis=0)
    weights = tl.div_rn(picked, total) * scale
    return expert, ids, weights


@triton.jit
def _router_kernel(
    logits_ptr,  # [T, EXPERTS] fp32
    bias_ptr,  # [EXPERTS] fp32
    ids_ptr,  # [T, TOP_K] int32 or native int64
    weights_ptr,  # [T, TOP_K] fp32
    scale,
    EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
):
    """`_top_k_routes` of each row, stored."""
    row = tl.program_id(0)
    expert, ids, weights = _top_k_routes(logits_ptr, bias_ptr, scale, EXPERTS, TOP_K)
    tl.store(ids_ptr + row * TOP_K + expert, ids, expert < TOP_K)
    tl.store(weights_ptr + row * TOP_K + expert, weights, expert < TOP_K)


@triton.jit(do_not_specialize=["dummy"])
def _padded_router_kernel(
    logits_ptr,
    bias_ptr,
    ids_ptr,
    weights_ptr,
    scale,
    slots_ptr,  # [T / ROWS] int64: each request's sampler slot
    dummy,  # the slot of CUDA-graph padding requests
    EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    ROWS: tl.constexpr,
):
    """`_router_kernel` for real requests; a padding request's rows get id -1 and weight 0."""
    row = tl.program_id(0)
    if tl.load(slots_ptr + row // ROWS) == dummy:
        expert = tl.arange(0, EXPERTS)
        tl.store(ids_ptr + row * TOP_K + expert, tl.full([EXPERTS], -1, tl.int32), expert < TOP_K)
        tl.store(
            weights_ptr + row * TOP_K + expert, tl.zeros([EXPERTS], tl.float32), expert < TOP_K
        )
    else:
        _router_kernel(logits_ptr, bias_ptr, ids_ptr, weights_ptr, scale, EXPERTS, TOP_K)


@triton.jit(do_not_specialize=["holder"])
def _placed_router_kernel(
    logits_ptr,
    bias_ptr,
    ids_ptr,
    weights_ptr,
    scale,
    slot_of_ptr,  # [EXPERTS] int32: the slot that holds each expert, or [EXPERTS, 1 + COPIES]
    counts_ptr,  # [EXPERTS] int32: routes per expert, added to with COUNT
    holder,  # with COPIES: the row offset at which the rows take an expert's copies in turn
    EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    COUNT: tl.constexpr,
    COPIES: tl.constexpr,
):
    """`_router_kernel` writing each route's slot in place of its expert id: `slot_of[id]`, or
    with COPIES the slot `(row + holder) % n` of the copy table row `[n, slot 0, ..., slot n - 1]`."""
    row = tl.program_id(0)
    expert, ids, weights = _top_k_routes(logits_ptr, bias_ptr, scale, EXPERTS, TOP_K)
    picks = expert < TOP_K
    if COUNT:
        tl.atomic_add(counts_ptr + ids, tl.full([EXPERTS], 1, tl.int32), mask=picks)
    if COPIES > 0:
        table = slot_of_ptr + ids * (COPIES + 1)
        held = tl.load(table, mask=picks, other=1)
        slots = tl.load(table + 1 + (row + holder) % held, mask=picks, other=0)
    else:
        slots = tl.load(slot_of_ptr + ids, mask=picks, other=0)
    tl.store(ids_ptr + row * TOP_K + expert, slots, picks)
    tl.store(weights_ptr + row * TOP_K + expert, weights, picks)


@triton.jit(do_not_specialize=["holder", "dummy"])
def _placed_padded_router_kernel(
    logits_ptr,
    bias_ptr,
    ids_ptr,
    weights_ptr,
    scale,
    slot_of_ptr,
    counts_ptr,
    holder,
    slots_ptr,
    dummy,
    EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    ROWS: tl.constexpr,
    COUNT: tl.constexpr,
    COPIES: tl.constexpr,
):
    """`_placed_router_kernel` for real requests; a padding request's rows get id -1 and
    weight 0 and are not counted."""
    row = tl.program_id(0)
    if tl.load(slots_ptr + row // ROWS) == dummy:
        expert = tl.arange(0, EXPERTS)
        tl.store(ids_ptr + row * TOP_K + expert, tl.full([EXPERTS], -1, tl.int32), expert < TOP_K)
        tl.store(
            weights_ptr + row * TOP_K + expert, tl.zeros([EXPERTS], tl.float32), expert < TOP_K
        )
    else:
        _placed_router_kernel(
            logits_ptr,
            bias_ptr,
            ids_ptr,
            weights_ptr,
            scale,
            slot_of_ptr,
            counts_ptr,
            holder,
            EXPERTS,
            TOP_K,
            COUNT,
            COPIES,
        )


@triton.jit
def _router_logits_kernel(
    x_ptr,  # [T, HIDDEN] activation dtype
    weight_ptr,  # [EXPERTS, HIDDEN] activation dtype: one expert's router row after another
    out_ptr,  # [T, EXPERTS] fp32
    EXPERTS: tl.constexpr,
    HIDDEN: tl.constexpr,
    ROWS: tl.constexpr,
):
    """`ROWS` experts' logits of one token: fp32 dot products of the token with each router row."""
    token = tl.program_id(0)
    expert = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    offs = tl.arange(0, HIDDEN)
    x = tl.load(x_ptr + token * HIDDEN + offs).to(tl.float32)
    weight = tl.load(
        weight_ptr + expert[:, None] * HIDDEN + offs[None, :], expert[:, None] < EXPERTS, other=0.0
    ).to(tl.float32)
    tl.store(
        out_ptr + token * EXPERTS + expert, tl.sum(weight * x[None, :], axis=1), expert < EXPERTS
    )


class ErgoRouter(OpWrapper):
    """`logits` `[T, E]` fp32, `router_bias` `[E]` fp32 ->
    `(ids [T, top_k], weights [T, top_k] fp32)`.

    The default ID type is int32. A native exchange provides disjoint int64 and FP32 destinations.
    `padding` `(slots, dummy)` gives each of the `T / len(slots)` rows of a request whose slot is
    `dummy` the ids -1 and weights 0, which every expert exchange sends nowhere.
    `placement` `(slot_of, counts)` writes the slot `slot_of[id]` of a route in place of its expert
    id. Unless `counts` is None, it also adds each route of a real row to `counts[id]`. Both
    tables are int32 `[E]`. A copy table `slot_of` (int32 `[E, 1 + copies]`, rows
    `[n, slot 0, ..., slot n - 1]`) sends row `t` to slot `(t + holder) % n` of its expert's
    copies."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the model's router at a prefill step",
            spec=dict(tokens=513, experts=256, top_k=8, scale=2.8284271247461903),
        ),
        Cell(
            why="one decode token",
            spec=dict(tokens=1, experts=256, top_k=8, scale=2.8284271247461903),
        ),
        Cell(
            why="a DEP16 verification step with two padding requests in six",
            spec=dict(tokens=54, experts=256, top_k=8, scale=2.8284271247461903, padding=2),
        ),
        Cell(
            why="the fused DEP16 step: five padding requests in sixteen, into native route slots",
            spec=dict(
                tokens=144, experts=256, top_k=8, scale=2.8284271247461903, padding=5, routes=True
            ),
        ),
        Cell(
            why="placed DEP16 exchange of four requests, one padding: real routes counted",
            spec=dict(
                tokens=36,
                experts=256,
                top_k=8,
                scale=2.8284271247461903,
                padding=1,
                placement=True,
                count=True,
            ),
        ),
        Cell(
            why="placed fused DEP16 step of twelve requests, two padding, into native route slots",
            spec=dict(
                tokens=108,
                experts=256,
                top_k=8,
                scale=2.8284271247461903,
                padding=2,
                routes=True,
                placement=True,
                count=True,
            ),
        ),
        Cell(
            why="placed DEP16 rows gathered from every rank: renamed, not counted",
            spec=dict(tokens=432, experts=256, top_k=8, scale=2.8284271247461903, placement=True),
        ),
        Cell(
            why="placed fused DEP32 step of twelve requests, two padding, into native route slots: "
            "a copy table splits the rows of twelve hot experts over their copies from row offset 5",
            spec=dict(
                tokens=108,
                experts=256,
                top_k=8,
                scale=2.8284271247461903,
                padding=2,
                routes=True,
                placement=True,
                count=True,
                copies=True,
                holder=5,
            ),
        ),
    )

    note = """
    One Triton program a token, fp32. `reference` is the same arithmetic in fp64 with torch's
    top-k, so the two can pick different experts only where two biased scores are within an
    fp32 rounding of each other. A token's ids come out in descending order of its biased
    scores, and two scores that are exactly equal go to the lower id first. At most 256
    experts: the sort key holds an id in eight bits.
    """

    def __call__(
        self,
        logits: torch.Tensor,
        router_bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
        *,
        routes: tuple[torch.Tensor, torch.Tensor] | None = None,
        padding: tuple[torch.Tensor, int] | None = None,
        placement: tuple[torch.Tensor, torch.Tensor | None] | None = None,
        holder: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, experts = logits.shape
        if routes is None:
            ids = torch.empty((tokens, top_k), dtype=torch.int32, device=logits.device)
            weights = torch.empty((tokens, top_k), dtype=torch.float32, device=logits.device)
        else:
            ids, weights = routes
        if placement is not None:
            slot_of, counts = placement
            # Without counts the kernel never reads the second table.
            args = (logits, router_bias, ids, weights, routed_scaling_factor, slot_of)
            args += (slot_of if counts is None else counts, holder)
            copies = slot_of.shape[1] - 1 if slot_of.dim() == 2 else 0
            if padding is None:
                _placed_router_kernel[(tokens,)](
                    *args,
                    EXPERTS=experts,
                    TOP_K=top_k,
                    COUNT=counts is not None,
                    COPIES=copies,
                    num_warps=_ROUTER_WARPS,
                )
            else:
                slots, dummy = padding
                _placed_padded_router_kernel[(tokens,)](
                    *args,
                    slots,
                    dummy,
                    EXPERTS=experts,
                    TOP_K=top_k,
                    ROWS=tokens // slots.shape[0],
                    COUNT=counts is not None,
                    COPIES=copies,
                    num_warps=_ROUTER_WARPS,
                )
            return ids, weights
        if padding is not None:
            slots, dummy = padding
            _padded_router_kernel[(tokens,)](
                logits,
                router_bias,
                ids,
                weights,
                routed_scaling_factor,
                slots,
                dummy,
                EXPERTS=experts,
                TOP_K=top_k,
                ROWS=tokens // slots.shape[0],
                num_warps=_ROUTER_WARPS,
            )
            return ids, weights
        _router_kernel[(tokens,)](
            logits,
            router_bias,
            ids,
            weights,
            routed_scaling_factor,
            EXPERTS=experts,
            TOP_K=top_k,
            num_warps=_ROUTER_WARPS,
        )
        return ids, weights

    def reference(
        self,
        logits: torch.Tensor,
        router_bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
        *,
        routes: tuple[torch.Tensor, torch.Tensor] | None = None,
        padding: tuple[torch.Tensor, int] | None = None,
        placement: tuple[torch.Tensor, torch.Tensor | None] | None = None,
        holder: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The same arithmetic in fp64, plain torch. A stable sort keeps exactly equal scores
        in id order, so a tie goes to the lower id as in the kernel. The placement's `counts`
        stay unchanged: the test checks them against the routes that the kernel wrote."""
        scores = torch.sigmoid(logits.double())
        ranked = torch.argsort(scores + router_bias.double(), dim=-1, descending=True, stable=True)
        ids = ranked[:, :top_k]
        selected = torch.nn.functional.logsigmoid(logits.double().gather(1, ids))
        weights = torch.softmax(selected, dim=-1) * routed_scaling_factor
        if placement is not None:
            table = placement[0].long()
            if table.dim() == 2:
                row = torch.arange(ids.shape[0], device=ids.device)[:, None]
                ids = table[ids, 1 + (row + holder) % table[ids, 0]]
            else:
                ids = table[ids]
        if padding is not None:
            slots, dummy = padding
            pad = (slots == dummy).repeat_interleave(logits.shape[0] // slots.shape[0])
            ids = ids.masked_fill(pad[:, None], -1)
            weights = weights.masked_fill(pad[:, None], 0.0)
        if routes is not None:
            return ids.contiguous(), weights.float()
        return ids.to(torch.int32), weights.float()

    def is_valid(
        self,
        logits: torch.Tensor,
        router_bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
        *,
        routes: tuple[torch.Tensor, torch.Tensor] | None = None,
        padding: tuple[torch.Tensor, int] | None = None,
        placement: tuple[torch.Tensor, torch.Tensor | None] | None = None,
        holder: int = 0,
    ) -> None:
        assert logits.dtype == torch.float32 and logits.dim() == 2, (
            "logits are fp32 [T, E]: bf16 logits lose the differences the top-k decides on"
        )
        assert logits.is_contiguous(), "logits are a contiguous [T, E]"
        assert router_bias.dtype == torch.float32 and router_bias.shape == (logits.shape[1],)
        assert router_bias.is_contiguous(), "the kernel reads the bias as adjacent elements"
        assert 0 < top_k <= logits.shape[1]
        assert logits.shape[1] <= _MAX_EXPERTS, "the kernel sorts at most 256 experts"
        if routes is not None:
            ids, weights = routes
            assert ids.shape == weights.shape == (logits.shape[0], top_k)
            assert ids.dtype == torch.int64 and weights.dtype == torch.float32
            assert ids.device == weights.device == logits.device
            assert ids.is_contiguous() and weights.is_contiguous()
            for dst, src in (
                (ids, weights),
                (ids, logits),
                (weights, logits),
                (ids, router_bias),
                (weights, router_bias),
            ):
                assert (
                    dst.data_ptr() + dst.nbytes <= src.data_ptr()
                    or src.data_ptr() + src.nbytes <= dst.data_ptr()
                )
        if padding is not None:
            slots, dummy = padding
            assert slots.dtype == torch.int64 and slots.ndim == 1 and slots.is_contiguous()
            assert slots.device == logits.device and isinstance(dummy, int)
            assert 0 < slots.shape[0] and logits.shape[0] % slots.shape[0] == 0, (
                "every request contributes the same number of rows"
            )
        if placement is not None:
            slot_of, counts = placement
            tables = (slot_of,) if counts is None else (slot_of, counts)
            for table in tables:
                assert (
                    table.dtype == torch.int32
                    and table.shape[0] == logits.shape[1]
                    and table.is_contiguous()
                    and table.device == logits.device
                ), "placement tables are contiguous int32 [E] on the logits' device"
            assert counts is None or counts.dim() == 1, "the route counts are int32 [E]"
            # A copy table holds each expert's copy count and at least one slot.
            assert slot_of.dim() == 1 or (slot_of.dim() == 2 and slot_of.shape[1] > 1)
            assert 0 <= holder < 2**31
            assert (
                counts is None
                or counts.data_ptr() + counts.nbytes <= slot_of.data_ptr()
                or slot_of.data_ptr() + slot_of.nbytes <= counts.data_ptr()
            ), "the counts would overwrite the slot table"


#: The largest step the dot-product kernel is certified at: its largest cell below. A
#: ModelCore passes it as `dot_rows`.
DOT_ROWS = 15


class ErgoRouterLogits(OpWrapper):
    """`x` `[T, H]` and `weight_rows` `[E, H]` in the activation dtype ->
    `x @ weight_rows.T` accumulated in fp32, `[T, E]` fp32.

    `dot_rows` is the largest step the dot-product kernel takes, fixed by the ModelCore at
    load: a step of more rows runs the GEMM.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        # The dot products: one expert a program for a step of one or two tokens, two a
        # program past that.
        Cell(
            why="one decode token against the model's 256 router rows",
            spec=dict(tokens=1, experts=256, hidden=8192),
        ),
        Cell(
            why="the largest step of dot products",
            spec=dict(tokens=DOT_ROWS, experts=256, hidden=8192),
        ),
        # The GEMM steps: past `dot_rows`.
        Cell(
            why="the smallest step the GEMM takes: one row past the dot products",
            spec=dict(tokens=DOT_ROWS + 1, experts=256, hidden=8192),
        ),
        Cell(
            why="a max_num_tokens prefill chunk: 16384 rows through the GEMM",
            spec=dict(tokens=16384, experts=256, hidden=8192),
        ),
    )

    note = """
    The dot products are for a few rows only: a program is one token and one or two experts,
    so the work grows with `T * E` programs where a GEMM tiles it. `weight_rows` is the router
    weight as stored, `[experts, hidden]` rows; the GEMM reads its `.t()`, the column-major
    view `gemm/cublas_mm` takes. Fused multiply-add is off in the dot products, so each product
    is rounded before it is summed.
    """

    def __call__(self, x: torch.Tensor, weight_rows: torch.Tensor, dot_rows: int) -> torch.Tensor:
        tokens, hidden = x.shape
        if tokens > dot_rows:
            return cublas_mm(x, weight_rows.t(), None, torch.float32)
        experts = weight_rows.shape[0]
        out = torch.empty((tokens, experts), dtype=torch.float32, device=x.device)
        # Experts a program and warps a program, as measured for these shapes on GB300.
        rows, warps = (1, 16) if tokens <= 2 else (2, 4)
        _router_logits_kernel[(tokens, experts // rows)](
            x,
            weight_rows,
            out,
            EXPERTS=experts,
            HIDDEN=hidden,
            ROWS=rows,
            num_warps=warps,
            enable_fp_fusion=False,
        )
        return out

    def reference(self, x: torch.Tensor, weight_rows: torch.Tensor, dot_rows: int) -> torch.Tensor:
        """fp64 products and sums, rounded once to fp32. `dot_rows` does not change the value."""
        with true_fp32_matmul():
            return (x.double() @ weight_rows.double().t()).float()

    def is_valid(self, x: torch.Tensor, weight_rows: torch.Tensor, dot_rows: int) -> None:
        assert x.dim() == 2 and x.is_contiguous(), "x is a contiguous [T, H]"
        assert weight_rows.is_contiguous() and weight_rows.shape[1] == x.shape[1], (
            "weight_rows is the router weight as contiguous [E, H] rows"
        )
        assert weight_rows.dtype == x.dtype, "both operands are in the activation dtype"
        assert weight_rows.shape[0] % 2 == 0, "a program holds two experts once T is over 2"
        assert x.shape[1] & (x.shape[1] - 1) == 0, "the hidden size is a power of two"


ergo_router = ErgoRouter()
ergo_router_logits = ErgoRouterLogits()


class ErgoVerifyLogits(OpWrapper):
    """Project TP16 decode rows onto 256 router scores per token."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="one verification block with PDL", spec=dict(tokens=9, pdl=True)),
        Cell(why="one verification block with stream ordering", spec=dict(tokens=9, pdl=False)),
        Cell(why="dot products one row below a verification block", spec=dict(tokens=8, pdl=True)),
        Cell(why="dot products one row above a verification block", spec=dict(tokens=10, pdl=True)),
        Cell(why="two verification blocks use the GEMM", spec=dict(tokens=18, pdl=True)),
    )
    note = """Eight CTAs split the hidden dimension. Each accumulates BF16 products
    in FP32. The leader adds partials in rank order. The FP64 reference and
    tolerance are shared with the small-batch router dot products."""

    def __call__(
        self, plan: RouterProjectionPlan, x: torch.Tensor, weight_rows: torch.Tensor, dot_rows: int
    ) -> torch.Tensor:
        if x.shape[0] == 9:
            return plan.run(x, weight_rows)
        return ergo_router_logits(x, weight_rows, dot_rows)

    def reference(
        self, plan: RouterProjectionPlan, x: torch.Tensor, weight_rows: torch.Tensor, dot_rows: int
    ) -> torch.Tensor:
        return ergo_router_logits.reference(x, weight_rows, dot_rows)

    def is_valid(
        self, plan: RouterProjectionPlan, x: torch.Tensor, weight_rows: torch.Tensor, dot_rows: int
    ) -> None:
        ergo_router_logits.is_valid(x, weight_rows, dot_rows)
        assert x.shape[0] > 0 and weight_rows.shape == (256, 8192)
        assert x.device == weight_rows.device and x.is_cuda
        assert x.dtype == torch.bfloat16
        if x.shape[0] == 9:
            assert x.data_ptr() % 16 == weight_rows.data_ptr() % 16 == 0


ergo_verify_logits = ErgoVerifyLogits()


@triton.jit
def _prefill_router_kernel(
    logits,
    bias,
    ids,
    weights,
    scale,
    up,
    stride,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    _start_row(USE_PDL)
    if tl.program_id(1) == 0:
        _router_kernel(logits, bias, ids, weights, scale, 256, 8)
    else:
        _relu2_kernel(up, stride, WIDTH, BLOCK)


class ErgoPrefillRouter(OpWrapper):
    """Route BF16 rows and activate the shared projection in place.

    The input has shape [T, 8192]. Router rows have shape [256, 8192].
    The FP32 bias has one entry per expert. The shared rows are [T, W] BF16.
    Return [T, 8] int32 IDs, [T, 8] FP32 weights and the activated shared rows.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="two rows use dot products", spec=dict(tokens=2, pdl=True)),
        Cell(why="three rows use the FP32-output GEMM", spec=dict(tokens=3, pdl=True)),
        Cell(why="a prefill chunk without dependent launch", spec=dict(tokens=513, pdl=False)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        router: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        shared_up: torch.Tensor,
        *,
        enable_pdl: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = ergo_router_logits(x, router, 2)
        tokens, width = shared_up.shape
        ids = torch.empty((tokens, 8), dtype=torch.int32, device=x.device)
        weights = torch.empty_like(ids, dtype=torch.float32)
        _prefill_router_kernel[(tokens, 2)](
            logits,
            bias,
            ids,
            weights,
            scale,
            shared_up,
            shared_up.stride(0),
            WIDTH=width,
            BLOCK=triton.next_power_of_2(width),
            USE_PDL=enable_pdl,
            launch_pdl=enable_pdl,
            num_warps=_ROUTER_WARPS,
        )
        return ids, weights, shared_up

    def is_valid(
        self,
        x: torch.Tensor,
        router: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        shared_up: torch.Tensor,
        *,
        enable_pdl: bool,
    ) -> None:
        ergo_router_logits.is_valid(x, router, 2)
        assert x.ndim == 2 and x.shape[0] > 0 and x.shape[1] == 8192
        assert router.shape == (256, 8192)
        assert bias.is_contiguous() and bias.shape == (256,) and bias.dtype == torch.float32
        ergo_relu2.is_valid(shared_up)
        assert shared_up.shape[0] == x.shape[0] and shared_up.shape[1] > 0
        assert x.dtype == shared_up.dtype == torch.bfloat16
        assert x.device == router.device == bias.device == shared_up.device

    def reference(
        self,
        x: torch.Tensor,
        router: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        shared_up: torch.Tensor,
        *,
        enable_pdl: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = ergo_router_logits.reference(x, router, 2).double()
        ids = torch.argsort(logits.sigmoid() + bias.double(), descending=True, stable=True)[:, :8]
        selected = torch.nn.functional.logsigmoid(logits.gather(1, ids))
        weights = torch.softmax(selected, dim=1) * scale
        return ids.int(), weights.float(), ergo_relu2.reference(shared_up)


ergo_prefill_router = ErgoPrefillRouter()
