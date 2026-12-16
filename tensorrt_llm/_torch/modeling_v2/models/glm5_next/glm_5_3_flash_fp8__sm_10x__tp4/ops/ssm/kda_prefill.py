# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KDA prefill: the gated delta rule over packed raw q / k / v from each sequence's resident state row, the
final state written back to the row.

Copied from kimi_k3_vl's entry (``models/kimi_k3_vl/ops/ssm/kda_prefill.py``), which wraps the same
``trtllm::kda_prefill`` op. This entry adds the op's ``sm_reserve`` argument, and its reference returns the state
pool as the call leaves it (each final state rounded once to the pool dtype) where kimi_k3_vl's writes the pool in
place.

``KdaPrefillPlanned`` runs the same kernels on the same arguments for the layers of one step: ``plan_kda_prefill``
prepares, once per step, what the op otherwise derives on every call (the compiled entry, the route, the chunk
capacity, the workspace, the beta layout), and each layer's call then passes only its operands to the compiled entry,
without the op's argument checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

import tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_custom_ops as _kimi_ops  # registers trtllm::kda_prefill
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: KDA's K = V.
_HEAD_DIM = 128
#: Tokens per BT16 chunk; ``cu_chunks`` counts these.
_CHUNK = 16


class KdaPrefill(OpWrapper):
    """Run the gated delta rule over each sequence from ``state_pool[state_indices[b]]``; return ``o``.

    Per token, with q and k L2-normalized per head (q then scaled), ``beta = sigmoid(beta_logit)`` and the
    per-key decay ``exp(lower_bound * sigmoid(exp(A_log[h]) * (g + dt_bias)))``:
    ``S <- S * decay``, ``S <- S + beta * (v - S k) k^T``, ``o = S q``, with ``S`` the V-first ``[H, V, K]``
    state. The final state of sequence b is written back to its row, rounded to the pool dtype.

    Args:
        q, k, v: contiguous bf16 ``[1, T, H, 128]`` raw (post-conv, unnormalized) inputs.
        g: contiguous bf16 ``[1, T, H, 128]`` raw forget-gate logits (before ``dt_bias``).
        beta: bf16 ``[1, T, H]`` beta logits; any token stride with a unit head stride.
        state_pool: bf16 or fp32 ``[slots, H, 128, 128]`` V-first pool, updated in place; the slot stride is free
            (16-byte multiple), rows dense.
        state_indices: int32 ``[B]`` unique slots, one per sequence; a fresh sequence's row must be zeroed first.
        cu_seqlens: int64 ``[B + 1]`` packed token offsets (``query_start_loc_long``).
        A_log: contiguous fp32 ``[H]``; dt_bias: contiguous fp32 ``[H * 128]``.
        scale: q scale (``128 ** -0.5``); lower_bound: the gate bound (finite, negative).
        mode: ``"auto"``, ``"bt16"``, ``"engine"``, ``"decomp"`` or ``"small-bh"`` (the kernel route).
        max_seqlen: zero, or a bound on every sequence length.
        seq_order: optional int32 ``[B]`` stable descending-length order of the sequences.
        cu_chunks: optional int32 ``[B + 1]`` prefix sums of ``ceil(length / 16)`` in request order; given
            together with ``seq_order`` or not at all.
        sm_reserve: SMs kept out of the Small-BH persistent grid.

    Returns:
        A new contiguous bf16 ``[1, T, H, 128]`` output.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    # GLM-5.3-Flash's KDA at TP4 (16 of 64 heads). The op's own edges; the prefill steps the shipped target runs
    # (auto route, scheduler-planned metadata) are in this entry's test.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="auto route without planned metadata: on-device schedule, ragged lengths, empty sequence",
            spec=dict(
                heads=16,
                seq_lens=(100, 0, 37, 300),
                slots=(7, 2, 10, 4),
                fresh=(True, False, True, False),
                state_dtype=torch.float32,
                mode="auto",
                planned=False,
                pool=12,
            ),
        ),
        Cell(
            why="engine route with planned metadata on a bf16 pool: chunk edges 15 / 16 / 17 / 63 / 65",
            spec=dict(
                heads=16,
                seq_lens=(15, 16, 17, 63, 65),
                slots=(0, 3, 5, 8, 11),
                fresh=(True, False, True, False, True),
                state_dtype=torch.bfloat16,
                mode="engine",
                planned=True,
                pool=12,
            ),
        ),
    )
    note = """
    Q/K normalization (x / max(|x|, 1e-12)), gate and beta activation are fused;
    the convolution and the output norm are not. The kernel evaluates 16-token
    chunks with bf16 tensor-core operands and fp32 accumulation, the state held in
    fp32 across the call and rounded to the pool dtype once at the end.

    The caller zeroes fresh rows (reset_recurrent_state_rows) before the call:
    every selected row is read as the initial state. Only selected rows are
    written; other slots and slot padding are untouched. Each slot appears once.

    Routes: auto and bt16 pick the engine or the chunk decomposition by
    occupancy (decomposition iff 2 * B * H fits the SMs); engine and decomp force
    one. small-bh is opt-in only and needs a bf16 pool; with one it diverges on
    long sequences mixing near-unit and strong decay. max_seqlen and sm_reserve
    feed the Small-BH route only (and the argument checks). seq_order and
    cu_chunks, when given, replace the schedule the kernel otherwise builds on
    the device; they must be refreshed when the lengths change. None of the
    scheduling arguments change the recurrence.

    The first call per (pool dtype, bound, route) compiles; warm it outside
    CUDA-graph capture. Inputs must not alias the pool (the op checks).
    """

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state_pool: torch.Tensor,
        state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        lower_bound: float,
        mode: str,
        max_seqlen: int,
        seq_order: torch.Tensor | None,
        cu_chunks: torch.Tensor | None,
        sm_reserve: int,
    ) -> torch.Tensor:
        return torch.ops.trtllm.kda_prefill(
            q,
            k,
            v,
            g,
            beta,
            state_pool,
            state_indices,
            cu_seqlens,
            A_log,
            dt_bias,
            scale,
            lower_bound,
            mode,
            max_seqlen,
            seq_order,
            cu_chunks,
            sm_reserve,
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state_pool: torch.Tensor,
        state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        lower_bound: float,
        mode: str,
        max_seqlen: int,
        seq_order: torch.Tensor | None,
        cu_chunks: torch.Tensor | None,
        sm_reserve: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(o, state_pool as the call leaves it)``; mutates nothing.

        The token-by-token recurrence in fp32 (elementwise products and sums, no matmul), each final state
        rounded once to the pool dtype and ``o`` once to bf16. ``mode``, ``max_seqlen``, ``seq_order``,
        ``cu_chunks`` and ``sm_reserve`` schedule the kernel and are ignored.
        """
        heads = q.shape[2]
        qf = torch.nn.functional.normalize(q[0].float(), dim=-1, eps=1e-12) * scale
        kf = torch.nn.functional.normalize(k[0].float(), dim=-1, eps=1e-12)
        vf = v[0].float()
        rate = A_log.float().exp().reshape(heads, 1)
        gate = lower_bound * torch.sigmoid(
            rate * (g[0].float() + dt_bias.float().reshape(heads, -1))
        )
        decay = gate.exp()  # [T, H, K]
        bf = beta[0].float().sigmoid()  # [T, H]
        out = torch.zeros_like(vf)
        pool = state_pool.clone()
        bounds = cu_seqlens.tolist()
        for seq, slot in enumerate(state_indices.tolist()):
            state = state_pool[slot].float()  # [H, V, K]
            for token in range(bounds[seq], bounds[seq + 1]):
                state = state * decay[token].unsqueeze(-2)
                key = kf[token].unsqueeze(-2)  # [H, 1, K]
                err = vf[token] - (state * key).sum(-1)  # [H, V]
                state = state + (bf[token].unsqueeze(-1) * err).unsqueeze(-1) * key
                out[token] = (state * qf[token].unsqueeze(-2)).sum(-1)
            pool[slot] = state.to(pool.dtype)
        return out.unsqueeze(0).to(v.dtype), pool

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state_pool: torch.Tensor,
        state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        lower_bound: float,
        mode: str,
        max_seqlen: int,
        seq_order: torch.Tensor | None,
        cu_chunks: torch.Tensor | None,
        sm_reserve: int,
    ) -> None:
        # The op checks dtypes, shapes, strides, alignment and aliasing; it never reads the metadata values on the
        # host, and these are the ones it takes and gets wrong.
        bounds = cu_seqlens.tolist()
        lengths = [hi - lo for lo, hi in zip(bounds, bounds[1:])]
        assert bounds[0] == 0 and bounds[-1] == q.shape[1] and min(lengths) >= 0, (
            "cu_seqlens must monotonically partition the packed tokens"
        )
        slots = state_indices.tolist()
        assert len(slots) == len(set(slots)), (
            "state_indices must name one unique slot per sequence: two sequences on a slot race"
        )
        assert all(0 <= slot < state_pool.shape[0] for slot in slots), "state slot out of range"
        assert max_seqlen == 0 or max(lengths) <= max_seqlen, (
            "max_seqlen is below a sequence length"
        )
        if seq_order is not None and cu_chunks is not None:
            assert seq_order.tolist() == sorted(
                range(len(lengths)), key=lambda i: (-lengths[i], i)
            ), "seq_order must be the stable descending sequence-length order"
            chunks = [0]
            for length in lengths:
                chunks.append(chunks[-1] + (length + _CHUNK - 1) // _CHUNK)
            assert cu_chunks.tolist() == chunks, "cu_chunks must prefix-sum ceil(length / 16)"


kda_prefill = KdaPrefill()


@dataclass(frozen=True)
class KdaPrefillPlan:
    """One step's ``kda_prefill`` launch, for every KDA layer of the step (``plan_kda_prefill``).

    The compiled entry, chunk capacity, workspace and beta layout are those ``trtllm::kda_prefill`` derives for the
    step's context rows with the auto route and planned metadata; ``workspace`` serves the layers one after another
    (each layer's kernels finish on the stream before the next layer's start).
    """

    #: The compiled BT16 entry the op's auto route calls (``kda_chunked_bt16.compile``).
    compiled: Callable[..., None]
    #: The chunk decomposition (``2 * B * H`` fits the SMs); the persistent engine otherwise.
    decomp: bool
    tokens: int
    heads: int
    cu_seqlens: torch.Tensor
    seq_order: torch.Tensor
    state_indices: torch.Tensor
    cu_chunks: torch.Tensor
    #: The op's chunk capacity, ``planned_total_chunks``.
    capacity: int
    #: The decomposition's workspace, or None (the engine needs none).
    workspace: torch.Tensor | None
    scale: float
    lower_bound: float
    stream: int
    #: The compact beta the engine route reads (each call copies its beta into it), or None when calls pass
    #: their head-contiguous beta views as they are.
    compact_beta: torch.Tensor | None


def plan_kda_prefill(
    *,
    tokens: int,
    heads: int,
    state_dtype: torch.dtype,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    seq_order: torch.Tensor,
    cu_chunks: torch.Tensor,
    scale: float,
    lower_bound: float,
    beta_row_stride: int,
) -> KdaPrefillPlan:
    """The launch ``kda_prefill(..., mode="auto", seq_order, cu_chunks, sm_reserve=0)`` makes for ``tokens``
    packed rows of ``state_indices.numel()`` sequences: the compiled entry, the route by occupancy, the chunk
    capacity and the workspace it sizes, and whether its beta (bf16, unit head stride, ``beta_row_stride`` elements
    per row) is read as a view or copied compact. Host values only; allocates the workspace."""
    device = cu_seqlens.device
    n = state_indices.numel()
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    compiled = _kimi_ops._compile_prefill(device, state_dtype, lower_bound, "auto")
    decomp = 2 * n * heads <= sm_count
    # The op's chunk capacity: every non-empty sequence's partial chunk plus the whole chunks of the rest.
    nonempty = min(tokens, n)
    capacity = nonempty + (tokens - nonempty) // _CHUNK
    size = compiled.workspace_size_from_total_chunks(n, heads, capacity, device)
    workspace = torch.empty(size, dtype=torch.uint8, device=device) if size else None
    strided = decomp and beta_row_stride >= heads and beta_row_stride * 2 % 16 == 0
    compact = (
        None if strided else torch.empty((1, tokens, heads), dtype=torch.bfloat16, device=device)
    )
    return KdaPrefillPlan(
        compiled=compiled,
        decomp=decomp,
        tokens=tokens,
        heads=heads,
        cu_seqlens=cu_seqlens,
        seq_order=seq_order,
        state_indices=state_indices,
        cu_chunks=cu_chunks,
        capacity=capacity,
        workspace=workspace,
        scale=scale,
        lower_bound=lower_bound,
        stream=torch.cuda.current_stream(device).cuda_stream,
        compact_beta=compact,
    )


class KdaPrefillPlanned(OpWrapper):
    """``kda_prefill`` of one KDA layer's context rows on the step's plan: the auto route's kernels and arguments
    (``trtllm::kda_prefill`` with the planned ``seq_order`` / ``cu_chunks``), the output written to ``out``.

    Args:
        plan: the step's ``plan_kda_prefill``.
        q, k, v, g: contiguous bf16 ``[1, T, H, 128]`` (``T = plan.tokens``), as ``kda_prefill``'s.
        beta: bf16 ``[1, T, H]`` beta logits with a unit head stride and the plan's row stride.
        state_pool: the layer's ``[slots, H, 128, 128]`` V-first pool (``plan``'s state dtype), updated in place.
        A_log: contiguous fp32 ``[H]``; dt_bias: contiguous fp32 ``[H, 128]``.
        out: contiguous bf16 ``[1, T, H, 128]``, written.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    # Both routes of the auto rule on GLM-5.3-Flash's KDA at TP4 (16 heads): the decomposition up to four
    # sequences, the engine above.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decomposition route: three sequences, one fresh, ragged lengths",
            spec=dict(
                heads=16,
                seq_lens=(700, 37, 1300),
                slots=(4, 0, 6),
                fresh=(False, True, False),
                pool=8,
            ),
        ),
        Cell(
            why="engine route: seven sequences (2 * 7 * 16 heads exceed the SMs), compact beta copy",
            spec=dict(
                heads=16,
                seq_lens=(300, 17, 64, 1, 900, 33, 128),
                slots=(9, 2, 5, 0, 7, 11, 3),
                fresh=(True, False, False, True, False, False, True),
                pool=12,
            ),
        ),
    )
    note = """
    The kernels, their arguments and so their results are kda_prefill's for the
    same operands (mode "auto", the planned seq_order and cu_chunks, no
    sm_reserve): bit for bit, including the state rows. The plan holds the step's
    metadata, so it is valid for the step it was made for; the operands of every
    call must match its row count, head count and beta layout. The decomposition
    workspace is shared by the calls of a plan, which the stream orders.

    The op checks nothing; plan_kda_prefill makes the route and layout decisions
    trtllm::kda_prefill makes.
    """

    def __call__(
        self,
        plan: KdaPrefillPlan,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state_pool: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        if plan.compact_beta is not None:
            beta = plan.compact_beta.copy_(beta)
        elif beta.data_ptr() % 16:
            beta = beta.clone(memory_format=torch.contiguous_format)
        plan.compiled(
            q,
            k,
            v,
            g,
            A_log,
            dt_bias,
            beta,
            plan.cu_seqlens,
            state_pool,
            out,
            state_pool,
            plan.workspace,
            plan.stream,
            scale=plan.scale,
            seq_order=plan.seq_order,
            planned_cu_chunks=plan.cu_chunks,
            planned_total_chunks=plan.capacity,
            generate_planned_metadata=False,
            state_indices=plan.state_indices,
        )

    def reference(
        self,
        plan: KdaPrefillPlan,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state_pool: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(o, state_pool as the call leaves it)``; mutates nothing. ``KdaPrefill.reference`` on the plan's
        offsets and slots (``out`` is ignored)."""
        return kda_prefill.reference(
            q,
            k,
            v,
            g,
            beta,
            state_pool,
            plan.state_indices,
            plan.cu_seqlens,
            A_log,
            dt_bias.reshape(-1),
            plan.scale,
            plan.lower_bound,
            "auto",
            0,
            plan.seq_order,
            plan.cu_chunks,
            0,
        )

    def is_valid(
        self,
        plan: KdaPrefillPlan,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state_pool: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        # The compiled entry reads the shapes the plan was made for: a call of another row or head count runs
        # with the plan's chunk capacity and workspace.
        assert q.shape == (1, plan.tokens, plan.heads, _HEAD_DIM), (
            f"q {tuple(q.shape)} does not match the plan's {plan.tokens} rows of {plan.heads} heads"
        )
        assert out.shape == q.shape and out.is_contiguous(), "out must be contiguous like q"
        assert dt_bias.shape == (plan.heads, _HEAD_DIM) and dt_bias.is_contiguous(), (
            "dt_bias must be the contiguous [H, 128] view the compiled entry reads"
        )


kda_prefill_planned = KdaPrefillPlanned()
