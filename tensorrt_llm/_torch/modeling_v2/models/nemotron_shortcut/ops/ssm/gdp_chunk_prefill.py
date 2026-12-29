# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GDP prefill recurrence, in chunked (WY) form for steps longer than one chunk.

A target can call this op in place of `gdp_recurrent` only after accuracy runs of its own: the
chunked form rounds differently (see `GdpChunkPrefill.note`).
"""

from __future__ import annotations

import math

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.ssm.gdp_chunk import chunk_prefill
from ..spans import one_device, plain_bits, spans_apart
from .gdp import gdp_recurrent

#: A step of at most this many substep rows, 21 tokens of 3 Householder updates, runs
#: `gdp_recurrent`, bit for bit: one chunk holds all its rows, and the chunked form would spend
#: eight launches on that chunk. Decode and MTP verification run `gdp_decode` and never reach
#: this op.
RECURRENT_ROWS = 64

#: Past `RECURRENT_ROWS` rows every log gate is at least this: the clamp of the family's
#: configurations (`gdp_g_clamp_value` 20), and the range on which the test measures the band.
MIN_LOG_GATE = -20.0
#: Past `RECURRENT_ROWS` rows every initial state entry and every value is at most this in
#: magnitude, so the BF16 intermediates of the chunked form stay far inside BF16 and FP32.
MAX_MAGNITUDE = 2.0**64

#: The GDP geometry of the checkpoint: three Householder updates per token, 128-wide keys and
#: 64-wide values. A rank holds 5 heads under 8-way tensor parallelism, 10 under 4-way tensor
#: parallelism and all 40 under attention data parallelism.
_CHECKPOINT = dict(m=3, dk=128, dv=64)
#: The heads of a rank: all 40 of the checkpoint under attention data parallelism.
MAX_HEADS = 40
#: The substep rows of a step: `max_num_tokens` 8192 tokens of 3 Householder updates, four times.
MAX_ROWS = 98304
#: The sequences of a step, far above the deployment's `max_batch_size`.
MAX_SEQUENCES = 1024


class GdpChunkPrefill(OpWrapper):
    """`gdp_recurrent` for the packed substeps of a prefill step, in chunks of 64 rows once the
    step has more than `RECURRENT_ROWS` rows.

    The arguments and the result are those of `gdp_recurrent`: `q`, `k` `[1, rows, heads, dk]`
    and `v` `[1, rows, heads, dv]` in BF16, FP32 log gates `g` and gate weights `beta`
    `[1, rows, heads]`, the sequences' row bounds `cu_seqlens` and a contiguous FP32 `state`
    `[slots, heads, dv, dk]`. Row `slots[n]` of `state` holds sequence `n`'s initial state and
    receives its final state; `slots` is int64.

    Past `RECURRENT_ROWS` rows every log gate lies in [`MIN_LOG_GATE`, 0]. The chunked form
    clamps the decay between two substeps of a chunk at 1 and takes it from differences of FP32
    cumulative sums, which lose a small gate next to a very large one. Every gate weight `beta`
    lies in [0, 1], as the model's sigmoid gives it, and `scale` is finite and positive. For
    repeated keys the inverse triangular factor of the chunked form grows like powers of
    `1 - beta`, which can overflow within a chunk for weights outside [0, 2]. Past
    `RECURRENT_ROWS` rows the queries and keys are also finite. The chunked form multiplies all
    the keys of a chunk in dense products. A key that is not finite then makes the outputs of
    the earlier rows of its chunk NaN, which the recurrence computes finite.

    The chunked form also rounds each chunk's starting state, the WY factors and the new
    values to BF16, and sums their products in FP32, so past `RECURRENT_ROWS` rows the initial
    states of the sequences and the values are at most `MAX_MAGNITUDE`. With unit keys, gate
    weights in [0, 1] and decays of at most 1, a state grows by at most the norm of one value
    row per substep row: below 2**85 after 98304 rows, and every product below 2**92. The
    output kernel scales the terms of an output from earlier chunks and from its own chunk
    apart before it adds them, so past `RECURRENT_ROWS` rows `scale` is also at most 1: two
    terms that cancel then stay below 2**92 each.

    `is_valid` admits the deployment domain: 1 to `MAX_HEADS` heads of the checkpoint's 128-wide
    keys and 64-wide values, and at most `MAX_ROWS` rows of at most `MAX_SEQUENCES` sequences.
    A launch then holds at most 40960 sequence heads, 8 blocks of value columns and 2560
    chunks. Every 32-bit offset of the kernels stays below 2**29: the rows, the 64-column
    triangular factors and the recurrent kernel's state heads.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS = (
        Cell(
            why="a three-token prompt runs the recurrence, bitwise equal to gdp_recurrent",
            spec=dict(lengths=(3,), heads=5, resumed=(False,), **_CHECKPOINT),
        ),
        Cell(
            why="21 tokens, 63 rows: the longest resumed step that runs the recurrence",
            spec=dict(lengths=(21,), heads=10, resumed=(True,), **_CHECKPOINT),
        ),
        Cell(
            why="two prompts past the boundary together, each within one partial chunk",
            spec=dict(lengths=(10, 12), heads=5, resumed=(False, True), **_CHECKPOINT),
        ),
        Cell(
            why="64 tokens fill three chunks, which start at substeps 0, 1 and 2 of a token",
            spec=dict(lengths=(64,), heads=5, resumed=(False,), **_CHECKPOINT),
        ),
        Cell(
            why="195 tokens: ten chunks, all three substep phases and a partial last chunk",
            spec=dict(lengths=(195,), heads=10, resumed=(True,), gates="fp32", **_CHECKPOINT),
        ),
        Cell(
            why="prompts of 1, 3, 63, 64, 65 and 195 tokens resume permuted slots",
            spec=dict(
                lengths=(1, 3, 63, 64, 65, 195),
                heads=10,
                resumed=(True, False, True, False, True, True),
                permuted=True,
                **_CHECKPOINT,
            ),
        ),
        Cell(
            why="258 sequences, one of them empty: the chunk tables sum the chunks of more than "
            "256 earlier sequences in two blocks of 256 lanes",
            spec=dict(
                lengths=(1, 0) + (1,) * 256,
                heads=5,
                resumed=(False, True) * 129,
                permuted=True,
                **_CHECKPOINT,
            ),
        ),
        Cell(
            why="one 2048-token prompt on a rank of 8-way tensor parallelism",
            spec=dict(lengths=(2048,), heads=5, resumed=(False,), large=True, **_CHECKPOINT),
        ),
        Cell(
            why="8192 resumed tokens with all 40 heads of attention data parallelism",
            spec=dict(lengths=(8192,), heads=40, resumed=(True,), large=True, **_CHECKPOINT),
        ),
        Cell(
            why="64 prompts of 128 tokens, half of them resumed, in permuted slots",
            spec=dict(
                lengths=(128,) * 64,
                heads=10,
                resumed=(True, False) * 32,
                permuted=True,
                large=True,
                **_CHECKPOINT,
            ),
        ),
        Cell(
            why="a resumed state entry of 128.25 that a unit key's projection cancels: the chunked "
            "form projects its BF16 copy, 128, and keeps 0.25 for the next chunk's query",
            spec=dict(lengths=(22,), heads=5, resumed=(True,), kind="cancelling", **_CHECKPOINT),
        ),
    )

    note = """
    Up to `RECURRENT_ROWS` rows the op is `gdp_recurrent`. Past them it computes the same
    recurrence in the WY form of FLA's chunked gated delta rule, which is not bitwise equal: it
    stores the normalized q and k, the inverse triangular factor, the WY factors w and u, each
    chunk's starting state h and the chunk's new values in BF16, and multiplies BF16 copies of
    the state on Tensor Cores. Every sum accumulates in FP32, and the running state of each
    sequence stays FP32 in registers. This is the numerical contract of the in-tree FLA chunk
    kernels: BF16 WY products. Its error is not bounded by the output: a resumed state that a
    key's projection cancels keeps up to 2**-8 of its magnitude in each chunk, so the error
    grows with the chunks. The test measures its band on model-like cells, and derives the bound
    of such a cancellation for a cell of its own. Deployment accuracy is gated by the
    model-level accuracy tests.

    Each sequence's outputs and final state depend on its own rows only. Which kernel runs
    depends on the rows of the whole step, so a request's result can change with the requests
    batched with it. A caller that must give batch-invariant results, as under
    FORCE_DETERMINISTIC=1, calls `gdp_recurrent` instead.

    The op allocates on the current stream and reads nothing back to the host: the chunk tables
    are built on the device with one row per possible chunk. Every kernel has a fixed launch
    configuration, so a call writes the same bits as every other call on the same inputs, the
    first call of a process included. The first call with a new head count compiles the
    kernels, which synchronizes, so the engine's warmup has to include a prefill
    step of more than `RECURRENT_ROWS` rows. The shared L2-norm kernel compiles once more when
    rows * heads changes between a multiple of 16 and not.
    """

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        state: torch.Tensor,
        slots: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        if q.shape[1] <= RECURRENT_ROWS:
            return gdp_recurrent(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                scale=scale,
                state=state,
                slots=slots,
                cu_seqlens=cu_seqlens,
            )
        return chunk_prefill(q, k, v, g, beta, scale, state, slots, cu_seqlens)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        state: torch.Tensor,
        slots: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        """The FP32 recurrence, one substep after another."""
        return gdp_recurrent.reference(q, k, v, g, beta, scale, state, slots, cu_seqlens)

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        state: torch.Tensor,
        slots: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> None:
        assert plain_bits(q, k, v, g, beta, state, slots, cu_seqlens), (
            "the kernels read the stored bits: no negated or conjugated view"
        )
        gdp_recurrent.is_valid(q, k, v, g, beta, scale, state, slots, cu_seqlens)
        assert k.dim() == v.dim() == 4, "q, k and v are [1, rows, heads, width] tensors"
        rows, heads, dk = k.shape[1:]
        dv = v.shape[-1]
        sequences = slots.numel()
        assert (dk, dv) == (_CHECKPOINT["dk"], _CHECKPOINT["dv"]) and 1 <= heads <= MAX_HEADS, (
            "the op is certified on 1 to 40 heads of 128-wide keys and 64-wide values"
        )
        assert rows <= MAX_ROWS and sequences <= MAX_SEQUENCES, (
            "a step holds at most 98304 rows of at most 1024 sequences"
        )
        assert v.shape[:3] == k.shape[:3] and g.shape == beta.shape == k.shape[:3], (
            "the chunk kernels read v, g and beta with the rows and heads of k"
        )
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16, (
            "the chunked form multiplies BF16 factors"
        )
        assert g.dtype == beta.dtype == torch.float32, "the chunk kernels read FP32 gates"
        assert g.is_contiguous() and beta.is_contiguous(), "the chunk kernels read packed gates"
        assert state.dim() == 4 and state.shape[1:] == (heads, dv, dk), (
            "the chunk kernels read and write one [heads, dv, dk] state row per slot"
        )
        # The kernels read the slots and the bounds as packed vectors, by sequence index.
        integers = (torch.int32, torch.int64)
        assert (
            cu_seqlens.dim() == 1
            and cu_seqlens.is_contiguous()
            and cu_seqlens.dtype in integers
            and cu_seqlens.numel() >= 2
        ), "the row bounds are one contiguous integer vector of sequences + 1 entries"
        # The recurrent kernel multiplies a slot by the state row size without widening it.
        assert (
            slots.dim() == 1
            and slots.is_contiguous()
            and slots.dtype == torch.int64
            and slots.numel() == cu_seqlens.numel() - 1
        ), "the slots are one contiguous int64 vector with an entry per sequence"
        assert one_device(q, k, v, g, beta, state, slots, cu_seqlens), (
            "the kernels read every tensor on one device"
        )
        # Compared, not subtracted: an int32 difference can wrap around.
        assert (
            int(cu_seqlens[0]) == 0
            and int(cu_seqlens[-1]) == rows
            and bool((cu_seqlens[1:] >= cu_seqlens[:-1]).all())
        ), "the row bounds start at 0, end at the step's rows and do not decrease"
        assert bool(((slots >= 0) & (slots < state.shape[0])).all()), (
            "the chunked form writes every sequence's state row, inside the state"
        )
        assert slots.unique().numel() == slots.numel(), "two sequences would update one state row"
        assert all(spans_apart(state, t) for t in (q, k, v, g, beta, slots, cu_seqlens)), (
            "the state shares no byte with an input"
        )
        assert math.isfinite(scale) and scale > 0, "the scale is finite and positive"
        assert bool(((beta >= 0) & (beta <= 1)).all()), (
            "every gate weight is finite and in [0, 1], as the model's sigmoid gives it"
        )
        if rows > RECURRENT_ROWS:
            assert all(bool(torch.isfinite(t).all()) for t in (q, k)), (
                "the chunked form takes finite queries and keys"
            )
            assert bool(((g >= MIN_LOG_GATE) & (g <= 0)).all()), (
                "the chunked form takes finite log gates of at least -20 and at most 0"
            )
            assert all(bool((t.abs() <= MAX_MAGNITUDE).all()) for t in (state[slots], v)), (
                "the chunked form takes initial states and values of at most 2**64 in magnitude"
            )
            assert scale <= 1, "the chunked form takes a scale of at most 1"


gdp_chunk_prefill = GdpChunkPrefill()
