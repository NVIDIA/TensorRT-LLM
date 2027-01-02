# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic causal top-k selection on Hopper, with the rows put in order by one kernel.

This is `index_topk_rows` for SM90: the same arguments and the same int32 result, bit for bit.
`index_topk_rows` runs the deterministic GVR prefill engine with `sorting="ascending"`, and the
engine then orders the rows with a chain of PyTorch kernels around a radix sort of every row.
Under `deterministic=True`, `sorting` changes nothing else: both settings launch the same
selection kernels, which pick the same positions and the same -1 pads. Here the engine runs with
`sorting=None`, and one Triton program per row then sorts that row in registers with the steps of
the engine's own row sort: negative entries become the int32 maximum, the row is sorted
ascending, and the maximum becomes -1 again. The rows are integers, and an ascending sort of a
row has one result whatever the algorithm, so the two orderings agree bit for bit.

The certified domain is a top-k that is a power of two from `_MIN_TOPK` to `_MAX_TOPK`
positions and at most the width of the scores (`is_valid`, with the checks of
`index_topk_rows`). `tl.sort` is a bitonic network over a power-of-two length. `__call__` runs
`index_topk_rows` itself for a length that the register sort does not take: a top-k that is not
a power of two or is above `_MAX_TOPK`. That fallback is a defensive path outside the certified
domain, and on it the engine can write only part of a row whose scores tie at the cutoff: 512
of 1000 positions, for example. A power of two below 32 takes the register sort but is outside
the domain too: the engine's store for tied scores calls a warp shuffle inside a branch that
only `top-k` threads take, without a participation mask, so part of the first warp would not
take part.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..spans import one_device, plain_bits, spans_apart
from .index_topk_rows import index_topk_rows, zero_row_starts

#: The longest row the kernel sorts: 32 entries per thread of its four warps, held in registers.
_MAX_TOPK = 4096
#: The smallest certified top-k: the engine's store for tied scores runs a full-warp shuffle in
#: a branch of `top-k` threads, so a smaller top-k leaves part of a warp out of it.
_MIN_TOPK = 32
#: Warps of a row's program.
_NUM_WARPS = 4
#: Where a row's negative entries sort, and the value they take back afterwards.
_INT32_MAX = tl.constexpr(2**31 - 1)
#: The deployment domain: rows of one step (four times the deployment's 8192-token steps), keys
#: a row scores (64 times the deployment's largest `max_seq_len`, 16384: a bound with a margin,
#: not a context the model supports) and the largest score row stride, which the engine takes
#: as its int32 padded width.
MAX_ROWS = 32768
MAX_CONTEXT = 2**20
MAX_ROW_STRIDE = 2**21


def _order_keys(scores: torch.Tensor) -> torch.Tensor:
    """The engine's total order on FP32 scores as int64: the sign-aware bit pattern, which ranks
    +0.0 above -0.0 and orders every other pair of values as their numbers do."""
    bits = scores.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return torch.where(bits >= 0x80000000, 0xFFFFFFFF - bits, bits | 0x80000000)


def _sorts_in_registers(topk: int) -> bool:
    """Whether the kernel sorts rows of `topk` entries: a power of two of at most `_MAX_TOPK`."""
    return 0 < topk <= _MAX_TOPK and topk & (topk - 1) == 0


@triton.jit
def _sort_rows_kernel(indices, row_stride, TOPK: tl.constexpr):
    """Sort row `program_id(0)` of `indices` ascending in place, its negative entries last as -1."""
    row = tl.program_id(0).to(tl.int64)
    ptrs = indices + row * row_stride + tl.arange(0, TOPK)
    keys = tl.load(ptrs)
    keys = tl.sort(tl.where(keys < 0, _INT32_MAX, keys))
    tl.store(ptrs, tl.where(keys == _INT32_MAX, -1, keys))


class IndexTopkRowsSm90(OpWrapper):
    """Keep the best causal positions, sorted by position; cutoff ties prefer earlier keys."""

    ARCHS = frozenset({Arch.SM_90})
    CELLS = (
        Cell(
            why="long and short rows sharing a padded score buffer",
            spec=dict(width=520, topk=512, lengths=(519, 7)),
        ),
        Cell(
            why="checkpoint top-k with cutoff ties and a nonaligned history width",
            spec=dict(width=2813, topk=2048, lengths=(2813, 5)),
        ),
        Cell(
            why="decode rows at, just above and far above the checkpoint top-k, and one key",
            spec=dict(width=9001, topk=2048, lengths=(2048, 2049, 9001, 1, 4100)),
        ),
        Cell(
            why="the smallest certified top-k, 32, over rows of equal scores, which the engine's "
            "store for tied scores selects with one full warp",
            spec=dict(
                width=4096,
                topk=32,
                lengths=(4096, 33, 32, 7),
                draws=("equal", "late winner", "integers", "signed zeros"),
            ),
        ),
    )

    note = """
    The engine's selection is that of `index_topk_rows`, and the result differs from it only in
    how the rows are put in order, which an ascending sort of integers fixes. The engine ranks
    scores by their sign-aware bit pattern, so +0.0 ranks above -0.0, and so does the reference.
    The kernel takes no floating-point input, and its compare-exchange sequence does not depend
    on the data. A row that holds fewer than top-k positions keeps its -1 pads at its tail, as
    the engine leaves them. Under CUDA graph capture the kernel launches once per call with a
    grid of one program per row; it reads nothing on the host.

    `is_valid` admits the deployment domain: at most `MAX_ROWS` rows of at most `MAX_CONTEXT`
    scores, a row stride of at most `MAX_ROW_STRIDE` elements, which the engine takes as an
    int32, and a power of two of 32 to 4096 positions a row, the checkpoint's 2048 among them. A
    launch then holds at most 32768 programs. The engine checks the ranks and shapes of its
    operands itself and raises on others; `is_valid` checks what it would read wrongly without
    an error.
    """

    def __call__(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        topk = indices.shape[1]
        if indices.shape[0] == 0 or not _sorts_in_registers(topk):
            return index_topk_rows(logits, lengths, indices)
        from tensorrt_llm._torch.kernels.blackwell.top_k import selfsampling_topk_run_prefill

        selfsampling_topk_run_prefill(
            logits,
            zero_row_starts(lengths.numel(), lengths.device),
            lengths,
            indices,
            deterministic=True,
            sorting=None,
        )
        _sort_rows_kernel[(indices.shape[0],)](
            indices, indices.stride(0), TOPK=topk, num_warps=_NUM_WARPS
        )
        return indices

    def reference(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        """The positions of `index_topk_rows.reference` in the engine's order: the top-k of each
        row by `_order_keys`, earlier keys first among equal ones, sorted by position."""
        result = torch.full_like(indices, -1)
        topk = indices.shape[1]
        for row, length in enumerate(lengths.tolist()):
            if length <= topk:
                selected = torch.arange(length, device=logits.device)
            else:
                keys = _order_keys(logits[row, :length])
                selected = torch.sort(-keys, stable=True).indices[:topk].sort().values
            result[row, : selected.numel()] = selected.int()
        return result

    def is_valid(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
    ) -> None:
        rows, width = logits.shape[0], logits.shape[-1]
        assert plain_bits(logits, lengths, indices), (
            "the engine and the kernel read the stored bits: no negated or conjugated view"
        )
        assert rows <= MAX_ROWS and width <= MAX_CONTEXT, (
            "a step holds at most 32768 rows of at most 2**20 scores"
        )
        index_topk_rows.is_valid(logits, lengths, indices)
        assert logits.stride(0) <= MAX_ROW_STRIDE, (
            "the row stride is at most 2**21 elements; the engine takes it as an int32"
        )
        assert one_device(logits, lengths, indices), (
            "the engine and the kernel read every tensor on one device"
        )
        # The selection engine takes the row stride as the row's padded width, also for one row.
        assert logits.stride(0) >= width, "each row of scores has storage of its own"
        elements = logits.untyped_storage().size() // logits.element_size()
        assert logits.storage_offset() + rows * logits.stride(0) <= elements, (
            "the engine reads each row to its stride"
        )
        assert logits.data_ptr() % 16 == 0 and indices.data_ptr() % 16 == 0, (
            "the engine reads and writes rows from 16-byte-aligned bases"
        )
        topk = indices.shape[1]
        assert _MIN_TOPK <= topk and _sorts_in_registers(topk), (
            "a row selects a power of two of 32 to 4096 positions"
        )
        assert spans_apart(indices, logits) and spans_apart(indices, lengths), (
            "the positions share no byte with the scores or the lengths"
        )
        # The engine trusts the lengths and clamps a row at its padded stride, so a length past
        # the scores' width would select keys that do not exist.
        assert bool(((lengths >= 0) & (lengths <= width)).all()), (
            "each row's length is between 0 and the width of the scores"
        )
        causal = torch.arange(width, device=logits.device)[None, :] < lengths.long()[:, None]
        assert not bool(torch.isnan(logits[causal]).any()), (
            "the scores below a row's length are not NaN, which the reference and the engine order"
            " differently"
        )


index_topk_rows_sm90 = IndexTopkRowsSm90()
