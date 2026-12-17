# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gather every attention-DP rank's routed-expert inputs in one-shot Lamport stores."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm import _moe_lamport_kernel as _k
from ._moe_workspace import MoeCommWorkspace
from ._moe_workspace import build_moe_comm_workspace as build_moe_comm_workspace

#: The most ranks the kernel's row counts address.
_MAX_WORLD = 8
#: A gathered row travels zero-padded to 16 B, eight 16-bit words.
_ROW_ALIGN = 8

_ML4_DEP4 = dict(world_size=4, hidden=6144, topk=4, max_rows=512)
_ML4_DEP8 = dict(world_size=8, nodes=2, hidden=6144, topk=4, max_rows=512)
_MOE_LAYERS = 71


class LamportMoeDispatch(OpWrapper):
    """``codes``, ``scales``, ``ids`` and ``weights`` of every rank, concatenated in rank order.

    Each rank passes its own ``n = counts[rank]`` rows: NVFP4 ``codes`` uint8 ``[n, hidden / 2]``,
    their linear-layout e4m3 ``scales`` (uint8 or float8_e4m3fn) ``[n * hidden / 16]``, the
    routing's ``ids`` int32 ``[n, topk]`` and ``weights`` bf16 ``[n, topk]``. Returns the four
    gathered over ``sum(counts)`` rows, the same dtypes, rank ``p``'s rows at
    ``sum(counts[:p])``, freshly allocated. A 16-bit word 0x8000 comes back as 0x0000 in every
    gathered row, the rank's own included. Every rank calls with the same ``counts`` and
    ``workspace`` geometry.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep4 decode graph at 1 row/rank: 71 dispatches captured and replayed",
            spec=dict(_ML4_DEP4, counts=(1,) * 4, graph=True, sites=_MOE_LAYERS),
        ),
        Cell(
            why="dep4 decode graph at 128 rows/rank: 71 dispatches captured and replayed",
            spec=dict(_ML4_DEP4, counts=(128,) * 4, graph=True, sites=_MOE_LAYERS),
        ),
        Cell(
            why="dep4 eager ragged counts up to the 512-row workspace limit",
            spec=dict(_ML4_DEP4, counts=(512, 1, 16, 257)),
        ),
        Cell(
            why="dep4 payload bit patterns including sentinel 0x8000 (-0.0) replacement",
            spec=dict(_ML4_DEP4, counts=(64,) * 4, payload="bits"),
        ),
        Cell(
            why="dep8 two-node decode graph at 16 rows/rank, captured and replayed",
            spec=dict(_ML4_DEP8, counts=(16,) * 8, graph=True, sites=_MOE_LAYERS),
        ),
        Cell(
            why="dep8 two-node eager ragged counts up to the 512-row workspace limit",
            spec=dict(_ML4_DEP8, counts=(512, 1, 16, 257, 1, 40, 300, 3)),
        ),
    )

    note = """
    Transport: ``_moe_lamport_kernel.dispatch_kernel`` over a ``MoeCommWorkspace`` built by
    ``build_moe_comm_workspace(hidden, max_rows, rank, world)``. Each rank stores its rows into
    every peer's slot region over NVLink and polls its own regions until all peer rows arrive.

    Preconditions:
    - Collective, and the device slot counter pairs calls by position: every rank makes the same
      sequence of ``lamport_moe_dispatch`` and ``lamport_moe_combine`` calls with identical
      ``counts``.
    - ``max(counts) <= workspace.max_rows``: larger steps use ``a2a_moe_dispatch`` or NCCL.
    - Grid capped at ``workspace.programs`` (device SM count) so every program is resident while
      polling.
    """

    def __call__(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        counts: Sequence[int],
        workspace: MoeCommWorkspace,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        total, widest = sum(counts), max(counts)
        widths = (codes.shape[1] // 2, codes.shape[1] // 16, ids.shape[1] * 2, ids.shape[1])
        row = triton.cdiv(sum(widths), _ROW_ALIGN) * _ROW_ALIGN
        out_codes = codes.new_empty((total, codes.shape[1]))
        out_scales = scales.new_empty((total * widths[1] * 2,))
        out_ids = ids.new_empty((total, ids.shape[1]))
        out_weights = weights.new_empty((total, weights.shape[1]))
        padded = [int(c) for c in counts] + [0] * (_MAX_WORLD - len(counts))
        _k.dispatch_kernel[(min(workspace.world * widest, workspace.programs),)](
            codes.view(torch.int16),
            scales.view(torch.int16),
            ids.view(torch.int16),
            weights.view(torch.int16),
            out_codes.view(torch.int16),
            out_scales.view(torch.int16),
            out_ids.view(torch.int16),
            out_weights.view(torch.int16),
            workspace.buffer.view(torch.int16),
            workspace.peers,
            workspace.state,
            workspace.rank,
            *padded,
            workspace.max_rows * workspace.hidden,
            CODES=widths[0],
            SCALES=widths[1],
            IDS=widths[2],
            WEIGHTS=widths[3],
            ROW=row,
            WORLD=workspace.world,
            BLOCK=triton.next_power_of_2(row),
            num_warps=4,
        )
        return out_codes, out_scales, out_ids, out_weights

    def reference(
        self,
        per_rank: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        counts: Sequence[int],
        workspace: MoeCommWorkspace,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The concatenations, every 16-bit word 0x8000 replaced by 0x0000.

        ``per_rank`` is every rank's ``(codes, scales, ids, weights)`` in rank order, the
        collective exception to mirroring ``__call__``. ``workspace`` is ignored."""
        out = []
        for parts in zip(*per_rank):
            cat = torch.cat(list(parts), dim=0).clone()
            words = cat.view(torch.int16)
            words.masked_fill_(words == _k.SENTINEL.value, 0)
            out.append(cat)
        return tuple(out)

    def is_valid(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        counts: Sequence[int],
        workspace: MoeCommWorkspace,
    ) -> None:
        n = codes.shape[0]
        assert len(counts) == workspace.world <= _MAX_WORLD, (len(counts), workspace.world)
        assert max(counts) > 0, "at least one rank must send a row"
        assert counts[workspace.rank] == n == ids.shape[0] == weights.shape[0], (
            f"counts[{workspace.rank}]={counts[workspace.rank]} must be this rank's rows ({n}); "
            "the kernel sends that many rows whatever the inputs hold"
        )
        assert codes.shape[1] % 16 == 0, (
            f"codes width {codes.shape[1]} must be a multiple of 16 bytes (32 NVFP4 elements)"
        )
        assert scales.numel() == n * codes.shape[1] // 8, (
            "scales must be the linear layout, one per 16 inputs, n * hidden / 16 bytes"
        )
        widths = (codes.shape[1] // 2, codes.shape[1] // 16, ids.shape[1] * 2, ids.shape[1])
        row = triton.cdiv(sum(widths), _ROW_ALIGN) * _ROW_ALIGN
        assert row <= workspace.hidden, (
            f"packed row width {row} exceeds workspace hidden {workspace.hidden}"
        )
        assert max(counts) <= workspace.max_rows, (
            f"{max(counts)} rows exceed the workspace's {workspace.max_rows}: the stores would "
            "run past every peer's slot region"
        )
        assert ids.dtype == torch.int32 and weights.dtype == torch.bfloat16, (
            ids.dtype,
            weights.dtype,
        )
        for t in (codes, scales, ids, weights):
            assert t.is_contiguous(), "the kernel reads every input as packed rows"


lamport_moe_dispatch = LamportMoeDispatch()
