# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gather every attention-DP rank's routed-expert inputs in one-shot or tiled Lamport stores."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm import _moe_lamport_kernel as _k
from ._moe_workspace import MoeCommWorkspace
from ._moe_workspace import build_moe_comm_workspace as build_moe_comm_workspace


def _get_cute_sparse_dispatch():
    from ...kernels.comm import _moe_lamport_sparse_dispatch_cute as _cute_k

    return _cute_k


_RECV_BATCH_CHOICES = (1, 2, 4, 8)
#: Minimum EP world size where sparse-routed dispatch beats broadcast.
_SPARSE_MIN_WORLD = 8
#: Minimum widest row count per rank for W=8 sparse dispatch (W=8 M<=32 stays on broadcast).
_SPARSE_W8_MIN_ROWS = 33


def _use_sparse_cute(
    counts: Sequence[int], workspace: MoeCommWorkspace, local_experts: int
) -> bool:
    """Return True when CuTe sparse-routed dispatch is preferred over Triton broadcast."""
    if local_experts <= 0 or not (_SPARSE_MIN_WORLD <= workspace.world <= _MAX_WORLD):
        return False
    return workspace.world > _SPARSE_MIN_WORLD or max(counts) >= _SPARSE_W8_MIN_ROWS


def _select_recv_batch(rem_peers: int, round_widest: int, sm_count: int) -> int:
    """Choose warp-parallel header polling batch size so recv CTAs target ~1..2x SM count."""
    total_tasks = rem_peers * round_widest
    if rem_peers > 7 and total_tasks >= sm_count * 7:
        return 8
    if total_tasks >= sm_count * 2:
        return 4
    if total_tasks >= sm_count:
        return 2
    return 1


def precompile_sparse_dispatch(
    device_id: int,
    *,
    hidden: int,
    world: int,
    local_experts: int,
    threads: int | None = None,
    store_mode: str | None = None,
    poll_mode: str | None = None,
    use_pdl: bool = True,
) -> None:
    """Compile sparse Lamport dispatch CuTe DSL variants ahead of CUDA-graph capture."""
    if local_experts <= 0 or world < _SPARSE_MIN_WORLD or world > _MAX_WORLD or hidden % 256 != 0:
        return
    cute_k = _get_cute_sparse_dispatch()
    th = cute_k.DEFAULT_THREADS if threads is None else int(threads)
    sm = cute_k.DEFAULT_STORE_MODE if store_mode is None else str(store_mode)
    pm = cute_k.DEFAULT_POLL_MODE if poll_mode is None else str(poll_mode)
    batch_choices = _RECV_BATCH_CHOICES if world > _SPARSE_MIN_WORLD else (1, 2, 4)
    for sync_ack in (False, True):
        for recv_batch in batch_choices:
            cute_k.get_compiled_sparse_dispatch(
                device_id,
                hidden=hidden,
                world=world,
                local_experts=local_experts,
                sync_ack=sync_ack,
                threads=th,
                recv_batch=recv_batch,
                store_mode=sm,
                poll_mode=pm,
                use_pdl=use_pdl,
            )


#: The most ranks the kernel's row counts address.
_MAX_WORLD = 16
#: A gathered row travels zero-padded to 16 B, eight 16-bit words.
_ROW_ALIGN = 8

_ML4_DEP4 = dict(world_size=4, hidden=6144, topk=4, max_rows=2048)
_ML4_DEP8 = dict(world_size=8, nodes=2, hidden=6144, topk=4, max_rows=1024)
_ML4_DEP16 = dict(world_size=16, nodes=4, hidden=6144, topk=4, max_rows=512)
_MOE_LAYERS = 71


class LamportMoeDispatch(OpWrapper):
    """``codes``, ``scales``, ``ids`` and ``weights`` of every rank, concatenated in rank order.

    Each rank passes its own ``n = counts[rank]`` rows: NVFP4 ``codes`` uint8 ``[n, hidden / 2]``,
    their linear-layout e4m3 ``scales`` (uint8 or float8_e4m3fn) ``[n * hidden / 16]``, the
    routing's ``ids`` int32 ``[n, topk]`` and ``weights`` bf16 ``[n, topk]``. Returns the four
    gathered over ``sum(counts)`` rows, the same dtypes, rank ``p``'s rows at
    ``sum(counts[:p])``, freshly allocated. A 16-bit word 0x8000 comes back as 0x0000 in every
    gathered row, the rank's own included. Every rank calls with the same ``counts`` and
    ``workspace`` geometry. When ``max(counts) > workspace.max_rows``, rows are streamed in
    ``ceil(max(counts) / workspace.max_rows)`` sequential Lamport rounds with in-band acks.
    """

    ARCHS = frozenset({Arch.SM_103})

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
            why="dep4 eager ragged counts up to the 2048-row single-round tile limit",
            spec=dict(_ML4_DEP4, counts=(1024, 1, 16, 257)),
        ),
        Cell(
            why="dep4 payload bit patterns including sentinel 0x8000 (-0.0) replacement",
            spec=dict(_ML4_DEP4, counts=(64,) * 4, payload="bits"),
        ),
        Cell(
            why="dep4 tiled multi-round push dispatch at 16384 uniform rows/rank",
            spec=dict(_ML4_DEP4, counts=(16384,) * 4),
        ),
        Cell(
            why="dep4 tiled multi-round push dispatch at extreme ragged (16384, 36, 36, 36)",
            spec=dict(_ML4_DEP4, counts=(16384, 36, 36, 36)),
        ),
        Cell(
            why="dep4 tiled multi-round push dispatch at 5755 uniform rows/rank",
            spec=dict(_ML4_DEP4, counts=(5755,) * 4),
        ),
        Cell(
            why="dep4 tiled multi-round push dispatch at tile-boundary ragged (2049, 2048, 1024, 1)",
            spec=dict(_ML4_DEP4, counts=(2049, 2048, 1024, 1)),
        ),
        Cell(
            why="dep8 two-node decode graph at 16 rows/rank, captured and replayed",
            spec=dict(_ML4_DEP8, counts=(16,) * 8, graph=True, sites=_MOE_LAYERS),
        ),
        Cell(
            why="dep8 two-node eager ragged counts up to the 1024-row workspace limit",
            spec=dict(_ML4_DEP8, counts=(1024, 1, 16, 257, 1, 40, 300, 3)),
        ),
        Cell(
            why="dep8 two-node tiled multi-round push dispatch at 4096 uniform rows/rank",
            spec=dict(_ML4_DEP8, counts=(4096,) * 8),
        ),
        Cell(
            why="dep8 two-node tiled multi-round push dispatch at extreme ragged 1P7D",
            spec=dict(_ML4_DEP8, counts=(16384, 36, 36, 36, 36, 36, 36, 36)),
        ),
        Cell(
            why="dep8 two-node tiled multi-round push dispatch at tile-boundary ragged",
            spec=dict(_ML4_DEP8, counts=(1025, 1024, 512, 1, 2048, 36, 36, 36)),
        ),
        Cell(
            why="dep16 four-node decode graph at 64 rows/rank, captured and replayed",
            spec=dict(_ML4_DEP16, counts=(64,) * 16, graph=True, sites=_MOE_LAYERS),
        ),
        Cell(
            why="dep16 four-node eager ragged counts up to the 512-row workspace limit",
            spec=dict(
                _ML4_DEP16,
                counts=(512, 1, 16, 257, 1, 40, 300, 3, 128, 64, 32, 9, 511, 2, 17, 80),
            ),
        ),
        Cell(
            why="dep16 four-node tiled multi-round push dispatch at tile-boundary ragged",
            spec=dict(
                _ML4_DEP16,
                counts=(513, 512, 256, 1, 1024, 36, 36, 36, 64, 64, 128, 128, 512, 16, 4, 8),
            ),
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
    - Multi-round tiling streams ``ceil(max(counts) / workspace.max_rows)`` rounds into the
      rank-ordered ``[sum(counts)]`` outputs with ``SYNC_ACK=True`` so 3-slot Lamport safety
      holds even when some ranks hold 0 rows in later rounds.
    - Grid capped at ``workspace.programs`` (device SM count) so every program is resident while
      polling.
    """

    def _call_sparse_cute(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        counts: Sequence[int],
        workspace: MoeCommWorkspace,
        *,
        local_experts: int,
        threads: int | None = None,
        recv_batch: int | None = None,
        store_mode: str | None = None,
        poll_mode: str | None = None,
        max_blocks_per_sm_cap: int | None = None,
        use_pdl: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cute_k = _get_cute_sparse_dispatch()
        total, widest = sum(counts), max(counts)
        tile_rows = workspace.max_rows
        hidden = codes.shape[1] * 2
        scales_words = codes.shape[1] // 16
        out_codes = codes.new_empty((total, codes.shape[1]))
        out_scales = scales.new_empty((total * scales_words * 2,))
        out_ids = ids.new_empty((total, ids.shape[1]))
        out_weights = weights.new_empty((total, weights.shape[1]))
        padded = [int(c) for c in counts] + [0] * (_MAX_WORLD - len(counts))
        multi_round = widest > tile_rows
        sync_ack = multi_round or min(counts) == 0
        device_id = workspace.buffer.device.index
        th = cute_k.DEFAULT_THREADS if threads is None else int(threads)
        sm = cute_k.DEFAULT_STORE_MODE if store_mode is None else str(store_mode)
        pm = cute_k.DEFAULT_POLL_MODE if poll_mode is None else str(poll_mode)
        region_bytes = workspace.region_words * 2
        ack_off_bytes = workspace.ack_off * 2
        payload_base_bytes = cute_k.payload_base_bytes_for(tile_rows)
        rem_peers = workspace.world - 1

        codes_u8 = codes.view(torch.uint8).reshape(-1)
        scales_u8 = scales.view(torch.uint8).reshape(-1)
        ids_u8 = ids.view(torch.uint8).reshape(-1)
        weights_u8 = weights.view(torch.uint8).reshape(-1)
        out_codes_u8 = out_codes.view(torch.uint8).reshape(-1)
        out_scales_u8 = out_scales.view(torch.uint8).reshape(-1)
        out_ids_u8 = out_ids.view(torch.uint8).reshape(-1)
        out_weights_u8 = out_weights.view(torch.uint8).reshape(-1)
        buf_u8 = workspace.buffer.view(torch.uint8).reshape(-1)

        for row_off in range(0, max(widest, 1), tile_rows):
            round_widest = max(0, min(tile_rows, widest - row_off))
            if recv_batch is not None:
                rb = int(recv_batch)
            else:
                rb = _select_recv_batch(rem_peers, round_widest, workspace.programs)
            compiled = cute_k.get_compiled_sparse_dispatch(
                device_id,
                hidden=hidden,
                world=workspace.world,
                local_experts=local_experts,
                sync_ack=sync_ack,
                threads=th,
                recv_batch=rb,
                store_mode=sm,
                poll_mode=pm,
                use_pdl=use_pdl,
            )
            max_ctas = compiled.max_resident_ctas
            if max_blocks_per_sm_cap is not None:
                max_ctas = min(max_ctas, compiled.sm_count * max(1, int(max_blocks_per_sm_cap)))
            peer_batches = (round_widest + rb - 1) // rb if round_widest > 0 else 0
            num_batches = rem_peers * peer_batches
            programs = min(max(round_widest, num_batches, 1), max_ctas)
            compiled.launch(
                codes_u8,
                scales_u8,
                ids_u8,
                weights_u8,
                out_codes_u8,
                out_scales_u8,
                out_ids_u8,
                out_weights_u8,
                buf_u8,
                workspace.peers,
                workspace.state,
                workspace.rank,
                *padded,
                region_bytes,
                row_off,
                tile_rows,
                round_widest,
                ack_off_bytes,
                payload_base_bytes,
                programs,
            )
        return out_codes, out_scales, out_ids, out_weights

    def __call__(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        counts: Sequence[int],
        workspace: MoeCommWorkspace,
        *,
        local_experts: int = 0,
        use_pdl: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = codes.shape[1] * 2
        if (
            _use_sparse_cute(counts, workspace, local_experts)
            and ids.shape[1] == 4
            and hidden % 256 == 0
            and workspace.buffer.is_cuda
        ):
            return self._call_sparse_cute(
                codes,
                scales,
                ids,
                weights,
                counts,
                workspace,
                local_experts=local_experts,
                use_pdl=use_pdl,
            )
        total, widest = sum(counts), max(counts)
        tile_rows = workspace.max_rows
        scales_words = codes.shape[1] // 16
        widths = (codes.shape[1] // 2, scales_words, ids.shape[1] * 2, ids.shape[1])
        row = triton.cdiv(sum(widths), _ROW_ALIGN) * _ROW_ALIGN
        out_codes = codes.new_empty((total, codes.shape[1]))
        out_scales = scales.new_empty((total * scales_words * 2,))
        out_ids = ids.new_empty((total, ids.shape[1]))
        out_weights = weights.new_empty((total, weights.shape[1]))
        padded = [int(c) for c in counts] + [0] * (_MAX_WORLD - len(counts))
        multi_round = widest > tile_rows
        sync_ack = multi_round or min(counts) == 0
        block = triton.next_power_of_2(row)
        region = workspace.region_words
        ack_off = workspace.ack_off
        buf_i16 = workspace.buffer.view(torch.int16)
        rem_peers = workspace.remote_peers(torch.int16)
        codes_i16 = codes.view(torch.int16)
        scales_i16 = scales.view(torch.int16)
        ids_i16 = ids.view(torch.int16)
        weights_i16 = weights.view(torch.int16)
        out_codes_i16 = out_codes.view(torch.int16)
        out_scales_i16 = out_scales.view(torch.int16)
        out_ids_i16 = out_ids.view(torch.int16)
        out_weights_i16 = out_weights.view(torch.int16)
        for row_off in range(0, max(widest, 1), tile_rows):
            round_widest = max(0, min(tile_rows, widest - row_off))
            programs = min(max(workspace.world * round_widest, 1), workspace.programs)
            multi_peer_send = round_widest >= workspace.programs
            _k.dispatch_kernel[(programs,)](
                codes_i16,
                scales_i16,
                ids_i16,
                weights_i16,
                out_codes_i16,
                out_scales_i16,
                out_ids_i16,
                out_weights_i16,
                buf_i16,
                *rem_peers,
                workspace.state,
                workspace.rank,
                *padded,
                region,
                row_off,
                tile_rows,
                ack_off,
                CODES=widths[0],
                SCALES=widths[1],
                IDS=widths[2],
                WEIGHTS=widths[3],
                ROW=row,
                WORLD=workspace.world,
                BLOCK=block,
                SYNC_ACK=sync_ack,
                MULTI_PEER_SEND=multi_peer_send,
                num_warps=8 if multi_peer_send else 4,
            )
        return out_codes, out_scales, out_ids, out_weights

    def reference(
        self,
        per_rank: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        counts: Sequence[int],
        workspace: MoeCommWorkspace,
        *,
        local_experts: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The concatenations, every 16-bit word 0x8000 replaced by 0x0000.

        When ``local_experts > 0``, rows with no selected expert in this rank's
        ``[rank * local_experts, (rank + 1) * local_experts)`` window have their output ``ids``
        set to ``-1`` (matching sparse-routed dispatch).
        """
        out = []
        for parts in zip(*per_rank):
            cat = torch.cat(list(parts), dim=0).clone()
            words = cat.view(torch.int16)
            words.masked_fill_(words == _k.SENTINEL.value, 0)
            out.append(cat)
        if _use_sparse_cute(counts, workspace, local_experts):
            lo = workspace.rank * local_experts
            hi = lo + local_experts
            hits = ((out[2] >= lo) & (out[2] < hi)).any(dim=1)
            out[2][~hits] = -1
        return tuple(out)

    def is_valid(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        counts: Sequence[int],
        workspace: MoeCommWorkspace,
        *,
        local_experts: int = 0,
        use_pdl: bool = True,
    ) -> None:
        del use_pdl
        assert local_experts >= 0, local_experts
        n = codes.shape[0]
        assert len(counts) == workspace.world <= _MAX_WORLD, (len(counts), workspace.world)
        assert counts[workspace.rank] == n == ids.shape[0] == weights.shape[0], (
            f"counts[{workspace.rank}]={counts[workspace.rank]} must be this rank's rows ({n}); "
            "the kernel sends that many rows whatever the inputs hold"
        )
        assert scales.numel() == n * codes.shape[1] // 8, (
            "scales must be the linear layout, one per 16 inputs, n * hidden / 16 bytes"
        )
        assert workspace.max_rows > 0 and min(counts) >= 0, (workspace.max_rows, counts)
        assert ids.dtype == torch.int32 and weights.dtype == torch.bfloat16, (
            ids.dtype,
            weights.dtype,
        )
        for t in (codes, scales, ids, weights):
            assert t.is_contiguous(), "the kernel reads every input as packed rows"


lamport_moe_dispatch = LamportMoeDispatch()
