# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper and IPC state for TP-split decode index selection Lamport all-gather."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

from ...kernels.attention.index_split_lamport import (
    BLOCK,
    PROGRAMS,
    SENTINEL,
    SLOTS,
    _lamport_allgather_kernel,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers


@dataclass(frozen=True)
class SelectionLamport:
    """Per-rank peer IPC buffers and device slot state for the selection all-gather."""

    rank: int
    world: int
    max_words: int
    buffers: PeerBuffers
    state: torch.Tensor
    args: torch.Tensor
    use_pdl: bool = True

    def fits(self, words: int) -> bool:
        return 0 < words <= self.max_words


def build_selection_lamport(mapping, max_words: int) -> SelectionLamport | None:
    """Allocate peer IPC buffers via ``PeerBuffers`` and initialize Lamport sentinels.

    Coordinates peer access, capacity agreement, IPC handle exchange, and sentinel initialization
    across all TP ranks so any single-rank failure falls back cleanly on every rank.
    """
    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4):
        return None
    from tensorrt_llm._ipc_utils import can_access_peer, cuda
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers, PeerTransport

    dist = Distributed.get(mapping)
    # Agree on positive matching capacity and peer access before entering IPC handle exchange.
    local_ready = False
    if max_words > 0:
        try:
            local_ready = bool(can_access_peer(mapping))
        except RuntimeError as error:
            logger.warning(
                f"Nemotron Shortcut index-split Lamport peer probe failed ({error}); disabling"
            )
    readiness = dist.tp_allgather((local_ready, max_words))
    if not all(flag and cap == max_words for flag, cap in readiness):
        return None

    buffers = PeerBuffers.create(mapping, SLOTS * max_words * 4, transport=PeerTransport.IPC)
    if buffers is None:
        return None

    state = None
    args = None
    ok = False
    try:
        (err,) = cuda.cuMemsetD32(buffers.local_ptr, SENTINEL & 0xFFFFFFFF, SLOTS * max_words)
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD32 of selection lamport buffers failed: {err!r}")
        dev = torch.device("cuda", torch.cuda.current_device())
        state = torch.zeros(4, dtype=torch.int32, device=dev)
        peers = [int(ptr) for ptr in buffers.peer_ptrs]
        args = torch.tensor(peers + [0] * (8 - world), dtype=torch.int64, device=dev)
        torch.cuda.synchronize(dev)
        ok = True
    except Exception as error:  # noqa: BLE001 (coordinated fallback to unsplit selection)
        logger.warning(
            f"Nemotron Shortcut index-split Lamport init disabled ({type(error).__name__}: {error})"
        )

    if not all(dist.tp_allgather(ok)):
        return None
    # Wait until every rank's sentinel memset has completed before returning usable peer pointers.
    dist.tp_barrier()
    assert state is not None and args is not None
    return SelectionLamport(
        rank=rank,
        world=world,
        max_words=max_words,
        buffers=buffers,
        state=state,
        args=args,
        use_pdl=bool(get_env_enable_pdl()),
    )


def _validate_selection_lamport(
    src: torch.Tensor,
    lam: SelectionLamport,
    dst_rows: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> None:
    assert src.ndim == 2 and src.dtype == torch.int32 and src.is_contiguous()
    rows, width = src.shape
    share = rows * width
    assert lam.world in (2, 4)
    assert 0 <= lam.rank < lam.world
    assert lam.fits(share * lam.world), (share, lam.world, lam.max_words)
    if out is not None:
        assert (
            out.ndim == 2
            and out.shape == (lam.world * rows, width)
            and out.dtype == torch.int32
            and out.is_contiguous()
            and out.device == src.device
        )
    if dst_rows is not None:
        assert (
            dst_rows.ndim == 1
            and dst_rows.dtype == torch.int32
            and dst_rows.stride(0) == 1
            and dst_rows.shape == (lam.world * rows,)
            and dst_rows.device == src.device
        )


class SelectionLamportAllgather(OpWrapper):
    """One-shot Lamport all-gather + optional row scatter for TP-split int32 selections."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="TP4 split index selection with row scatter",
            spec=dict(world=4, rows=4, width=2048, scatter=True),
        ),
        Cell(
            why="TP2 split index selection contiguous gather",
            spec=dict(world=2, rows=2, width=512, scatter=False),
        ),
    )

    def __call__(
        self,
        src: torch.Tensor,
        lam: SelectionLamport,
        dst_rows: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _validate_selection_lamport(src, lam, dst_rows, out)
        rows, width = src.shape
        share = rows * width
        dst = (
            torch.empty([lam.world * rows, width], dtype=torch.int32, device=src.device)
            if out is None
            else out
        )
        pdl = lam.use_pdl
        _lamport_allgather_kernel[(PROGRAMS,)](
            src,
            dst,
            lam.args,
            lam.state,
            share,
            lam.rank,
            lam.max_words,
            dst if dst_rows is None else dst_rows,
            width,
            WORLD=lam.world,
            BLOCK=BLOCK,
            ROW_MAP=dst_rows is not None,
            USE_PDL=pdl,
            num_warps=4,
            launch_pdl=pdl,
        )
        return dst

    def reference(
        self,
        srcs_in_rank_order: Sequence[torch.Tensor],
        lam: SelectionLamport | None = None,
        dst_rows: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Concatenate rank-ordered shards and scatter with ``dst_rows`` when provided."""
        if not srcs_in_rank_order:
            raise ValueError("srcs_in_rank_order must contain at least one rank shard")
        if lam is not None and len(srcs_in_rank_order) != lam.world:
            raise ValueError(
                f"Expected {lam.world} shards in rank order, got {len(srcs_in_rank_order)}"
            )
        gathered = torch.cat(list(srcs_in_rank_order), dim=0)
        dst = torch.empty_like(gathered) if out is None else out.clone()
        if dst_rows is None:
            dst.copy_(gathered)
        else:
            dst[dst_rows.reshape(-1).long()] = gathered
        return dst

    def is_valid(
        self,
        src: torch.Tensor,
        lam: SelectionLamport,
        dst_rows: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> None:
        _validate_selection_lamport(src, lam, dst_rows, out)
        assert not bool((src == SENTINEL).any()), (
            "SelectionLamportAllgather payload cannot contain the Lamport SENTINEL value"
        )
        if dst_rows is not None:
            total_rows = lam.world * src.shape[0]
            assert bool(((dst_rows >= 0) & (dst_rows < total_rows)).all()), (
                "SelectionLamportAllgather dst_rows entries must lie in [0, world * rows)"
            )
            assert int(torch.unique(dst_rows).numel()) == total_rows, (
                "SelectionLamportAllgather dst_rows must not contain duplicate destinations"
            )


selection_lamport_allgather_op = SelectionLamportAllgather()


def selection_lamport_allgather(
    src: torch.Tensor,
    lam: SelectionLamport,
    dst_rows: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather ``src`` ``[rows_local, width]`` int32 across ``lam.world`` ranks into ``out``."""
    return selection_lamport_allgather_op(src, lam, dst_rows=dst_rows, out=out)


__all__ = [
    "SENTINEL",
    "SLOTS",
    "SelectionLamport",
    "SelectionLamportAllgather",
    "build_selection_lamport",
    "selection_lamport_allgather",
    "selection_lamport_allgather_op",
]
