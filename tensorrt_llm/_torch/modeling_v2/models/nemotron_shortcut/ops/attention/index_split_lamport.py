# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper and IPC state for TP-split decode index selection Lamport all-gather."""

from __future__ import annotations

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
    from tensorrt_llm._ipc_utils import IpcMemory


@dataclass(frozen=True)
class SelectionLamport:
    """Per-rank IPC buffers and device slot state for the selection all-gather."""

    rank: int
    world: int
    max_words: int
    buffers: IpcMemory
    state: torch.Tensor
    args: torch.Tensor
    use_pdl: bool = True

    def fits(self, words: int) -> bool:
        return 0 < words <= self.max_words


def build_selection_lamport(mapping, max_words: int) -> SelectionLamport | None:
    """Allocate this rank's IPC buffer and open peers over ``mapping``'s single-node TP group.

    Coordinates initialization success across all TP ranks so a single-rank error never hangs peers.
    """
    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4) or max_words <= 0:
        return None
    from tensorrt_llm._ipc_utils import IpcMemory, can_access_peer, cuda
    from tensorrt_llm._torch.distributed.communicator import Distributed

    if not can_access_peer(mapping):
        return None

    dist = Distributed.get(mapping)
    ipc = None
    state = None
    args = None
    ok = False
    try:
        ipc = IpcMemory(mapping, SLOTS * max_words * 4, open_ipc=True)
        if ipc.open_ipc:
            (err,) = cuda.cuMemsetD32(ipc.local_ptr, SENTINEL & 0xFFFFFFFF, SLOTS * max_words)
            if err != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuMemsetD32 of selection lamport buffers failed: {err!r}")
            dev = torch.device("cuda", torch.cuda.current_device())
            state = torch.zeros(4, dtype=torch.int32, device=dev)
            peers = [int(ptr) for ptr in ipc.peer_ptrs]
            args = torch.tensor(peers + [0] * (8 - world), dtype=torch.int64, device=dev)
            torch.cuda.synchronize(dev)
            ok = True
    except Exception as error:  # noqa: BLE001 (coordinated fallback to unsplit selection)
        logger.warning(
            f"Nemotron Shortcut index-split Lamport init disabled ({type(error).__name__}: {error})"
        )

    statuses = dist.tp_allgather(b"1" if ok else b"0")
    if not all(flag == b"1" for flag in statuses):
        return None
    assert ipc is not None and state is not None and args is not None
    return SelectionLamport(
        rank=rank,
        world=world,
        max_words=max_words,
        buffers=ipc,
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
    assert src.dtype == torch.int32 and src.is_contiguous() and src.ndim == 2
    rows, width = src.shape
    share = rows * width
    assert lam.world in (2, 4)
    assert lam.fits(share * lam.world), (share, lam.world, lam.max_words)
    if out is not None:
        assert (
            out.shape == (lam.world * rows, width)
            and out.dtype == torch.int32
            and out.is_contiguous()
        )
    if dst_rows is not None:
        assert (
            dst_rows.dtype == torch.int32
            and dst_rows.is_contiguous()
            and dst_rows.numel() == lam.world * rows
        )


class SelectionLamportAllgather(OpWrapper):
    """One-shot Lamport all-gather + optional row scatter for TP-split int32 selections."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="TP4 split index selection with row scatter", spec=dict(world=4, rows=4, width=2048)
        ),
        Cell(
            why="TP2 split index selection contiguous gather", spec=dict(world=2, rows=2, width=512)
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
        src: torch.Tensor,
        lam: SelectionLamport,
        dst_rows: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pure PyTorch single-rank reference scattering ``src`` (or stacked shards) via ``dst_rows``."""
        rows, width = src.shape
        gathered = src.repeat(lam.world, 1)
        dst = (
            torch.empty([lam.world * rows, width], dtype=torch.int32, device=src.device)
            if out is None
            else out.clone()
        )
        if dst_rows is None:
            dst.copy_(gathered)
        else:
            dst[dst_rows.long()] = gathered
        return dst

    def is_valid(
        self,
        src: torch.Tensor,
        lam: SelectionLamport,
        dst_rows: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> None:
        _validate_selection_lamport(src, lam, dst_rows, out)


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
