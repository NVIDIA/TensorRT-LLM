# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-launch MNNVL Lamport vocab-parallel BF16 all-gather + FP32 widen."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.kernels.blackwell.lamport_vocab_allgather import (
    run_lamport_vocab_gather,
    vocab_gather_required_bytes,
)

from .._op import Arch, Cell, OpWrapper

MAX_CALL_BYTES = 8 << 20


def resolve_mnnvl_vocab_gather_args(ws: dict, mapping) -> dict:
    """Resolve fresh Lamport pointers/flags from an active MNNVL workspace ``ws``."""
    uc = ws["uc_buffer"]
    mc = ws["handle"].get_mc_buffer(tuple(uc.shape), uc.dtype, 0)
    return dict(
        uc_local=uc.data_ptr(),
        mc_base=mc.data_ptr(),
        buffer_flags=ws["buffer_flags"],
        bytes_per_buffer=int(ws["buffer_size_bytes"]),
        world=mapping.tp_size,
        rank=mapping.tp_rank,
    )


def mnnvl_vocab_gather_args(mapping, max_rows: int, shard: int) -> dict:
    """Build or scale the TP group's MNNVL Lamport workspace for ``mnnvl_vocab_allgather_cast``.

    Refresh via this helper before launching if another MNNVL allreduce may have grown the workspace.
    """
    from tensorrt_llm._torch.distributed.ops import get_or_scale_allreduce_mnnvl_workspace

    need = vocab_gather_required_bytes(max_rows, shard, mapping.tp_size)
    ws = get_or_scale_allreduce_mnnvl_workspace(
        mapping, torch.bfloat16, buffer_size_bytes=min(need, MAX_CALL_BYTES)
    )
    return resolve_mnnvl_vocab_gather_args(ws, mapping)


class MnnvlVocabAllgatherCast(OpWrapper):
    """All-gather BF16 vocab shards ``[rows, shard]`` across TP ranks and widen to FP32
    ``[rows, world * shard]`` in one multicast Lamport launch.

    Shares the library's MNNVL triple-buffer rotation state with ``comm/mnnvl_allreduce``, so
    every rank must issue the same sequence of MNNVL calls in the same stream order. Values equal
    to the 32-bit Lamport sentinel ``0x80000000`` (even ``+0.0`` followed by odd ``-0.0``) arrive
    as ``+0.0`` on every rank; every other bit pattern widens unchanged.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M=1 decode row, single-vector path, large vocab shard (TP4 x 40960 = 163840)",
            spec=dict(world=4, rows=1, shard=40960, special=False),
        ),
        Cell(
            why="M=8 MTP verify rows, multi-vector path, special -0.0 / inf / NaN payloads",
            spec=dict(world=4, rows=8, shard=40960, special=True),
        ),
        Cell(
            why="M=25 largest single-call batch within 8 MiB Lamport buffer (25 * 163840 * 2 B)",
            spec=dict(world=4, rows=25, shard=40960, special=False),
        ),
    )

    note = """
    Wraps ``tensorrt_llm._torch.kernels.blackwell.lamport_vocab_allgather.run_lamport_vocab_gather``.
    Requires contiguous CUDA BF16 ``local [rows, shard]`` with ``rows > 0``, ``shard % 8 == 0``,
    ``world >= 2``, and ``rows * world * shard * 2 <= bytes_per_buffer``.
    """

    def __call__(
        self,
        local: torch.Tensor,
        uc_local: int,
        mc_base: int,
        buffer_flags: torch.Tensor,
        bytes_per_buffer: int,
        world: int,
        rank: int,
        use_pdl: bool = True,
    ) -> torch.Tensor:
        out = torch.empty(
            (local.shape[0], world * local.shape[1]), dtype=torch.float32, device=local.device
        )
        return run_lamport_vocab_gather(
            local,
            out,
            uc_local=uc_local,
            mc_base=mc_base,
            flags=buffer_flags,
            bytes_per_buffer=bytes_per_buffer,
            world=world,
            rank=rank,
            use_pdl=use_pdl,
        )

    def reference(self, inputs_in_rank_order: Sequence[torch.Tensor]) -> torch.Tensor:
        """Collective exception: concatenate ranks' BF16 shards along dim=-1, normalize exact
        ``0x80000000`` sentinel words to ``0``, and widen to FP32."""
        cat = torch.cat([t.contiguous() for t in inputs_in_rank_order], dim=-1)
        words = cat.view(torch.int32)
        sentinel = torch.tensor(-(2**31), dtype=torch.int32, device=cat.device)
        words = torch.where(words == sentinel, torch.zeros_like(words), words)
        return words.view(torch.bfloat16).float()

    def is_valid(
        self,
        local: torch.Tensor,
        uc_local: int,
        mc_base: int,
        buffer_flags: torch.Tensor,
        bytes_per_buffer: int,
        world: int,
        rank: int,
        use_pdl: bool = True,
    ) -> None:
        del use_pdl
        assert local.dim() == 2 and local.dtype == torch.bfloat16
        assert local.is_cuda and local.is_contiguous() and local.shape[0] > 0
        assert local.data_ptr() % 16 == 0, "local must be 16-byte aligned for vectorized load"
        m, shard = local.shape
        assert shard > 0 and shard % 8 == 0, f"shard must be positive multiple of 8, got {shard}"
        assert world >= 2 and 0 <= rank < world, f"invalid rank={rank} for world={world}"
        assert uc_local > 0 and mc_base > 0
        assert buffer_flags.is_cuda and buffer_flags.is_contiguous() and buffer_flags.numel() >= 9
        need = vocab_gather_required_bytes(m, shard, world)
        assert need <= bytes_per_buffer, (
            f"Lamport buffer {bytes_per_buffer} B too small for {need} B gather"
        )


mnnvl_vocab_allgather_cast = MnnvlVocabAllgatherCast()
