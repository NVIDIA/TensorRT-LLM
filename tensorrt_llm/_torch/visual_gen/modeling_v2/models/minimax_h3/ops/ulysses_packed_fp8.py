# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.distributed as dist

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._utils import mpi_disabled


class UlyssesPackedFP8AllToAll(OpWrapper):
    """Exchange producer-packed FP8 Q/K/V for one sequence (batch size one).

    ``send`` is contiguous float8_e4m3fn ``[U, S_local, 3, H_local, D]``.
    Chunk ``u`` contains this source's tokens for destination ``u``'s heads.
    All ranks must supply the same shape and use the same Q/K/V descales;
    descales are owned by the attention caller and are not communicated here.
    Returns NHD Q/K/V of shape ``[1, U * S_local, H_local, D]`` in source
    group-rank order. They share a receive allocation and have token stride
    ``3 * H_local * D``. The caller chooses whether to materialize them for
    its attention backend. The input is not modified or aliased by the outputs.
    """

    CELLS = (
        Cell(
            why="single-rank byte-preserving exchange", spec=dict(size=1, rows=5, heads=2, dim=32)
        ),
        Cell(
            why="source and destination rank ordering", spec=dict(size=2, rows=5, heads=2, dim=32)
        ),
        Cell(
            why="four-way exchange with odd head dimension",
            spec=dict(size=4, rows=3, heads=2, dim=17),
        ),
    )
    note = "Device validation pending; no architecture certified yet."

    def __call__(
        self, send: torch.Tensor, group: dist.ProcessGroup
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not mpi_disabled():
            raise NotImplementedError("H3 Ulysses all-to-all requires torch distributed mode.")
        size = dist.get_world_size(group)
        if send.ndim != 5 or send.shape[0] != size or send.shape[2] != 3:
            raise ValueError("packed send must have shape [U, S_local, 3, H_local, D]")
        if send.dtype != torch.float8_e4m3fn:
            raise ValueError("packed send must use float8_e4m3fn codes")
        if not send.is_contiguous():
            raise ValueError("packed send must be contiguous")
        recv = torch.empty_like(send)
        # NCCL transports the codes as bytes, without floating-point conversion.
        dist.all_to_all_single(
            recv.view(torch.uint8).view(-1), send.view(torch.uint8).view(-1), group=group
        )
        qkv = recv.flatten(0, 1)
        return qkv[:, 0].unsqueeze(0), qkv[:, 1].unsqueeze(0), qkv[:, 2].unsqueeze(0)

    def reference(
        self, per_rank_send: list[torch.Tensor], rank: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select destination ``rank`` from each source, concatenating token rows.

        Collective reference inputs are the group's sends in group-rank order.
        Byte views preserve every FP8 bit pattern, including signed zero and NaN.
        """
        outputs = []
        for index in range(3):
            shards = [send[rank, :, index].view(torch.uint8) for send in per_rank_send]
            outputs.append(torch.cat(shards, dim=0).view(torch.float8_e4m3fn).unsqueeze(0))
        return outputs[0], outputs[1], outputs[2]


ulysses_packed_fp8_all_to_all = UlyssesPackedFP8AllToAll()
