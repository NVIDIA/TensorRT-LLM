# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for plain (unfused) MNNVL NVLink all-reduce."""

from __future__ import annotations

from collections.abc import Sequence

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 - registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import workspace_bytes
from tensorrt_llm.functional import AllReduceFusionOp

_PLAIN_ALLREDUCE = int(AllReduceFusionOp.NONE)


class MnnvlPlainAllreduce(OpWrapper):
    """Run plain NVLink all-reduce through an MNNVL workspace without residual/norm fusion."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="small TP decode plain MNNVL allreduce", spec=dict(tokens=64, hidden=512, world=4)
        ),
        Cell(why="prefill tile plain MNNVL allreduce", spec=dict(tokens=256, hidden=1024, world=4)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        comm_buffer: torch.Tensor,
        buffer_flags: torch.Tensor,
        world: int,
    ) -> torch.Tensor:
        return torch.ops.trtllm.mnnvl_fusion_allreduce(
            x,
            None,
            None,
            1e-6,
            comm_buffer,
            buffer_flags,
            False,
            None,
            _PLAIN_ALLREDUCE,
            trigger_completion_at_end=False,
        )[0]

    def reference(self, rank_inputs: Sequence[torch.Tensor]) -> torch.Tensor:
        total = torch.zeros_like(rank_inputs[0], dtype=torch.float32)
        for part in rank_inputs:
            total = total + part.float()
        return total.to(rank_inputs[0].dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        comm_buffer: torch.Tensor,
        buffer_flags: torch.Tensor,
        world: int,
    ) -> None:
        assert x.is_cuda and x.is_contiguous() and x.ndim == 2
        assert x.dtype in (torch.bfloat16, torch.float16)
        assert x.shape[1] % 8 == 0
        assert comm_buffer.is_cuda and comm_buffer.is_contiguous() and comm_buffer.ndim == 2, (
            "comm_buffer must be a contiguous 2D CUDA tensor"
        )
        assert comm_buffer.shape[0] == 3 and comm_buffer.dtype == x.dtype
        assert (
            buffer_flags.is_cuda
            and buffer_flags.is_contiguous()
            and buffer_flags.dtype in (torch.uint32, torch.int32)
            and buffer_flags.numel() >= 9
        ), "buffer_flags must be a contiguous CUDA uint32/int32 tensor with at least 9 elements"
        assert world >= 2
        have_bytes = comm_buffer.shape[-1] * comm_buffer.element_size()
        assert workspace_bytes(x.shape[0], x.shape[1], world, x.dtype) <= have_bytes, (
            "comm_buffer workspace is too small"
        )


mnnvl_plain_allreduce = MnnvlPlainAllreduce()
