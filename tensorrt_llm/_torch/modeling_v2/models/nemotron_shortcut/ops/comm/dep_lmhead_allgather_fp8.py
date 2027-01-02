# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for DEP LMHead fused BF16->FP8 quantize + Lamport AllGather."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm.dep_lamport import _FALLBACK_FP8_C, SENTINEL_I32, DepLmHeadLamport
from ...kernels.comm.dep_lamport import dep_lmhead_allgather_fp8 as _launch


class DepLmHeadAllgatherFp8(OpWrapper):
    ARCHS = frozenset(Arch)
    CELLS = (Cell(why="DEP LMHead FP8 AG", spec=dict(rows=4, hidden=256)),)
    note = (
        "All TP ranks and downstream consumers must pass the identical calibrated `input_scale`. "
        "Quantization multiplies by `1.0 / input_scale` to match native TRT-LLM static FP8 kernels."
    )

    def __call__(
        self, x: torch.Tensor, input_scale: torch.Tensor, lam: DepLmHeadLamport
    ) -> torch.Tensor:
        return _launch(x, input_scale, lam)

    def reference(self, xs: Sequence[torch.Tensor], input_scale: torch.Tensor) -> torch.Tensor:
        """Quantize and concatenate every rank's hidden states in ascending rank order.

        Documented collective exception to mirroring `__call__`: this op's output depends on all
        ranks' tensors, so the reference takes per-rank hidden states instead of one local shard.
        """
        cat = torch.cat(list(xs), 0)
        inv_scale = 1.0 / input_scale.float().reshape(())
        scaled = cat.float() * inv_scale
        q = torch.where(scaled == scaled, scaled.clamp(-448.0, 448.0), scaled).to(
            torch.float8_e4m3fn
        )
        q_i32 = q.contiguous().view(torch.int32)
        q_san = torch.where(q_i32 == SENTINEL_I32, int(_FALLBACK_FP8_C.value), q_i32)
        return q_san.view(torch.float8_e4m3fn).view_as(q)

    def is_valid(self, x: torch.Tensor, input_scale: torch.Tensor, lam: DepLmHeadLamport) -> None:
        assert x.is_cuda and x.ndim == 2 and x.dtype == torch.bfloat16
        rows, hidden = x.shape
        assert hidden == lam.hidden and hidden % 4 == 0 and 0 < rows <= lam.max_rows
        assert input_scale.dtype == torch.float32 and input_scale.numel() == 1


dep_lmhead_allgather_fp8 = DepLmHeadAllgatherFp8()
