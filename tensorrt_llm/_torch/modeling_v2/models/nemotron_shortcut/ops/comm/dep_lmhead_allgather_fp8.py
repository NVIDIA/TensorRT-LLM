# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for DEP LMHead fused BF16->FP8 quantize + Lamport AllGather."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm.dep_lamport import DepLmHeadLamport
from ...kernels.comm.dep_lamport import dep_lmhead_allgather_fp8 as _launch


class DepLmHeadAllgatherFp8(OpWrapper):
    ARCHS = frozenset(Arch)
    CELLS = (Cell(why="DEP LMHead FP8 AG", spec=dict(rows=4, hidden=256)),)

    def __call__(
        self, x: torch.Tensor, input_scale: torch.Tensor, lam: DepLmHeadLamport
    ) -> torch.Tensor:
        return _launch(x, input_scale, lam)

    def reference(self, xs: Sequence[torch.Tensor], input_scale: torch.Tensor) -> torch.Tensor:
        cat = torch.cat(list(xs), 0)
        return (cat.float() / input_scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    def is_valid(self, x: torch.Tensor, input_scale: torch.Tensor, lam: DepLmHeadLamport) -> None:
        assert x.is_cuda and x.ndim == 2 and x.dtype == torch.bfloat16
        rows, hidden = x.shape
        assert hidden == lam.hidden and hidden % 4 == 0 and 0 < rows <= lam.max_rows
        assert input_scale.dtype == torch.float32 and input_scale.numel() == 1


dep_lmhead_allgather_fp8 = DepLmHeadAllgatherFp8()
