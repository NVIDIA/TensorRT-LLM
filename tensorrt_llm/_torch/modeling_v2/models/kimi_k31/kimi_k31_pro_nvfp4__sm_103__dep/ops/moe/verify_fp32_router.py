# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A two-group FP32 router projection for SM103 DEP verify rows."""

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class Dep24VerifyFp32Router(OpWrapper):
    ARCHS = frozenset({Arch.SM_103})
    CELLS = tuple(
        Cell(why=f"Grouped verify router at {m} rows", spec=dict(rows=m, hidden=7168, experts=896))
        for m in range(132, 145, 6)
    )
    note = "Output-channel groups share the input and retain the original FP32 K reduction."

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        rows, hidden = x.shape
        result = x.new_empty((rows, 896))
        torch.bmm(
            x.expand(2, -1, -1),
            weight.view(2, 448, hidden).transpose(1, 2),
            out=result.view(rows, 2, 448).transpose(0, 1),
        )
        return result

    def reference(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return F.linear(x, weight)

    def is_valid(self, x, weight):
        assert (
            x.ndim == 2
            and x.shape[0] in range(132, 145, 6)
            and x.shape[1] == 7168
            and weight.shape == (896, 7168)
        )
        assert x.dtype == weight.dtype == torch.float32 and x.is_cuda and x.device == weight.device
        assert x.is_contiguous() and weight.is_contiguous() and not torch.is_grad_enabled()


dep24_verify_fp32_router = Dep24VerifyFp32Router()
