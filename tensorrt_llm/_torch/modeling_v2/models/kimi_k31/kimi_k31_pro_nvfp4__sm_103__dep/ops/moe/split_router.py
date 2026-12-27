# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP32 DEP24 router with consecutive checkpoint-width K contractions."""

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.moe.router_partial_sum import sum_router_partials


class Dep24SplitRouter(OpWrapper):
    ARCHS = frozenset({Arch.SM_103})
    CELLS = tuple(
        Cell(why=f"DEP24 verify {m} rows", spec=dict(rows=m, hidden=7168, experts=896))
        for m in range(150, 193, 6)
    )
    note = "FP32 partials use the caller's per-launch expert scratch before staging."

    @staticmethod
    def scratch_bytes(rows: int) -> int:
        return (2 if rows <= 156 else 7) * rows * 896 * 4

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, scratch: torch.Tensor
    ) -> torch.Tensor:
        m = x.shape[0]
        assert m in range(150, 193, 6)
        parts = 2 if m <= 156 else 7
        k = 7168 // parts
        partials = (
            scratch[: Dep24SplitRouter.scratch_bytes(m)].view(torch.float32).view(parts, m, 896)
        )
        torch.bmm(
            x.view(m, parts, k).transpose(0, 1),
            weight.view(896, parts, k).permute(1, 2, 0),
            out=partials,
        )
        return sum_router_partials(partials)

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, scratch: torch.Tensor
    ) -> torch.Tensor:
        return F.linear(x, weight)

    def is_valid(self, x, weight, scratch):
        assert (
            torch.backends.cuda.matmul.allow_tf32
            and not torch.are_deterministic_algorithms_enabled()
            and not torch.is_autocast_enabled("cuda")
        )
        assert x.ndim == 2 and x.shape[0] in range(150, 193, 6) and x.shape[1] == 7168
        assert weight.shape == (896, 7168) and x.dtype == weight.dtype == torch.float32
        assert x.is_cuda and x.device == weight.device == scratch.device
        need = Dep24SplitRouter.scratch_bytes(x.shape[0])
        assert scratch.dtype == torch.uint8 and scratch.ndim == 1 and scratch.numel() >= need
        assert x.is_contiguous() and weight.is_contiguous() and scratch.is_contiguous()
        assert scratch.data_ptr() % 16 == 0 and not torch.is_grad_enabled()
        s_lo = scratch.data_ptr()
        s_hi = s_lo + need
        for inp in (x, weight):
            i_lo = inp.data_ptr()
            i_hi = i_lo + inp.numel() * inp.element_size()
            assert s_hi <= i_lo or i_hi <= s_lo, "scratch overlaps input storage"


dep24_split_router = Dep24SplitRouter()
