# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compute a BF16 linear projection in groups of adjacent output channels."""

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class K31GroupedBf16Linear(OpWrapper):
    """A strided batched GEMM sharing the input and writing one contiguous output."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="DEP28 B32 MLA output", spec=dict(m=192, n=7168, k=12288, groups=56)),
        Cell(why="DEP28 B32 draft output", spec=dict(m=160, n=7168, k=6144, groups=56)),
        Cell(why="DEP28 B32 draft down", spec=dict(m=160, n=7168, k=14336, groups=56)),
        Cell(why="DEP24 packed MLA", spec=dict(m=144, n=14560, k=7168, groups=7)),
        Cell(why="DEP24 draft gate/up", spec=dict(m=160, n=28672, k=7168, groups=8)),
        Cell(why="DEP24 latent down (M=180)", spec=dict(m=180, n=3584, k=7168)),
        Cell(why="DEP24 latent down (M=192)", spec=dict(m=192, n=3584, k=7168)),
        Cell(why="four-peer vocabulary shard (M=144/rank)", spec=dict(m=576, n=40960, k=7168)),
        Cell(why="four-peer vocabulary shard (M=180/rank)", spec=dict(m=720, n=40960, k=7168)),
        Cell(why="four-peer vocabulary shard (M=192/rank)", spec=dict(m=768, n=40960, k=7168)),
    )
    note = "Each group owns adjacent weight rows and the corresponding output columns."

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, *, groups: int = 4) -> torch.Tensor:
        rows, inputs = x.shape
        channels = weight.shape[0]
        output = x.new_empty((rows, channels))
        torch.bmm(
            x.expand(groups, -1, -1),
            weight.view(groups, channels // groups, inputs).transpose(1, 2),
            out=output.view(rows, groups, channels // groups).transpose(0, 1),
        )
        return output

    def reference(self, x: torch.Tensor, weight: torch.Tensor, *, groups: int = 4) -> torch.Tensor:
        return F.linear(x, weight)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor, *, groups: int = 4) -> None:
        assert x.ndim == weight.ndim == 2 and x.shape[0] >= 1
        assert x.is_cuda and x.device == weight.device
        assert x.dtype == weight.dtype == torch.bfloat16
        assert (
            x.shape[1] == weight.shape[1]
            and (groups in (2, 4, 7, 8) or (groups == 56 and weight.shape[0] == 7168))
            and weight.shape[0] % groups == 0
        )
        assert x.is_contiguous() and weight.is_contiguous()


k31_grouped_bf16_linear = K31GroupedBf16Linear()
