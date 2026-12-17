# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""4-stream Hyper-Connections post-mapping (`trtllm::mhc_post_mapping`)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper

_HC = 4


class MhcPostMapping(OpWrapper):
    """``out[t, i] = post[t, i] * x[t] + sum_j comb[t, j, i] * residual[t, j]``.

    Expands a BF16 sublayer output ``x [M, D]`` and mixes it into the 4-stream BF16 residual
    ``[M, 4, D]`` using FP32 ``post [M, 4]`` and ``comb [M, 4, 4]`` in one CUDA launch.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="M=1 decode row, 4 streams x 4096", spec=dict(m=1, d=4096)),
        Cell(why="M=32 decode batch, 4 streams x 5120", spec=dict(m=32, d=5120)),
        Cell(why="M=2048 prefill chunk, 4 streams x 5120", spec=dict(m=2048, d=5120)),
        Cell(why="M=0 empty attention-DP batch", spec=dict(m=0, d=4096)),
    )

    note = """
    Wraps ``torch.ops.trtllm.mhc_post_mapping``. Accumulates stream mixing in FP32 and rounds
    once to BF16. Requires 4 streams, ``D % 8 == 0``, contiguous CUDA operands, and 16-byte
    alignment on ``x`` and ``residual``.
    """

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        m, _, d = residual.shape
        out = torch.empty_like(residual)
        if m == 0:
            return out
        torch.ops.trtllm.mhc_post_mapping(residual, x, post, comb, out, m, d)
        return out

    def reference(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        m = residual.shape[0]
        if m == 0:
            return torch.empty_like(residual)
        mix = torch.einsum("mji,mjd->mid", comb.double(), residual.double())
        return (post.double().unsqueeze(-1) * x.double().unsqueeze(1) + mix).to(torch.bfloat16)

    def is_valid(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> None:
        assert residual.dim() == 3 and residual.shape[1] == _HC, (
            f"residual must be [M, {_HC}, D], got {tuple(residual.shape)}"
        )
        m, _, d = residual.shape
        assert x.shape == (m, d) and post.shape == (m, _HC) and comb.shape == (m, _HC, _HC)
        assert x.dtype == residual.dtype == torch.bfloat16
        assert post.dtype == comb.dtype == torch.float32
        assert d % 8 == 0, f"hidden dim must be divisible by 8, got {d}"
        assert all(t.is_cuda and t.is_contiguous() for t in (x, residual, post, comb))
        assert x.data_ptr() % 16 == 0 and residual.data_ptr() % 16 == 0


mhc_post_mapping = MhcPostMapping()
