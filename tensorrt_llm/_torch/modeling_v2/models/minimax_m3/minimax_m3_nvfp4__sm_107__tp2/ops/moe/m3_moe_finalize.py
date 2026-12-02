# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routed experts' finalize with the shared expert added, from the TRTLLM-Gen runner's unfinalized output: the
family's Triton kernel (``kernels/m3_moe_finalize``), on the rows past the boundary's multicast finalize."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....kernels.m3_moe_finalize import m3_moe_finalize as _finalize

# M3 at tp2: hidden 6144, top-8 experts.
_M3 = dict(hidden=6144, topk=8)


class M3MoeFinalize(OpWrapper):
    """BF16 [tokens, H] = ``bf16(float(shared) + float(bf16(sum_k weights[:, k] * fc2[idx[:, k]])))``, the sum in
    float32 in k order skipping ``idx == -1`` (the runner's ``finalizeKernelVecLoad`` arithmetic, then
    ``shared.add_(routed)``); without ``shared`` the routed sum alone. ``fc2`` is the runner's permuted FC2 output,
    ``weights`` / ``idx`` its [tokens, top_k] routing weights and expanded -> permuted index. Raises on operands that
    are not the runner's layout (the kernel declines them)."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the first decode row count past the boundary's multicast finalize (49), shared added",
            spec=dict(tokens=49, **_M3),
        ),
        Cell(
            why="the widest decode step (48 requests x 4 verify rows), shared added",
            spec=dict(tokens=192, **_M3),
        ),
        Cell(
            why="a prefill chunk, some routes dropped (-1)",
            spec=dict(tokens=2048, dropped=True, **_M3),
        ),
    )

    note = """
    Bit for bit: with bf16 weights every product is exact in fp32, so the kernel's fused multiply-adds and the
    reference's sequential sum in k order round identically.
    """

    def __call__(
        self,
        fc2: torch.Tensor,
        weights: torch.Tensor,
        idx: torch.Tensor,
        shared: Optional[torch.Tensor],
    ) -> torch.Tensor:
        out = _finalize(fc2, weights, idx, shared)
        if out is None:
            raise RuntimeError(
                f"the routed experts' unfinalized output at {weights.shape[0]} rows is not the trtllm-gen layout"
            )
        return out

    def reference(
        self,
        fc2: torch.Tensor,
        weights: torch.Tensor,
        idx: torch.Tensor,
        shared: Optional[torch.Tensor],
    ) -> torch.Tensor:
        tokens, topk = weights.shape
        acc = torch.zeros(tokens, fc2.shape[1], dtype=torch.float32, device=fc2.device)
        for k in range(topk):
            p = idx[:, k].long()
            valid = (p >= 0)[:, None]
            rows = fc2[p.clamp(min=0)].float()
            acc = torch.where(valid, acc + weights[:, k : k + 1].float() * rows, acc)
        out = acc.to(torch.bfloat16)
        if shared is None:
            return out
        return (shared.float() + out.float()).to(torch.bfloat16)

    def is_valid(
        self,
        fc2: torch.Tensor,
        weights: torch.Tensor,
        idx: torch.Tensor,
        shared: Optional[torch.Tensor],
    ) -> None:
        if idx.numel() and not torch.cuda.is_current_stream_capturing():
            assert int(idx.max()) < fc2.shape[0], (
                "a permuted index past the FC2 rows (read out of bounds)"
            )


m3_moe_finalize = M3MoeFinalize()
