# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routed experts' finalize (+ the shared expert) from the TRTLLM-Gen runner's unfinalized parts
(TP2W_MOE_FINALIZE): the family's native ``minimax_m31_moe_finalize`` at its work split by rows (NATIVE_FINALIZE), the
family's Triton ``m3_moe_finalize`` on operands the native op does not take. Both are the runner's finalize order bit
for bit."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.utils import is_torch_compiling

from ....kernels.m3_moe_finalize import m3_moe_finalize
from ....native import family_ops

#: The native op's work split by rows: (128, 1) up to this many rows, (96, 2) above, (64, 2) from
#: ``NATIVE_FINALIZE_WIDE_MIN_ROWS`` rows with the shared add.
NATIVE_FINALIZE_NARROW_MAX_ROWS = 224  # capacity: measured: the (128, 1) split's rows
NATIVE_FINALIZE_WIDE_MIN_ROWS = (
    2048  # capacity: measured: the (64, 2) split's first rows (with shared)
)


def native_finalize_cfg(rows: int, shared: bool) -> int:
    """The native op's work-split table entry at ``rows`` rows."""
    if rows <= NATIVE_FINALIZE_NARROW_MAX_ROWS:
        return 3
    return 4 if rows >= NATIVE_FINALIZE_WIDE_MIN_ROWS and shared else 6


def native_takes(fc2, scales, perm, shared) -> bool:
    """Whether the native op takes these operands (its layout and alignment contract, outside torch.compile, on a
    build that carries it)."""
    return not (
        is_torch_compiling()
        or getattr(family_ops(), "minimax_m31_moe_finalize", None) is None
        or fc2.dim() != 2
        or fc2.dtype != torch.bfloat16
        or fc2.stride(1) != 1
        or fc2.shape[1] % 8 != 0
        or fc2.stride(0) % 8 != 0
        or fc2.data_ptr() % 16 != 0
        or not scales.is_contiguous()
        or not perm.is_contiguous()
        or (shared is not None and (not shared.is_contiguous() or shared.data_ptr() % 16 != 0))
    )


class M31MoeFinalize(OpWrapper):
    """BF16 [rows, H] = sum_k ``scales[:, k] * fc2[perm[:, k]]`` (in k order, skipping ``perm == -1``, one BF16
    rounding) + ``shared``: the runner's finalize and ``shared.add_(routed)``. ``scales`` [rows, top_k] bf16 and
    ``perm`` [rows, top_k] int32 are the runner's expert weights and expanded-to-permuted index. The native op runs
    where it takes the operands (``native_takes``) at ``native_finalize_cfg``'s split, else the Triton kernel.
    Returns the new [rows, H] tensor, or None when neither takes the operands."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the first wide decode step past the MC finalize's 48 rows (a K7 7-request verify): split (128, 1)",
            spec=dict(rows=49, top_k=4, hidden=6144),
        ),
        Cell(
            why="the (128, 1) split's last rows (the fused MoE tail's widest step)",
            spec=dict(rows=224, top_k=4, hidden=6144),
        ),
        Cell(
            why="the (96, 2) split's first rows: a 28-request DSpark verify",
            spec=dict(rows=225, top_k=4, hidden=6144),
        ),
        Cell(
            why="a prefill chunk of 2048 rows with the shared add: split (64, 2)",
            spec=dict(rows=2048, top_k=4, hidden=6144),
        ),
    )

    note = """
    Bit for bit the runner's finalize order: every product is one bf16 x bf16 multiply into an fp32 sum in k order and
    one rounding; the test holds both kernels to the reference with ``torch.equal`` (bit-identity is the contract).
    """

    def __call__(
        self,
        fc2: torch.Tensor,
        scales: torch.Tensor,
        perm: torch.Tensor,
        shared: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if native_takes(fc2, scales, perm, shared):
            cfg = native_finalize_cfg(int(scales.shape[0]), shared is not None)
            return family_ops().minimax_m31_moe_finalize(fc2, scales, perm, shared, cfg)
        return m3_moe_finalize(fc2, scales, perm, shared)

    def reference(
        self,
        fc2: torch.Tensor,
        scales: torch.Tensor,
        perm: torch.Tensor,
        shared: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """The runner's order in fp32: acc = 0; acc += w_k * fc2[perm_k] for k in order (perm_k = -1 skipped); one
        BF16 rounding; then the shared add in BF16 (``shared.add_(routed)``)."""
        rows, top_k = scales.shape
        acc = torch.zeros((rows, fc2.shape[1]), dtype=torch.float32, device=fc2.device)
        for k in range(top_k):
            valid = (perm[:, k] >= 0).unsqueeze(1)
            x = fc2[perm[:, k].clamp(min=0).long()].float()
            acc = torch.where(valid, acc + scales[:, k : k + 1].float() * x, acc)
        routed = acc.to(torch.bfloat16)
        return routed if shared is None else shared.clone().add_(routed)

    def is_valid(
        self,
        fc2: torch.Tensor,
        scales: torch.Tensor,
        perm: torch.Tensor,
        shared: Optional[torch.Tensor],
    ) -> None:
        assert perm.shape == scales.shape and perm.dtype == torch.int32, (
            "perm must be int32 [rows, top_k] like scales"
        )
        assert bool((perm < fc2.shape[0]).all()), "an index runs past the runner's FC2 rows"


m31_moe_finalize = M31MoeFinalize()
