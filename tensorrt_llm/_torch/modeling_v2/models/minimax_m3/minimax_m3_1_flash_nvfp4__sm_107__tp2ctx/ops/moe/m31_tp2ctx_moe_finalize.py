# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP2CTX_GEN_FINALIZE: the routed experts' finalize and the shared expert's add from the TRTLLM-gen runner's
unfinalized parts, in one kernel, into a new tensor or (TP2CTX_SP_ADDOUT) into the sequence-parallel boundary's slot."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2._native import NoTarget
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels import (
    m31_moe_finalize_out as _finalize_out,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

__all__ = ["m31_tp2ctx_moe_finalize"]

#: The family's native finalize, resolved once at import; a build without it does not carry this target.
_NATIVE_FINALIZE = getattr(family_ops(), "minimax_m31_moe_finalize", None)
if _NATIVE_FINALIZE is None:
    raise NoTarget(
        "MiniMax-M3.1-Flash tp2ctx: this build carries the target without minimax_m31_moe_finalize"
    )


class M31Tp2ctxMoeFinalize(OpWrapper):
    """BF16 [rows, H] = sum_k ``weights[:, k] * fc2[idx[:, k]]`` (in k order, ``idx == -1`` skipped, fp32
    accumulation and one BF16 rounding) + ``shared`` (one more rounding): the runner's finalize followed by
    ``shared.add_(routed)``. ``fc2`` [P, H] bf16 are the runner's permuted FC2 rows, ``weights`` [rows, top_k] its
    expert weights and ``idx`` [rows, top_k] int32 the expanded-to-permuted index; ``cfg`` the kernel's work-split
    table entry.

    Kernel by output: with ``out`` (the SP boundary's input slot) the same kernel source built by NVRTC with the output
    pointer given (``kernels/m31_moe_finalize_out``) writes into it when it takes the operands; otherwise, and without
    ``out``, the family's native ``minimax_m31_moe_finalize`` writes a new tensor. Returns the tensor written (``out``
    or the new one); both kernels write the same bits.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a 2048-row prefill chunk of the TEP2 expert shard (top-4), new tensor",
            spec=dict(rows=2048, top_k=4, hidden=6144, into_slot=False),
        ),
        Cell(
            why="an 8192-row prefill chunk, new tensor (the capture / non-SP steps)",
            spec=dict(rows=8192, top_k=4, hidden=6144, into_slot=False),
        ),
        Cell(
            why="an 8192-row step in the sequence-parallel band: into the SP slot (TP2CTX_SP_ADDOUT)",
            spec=dict(rows=8192, top_k=4, hidden=6144, into_slot=True),
        ),
    )

    note = """
    The products of BF16 weights and BF16 rows are exact in fp32, so the kernel's fma chain and the reference's
    multiply-then-add agree: bit identity with the reference is the contract (both kernels).
    """

    def __call__(
        self,
        fc2: torch.Tensor,
        weights: torch.Tensor,
        idx: torch.Tensor,
        shared: Optional[torch.Tensor],
        out: Optional[torch.Tensor],
        cfg: int,
    ) -> torch.Tensor:
        if (
            out is not None
            and _finalize_out.outside_contract(fc2, weights, idx, shared, out, cfg) is None
            and _finalize_out.finalize_into(fc2, weights, idx, shared, out, cfg)
        ):
            return out
        return _NATIVE_FINALIZE(fc2, weights, idx, shared, cfg)

    def reference(
        self,
        fc2: torch.Tensor,
        weights: torch.Tensor,
        idx: torch.Tensor,
        shared: Optional[torch.Tensor],
        out: Optional[torch.Tensor],
        cfg: int,
    ) -> torch.Tensor:
        """The runner's order in fp32, one BF16 rounding, then the shared add in BF16; ``out`` and ``cfg`` (where and
        how the work is split) do not change it."""
        rows, top_k = weights.shape
        acc = torch.zeros((rows, fc2.shape[1]), dtype=torch.float32, device=fc2.device)
        for k in range(top_k):
            valid = (idx[:, k] >= 0).unsqueeze(1)
            x = fc2[idx[:, k].clamp(min=0).long()].float()
            acc = torch.where(valid, acc + weights[:, k : k + 1].float() * x, acc)
        routed = acc.to(torch.bfloat16)
        return routed if shared is None else shared.clone().add_(routed)

    def is_valid(
        self,
        fc2: torch.Tensor,
        weights: torch.Tensor,
        idx: torch.Tensor,
        shared: Optional[torch.Tensor],
        out: Optional[torch.Tensor],
        cfg: int,
    ) -> None:
        assert idx.shape == weights.shape and idx.dtype == torch.int32, (
            "idx must be int32 [rows, top_k] like weights"
        )
        assert bool((idx < fc2.shape[0]).all()), "an index runs past the runner's FC2 rows"


m31_tp2ctx_moe_finalize = M31Tp2ctxMoeFinalize()
