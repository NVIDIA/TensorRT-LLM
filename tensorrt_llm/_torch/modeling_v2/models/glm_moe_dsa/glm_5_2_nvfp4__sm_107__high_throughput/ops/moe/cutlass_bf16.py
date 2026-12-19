# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 SwiGLU experts between GLM's EP dispatch and combine."""

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.fused_moe
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul


class CutlassBf16MoE(OpWrapper):
    """Compute this rank's weighted partials from global expert ids and FP32 scores."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="DEP16 MTP: gathered rows, including rows owned entirely by other ranks",
            spec=dict(ep_size=16, ep_rank=3, rows=17, alltoall=False),
        ),
        Cell(
            why="DEP4 MTP: write the one-sided combine payload directly into the workspace",
            spec=dict(ep_size=4, ep_rank=1, rows=8, alltoall=True),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        scores: torch.Tensor,
        w3_w1: torch.Tensor,
        w2: torch.Tensor,
        *,
        ep_size: int,
        ep_rank: int,
        use_fused_finalize: bool,
        tune_max_num_tokens: int,
        tuner_num_tokens: int | None,
        top_k: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # All-to-all changes both the number of rows and, for expert-major dispatch,
        # the number of picks per row. The autotuner keys on the original batch.
        result = torch.ops.trtllm.fused_moe(
            x,
            ids,
            scores,
            w3_w1,
            None,
            w2,
            None,
            torch.bfloat16,
            quant_scales=[],
            ep_size=ep_size,
            ep_rank=ep_rank,
            enable_alltoall=tuner_num_tokens is not None,
            use_fused_finalize=use_fused_finalize,
            tune_max_num_tokens=tune_max_num_tokens,
            tuner_num_tokens=tuner_num_tokens,
            tuner_top_k=top_k if tuner_num_tokens is not None else None,
            unpadded_hidden_size=x.shape[1],
            out_tensor=out,
        )
        # The op returns an empty list when it writes a caller-owned tensor.
        return out if out is not None else result[0]

    def is_valid(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        scores: torch.Tensor,
        w3_w1: torch.Tensor,
        w2: torch.Tensor,
        *,
        ep_size: int,
        ep_rank: int,
        use_fused_finalize: bool,
        tune_max_num_tokens: int,
        tuner_num_tokens: int | None,
        top_k: int,
        out: torch.Tensor | None = None,
    ) -> None:
        # CUTLASS derives the row stride of both input and FC1 from FC2's output width.
        assert x.shape[1] == w3_w1.shape[2] == w2.shape[1], "inconsistent hidden widths"
        assert x.dtype == w3_w1.dtype == w2.dtype == torch.bfloat16, "expected BF16 operands"

    def reference(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        scores: torch.Tensor,
        w3_w1: torch.Tensor,
        w2: torch.Tensor,
        *,
        ep_size: int,
        ep_rank: int,
        use_fused_finalize: bool,
        tune_max_num_tokens: int,
        tuner_num_tokens: int | None,
        top_k: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Only local experts contribute. Transport, fusion and tuning do not change the sum."""
        partial = torch.zeros_like(x, dtype=torch.float32)
        with true_fp32_matmul():
            for slot in range(len(w2)):
                rows, picks = (ids == ep_rank * len(w2) + slot).nonzero(as_tuple=True)
                if rows.numel() == 0:
                    continue
                up, gate = w3_w1[slot].float().chunk(2)
                tokens = x[rows].float()
                activated = F.silu(tokens @ gate.T) * (tokens @ up.T)
                values = activated @ w2[slot].float().T
                partial.index_add_(0, rows, values * scores[rows, picks, None])
        if out is not None:
            return out.copy_(partial)
        return partial.to(x.dtype)


cutlass_bf16_moe = CutlassBf16MoE()
