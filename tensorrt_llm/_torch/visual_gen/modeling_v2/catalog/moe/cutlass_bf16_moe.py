# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.fused_moe
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.utils import ActivationType


class CutlassBf16MoE(OpWrapper):
    """Weighted sum of BF16 biased-SwiGLU experts, on one GPU, from expert ids and FP32 scores.

    Expert ``e`` computes ``down[e] @ (gate * sigmoid(alpha[e] * gate) * (up + beta[e]))`` with
    ``gate`` clamped above at ``limit[e]`` and ``up`` clamped to ``[-limit[e], limit[e]]``.
    ``up_gate`` is [E, 2 * inter, hidden] with the up rows first and ``down`` is [E, hidden, inter].
    The runner, which all calls share, keeps one workspace per device and stream until
    ``MoERunner.clear_all_workspaces()``. It grows with ``rows * top_k * inter``.
    """

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(
            "Many small experts with an expanding FFN and their own activation constants",
            dict(rows=1024, experts=256, hidden=256, inter=1280, top_k=6),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_gate: torch.Tensor,
        down: torch.Tensor,
        *,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        limit: torch.Tensor,
        tune_max_num_tokens: int,
    ) -> torch.Tensor:
        return torch.ops.trtllm.fused_moe(
            x,
            expert_ids,
            scores,
            up_gate,
            None,
            down,
            None,
            torch.bfloat16,
            quant_scales=[],
            swiglu_alpha=alpha,
            swiglu_beta=beta,
            swiglu_limit=limit,
            activation_type=int(ActivationType.SwigluBias),
            # The fused finalize accumulates in BF16 and its order changes from run to run.
            use_fused_finalize=False,
            tune_max_num_tokens=tune_max_num_tokens,
        )[0]

    def reference(
        self, x, expert_ids, scores, up_gate, down, *, alpha, beta, limit, tune_max_num_tokens
    ):
        """FP32 sum with one final rounding. ``tune_max_num_tokens`` does not change the result."""
        out = torch.zeros_like(x, dtype=torch.float32)
        with true_fp32_matmul():
            for expert in range(down.shape[0]):
                rows, picks = (expert_ids == expert).nonzero(as_tuple=True)
                up, gate = (x[rows].float() @ up_gate[expert].float().T).chunk(2, dim=-1)
                gate = gate.clamp(max=limit[expert])
                up = up.clamp(-limit[expert], limit[expert]) + beta[expert]
                hidden = gate * torch.sigmoid(alpha[expert] * gate) * up
                values = hidden @ down[expert].float().T
                out.index_add_(0, rows, values * scores[rows, picks, None])
        return out.to(x.dtype)

    def is_valid(
        self, x, expert_ids, scores, up_gate, down, *, alpha, beta, limit, tune_max_num_tokens
    ):
        experts, hidden, inter = down.shape
        assert x.dtype == up_gate.dtype == down.dtype == torch.bfloat16
        assert x.shape == (scores.shape[0], hidden) and x.is_contiguous()
        assert up_gate.shape == (experts, 2 * inter, hidden)
        assert expert_ids.dtype == torch.int32 and scores.dtype == torch.float32
        assert alpha.shape == beta.shape == limit.shape == (experts,)


cutlass_bf16_moe = CutlassBf16MoE()
