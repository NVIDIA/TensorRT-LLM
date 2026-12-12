# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 routing from the router logits on the engine's portable gate kernel (`torch.ops.trtllm.gate_forward`).

The family's routing launches (`dsv4_route`, `dsv4_route_nvfp4_quant`) are SM100-family CuTe-DSL kernels; the engine's
`DeepSeekV4MoeRoutingMethod` routes with this plain CUDA kernel (one warp per row, no architecture-specific
instructions), which is what the built-in model runs on SM120.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

_EXPERTS, _TOP_K, _SCALE = (
    384,
    6,
    1.5,
)  # DeepSeek-V4.1-Flash's router: 384 experts, top-6, routed scaling 1.5


class Dsv4GateRoute(OpWrapper):
    """`(ids int32 [n, top_k], weights fp32 [n, top_k])` of the router logits, as the checkpoint routes (noaux_tc with
    one group): `scores = sqrt(softplus(logits))`, the `top_k` experts of `scores + selection_bias`, their unbiased
    `scores` normalised to sum 1 (`+ 1e-20`) and scaled by `routed_scaling_factor`. Ids are global expert ids; the
    weights are fp32, as the CUTLASS MoE takes them (`token_final_scales`).

    `logits` fp32 `[n, E]` (the router GEMM's output, `dsv4_router_logits`), `selection_bias` fp32 `[E]` (the
    checkpoint's `ffn.gate.bias`, stock's `e_score_correction_bias`). The kernel takes `E` in {256, 384} and
    `top_k == 6` and refuses anything else itself.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="one row: a one-request decode step",
            spec=dict(n=1, experts=_EXPERTS, top_k=_TOP_K, scale=_SCALE),
        ),
        Cell(
            why="three rows: a row count that does not fill the kernel's 4-warp block",
            spec=dict(n=3, experts=_EXPERTS, top_k=_TOP_K, scale=_SCALE),
        ),
        Cell(
            why="128 rows: the largest decode CUDA-graph size",
            spec=dict(n=128, experts=_EXPERTS, top_k=_TOP_K, scale=_SCALE),
        ),
        Cell(
            why="an 8192-row MoE chunk of a prefill step",
            spec=dict(n=8192, experts=_EXPERTS, top_k=_TOP_K, scale=_SCALE),
        ),
    )
    note = (
        "Experts picked from exactly tied biased scores may come out in a different order than torch.topk's (the "
        "test compares the picked sets and the weights of the same experts). softplus switches to the identity above "
        "20, as torch's does."
    )

    def __call__(
        self,
        logits: torch.Tensor,
        selection_bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
    ) -> tuple:
        n = logits.shape[0]
        weights = torch.empty(n, top_k, dtype=torch.float32, device=logits.device)
        ids = torch.empty(n, top_k, dtype=torch.int32, device=logits.device)
        none = torch.empty(0, dtype=torch.int32, device=logits.device)
        # not hashed: the bias picks, no input ids or token -> expert table
        torch.ops.trtllm.gate_forward(
            logits, selection_bias, none, none, weights, ids, top_k, routed_scaling_factor, False
        )
        return ids, weights

    def reference(
        self,
        logits: torch.Tensor,
        selection_bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
    ) -> tuple:
        scores = torch.sqrt(F.softplus(logits.double()))
        ids = torch.topk(scores + selection_bias.double(), top_k, dim=-1)[1]
        w = torch.gather(scores, 1, ids)
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * routed_scaling_factor
        return ids.to(torch.int32), w.float()

    def is_valid(
        self,
        logits: torch.Tensor,
        selection_bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
    ) -> None:
        # The kernel reads `logits` as dense rows of E and `selection_bias` as E contiguous floats without checking
        # either: a strided view or a short bias is read past its rows silently.
        assert logits.dim() == 2 and logits.is_contiguous(), "logits must be dense [n, E] rows"
        assert selection_bias.dtype == torch.float32 and selection_bias.is_contiguous()
        assert selection_bias.numel() == logits.shape[1], "one selection bias per expert"


dsv4_gate_route = Dsv4GateRoute()
