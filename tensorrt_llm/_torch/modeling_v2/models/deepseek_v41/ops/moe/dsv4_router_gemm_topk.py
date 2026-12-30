# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The prefill MoE router of SM107 in one launch (`kernels/rubin/router_gemm_topk.py`: the BF16 router GEMM with the
sqrt-softplus top-k in its epilogue): ids and weights bitwise `dsv4_route` of `cublas_mm`'s FP32 logits."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

# Rows from which the fused router replaces the pair (a context step's token count).
MIN_ROWS = 8192


def dsv4_router_gemm_topk_min_rows(device, hidden: int, experts: int, top_k: int) -> Optional[int]:
    """The rows from which a model's router runs fused on `device` (a load-time boundary), or None: SM107 with the Rubin
    CuTe DSL, at the router shapes the kernel serves (bf16 `[experts, hidden]`, FP32 routing weights)."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(device) != (10, 7):
        return None
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    if not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
        return None
    from tensorrt_llm._torch.kernels.rubin import router_gemm_topk

    return MIN_ROWS if router_gemm_topk.serves(hidden, experts, top_k) else None


class Dsv4RouterGemmTopk(OpWrapper):
    """`(ids int32 [n, top_k], weights fp32 [n, top_k])`: `dsv4_route` of the FP32 logits of bf16 `x @ weight.T`, in
    one launch (`selection_bias` picks; the scores, normalized and scaled by `routed_scaling_factor`, weigh)."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(why="dep2 SM107: the smallest step it takes, 8192 rows, 384 experts top-6 at H 5120",
             spec=dict(n=8192, hidden=5120, experts=384, top_k=6, scale=2.5)),
        Cell(why="dep2 SM107: a 32K-row context pass", spec=dict(n=32768, hidden=5120, experts=384, top_k=6,
                                                                  scale=2.5)),
        Cell(why="dep2 SM107: a 48K chunked-prefill pass (rows past a 128 multiple)",
             spec=dict(n=49000, hidden=5120, experts=384, top_k=6, scale=2.5)),
    )  # fmt: skip
    note = """
Bitwise `dsv4_route(cublas_mm(x, weight.t(), fp32), ...)` with FP32 weights (the pair the dep2 target runs below
MIN_ROWS): the GEMM sums K in order as cuBLAS does from ~1K rows (no split K), and the epilogue's keys, tie-break and
weight sum are `dsv4_route`'s. Against `reference` (fp32 logits of the bf16 operands) the logits differ by fp32
summation order only.
"""

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, selection_bias: torch.Tensor, top_k: int,
        routed_scaling_factor: float,
    ) -> tuple:  # fmt: skip
        from tensorrt_llm._torch.kernels.rubin.router_gemm_topk import router_gemm_topk

        return router_gemm_topk(x, weight, selection_bias, top_k, routed_scaling_factor)

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, selection_bias: torch.Tensor, top_k: int,
        routed_scaling_factor: float,
    ) -> tuple:  # fmt: skip
        logits = x.float() @ weight.float().t()
        scores = torch.sqrt(F.softplus(logits))
        ids = torch.topk(scores + selection_bias, top_k, dim=-1)[1]
        w = torch.gather(scores, 1, ids)
        w = w / (torch.sum(w, dim=-1, keepdim=True) + 1e-20)
        return ids.to(torch.int32), (w * routed_scaling_factor).float()

    def is_valid(
        self, x: torch.Tensor, weight: torch.Tensor, selection_bias: torch.Tensor, top_k: int,
        routed_scaling_factor: float,
    ) -> None:  # fmt: skip
        from tensorrt_llm._torch.kernels.rubin.router_gemm_topk import applies

        assert (
            x.dtype == weight.dtype == torch.bfloat16
            and x.is_contiguous()
            and weight.is_contiguous()
        )
        assert x.dim() == 2 and weight.shape[1] == x.shape[1]
        assert selection_bias.dtype == torch.float32 and selection_bias.shape == (weight.shape[0],)
        assert applies(x, weight, top_k), (
            "the kernel serves H 5120, 384 experts, top-6, aligned rows"
        )


dsv4_router_gemm_topk = Dsv4RouterGemmTopk()
