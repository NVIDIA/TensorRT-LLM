# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V2 op boundaries for token-sharded FP8 projection collectives.

The caller owns the TP plan and symmetric-memory workspaces. These stateless entries
reuse the shared V1/V2 transport primitives without importing a V1 model adapter.
"""

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm.quantization.utils.fp8_utils import unpack_col_major_tma_aligned_packed_tensor

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_tp import TokenShardedTP

__all__ = ["token_sharded_fp8_gather_gemm", "token_sharded_fp8_gemm_reduce_scatter"]


def _reference_gemm(x, weight, weight_scale, bias):
    """Round BF16 activations in 1x128 blocks and accumulate the FP8 projection in FP32."""
    n, k = weight.shape
    blocks = x.float().reshape(-1, k // 128, 128)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10)
    scale = torch.ceil(torch.log2(amax / 448)).exp2()
    rounded = ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).reshape(-1, k)
    scales = unpack_col_major_tma_aligned_packed_tensor(weight_scale, n, k // 128)
    w = weight.float() * scales.repeat_interleave(128, dim=1)
    with true_fp32_matmul():
        y = (rounded @ w.t()).to(torch.bfloat16)
    return y if bias is None else y + bias


class TokenShardedFp8GatherGemm(OpWrapper):
    """Gather BF16 rows through CE as FP8 blocks and multiply packed FP8 weights."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (Cell("Four ranks, FP8 block scale gather", dict(ranks=4, rows=256, k=512)),)

    def can_use(
        self, tp: "TokenShardedTP", x: torch.Tensor, *, eligible: bool, low_m_limit: int
    ) -> bool:
        # The native projection selects 1x32 activation scales for small GEMMs.
        return (
            eligible
            and x.dtype == torch.bfloat16
            and tp.effective_gather_mode == "copy_engine"
            and tp.plan.num_tokens > low_m_limit
        )

    def __call__(
        self,
        tp: "TokenShardedTP",
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        return tp.fp8_ce_gather_gemm(x, weight, weight_scale, bias)

    def reference(self, tp, x, weight, weight_scale, bias):
        gathered = tp.all_gather(x.reshape(tp.plan.local_rows, -1))
        return _reference_gemm(gathered, weight, weight_scale, bias)


class TokenShardedFp8GemmReduceScatter(OpWrapper):
    """Multiply packed FP8 weights and send BF16 partial rows through CE."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (Cell("Four ranks, FP8 block scale reduce-scatter", dict(ranks=4, rows=256, k=512)),)

    def can_use(
        self,
        tp: "TokenShardedTP",
        x: torch.Tensor,
        *,
        eligible: bool,
        low_m_limit: int,
    ) -> bool:
        return (
            eligible
            and x.dtype == torch.bfloat16
            and tp.effective_reduce_scatter_mode == "copy_engine"
            and (tp.reduce_scatter_mode == "copy_engine" or tp.plan.local_rows >= 8192)
            and x.numel() // x.shape[-1] > low_m_limit
        )

    def __call__(
        self,
        tp: "TokenShardedTP",
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        return tp.fp8_ce_gemm_reduce_scatter(x, weight, weight_scale, bias)

    def reference(self, tp, x, weight, weight_scale, bias):
        partial = _reference_gemm(x, weight, weight_scale, bias if tp.tp_rank == 0 else None)
        return tp.reduce_scatter(partial.float()).to(torch.bfloat16)


token_sharded_fp8_gather_gemm = TokenShardedFp8GatherGemm()
token_sharded_fp8_gemm_reduce_scatter = TokenShardedFp8GemmReduceScatter()
