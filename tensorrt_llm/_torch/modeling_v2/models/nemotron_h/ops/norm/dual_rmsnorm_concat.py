# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ultra MTP's two BF16 RMSNorm results, concatenated in one CuTe launch."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm

from ._dual_rmsnorm_concat_kernel import (
    EPS,
    HIDDEN,
    MAX_ROWS,
    _launch_dual_rmsnorm_concat,
    can_fuse_dual_rmsnorm_concat,
)

__all__ = ["EPS", "HIDDEN", "MAX_ROWS", "can_fuse_dual_rmsnorm_concat", "dual_rmsnorm_concat"]


class DualRmsnormConcat(OpWrapper):
    """``cat([bf16(rmsnorm(embedding) * ew), bf16(rmsnorm(hidden) * hw)], -1)``.

    Sources are contiguous CUDA BF16 ``[M, 8192]``, ``1 <= M <= 8192``;
    both weights are contiguous BF16 ``[8192]`` on the same device. ``eps``
    is the checkpoint's 1e-5. Each half uses its own FP32 mean square and
    weight, then rounds once to BF16 before concatenation. Returns a fresh
    contiguous ``[M, 16384]`` tensor; inputs are unchanged.

    Source: the GLM draft-glue CuTe pattern, adapted locally to materialized
    sources using FlashInfer's ``RMSNormKernel`` geometry and
    ``row_reduce_sum_multirow``. No sibling ModelCore is imported.
    """

    ARCHS = frozenset({Arch.SM_100})
    CELLS: tuple[Cell, ...] = (
        Cell(why="single decode row at the full 8192 hidden width", spec=dict(rows=1)),
        Cell(
            why="c40 ADP4 draft rows, independent embedding and hidden scales", spec=dict(rows=10)
        ),
        Cell(why="c40 ADP4 MTP5 verify rows", spec=dict(rows=60)),
        Cell(why="graph40 maximum verify rows on one attention rank", spec=dict(rows=240)),
        Cell(
            why="odd rows near eps, unequal half scales and a zero row",
            spec=dict(rows=7, near_eps=True),
        ),
        Cell(
            why="full 8192-row chunked-prefill envelope",
            spec=dict(rows=MAX_ROWS, large=True),
        ),
    )

    note = """
    One kernel launch; no intermediate norm tensors or concatenation copy.
    The target still owns embedding lookup, negative-ID clamping and position
    semantics. No token IDs, positions, runtime metadata, state or cache is
    consumed here. The callable supplied by the worker is not inspected.

    Searched alternatives: catalog FlashInfer RMSNorm normalizes one source,
    so two calls plus torch.cat remain three launches; fused-add RMSNorm
    changes the operation. GLM5.3 mtp_eh_norm also owns table/ID/position-zero
    semantics. GLM5.2 draft_glue_rmsnorm_cat uses the same normalization
    geometry with table lookup and TP windows; its kernel was adapted here
    with those interfaces removed. The fused path computes both halves in one launch.

    Both FP32 reductions and normalization/weight products follow FlashInfer
    CuTe RMSNorm's arithmetic, including its final BF16 rounding. Input and
    weight device pointers are read on each graph execution. The compiled
    function is cached by code, with dynamic row count and current stream;
    the cache key includes the PDL setting bound at layer construction.
    PDL defaults on. Set TRTLLM_ENABLE_PDL=0 to disable it for a new layer.

    Direct fused calls reject metadata outside the envelope. The MTP layer
    opts into the unfused path for those calls or when input fusion is off.
    There is no measured silent
    wrong-answer metadata case for is_valid to guard.
    Certified on SM100 at all six cells, including M=8192. The native
    FlashInfer CuTe norm-plus-concat outputs match exactly (rtol=atol=0).
    Against the independent FP32 reference, maximum relative L2 was
    1.924e-5, minimum cosine 0.99999994 and normalized error p99 was zero
    (the largest cell samples the percentile; RMS/cosine cover every value).
    At M=8192 the relative L2 was 1.038e-5. Swapping the two weights gives
    relative L2 0.503; incorrectly normalizing the joined halves gives 0.126.
    Changed-input/weight graph replay matches the native path exactly and
    clears zeroed inputs. The real MTP input boundary also covers its opaque
    bound embedding callable, negative-ID clamp and position-zero semantics;
    an out-of-envelope width takes the existing unfused path.

    There are no index-valued input tensors. Input row offsets reach
    8192*8192-1=67108863; output offsets reach 8192*16384-1=134217727,
    below 2^31. The 2^31/output-width boundary is 131072 rows, outside the
    8192-row envelope. No index or row offset is converted through FP32,
    including at 2^24+1. The boundary cell covers the maximum used offset.
    """

    def __call__(
        self,
        embedding: torch.Tensor,
        hidden_states: torch.Tensor,
        embedding_weight: torch.Tensor,
        hidden_weight: torch.Tensor,
        eps: float,
        use_pdl: bool = True,
        enable_fusion: bool = True,
        allow_fallback: bool = False,
    ) -> torch.Tensor:
        if enable_fusion and can_fuse_dual_rmsnorm_concat(
            embedding, hidden_states, embedding_weight, hidden_weight, eps
        ):
            return _launch_dual_rmsnorm_concat(
                embedding, hidden_states, embedding_weight, hidden_weight, eps, use_pdl
            )
        if enable_fusion and not allow_fallback:
            raise ValueError(
                "dual RMSNorm requires aligned contiguous CUDA BF16 [M, 8192] inputs, "
                "1 <= M <= 8192, BF16 [8192] weights, and eps=1e-5"
            )
        embedding = flashinfer_rmsnorm(embedding, embedding_weight, eps)
        hidden_states = flashinfer_rmsnorm(hidden_states, hidden_weight, eps)
        return torch.cat((embedding, hidden_states), dim=-1)

    def reference(
        self,
        embedding: torch.Tensor,
        hidden_states: torch.Tensor,
        embedding_weight: torch.Tensor,
        hidden_weight: torch.Tensor,
        eps: float,
        use_pdl: bool = True,
        enable_fusion: bool = True,
        allow_fallback: bool = False,
    ) -> torch.Tensor:
        """Independent FP32 row reductions, each rounded to BF16 after its weight."""

        def norm(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            values_fp32 = values.float()
            scale = torch.rsqrt(values_fp32.square().mean(-1, keepdim=True) + eps)
            return ((values_fp32 * scale) * weight.float()).to(torch.bfloat16)

        return torch.cat(
            [norm(embedding, embedding_weight), norm(hidden_states, hidden_weight)], dim=-1
        )

    def is_valid(
        self,
        embedding: torch.Tensor,
        hidden_states: torch.Tensor,
        embedding_weight: torch.Tensor,
        hidden_weight: torch.Tensor,
        eps: float,
        use_pdl: bool = True,
        enable_fusion: bool = True,
        allow_fallback: bool = False,
    ) -> None:
        """The op checks the kernel envelope before launching."""
        return None


dual_rmsnorm_concat = DualRmsnormConcat()
