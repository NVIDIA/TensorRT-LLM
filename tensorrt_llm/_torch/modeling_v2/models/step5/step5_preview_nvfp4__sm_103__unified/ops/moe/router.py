# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-5's sigmoid router, including selection-only correction bias."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op

from ...kernels.step5_router_topk_cute import Step5RouterTopkRuntime
from ..linear import step5_bf16_mm


class RouteExperts(OpWrapper):
    """Compute top-k global expert IDs, then normalize their unbiased sigmoid weights."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("small decode, both GEMV and tensor core row groups", dict(rows=(1, 4, 8, 16))),
        Cell("wide decode up to the last fused gate batch", dict(rows=(32, 64))),
        Cell("separate logits with BF16 or FP32 top-k output", dict(rows=(65,))),
        Cell("tied scores must preserve increasing expert ID", dict(rows=(4,), ties=True)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        router: torch.Tensor,
        router_nk: torch.Tensor | None,
        bias: torch.Tensor,
        top_k: int,
        scale: float,
        runtime: Step5RouterTopkRuntime | None,
        out_bf16: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            runtime is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and router_nk is not None
            and 1 <= x.shape[0] <= runtime.max_tokens
        ):
            ids, weights = runtime(
                x, router_nk, bias, top_k=top_k, routed_scaling_factor=scale, out_bf16=out_bf16
            )
            return weights, ids
        logits = (
            step5_bf16_mm(x, router, torch.float32)
            if x.is_cuda
            else cublas_mm(x, router, None, torch.float32)
        )
        if (
            out_bf16
            and runtime is not None
            and runtime.v2 is not None
            and runtime.max_tokens < x.shape[0] <= 256
            and top_k == 8
            and scale == 3.0
            and logits.is_cuda
            and logits.dtype == torch.float32
            and logits.is_contiguous()
            and bias is not None
            and bias.dtype == torch.float32
            and bias.is_contiguous()
        ):
            return runtime.v2.topk_bf16(logits, bias, scale)
        # Step-5 selects over all experts in one group.
        weights, ids = noaux_tc_op(logits, bias, 1, 1, top_k, scale)
        return (weights.to(torch.bfloat16) if out_bf16 else weights), ids

    def is_valid(self, x, router, router_nk, bias, top_k, scale, runtime, out_bf16):
        assert x.ndim == 2 and x.dtype == router.dtype == torch.bfloat16
        assert router.shape == (x.shape[1], bias.numel())
        assert bias.dtype == torch.float32 and bias.ndim == 1 and bias.is_contiguous()
        assert x.is_cuda and x.device == router.device == bias.device
        assert 0 < top_k <= bias.numel()
        if runtime is not None and router_nk is not None and x.shape[0] <= runtime.max_tokens:
            assert x.shape[1] == runtime.k_extent and bias.numel() == runtime.num_experts
            assert top_k <= runtime.max_top_k
            assert x.is_contiguous() and router_nk.is_contiguous()
            assert router_nk.device == x.device and router_nk.dtype == torch.bfloat16
            assert router_nk.shape == router.t().shape
            assert torch.equal(router_nk, router.t()), "decode and prefill router weights differ"

    def reference(self, x, router, router_nk, bias, top_k, scale, runtime, out_bf16):
        with true_fp32_matmul():
            logits = x.float() @ router.float()
        weights, ids = noaux_tc_op.reference(logits, bias, 1, 1, top_k, scale)
        return (weights.bfloat16() if out_bf16 else weights), ids


route_experts = RouteExperts()
