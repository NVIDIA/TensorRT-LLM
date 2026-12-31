# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persistent small-M NVFP4 FC1+SwiGLU+FC2 decode MoE engine (`moe_nvfp4_engine`)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.kernels.blackwell.moe_nvfp4_engine import MAX_LOCAL_EXPERTS, N_MAX
from tensorrt_llm._torch.kernels.blackwell.moe_nvfp4_engine import (
    moe_nvfp4_engine as _moe_nvfp4_engine,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.spec import MoEWeightLayout
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.trtllm_gen import (
    assert_trtllm_gen_nvfp4_weights_match_layout,
    build_trtllm_gen_nvfp4_launch_layout,
)
from tensorrt_llm._torch.moe.core.trtllm_gen.nvfp4 import (
    TrtllmGenNvfp4Weights,
    validate_trtllm_gen_nvfp4_packed_layout,
)
from tensorrt_llm._torch.utils import ActType_TrtllmGen

from .._op import Arch, Cell, OpWrapper
from .fp4_block_scale_moe_runner import quantize_nvfp4


class MoeNvfp4Engine(OpWrapper):
    """Single-launch persistent NVFP4 MoE decode engine (``FC1 -> SwiGLU -> NVFP4 -> FC2``).

    Executes pre-routed local experts on ``xq [m, H/2]``, ``xsf [m, H/16]`` (linear E4M3
    scales) and TRTLLM-Gen-shuffled NVFP4 weights ``w31 / w31_sf / w2 / w2_sf``, writing
    un-finalized permuted ``gemm2`` rows into ``out``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M=1 decode token, tile=16, n_max=16", spec=dict(m=1, tile=16, n_max=16, tile_k=256)
        ),
        Cell(
            why="M=8 decode batch, tile=32, n_max=32", spec=dict(m=8, tile=32, n_max=32, tile_k=256)
        ),
        Cell(
            why="M=32 decode batch, tile=64, n_max=64",
            spec=dict(m=32, tile=64, n_max=64, tile_k=256),
        ),
    )

    note = """
    Wraps ``tensorrt_llm._torch.kernels.blackwell.moe_nvfp4_engine.moe_nvfp4_engine``.
    Requires ``local_num_experts <= 128``, ``n_max in (16, 24, 32, 64)``, linear ``xsf``, and
    TRTLLM-Gen row-shuffled + 128x4-swizzled weights. Because the expert weights are shuffled and
    swizzled, ``reference`` raises ``NotImplementedError`` and the test computes the FP32
    reference from the unshuffled expert weights under ``true_fp32_matmul()``.
    """

    @staticmethod
    def weight_layout(hidden_size: int, intermediate_size: int) -> MoEWeightLayout:
        """Expected ``MoEWeightLayout`` (``trtllm_gen_nvfp4`` launch layout, SwiGLU, bias-free)."""
        return build_trtllm_gen_nvfp4_launch_layout(
            hidden_size,
            intermediate_size,
            act_type=ActType_TrtllmGen.SwiGlu,
            with_fc1_bias=False,
            with_fc2_bias=False,
        )

    def __call__(
        self,
        xq: torch.Tensor,
        xsf: torch.Tensor,
        p2t: torch.Tensor,
        cta_batch: torch.Tensor,
        cta_limit: torch.Tensor,
        num_ctas: torch.Tensor,
        w31: Optional[torch.Tensor],
        w31_sf: Optional[torch.Tensor],
        w2: Optional[torch.Tensor],
        w2_sf: Optional[torch.Tensor],
        scale_c: Optional[torch.Tensor],
        alpha1: Optional[torch.Tensor],
        alpha2: Optional[torch.Tensor],
        h: torch.Tensor,
        hsf: torch.Tensor,
        out: torch.Tensor,
        state: torch.Tensor,
        *,
        tile: int,
        n_max: int,
        tile_k: int,
        release_after_wait: bool = False,
        spare_sms: int = 0,
        candidates: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None,
        e2p: Optional[torch.Tensor] = None,
        num_padded: Optional[torch.Tensor] = None,
        local_start: int = 0,
        weights: Optional[TrtllmGenNvfp4Weights] = None,
    ) -> torch.Tensor:
        if weights is not None:
            w31 = weights.fc1_weight
            w31_sf = weights.fc1_weight_scale.view(torch.uint8)
            w2 = weights.fc2_weight
            w2_sf = weights.fc2_weight_scale.view(torch.uint8)
            scale_c = weights.fc1_scale_c
            alpha1 = weights.fc1_alpha
            alpha2 = weights.fc2_alpha
        assert (
            w31 is not None
            and w31_sf is not None
            and w2 is not None
            and w2_sf is not None
            and scale_c is not None
            and alpha1 is not None
            and alpha2 is not None
        ), "NVFP4 expert weights/scales (or TrtllmGenNvfp4Weights bundle) are required"
        return _moe_nvfp4_engine(
            xq,
            xsf,
            p2t,
            cta_batch,
            cta_limit,
            num_ctas,
            w31,
            w31_sf,
            w2,
            w2_sf,
            scale_c,
            alpha1,
            alpha2,
            h,
            hsf,
            out,
            state,
            tile=tile,
            n_max=n_max,
            tile_k=tile_k,
            release_after_wait=release_after_wait,
            spare_sms=spare_sms,
            candidates=candidates,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            e2p=e2p,
            num_padded=num_padded,
            local_start=local_start,
        )

    def reference(
        self,
        x_deq: torch.Tensor,
        topk_ids: torch.Tensor,
        w31_deq: torch.Tensor,
        w2_deq: torch.Tensor,
        alpha1: torch.Tensor,
        scale_c: torch.Tensor,
        alpha2: torch.Tensor,
        e2p: torch.Tensor,
        local_start: int = 0,
    ) -> torch.Tensor:
        """Documented mirroring exception: takes unpacked/dequantized operands ``x_deq``,
        ``w31_deq [E, 2I, H]``, ``w2_deq [E, H, I]`` and compares per-token-slot rows."""
        inter_dim = w2_deq.shape[-1]
        num_tokens, top_k = topk_ids.shape
        out = torch.zeros(
            (int(e2p.max().item()) + 1, x_deq.shape[-1]), dtype=torch.float32, device=x_deq.device
        )
        for idx in torch.nonzero((e2p >= 0).flatten(), as_tuple=False).flatten().tolist():
            tok = idx // top_k
            exp = int(topk_ids.flatten()[idx]) - local_start
            p = int(e2p.flatten()[idx])
            fc1 = (x_deq[tok] @ w31_deq[exp].t()) * alpha1[exp]
            up, gate = fc1[:inter_dim], fc1[inter_dim:]
            inter = F.silu(gate) * up
            h_gs = float((scale_c[exp] / alpha1[exp]).item())
            act_q = quantize_nvfp4(inter.unsqueeze(0), h_gs).squeeze(0)
            out[p] = (act_q @ w2_deq[exp].t()) * alpha2[exp]
        return out

    def is_valid(
        self,
        xq: torch.Tensor,
        xsf: torch.Tensor,
        p2t: torch.Tensor,
        cta_batch: torch.Tensor,
        cta_limit: torch.Tensor,
        num_ctas: torch.Tensor,
        w31: Optional[torch.Tensor],
        w31_sf: Optional[torch.Tensor],
        w2: Optional[torch.Tensor],
        w2_sf: Optional[torch.Tensor],
        scale_c: Optional[torch.Tensor],
        alpha1: Optional[torch.Tensor],
        alpha2: Optional[torch.Tensor],
        h: torch.Tensor,
        hsf: torch.Tensor,
        out: torch.Tensor,
        state: torch.Tensor,
        *,
        tile: int,
        n_max: int,
        tile_k: int,
        release_after_wait: bool = False,
        spare_sms: int = 0,
        candidates: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None,
        e2p: Optional[torch.Tensor] = None,
        num_padded: Optional[torch.Tensor] = None,
        local_start: int = 0,
        weights: Optional[TrtllmGenNvfp4Weights] = None,
    ) -> None:
        del (
            p2t,
            cta_batch,
            cta_limit,
            num_ctas,
            h,
            hsf,
            state,
            tile,
            tile_k,
            release_after_wait,
            spare_sms,
            candidates,
            topk_ids,
            topk_weights,
            e2p,
            num_padded,
            local_start,
        )
        if weights is not None:
            bundle = weights
        else:
            assert (
                w31 is not None
                and w31_sf is not None
                and w2 is not None
                and w2_sf is not None
                and scale_c is not None
                and alpha1 is not None
                and alpha2 is not None
            ), "NVFP4 expert weights/scales (or TrtllmGenNvfp4Weights bundle) are required"
            assert w31_sf.dtype in (torch.uint8, torch.float8_e4m3fn)
            assert w2_sf.dtype in (torch.uint8, torch.float8_e4m3fn)
            bundle = TrtllmGenNvfp4Weights(
                fc1_weight=w31,
                fc1_weight_scale=w31_sf.view(torch.float8_e4m3fn),
                fc2_weight=w2,
                fc2_weight_scale=w2_sf.view(torch.float8_e4m3fn),
                fc1_alpha=alpha1,
                fc1_scale_c=scale_c,
                fc2_alpha=alpha2,
                hidden_size=int(w31.shape[-1]) * 2,
                intermediate_size_per_partition=int(w31.shape[1]) // 2,
            )
        validate_trtllm_gen_nvfp4_packed_layout(bundle, is_gated=True)
        expected_layout = MoeNvfp4Engine.weight_layout(
            int(bundle.fc1_weight.shape[-1]) * 2,
            bundle.intermediate_size_per_partition,
        )
        assert_trtllm_gen_nvfp4_weights_match_layout(bundle, expected_layout)
        e = bundle.local_num_experts
        half_h = bundle.fc1_weight.shape[-1]
        assert 0 < e <= MAX_LOCAL_EXPERTS, f"local experts must be <= {MAX_LOCAL_EXPERTS}, got {e}"
        assert n_max in N_MAX, f"n_max must be one of {N_MAX}, got {n_max}"
        assert (
            xq.dim() == 2 and xq.shape[1] == half_h and xsf.shape == (xq.shape[0], half_h // 8)
        ), f"xsf.shape must be ({xq.shape[0]}, {half_h // 8}), got {tuple(xsf.shape)}"
        assert xq.dtype == torch.uint8, f"xq must have dtype uint8, got {xq.dtype}"
        assert xsf.dtype in (torch.uint8, torch.float8_e4m3fn), (
            f"xsf must be uint8 or float8_e4m3fn, got {xsf.dtype}"
        )
        assert out.dtype == torch.bfloat16 and out.shape[1] == 2 * half_h
        assert all(t.is_cuda and t.is_contiguous() for t in (xq, xsf, out))


moe_nvfp4_engine = MoeNvfp4Engine()
