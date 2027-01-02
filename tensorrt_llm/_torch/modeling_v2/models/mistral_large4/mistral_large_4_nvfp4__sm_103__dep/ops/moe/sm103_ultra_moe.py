# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for the SM103a 2-CTA Ultra NVFP4 context-only MoE executor."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import quantize_nvfp4
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.kernels.moe.sm103_2cta_moe_runner import (  # noqa: E501
    Sm103UltraMoeExecutor,
)

__all__ = [
    "Sm103UltraMoe",
    "Sm103UltraMoeExecutor",
    "sm103_ultra_moe",
]

_NVFP4_SF_VEC = 16
_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _dequant_nvfp4(codes: torch.Tensor, scales_fp8: torch.Tensor) -> torch.Tensor:
    """Dequantize linear-layout packed NVFP4 E2M1 codes and E4M3 per-16 scales to fp32."""
    u8 = codes.view(torch.uint8)
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=codes.device)
    lo = lut[(u8 & 0x0F).to(torch.int64)]
    hi = lut[((u8 >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*codes.shape[:-1], codes.shape[-1] * 2)
    s = scales_fp8.view(torch.float8_e4m3fn).to(torch.float32)
    s = s.reshape(*codes.shape[:-1], -1).repeat_interleave(_NVFP4_SF_VEC, dim=-1)
    return vals * s


class Sm103UltraMoe(OpWrapper):
    """Stateless OpWrapper over :class:`Sm103UltraMoeExecutor` for SM103a 2-CTA NVFP4 MoE.

    Takes the load-time compiled ``executor`` handle explicitly so the wrapper carries no
    instance state. Computes Gather + NVFP4 FC1 + SwiGLU + NVFP4 FC2 + routing-weighted
    Finalize over ``[executor.expert_offset, executor.expert_offset + executor.local_experts)``.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="ML4 DEP4 context worker 2-CTA Ultra MoE (32 local experts, 256 tokens)",
            spec=dict(
                tokens=256,
                hidden=6144,
                moe_inter=6144,
                num_experts=128,
                local_experts=32,
                expert_offset=0,
                top_k=4,
            ),
        ),
        Cell(
            why="ML4 DEP8 context worker 2-CTA Ultra MoE (16 local experts, 512 tokens)",
            spec=dict(
                tokens=512,
                hidden=6144,
                moe_inter=6144,
                num_experts=128,
                local_experts=16,
                expert_offset=16,
                top_k=4,
            ),
        ),
        Cell(
            why="ML4 DEP16 context worker 2-CTA Ultra MoE (8 local experts, 1024 tokens)",
            spec=dict(
                tokens=1024,
                hidden=6144,
                moe_inter=6144,
                num_experts=128,
                local_experts=8,
                expert_offset=24,
                top_k=4,
            ),
        ),
    )

    note = """
    Uses two SM103a 2-CTA CuTe-DSL grouped GEMM kernels (FC1+SwiGLU+FP4 and FC2+Finalize) driven
    by ``torch.ops.trtllm.moe_sort`` with CuTe interleaved FC1 and unshuffled FC2 weight layouts.
    """

    def __call__(
        self,
        executor: Sm103UltraMoeExecutor,
        codes: torch.Tensor,
        scales: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc2_input_scale: torch.Tensor,
        fc2_alpha: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        call_tokens: int = 65536,
    ) -> torch.Tensor:
        return executor.run(
            codes,
            scales,
            ids,
            weights,
            fc1_w,
            fc1_s,
            fc2_w,
            fc2_s,
            fc1_alpha,
            fc2_input_scale,
            fc2_alpha,
            out=out,
            call_tokens=call_tokens,
        )

    def reference(
        self,
        executor: Sm103UltraMoeExecutor,
        codes: torch.Tensor,
        scales: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc2_input_scale: torch.Tensor,
        fc2_alpha: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        call_tokens: int = 65536,
    ) -> torch.Tensor:
        """Plain-PyTorch fp32 NVFP4 SwiGLU MoE reference over raw ``[w3 ; w1]`` operands.

        Takes raw un-interleaved stacked ``[w3 ; w1]`` (``[up ; gate]``) packed NVFP4 ``fc1_w`` /
        ``fc1_s`` and un-swizzled ``fc2_w`` / ``fc2_s`` (the checkpoint layout before CuTe
        64-row interleaving and 128x4 scale swizzling), dequantizes one expert at a time in fp32,
        applies SwiGLU and NVFP4 FC1->FC2 epilogue requantization via ``quantize_nvfp4`` under
        ``fc2_input_scale`` (without dividing out ``fc2_input_scale`` because ``fc2_alpha`` already
        carries ``isc2 * ws2_2``), and accumulates routing-weighted local-expert outputs.
        """
        del out, call_tokens
        total = codes.shape[0]
        hidden = codes.shape[1] * 2
        x = _dequant_nvfp4(codes, scales.view(total, hidden // _NVFP4_SF_VEC))
        fc2_gscale = float(fc2_input_scale.float().reshape(-1)[0].item())
        acc = torch.zeros((total, hidden), dtype=torch.float32, device=codes.device)
        lo = executor.expert_offset
        w_f32 = weights.float()
        for e_local in range(executor.local_experts):
            e_global = lo + e_local
            tok_idx, slot_idx = torch.where(ids == e_global)
            if tok_idx.numel() == 0:
                continue
            w1_e = _dequant_nvfp4(fc1_w[e_local], fc1_s[e_local])
            w2_e = _dequant_nvfp4(fc2_w[e_local], fc2_s[e_local])
            x_e = x[tok_idx]
            h1 = (x_e @ w1_e.t()) * fc1_alpha[e_local].float()
            half = h1.shape[1] // 2
            up, gate = h1[:, :half], h1[:, half:]
            act = F.silu(gate) * up
            act_q = quantize_nvfp4(act, fc2_gscale)
            h2 = (act_q @ w2_e.t()) * fc2_alpha[e_local].float()
            acc.index_add_(0, tok_idx, h2 * w_f32[tok_idx, slot_idx].unsqueeze(-1))
        return acc.to(torch.bfloat16)

    def is_valid(
        self,
        executor: Sm103UltraMoeExecutor,
        codes: torch.Tensor,
        scales: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc2_input_scale: torch.Tensor,
        fc2_alpha: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        call_tokens: int = 65536,
    ) -> None:
        del fc1_s, fc2_s, fc1_alpha, fc2_input_scale, fc2_alpha
        if not isinstance(executor, Sm103UltraMoeExecutor):
            raise ValueError("sm103_ultra_moe: executor must be a Sm103UltraMoeExecutor")
        if codes.dim() != 2 or codes.dtype != torch.uint8:
            raise ValueError(
                f"sm103_ultra_moe: codes must be 2-D uint8, got {codes.dtype} {tuple(codes.shape)}"
            )
        total, half_h = codes.shape
        hidden = half_h * 2
        if hidden % _NVFP4_SF_VEC != 0 or scales.numel() != total * (hidden // _NVFP4_SF_VEC):
            raise ValueError(
                f"sm103_ultra_moe: scales numel {scales.numel()} does not match "
                f"{total} x {hidden // _NVFP4_SF_VEC}"
            )
        if ids.shape != (total, executor.top_k) or weights.shape != (total, executor.top_k):
            raise ValueError(
                f"sm103_ultra_moe: ids/weights must have shape {(total, executor.top_k)}, "
                f"got {tuple(ids.shape)} and {tuple(weights.shape)}"
            )
        if fc1_w.shape[0] != executor.local_experts or fc2_w.shape[0] != executor.local_experts:
            raise ValueError(
                f"sm103_ultra_moe: weight local expert count mismatch against "
                f"executor.local_experts={executor.local_experts}"
            )
        if out is not None and (out.shape != (total, hidden) or out.dtype != torch.bfloat16):
            raise ValueError(
                f"sm103_ultra_moe: out must be bf16 {(total, hidden)}, "
                f"got {out.dtype} {tuple(out.shape)}"
            )
        if call_tokens <= 0:
            raise ValueError(f"sm103_ultra_moe: call_tokens must be positive, got {call_tokens}")


sm103_ultra_moe = Sm103UltraMoe()
