# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 fused MLA V up-projection and output sigmoid gate in one PDL kernel."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

if IS_CUTLASS_DSL_AVAILABLE:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
        mla_vb_gate as _vb_gate,
    )
else:  # pragma: no cover - SM10x + CuTe DSL only
    _vb_gate = None

#: Specialized MLA V-projection dimensions and low-M row bound (the kernel module's: 64, or
#: ``TRTLLM_K31_NV_MLA_VB_GATE_MAX_ROWS``, patch 63).
KV_LORA_RANK = 512
V_HEAD_DIM = 128
MAX_ROWS = _vb_gate.MAX_ROWS if _vb_gate is not None else 64


def _cell(rows: int, heads: int, why: str, gate_row_stride: int | None = None) -> Cell:
    return Cell(why=why, spec=dict(rows=rows, heads=heads, gate_row_stride=gate_row_stride))


class K31MlaVbGate(OpWrapper):
    """``bf16(latent @ v_b_proj^T) * bf16(sigmoid(gate))`` for BF16 MLA generation rows.

    Replaces the cuBLAS ``v_b_proj`` batched GEMM and ``k31_sigmoid_gate_mul`` with a single
    programmatic-dependent-launch CuTe DSL kernel: ``v_b_proj`` weights (and, when
    ``preload_gate=True``, chunk 0's gate + sigmoid) load before ``griddepcontrol.wait``, and
    ``griddepcontrol.launch_dependents`` fires right after the wait so ``o_proj`` can stream its
    weights while this kernel runs.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        _cell(1, 6, "TEP16 single-token decode, 6 heads x 128"),
        _cell(8, 6, "TEP16 C1 verify (8 rows), 6 heads x 128, packed strided gate", 3040),
        _cell(6, 12, "TEP8 C44 verify (6 rows), 12 heads x 128, packed strided gate", 3808),
        _cell(8, 3, "TEP32 verify (8 rows), 3 heads x 128, packed strided gate", 2656),
        _cell(48, 12, "TEP8 C44 multi-chunk verify (48 rows), 12 heads x 128", 3808),
    )

    note = """
    Fuses ``v_b_proj`` (``[M, H, 512] x [H, 128, 512]^T``) with ``sigmoid_gate_mul`` for pure
    generation batches of ``1 <= M <= 64`` rows when the output gate was produced earlier in the
    packed DSA hidden projection. Uses 8-warp Tensor Core ``mma.sync.m16n8k16`` accumulation in
    FP32 across 16-token tiles (opt-out via ``TRTLLM_K31_MLA_VB_GATE_TC=0``), rounds the V
    projection once to BF16, and applies the exact bit-identical BF16 sigmoid gate multiply of
    ``k31_sigmoid_gate_mul``.
    """

    def __call__(
        self,
        latent: torch.Tensor,
        v_b_proj: torch.Tensor,
        gate: torch.Tensor,
        *,
        preload_gate: bool = False,
    ) -> torch.Tensor:
        if _vb_gate is None:
            raise RuntimeError("k31_mla_vb_gate requires CuTe DSL (nvidia-cutlass-dsl)")
        return _vb_gate.k31_mla_vb_gate(latent, v_b_proj, gate, preload_gate=preload_gate)

    def reference(
        self,
        latent: torch.Tensor,
        v_b_proj: torch.Tensor,
        gate: torch.Tensor,
        *,
        preload_gate: bool = False,
    ) -> torch.Tensor:
        del preload_gate
        m, h, _ = latent.shape
        with true_fp32_matmul():
            v_out = torch.bmm(latent.transpose(0, 1).float(), v_b_proj.transpose(1, 2).float())
        v_bf16 = v_out.transpose(0, 1).contiguous().to(torch.bfloat16).reshape(m, h * V_HEAD_DIM)
        return v_bf16 * gate.sigmoid()

    def is_valid(
        self,
        latent: torch.Tensor,
        v_b_proj: torch.Tensor,
        gate: torch.Tensor,
        *,
        preload_gate: bool = False,
    ) -> None:
        del preload_gate
        assert latent.dim() == 3 and latent.shape[2] == KV_LORA_RANK
        assert v_b_proj.shape == (latent.shape[1], V_HEAD_DIM, KV_LORA_RANK)
        assert gate.shape == (latent.shape[0], latent.shape[1] * V_HEAD_DIM)
        assert 1 <= latent.shape[0] <= MAX_ROWS


def can_run_mla_vb_gate(
    latent: torch.Tensor,
    v_b_proj: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Whether the fused CuTe DSL MLA V-projection + sigmoid gate kernel serves these operands."""
    return _vb_gate is not None and _vb_gate.can_run(latent, v_b_proj, gate, out)


def is_mla_vb_gate_compiled(num_tokens: int, *, preload_gate: bool = False) -> bool:
    """Whether the kernel variant for ``num_tokens`` is compiled and safe for CUDA-graph capture."""
    return _vb_gate is not None and _vb_gate.is_compiled(num_tokens, preload_gate=preload_gate)


def k31_mla_vb_gate_into(
    latent: torch.Tensor,
    v_b_proj: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    *,
    preload_gate: bool = False,
) -> None:
    """Write ``bf16(latent @ v_b_proj^T) * bf16(sigmoid(gate))`` in-place into ``out``."""
    if _vb_gate is None:
        raise RuntimeError("k31_mla_vb_gate_into requires CuTe DSL (nvidia-cutlass-dsl)")
    _vb_gate.mla_vb_gate_into(latent, v_b_proj, gate, out, preload_gate=preload_gate)


k31_mla_vb_gate = K31MlaVbGate()

__all__ = [
    "K31MlaVbGate",
    "KV_LORA_RANK",
    "MAX_ROWS",
    "V_HEAD_DIM",
    "can_run_mla_vb_gate",
    "is_mla_vb_gate_compiled",
    "k31_mla_vb_gate",
    "k31_mla_vb_gate_into",
]
