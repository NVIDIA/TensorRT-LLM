# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 absorbed-MLA output projection: the per-head V up-projection and the K128 FP8
quantization of its output in one Triton launch, then the Rubin MXFP8 GEMM of ``wo``. Each
head's 128 values are one 1x128 quantization block of ``wo``'s input, so a head's block is
quantized where it is computed."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._fp8_dg_prologue_kernels import (  # noqa: E501
    v_up_fp8_quantize_r128c4_into,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.cute_dsl_fp8_block_scale_linear import (  # noqa: E501
    cute_dsl_fp8_block_scale_linear,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    E4M3_MAX,
    UE8M0_BIAS,
    block_exponents,
)

from ...kernels.gemm._mxfp8_quant_triton import SF_TILE_ROWS
from ...kernels.gemm._v_up_fp8_quantize_kernel import v_up_fp8_quantize_kernel

#: Mistral Large 4 at dep: 64 heads, the 512-wide latent, v_head_dim 128, wo [6144, 8192].
HEADS = 64
KV_LORA = 512
V_DIM = 128
HIDDEN = 6144

__all__ = [
    "HEADS",
    "HIDDEN",
    "KV_LORA",
    "MlaVUpFp8BlockScaleLinear",
    "MlaVUpFp8QuantizeInto",
    "SF_TILE_ROWS",
    "V_DIM",
    "mla_v_up_fp8_block_scale_linear",
    "v_up_fp8_quantize",
    "v_up_fp8_quantize_into",
]


class MlaVUpFp8QuantizeInto(OpWrapper):
    """Fused per-head MLA V-up and K128 R128c4 FP8 quantize into preallocated ``(codes, scale_u8)``."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep prefill V-up slice at row offset 0 with trailing R128c4 tile zeroing",
            spec=dict(rows=192, slice_rows=192, row_offset=0, heads=HEADS, kv=KV_LORA, v=V_DIM),
        ),
        Cell(
            why="dep prefill split V-up slices across non-aligned row offsets",
            spec=dict(rows=300, slice_rows=100, row_offset=200, heads=HEADS, kv=KV_LORA, v=V_DIM),
        ),
    )

    def __call__(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        codes: torch.Tensor,
        scale_u8: torch.Tensor,
        row_offset: int,
        scale_end: int,
        *,
        use_pdl: bool = True,
    ) -> None:
        v_up_fp8_quantize_r128c4_into(
            lat, v_b_t, codes, scale_u8, row_offset, scale_end, use_pdl=use_pdl
        )

    def reference(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        codes: torch.Tensor,
        scale_u8: torch.Tensor,
        row_offset: int,
        scale_end: int,
        *,
        use_pdl: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del use_pdl
        slice_rows, heads, _ = lat.shape
        v = v_b_t.shape[2]
        out_codes = codes.clone()
        out_scale = scale_u8.clone()
        padded = scale_u8.numel() // (heads * v // 32)
        logical = (
            out_scale.reshape(padded // SF_TILE_ROWS, heads, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .reshape(padded, heads, 4)
            .clone()
        )
        if slice_rows > 0:
            with true_fp32_matmul():
                attn = torch.bmm(lat.transpose(0, 1).float(), v_b_t.float()).transpose(0, 1)
            attn = attn.to(torch.bfloat16).reshape(slice_rows, heads * v)
            e = block_exponents(attn)
            s = torch.ldexp(torch.ones_like(e, dtype=torch.float64), e)
            q = (attn.double() / s.repeat_interleave(128, dim=1)[:, : heads * v]).float()
            out_codes[row_offset : row_offset + slice_rows] = q.clamp(-E4M3_MAX, E4M3_MAX).to(
                torch.float8_e4m3fn
            )
            logical[row_offset : row_offset + slice_rows] = (
                (e + UE8M0_BIAS).to(torch.uint8).unsqueeze(-1).expand(slice_rows, heads, 4)
            )
        if scale_end > row_offset + slice_rows:
            logical[row_offset + slice_rows : scale_end].zero_()
        repacked = (
            logical.reshape(padded // SF_TILE_ROWS, 4, 32, heads, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(-1)
        )
        return out_codes, repacked

    def is_valid(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        codes: torch.Tensor,
        scale_u8: torch.Tensor,
        row_offset: int,
        scale_end: int,
        *,
        use_pdl: bool = True,
    ) -> None:
        del use_pdl
        assert lat.dtype == torch.bfloat16 and lat.dim() == 3 and lat.stride(-1) == 1, (
            f"lat must be 3-D bf16 with unit stride over the latent; got {lat.dtype}, "
            f"{tuple(lat.shape)}, strides {tuple(lat.stride())}"
        )
        assert lat.shape[2] % 128 == 0, f"latent dim {lat.shape[2]} must be a multiple of 128"
        assert v_b_t.dtype == torch.bfloat16 and v_b_t.shape[:2] == lat.shape[1:], (
            f"v_b_t must be bf16 [heads, KV, V] matching lat; got {v_b_t.dtype} {tuple(v_b_t.shape)}"
        )
        assert v_b_t.shape[2] == 128, f"V dim must be 128, got {v_b_t.shape[2]}"
        heads = lat.shape[1]
        assert codes.dtype == torch.float8_e4m3fn and codes.dim() == 2 and codes.is_contiguous()
        assert codes.shape[1] == heads * 128 and row_offset >= 0
        assert row_offset + lat.shape[0] <= codes.shape[0]
        assert scale_u8.dtype == torch.uint8 and scale_u8.dim() == 1 and scale_u8.is_contiguous()
        padded = scale_u8.numel() // (heads * 4)
        assert padded * heads * 4 == scale_u8.numel() and padded % SF_TILE_ROWS == 0
        assert row_offset + lat.shape[0] <= scale_end <= padded


v_up_fp8_quantize_into = MlaVUpFp8QuantizeInto()


def _launch_config(rows: int) -> tuple[int, int, int, int]:
    """``(BLOCK_M, BLOCK_K, num_warps, num_stages)`` for ``rows``.

    Up to 96 rows, 16- or 32-row programs keep at most 192 live CTAs (one wave on 212 SMs) with
    128-wide K tiles; past 96 rows, 64-row programs with 8 warps and 64-wide K tiles stay within
    one wave.
    """
    if rows <= 32:
        return 16, 128, 4, 4
    if rows <= 96:
        return 32, 128, 4, 4
    return 64, 64, 8, 5


def v_up_fp8_quantize(
    lat: torch.Tensor, v_b_t: torch.Tensor, *, use_pdl: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """``fp8_quantize_1x128_packed_ue8m0(bmm(lat, v_b_t) as [rows, heads * V])`` with the R128c4
    layout: e4m3 codes ``[rows, heads * V]`` and the uint8 R128c4 scale (each head's exponent in
    its four K32 slots, rows rounded up to 128, padding rows zero). ``lat`` is bf16
    ``[rows, heads, KV]`` (unit stride over KV), ``v_b_t`` bf16 ``[heads, KV, V]``."""
    rows, heads, kv = lat.shape
    v = v_b_t.shape[2]
    codes = torch.empty((rows, heads * v), dtype=torch.float8_e4m3fn, device=lat.device)
    padded = (rows + SF_TILE_ROWS - 1) // SF_TILE_ROWS * SF_TILE_ROWS
    scale = torch.empty((padded * heads * v // 32,), dtype=torch.uint8, device=lat.device)
    if rows:
        block_m, block_k, warps, stages = _launch_config(rows)
        n_m_blocks = (rows + block_m - 1) // block_m
        pdl = bool(use_pdl)
        v_up_fp8_quantize_kernel[(heads, n_m_blocks)](
            lat,
            lat.stride(0),
            lat.stride(1),
            v_b_t,
            v_b_t.stride(0),
            v_b_t.stride(1),
            v_b_t.stride(2),
            codes,
            scale.view(torch.int32),
            rows,
            padded,
            heads,
            KV=kv,
            V=v,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            USE_PDL=pdl,
            num_warps=warps,
            num_stages=stages,
            launch_pdl=pdl,
        )
    return codes, scale


class MlaVUpFp8BlockScaleLinear(OpWrapper):
    """``cute_dsl_fp8_block_scale_linear(attn, weight, weight_scale)`` of the absorbed MLA's
    output, ``attn[t, h * V:(h + 1) * V] = lat[t, h] @ v_b_t[h]`` rounded to bf16: the per-head V
    up-projection (fp32 accumulation, one bf16 rounding), each head's row quantized as its own
    1x128 block to e4m3 under a power-of-two scale, and the FP8 GEMM against the K128-scaled FP8
    ``weight``; bf16 ``[rows, N_out]`` out.

    ``lat`` is bf16 ``[rows, heads, KV]`` with unit stride over KV; ``v_b_t`` bf16
    ``[heads, KV, V]``, any strides; ``weight`` FP8 ``[N_out, heads * V]`` and ``weight_scale``
    its R128c4 K32 scale (``prepare_weight_scale``). Nothing is mutated.

    Fusion boundary: the V up-projection and activation quantization share one launch; the GEMM
    is ``cute_dsl_mxfp8_gemm_rubin``. The bf16 attention output is not written.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep decode rows 128: absorbed MLA V-up into FP8 linear",
            spec=dict(rows=128),
        ),
        Cell(
            why="dep decode eager rows crossing one 128-row scale tile boundary (1..129)",
            spec=dict(rows=129, sweep_rows=(1, 129)),
        ),
    )

    note = """
    Bits: the quantization follows the MXFP8 K128 rule on the rounded per-head product. Because
    accumulation order differs from cuBLAS batched GEMM, elements near a bf16 rounding boundary
    may differ by one e4m3 step while the GEMM output stays within the FP8 linear ULP band of
    ``reference``.

    Not certified: other than 64 heads of a 512-wide latent and V 128; more than 129 rows;
    NaN or infinite inputs.
    """

    def __call__(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        use_pdl: bool = True,
    ) -> torch.Tensor:
        codes, scale = v_up_fp8_quantize(lat, v_b_t, use_pdl=use_pdl)
        return torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
            codes, weight, scale, weight_scale, fine_grained_m=True
        )

    def reference(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        use_pdl: bool = True,
    ) -> torch.Tensor:
        """The per-head product in fp32 rounded once to bf16, then the FP8 linear's reference."""
        del use_pdl
        with true_fp32_matmul():
            attn = torch.bmm(lat.transpose(0, 1).float(), v_b_t.float()).transpose(0, 1)
        attn = attn.to(torch.bfloat16).reshape(lat.shape[0], -1)
        return cute_dsl_fp8_block_scale_linear.reference(attn, weight, weight_scale)

    def is_valid(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        use_pdl: bool = True,
    ) -> None:
        del use_pdl
        assert lat.dtype == torch.bfloat16 and lat.dim() == 3 and lat.stride(-1) == 1, (
            f"lat must be 3-D bf16 with unit stride over the latent; got {lat.dtype}, "
            f"{tuple(lat.shape)}, strides {tuple(lat.stride())}"
        )
        assert lat.shape[2] % 128 == 0, (
            f"lat latent dimension {lat.shape[2]} must be a multiple of 128 for unmasked BLOCK_K loads"
        )
        assert v_b_t.dtype == torch.bfloat16 and v_b_t.shape[:2] == lat.shape[1:], (
            f"v_b_t must be bf16 [heads, KV, V] matching lat; got {v_b_t.dtype}, "
            f"{tuple(v_b_t.shape)} against lat {tuple(lat.shape)}"
        )
        assert v_b_t.shape[2] == 128 and weight.shape[1] == lat.shape[1] * 128, (
            "each head's output must be one 128-wide quantization block of the weight's K; got "
            f"V {v_b_t.shape[2]}, weight {tuple(weight.shape)}"
        )


mla_v_up_fp8_block_scale_linear = MlaVUpFp8BlockScaleLinear()
