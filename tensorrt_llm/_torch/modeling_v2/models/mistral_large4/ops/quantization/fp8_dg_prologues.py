# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrappers for SM103 DeepGEMM-layout FP8 1x128 UE8M0 Triton prologues."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _fp8_dg_prologue_kernels as _kernels,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._fp8_dg_prologue_kernels import (
    SCALE_LD_ALIGN,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.norm.layer_norm import layer_norm
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)

__all__ = [
    "SCALE_LD_ALIGN",
    "LayerNormFp8QuantizeDg",
    "VUpFp8QuantizeDg",
    "VUpFp8QuantizeInto",
    "layer_norm_fp8_quantize_dg",
    "v_up_fp8_quantize_dg",
    "v_up_fp8_quantize_into",
]


class LayerNormFp8QuantizeDg(OpWrapper):
    """Fused LayerNorm + 1x128 FP8 E4M3 quantization emitting DeepGEMM MN-major UE8M0 scales."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="ML4 indexer q_input_norm single-pass boundary (M=32, N=6144)",
            spec=dict(rows=32, width=6144, eps=1e-6),
        ),
        Cell(
            why="ML4 indexer q_input_norm single-pass max wave on GB300 (M=152, N=6144)",
            spec=dict(rows=152, width=6144, eps=1e-6),
        ),
        Cell(
            why="ML4 indexer q_input_norm 2048-wide tiled prefill path (M=153, N=6144)",
            spec=dict(rows=153, width=6144, eps=1e-6),
        ),
        Cell(
            why="ML4 indexer q_input_norm prefill chunk (M=1024, N=6144)",
            spec=dict(rows=1024, width=6144, eps=1e-6),
        ),
    )

    note = """
    Single Triton launch fusing LayerNorm (fp32 biased variance, rounded once to bf16) with
    1x128 UE8M0 FP8 quantization packed four scales per int32 in DeepGEMM MN-major layout.
    """

    def __call__(
        self,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        norm_b: torch.Tensor,
        eps: float,
        *,
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _kernels.layer_norm_fp8_quantize_dg(x, norm_w, norm_b, eps, use_pdl=use_pdl)

    def reference(
        self,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        norm_b: torch.Tensor,
        eps: float,
        *,
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del use_pdl
        normed = layer_norm.reference(x, norm_w, norm_b, eps)
        return fp8_quantize_1x128_packed_ue8m0.reference(normed)

    def is_valid(
        self,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        norm_b: torch.Tensor,
        eps: float,
        *,
        use_pdl: bool | None = None,
    ) -> None:
        del eps, use_pdl
        if x.dtype != torch.bfloat16 or x.dim() != 2 or x.stride(1) != 1 or x.shape[1] % 128 != 0:
            raise ValueError(
                "layer_norm_fp8_quantize_dg requires 2-D bf16 with unit last stride and N%128==0, "
                f"got {x.dtype} {tuple(x.shape)} strides {tuple(x.stride())}"
            )
        if not (norm_w.is_contiguous() and norm_b.is_contiguous()):
            raise ValueError("layer_norm_fp8_quantize_dg requires contiguous norm_w and norm_b")
        if norm_w.shape != (x.shape[1],) or norm_b.shape != (x.shape[1],):
            raise ValueError(
                f"layer_norm_fp8_quantize_dg norm shapes {tuple(norm_w.shape)}, "
                f"{tuple(norm_b.shape)} must match width {x.shape[1]}"
            )


class VUpFp8QuantizeDg(OpWrapper):
    """Fused per-head MLA V up-projection + K128 FP8 E4M3 quantization with DeepGEMM scales."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="ML4 TP16 decode V-up + FP8 quant (M=8, H=4, KV=512, V=128)",
            spec=dict(rows=8, heads=4, kv=512, v_dim=128),
        ),
        Cell(
            why="ML4 TP4/TEP4 decode V-up + FP8 quant (M=32, H=16, KV=512, V=128)",
            spec=dict(rows=32, heads=16, kv=512, v_dim=128),
        ),
        Cell(
            why="ML4 DEP prefill V-up + FP8 quant (M=256, H=64, KV=512, V=128)",
            spec=dict(rows=256, heads=64, kv=512, v_dim=128),
        ),
    )

    note = """
    Single Triton launch computing per-head ``lat[t, h] @ v_b_t[h]`` in fp32, rounding once to
    bf16, and quantizing each 128-wide head output into e4m3 + MN-major packed UE8M0 int32 scales.
    """

    def __call__(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        *,
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _kernels.v_up_fp8_quantize_dg(lat, v_b_t, use_pdl=use_pdl)

    def reference(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        *,
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del use_pdl
        with true_fp32_matmul():
            attn = torch.bmm(lat.transpose(0, 1).float(), v_b_t.float()).transpose(0, 1)
        attn = attn.to(torch.bfloat16).reshape(lat.shape[0], -1)
        return fp8_quantize_1x128_packed_ue8m0.reference(attn)

    def is_valid(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        *,
        use_pdl: bool | None = None,
    ) -> None:
        del use_pdl
        if lat.dtype != torch.bfloat16 or lat.dim() != 3 or lat.stride(2) != 1:
            raise ValueError(
                "v_up_fp8_quantize_dg requires 3-D bf16 lat with unit last stride, "
                f"got {lat.dtype} {tuple(lat.shape)} strides {tuple(lat.stride())}"
            )
        if (
            v_b_t.dtype != torch.bfloat16
            or v_b_t.dim() != 3
            or v_b_t.shape[:2] != lat.shape[1:]
            or v_b_t.shape[2] != 128
            or lat.shape[1] % 4 != 0
            or lat.shape[2] <= 0
            or lat.shape[2] % 64 != 0
        ):
            raise ValueError(
                f"v_up_fp8_quantize_dg requires heads%4==0, KV>0, KV%64==0, V==128; "
                f"got lat {tuple(lat.shape)}, v_b_t {tuple(v_b_t.shape)}"
            )


class VUpFp8QuantizeInto(OpWrapper):
    """Slice-writing fused MLA V up-projection + K128 FP8 quantize into preallocated buffers."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="ML4 DEP prefill chunked group slice into preallocated wo codes/scales (H=64)",
            spec=dict(total_rows=130, slice_rows=66, row_offset=64, heads=64, kv=512, v_dim=128),
        ),
        Cell(
            why="ML4 TEP4 prefill chunked group slice into preallocated wo codes/scales (H=16)",
            spec=dict(total_rows=65, slice_rows=33, row_offset=32, heads=16, kv=512, v_dim=128),
        ),
    )

    note = """
    Writes a contiguous row slice ``[row_offset : row_offset + slice_rows]`` of fused V-up FP8
    codes and DeepGEMM MN-major packed UE8M0 scales, zeroing trailing alignment rows up to
    ``scale_end``.
    """

    def __call__(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        codes: torch.Tensor,
        scale_buf: torch.Tensor,
        row_offset: int,
        scale_end: int,
        *,
        use_pdl: bool | None = None,
    ) -> None:
        _kernels.v_up_fp8_quantize_into(
            lat, v_b_t, codes, scale_buf, row_offset, scale_end, use_pdl=use_pdl
        )

    def reference(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        codes: torch.Tensor,
        scale_buf: torch.Tensor,
        row_offset: int,
        scale_end: int,
        *,
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del use_pdl
        codes_ref = codes.clone()
        scale_ref = scale_buf.clone()
        slice_rows = lat.shape[0]
        if slice_rows > 0:
            c, s = v_up_fp8_quantize_dg.reference(lat, v_b_t)
            codes_ref[row_offset : row_offset + slice_rows].copy_(c)
            scale_ref[:, row_offset : row_offset + slice_rows].copy_(s.t())
        if scale_end > row_offset + slice_rows:
            scale_ref[:, row_offset + slice_rows : scale_end].zero_()
        return codes_ref, scale_ref

    def is_valid(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        codes: torch.Tensor,
        scale_buf: torch.Tensor,
        row_offset: int,
        scale_end: int,
        *,
        use_pdl: bool | None = None,
    ) -> None:
        v_up_fp8_quantize_dg.is_valid(lat, v_b_t, use_pdl=use_pdl)
        heads = lat.shape[1]
        num_words = (heads + 3) // 4
        if (
            codes.dtype != torch.float8_e4m3fn
            or codes.dim() != 2
            or not codes.is_contiguous()
            or codes.shape[1] != heads * 128
        ):
            raise ValueError(
                f"v_up_fp8_quantize_into: codes must be contiguous e4m3 [M, {heads * 128}], got "
                f"{codes.dtype} {tuple(codes.shape)}"
            )
        if (
            scale_buf.dtype != torch.int32
            or scale_buf.dim() != 2
            or not scale_buf.is_contiguous()
            or scale_buf.shape[0] != num_words
        ):
            raise ValueError(
                f"v_up_fp8_quantize_into: scale_buf must be contiguous int32 [{num_words}, ld], "
                f"got {scale_buf.dtype} {tuple(scale_buf.shape)}"
            )
        if row_offset < 0 or row_offset + lat.shape[0] > codes.shape[0]:
            raise ValueError(
                f"v_up_fp8_quantize_into: slice [{row_offset}, {row_offset + lat.shape[0]}) "
                f"exceeds codes rows {codes.shape[0]}"
            )
        if scale_end < row_offset + lat.shape[0] or scale_end > scale_buf.shape[1]:
            raise ValueError(
                f"v_up_fp8_quantize_into: scale_end {scale_end} out of range "
                f"[{row_offset + lat.shape[0]}, {scale_buf.shape[1]}]"
            )


layer_norm_fp8_quantize_dg = LayerNormFp8QuantizeDg()
v_up_fp8_quantize_dg = VUpFp8QuantizeDg()
v_up_fp8_quantize_into = VUpFp8QuantizeInto()
