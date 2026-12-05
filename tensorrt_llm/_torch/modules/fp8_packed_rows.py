# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 block-scale rows of several bias-free projections of one input, as one GEMM operand.

A module that projects one input by several weights can run them as one GEMM on the weights' rows
one after another (plain BF16 weights: ``torch.cat``). ``Fp8PackedRows`` is that packed weight in
the SM100f FP8 block-scale format: E4M3 codes and one power-of-two (UE8M0) scale per 128x128 block
of the packed rows, in the layout ``fp8_swap_ab_gemm(..., disable_ue8m0_cast=True)`` and the low-M
GEMM read. The low-M GEMM takes one scale per 128-row tile of its operand, so the parts lie on that
grid: an FP8 projection starts on a 128-row boundary and keeps its blocks, BF16 rows are converted
on the packed grid.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from .linear import Fp8BlockScaleLowMGemmRange, fp8_block_scale_ue8m0_gemm

_BLOCK = 128
# The GEMMs take weights of whole 16-row groups; the packed scale is then TMA-aligned as it is.
_ROW_ALIGN = 16
_E4M3_MAX = 448.0
# A block below this magnitude takes its scale (the floor of resmooth_to_fp8_e8m0).
_AMAX_FLOOR = 1e-4
_MANTISSA_BITS = 23
_MANTISSA_MASK = (1 << _MANTISSA_BITS) - 1
# The UE8M0 byte of scale 2**e is e + 127: the exponent field of the FP32 value.
_UE8M0_ONE = 127
# ``pack`` converts this many elements at a time, in whole 128-row blocks, so its FP32 intermediates
# stay small next to the packed operand. With intermediates of the operand's size, the caching
# allocator places the operand in a block one of them has freed, and the rest of that block stays
# reserved for as long as the operand lives.
_PACK_CHUNK_ELEMENTS = 1 << 20


def _quantize(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 ``[N, K]`` rows as E4M3 codes and the UE8M0 byte of each 128x128 block (uint8
    ``[ceil(N / 128), K / 128]``; the last row block may be partial).

    A block's scale is the smallest power of two that brings its largest magnitude to at most the
    largest E4M3 value. Powers of two are taken from and written to the FP32 bits, so values that
    are E4M3 codes times a power of two come back as they are, unless a larger value of their
    block moves them below the E4M3 normal range.
    """
    n, k = values.shape
    tiles, kb = -(-n // _BLOCK), k // _BLOCK
    blocks = F.pad(values, (0, 0, 0, tiles * _BLOCK - n)).view(tiles, _BLOCK, kb, _BLOCK)
    ratio = blocks.abs().amax(dim=(1, 3)).clamp_min(_AMAX_FLOOR) / _E4M3_MAX
    bits = ratio.view(torch.int32)
    ue8m0 = (bits >> _MANTISSA_BITS) + ((bits & _MANTISSA_MASK) != 0)
    inverse = ((2 * _UE8M0_ONE - ue8m0) << _MANTISSA_BITS).view(torch.float32)
    codes = (blocks * inverse[:, None, :, None]).clamp_(-_E4M3_MAX, _E4M3_MAX)
    codes = codes.to(torch.float8_e4m3fn).view(tiles * _BLOCK, k)[:n].contiguous()
    return codes, ue8m0.to(torch.uint8)


def _dequantize(weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """The FP32 values of FP8 operands (exact)."""
    n, k = weight.shape
    kb = k // _BLOCK
    # Row-major words (a one-word scale passes for contiguous with its MN-major strides).
    words = torch.empty(weight_scale.shape, dtype=torch.int32, device=weight_scale.device)
    ue8m0 = words.copy_(weight_scale).view(torch.uint8)[:, :kb].to(torch.int32)
    scale = (ue8m0 << _MANTISSA_BITS).view(torch.float32)
    return (weight.float().view(n, kb, _BLOCK) * scale[:, :, None]).view(n, k)


def _fp32_rows(source: torch.Tensor | Fp8PackedRows, start: int, stop: int) -> torch.Tensor:
    """The FP32 values of rows ``[start, stop)`` of a part of ``pack``."""
    if isinstance(source, torch.Tensor):
        return source[start:stop].float()
    return _dequantize(source.weight[start:stop], source.weight_scale[start:stop])


def _pack_scale(ue8m0: torch.Tensor, rows: int) -> torch.Tensor:
    """The UE8M0 bytes of 128x128 blocks as the DeepGEMM-packed scale of ``rows`` rows: one int32
    per row and four blocks along K, MN-major (strides ``(1, rows)``)."""
    tiles, kb = ue8m0.shape
    words = -(-kb // 4)
    per_tile = F.pad(ue8m0, (0, 4 * words - kb)).contiguous().view(torch.int32)
    packed = torch.empty((words, rows), dtype=torch.int32, device=ue8m0.device).t()
    packed.copy_(per_tile.repeat_interleave(_BLOCK, dim=0)[:rows])
    return packed


class Fp8PackedRows:
    """The rows of projections of one input as one FP8 block-scale GEMM operand.

    ``weight`` is ``float8_e4m3fn [N, K]`` and ``weight_scale`` the DeepGEMM-packed UE8M0 scale,
    int32 ``[N, ceil(K / 512)]`` with strides ``(1, N)``, the same for the rows of a 128-row tile:
    the operands an SM100f FP8 block-scale linear holds after ``transform_weights``. ``N`` is a
    multiple of 16. ``ranges`` are the rows of the parts ``pack`` was given.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        ranges: Sequence[tuple[int, int]] = (),
    ) -> None:
        if weight.dtype != torch.float8_e4m3fn or weight.dim() != 2 or not weight.is_contiguous():
            raise ValueError("weight must be a contiguous 2-D float8_e4m3fn tensor")
        n, k = weight.shape
        words = -(-k // (4 * _BLOCK))
        if n % _ROW_ALIGN or k % _BLOCK:
            raise ValueError(f"N={n} must be a multiple of {_ROW_ALIGN} and K={k} of {_BLOCK}")
        if (
            weight_scale.dtype != torch.int32
            or tuple(weight_scale.shape) != (n, words)
            or weight_scale.stride(0) != 1
            or (words > 1 and weight_scale.stride(1) != n)
        ):
            raise ValueError(
                f"weight_scale must be DeepGEMM-packed UE8M0 int32 [{n}, {words}], MN-major"
            )
        self.weight = weight
        self.weight_scale = weight_scale
        self.ranges = tuple(ranges)
        self.low_m = Fp8BlockScaleLowMGemmRange.for_weight(n, k)
        # Row ranges handed out as operands of their own (``__getitem__``).
        self._parts: dict[tuple[int, int], Fp8PackedRows] = {}

    @classmethod
    def pack(
        cls, parts: Sequence[torch.Tensor | tuple[torch.Tensor, torch.Tensor]]
    ) -> Fp8PackedRows:
        """Pack projections of one input, in row order. A part is a BF16 ``[n, K]`` weight or the
        ``(weight, weight_scale)`` operands of an FP8 block-scale projection.

        An FP8 part starts on a 128-row boundary, behind zero rows where the rows before it do not
        end on one: its blocks are blocks of the packed rows and keep their values, and
        ``packed[start:stop]`` is the projection's operand. BF16 rows follow the rows before them
        directly and are converted in the blocks of the packed rows. Where such rows share a block
        with the partial last block of an FP8 part, the block takes the larger scale of the two.

        The rows are converted ``_PACK_CHUNK_ELEMENTS`` at a time, in whole 128-row blocks (a block's
        codes and scale depend on that block alone), into the operand, which is allocated first.
        """
        sources: list[torch.Tensor | Fp8PackedRows] = []
        ranges, rows = [], 0
        for part in parts:
            if isinstance(part, torch.Tensor):
                if part.dim() != 2 or part.dtype != torch.bfloat16:
                    raise TypeError("a plain part must be a BF16 matrix")
                source = part
            else:
                source = cls(*part)
                # Zero rows up to the next 128-row boundary.
                rows += -rows % _BLOCK
            ranges.append((rows, rows + source.shape[0]))
            sources.append(source)
            rows += source.shape[0]
        k = sources[0].shape[1]
        if any(source.shape[1] != k for source in sources) or k % _BLOCK:
            raise ValueError(f"the parts must have the same K, a multiple of {_BLOCK}")
        rows += -rows % _ROW_ALIGN
        first = sources[0]
        device = (first if isinstance(first, torch.Tensor) else first.weight).device
        codes = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=device)
        ue8m0 = torch.empty((-(-rows // _BLOCK), k // _BLOCK), dtype=torch.uint8, device=device)
        step = _BLOCK * max(1, _PACK_CHUNK_ELEMENTS // (_BLOCK * k))
        for start in range(0, rows, step):
            stop = min(start + step, rows)
            values = torch.zeros((stop - start, k), dtype=torch.float32, device=device)
            for (low, high), source in zip(ranges, sources):
                begin, end = max(low, start), min(high, stop)
                if begin < end:
                    values[begin - start : end - start] = _fp32_rows(source, begin - low, end - low)
            if not torch.isfinite(values).all():
                raise ValueError("FP8 block-scale rows require finite values")
            chunk_codes, chunk_ue8m0 = _quantize(values)
            codes[start:stop].copy_(chunk_codes)
            ue8m0[start // _BLOCK : -(-stop // _BLOCK)].copy_(chunk_ue8m0)
        return cls(codes, _pack_scale(ue8m0, rows), ranges)

    def _operands(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.weight, self.weight_scale

    @property
    def shape(self) -> torch.Size:
        return self.weight.shape

    def __getitem__(self, rows: slice) -> Fp8PackedRows:
        """The rows ``[start, stop)`` as an operand of their own: a row view of the codes, from a
        128-row boundary, so its tiles are tiles of this operand."""
        start, stop, step = rows.indices(self.weight.shape[0])
        if step != 1 or start % _BLOCK:
            raise ValueError("Fp8PackedRows takes contiguous row ranges from a 128-row boundary")
        if (start, stop) == (0, self.weight.shape[0]):
            return self
        part = self._parts.get((start, stop))
        if part is None:
            scale = torch.empty(
                (self.weight_scale.shape[1], stop - start),
                dtype=torch.int32,
                device=self.weight_scale.device,
            ).t()
            scale.copy_(self.weight_scale[start:stop])
            part = self._parts[(start, stop)] = Fp8PackedRows(self.weight[start:stop], scale)
        return part

    def linear(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """``x @ dequant(weight)^T`` for BF16 ``x [..., K]``: the low-M GEMM on the rows it is
        selected for, ``fp8_swap_ab_gemm`` otherwise. ``out``: a contiguous BF16 ``[M, N]`` tensor
        the result is written into (2-D ``x``)."""
        rows = x.reshape(-1, x.shape[-1])
        if out is None:
            result = fp8_block_scale_ue8m0_gemm(rows, self.weight, self.weight_scale, self.low_m)
            return result.reshape(*x.shape[:-1], self.weight.shape[0])
        if (
            out.dtype != torch.bfloat16
            or tuple(out.shape) != (rows.shape[0], self.weight.shape[0])
            or not out.is_contiguous()
        ):
            raise ValueError("out must be a contiguous BF16 [M, N] tensor")
        if self.low_m.serves(rows):
            from ..kernels.blackwell import fp8_block_scale_low_m_gemm

            fp8_block_scale_low_m_gemm.check_inputs(rows, self.weight, self.weight_scale)
            return fp8_block_scale_low_m_gemm.run_low_m_gemm(
                rows, self.weight, self.weight_scale, out
            )
        return out.copy_(
            fp8_block_scale_ue8m0_gemm(rows, self.weight, self.weight_scale, self.low_m)
        )


def packed_rows_linear(x: torch.Tensor, weight: torch.Tensor | Fp8PackedRows) -> torch.Tensor:
    """``F.linear(x, weight)`` for a packed weight: plain rows, or FP8 block-scale rows."""
    if isinstance(weight, Fp8PackedRows):
        return weight.linear(x)
    return F.linear(x, weight)


__all__ = ["Fp8PackedRows", "packed_rows_linear"]
