# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense-MLP gate_up NVFP4 GEMM with SwiGLU + NVFP4 quantize in its epilogue
(``native_ops.nvfp4_gate_up_swiglu_nvfp4``, built from the target's ``csrc/``).

An SM120 CUTLASS block-scaled GEMM whose epilogue writes down_proj's NVFP4 input
(packed E2M1 and swizzled E4M3 scales) instead of the ``[M, 2I]`` BF16 gate_up
output. It needs the gate_up weight rows permuted at load
(``_nvfp4_recipes.permute_gate_up_for_swiglu_epilogue``, which returns the
``SwigluPermutedGateUp`` this op takes) so that each thread's accumulator pair is one
output's (gate, up) and a lane quad owns two whole 16-element scale blocks. The op picks
the CTA tile by ``tile_rows``: 128x128x256 with the MMAs of tile rows 64-127 skipped up to
64 rows (those rows are padding), 128x128x256 up to 447, 256x128x128 from 448.
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ... import native_ops
from ..quantization._nvfp4_recipes import SwigluPermutedGateUp, gate_up_swiglu_row_permutation
from ..quantization._nvfp4_reference import SF_VEC, dequantize, swizzled_sf_numel, unswizzle_sf

#: The CTA tiles the native op takes: 0 = 256x128x128, 1 = 128x128x256, 2 = tile 1 with the
#: MMAs of tile rows 64-127 skipped (only for M <= 64).
_TILE_256X128, _TILE_128X128, _TILE_128X128_LOWER_HALF = 0, 1, 2
#: The lower-half tile up to here, 128x128x256 below `_TILE_256_MIN_ROWS`, 256x128 from it.
_LOWER_HALF_MAX_ROWS = 64
_TILE_256_MIN_ROWS = 448


def _tile(tile_rows: int) -> int:
    if tile_rows <= _LOWER_HALF_MAX_ROWS:
        return _TILE_128X128_LOWER_HALF
    return _TILE_128X128 if tile_rows < _TILE_256_MIN_ROWS else _TILE_256X128


def _cell(why: str, m: int) -> Cell:
    return Cell(why=why, spec=dict(n=34816, k=5120, m=m))


class Nvfp4GateUpSwigluNvfp4(OpWrapper):
    """``fp4_quantize(silu(gate) * up, out_scale, 16)`` with ``[gate | up] =
    bf16(alpha * (act @ weight.T))`` un-permuted, as ``(fp4 [M, N/4] uint8, swizzled
    sf uint8)``; the SF buffer covers ``ceil128(M)`` rows, padding rows zero.

    ``act_fp4`` ``[M, K/2]`` / ``act_sf`` swizzled: gate_up's NVFP4 input;
    ``gate_up``: gate_up's weight ``[N, K/2]`` and swizzled scales with rows in
    `gate_up_swiglu_row_permutation` order; ``alpha`` fp32 ``[1]``; ``out_scale`` fp32
    ``[1]``: down_proj's activation global scale; ``tile_rows``: the row count the CTA
    tile is chosen by -- ``M``, or the unsliced step's rows on a row-sliced final layer.
    """

    ARCHS = frozenset({Arch.SM_120})

    # Qwen3.8-27B tp1 MLP (hidden 5120, intermediate 17408) from 41 rows up to
    # max_num_tokens 8192; each tile's first and last row.
    CELLS: tuple[Cell, ...] = (
        _cell("M=41: first epilogue row, lower-half tile", 41),
        _cell("M=64: last lower-half-tile row", 64),
        _cell("M=65: first 128x128x256 row", 65),
        _cell("M=129: second 128-row tile, 127 padding rows", 129),
        _cell("M=447: last 128x128x256 row", 447),
        _cell("M=448: first 256x128x128 row", 448),
        _cell("M=2079: a mixed prefill step, 256x128x128 with a partial tile", 2079),
        _cell("M=8192: max_num_tokens", 8192),
    )

    note = """
    Metadata consumed: none. Call site (modeling.py): rows >= 41 and not while the
    AutoTuner tunes (tuning runs the unfused gate_up so its row buckets are tuned).

    Preconditions: weight rows permuted at load (`SwigluPermutedGateUp`; an unpermuted
    weight is silently a different SwiGLU pairing); N and K multiples of 128; the
    activation from `fp4_quantize(x, gate_up_act_global, 16)` or the post-attention norm's
    NVFP4 epilogue; `tile_rows >= M` (the lower-half tile refuses more than 64 rows
    loudly, and the other tiles give the same bytes at any M).

    Numerics: bitwise the unfused path on the same permuted weight -- the CUTLASS FP4
    GEMM's `bf16_rn(alpha * acc)`, then `silu_mul_nvfp4_permuted`
    (`h = bf16_rn(up * (sigmoid(g) * g))` with Triton's sigmoid, `div.full(1,
    ex2.approx(-g * log2e) + 1)`, and the `fp4_quantize` tail: `rcp.approx.ftz`,
    `mul.rn`, `cvt.rn.satfinite.e4m3x2`, `cvt.rn.satfinite.e2m1x2`). All three tiles
    produce the same bytes, so the tile `tile_rows` picks changes speed only. Against
    `reference` (fp32 GEMM, torch's sigmoid) only the BF16 intermediate's last bit can
    differ, and with it a block's scale or a code.

    PDL: launched with the PDL attribute (TRTLLM_ENABLE_PDL).
    """

    def __call__(
        self,
        act_fp4: torch.Tensor,
        gate_up: SwigluPermutedGateUp,
        act_sf: torch.Tensor,
        alpha: torch.Tensor,
        out_scale: torch.Tensor,
        tile_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fp4, sf = native_ops.nvfp4_gate_up_swiglu_nvfp4(
            act_fp4,
            gate_up.weight,
            act_sf,
            gate_up.weight_scale,
            alpha,
            out_scale,
            _tile(tile_rows),
        )
        return fp4, sf

    def reference(
        self,
        act_fp4: torch.Tensor,
        gate_up: SwigluPermutedGateUp,
        act_sf: torch.Tensor,
        alpha: torch.Tensor,
        out_scale: torch.Tensor,
        tile_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """fp32 GEMM of the dequantized operands (TF32 off) times alpha, rounded to BF16;
        columns put back in ``[gate | up]`` order; ``bf16(silu(gate) * up)`` in fp32 with
        torch's sigmoid; `fp4_quantize`'s native-torch NVFP4 with swizzled scales.
        `tile_rows` changes nothing and is ignored."""
        weight, weight_scale = gate_up.weight, gate_up.weight_scale
        m, half = act_fp4.shape
        n = weight.shape[0]
        k = half * 2
        d = n // 2
        a = dequantize(act_fp4, unswizzle_sf(act_sf, m, k // SF_VEC))
        w = dequantize(weight, unswizzle_sf(weight_scale, n, k // SF_VEC))
        with true_fp32_matmul():
            h_perm = (alpha.float().reshape(()) * (a @ w.t())).to(torch.bfloat16)
        del a, w
        inv = torch.argsort(gate_up_swiglu_row_permutation(n).to(h_perm.device))
        h = h_perm[:, inv].float()
        gate, up = h[:, :d], h[:, d:]
        act = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16)
        return fp4_quantize.reference(act, out_scale, SF_VEC, False, True)

    def is_valid(
        self,
        act_fp4: torch.Tensor,
        gate_up: SwigluPermutedGateUp,
        act_sf: torch.Tensor,
        alpha: torch.Tensor,
        out_scale: torch.Tensor,
        tile_rows: int,
    ) -> None:
        # The GEMM's column order is the weight's row order: an unpermuted weight is a
        # different SwiGLU pairing, computed without complaint.
        assert isinstance(gate_up, SwigluPermutedGateUp), (
            "gate_up must be the SwigluPermutedGateUp that permute_gate_up_for_swiglu_epilogue "
            "returns"
        )
        weight, weight_scale = gate_up.weight, gate_up.weight_scale
        # The op loads alpha[0] and out_scale[0] and reads both scale buffers over their
        # padded rectangles without checking their lengths.
        assert alpha.numel() == 1 and out_scale.numel() == 1, (
            "alpha and out_scale must hold exactly one element"
        )
        k = act_fp4.shape[1] * 2
        assert act_sf.numel() >= swizzled_sf_numel(act_fp4.shape[0], k // SF_VEC), (
            "act_sf is shorter than the padded swizzled rectangle of the activation"
        )
        assert weight_scale.numel() >= swizzled_sf_numel(weight.shape[0], k // SF_VEC), (
            "weight_scale is shorter than the padded swizzled rectangle of the weight"
        )


nvfp4_gate_up_swiglu_nvfp4 = Nvfp4GateUpSwigluNvfp4()
