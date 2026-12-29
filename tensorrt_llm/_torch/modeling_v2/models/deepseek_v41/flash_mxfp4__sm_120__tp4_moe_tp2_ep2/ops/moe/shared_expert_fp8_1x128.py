# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This rank's piece of the shared expert on the engine's SM120 FP8 block-scale GEMM (`torch.ops.trtllm.
fp8_block_scaling_gemm`, its SM120 CUTLASS kernel: E4M3 operands, 1x128 UE8M0 scales on both sides), as the built-in
model's `FP8BlockScalesLinearMethod` runs a linear on SM120: `x -> FP8 1x128 -> GEMM(gate | up) -> clamped SwiGLU ->
FP8 1x128 -> GEMM(down)`."""

from __future__ import annotations

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

K_BLOCK = 128  # the GEMM's scale block along K (one UE8M0 scale per row per 128 columns)

# DeepSeek-V4.1-Flash at tp4: hidden 5120, the shared expert's intermediate 2304 split four ways (576 per rank),
# padded to the K block (640), SwiGLU limit 10.
_GEOMETRY = dict(hidden=5120, part=576, part_p=640, limit=10.0)


def packed_row_scales(scale: torch.Tensor) -> torch.Tensor:
    """fp32 power-of-two per-row scales `[N, K/128]` -> the GEMM's operand: UE8M0 bytes packed four to an int32,
    MN-major and TMA-aligned (`get_col_major_tma_aligned_packed_tensor`, the layout the engine's
    `transform_sf_into_required_layout` produces for SM120). A setup helper, not an entry."""
    from tensorrt_llm.quantization.utils.fp8_utils import get_col_major_tma_aligned_packed_tensor

    return get_col_major_tma_aligned_packed_tensor(scale.float().contiguous())


def row_scales(sf: torch.Tensor, k: int) -> torch.Tensor:
    """`packed_row_scales`' int32 operand -> the fp32 per-row scales `[N, k/128]` it holds. Plain torch."""
    from tensorrt_llm._torch.modules.shared_expert_scales import unpack_shared_scale_bytes

    b = unpack_shared_scale_bytes(sf)
    return torch.exp2(b[:, : k // K_BLOCK].float() - 127.0)


def _dequant(w: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    return w.float() * row_scales(sf, w.shape[1]).repeat_interleave(K_BLOCK, dim=1)


class SharedExpertFp81x128(OpWrapper):
    """`y = W2 (silu(min(W1 x, limit)) * clamp(W3 x, -limit, limit))`, bf16 `[n, H]` in and out, on this rank's piece
    of the intermediate width: `w13` E4M3 `[2P, H]` is the piece's w1 (gate) rows then its w3 (up) rows, `w2` E4M3
    `[H, P]` the same piece as columns, `P` a multiple of 128 (zero rows / columns past the real piece add exactly
    zero: `silu(0) * 0`). `sf13` / `sf2` are their per-row 1x128 UE8M0 scales as `packed_row_scales` packs them.
    `limit` is the checkpoint's SwiGLU limit (0: unclamped). Both activations are quantized to E4M3 with one
    power-of-two scale per row per 128 columns (`per_token_quant_and_transform`, rounded up), as the engine's SM120
    linear does.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(why="one row: a one-request decode step", spec=dict(n=1, **_GEOMETRY)),
        Cell(why="128 rows: the largest decode CUDA-graph size", spec=dict(n=128, **_GEOMETRY)),
        Cell(
            why="1001 rows: a prefill step that is not a multiple of 4 or 128 rows",
            spec=dict(n=1001, **_GEOMETRY),
        ),
        Cell(why="an 8192-row prefill chunk", spec=dict(n=8192, **_GEOMETRY)),
    )
    note = (
        "The reference keeps both activations unquantized: the gate is the error of two E4M3 1x128 quantizations "
        "(see the test)."
    )

    def __call__(self, x: torch.Tensor, w13, sf13, w2, sf2, limit: float) -> torch.Tensor:
        from tensorrt_llm._torch.modules.swiglu import swiglu
        from tensorrt_llm.quantization.utils.fp8_utils import per_token_quant_and_transform

        a, a_sf = per_token_quant_and_transform(x)
        gu = torch.ops.trtllm.fp8_block_scaling_gemm(a, w13, a_sf, sf13)
        h = swiglu(gu, swiglu_limit=limit if limit > 0 else None)
        b, b_sf = per_token_quant_and_transform(h)
        return torch.ops.trtllm.fp8_block_scaling_gemm(b, w2, b_sf, sf2)

    def reference(self, x: torch.Tensor, w13, sf13, w2, sf2, limit: float) -> torch.Tensor:
        """fp32 over the dequantized weights and the unquantized activations."""
        p = w2.shape[1]
        gu = x.float() @ _dequant(w13, sf13).t()
        gate, up = gu[:, :p], gu[:, p:]
        if limit > 0:
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        return ((F.silu(gate) * up) @ _dequant(w2, sf2).t()).to(torch.bfloat16)

    def is_valid(self, x: torch.Tensor, w13, sf13, w2, sf2, limit: float) -> None:
        # The quantizer reads `x` as dense rows; the down GEMM's K (the piece) must be whole 128-column blocks or its
        # last block's scale covers columns of the next row.
        assert x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
        p = w2.shape[1]
        assert p % K_BLOCK == 0 and w13.shape == (2 * p, x.shape[1]) and w2.shape[0] == x.shape[1]
        assert sf13.dtype == sf2.dtype == torch.int32
        assert sf13.shape[0] == 2 * p and sf2.shape[0] == x.shape[1], "one scale row per weight row"


shared_expert_fp8_1x128 = SharedExpertFp81x128()
