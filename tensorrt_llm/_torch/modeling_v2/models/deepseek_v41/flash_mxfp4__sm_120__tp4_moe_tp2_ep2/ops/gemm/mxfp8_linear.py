# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dense projections over the checkpoint's MXFP8 weights on SM120: the activation quantized to MXFP8 and the
SM120 CUTLASS block-scaled MXFP8 GEMM.

The checkpoint stores every dense projection (attention Q-A, KV, Q-B, index Q-B, grouped O-A, O-B and the Engram WKV)
as E4M3 with 32x32 UE8M0 block scales; the loader expands those to per-row 1x32 scales exactly
(`deepseek_v41.ops.attention.csa2_mxfp8_linear.mxfp8_row_scales`) and `mxfp8_weight_scales` swizzles them once into the
128x4 layout the GEMM reads. The E4M3 weight bytes are the checkpoint's, never requantized.

Per call: `trtllm::mxfp8_quantize(x, swizzled=True)` (UE8M0 scale per 32 activation values, E4M3 data) and
`trtllm::flashinfer_mm_mxfp8`, FlashInfer's `mm_mxfp8` on its CUTLASS backend, which on SM12x JIT-builds the SM120
block-scaled MXFP8 GEMM (`mxfp8_gemm_cutlass_sm120`: 128x{32,64,128}x128 tiles, cluster 1x1x1, FP32 accumulation, bf16
out). This is the pair Modeling V1's `MXFP8LinearMethod` runs on SM120, where the native TensorRT-LLM MXFP8 GEMM is not
built (`_mxfp8_flashinfer_only`), and the per-group O-A loop of its CSA2 module on a block-32 checkpoint.

A grouped weight `[G, N, K]` (the grouped O-A) projects each group's `K` columns of `x` with its own weight: one
quantization and one GEMM per group, the outputs side by side.
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize

_BLOCK = 32


def mxfp8_weight_scales(scale: torch.Tensor) -> torch.Tensor:
    """Per-row 1x32 UE8M0 scales `[N, K/32]` (or `[G, N, K/32]`) uint8 -> the 128x4-swizzled scales the GEMM reads,
    `[pad128(N) * pad4(K/32)]` (or one such row per group, `[G, ...]`). A setup helper: run once at load."""
    out = torch.ops.trtllm.block_scale_interleave(scale.contiguous())
    return out.view(scale.shape[0], -1) if scale.dim() == 3 else out


def unswizzle_sf(sf: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """The inverse of `mxfp8_weight_scales` for one matrix: the 128x4-swizzled scale bytes of a `[rows, cols]` scale
    matrix (`torch.ops.trtllm.block_scale_interleave`'s layout: `[rows/128, cols/4, 32, 4, 4]` over (row tile, column
    tile, row % 32, (row % 128) / 32, column % 4), rows padded to 128 and columns to 4) -> the row-major `[rows, cols]`
    matrix. Plain torch; the references of this target's MXFP8 / MXFP4 ops read their swizzled scales through it."""
    rp, cp = -(-rows // 128) * 128, -(-cols // 4) * 4
    atoms = sf.reshape(-1)[: rp * cp].reshape(rp // 128, cp // 4, 32, 4, 4).permute(0, 3, 2, 1, 4)
    return atoms.reshape(rp, cp)[:rows, :cols]


class Mxfp8Linear(OpWrapper):
    """`y = mxfp8(x) @ W.T`, bf16 `[M, N]`; for a grouped `W` `[G, N, K]`, `y[:, gN:(g+1)N] = mxfp8(x[:, gK:(g+1)K]) @
    W[g].T`, bf16 `[M, G*N]`.

    `x` bf16 `[M, K]` (grouped: `[M, G*K]`) with unit column stride; `weight` the checkpoint's E4M3 `[N, K]` (grouped:
    `[G, N, K]`), contiguous; `weight_scale` its swizzled UE8M0 scales from `mxfp8_weight_scales` (grouped: `[G, S]`).
    `mxfp8(x)` is `x` quantized to MXFP8 (one UE8M0 power-of-two scale per 32 values of a row, E4M3 data), as the
    engine's MXFP8 linears quantize their input.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="sm120 tp4 decode, one row: the fused Q-A | KV projection (1280 + 512 rows of the weight)",
            spec=dict(m=1, n=1792, k=5120),
        ),
        Cell(
            why="sm120 tp4, the largest decode graph (128 rows): fused Q-A | KV, one full 128-row scale tile",
            spec=dict(m=128, n=1792, k=5120),
        ),
        Cell(
            why="sm120 tp4 prefill chunk of 8192 rows: fused Q-A | KV",
            spec=dict(m=8192, n=1792, k=5120),
        ),
        Cell(
            why="sm120 tp4 decode of 37 rows (a partial 128-row scale tile): Q-B of the rank's 16 heads of 512",
            spec=dict(m=37, n=8192, k=1280),
        ),
        Cell(
            why="sm120 tp4 prefill of 2000 rows: Q-B of the rank's 16 heads",
            spec=dict(m=2000, n=8192, k=1280),
        ),
        Cell(
            why="sm120 tp4 decode of 128 rows: index Q-B (all 32 index heads of 128, replicated on every rank)",
            spec=dict(m=128, n=4096, k=1280),
        ),
        Cell(
            why="sm120 tp4 decode, one row: grouped O-A over the rank's 2 of 8 groups (1024 x 4096 each)",
            spec=dict(m=1, n=1024, k=4096, groups=2),
        ),
        Cell(
            why="sm120 tp4 decode of 128 rows: grouped O-A, two groups",
            spec=dict(m=128, n=1024, k=4096, groups=2),
        ),
        Cell(
            why="sm120 tp4 prefill chunk of 8192 rows: grouped O-A, two groups",
            spec=dict(m=8192, n=1024, k=4096, groups=2),
        ),
        Cell(
            why="sm120 tp4 decode, one row: O-B over the rank's 2048 latent columns (row-parallel)",
            spec=dict(m=1, n=5120, k=2048),
        ),
        Cell(
            why="sm120 tp4 prefill of 3000 rows: O-B",
            spec=dict(m=3000, n=5120, k=2048),
        ),
        Cell(
            why="Engram WKV, all 25600 output columns (eager steps: every rank projects the summed lookup), 300 rows",
            spec=dict(m=300, n=25600, k=6144),
        ),
        Cell(
            why="Engram WKV, this rank's 6400-column shard at tp4 (the precomputed decode path), 16 rows",
            spec=dict(m=16, n=6400, k=6144),
        ),
    )
    note = """
    `reference` quantizes the activation with the same rule (`mxfp8_quantize.reference`, bit for bit the kernel's), so
    the op and the reference differ only in the order of the FP32 accumulation and the one rounding to bf16: the test
    gates them within bf16 steps. Every cell has N a multiple of 128 and K a multiple of 128 (no scale padding in the
    weight); other N, K are not driven. Small steps are not fast here (the GEMM's smallest tile is 128 rows): this is
    the baseline kernel, not a decode-tuned one.
    """

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        if weight.dim() == 2:
            data, scales = torch.ops.trtllm.mxfp8_quantize(
                x if x.is_contiguous() else x.contiguous(), True
            )
            return torch.ops.trtllm.flashinfer_mm_mxfp8(
                data, scales, weight, weight_scale, torch.bfloat16
            )
        g, _, k = weight.shape
        xg = x.view(x.shape[0], g, k)
        out = []
        for i in range(g):
            data, scales = torch.ops.trtllm.mxfp8_quantize(xg[:, i].contiguous(), True)
            out.append(
                torch.ops.trtllm.flashinfer_mm_mxfp8(
                    data, scales, weight[i], weight_scale[i], torch.bfloat16
                )
            )
        return torch.cat(out, dim=1)

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        """The activation quantized by `mxfp8_quantize.reference` and dequantized, times the dequantized weight, in
        FP32 (TF32 off), rounded once to bf16."""
        grouped = weight.dim() == 3
        weights = weight if grouped else weight.unsqueeze(0)
        scales = weight_scale if grouped else weight_scale.unsqueeze(0)
        g, n, k = weights.shape
        m = x.shape[0]
        xg = x.reshape(m, g, k)
        out = []
        for i in range(g):
            data, sb = mxfp8_quantize.reference(xg[:, i], False, _BLOCK)
            a = data.float() * torch.exp2(sb.float() - 127).view(m, k // _BLOCK).repeat_interleave(
                _BLOCK, 1
            )
            ws = unswizzle_sf(scales[i], n, k // _BLOCK)
            w = weights[i].float() * torch.exp2(ws.float() - 127).repeat_interleave(_BLOCK, 1)
            with true_fp32_matmul():
                out.append(a @ w.t())
        return torch.cat(out, dim=1).to(torch.bfloat16)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> None:
        # The GEMM reads `weight` as dense column-major [K, N] (`weight.t()` of a contiguous [N, K]): a strided weight
        # (a column slice, say) is read as if it were dense and gives a wrong product without an error.
        assert weight.dtype == torch.float8_e4m3fn and weight.dim() in (2, 3), (
            "weight is the checkpoint's E4M3 [N, K] or grouped [G, N, K]"
        )
        assert weight.is_contiguous(), "weight must be contiguous: the GEMM reads it as dense rows"
        assert x.dtype == torch.bfloat16 and x.dim() == 2 and x.stride(-1) == 1, (
            "x is bf16 [M, K] (grouped: [M, G*K]) with unit column stride"
        )
        groups = weight.shape[0] if weight.dim() == 3 else 1
        assert x.shape[1] == groups * weight.shape[-1], "x carries K (grouped: G*K) columns"
        assert weight_scale.dtype == torch.uint8 and weight_scale.is_contiguous(), (
            "weight_scale is the swizzled UE8M0 scales of `mxfp8_weight_scales`"
        )


mxfp8_linear = Mxfp8Linear()
