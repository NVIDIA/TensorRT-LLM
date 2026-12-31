# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private mid-M MXFP8 activation shared by the two DEP24 KDA verify projections."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class Dep24VerifyQuant(OpWrapper):
    """Return E4M3 rows and UE8M0 scales in K-tile, row-block, R128c4 order."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="thirty k5 requests", spec=dict(rows=180)),
        Cell(why="full wide k5 graph", spec=dict(rows=192)),
        Cell(why="34 local DEP24 k5 requests", spec=dict(rows=204)),
    )

    @staticmethod
    def serves(
        x: torch.Tensor,
        first_weight: torch.Tensor,
        first_scale: torch.Tensor,
        second_weight: torch.Tensor,
        second_scale: torch.Tensor,
    ) -> bool:
        from ....kernels.gemm import mxfp8_lowm_gemm as g
        from .mx_prequant import mid_layout

        m, k = x.shape
        if k != 7168 or not (160 < m <= 192 or m == 204):
            return False
        blocks = (m + 127) // 128
        return all(
            g.can_run_mxfp8_lowm(x, w, scales) and mid_layout(m, *w.shape) == blocks
            for w, scales in ((first_weight, first_scale), (second_weight, second_scale))
        )

    def __call__(
        self, rows: torch.Tensor, *, use_pdl: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import cuda.bindings.driver as cuda
        import cutlass

        from ....kernels.gemm import mxfp8_lowm_gemm as g
        from .mx_prequant import alloc

        m, k = rows.shape
        blocks = (m + 127) // 128
        codes, scales = alloc(m, k, blocks, rows.device)
        g._compiled_mid_quant(k, blocks, use_pdl)(
            g._gmem_ptr(cutlass.BFloat16, rows),
            g._gmem_ptr(cutlass.Float8E4M3FN, codes),
            g._gmem_ptr(cutlass.Uint8, scales),
            cutlass.Int32(m),
            cuda.CUstream(torch.cuda.current_stream(rows.device).cuda_stream),
        )
        return codes, scales

    def is_valid(self, rows: torch.Tensor, *, use_pdl: bool = True) -> None:
        if (
            rows.ndim != 2
            or rows.shape[1] != 7168
            or not (160 < rows.shape[0] <= 192 or rows.shape[0] == 204)
            or rows.dtype != torch.bfloat16
            or not rows.is_cuda
            or not rows.is_contiguous()
            or rows.data_ptr() % 16
        ):
            raise ValueError(
                "Expected contiguous, 16-byte-aligned CUDA BF16 [M, 7168] with M=161..192 or 204"
            )

    def reference(
        self, rows: torch.Tensor, *, use_pdl: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = rows.shape
        values = rows.float().reshape(m, k // 32, 32)
        peak = values.abs().amax(dim=-1).clamp_min(1.0e-4)
        exponent = torch.ceil(torch.log2(peak / 448.0)).int()
        codes = torch.ldexp(values, -exponent.unsqueeze(-1)).to(torch.float8_e4m3fn)
        blocks = (m + 127) // 128
        padded = torch.full((blocks * 128, k // 32), 127, dtype=torch.uint8, device=rows.device)
        padded[:m] = (exponent + 127).to(torch.uint8)
        scales = padded.reshape(blocks, 4, 32, k // 128, 4).permute(3, 0, 2, 1, 4).contiguous()
        return codes.reshape_as(rows), scales.flatten()


dep24_verify_quant = Dep24VerifyQuant()
