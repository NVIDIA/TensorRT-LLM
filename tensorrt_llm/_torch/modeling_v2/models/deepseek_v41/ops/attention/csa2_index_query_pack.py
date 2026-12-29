# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A decode-graph step's index queries projected, rotated and packed as the cache write packs them, in one low-M
launch (`low_m_gemm.mxfp8_lowm_index_query`): SM107's LL kernel (`sm107_ll`) or the CuTe low-M kernel (SM103 and
SM107)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .csa2_mxfp8_linear import csa2_mxfp8_linear
from .csa2_pack_rows import csa2_pack_rows

_HEAD = 128  # channels of an index head: 64 E2M1 data bytes and 4 UE8M0 scales per row


def csa2_index_query_pack_prime(m: int, weight: torch.Tensor, rope_rows: int) -> None:
    """Build the CuTe form of `m` rows over `weight` with a `rope_rows`-row RoPE table now (a setup helper, at load):
    the kernel specializes on the table's row count, and a CUDA-graph capture cannot build it."""
    from tensorrt_llm._torch.modules.low_m_gemm import prime_lowm_index_query

    prime_lowm_index_query(m, weight, rope_rows)


class Csa2IndexQueryPack(OpWrapper):
    """`rope(x @ dequant(W).T)` of bf16 `x` `[m, K]` and E4M3 `W` `[H * 128, K]`, each head packed as index queries
    `(int8 [m, H, 64], uint8 [m, H, 4])`; `rms_norm` (`sm107_ll`) and `rope_ready` as in `csa2_mxfp8_linear`."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="tep8 decode on SM107 (`sm107_ll`): one request of six rows, 32 heads over the 1280-wide latent",
            spec=dict(m=6, heads=32, k=1280, ll=True),
        ),
        Cell(
            why="six rows on the CuTe low-M kernel (no `sm107_ll`)",
            spec=dict(m=6, heads=32, k=1280, ll=False),
        ),
        Cell(
            why="tep8 LL decode on SM107: a candidate consumer's six rows over the raw latent, its norm folded in",
            spec=dict(m=6, heads=32, k=1280, ll=True, rms=True),
        ),
        Cell(
            why="the same six rows with final positions (`rope_ready`): its RoPE operands load before its wait",
            spec=dict(m=6, heads=32, k=1280, ll=True, rms=True, rope_ready=True),
        ),
    )
    note = (
        "FP32 products of the exactly dequantized weights in the kernel's K order, the RoPE in FP32, one BF16 "
        "rounding, then E2M1 with a UE8M0 scale per 32 values: the reference's bytes up to rare rounding ties. "
        "A folded norm rounds `x * gamma` to BF16 and scales the FP32 sums by the row's 1/rms."
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        scale_sw: torch.Tensor,
        positions: torch.Tensor,
        cos_sin: torch.Tensor,
        sm107_ll: bool = False,
        rms_norm: Optional[Tuple[torch.Tensor, float]] = None,
        rope_ready: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_index_query

        return mxfp8_lowm_index_query(
            x,
            weight,
            scale_sw,
            positions,
            cos_sin,
            sm107_ll=sm107_ll,
            rms_norm=rms_norm,
            rope_ready=rope_ready,
        )

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        scale_sw: torch.Tensor,
        positions: torch.Tensor,
        cos_sin: torch.Tensor,
        sm107_ll: bool = False,
        rms_norm: Optional[Tuple[torch.Tensor, float]] = None,
        rope_ready: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """`csa2_mxfp8_linear.reference` with the RoPE of 128-wide heads, packed by `csa2_pack_rows.reference`."""
        m, heads = x.shape[0], weight.shape[0] // _HEAD
        alpha = torch.ones(1, dtype=torch.float32, device=x.device)
        y = csa2_mxfp8_linear.reference(
            x, weight, scale, scale_sw, alpha, 0, (positions, cos_sin, _HEAD), rms_norm
        )
        rows = csa2_pack_rows.reference(y.reshape(-1, _HEAD), "index").view(m, heads, -1)
        data, scales = rows.split(_HEAD // 2, dim=-1)
        return data.contiguous().view(torch.int8), scales.contiguous()

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        scale_sw: torch.Tensor,
        positions: torch.Tensor,
        cos_sin: torch.Tensor,
        sm107_ll: bool = False,
        rms_norm: Optional[Tuple[torch.Tensor, float]] = None,
        rope_ready: bool = False,
    ) -> None:
        assert x.dim() == 2 and x.dtype == torch.bfloat16 and x.is_cuda
        assert weight.dtype == torch.float8_e4m3fn and weight.shape[1] == x.shape[1]
        assert weight.shape[0] % _HEAD == 0, "whole 128-wide heads"
        assert scale.dtype == scale_sw.dtype == torch.uint8
        assert positions.numel() >= x.shape[0]
        if rms_norm is not None:
            assert sm107_ll, "the folded norm is the SM107 LL kernel's"
            assert rms_norm[0].dtype == torch.bfloat16 and rms_norm[0].shape == (x.shape[1],)


csa2_index_query_pack = Csa2IndexQueryPack()
