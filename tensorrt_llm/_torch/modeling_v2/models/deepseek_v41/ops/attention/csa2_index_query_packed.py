# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small-M index-query projection with interleaved RoPE and E2M1/UE8M0 packing in one launch.

Wraps the engine's `mxfp8_lowm_index_query` (`modules/low_m_gemm.py`), which computes
`x @ dequant(weight).T`, applies interleaved RoPE to the last 64 channels of each 128-wide
index head, and packs the BF16 outputs bit for bit as CSA2's cache-write `split_job` does
(`data int8 [M, H, 64]`, `scales uint8 [M, H, 4]`), keeping the index-query packing off the
cache-write launch on small attention-TP decode-graph steps.
"""

from __future__ import annotations

from typing import Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .csa2_mxfp8_linear import _dequant, _lowm_fits
from .csa2_pack_rows import csa2_pack_rows
from .csa2_store_rows import csa2_rope_inplace

_HEAD_DIM = 128
_ROPE_DIM = 64


def csa2_index_query_packed_fits(m: int, weight: torch.Tensor, pos: torch.Tensor) -> bool:
    """Whether a decode-graph step of `m` rows runs `csa2_index_query_packed` (as stock's `_packs_index_q`)."""
    from tensorrt_llm._utils import is_blackwell_datacenter

    n, k = weight.shape
    return (
        is_blackwell_datacenter()
        and pos.dtype == torch.int32
        and n % _HEAD_DIM == 0
        and _lowm_fits(m, n, k, weight)
    )


class Csa2IndexQueryPacked(OpWrapper):
    """`(x [M, K] bf16, weight [H*128, K] e4m3, scale [H*128, K/32] uint8, scale_sw, pos [M] int32, cos_sin [P, 64]
    fp32)` -> `(data int8 [M, H, 64], scales uint8 [M, H, 4])`, the packed index queries the decode indexer reads."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="tep8 decode, one row: 32 index heads, K=1280", spec=dict(m=1, heads=32, k=1280)),
        Cell(why="tep8 decode, six rows: 32 index heads, K=1280", spec=dict(m=6, heads=32, k=1280)),
        Cell(
            why="tep8 decode, 16 rows (low-M edge): 32 index heads, K=1280",
            spec=dict(m=16, heads=32, k=1280),
        ),
    )
    note = """
    Bit for bit the plain low-M projection + RoPE + `csa2_store_rows` index-query packing (`mxfp8_lowm_index_query`).
    `scale` is only read by `reference` (the kernel reads the CUTLASS-swizzled `scale_sw`).
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        scale_sw: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_index_query

        return mxfp8_lowm_index_query(
            x if x.is_contiguous() else x.contiguous(),
            weight,
            scale_sw,
            pos,
            cos_sin.view(-1, 2, _ROPE_DIM // 2),
        )

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        scale_sw: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """fp32 product with dequantized weights rounded to bf16, rotated, then `csa2_pack_rows.reference`."""
        m = x.shape[0]
        heads = weight.shape[0] // _HEAD_DIM
        y = (x.float() @ _dequant(weight, scale).t()).to(torch.bfloat16).view(m, heads, _HEAD_DIM)
        y = csa2_rope_inplace.reference(y, pos, cos_sin)
        packed = csa2_pack_rows.reference(y.reshape(-1, _HEAD_DIM), "index")
        return (
            packed[:, :64].contiguous().view(torch.int8).view(m, heads, 64),
            packed[:, 64:].contiguous().view(m, heads, 4),
        )

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        scale_sw: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
    ) -> None:
        m, k = x.shape
        n, wk = weight.shape
        assert x.dtype == torch.bfloat16 and x.dim() == 2 and wk == k and m > 0
        assert weight.dtype == torch.float8_e4m3fn and weight.is_contiguous() and n % _HEAD_DIM == 0
        assert scale.dtype == torch.uint8 and scale.shape == (n, k // 32)
        assert scale_sw.dtype == torch.uint8
        assert pos.dtype == torch.int32 and pos.shape == (m,)
        assert (
            cos_sin.dtype == torch.float32
            and cos_sin.dim() == 2
            and cos_sin.is_contiguous()
            and cos_sin.shape[1] == _ROPE_DIM
        )


csa2_index_query_packed = Csa2IndexQueryPacked()
