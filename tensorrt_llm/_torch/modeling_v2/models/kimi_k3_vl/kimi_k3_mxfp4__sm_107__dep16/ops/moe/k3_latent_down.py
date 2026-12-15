# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 decode MoE latent down projection with the MXFP8 dispatch quantization (``kernels/moe/latent_down.py``)."""

from __future__ import annotations

from typing import Dict, Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.moe import latent_down as _latent_down

HIDDEN = _latent_down.HIDDEN
LATENT = _latent_down.LATENT
SF_VEC = _latent_down.SF_VEC
MAX_ROWS = _latent_down.MAX_ROWS


def _cell(rows: int, slot_wait: bool, why: str) -> Cell:
    return Cell(why=why, spec=dict(rows=rows, slot_wait=slot_wait))


def mxfp8_quantize_reference(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q e4m3 [M, N], sf uint8 [M, N / 32])`` of BF16 ``y``: per 32 columns the UE8M0 scale ``2^e`` with ``e`` the
    smallest exponent such that ``amax / 2^e <= 448`` (byte 0 for an all-zero block), the elements ``y / 2^e`` rounded
    to E4M3 (nearest even, saturating), -0 stored as +0."""
    m, n = y.shape
    blocks = y.float().view(m, n // SF_VEC, SF_VEC)
    amax = blocks.abs().amax(-1)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    exp = torch.where(amax > 0, exp, torch.full_like(exp, -127))
    q = (blocks / torch.exp2(exp).unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    q = q.view(torch.uint8)
    q = torch.where(q == 0x80, torch.zeros_like(q), q)
    sf = (exp + 127).to(torch.uint8)
    return q.view(m, n).view(torch.float8_e4m3fn), sf


def dequantize_mxfp8(q: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """FP32 values of MXFP8 ``q [M, N]`` with linear UE8M0 scales ``sf [M, N / 32]``."""
    m, n = q.shape
    scale = torch.exp2(sf.float() - 127.0)
    return (q.float().view(m, n // SF_VEC, SF_VEC) * scale.unsqueeze(-1)).view(m, n)


class K3MoeLatentDown(OpWrapper):
    """``x, x_sf = mxfp8(bf16(h @ w_down^T))`` for BF16 ``h [M, 7168]`` and ``w_down [3584, 7168]``, M <= 128: one
    swap-AB split-K GEMM over a cluster (the partials summed through DSMEM in rank order) with the MXFP8 quantization
    in its epilogue. ``x`` E4M3 ``[M, >=3584]`` and ``x_sf`` UE8M0 ``[M, >=112]`` (linear) are written and returned.

    ``slot_wait``: ``h`` is the -0-armed ``mix_latent`` slot that the pre-MoE mix still writes (the FGS consumer
    build): the weights stream from launch and each 16-byte activation chunk is TMA-checked against -0 and reloaded
    until it is valid, with no grid-dependency wait before the loads."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        _cell(1, False, "one decode token: tactic (64, 8, split 3, 8 stages)"),
        _cell(16, False, "last count of MMA N 16"),
        _cell(32, False, "MMA N 32"),
        _cell(64, False, "MMA N 64: the last count of the mix_latent window"),
        _cell(96, False, "MMA N 96"),
        _cell(128, False, "MAX_TOKENS_PER_RANK: MMA N 128, 4 stages"),
        _cell(1, True, "mix_latent consumer build, one token"),
        _cell(64, True, "mix_latent consumer build at the window's last count"),
    )
    note = """
    The GEMM sums K in another order than cuBLAS, so the BF16 result can differ from the FP32 product in the last
    bit; the quantization is the engine's MXFP8 recipe on that result (the scale from `amax * rcp.approx(448)`
    rounded up to a power of two), except that E4M3 -0 is stored as +0 (the slot sentinel of the next consumer).
    With `slot_wait` an `h` element that is exactly -0 at the start of a 16-byte chunk is read as not yet written:
    the producer never stores -0. Launched with PDL.
    """

    def __call__(
        self,
        h: torch.Tensor,
        w_down: torch.Tensor,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        slot_wait: bool = False,
        workspace: Optional[Dict[str, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _latent_down.run(h, w_down, x, x_sf, slot_wait=slot_wait, workspace=workspace)
        return x, x_sf

    def reference(
        self,
        h: torch.Tensor,
        w_down: torch.Tensor,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        slot_wait: bool = False,
        workspace: Optional[Dict[str, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The FP32 product (TF32 off) rounded once to BF16, then :func:`mxfp8_quantize_reference` (``x``, ``x_sf``,
        ``slot_wait`` and ``workspace`` are not read)."""
        with true_fp32_matmul():
            y = (h.float() @ w_down.float().t()).to(torch.bfloat16)
        return mxfp8_quantize_reference(y)

    def is_valid(
        self,
        h: torch.Tensor,
        w_down: torch.Tensor,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        slot_wait: bool = False,
        workspace: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        """The consumer build spins on a -0 chunk head forever: its input must hold none."""
        if slot_wait:
            heads = h.view(torch.int16).view(h.shape[0], -1, 8)[:, :, 0]
            assert not bool((heads == -32768).any()), (
                "a -0 chunk head in a slot input never becomes valid"
            )


k3_moe_latent_down = K3MoeLatentDown()
