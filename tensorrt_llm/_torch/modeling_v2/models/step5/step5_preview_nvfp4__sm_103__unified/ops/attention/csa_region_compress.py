# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize each complete eight-token region as a BF16 indexer key."""

from __future__ import annotations

from typing import NamedTuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.csa_kz_compress_fused import triton_csa_region_compress

#: Tokens per region (`sparse_config.region_block_size`).
REGION_SIZE = 8
#: Indexer key width (`sparse_config.proxy_dim`).
PROXY_DIM = 256
#: Floor on a channel's softmax denominator, the oracle's guard against 0 / 0.
DENOMINATOR_FLOOR = 1e-20
#: Largest region count one call carries: max_seq_len 9216 / 8.
MAX_REGIONS = 1152


class RegionSummaryExpectation(NamedTuple):
    """What `reference` returns: the exact-arithmetic answer and what a
    correct fp32 evaluation may differ from it by.

    The output summary is rounded once to BF16. The magnitude is, per channel,
    `sum_t w_t |k_t| / max(sum_t w_t, floor)`: the scale an fp32 evaluation's
    rounding error is proportional to (it equals `|unrounded|` when the
    region's keys share a sign, and exceeds it where they cancel).
    """

    summary: torch.Tensor
    unrounded: torch.Tensor
    magnitude: torch.Tensor


class CsaRegionCompress(OpWrapper):
    """For region `r`, token `t < 8`, channel `d`, with `m_r` the largest `z`
    in the region over both the token and the channel axis::

        w[r, t, d] = exp(z[r, t, d] - m_r)
        den[r, d]  = sum_t w[r, t, d]
        s[r, d]    = sum_t w[r, t, d] * k[r, t, d] / max(den[r, d], 1e-20)   (0 where den == 0)
        out[r, d]  = bf16(s[r, d])

    The per-channel softmax runs in FP32 with one shift shared by the entire
    region. The caller gathers complete regions from the paged index plane and
    the pending tail. This operator returns a contiguous [R, D] BF16 tensor.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode: one region completes, checkpoint scale",
            spec=dict(regions=1),
        ),
        Cell(
            why="decode at max batch 128, every request completes a region",
            spec=dict(regions=128),
        ),
        Cell(
            why="chunked prefill: one 512-token chunk, 64 regions",
            spec=dict(regions=64),
        ),
        Cell(
            why="8192-token prefill chunk, 1024 regions",
            spec=dict(regions=1024),
        ),
        Cell(
            why="envelope: 1152 regions, max_seq_len 9216 / 8, bf16 out",
            spec=dict(regions=MAX_REGIONS),
        ),
        Cell(
            why="channel logit gaps 0..120 nats: the floor and underflow",
            spec=dict(regions=128, dist="spread"),
        ),
        Cell(
            why="uniform logits at a BF16 tie round to the even value",
            spec=dict(regions=2, dist="midpoint"),
        ),
        Cell(
            why="large keys retain their range",
            spec=dict(regions=2, dist="large"),
        ),
    )

    note = """
    K and Z have shape [regions, 8, 256]. K follows layer normalization and
    RoPE, and Z contains raw logits. The maximum over all tokens and channels
    keeps the denominator floor effective for channels whose best logit lies
    more than 46 nats below the region maximum. An empty input returns [0, 256].
    """

    def __call__(
        self,
        k: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        if (
            k.is_cuda
            and z.is_cuda
            and k.dim() == 3
            and k.shape == z.shape
            and k.stride(2) == 1
            and z.stride(2) == 1
            and k.shape[1] > 0
            and (k.shape[1] & (k.shape[1] - 1)) == 0
            and k.shape[2] > 0
            and (k.shape[2] & (k.shape[2] - 1)) == 0
        ):
            return triton_csa_region_compress(k, z)
        logits = z.float()
        shift = logits.amax(dim=(1, 2), keepdim=True)
        weights = torch.exp(logits - shift)
        denominator = weights.sum(dim=1)
        numerator = (weights * k.float()).sum(dim=1)
        summary = torch.where(
            denominator > 0.0, numerator / denominator.clamp_min(DENOMINATOR_FLOOR), 0.0
        )
        return summary.to(torch.bfloat16)

    def reference(
        self,
        k: torch.Tensor,
        z: torch.Tensor,
    ) -> RegionSummaryExpectation:
        """The same formula in float64, rounded once to bf16.

        float64 because the entry already computes in fp32, so an fp32
        reference would be the same arithmetic. The comparison band is derived
        from `magnitude` in the test.
        """
        logits = z.double()
        keys = k.double()
        weights = torch.exp(logits - logits.amax(dim=(1, 2), keepdim=True))
        denominator = weights.sum(dim=1)
        floored = denominator.clamp_min(DENOMINATOR_FLOOR)
        unrounded = torch.where(denominator > 0.0, (weights * keys).sum(dim=1) / floored, 0.0)
        magnitude = torch.where(denominator > 0.0, (weights * keys.abs()).sum(dim=1) / floored, 0.0)
        summary = unrounded.to(torch.bfloat16)
        return RegionSummaryExpectation(summary, unrounded, magnitude)

    def is_valid(
        self,
        k: torch.Tensor,
        z: torch.Tensor,
    ) -> None:
        # Measured: a z of [R, T, 1] or [1, T, D] beside a [R, T, D] k
        # broadcasts and returns [R, D] computed from the wrong logits.
        assert k.dim() == 3 and k.shape == z.shape, (
            f"k {tuple(k.shape)} and z {tuple(z.shape)} must both be [regions, tokens, "
            f"dim] and equal; a mismatch broadcasts silently instead of raising"
        )
        assert k.dtype == z.dtype == torch.bfloat16, "K and Z must be BF16"


csa_region_compress = CsaRegionCompress()
