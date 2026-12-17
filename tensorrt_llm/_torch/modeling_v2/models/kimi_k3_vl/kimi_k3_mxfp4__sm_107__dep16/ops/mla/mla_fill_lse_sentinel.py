# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Arm the partial LSE entries the decode reduction reads with the FGS sentinel (``kernels/mla/mla_decode_fgs``)."""

import math
from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.mla.mla_decode_fgs import LATENT_DIM, LSE_PAD, LSE_TMA_SPLITS, fill_lse_sentinel

# Split partials are laid out for 128 query rows per tile; the KV tile of a split is 128 rows.
_WORKSPACE_ROWS = 128
_KV_TILE = 128
_F32_SENTINEL = -0x80000000


def _used_splits(kv_len: int, split_kv: int, planned: Optional[int]) -> Optional[int]:
    """The splits the decode kernel runs for one request (None: the reduction reads no partial LSE)."""
    local = split_kv if planned is None else max(min(planned, split_kv), 1)
    tiles = math.ceil(kv_len / _KV_TILE)
    per_cta = max(math.ceil(tiles / local), 1)
    local = math.ceil(tiles / per_cta)
    if planned is not None and local == 1:
        return None
    return local


class MlaFillLseSentinel(OpWrapper):
    """Write the fp32 sentinel (-0.0) into the partial LSE entries ``(request b, q tile, head row < num_heads,
    split < s_b)`` of the split workspace, with ``s_b`` the splits the decode kernel runs for request ``b``, and +0.0
    into the entries ``s_b <= split < min(split_kv, LSE_TMA_SPLITS)``. A planned request with one split stores its
    output directly and gets no writes. In place, returns None.

    ``split_workspace`` is the decode's uint8 split region: ``[rows 128, split_kv, 512]`` fp32 partial O per
    request and q tile, then the LSE entries, each ``LSE_PAD`` words wide with the value in word 0.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        *(
            Cell(
                why=f"decode chain, B={b}, 8K KV, planned splits, 96 heads",
                spec=dict(kv_lens=(8193,) * b, split_kv=split, planned=True),
            )
            for b, split in ((1, 32), (8, 32), (64, 16))
        ),
        Cell(
            why="ragged KV: one-split and empty requests read no LSE",
            spec=dict(kv_lens=(1, 128, 129, 8193, 65537, 0), split_kv=32, planned=True),
        ),
    )
    note = f"""
    One CTA of 256 threads per request and q tile. The reduction's TMA report_valid load reads {LSE_TMA_SPLITS}
    entries per head row, also the entries past the request's split count. All batch graphs share the workspace,
    so these entries can hold a stale sentinel: they get +0.0. Each entry is {LSE_PAD} fp32 words (one 16-byte
    chunk); only word 0 is written.
    """

    def __call__(
        self,
        split_workspace: torch.Tensor,
        num_heads: int,
        q_tiles: int,
        kv_lens: torch.Tensor,
        split_kv: int,
        plan: torch.Tensor,
    ) -> None:
        fill_lse_sentinel(
            split_workspace, num_heads, q_tiles, kv_lens, split_kv, plan, lse_pad=LSE_PAD
        )

    def reference(
        self,
        split_workspace: torch.Tensor,
        num_heads: int,
        q_tiles: int,
        kv_lens: torch.Tensor,
        split_kv: int,
        plan: torch.Tensor,
    ) -> None:
        words = split_workspace.view(torch.int32)
        batch = kv_lens.numel()
        lse_base = batch * q_tiles * _WORKSPACE_ROWS * split_kv * LATENT_DIM
        heads = torch.arange(num_heads, device=words.device)
        for tile in range(batch * q_tiles):
            b = tile // q_tiles
            used = _used_splits(int(kv_lens[b]), split_kv, int(plan[b]))
            if used is None:
                continue
            splits = torch.arange(min(split_kv, LSE_TMA_SPLITS), device=words.device)
            entry = tile * _WORKSPACE_ROWS * split_kv + heads[:, None] * split_kv + splits[None, :]
            value = torch.where(splits < used, _F32_SENTINEL, 0).to(torch.int32)
            words[lse_base + entry * LSE_PAD] = value.expand(num_heads, -1)

    def is_valid(
        self,
        split_workspace: torch.Tensor,
        num_heads: int,
        q_tiles: int,
        kv_lens: torch.Tensor,
        split_kv: int,
        plan: torch.Tensor,
    ) -> None:
        batch = kv_lens.numel()
        need = batch * q_tiles * _WORKSPACE_ROWS * split_kv * (LATENT_DIM + LSE_PAD) * 4
        assert split_workspace.numel() * split_workspace.element_size() >= need, (
            "the workspace is smaller than the partials of this batch; the fill writes past it"
        )
        assert num_heads <= _WORKSPACE_ROWS, "one q tile of at most 128 head rows"


mla_fill_lse_sentinel = MlaFillLseSentinel()
