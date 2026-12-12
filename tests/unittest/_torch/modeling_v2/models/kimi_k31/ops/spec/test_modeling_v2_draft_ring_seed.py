# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Kimi K3.1 SM103 FP8 DFlash2 draft ring seeder (``Tep8DraftRingSeed``)."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_draft_pages import RingSeed
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.draft_ring_seed import (
    Tep8DraftRingSeed,
    tep8_draft_ring_seed,
)


class _StubDraftManager:
    """Minimal draft cache manager returning deterministic page tables for ``Tep8DraftRingSeed``."""

    def __init__(self, page_map: dict[int, list[int]], tokens_per_block: int = 64) -> None:
        self.tokens_per_block = tokens_per_block
        self._page_map = page_map

    def get_draft_block_indices(self, request_ids, histories):
        return [self._page_map[rid] for rid in request_ids]


def _make_inputs(admissions: tuple[tuple[int, int, int], ...], device: torch.device):
    num_layers = 5
    tokens_per_block = 64
    ring_page_size = 32
    ring_rows = 1056
    ring_pages_per_slot = ring_rows // ring_page_size
    num_slots = max(slot for _, slot, _ in admissions) + 1
    num_pool_pages = 32

    gen = torch.Generator(device="cpu").manual_seed(202612)
    # Build deterministic FP8 bytes via uint8 view so exact byte parity is tested.
    pools = [
        torch.randint(
            0,
            256,
            (num_pool_pages, tokens_per_block, 576),
            generator=gen,
            dtype=torch.uint8,
        )
        .view(torch.float8_e4m3fn)
        .to(device)
        for _ in range(num_layers)
    ]

    ring_pages_total = num_slots * ring_pages_per_slot
    ring_ref = torch.zeros(
        (num_layers, ring_pages_total, 1, 1, ring_page_size, 576),
        dtype=torch.uint8,
        device=device,
    ).view(torch.float8_e4m3fn)
    ring_got = ring_ref.clone()
    ring_table = torch.arange(ring_pages_total, dtype=torch.int32, device=device).view(
        num_slots, ring_pages_per_slot
    )

    page_map: dict[int, list[int]] = {}
    seeds: list[RingSeed] = []
    for idx, (rid, slot, position) in enumerate(admissions):
        valid_len = min(position, 1024)
        total_pages = (position + tokens_per_block - 1) // tokens_per_block
        page_map[rid] = [(idx * 5 + p) % num_pool_pages for p in range(total_pages)]
        seeds.append(
            RingSeed(
                request_id=rid,
                slot=slot,
                valid_length=valid_len,
                position=position,
            )
        )
    manager = _StubDraftManager(page_map, tokens_per_block=tokens_per_block)
    return manager, pools, ring_ref, ring_got, ring_table, ring_rows, ring_page_size, seeds


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="Tep8DraftRingSeed Triton kernel targets SM 10.3",
)
@pytest.mark.parametrize(
    "cell", Tep8DraftRingSeed.CELLS, ids=[c.why[:50] for c in Tep8DraftRingSeed.CELLS]
)
def test_certified_cells_sm103(cell) -> None:
    """Bit-identical FP8 ring seeding against ``Tep8DraftRingSeed.reference`` across certified cells."""
    manager, pools, ring_ref, ring_got, ring_table, ring_rows, ring_page_size, seeds = _make_inputs(
        cell.spec["admissions"], torch.device("cuda")
    )
    for seed in seeds:
        tep8_draft_ring_seed.reference(
            manager, pools, ring_ref, ring_table, ring_rows, ring_page_size, [seed]
        )
        tep8_draft_ring_seed(
            manager, pools, ring_got, ring_table, ring_rows, ring_page_size, [seed]
        )
        assert torch.equal(ring_got.view(torch.uint8), ring_ref.view(torch.uint8))
