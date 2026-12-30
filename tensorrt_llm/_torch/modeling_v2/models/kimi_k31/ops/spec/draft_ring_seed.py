# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seed a newly admitted generation request's FP8 DFlash2 ring from its transferred pages."""

import torch
from torch.cuda import device as cuda_device

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_draft_pages import (
    dflash2_seed_ring_from_pages,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.unified_draft_cache import (
    StandaloneDraftHistory,
)
from tensorrt_llm._utils import maybe_pin_memory


class Tep8DraftRingSeed(OpWrapper):
    """Copy the last window across all five layers as bytes before the first forward."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="Short prompt, wrapped windows, slot reuse and retry",
            spec={"admissions": ((10, 0, 223), (11, 1, 102114), (12, 0, 947310), (12, 0, 947310))},
        ),
        Cell(
            why="Two admissions use distinct private slots on the same rank",
            spec={"admissions": ((20, 0, 226739), (21, 1, 275185))},
        ),
    )

    def reference(self, manager, pools, ring, ring_table, ring_rows, ring_page_size, seeds):
        return dflash2_seed_ring_from_pages(
            manager, pools, ring, ring_table, ring_rows, ring_page_size, seeds
        )

    def __call__(self, manager, pools, ring, ring_table, ring_rows, ring_page_size, seeds):
        if not ring.is_cuda:
            return dflash2_seed_ring_from_pages(
                manager, pools, ring, ring_table, ring_rows, ring_page_size, seeds
            )
        # The graph capture check and Triton both use the current device and its current stream.
        with cuda_device(ring.device):
            return Tep8DraftRingSeed._seed_on_device(
                manager, pools, ring, ring_table, ring_rows, ring_page_size, seeds
            )

    @staticmethod
    def _seed_on_device(manager, pools, ring, ring_table, ring_rows, ring_page_size, seeds):
        if not (
            len(seeds) == 1
            and len(pools) == 5
            and torch.cuda.get_device_capability(ring.device) == (10, 3)
            and ring.dtype == torch.float8_e4m3fn
            and manager.tokens_per_block == 64
            and ring_page_size == 32
            and ring_rows == 1056
            and ring.ndim == 6
            and ring.shape[0] == 5
            and tuple(ring.shape[2:]) == (1, 1, 32, 576)
            and ring.is_contiguous()
            and ring_table.ndim == 2
            and ring_table.shape[1] >= 33
            and ring_table.is_contiguous()
            and ring_table.dtype == torch.int32
            and ring_table.device == ring.device
            and all(
                p.ndim == 3
                and p.shape[1:] == (64, 576)
                and p.is_contiguous()
                and p.dtype == ring.dtype
                and p.device == ring.device
                for p in pools
            )
        ):
            return dflash2_seed_ring_from_pages(
                manager, pools, ring, ring_table, ring_rows, ring_page_size, seeds
            )
        seed = seeds[0]
        first = seed.position - seed.valid_length
        if not (
            0 < seed.valid_length <= 1024 and first >= 0 and 0 <= seed.slot < ring_table.size(0)
        ):
            return dflash2_seed_ring_from_pages(
                manager, pools, ring, ring_table, ring_rows, ring_page_size, seeds
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("DFlash2 ring seeding runs eagerly, outside CUDA graph capture.")

        from ...kernels.spec.draft_ring_seed import copy_draft_ring

        history = StandaloneDraftHistory(seed.valid_length, seed.position)
        pages = manager.get_draft_block_indices([seed.request_id], [history])[0]
        first_page, last_page = first // 64, (seed.position - 1) // 64
        live = pages[first_page : last_page + 1]
        if (
            len(live) != last_page - first_page + 1
            or min(live) < 0
            or max(live) >= min(p.size(0) for p in pools)
        ):
            return dflash2_seed_ring_from_pages(
                manager, pools, ring, ring_table, ring_rows, ring_page_size, seeds
            )
        # Each admission owns fresh host storage until its asynchronous copy completes.
        host = maybe_pin_memory(torch.tensor(live, dtype=torch.int64, device="cpu"))
        copy_draft_ring(
            pools,
            ring,
            ring_table,
            host.to(ring.device, non_blocking=True),
            first,
            seed.valid_length,
            seed.slot,
        )


tep8_draft_ring_seed = Tep8DraftRingSeed()
