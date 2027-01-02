# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The per-request split-KV plan of the MLA decode (``kernels/mla/mla_split_kv_plan``, one CuTe DSL CTA)."""

import math

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.mla import mla_split_kv_plan as _kernel
from ...kernels.mla.mla_decode_fgs import LSE_TMA_SPLITS


def _random_lens(count: int, seed: int) -> tuple:
    gen = torch.Generator().manual_seed(seed)
    return tuple(torch.randint(0, 131073, (count,), generator=gen).tolist())


class MlaSplitKvPlan(OpWrapper):
    """Write into ``plan[:num_requests]`` each request's split count for the KV lengths ``cache_seqs`` and return
    that view. Request ``i`` has ``tiles_i = max(ceil(kv_i / 128), 1)`` KV tiles; the longest request is cut into
    ``k`` pieces of ``max(ceil(longest / k), 4)`` tiles for the ``k`` in [1, 32] with the smallest
    ``ceil(sum(splits) * rows_per_request / wave_clusters) * (piece + 60)``, and request ``i`` takes
    ``clamp(ceil(tiles_i / piece), 1, LSE_TMA_SPLITS)`` splits (32, the reduction's TMA LSE box)."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        *(
            Cell(
                why=f"K3 decode, B={b}, 8K KV, 96 heads (one q tile), {w} wave clusters",
                spec=dict(kv_lens=(8193,) * b, rows_per_request=1, wave_clusters=w),
            )
            for b in (1, 4, 16, 64, 128)
            for w in (53, 106)
        ),
        Cell(
            why="empty and one-token requests take one split",
            spec=dict(kv_lens=(0, 1, 0, 1, 2), rows_per_request=1, wave_clusters=106),
        ),
        Cell(
            why="lengths around KV tile edges",
            spec=dict(
                kv_lens=tuple(64 * i + d for i in range(1, 40) for d in (-1, 0, 1)),
                rows_per_request=1,
                wave_clusters=106,
            ),
        ),
        Cell(
            why="one long request among short ones, two q tiles per request",
            spec=dict(kv_lens=(300000,) + (128,) * 63, rows_per_request=2, wave_clusters=106),
        ),
        *(
            Cell(
                why=f"{b} random lengths up to 128K (the kernel's per-thread request slots)",
                spec=dict(kv_lens=_random_lens(b, b), rows_per_request=1, wave_clusters=106),
            )
            for b in (33, 255, 256, 257, 1023, 1024)
        ),
    )
    note = """
    One single-CTA launch of 256 threads, up to 1024 requests (``MAX_REQUESTS``). The plan depends only on the KV
    lengths and the decode geometry, so a step plans once and every MLA layer reads it. ``rows_per_request`` is the
    decode runner's packed 128-row query tiles per request and ``wave_clusters`` its occupancy ceiling over 2-CTA
    clusters. The same plan as the stock CuTe DSL MLA library's Triton plan kernel, integer for integer.
    """

    MAX_REQUESTS = _kernel.MAX_REQUESTS

    def __call__(
        self,
        cache_seqs: torch.Tensor,
        plan: torch.Tensor,
        num_requests: int,
        rows_per_request: int,
        wave_clusters: int,
    ) -> torch.Tensor:
        _kernel.launch_mla_split_kv_plan(
            cache_seqs,
            plan,
            num_requests=num_requests,
            rows_per_request=rows_per_request,
            wave_clusters=wave_clusters,
            max_split=LSE_TMA_SPLITS,
        )
        return plan[:num_requests]

    def reference(
        self,
        cache_seqs: torch.Tensor,
        plan: torch.Tensor,
        num_requests: int,
        rows_per_request: int,
        wave_clusters: int,
    ) -> torch.Tensor:
        """The plan on the host (``plan`` is not read)."""
        max_split, kv_tile, min_tiles, piece_cost = (
            LSE_TMA_SPLITS,
            _kernel.KV_TILE,
            _kernel.MIN_TILES,
            60,
        )
        tiles = [
            max(math.ceil(max(kv, 0) / kv_tile), 1) for kv in cache_seqs[:num_requests].tolist()
        ]
        longest = max(tiles)
        best_piece, best_cost = longest, None
        for pieces in range(1, _kernel.MAX_PIECES + 1):
            piece = max(math.ceil(longest / pieces), min_tiles)
            splits = [min(max(math.ceil(t / piece), 1), max_split) for t in tiles]
            cost = math.ceil(sum(splits) * rows_per_request / wave_clusters) * (piece + piece_cost)
            if best_cost is None or cost < best_cost:
                best_piece, best_cost = piece, cost
        counts = [min(max(math.ceil(t / best_piece), 1), max_split) for t in tiles]
        return torch.tensor(counts, dtype=torch.int32, device=cache_seqs.device)

    def is_valid(
        self,
        cache_seqs: torch.Tensor,
        plan: torch.Tensor,
        num_requests: int,
        rows_per_request: int,
        wave_clusters: int,
    ) -> None:
        assert rows_per_request > 0 and wave_clusters > 0, (
            "the kernel clamps a zero geometry to one and plans for a different decode"
        )


mla_split_kv_plan = MlaSplitKvPlan()
