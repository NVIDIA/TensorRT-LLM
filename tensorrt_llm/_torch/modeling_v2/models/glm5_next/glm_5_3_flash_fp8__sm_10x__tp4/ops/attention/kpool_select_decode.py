# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pool top-k of the generation rows of a sparse MLA step, expanded to packed latent-cache rows, on one CTA per
row: ``kpool_select`` for rows with their own block table, bit for bit.

The kernel (``kernels/attention/kpool_select_decode.py``, CuTe DSL) keeps a row's order keys in registers, runs
the radix passes on shared-memory histograms over the bits below the row's common key prefix, and reads the row's
page slots once into shared memory for the expansion. Calls it does not take (another select or pool width, a
score row wider than it holds, non-int64 lengths or tables) run ``kpool_select``.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.attention import kpool_select_decode as _decode
from .kpool_select import kpool_select


class KpoolSelectDecode(OpWrapper):
    """``scores`` FP32 [R, >= max candidates], ``kv_lens`` int64 [R], ``block_tables`` int64 [R, blocks] (a
    table per row) -> (``packed`` int32 [R, W], ``lengths`` int32 [R], ``nonempty`` bool [R]) with ``W =
    cdiv(out_width, 64) * 64``: ``kpool_select``'s output without ``request_ids``."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    # Generation rows of the target: MTP-3 verify windows (four consecutive lengths per request) and draft rows,
    # 16K to 48K-token contexts as in multi-turn rollouts, on 4,100-page tables (32,800 pools). `kind` shapes
    # the scores: `levels` rounds them to that many values per unit (ties at the threshold).
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="MTP-3 verify of one 16K-token request", spec=dict(requests=1, tokens=4, kv=16000)
        ),
        Cell(
            why="MTP-3 verify of 16 48K-token requests", spec=dict(requests=16, tokens=4, kv=48000)
        ),
        Cell(
            why="MTP-3 verify of 32 requests, the largest decode MoE engine step",
            spec=dict(requests=32, tokens=4, kv=20000),
        ),
        Cell(
            why="draft rows of eight 13K-token requests", spec=dict(requests=8, tokens=1, kv=13312)
        ),
        Cell(
            why="short rows: no pool, a tail only, fewer complete pools than select_k",
            spec=dict(lengths=(0, 3, 4, 7, 2047, 2048, 2049, 2052)),
        ),
        Cell(
            why="ties at the threshold decide by pool id",
            spec=dict(requests=4, tokens=4, kv=30000, levels=4),
        ),
        Cell(
            why="most scores zero, the threshold among them",
            spec=dict(requests=2, tokens=4, kv=40000, kind="zeros"),
        ),
        Cell(
            why="a 131K-token row: every key group of the widest table",
            spec=dict(lengths=(131072, 131071, 65536, 16384)),
        ),
    )

    note = """
    The kernel compiles once per output width, block size, score width and table width (and PDL setting) on its
    first call, which the engine's warmup makes before CUDA graph capture. With programmatic dependent launch
    (`TRTLLM_ENABLE_PDL`) it reads only the row's length before the grid-dependency wait.
    """

    def __call__(
        self,
        scores: torch.Tensor,
        kv_lens: torch.Tensor,
        block_tables: torch.Tensor,
        tokens_per_block: int,
        *,
        select_k: int,
        kpool: int,
        base_row: int,
        rows_per_slot: int,
        out_width: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if _decode.supports(
            scores, kv_lens, block_tables, tokens_per_block, select_k, kpool, out_width
        ):
            return _decode.kpool_select_decode(
                scores,
                kv_lens,
                block_tables,
                tokens_per_block,
                base_row=base_row,
                rows_per_slot=rows_per_slot,
                out_width=out_width,
                use_pdl=get_env_enable_pdl(),
            )
        return kpool_select(
            scores,
            kv_lens,
            block_tables,
            tokens_per_block,
            select_k=select_k,
            kpool=kpool,
            base_row=base_row,
            rows_per_slot=rows_per_slot,
            out_width=out_width,
        )

    def reference(
        self,
        scores: torch.Tensor,
        kv_lens: torch.Tensor,
        block_tables: torch.Tensor,
        tokens_per_block: int,
        *,
        select_k: int,
        kpool: int,
        base_row: int,
        rows_per_slot: int,
        out_width: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return kpool_select.reference(
            scores,
            kv_lens,
            block_tables,
            tokens_per_block,
            select_k=select_k,
            kpool=kpool,
            base_row=base_row,
            rows_per_slot=rows_per_slot,
            out_width=out_width,
        )

    def is_valid(
        self,
        scores: torch.Tensor,
        kv_lens: torch.Tensor,
        block_tables: torch.Tensor,
        tokens_per_block: int,
        *,
        select_k: int,
        kpool: int,
        base_row: int,
        rows_per_slot: int,
        out_width: int,
    ) -> None:
        kpool_select.is_valid(
            scores,
            kv_lens,
            block_tables,
            tokens_per_block,
            select_k=select_k,
            kpool=kpool,
            base_row=base_row,
            rows_per_slot=rows_per_slot,
            out_width=out_width,
        )
        # Every row reads its own table, as far as its visible length reaches.
        if kv_lens.numel():
            assert int(kv_lens.max()) <= block_tables.shape[1] * tokens_per_block, (
                f"a visible length of {int(kv_lens.max())} exceeds the tables' "
                f"{block_tables.shape[1] * tokens_per_block} positions"
            )


kpool_select_decode = KpoolSelectDecode()
