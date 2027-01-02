# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GB300 DEP generation GVR top-k with SM-split long-row launch and sorted remap."""

import os
from collections.abc import Callable
from dataclasses import dataclass

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm.logger import logger

from ...kernels.attention.dsa_topk_sorted_remap import dsa_topk_sorted_remap_
from ...kernels.attention.gvr_topk_decode_host import run_varlen
from .indexer_topk_decode_gvr import IndexerTopkDecodeGvrPaged, _spec, _split_launch

#: Opt-in: the row-split launch writes the ordered pool rows from its own epilogue (the GVR main kernel's ascending
#: emit + REMAP), in place of a separate sorted-remap launch. The same rows bit for bit.
_FUSED_REMAP_ENV = "TRTLLM_K31_DEP_GVR_FUSED_REMAP"
_FUSED_REMAP: bool | None = None
_FUSED_REMAP_LINE = (
    "Kimi K3.1 DEP generation GVR top-k: pool-row remap fused into the row-split launch ("
    + _FUSED_REMAP_ENV
    + ")"
)


def fused_remap_enabled(*, default: bool = False) -> bool:
    value = os.environ.get(_FUSED_REMAP_ENV)
    return (
        default if value is None else value.strip().lower() not in ("", "0", "false", "off", "no")
    )


def _legacy_fused_remap() -> bool:
    if _FUSED_REMAP is not None:
        return _FUSED_REMAP
    return fused_remap_enabled(default=False)


class DepPagedTopk(IndexerTopkDecodeGvrPaged):
    ARCHS = frozenset({Arch.SM_103})
    CELLS = IndexerTopkDecodeGvrPaged.CELLS + (
        Cell(
            why="DEP24 GEN wide k5: 54 rows at 1M padded envelope -> pool rows",
            spec=_spec(9, 6, (100_000, 300_000), pool=True, wide_k5=True),
        ),
        Cell(
            why="DEP24 GEN wide k5: 120 rows at 1M padded envelope -> pool rows",
            spec=_spec(20, 6, (100_000, 300_000), pool=True, wide_k5=True),
        ),
        Cell(
            why="DEP24 GEN wide k5: 144 rows at 1M padded envelope -> pool rows",
            spec=_spec(24, 6, (100_000, 300_000), pool=True, wide_k5=True),
        ),
        Cell(
            why="DEP24 GEN wide k5: 180 rows at 1M padded envelope -> pool rows",
            spec=_spec(30, 6, (100_000, 300_000), pool=True, wide_k5=True),
        ),
        Cell(
            why="DEP24 GEN wide k5: 192 rows at 1M padded envelope -> pool rows",
            spec=_spec(32, 6, (100_000, 300_000), pool=True, wide_k5=True),
        ),
        Cell(
            why="DEP20 generation: 240 k5 rows, 64-token page sampling",
            spec=_spec(40, 6, (130_000, 132_000), pool=True, page_balanced_k5=True),
        ),
    )
    CELLS += tuple(
        Cell(
            why=f"Single-CTA decode of long and short requests at {rows} rows",
            spec=_spec(
                rows // 6,
                6,
                (131_072, 851_968),
                pool=True,
                wide_k5=True,
                full_bucket=True,
                max_seq_len=1_048_590,
            ),
        )
        for rows in range(180, 193, 6)
    )
    CELLS += tuple(
        Cell(
            why=f"Long k5 requests with borrowed expert scratch at {rows} rows",
            spec=_spec(
                rows // 6,
                6,
                (4_096, 851_968),
                pool=True,
                wide_k5=True,
                expert_scratch=True,
                max_seq_len=1_048_590,
            ),
        )
        for rows in range(120, 193, 6)
    )
    note = (
        "Large DEP batches sort selected columns before mapping them to KV pages. "
        "At 50 or more rows, spare GB300 CTAs can share the first pass over long requests. "
        "DEP24 k5 decode fuses ordered remapping on 64-token pages at 50..192 rows and a 1M "
        "envelope. Above one SM wave, two 512-thread row CTAs can share an SM. "
        "At 198..216 full k5 rows the DEP24/28 launch samples across 64-token pages. "
        "The ordinary k5 policy samples across pages on 50..384 rows."
    )

    def __call__(
        self,
        logits,
        kv_lens,
        indices,
        next_n,
        max_seq_len,
        block_table,
        block_size,
        stride_factor,
        layer_id,
        *,
        wide_k5: bool = False,
        page_balanced_k5: bool = False,
        split_workspace=None,
    ):
        topk = indices.shape[1]
        use_dep_launch = kv_lens.shape[0] >= 16 or logits.shape[0] >= 50
        if not use_dep_launch or topk <= 0 or topk.bit_count() != 1:
            return super().__call__(
                logits,
                kv_lens,
                indices,
                next_n,
                max_seq_len,
                block_table,
                block_size,
                stride_factor,
                layer_id,
            )

        remap = (block_table, block_size, stride_factor, layer_id)
        dep24_k5 = (
            wide_k5
            and next_n == 6
            and topk == 2048
            and 50 <= logits.shape[0] <= 192
            and min(max_seq_len, logits.shape[1]) >= (1 << 20)
        )
        rows = logits.shape[0]
        score_limit = min(max_seq_len, logits.shape[1])
        ordinary_k5 = (
            next_n == 6
            and topk == 2048
            and score_limit <= (1 << 21)
            and (
                (page_balanced_k5 and 50 <= rows <= 384)
                or (
                    wide_k5
                    and 198 <= rows <= 216
                    and rows == 6 * kv_lens.shape[0]
                    and score_limit >= (1 << 20)
                )
            )
        )
        balance_page_samples = block_size == 64 and (dep24_k5 or ordinary_k5)
        if dep24_k5 and (balance_page_samples or logits.shape[0] > 144):
            if run_varlen(
                logits,
                kv_lens,
                indices,
                max_seq_len,
                next_n=next_n,
                remap=remap,
                wide_main=True,
                balance_page_samples=balance_page_samples,
                split_long_rows=(
                    split_workspace is not None
                    and balance_page_samples
                    and 120 <= logits.shape[0] <= 192
                ),
                split_workspace=split_workspace,
            ):
                return
        if _split_launch(logits, topk, max_seq_len) and run_varlen(
            logits,
            kv_lens,
            indices,
            next_n=next_n,
            compress_ratio=1,
            max_seq_len=max_seq_len,
            remap=remap,
            balance_page_samples=balance_page_samples,
        ):
            return
        if _legacy_fused_remap():
            logger.info_once(_FUSED_REMAP_LINE, key=_FUSED_REMAP_LINE)
            if run_varlen(
                logits,
                kv_lens,
                indices,
                next_n=next_n,
                compress_ratio=1,
                max_seq_len=max_seq_len,
                remap=remap,
                split_long_rows=True,
                balance_page_samples=balance_page_samples,
            ):
                return
            # a family without the REMAP epilogue served the launch: its rows are local indices
            dsa_topk_sorted_remap_(
                indices, block_table, block_size, stride_factor, layer_id, next_n
            )
            return
        run_varlen(
            logits,
            kv_lens,
            indices,
            next_n=next_n,
            compress_ratio=1,
            max_seq_len=max_seq_len,
            split_long_rows=True,
            balance_page_samples=balance_page_samples,
        )
        dsa_topk_sorted_remap_(indices, block_table, block_size, stride_factor, layer_id, next_n)

    def reference(
        self,
        logits,
        kv_lens,
        indices,
        next_n,
        max_seq_len,
        block_table,
        block_size,
        stride_factor,
        layer_id,
        *,
        wide_k5: bool = False,
        page_balanced_k5: bool = False,
        split_workspace=None,
    ) -> None:
        del wide_k5, page_balanced_k5, split_workspace
        super().reference(
            logits,
            kv_lens,
            indices,
            next_n,
            max_seq_len,
            block_table,
            block_size,
            stride_factor,
            layer_id,
        )

    def is_valid(
        self,
        logits,
        kv_lens,
        indices,
        next_n,
        max_seq_len,
        block_table,
        block_size,
        stride_factor,
        layer_id,
        *,
        wide_k5: bool = False,
        page_balanced_k5: bool = False,
        split_workspace=None,
    ) -> None:
        del wide_k5, page_balanced_k5, split_workspace
        super().is_valid(
            logits,
            kv_lens,
            indices,
            next_n,
            max_seq_len,
            block_table,
            block_size,
            stride_factor,
            layer_id,
        )


dep_paged_topk = DepPagedTopk()


@dataclass(frozen=True)
class DepGenerationTopK:
    """The DEP indexer's per-layer paged selection policy for both score producers."""

    wide_k5: bool
    scratch: Callable[[], torch.Tensor | None] | None = None
    split_widest_rows: bool = False
    staged_final_bin: bool = False

    def workspace(self, rows: int) -> torch.Tensor | None:
        if self.scratch is not None and (rows < 180 or self.split_widest_rows):
            return self.scratch()
        return None

    def __call__(self, *args) -> None:
        dep_paged_topk(
            *args,
            wide_k5=self.wide_k5,
            page_balanced_k5=not self.wide_k5,
            split_workspace=self.workspace(args[0].shape[0]),
        )
