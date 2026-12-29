# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step copies shared by the MiniMax sparse attention backends and speculative workers."""

import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import (
    CopyPlan,
    CopySite,
    CopySiteEnum,
    Direction,
    InGraph,
    PrologueOp,
)
from tensorrt_llm._utils import prefer_pinned


class MsaCopySite(CopySiteEnum):
    """Graph inputs first read in the MiniMax forward pass."""

    SHORT_TABLE = ("msa.short_table", Direction.H2D)
    VALID_BLOCKS = ("msa.valid_blocks", Direction.H2D)
    CACHE_SLOTS = ("msa.cache_slots", Direction.H2D)
    DEVICE_CACHE_SLOTS = ("msa.device_cache_slots", Direction.D2D)
    SLOT_TAIL = ("msa.slot_tail", Direction.FILL)
    KV_INDICES = ("msa.kv_indices", Direction.H2D)
    BLOCK_TABLE = ("msa.block_table", Direction.H2D)
    SEQ_LENS = ("msa.seq_lens", Direction.H2D)
    QO_LENS = ("msa.qo_lens", Direction.H2D)
    CU_Q_LENS = ("msa.cu_q_lens", Direction.H2D)
    CU_KV_LENS = ("msa.cu_kv_lens", Direction.H2D)
    BATCH_ROW = ("msa.batch_row", Direction.H2D)
    INTRA_ROW = ("msa.intra_row", Direction.H2D)
    STAGED_KV_LENS = ("msa.staged_kv_lens", Direction.H2D)
    FOLD_SLOTS = ("msa.fold_slots", Direction.H2D)
    FOLD_CONTROL = ("msa.fold_control", Direction.H2D)


def msa_copy_plan(
    *,
    enabled: bool = True,
    parallel_scatter: bool = False,
    in_graph: bool = False,
    early_copy: bool = False,
    step_epoch: bool = False,
    prologue_op: PrologueOp | None = None,
    cpp_scatter: bool = False,
    changed_span: bool = False,
    merge_rng: bool = False,
    cache_metadata: bool = True,
) -> CopyPlan:
    """Declare the MiniMax copies that can wait until replay.

    The graph reads the shared attention lengths and position IDs after the scatter.
    The eager subpage expansion calls a barrier before it reads the block table.
    A native-only target without a custom prologue issues the final segment before replay.
    """
    if not enabled:
        return CopyPlan()
    merge: set[CopySiteEnum] = {
        CopySite.GRAPH_INPUT_IDS,
        CopySite.GRAPH_POSITION_IDS,
        CopySite.INPUT_POSITION_IDS,
        CopySite.ATTN_KV_LENS,
        MsaCopySite.SHORT_TABLE,
        MsaCopySite.VALID_BLOCKS,
        MsaCopySite.CACHE_SLOTS,
        MsaCopySite.DEVICE_CACHE_SLOTS,
        MsaCopySite.KV_INDICES,
        MsaCopySite.STAGED_KV_LENS,
    }
    if cache_metadata:
        merge.update(
            {
                CopySite.ATTN_PROMPT_LENS,
                MsaCopySite.BLOCK_TABLE,
                MsaCopySite.SEQ_LENS,
                MsaCopySite.QO_LENS,
                MsaCopySite.CU_Q_LENS,
                MsaCopySite.CU_KV_LENS,
                MsaCopySite.BATCH_ROW,
                MsaCopySite.INTRA_ROW,
                MsaCopySite.FOLD_SLOTS,
                MsaCopySite.FOLD_CONTROL,
            }
        )
    if merge_rng:
        merge.update(
            {
                CopySite.SPEC_RNG_REQUEST_SEEDS,
                CopySite.SPEC_RNG_REQUEST_OFFSETS,
                CopySite.SPEC_RNG_SEEDS,
                CopySite.SPEC_RNG_OFFSETS,
            }
        )
    prologue = prologue_op if early_copy else None
    window = in_graph and parallel_scatter and (not cpp_scatter or prologue is not None)
    return CopyPlan(
        merge=frozenset(merge),
        private_metadata_buffers=cache_metadata,
        changed_span=frozenset({MsaCopySite.BLOCK_TABLE})
        if cache_metadata and changed_span
        else frozenset(),
        parallel_scatter=parallel_scatter and not cpp_scatter,
        final_flush=InGraph(early_copy=early_copy, step_epoch=step_epoch, prologue_op=prologue)
        if window
        else None,
    )


def copy_msa_metadata(
    site: MsaCopySite,
    buffer: torch.Tensor,
    host: torch.Tensor,
    *,
    force: bool = False,
) -> bool:
    """Update a single-writer table or fold buffer shared by the engine's graph keys.

    Keep the record on the full buffer. Its live view can grow or shrink each step.
    Graph-written buffers always go through device_copy.copy directly.
    """
    dst = buffer[: host.shape[0], : host.shape[1]] if host.ndim == 2 else buffer[: host.numel()]
    copier = device_copy.current()
    if copier is None or copier.metadata_copies is None:
        return device_copy.copy(site, dst, host)
    return copier.metadata_copies.update(
        buffer,
        site,
        host,
        view=dst,
        changed_span=site is MsaCopySite.BLOCK_TABLE,
        force=force,
        pin_memory=prefer_pinned(),
    )
