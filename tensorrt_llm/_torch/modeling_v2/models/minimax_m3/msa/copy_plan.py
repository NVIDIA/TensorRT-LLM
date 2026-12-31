# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax model copy plans."""

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_copy import MsaCopySite
from tensorrt_llm._torch.pyexecutor.device_copy import (
    CopyPlan,
    CopySite,
    CopySiteEnum,
    InGraph,
    PrologueOp,
)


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
                CopySite.SPEC_BATCH_SLOT_IDS,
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
