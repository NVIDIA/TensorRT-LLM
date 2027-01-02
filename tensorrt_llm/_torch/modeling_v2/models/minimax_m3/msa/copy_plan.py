# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MiniMax model copy plans."""

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_copy import MsaCopySite
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.fold_copy import FoldCopySite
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
    cache_metadata: bool | None = None,
) -> CopyPlan:
    """Declare the MiniMax copies that can wait until replay.

    Metadata caching defaults to the merge setting and can also run on its own.
    The graph reads the shared attention lengths, positions and gather IDs after the scatter.
    The eager subpage expansion calls a barrier before it reads the block table.
    A native-only target without a custom prologue issues the final segment before replay.
    """
    if cache_metadata is None:
        cache_metadata = enabled
    if not enabled:
        return CopyPlan(private_metadata_buffers=cache_metadata)
    merge: set[CopySiteEnum] = {
        CopySite.GRAPH_INPUT_IDS,
        CopySite.GRAPH_POSITION_IDS,
        CopySite.INPUT_POSITION_IDS,
        CopySite.INPUT_GATHER_IDS,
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
                CopySite.ATTN_BASE_SEQ_LENS,
                CopySite.ATTN_PROMPT_LENS,
                MsaCopySite.BLOCK_TABLE,
                MsaCopySite.SEQ_LENS,
                MsaCopySite.QO_LENS,
                MsaCopySite.CU_Q_LENS,
                MsaCopySite.CU_KV_LENS,
                MsaCopySite.BATCH_ROW,
                MsaCopySite.INTRA_ROW,
                FoldCopySite.SLOTS,
                FoldCopySite.CONTROL,
            }
        )
    if merge_rng:
        from tensorrt_llm._torch.speculative.eagle3 import Eagle3CopySite

        merge.update(
            {
                CopySite.SPEC_RNG_REQUEST_SEEDS,
                CopySite.SPEC_RNG_REQUEST_OFFSETS,
                CopySite.SPEC_RNG_SEEDS,
                CopySite.SPEC_RNG_OFFSETS,
                CopySite.SPEC_BATCH_SLOT_IDS,
                CopySite.SPEC_LOGPROB_DIVISORS,
                Eagle3CopySite.SLOT_IDS,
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
