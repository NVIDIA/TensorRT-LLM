# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The logits processor of this ModelCore's target model and DSpark drafter: the LM head as the vocab-parallel head
inside captured decode graphs, else the fused fp32 head, else the stock head.

`DepLogitsProcessor` is the in-tree `LogitsProcessor` with its head call replaced, in this order:

* `lmhead_tp.logits`: inside a captured attention-DP decode graph, the vocab-parallel head over the node's 4 ranks
  (and, at 32 ranks, the 16-rank wide group for the target head), bit for bit `lm_head(x).float()`; its first eager
  call with decode-graph metadata runs the collective setup;
* `fused_lmhead.logits`: 2 to 128 rows, the one-GEMM fp32 head, bit for bit `lm_head(x).float()`;
* the stock `lm_head(x)` widened to fp32.

The context-logits plan and the last-token selection before the head are the in-tree processor's. A call that keeps
the head's dtype runs the in-tree processor unchanged. `role` ("target" or "drafter") tells the vocab-parallel head
which group it may take.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modules.context_logits import project_context_logits
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.modules.logits_cast import widen_logits_to_fp32
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.utils import is_torch_compiling

from . import fused_lmhead, lmhead_tp


class DepLogitsProcessor(LogitsProcessor):
    """`LogitsProcessor` with the vocab-parallel and fused fp32 heads (module docstring)."""

    role = "target"

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head,
        attn_metadata,
        return_context_logits: bool = False,
        *,
        keep_lm_head_dtype: bool = False,
    ) -> torch.Tensor:
        if keep_lm_head_dtype or is_torch_compiling():
            return super().forward(
                hidden_states,
                lm_head,
                attn_metadata,
                return_context_logits,
                keep_lm_head_dtype=keep_lm_head_dtype,
            )
        if (
            self.allow_context_logits_plan
            and return_context_logits
            and isinstance(lm_head, LMHead)
            and lm_head.context_logits_workspace is not None
        ):
            planned_logits = project_context_logits(hidden_states, lm_head)
            if planned_logits is not None:
                return planned_logits
        if not return_context_logits:
            if attn_metadata is not None:
                last_tokens = torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
                hidden_states = hidden_states[last_tokens]
            else:
                hidden_states = hidden_states[-1]
        tp_logits = lmhead_tp.logits(hidden_states, lm_head, attn_metadata, self.role)
        if tp_logits is not None:
            return tp_logits
        fused = fused_lmhead.logits(hidden_states, lm_head)
        if fused is not None:
            return fused
        return widen_logits_to_fp32(lm_head(hidden_states))


def install(model) -> int:
    """Give the target model and its DSpark drafter their own `DepLogitsProcessor` ("target" / "drafter"); the
    drafter otherwise shares the target's processor. Returns how many processors were installed."""
    count = 0
    target = getattr(model, "logits_processor", None)
    if type(target) is LogitsProcessor:
        processor = DepLogitsProcessor(allow_context_logits_plan=target.allow_context_logits_plan)
        processor.role = "target"
        model.logits_processor = processor
        count += 1
    draft = getattr(model, "draft_model", None)
    shared = getattr(draft, "logits_processor", None)
    if draft is not None and isinstance(shared, LogitsProcessor):
        processor = DepLogitsProcessor(allow_context_logits_plan=shared.allow_context_logits_plan)
        processor.role = "drafter"
        draft.logits_processor = processor
        count += 1
    return count
