# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The repeated prediction layer and shared vocabulary used by the one-model MTP worker."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch.nn import functional as F

from .attention_metadata import attention_step_args
from .decoder import rms_norm


class DraftLayer:
    def __init__(self, core: Any, logits_processor: Any) -> None:
        self.core = core
        self.shared_head = logits_processor

    def __call__(
        self,
        *,
        embed_tokens: torch.Tensor,
        all_rank_num_tokens: Sequence[int] | None,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        core = self.core
        rows = hidden_states.shape[0]
        sizes = core._dp_sizes(all_rank_num_tokens, rows) if core.attn_dp else None
        peer_active = core.attn_dp and any(all_rank_num_tokens)
        md = attn_metadata
        layer = core.num_layers
        local_layer = md.kv_cache_manager.layer_offsets[layer] if rows else None
        step = attention_step_args(md, decode=md.num_contexts == 0, n_rows=rows) if rows else None
        plan = core.index.plan(md, rows) if rows and core.index is not None else None
        return self.forward(
            embed_tokens, input_ids, hidden_states, md, local_layer, step, plan, sizes, peer_active
        )

    def forward(
        self,
        embed_tokens: torch.Tensor,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        md: Any,
        local_layer: int | None,
        step: dict[str, Any] | None,
        plan: Any,
        sizes: list[int] | None,
        peer_active: bool,
    ) -> torch.Tensor:
        """Run the MTP Target in checkpoint order on the core's prediction-layer weights."""
        core = self.core
        weights = core.mtp
        if hidden_states.shape[0] == 0:
            if peer_active:
                core.moe(
                    weights,
                    hidden_states,
                    hidden_states,
                    sizes,
                    core.tp_reduce,
                    release_placement=False,
                )
            return hidden_states
        embedding = F.embedding(input_ids.long(), embed_tokens)
        x = core.mm(
            torch.cat(
                (
                    rms_norm(embedding, weights["enorm"], core.eps),
                    rms_norm(hidden_states, weights["hnorm"], core.eps),
                ),
                dim=-1,
            ),
            weights["eh"],
        )

        layer = core.num_layers
        x = x + core.attention(
            local_layer,
            weights,
            rms_norm(x, weights["norm_in"], core.eps),
            step,
            md,
            core.tp_reduce,
            plan,
            layer,
        )
        # Both expert paths consume the post-attention state of this ordinary residual block.
        moe_input = rms_norm(x, weights["pre_moe_norm"], core.eps)
        x = x + core.moe(
            weights, moe_input, moe_input, sizes, core.tp_reduce, release_placement=False
        )
        return rms_norm(x, weights["final_norm"], core.eps)


class DraftModel:
    """Expose the repeated layer and the target's embedding and head to MTPEagleWorker."""

    def __init__(self, core: Any, lm_head: Any, logits_processor: Any) -> None:
        self.core = core
        self.lm_head = lm_head
        self.mtp_layers = [DraftLayer(core, logits_processor)]

    @property
    def embed_tokens(self) -> torch.Tensor:
        return self.core.w["embed"]
