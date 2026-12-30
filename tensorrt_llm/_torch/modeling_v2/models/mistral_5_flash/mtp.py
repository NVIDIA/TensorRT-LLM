# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Repeated one-layer sequential MTP draft module for Mistral 5 Flash."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch.nn import functional as F

from .decoder import _linear, rms_norm


class DraftLayer:
    """Single repeated MTP transformer block with sparse MQA and latent MXFP4 MoE."""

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
        del kwargs
        from .attention_metadata import attention_step_args

        core = self.core
        rows = hidden_states.shape[0]
        dp_sizes = core._dp_sizes(all_rank_num_tokens, rows) if core.attn_dp else None
        peer_active = core.attn_dp and any(dp_sizes or ())
        step_args = (
            attention_step_args(attn_metadata, decode=attn_metadata.num_contexts == 0, n_rows=rows)
            if rows
            else None
        )
        return self.forward(
            embed_tokens,
            input_ids,
            hidden_states,
            attn_metadata,
            step_args,
            dp_sizes,
            peer_active,
        )

    def forward(
        self,
        embed_tokens: torch.Tensor,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_metadata: Any,
        step_args: dict[str, Any] | None,
        dp_sizes: list[int] | None,
        peer_active: bool,
    ) -> torch.Tensor:
        """Run one sequential MTP draft step without shortcut MoE bypass."""
        core = self.core
        w = core.w
        if hidden_states.shape[0] == 0:
            if peer_active:
                core._run_moe("mtp_", hidden_states, hidden_states, dp_sizes)
            return hidden_states

        embedding = F.embedding(input_ids.long(), embed_tokens)
        eh_in = torch.cat(
            (
                rms_norm(embedding, w["mtp_enorm"], core.eps),
                rms_norm(hidden_states, w["mtp_hnorm"], core.eps),
            ),
            dim=-1,
        )
        x = _linear(eh_in, w["mtp_eh"])

        layer_idx = core.num_layers
        attn_in = rms_norm(x, w["mtp_norm_in"], core.eps)
        requests, max_kv_len = core._prepare_attention_requests(attn_metadata, x.shape[0], x.device)
        attn_out, _ = core._run_attention(
            layer_idx,
            "mtp_",
            attn_in,
            x,
            step_args,
            attn_metadata,
            requests=requests,
            max_kv_len=max_kv_len,
        )
        x = x + attn_out

        # MTP disables shortcut MoE, so routed and shared experts share post-attention input.
        moe_in = rms_norm(x, w["mtp_pre_moe_norm"], core.eps)
        x = x + core._run_moe("mtp_", moe_in, moe_in, dp_sizes)
        return rms_norm(x, w["mtp_final_norm"], core.eps)


class DraftModel:
    """Expose the repeated MTP layer and shared embedding/head to ``MTPEagleWorker``."""

    def __init__(self, core: Any, lm_head: Any, logits_processor: Any) -> None:
        self.core = core
        self.lm_head = lm_head
        self.mtp_layers = [DraftLayer(core, logits_processor)]

    @property
    def embed_tokens(self) -> torch.Tensor:
        return self.core.w["embed"]
