# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-level wrapper switching between quantized and unquantized H3 attention per step."""

from __future__ import annotations

from typing import Any

import torch

from .base import H3AttentionAdapter, filter_adapter_inputs
from .scheduled_sparse import H3ScheduledSparseAttention

H3QuantChild = H3AttentionAdapter | H3ScheduledSparseAttention


class H3ScheduledQuantAttention:
    """Route denoising steps between quantized and unquantized H3 attention adapters.

    Reads ``attention_quant_ignored`` published on the component's ``attention_metadata_state`` by
    ``BasePipeline._publish_denoise_step`` so excluded steps run unquantized attention with isolated
    metadata state while all other steps use the quantized adapter.
    """

    def __init__(
        self,
        *,
        quantized: H3QuantChild,
        unquantized: H3QuantChild,
        state: dict[str, Any],
    ) -> None:
        """Initialize the step-scheduled quantized/unquantized attention router.

        Args:
            quantized: Attention adapter executed on active quantized steps.
            unquantized: Attention adapter executed when ``attention_quant_ignored`` is set.
            state: Component ``attention_metadata_state`` dict carrying
                ``attention_quant_ignored``.
        """
        if quantized.heads_first != unquantized.heads_first:
            raise ValueError(
                "H3ScheduledQuantAttention requires matching heads_first layouts for quantized "
                f"({type(quantized).__name__}) and unquantized ({type(unquantized).__name__}) "
                "children."
            )
        self.quantized = quantized
        self.unquantized = unquantized
        self.state = state
        self.num_heads = getattr(quantized, "num_heads", getattr(unquantized, "num_heads", 0))
        self.head_dim = getattr(quantized, "head_dim", getattr(unquantized, "head_dim", 0))
        self.heads_first = quantized.heads_first
        self.accepted_inputs: frozenset[str] = (
            quantized.accepted_inputs | unquantized.accepted_inputs
        )

    @property
    def active_adapter(self) -> H3QuantChild:
        """Return the adapter active for the currently published denoising step."""
        return (
            self.unquantized
            if bool(self.state.get("attention_quant_ignored", False))
            else self.quantized
        )

    def support_fused_qkv(self) -> bool:
        return self.quantized.support_fused_qkv() and self.unquantized.support_fused_qkv()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        seq_len_kv: int | None = None,
        timestep: torch.Tensor | float | None = None,
        valid_seq_len: int | None = None,
        discard_padded_queries: bool = False,
        key_padding_mask: torch.Tensor | None = None,
        token_tags: torch.Tensor | None = None,
        routes: object = None,
    ) -> torch.Tensor:
        target = self.active_adapter
        geo: dict[str, Any] = {}
        if batch_size is not None:
            geo["batch_size"] = batch_size
        if seq_len is not None:
            geo["seq_len"] = seq_len
        if seq_len_kv is not None:
            geo["seq_len_kv"] = seq_len_kv
        optional = filter_adapter_inputs(
            target,
            {
                "timestep": timestep,
                "valid_seq_len": valid_seq_len,
                "discard_padded_queries": discard_padded_queries,
                "key_padding_mask": key_padding_mask,
                "token_tags": token_tags,
                "routes": routes,
            },
        )
        return target.forward(q, k, v, **geo, **optional)
