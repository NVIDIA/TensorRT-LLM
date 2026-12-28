# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-level wrapper switching between quantized and unquantized H3 attention per step."""

from __future__ import annotations

from typing import Any

import torch

from tensorrt_llm._torch.visual_gen.cuda_graph_runner import resolved_extra_key
from tensorrt_llm._torch.visual_gen.utils import Modality

from .base import H3AttentionAdapter, H3StepContext, filter_adapter_inputs
from .scheduled_sparse import H3ScheduledSparseAttention

H3QuantChild = H3AttentionAdapter | H3ScheduledSparseAttention


class H3ScheduledQuantAttention:
    """Route denoising steps between quantized and unquantized H3 attention adapters.

    Honors CUDA-graph ``attention_quant_ignored`` overrides before falling back to
    ``step_context.attention_quant_ignored`` passed explicitly through ``forward()`` so
    excluded steps run unquantized attention with isolated ``bf16`` runtime resources.
    """

    def __init__(
        self,
        *,
        quantized: H3QuantChild,
        unquantized: H3QuantChild,
    ) -> None:
        """Initialize the step-scheduled quantized/unquantized attention router.

        Args:
            quantized: Attention adapter executed on active quantized steps.
            unquantized: Attention adapter executed when ``attention_quant_ignored`` is set.
        """
        if quantized.heads_first != unquantized.heads_first:
            raise ValueError(
                "H3ScheduledQuantAttention requires matching heads_first layouts for quantized "
                f"({type(quantized).__name__}) and unquantized ({type(unquantized).__name__}) "
                "children."
            )
        self.quantized = quantized
        self.unquantized = unquantized
        self.num_heads = getattr(quantized, "num_heads", getattr(unquantized, "num_heads", 0))
        self.head_dim = getattr(quantized, "head_dim", getattr(unquantized, "head_dim", 0))
        self.heads_first = quantized.heads_first
        self.accepted_inputs: frozenset[str] = (
            frozenset({"step_context"}) | quantized.accepted_inputs | unquantized.accepted_inputs
        )

    @torch.compiler.disable
    def resolve_adapter(self, step_context: H3StepContext | None = None) -> H3QuantChild:
        """Return the adapter active for ``step_context`` or an active CUDA-graph override."""
        override = resolved_extra_key("attention_quant_ignored")
        ignored = (
            bool(override)
            if override is not None
            else (step_context.attention_quant_ignored if step_context is not None else False)
        )
        return self.unquantized if ignored else self.quantized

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
        token_tags: torch.Tensor | Modality | None = None,
        routes: object = None,
        step_context: H3StepContext | None = None,
    ) -> torch.Tensor:
        target = self.resolve_adapter(step_context)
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
                "step_context": step_context,
            },
        )
        return target.forward(q, k, v, **geo, **optional)
