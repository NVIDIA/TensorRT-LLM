# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 text-generation entry point for Hopper (SM90)."""

from __future__ import annotations

from typing import Any

from ..decoder import ShortcutSm90ForCausalLM, Sm90ShortcutDecoder
from .weights import load


class ShortcutBf16Sm90ForCausalLM(ShortcutSm90ForCausalLM):
    decoder_cls = Sm90ShortcutDecoder
    weight_loader = staticmethod(load)
    # No model-level run has validated MTP rejection sampling with this checkpoint.
    mtp_rejection_sampling_refusal = (
        "SM90 MTP rejection sampling does not support the BF16 checkpoint."
    )

    @classmethod
    def get_model_defaults(cls, llm_args: Any) -> dict[str, Any]:
        defaults = super().get_model_defaults(llm_args)
        if getattr(llm_args, "pipeline_parallel_size", 1) > 1:
            # 16-GPU SM90 BF16 PP2 x TP8 runs eagerly by default without decode CUDA graphs.
            defaults["cuda_graph_config"] = None
        return defaults
