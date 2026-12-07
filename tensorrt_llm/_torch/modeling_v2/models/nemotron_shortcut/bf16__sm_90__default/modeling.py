# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 text-generation entry point for Hopper (SM90)."""

from __future__ import annotations

from ..decoder import ShortcutForCausalLM, Sm90ShortcutDecoder
from .weights import load


class ShortcutBf16Sm90ForCausalLM(ShortcutForCausalLM):
    decoder_cls = Sm90ShortcutDecoder
    weight_loader = staticmethod(load)

    @classmethod
    def get_model_defaults(cls, llm_args) -> dict:
        # Leave extra HBM headroom beyond BF16 weights for activations and CUDA graphs on SM90.
        return {"kv_cache_config": {"free_gpu_memory_fraction": 0.6}}
