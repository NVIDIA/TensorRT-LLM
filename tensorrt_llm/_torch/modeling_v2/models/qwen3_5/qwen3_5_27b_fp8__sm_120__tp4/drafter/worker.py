# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-model DFlash worker of the Qwen3.6-27B-FP8 / sm_120 / tp4 target: the engine's ``DFlashWorker``, checked
against this drafter.

Nothing of the speculation is re-implemented: slot management, context storage, acceptance and the draft loop are the
engine's. The subclass only refuses configurations the drafter cannot serve, at construction and when the drafter is
bound, instead of failing inside a step.
"""

from __future__ import annotations

from tensorrt_llm._torch.speculative.dflash import DFlashWorker

from .model import Qwen3DFlashDrafter

_BACKENDS = ("AUTO", "VANILLA")


class Qwen3DFlashWorker(DFlashWorker):
    def __init__(self, spec_config, mapping, use_separate_draft_kv_cache: bool = False) -> None:
        backend = getattr(spec_config, "attention_backend", "AUTO")
        if backend not in _BACKENDS:
            raise ValueError(
                f"the Qwen3.6-27B DFlash drafter runs the contiguous-cache attention (VANILLA); "
                f"speculative_config.attention_backend={backend!r}"
            )
        super().__init__(spec_config, mapping, use_separate_draft_kv_cache)

    def set_draft_model(self, draft_model) -> None:
        if not isinstance(draft_model, Qwen3DFlashDrafter):
            raise TypeError(f"{type(self).__name__} drafts with Qwen3DFlashDrafter, got {type(draft_model).__name__}")
        if draft_model.dims.tp_size != self.mapping.tp_size:
            raise ValueError(f"the drafter is split for tp {draft_model.dims.tp_size}, the mapping is tp {self.mapping.tp_size}")
        if self.max_draft_len + 1 > draft_model.block_size:
            raise ValueError(
                f"the checkpoint was trained with block_size={draft_model.block_size}: max_draft_len must be at "
                f"most {draft_model.block_size - 1}, got {self.max_draft_len}"
            )
        super().set_draft_model(draft_model)
