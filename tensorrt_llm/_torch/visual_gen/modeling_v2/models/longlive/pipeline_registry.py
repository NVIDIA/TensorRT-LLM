# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

from tensorrt_llm._torch.visual_gen.pipeline_registry import register_pipeline

from .bf16.pipeline import LongLive2Pipeline
from .checkpoint import CHECKPOINT_FILE, HF_ID, HF_REVISION, PIPELINE_NAME

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig


def route(config: DiffusionPipelineConfig, checkpoint_dir: str) -> type[LongLive2Pipeline]:
    """Select the LongLive 2.0 BF16 target."""
    return LongLive2Pipeline


register_pipeline(
    PIPELINE_NAME,
    hf_ids=[HF_ID],
    hf_revisions={HF_ID: HF_REVISION},
    download_patterns=[CHECKPOINT_FILE],
    doc="LongLive 2.0 5B BF16 text-to-video generation with chunked VisualGen sessions.",
    router=route,
)(LongLive2Pipeline)
