# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.pipeline_registry import register_pipeline

from .config import native_transformer_config
from .preview.pipeline import Magi2PreviewPipeline


def route(config: DiffusionPipelineConfig, checkpoint_dir: str) -> type[Magi2PreviewPipeline]:
    return Magi2PreviewPipeline


register_pipeline(
    "Magi2PreviewPipeline",
    hf_ids=["sand-ai/MAGI-2-preview"],
    download_patterns=["LICENSE", "README.md", "preview/*", "text_encoder/*", "vae/*"],
    doc="MAGI-2-preview text-to-video and first-frame image-to-video in BF16.",
    router=route,
    native_config=native_transformer_config,
)(Magi2PreviewPipeline)
