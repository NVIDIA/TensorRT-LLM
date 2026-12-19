# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

from tensorrt_llm._torch.visual_gen.pipeline_registry import register_pipeline
from tensorrt_llm.logger import logger

from .checkpoint import load_fasth3_manifest
from .fasth3.pipeline import FastH3Pipeline, configure_checkpoint
from .h3_image.pipeline import MiniMaxH3ImagePipeline
from .h3_pipeline.pipeline import MiniMaxH3Pipeline


def route(config, checkpoint_dir):
    if checkpoint_dir:
        for filename in ("model_index.json", "modular_model_index.json"):
            index = Path(checkpoint_dir) / filename
            if index.is_file():
                with index.open() as stream:
                    family = json.load(stream).get("_class_name")
                if family in ("MiniMaxH3ImagePipeline", "MiniMaxH3ImageModularPipeline"):
                    return MiniMaxH3ImagePipeline
    if os.environ.get("TLLM_VISUALGEN_MODELING2_H3") is not None:
        logger.warning_once(
            "TLLM_VISUALGEN_MODELING2_H3 has been removed and has no effect; "
            "MiniMax-H3 and FastH3 always run on Modeling V2.",
            key="TLLM_VISUALGEN_MODELING2_H3_removed",
        )
    if os.environ.get("USE_CUTE_DSL_FP8_PER_TENSOR_MM", "0") == "1":
        logger.warning_once(
            "USE_CUTE_DSL_FP8_PER_TENSOR_MM is ignored by MiniMax-H3 Modeling V2; "
            "FP8 projections use cuBLAS or CUDA-core scaled GEMM.",
            key="USE_CUTE_DSL_FP8_PER_TENSOR_MM_ignored_h3",
        )
    manifest = load_fasth3_manifest(checkpoint_dir) if checkpoint_dir else {}
    if manifest:
        configure_checkpoint(config, manifest)
        return FastH3Pipeline
    return MiniMaxH3Pipeline


register_pipeline(
    "MiniMaxH3ModularPipeline",
    hf_ids=[
        "MiniMaxAI/MiniMax-H3",
        "FastVideo/FastVideo-FastH3-8-Step-V2",
    ],
    defaults={"workflow": "fl2va", "ulysses_peer_write": True},
    download_patterns=[
        "modular_model_index.json",
        "fastvideo_inference.json",
        "checkpoint_content.json",
        "checkpoint_metadata.json",
        "LICENSE",
        "README.md",
        "transformer/*",
        "transformer_ref/*",
        "text_encoder/*",
        "tokenizer/*",
        "processor/*",
        "vae/*",
        "audio_vae/*",
        "scheduler/*",
        "audio_scheduler/*",
    ],
    doc=(
        "MiniMax-H3 initial BF16 support for text-to-video-with-audio and "
        "first/last-frame FL2VA or image/video/audio-conditioned Ref2VA."
    ),
    router=route,
)(MiniMaxH3Pipeline)

register_pipeline("MiniMaxH3ImageModularPipeline", router=route)(MiniMaxH3ImagePipeline)
register_pipeline(
    "MiniMaxH3ImagePipeline",
    hf_ids=["MiniMaxAI/MiniMax-H3-Image"],
    download_patterns=[
        "model_index.json",
        "modular_model_index.json",
        "transformer/config.json",
        "transformer_diffusers/*",
        "vae_diffusers/*",
        "text_encoder/*",
        "tokenizer/*",
        "scheduler/scheduler_config.json",
        "LICENSE",
    ],
    doc="MiniMax-H3-Image text-to-image generation with six distilled PDD steps.",
    router=route,
)(MiniMaxH3ImagePipeline)
