# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.visual_gen.pipeline_registry import register_pipeline
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from .checkpoint import load_fasth3_manifest
from .fasth3.pipeline import FastH3Pipeline, configure_checkpoint
from .h3_bf16__sm_100__u1.pipeline import MiniMaxH3Bf16Sm100U1Pipeline
from .h3_bf16__sm_100__u2.pipeline import MiniMaxH3Bf16Sm100U2Pipeline
from .h3_bf16__sm_100__u4.pipeline import MiniMaxH3Bf16Sm100U4Pipeline
from .h3_bf16__sm_100__u8.pipeline import H3Bf16Sm100U8Pipeline
from .h3_pipeline.pipeline import MiniMaxH3Pipeline
from .target_utils import (
    has_supported_parallel_vae_split_dim,
    is_dense_cutedsl_bf16_graph_off,
    resolve_topology,
)


def _is_sm100_cutedsl_runtime() -> bool:
    return bool(torch.cuda.is_available() and IS_CUTLASS_DSL_AVAILABLE and get_sm_version() == 100)


def _is_bf16_sm100_u1_eligible(config) -> bool:
    if not is_dense_cutedsl_bf16_graph_off(config):
        return False
    world, ulysses, tp, cfg, ring, pvae, te_tp = resolve_topology(config)
    if (world, ulysses, tp, cfg, ring, pvae, te_tp) != (1, 1, 1, 1, 1, 1, 1):
        return False
    return _is_sm100_cutedsl_runtime()


def is_h3_bf16_sm100_u2(config) -> bool:
    if not is_dense_cutedsl_bf16_graph_off(config):
        return False
    world, ulysses, tp, cfg, ring, pvae, te_tp = resolve_topology(config)
    if (world, ulysses, tp, cfg, ring) != (2, 2, 1, 1, 1):
        return False
    if pvae not in (1, 2) or te_tp != 1 or not has_supported_parallel_vae_split_dim(config, pvae):
        return False
    return _is_sm100_cutedsl_runtime()


def _is_bf16_sm100_u4_target(config) -> bool:
    if not is_dense_cutedsl_bf16_graph_off(config):
        return False
    world, ulysses, tp, cfg, ring, pvae, te_tp = resolve_topology(config)
    if (world, ulysses, tp, cfg, ring) != (4, 4, 1, 1, 1):
        return False
    if pvae not in (1, 4) or te_tp != 1 or not has_supported_parallel_vae_split_dim(config, pvae):
        return False
    return _is_sm100_cutedsl_runtime()


def _is_bf16_sm100_u8_target(config) -> bool:
    if not is_dense_cutedsl_bf16_graph_off(config):
        return False
    world, ulysses, tp, cfg, ring, pvae, te_tp = resolve_topology(config)
    if (world, ulysses, tp, cfg, ring, pvae, te_tp) != (8, 8, 1, 1, 1, 8, 4):
        return False
    if not has_supported_parallel_vae_split_dim(config, pvae):
        return False
    return _is_sm100_cutedsl_runtime()


def route(config, checkpoint_dir):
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
    if _is_bf16_sm100_u1_eligible(config):
        return MiniMaxH3Bf16Sm100U1Pipeline
    if is_h3_bf16_sm100_u2(config):
        return MiniMaxH3Bf16Sm100U2Pipeline
    if _is_bf16_sm100_u4_target(config):
        return MiniMaxH3Bf16Sm100U4Pipeline
    if _is_bf16_sm100_u8_target(config):
        return H3Bf16Sm100U8Pipeline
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
