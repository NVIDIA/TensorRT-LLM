# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from .checkpoint import load_fasth3_manifest
from .fasth3.pipeline import FastH3Pipeline, configure_checkpoint
from .h3_pipeline.pipeline import MiniMaxH3Pipeline
from .scenarios import resolve_scenario

PIPELINE_DEFAULTS = {
    "workflow": "fl2va",
    "visual_gen_scenario": "off",
    "minimax_h3_scenario": None,
    "minimax_h3_attention_precision": None,
}


def route(config, checkpoint_dir):
    manifest = load_fasth3_manifest(checkpoint_dir) if checkpoint_dir else {}
    if manifest:
        configure_checkpoint(config, manifest)
        return FastH3Pipeline
    return resolve_scenario(MiniMaxH3Pipeline, config)
