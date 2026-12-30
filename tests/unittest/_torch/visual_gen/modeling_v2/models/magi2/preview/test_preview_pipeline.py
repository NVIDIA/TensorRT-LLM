# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest
import torch

# Importing models applies every family's pipeline registration.
from tensorrt_llm._torch.visual_gen import models  # noqa: F401
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.magi2.preview.pipeline import (
    Magi2PreviewPipeline,
)
from tensorrt_llm._torch.visual_gen.pipeline_registry import AutoPipeline
from tensorrt_llm.visual_gen.args import VisualGenArgs

pytestmark = pytest.mark.cpu_only


def _checkpoint(path, *names) -> str:
    (path / "preview").mkdir()
    index = {"weight_map": {name: "model.safetensors" for name in names}}
    (path / "preview/model.safetensors.index.json").write_text(json.dumps(index))
    return str(path)


@pytest.fixture
def checkpoint(tmp_path) -> str:
    return _checkpoint(
        tmp_path, "block.layers.0.mhc_phi_fused_attn", "block.layers.2.mlp.moe_mlp.W_gate"
    )


def test_native_checkpoint_selects_the_preview_pipeline(checkpoint) -> None:
    config = DiffusionPipelineConfig.from_pretrained(checkpoint)
    assert AutoPipeline.resolve_class(config, checkpoint) is Magi2PreviewPipeline
    assert config.primary_model_config.pretrained_config.num_layers == 40


def test_other_checkpoints_in_the_same_layout_are_not_claimed(tmp_path) -> None:
    with pytest.raises(ValueError, match="Config not found"):
        DiffusionPipelineConfig.from_pretrained(_checkpoint(tmp_path, "block.layers.0.weight"))


@pytest.mark.parametrize(
    "option, name",
    [
        (dict(quant_config={"quant_algo": "FP8", "dynamic": True}), "BF16"),
        (dict(cuda_graph_config={"enable": True}), "CUDA graphs"),
        (dict(cache_config={"cache_backend": "teacache"}), "cache acceleration"),
        (dict(parallel_config={"tp_size": 2}), "tp_size"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_unsupported_options_fail_before_the_weights_load(checkpoint, option, name) -> None:
    args = VisualGenArgs(model=checkpoint, **option)
    config = DiffusionPipelineConfig.from_pretrained(checkpoint, args=args)
    with pytest.raises(NotImplementedError, match=name):
        Magi2PreviewPipeline(config)


def test_video_and_audio_have_their_own_guidance() -> None:
    def transformer(video, audio, text, *_):
        return video + text, audio + text

    pipeline = SimpleNamespace(branches=[0, 1], cfg_group=None, transformer=transformer)
    video, audio = torch.zeros(2, 1, 1, 1), torch.zeros(3, 2)
    texts = [torch.tensor(2.0), torch.tensor(1.0)]
    video_flow, audio_flow = Magi2PreviewPipeline._predict_flow(
        pipeline, video, audio, texts, torch.tensor(0.5), 5.0, None, None
    )
    assert torch.equal(video_flow, torch.full_like(video, 6.0))
    assert torch.equal(audio_flow, torch.full_like(audio, 8.0))
