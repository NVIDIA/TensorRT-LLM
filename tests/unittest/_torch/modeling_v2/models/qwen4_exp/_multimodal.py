# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Declarations and grouped vision encoding shared by both Qwen3.8-Flash-Next targets."""

from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from _torch.pyexecutor.executor_test_utils import make_partial_executor

from tensorrt_llm._torch.configs import Qwen4ExpVisionConfig
from tensorrt_llm._torch.modeling_v2.multimodal import MultimodalModelForCausalLM
from tensorrt_llm._torch.pyexecutor.engine.multimodal import mm_item_scheduling_enabled
from tensorrt_llm._utils import get_sm_version

requires_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107),
    reason="The Qwen4-Exp vision component requires a supported Blackwell GPU.",
)


# Qwen3.8-Flash-Next's vision config, one block deep.
_VISION = dict(
    deepstack_visual_indexes=[],
    depth=1,
    dtype="bfloat16",
    hidden_act="gelu_pytorch_tanh",
    hidden_size=1152,
    in_channels=3,
    intermediate_size=4304,
    num_heads=16,
    num_position_embeddings=2304,
    out_hidden_size=2560,
    patch_size=16,
    spatial_merge_size=2,
    temporal_patch_size=2,
)


def one_block_tower(vision: ModuleType) -> torch.nn.Module:
    vcfg = Qwen4ExpVisionConfig(**_VISION)
    with torch.device("cuda"):
        tower = vision.VisionTower(vcfg, torch.bfloat16)
    gen = torch.Generator(device="cuda").manual_seed(7)
    for param in tower.w.values():
        param.data.copy_(torch.randn(param.shape, generator=gen, device="cuda") * 0.02)
    tower._w = vision._vision_views(tower.w, tower.depth)
    return tower


def check_declarations(model: type[MultimodalModelForCausalLM], llm: type, tower: type) -> None:
    assert issubclass(model, MultimodalModelForCausalLM)
    assert model.llm_class is llm
    spec = model.mm_encoder_specs["vision"]
    assert spec.cls is tower
    assert spec.weight_prefix == "model.visual." and spec.modalities == ("image", "video")
    assert model.llm_requires_input_ids
    assert model.supports_encoder_cache
    assert not model.supports_mm_encoder_item_scheduling
    assert model.supports_vision_gpu_normalize
    assert model.supported_encoder_attention_backends == {"vision": frozenset()}

    shell = model.__new__(model)
    torch.nn.Module.__init__(shell)
    shell.mm_encoders = torch.nn.ModuleDict({"vision": torch.nn.Identity()})
    args = SimpleNamespace(disable_mm_encoder=False, pipeline_parallel_size=1)
    executor = make_partial_executor(
        _execution_stream_loop_armed=True,
        _mm_encoder_item_scheduling_enabled=mm_item_scheduling_enabled(args, shell),
        drafter=None,
        guided_decoder=None,
        kv_connector_manager=None,
    )
    with patch.object(torch.cuda, "stream") as stream, executor._overlap_loop_stream_scope():
        assert executor._loop_on_execution_stream
    stream.assert_called_once_with(executor.execution_stream)


@torch.inference_mode()
def check_grouped_tower(vision: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    tower = one_block_tower(vision)
    # The final video frame shares a call with the next image.
    monkeypatch.setattr(vision, "VISION_CALL_MAX_PATCHES", 96)
    grid = [(4, 4, 8), (1, 8, 8), (1, 12, 8)]
    rng = torch.Generator(device="cuda").manual_seed(17)
    pixels = [
        torch.randn(t * h * w, tower.pixel_width, dtype=tower.dtype, device="cuda", generator=rng)
        for t, h, w in grid
    ]
    independent = torch.cat(
        [tower(item, torch.tensor([shape])) for item, shape in zip(pixels, grid, strict=True)]
    )
    with (
        patch.object(vision, "thop_attention", wraps=vision.thop_attention) as attention,
        patch.object(vision, "cublas_mm", wraps=vision.cublas_mm) as projection,
    ):
        grouped = tower(torch.cat(pixels), torch.tensor(grid))
    # Three physical calls: the video's first three frames, its last frame plus the image,
    # and the final image. Each call uses one attention per block and two merger projections.
    assert attention.call_count == 3 * tower.depth, attention.call_count
    assert projection.call_count == 3 * (4 * tower.depth + 2), projection.call_count
    num_tokens = sum(t * h * w for t, h, w in grid) // _VISION["spatial_merge_size"] ** 2
    assert grouped.shape == independent.shape == (num_tokens, _VISION["out_hidden_size"])
    assert torch.isfinite(independent).all()
    # Changing the BF16 GEMM batch shape can change accumulation order.
    torch.testing.assert_close(grouped, independent, rtol=0.016, atol=0.001)
