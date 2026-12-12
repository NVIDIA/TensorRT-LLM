# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm.visual_gen.args import CpuOffloadConfig

from .._pipeline_fixtures import _checkpoint_text_pipeline, _CheckpointTextEncoder


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_managed_text_encoder_vision_handoff_uses_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_CheckpointTextEncoder, "to", torch.nn.Module.to)
    observed: list[_CheckpointTextEncoder] = []
    forward = _CheckpointTextEncoder.forward

    def check_forward(
        encoder: _CheckpointTextEncoder, input_ids: torch.Tensor, **kwargs: object
    ) -> SimpleNamespace:
        assert input_ids.is_cuda and all(parameter.is_cuda for parameter in encoder.parameters())
        observed.append(encoder)
        return forward(encoder, input_ids, **kwargs)

    monkeypatch.setattr(_CheckpointTextEncoder, "forward", check_forward)
    config = CpuOffloadConfig(enable=True)
    with _checkpoint_text_pipeline(monkeypatch, config, execution_device="cuda") as (pipeline, _):
        original = pipeline.text_encoder
        with torch.inference_mode():
            vision = pipeline._encode_text_tokens(
                [1, 2], {"pixel_values": torch.ones(1, device="cuda")}
            )
            text = pipeline._encode_text_tokens([1, 2], {})
        selected = pipeline.offloader.offload_pipeline.components["text_encoder"]
        assert selected is pipeline.text_encoder and selected is not original
        assert observed == [selected, selected]
        expected = torch.tensor([[[4.0], [5.0]]], dtype=torch.bfloat16)
        torch.testing.assert_close(vision.cpu(), expected + 1, rtol=0, atol=0)
        torch.testing.assert_close(text.cpu(), expected, rtol=0, atol=0)
