# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for causal history bounds and Sim-Transfer conditioning."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_sim_transfer import (
    Cosmos3NanoSimTransferPipeline,
    decode_control,
    format_transfer_prompt,
    validate_transfer_control,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_sim_transfer import TransferHistory

pytestmark = [pytest.mark.cpu_only, pytest.mark.cosmos3]


@pytest.mark.parametrize("explicit_shapes", [False, True])
def test_warmup_skips_synthetic_inference(explicit_shapes: bool) -> None:
    from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
    from tensorrt_llm.visual_gen.args import CompilationConfig

    compilation = CompilationConfig(
        resolutions=[(480, 832)] if explicit_shapes else None,
        num_frames=[121] if explicit_shapes else None,
    )
    pipeline = object.__new__(Cosmos3NanoSimTransferPipeline)
    pipeline.pipeline_config = DiffusionPipelineConfig.model_construct(compilation=compilation)
    # Startup must return before touching model components or creating dummy inputs.
    assert pipeline.resolve_warmup_plan()[0] == []
    pipeline.warmup()


@pytest.mark.parametrize("window,sinks", [(1, 0), (4, 0), (4, 2), (4, 3)])
def test_history_preserves_paired_sinks_and_recent_frames(window: int, sinks: int) -> None:
    history = TransferHistory(window, sinks, tokens_per_frame=2)
    retained_frames = []
    for frame in range(50):
        history.trim()
        # Independent semantic oracle: first sink frames, then latest W-S-1.
        previous = list(range(frame))
        expected = previous[:sinks]
        recent_count = window - sinks - 1
        if recent_count:
            expected += [i for i in previous[-recent_count:] if i not in expected]
        if history.layers is not None:
            actual = history.layers[0][0][0, :, 0, 0].tolist()
            assert actual == [
                value for f in expected for value in [2 * f, 2 * f, 2 * f + 1, 2 * f + 1]
            ]
        for modality in (0, 1):
            current = torch.full((1, 2, 1, 1), 2 * frame + modality)
            history.append([(current, -current)])
            assert history.layers[0][0].shape[1] <= window * 4
            torch.testing.assert_close(history.layers[0][1], -history.layers[0][0])
        retained_frames.append(history.layers[0][0].shape[1])
    assert max(retained_frames) == window * 4


@pytest.mark.parametrize("window,sinks", [(0, 0), (3, -1), (3, 3), (2, 3)])
def test_invalid_history_contract(window: int, sinks: int) -> None:
    with pytest.raises(ValueError):
        TransferHistory(window, sinks, 1)


def test_prompt_uses_full_clip_metadata_and_canonical_aspect() -> None:
    prompt = json.dumps({"caption": "robot", "duration": "wrong", "resolution": "wrong"})
    output = format_transfer_prompt(prompt, "seg", 600, 30, 640, 640, False)
    assert json.loads(output) == {
        "caption": "robot",
        "duration": "20s",
        "fps": 30.0,
        "resolution": {"H": 640, "W": 640},
        "aspect_ratio": "1,1",
    }
    output = format_transfer_prompt("{}", "edge", 121, 30, 480, 832, True)
    assert '"aspect_ratio": "16,9"' in output
    assert output.endswith("signal at every frame.")
    assert "Follow the edge control video precisely" in output


def _lossless_video() -> bytes:
    import av

    buffer = BytesIO()
    with av.open(buffer, "w", format="matroska") as container:
        stream = container.add_stream("ffv1", rate=30)
        stream.width, stream.height = 4, 4
        stream.pix_fmt = "bgr0"
        pixels = np.zeros((4, 4, 3), dtype=np.uint8)
        pixels[:, 2:] = 255
        frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


def test_control_resize_preserves_labels_and_fractional_depth() -> None:
    data = _lossless_video()
    segmentation = decode_control(data, "seg", 7, 9, 1)
    depth = decode_control(data, "depth", 7, 9, 1)
    assert set(segmentation.unique().tolist()) == {0, 255}
    assert depth.dtype == torch.float32
    assert ((depth > 0) & (depth < 255)).any()
    assert (depth != depth.round()).any()
    with pytest.raises(ValueError, match="need 2"):
        decode_control(data, "depth", 7, 9, 2)


def test_checkpoint_routes_to_causal_pipeline(tmp_path: Path) -> None:
    from tensorrt_llm._torch.visual_gen.pipeline_registry import AutoPipeline

    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "Cosmos3NanoSimTransferPipeline"})
    )
    # Without registration the generic Cosmos3 substring fallback would select
    # the bidirectional model, which loads these weights but samples incorrectly.
    assert AutoPipeline._detect_from_checkpoint(str(tmp_path)) == "Cosmos3NanoSimTransferPipeline"


@pytest.mark.parametrize(
    "control", [True, {"control": b"x", "control_weight": 0.5}, {"control_path": "control.mp4"}]
)
def test_reject_unsupported_control_requests(control: object) -> None:
    with pytest.raises(ValueError):
        validate_transfer_control(control)
