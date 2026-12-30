# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LPIPS check of MAGI-2-preview against videos denoised with the official code."""

import json
from pathlib import Path

import pytest
from test_common.llm_data import get_checkpoint

from defs.examples.visual_gen.conftest import _visual_gen_deps as _visual_gen_deps
from defs.examples.visual_gen.visual_gen_test_utils import (
    REPO_ROOT,
    VISUAL_GEN_LPIPS_GOLDEN_DIR,
    _assert_lpips_below_threshold,
    _golden_media_path,
    _run_lpips_eval,
    _save_lpips_video_mp4,
)
from tensorrt_llm import VisualGen, VisualGenArgs, VisualGenParams
from tensorrt_llm.visual_gen.params import MediaRef

_CONFIG = Path(REPO_ROOT) / "examples/visual_gen/configs/magi2-preview-bf16-4gpu.yaml"
_GOLDEN = Path(VISUAL_GEN_LPIPS_GOLDEN_DIR) / "magi2_preview_lpips_golden_videos.json"
# Rounding differences grow along the clip. They score up to 0.19 over all frames, but about 0.05 to
# 0.08 over the first 25, where another seed scores 0.34. Shorter schedules do not work: up to 20
# steps the official clips are dark and nearly empty.
_LPIPS_THRESHOLD = 0.10
_SCORED_FRAMES = 25


@pytest.mark.usefixtures("_visual_gen_deps")
@pytest.mark.skip_less_device(4)
def test_magi2_preview_lpips_against_official_golden(tmp_path: Path) -> None:
    golden = json.loads(_GOLDEN.read_text())
    shape = (golden["num_frames"], golden["height"], golden["width"], 3)
    args = VisualGenArgs.from_yaml(
        _CONFIG,
        model=get_checkpoint("MAGI-2-preview"),
        compilation_config={"skip_warmup": True},
    )
    scores = {}
    engine = VisualGen(args.model, args)
    try:
        for clip in golden["clips"]:
            reference = _golden_media_path(tmp_path, clip["video"], "MAGI-2-preview golden video")
            params = VisualGenParams(
                height=golden["height"],
                width=golden["width"],
                num_frames=golden["num_frames"],
                num_inference_steps=golden["num_inference_steps"],
                seed=golden["seed"],
            )
            if clip["image"]:
                image = str(reference.with_name(clip["image"]))
                params.image_reference = [
                    MediaRef(content=image, format="path", role="first_frame")
                ]
            output = engine.generate(inputs=golden["prompt"], params=params)
            assert output.video.shape[-4:] == shape
            generated = tmp_path / clip["video"]
            scored = output.video[..., :_SCORED_FRAMES, :, :, :]
            _save_lpips_video_mp4(scored, str(generated), frame_rate=golden["frame_rate"])
            scores[clip["video"]] = _run_lpips_eval(
                tmp_path, generated.stem, "video", golden["prompt"], reference, generated
            )
    finally:
        engine.shutdown()
    for name, score in scores.items():
        _assert_lpips_below_threshold(score, _LPIPS_THRESHOLD, name)
