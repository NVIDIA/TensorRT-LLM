# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import lpips
import numpy as np
import torch
from defs.common import venv_check_output
from defs.examples.visual_gen.visual_gen_test_utils import (
    VISUAL_GEN_LPIPS_GOLDEN_DIR,
    _golden_media_path,
)
from test_common.llm_data import get_checkpoint

if TYPE_CHECKING:
    from defs.local_venv import PythonVenvRunnerImpl


def test_longlive2_example_streams_two_chunks(
    llm_root: str, llm_venv: PythonVenvRunnerImpl, tmp_path: Path
) -> None:
    checkpoint = Path(get_checkpoint("LongLive-2.0-5B"))
    components = Path(get_checkpoint("Wan2.2-TI2V-5B-Diffusers"))
    metadata = json.loads(
        (Path(VISUAL_GEN_LPIPS_GOLDEN_DIR) / "longlive_lpips_golden_frames.json").read_text()
    )
    frame_indices = metadata["frame_indices"]
    reference_path = _golden_media_path(tmp_path, metadata["frames"], "LongLive frame reference")
    bundle = tmp_path / "model"
    bundle.mkdir()
    (bundle / "model_bf16.pt").symlink_to(checkpoint / "model_bf16.pt")
    for component in ("tokenizer", "text_encoder", "vae"):
        (bundle / component).symlink_to(components / component, target_is_directory=True)

    output_path = tmp_path / "longlive2.pt"
    script = Path(llm_root) / "examples/visual_gen/models/longlive2.py"
    output = venv_check_output(
        llm_venv,
        [
            str(script),
            "--model",
            str(bundle),
            "--prompt",
            metadata["prompt"],
            "--height",
            str(metadata["height"]),
            "--width",
            str(metadata["width"]),
            "--num-frames",
            str(metadata["num_frames"]),
            "--output",
            str(output_path),
        ],
        env={"HF_HUB_OFFLINE": "1", "TLLM_VISUALGEN_CPU_RNG": "0"},
        timeout=300,
    )
    if isinstance(output, bytes):
        output = output.decode()
    assert re.findall(r"Received (\d+) frames", output) == ["29", "32"], output

    payload = torch.load(output_path, weights_only=True, map_location="cpu")
    video = payload["video"]
    assert video.shape == (metadata["num_frames"], metadata["height"], metadata["width"], 3)
    assert video.dtype == torch.uint8
    assert payload["frame_rate"] == metadata["frame_rate"]

    with np.load(reference_path, allow_pickle=False) as golden:
        assert golden["indices"].tolist() == frame_indices
        reference = torch.from_numpy(golden["frames"])
    selected = video[frame_indices]
    assert reference.shape == selected.shape
    assert reference.dtype == torch.uint8
    assert (selected.flatten(1).amax(dim=1) > selected.flatten(1).amin(dim=1)).all()
    with torch.inference_mode():
        scorer = lpips.LPIPS(net=metadata["lpips_net"], verbose=False).cuda().eval()
        actual = selected.permute(0, 3, 1, 2).cuda().float().div(127.5).sub(1)
        expected = reference.permute(0, 3, 1, 2).cuda().float().div(127.5).sub(1)
        scores = scorer(actual, expected).flatten()
    assert torch.isfinite(scores).all()
    assert scores.mean().item() <= metadata["lpips_threshold"], scores.tolist()
    assert scores.max().item() <= metadata["max_frame_lpips_threshold"], scores.tolist()
