# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
from pathlib import Path

import lpips
import numpy as np
import torch
from defs.common import venv_check_output
from test_common.llm_data import get_checkpoint

_FRAME_INDICES = [0, 14, 28, 29, 45, 60]
_PROMPT = "A small silver robot walks through a bright laboratory."
_MAX_MEAN_LPIPS = 0.10
_MAX_FRAME_LPIPS = 0.20


def test_longlive2_example_streams_two_chunks(llm_root, llm_venv, tmp_path: Path) -> None:
    checkpoint = Path(get_checkpoint("LongLive-2.0-5B"))
    components = Path(get_checkpoint("Wan2.2-TI2V-5B-Diffusers"))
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
            _PROMPT,
            "--height",
            "256",
            "--width",
            "256",
            "--num-frames",
            "61",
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
    assert video.shape == (61, 256, 256, 3)
    assert video.dtype == torch.uint8
    assert payload["frame_rate"] == 24

    with np.load(Path(__file__).with_name("reference_frames.npz"), allow_pickle=False) as golden:
        assert golden["indices"].tolist() == _FRAME_INDICES
        reference = torch.from_numpy(golden["frames"])
    selected = video[_FRAME_INDICES]
    assert reference.shape == selected.shape
    assert reference.dtype == torch.uint8
    assert (selected.flatten(1).amax(dim=1) > selected.flatten(1).amin(dim=1)).all()
    with torch.inference_mode():
        scorer = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
        actual = selected.permute(0, 3, 1, 2).cuda().float().div(127.5).sub(1)
        expected = reference.permute(0, 3, 1, 2).cuda().float().div(127.5).sub(1)
        scores = scorer(actual, expected).flatten()
    assert torch.isfinite(scores).all()
    assert scores.mean().item() <= _MAX_MEAN_LPIPS, scores.tolist()
    assert scores.max().item() <= _MAX_FRAME_LPIPS, scores.tolist()
