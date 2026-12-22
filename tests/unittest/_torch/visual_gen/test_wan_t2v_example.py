# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import runpy
import sys
from pathlib import Path

import pytest


@pytest.mark.cpu_only
@pytest.mark.parametrize("frames", ["-3", "2"])
def test_invalid_frame_count(
    frames: str, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    script = Path(__file__).resolve().parents[4] / "examples/visual_gen/models/wan_t2v.py"
    monkeypatch.setattr("tensorrt_llm.VisualGen", lambda **kwargs: pytest.fail("Engine started"))
    monkeypatch.setattr(sys, "argv", [str(script), "--num_frames", frames])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(script), run_name="__main__")
    assert exc.value.code == 2
    assert "--num_frames must be positive" in capfd.readouterr().err
