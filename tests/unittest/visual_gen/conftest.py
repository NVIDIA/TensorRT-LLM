# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures shared by the VisualGen unit tests."""

import pytest


@pytest.fixture(autouse=True)
def _video_pipe_switch_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with ``TRTLLM_VIDEO_ENCODING_PIPE=serial``.

    The MP4 encoder reads the switch on every encode. The tests that mock the ffmpeg process
    expect the serial path's single ``communicate()`` call; unset, or with another value
    exported in the shell that runs the tests, the switch would send them down the chunked
    path. A test of that path, or of the default, sets or unsets the switch itself.
    """
    monkeypatch.setenv("TRTLLM_VIDEO_ENCODING_PIPE", "serial")
