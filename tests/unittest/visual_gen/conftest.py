# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures shared by the VisualGen unit tests."""

import pytest


@pytest.fixture(autouse=True)
def _video_pipe_switch_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with ``TRTLLM_VIDEO_ENCODING_PIPE`` unset.

    The MP4 encoder reads the switch on every encode. A value exported in the shell that runs
    the tests would otherwise send the tests that mock ffmpeg and expect the default path down
    the other one. A test that wants a value sets it itself.
    """
    monkeypatch.delenv("TRTLLM_VIDEO_ENCODING_PIPE", raising=False)
