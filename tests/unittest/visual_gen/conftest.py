# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures shared by the VisualGen unit tests."""

import pytest

from tensorrt_llm.media import encoding


@pytest.fixture(autouse=True)
def _video_pipe_switch_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with ``TRTLLM_VIDEO_ENCODING_PIPE`` unset.

    The MP4 encoder reads the switch on every encode. Unset, the tests run on the path the
    default selects, whatever is exported in the shell that runs them. A test that mocks the
    ffmpeg process and expects the serial path's single ``communicate()`` call sets ``serial``
    itself. No test starts with a ``serial`` that the client selected.
    """
    monkeypatch.delenv(encoding._PIPE_MODE_ENV, raising=False)
    monkeypatch.setattr(encoding, "_client_selected_serial", False)
