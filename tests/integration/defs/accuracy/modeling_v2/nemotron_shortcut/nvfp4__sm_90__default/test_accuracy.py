# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from pathlib import Path

import pytest

from .._common import ShortcutTextAccuracy, assert_mtp_greedy_matches_ordinary_decode


class TestShortcutNvfp4Sm90(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/nvfp4"

    def test_gsm8k(self):
        self.evaluate_gsm8k()


@pytest.mark.skip_less_device(4)
def test_mtp_greedy_matches_ordinary_decode(
    model_root: Path, record_property: Callable[[str, object], None]
) -> None:
    assert_mtp_greedy_matches_ordinary_decode(model_root, record_property)
