# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from pathlib import Path

import pytest

from .....conftest import skip_pre_blackwell
from .._common import ShortcutTextAccuracy, assert_mtp_greedy_matches_ordinary_decode
from .._engine import skip_no_sm10x

pytestmark = [skip_pre_blackwell, skip_no_sm10x, pytest.mark.skip_less_device(4)]


class TestShortcutNvfp4(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/nvfp4"

    def test_gsm8k(self):
        self.evaluate_gsm8k(tp=4)


def test_mtp_greedy_matches_ordinary_decode(
    model_root: Path, record_property: Callable[[str, object], None]
) -> None:
    assert_mtp_greedy_matches_ordinary_decode(model_root, record_property, tp=4)
