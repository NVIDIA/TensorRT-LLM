# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from .._common import ShortcutTextAccuracy


@pytest.mark.skip_less_device(8)
class TestShortcutBf16Sm90(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/bf16"

    def test_gsm8k(self):
        self.evaluate_gsm8k()
