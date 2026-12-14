# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from .._common import ShortcutTextAccuracy
from .._engine import BF16_MEMORY_MIB


@pytest.mark.skip_less_device_memory(BF16_MEMORY_MIB)
class TestShortcutBf16(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/bf16"

    def test_gsm8k(self):
        self.evaluate_gsm8k()
