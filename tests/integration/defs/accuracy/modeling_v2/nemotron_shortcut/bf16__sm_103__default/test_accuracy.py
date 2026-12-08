# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from .....conftest import skip_pre_blackwell
from .._common import ShortcutTextAccuracy
from .._engine import SM103_BF16_TP4_MEMORY_MB, skip_no_sm103

pytestmark = [
    skip_pre_blackwell,
    skip_no_sm103,
    pytest.mark.skip_less_device(4),
    pytest.mark.skip_less_device_memory(SM103_BF16_TP4_MEMORY_MB),
]


class TestShortcutBf16(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/bf16"

    def test_gsm8k(self):
        self.evaluate_gsm8k(tp=4)
