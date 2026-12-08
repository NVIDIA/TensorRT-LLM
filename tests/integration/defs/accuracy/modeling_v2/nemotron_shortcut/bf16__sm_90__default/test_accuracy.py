# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from .....conftest import skip_no_hopper
from .._common import ShortcutTextAccuracy
from .._engine import H200_OR_BLACKWELL_MEMORY_MB

pytestmark = skip_no_hopper


@pytest.mark.skip_less_device(8)
@pytest.mark.skip_less_device_memory(H200_OR_BLACKWELL_MEMORY_MB)
class TestShortcutBf16Sm90(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/bf16"

    def test_gsm8k(self):
        self.evaluate_gsm8k(tp=8)
