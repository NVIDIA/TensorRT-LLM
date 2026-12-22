# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from .....conftest import skip_pre_blackwell
from .._common import ShortcutTextAccuracy
from .._engine import skip_no_sm10x

pytestmark = [skip_pre_blackwell, skip_no_sm10x, pytest.mark.skip_less_device(4)]


class TestShortcutMxfp8(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/mxfp8"

    def test_gsm8k(self):
        self.evaluate_gsm8k(tp=4)

    @pytest.mark.skip_device_not_contain(["GB200", "GB300"])
    def test_gsm8k_online_eplb(self) -> None:
        self.evaluate_gsm8k_online_eplb(attention_dp=False)
