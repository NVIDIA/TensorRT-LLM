# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from .._common import ShortcutTextAccuracy


class TestShortcutMxfp8(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/mxfp8"

    def test_gsm8k(self):
        self.evaluate_gsm8k()

    @pytest.mark.skip_device_not_contain(["GB200", "GB300"])
    def test_gsm8k_online_eplb(self) -> None:
        self.evaluate_gsm8k_online_eplb(attention_dp=False)
