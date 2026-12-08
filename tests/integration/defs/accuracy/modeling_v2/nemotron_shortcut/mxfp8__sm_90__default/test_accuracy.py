# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from .....conftest import skip_no_hopper
from .._common import ShortcutTextAccuracy
from .._engine import hopper_quantized_tp_params

pytestmark = skip_no_hopper


class TestShortcutMxfp8Sm90(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/mxfp8"

    @pytest.mark.parametrize("tp", hopper_quantized_tp_params())
    def test_gsm8k(self, tp: int):
        self.evaluate_gsm8k(tp=tp)
