# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from pathlib import Path

import pytest

from .....conftest import skip_no_hopper
from .._common import ShortcutTextAccuracy, assert_mtp_greedy_matches_ordinary_decode
from .._engine import hopper_quantized_tp_params

pytestmark = skip_no_hopper


class TestShortcutNvfp4Sm90(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/nvfp4"

    @pytest.mark.parametrize("tp", hopper_quantized_tp_params())
    def test_gsm8k(self, tp: int):
        self.evaluate_gsm8k(tp=tp, check_long_context=True)


@pytest.mark.parametrize("tp", hopper_quantized_tp_params())
def test_mtp_greedy_matches_ordinary_decode(
    model_root: Path, tp: int, record_property: Callable[[str, object], None]
) -> None:
    assert_mtp_greedy_matches_ordinary_decode(model_root, record_property, tp=tp)
