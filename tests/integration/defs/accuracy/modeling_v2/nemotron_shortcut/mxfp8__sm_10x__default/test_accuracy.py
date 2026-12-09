# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from tensorrt_llm._utils import get_sm_version

from .._common import ONLINE_EPLB_LAYOUTS, ShortcutTextAccuracy


class TestShortcutMxfp8(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/mxfp8"

    def test_gsm8k(self):
        self.evaluate_gsm8k()

    # MXFP8 admits online placement with attention TP only.
    @pytest.mark.parametrize(
        "layout", [name for name, (_, dp, _, _) in ONLINE_EPLB_LAYOUTS.items() if not dp]
    )
    def test_gsm8k_online_eplb(self, layout):
        if ONLINE_EPLB_LAYOUTS[layout][0] < 4 and get_sm_version() == 100:
            pytest.skip("The MXFP8 checkpoint needs four GB200 GPUs")
        self.evaluate_gsm8k_online_eplb(layout)
