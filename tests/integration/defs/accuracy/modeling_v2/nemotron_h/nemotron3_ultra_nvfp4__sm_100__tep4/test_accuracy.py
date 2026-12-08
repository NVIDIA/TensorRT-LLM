# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from .._common import UltraGsm8k


class TestUltraSm100Tep4(UltraGsm8k):
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_device_not_contain(["GB200"])
    def test_gsm8k_mtp5(self):
        self.run_gsm8k(attention_dp=False)
