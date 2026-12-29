# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Whole-model gate for the MiniMax-M3 modeling_v2 target minimax_m3_nvfp4__sm_103__tp4.

GSM8K without speculation and with one-model Eagle3 plus its acceptance probe, in eager and piecewise prefill modes;
the harness is in ``../_common.py``.
"""

import pytest

from .._common import _MiniMaxM3Target, skip_not_sm103


@pytest.mark.usefixtures("require_multicast")
class TestModelingV2MiniMaxM3Nvfp4Sm103Tp4(_MiniMaxM3Target):
    """MiniMax-M3 NVFP4 / sm_103 / tp4: four GB300s."""

    TP = 4

    @skip_not_sm103
    @pytest.mark.skip_less_device(4)
    def test_gsm8k(self):
        self._gsm8k(eagle3=False)

    @skip_not_sm103
    @pytest.mark.skip_less_device(4)
    def test_eagle3_gsm8k_and_acceptance(self):
        self._gsm8k(eagle3=True)

    @skip_not_sm103
    @pytest.mark.skip_less_device(4)
    def test_gsm8k_piecewise_cuda_graph(self) -> None:
        self._gsm8k(eagle3=False, piecewise=True)

    @skip_not_sm103
    @pytest.mark.skip_less_device(4)
    def test_eagle3_gsm8k_and_acceptance_piecewise_cuda_graph(self) -> None:
        self._gsm8k(eagle3=True, piecewise=True)
