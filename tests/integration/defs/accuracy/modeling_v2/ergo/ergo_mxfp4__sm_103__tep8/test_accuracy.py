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
"""Ergo GSM8K on TEP8 with a BF16 KV cache."""

import pytest

from .._common import _ErgoTarget, skip_not_sm103


class TestModelingV2ErgoMxfp4Sm103Tep8(_ErgoTarget):
    @skip_not_sm103
    @pytest.mark.skip_less_mpi_world_size(8)
    def test_gsm8k(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._bf16_gsm8k(monkeypatch, 8, attention_dp=False)
