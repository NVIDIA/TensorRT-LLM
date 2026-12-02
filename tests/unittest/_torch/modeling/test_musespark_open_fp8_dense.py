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
"""Host-side contracts of the opt-in MXFP8 dense projections (``MUSESPARK_OPEN_FP8_DENSE``)."""

import pytest
import torch

from tensorrt_llm._torch.models import modeling_musespark_open as modeling


@pytest.mark.parametrize(
    "value,expected",
    [(None, False), ("", False), ("0", False), ("off", False), ("1", True), ("true", True)],
)
def test_switch_parsing(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("MUSESPARK_OPEN_FP8_DENSE", raising=False)
    else:
        monkeypatch.setenv("MUSESPARK_OPEN_FP8_DENSE", value)
    assert modeling._fp8_dense_enabled() is expected


def test_cpu_weight_is_left_unquantized():
    module = torch.nn.Module()
    module.weight = torch.zeros(64, 256, dtype=torch.bfloat16)
    modeling._quantize_dense_projection_mxfp8(module)
    assert getattr(module, "_mxfp8_weight", None) is None
    assert not hasattr(module, "quant_method")


def test_apply_into_declines_without_copy_or_below_min_rows():
    method = modeling.MuseSparkOpenMxfp8DenseLinearMethod()
    module = torch.nn.Module()
    x = torch.zeros(8, 256, dtype=torch.bfloat16)
    out = torch.zeros(8, 64, dtype=torch.bfloat16)
    assert method.apply_into(module, x, out) is False
