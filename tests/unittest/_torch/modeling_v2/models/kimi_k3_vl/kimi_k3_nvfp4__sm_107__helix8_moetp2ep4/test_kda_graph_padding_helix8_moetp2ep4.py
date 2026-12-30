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
"""CPU output contract of the NVFP4 Helix8 MoE TP2/EP4 KDA graph callback."""

from types import SimpleNamespace

import pytest

__extra_import_path__ = [".."]
pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("num_tokens", [5, 8], ids=["padded", "exact"])
def test_core_break_zeroes_only_padding_rows(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int
) -> None:
    from _kda_graph_test_utils import KdaCoreStub, assert_kda_padding_rows

    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_nvfp4__sm_107__helix8_moetp2ep4 import (
        modeling,
    )

    metadata = SimpleNamespace(num_tokens=num_tokens)
    layer = KdaCoreStub()
    monkeypatch.setattr(modeling, "_extract_kda_extra_attrs", lambda layer_idx: (metadata, layer))
    assert_kda_padding_rows(modeling.kda_core_inplace, num_tokens)
