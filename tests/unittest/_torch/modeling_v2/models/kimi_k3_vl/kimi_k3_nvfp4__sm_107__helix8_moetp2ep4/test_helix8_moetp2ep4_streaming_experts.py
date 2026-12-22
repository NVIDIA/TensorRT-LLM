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
"""Streaming checkpoint parity for Kimi K3 helix8_moetp2ep4."""

from pathlib import Path

import pytest

__extra_import_path__ = [".."]
from _kimi_k3_streaming_experts import check_streaming_expert_bytes  # noqa: E402


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp_rank", [0, 1])
def test_k3_target_streaming_experts(tmp_path: Path, tp_rank: int) -> None:
    check_streaming_expert_bytes(
        "helix8_moetp2ep4",
        tp=2,
        ep=4,
        impl="trtllm.cutedsl.fused_fc12.nvfp4",
        tmp_path=tmp_path,
        tp_rank=tp_rank,
    )
