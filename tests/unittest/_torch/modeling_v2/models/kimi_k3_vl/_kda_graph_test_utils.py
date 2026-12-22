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
"""Shared CPU assertions for each Kimi K3 ModelCore's KDA graph callback."""

from collections.abc import Callable
from types import SimpleNamespace

import torch


class KdaCoreStub:
    """Write ones only to the live rows, leaving the padding untouched."""

    def _forward_impl(
        self, hidden_states: torch.Tensor, metadata: SimpleNamespace, output: torch.Tensor
    ) -> torch.Tensor:
        output[: metadata.num_tokens].fill_(1.0)
        return output

    _core = _forward_impl


def assert_kda_padding_rows(
    core: Callable[[torch.Tensor, str, torch.Tensor], None], num_tokens: int
) -> None:
    """Check every live and padding row in the existing eight-row BF16 case."""
    output = torch.full((8, 2, 128), float("nan"), dtype=torch.bfloat16)
    core(torch.zeros(8, 16), "0", output)
    assert torch.equal(output[:num_tokens], torch.ones_like(output[:num_tokens]))
    assert torch.equal(output[num_tokens:], torch.zeros_like(output[num_tokens:]))
