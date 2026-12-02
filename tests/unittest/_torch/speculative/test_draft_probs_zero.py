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
"""zero_draft_probs: the fused launch writes the same bits as the indexed assignment."""

import pytest
import torch

from tensorrt_llm._torch.speculative import draft_probs_zero

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

NUM_SLOTS, ROWS, VOCAB = 9, 4, 5003
# A slot may repeat: one row zeroed twice.
SLOT_IDS = [5, 1, 7, 1]


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_zero_matches_indexed_assignment(monkeypatch, fused, slot_dtype):
    monkeypatch.setattr(draft_probs_zero, "_ZERO_FUSED", fused)
    torch.manual_seed(0)
    draft_probs = torch.rand((NUM_SLOTS, ROWS + 1, VOCAB + 7), device="cuda")
    slots = torch.tensor(SLOT_IDS, dtype=slot_dtype, device="cuda")
    expected = draft_probs.clone()
    expected[slots.long(), :ROWS, :VOCAB] = 0.0

    draft_probs_zero.zero_draft_probs(draft_probs, slots, ROWS, VOCAB)

    assert torch.equal(draft_probs.view(torch.int32), expected.view(torch.int32))
