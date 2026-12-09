# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.stochastic_state_store import (
    stochastic_state_store,
)

pytestmark = [
    skip_pre_blackwell,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]


def test_stochastic_rounding_at_fp16_midpoint() -> None:
    lower, upper = 1.0, 1.0 + 2**-10
    final = torch.full((1, 1024), (lower + upper) / 2, dtype=torch.float32, device="cuda")
    slots = torch.tensor([0], dtype=torch.int32, device="cuda")

    def rounded(seed: int) -> torch.Tensor:
        pool = torch.empty_like(final, dtype=torch.float16)
        stochastic_state_store(
            pool, slots, final, torch.tensor([seed], device="cuda"), philox_rounds=5
        )
        return pool

    first = rounded(23)
    assert first.unique().tolist() == [lower, upper]
    assert torch.equal(first, rounded(23))
    assert not torch.equal(first, rounded(41))


def test_store_prefill_state_beyond_int32_index():
    state_size = 2**21
    last_row = 1024
    final = torch.empty((last_row + 1, state_size), dtype=torch.float32, device="cuda")
    final[last_row].fill_(1.5)
    slots = torch.full((last_row + 1,), -1, dtype=torch.int32, device="cuda")
    slots[last_row] = 0
    pool = torch.zeros((1, state_size), dtype=torch.float16, device="cuda")
    seed = torch.tensor([23], dtype=torch.int64, device="cuda")

    stochastic_state_store(pool, slots, final, seed, philox_rounds=5)

    assert torch.all(pool[0] == 1.5).item()
