# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.stochastic_state_store import (
    stochastic_state_store,
)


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
