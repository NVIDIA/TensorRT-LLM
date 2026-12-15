# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.stochastic_state_store import (
    stochastic_state_store,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = [
    skip_pre_blackwell,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]


@pytest.mark.parametrize("cell", stochastic_state_store.CELLS, ids=lambda c: c.why)
def test_stochastic_rounding(cell, certifying):  # noqa: F811
    certifying(stochastic_state_store)
    size = cell.spec["size"]
    lower, upper = 1.0, 1.0 + 2**-10
    slots = torch.tensor([3, -1, 1], dtype=torch.int32, device="cuda")
    final = torch.arange(3, dtype=torch.float32, device="cuda")[:, None].expand(-1, size)
    if cell.spec.get("midpoint"):
        final = torch.full_like(final, (lower + upper) / 2)
    storage = torch.full((4, 2, size), -1, dtype=torch.float16, device="cuda")
    seed = torch.tensor([23], device="cuda")
    expected = stochastic_state_store.reference(storage[:, 1], slots, final, seed, 5)

    def rounded(key):
        copied = storage.clone()
        stochastic_state_store(copied[:, 1], slots, final, key, philox_rounds=5)
        assert torch.equal(copied[:, 0], storage[:, 0])
        assert torch.equal(copied[::2], storage[::2])
        return copied[:, 1]

    first = rounded(seed)
    if not cell.spec.get("midpoint"):
        assert torch.equal(first.float(), expected)
        return
    live = first[1::2]
    assert live.unique().tolist() == [lower, upper]
    # Six standard errors of a Bernoulli half-step over both active rows.
    tolerance = 3 * (upper - lower) / live.numel() ** 0.5
    torch.testing.assert_close(live.float().mean(), expected[1::2].mean(), atol=tolerance, rtol=0)
    assert torch.equal(first, rounded(seed))
    assert not torch.equal(first, rounded(torch.tensor([41], device="cuda")))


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
