# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Mamba SSM stochastic-rounding Philox seed plumbing.

The cache manager owns a persistent per-cache-slot int64 seed buffer that is
deterministically initialized and rewritten on fresh request assignment. These
tests pin pure-function seed generation, deterministic allocation, and per-slot
reset without per-forward `torch.randint`.
"""

import pytest
import torch

from tensorrt_llm._torch.modules.mamba.cache_manager import Mamba2State
from tensorrt_llm._torch.modules.mamba.cache_manager import (
    allocate_mamba_seed_buffer as _allocate_mamba_seed_buffer,
)
from tensorrt_llm._torch.modules.mamba.cache_manager import (
    compute_deterministic_mamba_seed as _compute_deterministic_mamba_seed,
)
from tensorrt_llm._torch.modules.mamba.cache_manager import (
    mamba_seed_rank_offset as _mamba_rank_offset,
)
from tensorrt_llm.mapping import Mapping


def test_deterministic_seed_is_pure_function():
    s1 = _compute_deterministic_mamba_seed(counter=7, slot=3, rank_offset=42)
    s2 = _compute_deterministic_mamba_seed(counter=7, slot=3, rank_offset=42)
    assert s1 == s2
    assert 0 < s1 < (1 << 62)


def test_deterministic_seed_distinct_inputs_distinct_outputs():
    s_a = _compute_deterministic_mamba_seed(1, 0, 0)
    s_b = _compute_deterministic_mamba_seed(1, 1, 0)
    s_c = _compute_deterministic_mamba_seed(1, 0, 1)
    s_d = _compute_deterministic_mamba_seed(2, 0, 0)
    # All four (counter, slot, rank_offset) keys yield distinct seeds.
    assert len({s_a, s_b, s_c, s_d}) == 4


def test_rank_offset_distinct_per_rank():
    o0 = _mamba_rank_offset(Mapping(world_size=4, tp_size=4, pp_size=1, rank=0))
    o1 = _mamba_rank_offset(Mapping(world_size=4, tp_size=4, pp_size=1, rank=1))
    o2 = _mamba_rank_offset(Mapping(world_size=4, tp_size=4, pp_size=1, rank=2))
    o3 = _mamba_rank_offset(Mapping(world_size=4, tp_size=4, pp_size=1, rank=3))
    assert len({o0, o1, o2, o3}) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_allocated_buffer_is_reproducible_and_nonzero():
    device = torch.device("cuda")
    buf1 = _allocate_mamba_seed_buffer(8, rank_offset=5, device=device)
    buf2 = _allocate_mamba_seed_buffer(8, rank_offset=5, device=device)
    assert buf1.dtype == torch.int64
    assert buf1.shape == (8,)
    assert torch.equal(buf1, buf2)
    assert (buf1 > 0).all().item()
    # All eight slots should differ; collisions would defeat per-slot
    # variance in the replay kernel.
    assert buf1.unique().numel() == 8


def test_per_slot_reset_is_deterministic_and_uses_no_randint(monkeypatch):
    state = Mamba2State(stochastic_rounding=True)
    state.rand_seed = _allocate_mamba_seed_buffer(4, rank_offset=0, device=torch.device("cpu"))
    original = state.rand_seed.clone()
    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: pytest.fail("unexpected randint"))
    for counter in (1, 2):
        state.reset_slots(torch.tensor([1]), [1])
        assert state.rand_seed[1].item() == _compute_deterministic_mamba_seed(counter, 1, 0)
        torch.testing.assert_close(state.rand_seed[[0, 2, 3]], original[[0, 2, 3]])
