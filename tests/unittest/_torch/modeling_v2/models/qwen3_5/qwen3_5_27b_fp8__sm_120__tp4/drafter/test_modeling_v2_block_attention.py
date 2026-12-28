# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the DFlash block_attention entry: every cell against the fp32 torch reference."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.drafter.ops.block_attention import (
    block_attention as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

pytestmark = pytest.mark.skipif(get_sm_version() != 120, reason="certified on sm_120")


def _build(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    B, blk, ctx = spec["batch"], spec["block"], spec["ctx"]
    hq, hkv, d = spec["heads"], spec["kv_heads"], spec["head_dim"]
    pool, S = B + 2, ctx + blk + 16  # spare slots and spare rows: requests do not read them
    rnd = lambda *s: torch.randn(*s, generator=g, device="cuda").to(torch.bfloat16)  # noqa: E731
    q = rnd(B, blk, hq, d)
    k_cache, v_cache = rnd(pool, S, hkv, d), rnd(pool, S, hkv, d)
    # Requests sit at shuffled slots with different context lengths.
    lens = (
        torch.tensor([max(ctx - 37 * b, 0) for b in range(B)], dtype=torch.int32, device="cuda")
        + blk
    )
    slots = torch.randperm(pool, generator=g, device="cuda")[:B].to(torch.int32)
    return q, k_cache, v_cache, lens, slots


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    s = cell.spec
    q, k, v, lens, slots = _build(s, seed=zlib.crc32(cell.why.encode()) % 2**31)
    k0, v0 = k.clone(), v.clone()
    args = (q, k, v, lens, slots, s["causal"], s["window"])
    out = op(*args)
    assert out.shape == q.shape and out.dtype == q.dtype
    torch.testing.assert_close(out, op.reference(*args), rtol=2e-2, atol=2e-2)
    assert torch.equal(k, k0) and torch.equal(v, v0), "the op only reads the cache"


def test_guard_refuses_a_cache_shorter_than_the_keys() -> None:
    s = op.CELLS[0].spec
    q, k, v, lens, slots = _build(s, seed=1)
    with pytest.raises(AssertionError, match="exceed the cache"):
        op.is_valid(q, k[:, :16], v[:, :16], lens, slots, True, (2047, 2047))


def test_guard_refuses_block_rows_missing_from_the_count() -> None:
    s = op.CELLS[0].spec
    q, k, v, lens, slots = _build(s, seed=1)
    with pytest.raises(AssertionError, match="own rows"):
        op.is_valid(q, k, v, torch.ones_like(lens), slots, True, (2047, 2047))
