# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the two ops of the family module spec/m3_force_vec, the fractional forced-acceptance draws of the
MiniMax-M3 sm_107 tp2, tp4 and tp8 targets (all certify each op's ``CELLS``): ``m3_force_vec`` (one shared step
counter) and ``m3_force_vec_req`` (``FORCE_AL_PER_REQUEST``: one draw per request at its own key, its KV length at
the verify).

Tolerance: integer arithmetic and one fp32 comparison, so the counts match the reference exactly.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_force_vec import (  # noqa: E501
    m3_force_vec as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_force_vec import (  # noqa: E501
    m3_force_vec_req as req_op,
)
from tensorrt_llm._torch.speculative.interface import (
    _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
    _FORCE_ACCEPT_RNG_POOL_SIZE,
    _FORCE_ACCEPT_RNG_SEED,
    _FORCE_ACCEPT_RNG_SLOT_STRIDE,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("m3_force_vec requires a CUDA device", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """Exact; the draw bumps the shared step counter once."""
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(5)
    pool = torch.rand(_FORCE_ACCEPT_RNG_POOL_SIZE, generator=g, device="cuda")
    counter = torch.tensor([41], dtype=torch.int64, device="cuda")
    out = torch.empty(spec["batch"], dtype=torch.int32, device="cuda")
    args = (pool, counter, out, spec["batch"], 2, 4, spec["frac"], _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
            _FORCE_ACCEPT_RNG_SLOT_STRIDE, _FORCE_ACCEPT_RNG_POOL_SIZE - 1, spec["block"])  # fmt: skip
    ref = op.reference(*args)
    with validating(op):
        op(*args)
    assert int(counter.item()) == 42, "the draw bumps the step counter once"
    assert torch.equal(out, ref)


@pytest.mark.parametrize("cell", req_op.CELLS, ids=[c.why[:48] for c in req_op.CELLS])
def test_certified_cells_per_request(cell) -> None:
    """Exact. The reference is a function of each request's own key only, so matching it also means a request's count
    does not depend on the call history, its slot in the batch or the other requests."""
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(7)
    pool = torch.rand(_FORCE_ACCEPT_RNG_POOL_SIZE, generator=g, device="cuda")
    # Each request's key is its KV length at the verify: long, distinct, arbitrary.
    keys = torch.randint(
        1, 1 << 20, (spec["batch"],), generator=g, device="cuda", dtype=torch.int64
    ).to(torch.int32)
    out = torch.empty(spec["batch"], dtype=torch.int32, device="cuda")
    args = (pool, keys, out, spec["batch"], 2, 4, spec["frac"], _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
            _FORCE_ACCEPT_RNG_POOL_SIZE - 1, spec["block"])  # fmt: skip
    ref = req_op.reference(*args)
    with validating(req_op):
        req_op(*args)
    assert torch.equal(out, ref)


def test_per_request_counts_follow_the_forced_fraction() -> None:
    """Over 25,600 consecutive keys on the worker's fixed-seed pool, about 60% of the requests draw the extra token:
    the key stride spreads the keys over the pool (the reference uses the same stride, so it cannot show this)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(_FORCE_ACCEPT_RNG_SEED)
    pool = torch.rand(_FORCE_ACCEPT_RNG_POOL_SIZE, dtype=torch.float32, generator=g).cuda()
    keys = torch.arange(100_000, 100_000 + 64 * 400, dtype=torch.int32, device="cuda")
    counts = []
    for i in range(0, keys.numel(), 64):
        out = torch.empty(64, dtype=torch.int32, device="cuda")
        req_op(pool, keys[i : i + 64], out, 64, 2, 4, 0.6, _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
               _FORCE_ACCEPT_RNG_POOL_SIZE - 1, 64)  # fmt: skip
        counts.append(out)
    counts = torch.cat(counts)
    assert set(counts.tolist()) <= {2, 3}
    extra = (counts == 3).float().mean().item()
    assert abs(extra - 0.6) < 0.02, extra
