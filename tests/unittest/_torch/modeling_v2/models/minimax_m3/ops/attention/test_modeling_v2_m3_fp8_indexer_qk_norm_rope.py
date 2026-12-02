# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for ops/attention/m3_fp8_indexer_qk_norm_rope (the sm_107 build): index-Q out and index-K in the cache
against the in-place fused norm + RoPE followed by the E4M3 cast, over the cells of the MiniMax-M3 sm_107 tp2, tp4
and tp8 targets (``CELLS_BY_TP``; tp2 and tp8 certify the same cells, which run once).

Tolerance: one E4M3 code, derived at ``_bytes_close``.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_fp8_indexer_qk_norm_rope import (  # noqa: E501
    m3_fp8_indexer_qk_norm_rope as op,
)

__extra_import_path__ = [
    "../../../..",
    "../..",
    "~/tests/unittest/_torch/modeling_v2/models/minimax_m3",
]
from _m3_test_inputs import gen, seed_of  # noqa: E402 — needs the path declared above
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import validating  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("m3_fp8_indexer_qk_norm_rope requires a CUDA device", allow_module_level=True)

DIM, ROTARY, EPS, THETA, PAGE = 128, 64, 1e-6, 5e6, 128
# Every TP's cells; identical ones (tp2 and tp8 have the same heads per rank) run once.
CELLS = list({repr(c): c for c in op.CELLS}.values())


def _bytes_close(a: torch.Tensor, b: torch.Tensor) -> None:
    # Tolerance: one E4M3 code (atol=2**-9, rtol=2**-3). The op and the reference both compute the RMS norm and the
    # RoPE in fp32, round to BF16 and cast to E4M3; their fp32 values differ by a few fp32 ulps (another order of the
    # 128-term sum of squares and another sin/cos evaluation), which can move the BF16 rounding by one BF16 ulp and so
    # the E4M3 cast by at most one code: 2**-3 of the value for a normal E4M3 value (3 mantissa bits), 2**-9 absolute
    # in E4M3's subnormal range. A wrong head, position or weight moves values by many codes.
    assert a.shape == b.shape and a.dtype == b.dtype == torch.float8_e4m3fn
    assert_close_to_reference(a.float(), b.float(), atol=2**-9, rtol=2**-3, what="e4m3")


@pytest.mark.parametrize("cell", CELLS, ids=[f"heads{c.spec['heads']}-{c.why[:40]}" for c in CELLS])
def test_certified_cells(cell) -> None:
    m, heads = cell.spec["m"], cell.spec["heads"]
    g = gen(seed_of(cell.why))
    qk = torch.randn(m, (heads + 1) * DIM, generator=g, device="cuda").to(torch.bfloat16)
    qw = (torch.randn(DIM, generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    kw = (torch.randn(DIM, generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    pos = torch.randint(0, 200000, (m,), generator=g, device="cuda", dtype=torch.int32)
    pages = (m + PAGE - 1) // PAGE + 1
    cache = torch.zeros(pages, 1, PAGE, DIM, dtype=torch.float8_e4m3fn, device="cuda")
    slots = torch.randperm(pages * PAGE, generator=g, device="cuda")[:m].to(torch.int32)
    before = qk.clone()
    args = (qk, cache, slots, heads, DIM, ROTARY, EPS, qw, kw, THETA, pos)
    with validating(op):
        q = op(*args)
    assert torch.equal(qk, before), "the BF16 input is left untouched"
    q_ref, k_ref = op.reference(*args)
    _bytes_close(q.reshape(m, heads, DIM), q_ref)
    flat = cache.view(-1, DIM)
    _bytes_close(flat[slots.long()], k_ref)
