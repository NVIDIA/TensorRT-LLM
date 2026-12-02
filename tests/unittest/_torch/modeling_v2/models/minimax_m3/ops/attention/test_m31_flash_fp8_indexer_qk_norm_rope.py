# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m31_fp8_indexer_qk_norm_rope entry of the MiniMax-M3.1-Flash sm_107 targets: index-Q
out and index-K in the cache against the in-place fused norm + RoPE followed by the E4M3 cast, within one E4M3 code
(derived at ``_bytes_close``)."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m31_fp8_indexer_qk_norm_rope import (  # noqa: E501
    m3_fp8_indexer_qk_norm_rope as op,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the sm_107 targets run on SM107 only", allow_module_level=True)

DIM, ROTARY, EPS, THETA, PAGE = 128, 64, 1e-6, 5e6, 128
# The targets share most cells; each distinct one runs once.
CELLS = list({repr(c): c for c in op.CELLS}.values())


def _bytes_close(a: torch.Tensor, b: torch.Tensor) -> None:
    # Tolerance: one E4M3 code (atol=2**-9, rtol=2**-3). The op and the reference both compute the RMS norm and the
    # RoPE in fp32, round to BF16 and cast to E4M3; their fp32 values differ by a few fp32 ulps (another order of the
    # 128-term sum of squares and another sin/cos evaluation), which can move the BF16 rounding by one BF16 ulp and so
    # the E4M3 cast by at most one code: 2**-3 of the value for a normal E4M3 value (3 mantissa bits), 2**-9 absolute
    # in E4M3's subnormal range. A wrong head, position or weight moves values by many codes.
    assert a.shape == b.shape and a.dtype == b.dtype == torch.float8_e4m3fn
    assert_close_to_reference(a.float(), b.float(), atol=2**-9, rtol=2**-3, what="e4m3")


@pytest.mark.parametrize("cell", CELLS, ids=[f"{c.why[:40]}-h{c.spec['heads']}" for c in CELLS])
def test_certified_cells(cell) -> None:
    m, heads = cell.spec["m"], cell.spec["heads"]
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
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
    _bytes_close(cache.view(-1, DIM)[slots.long()], k_ref)
