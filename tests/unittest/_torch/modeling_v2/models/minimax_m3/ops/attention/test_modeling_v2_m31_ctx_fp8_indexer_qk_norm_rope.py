# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m31_ctx_fp8_indexer_qk_norm_rope entry of the MiniMax-M3.1-Flash sm_107 dep2ctx
target: index-Q out and index-K in the cache at the 4 index heads per rank, against the in-place fused norm + RoPE
followed by the E4M3 cast (the entry's reference), byte for byte up to the 0.1% budget the in-tree test of the kernel
allows."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m31_ctx_fp8_indexer_qk_norm_rope import (  # noqa: E501
    m31_ctx_fp8_indexer_qk_norm_rope as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the sm_107 dep2ctx and tp2ctx targets run on SM107 only", allow_module_level=True)

DIM, ROTARY, EPS, THETA, PAGE, MAX_POSITION = 128, 64, 1e-6, 1e7, 128, 16384


def _bytes_close(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype == torch.float8_e4m3fn
    differ = int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
    assert differ <= (a.numel() - 1) // 1000, f"{differ} of {a.numel()} E4M3 bytes differ"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    m, heads = cell.spec["m"], cell.spec["heads"]
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    qk = torch.randn(m, (heads + 1) * DIM, generator=g, device="cuda").bfloat16()
    qw = (torch.randn(DIM, generator=g, device="cuda") * 0.1).bfloat16()
    kw = (torch.randn(DIM, generator=g, device="cuda") * 0.1).bfloat16()
    pos = torch.randint(0, MAX_POSITION, (m,), generator=g, device="cuda", dtype=torch.int32)
    pages = (m + PAGE - 1) // PAGE + 1
    cache = torch.zeros(pages, 1, PAGE, DIM, dtype=torch.float8_e4m3fn, device="cuda")
    slots = torch.randperm(pages * PAGE, generator=g, device="cuda")[:m].to(torch.int32)
    before = qk.clone()
    args = (qk, cache, slots, heads, DIM, ROTARY, EPS, qw, kw, THETA, pos)
    certifying(op)
    q = op(*args)
    assert torch.equal(qk, before), "the BF16 input is left untouched"
    q_ref, k_ref = op.reference(*args)
    _bytes_close(q.reshape(m, heads, DIM), q_ref)
    page, within = slots.long() // PAGE, slots.long() % PAGE
    _bytes_close(cache[page, 0, within], k_ref)
