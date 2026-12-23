# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check sparse prefill against the native kernel and a dense reference."""

import math

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_sparse_context import (
    csa2_sparse_context_o_a_input as op,
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 sparse prefill",
)
@pytest.mark.parametrize(
    "cell", [c for c in op.CELLS if c.spec.get("token_major")], ids=lambda c: c.why
)
@torch.inference_mode()
def test_sparse_context_and_replay(cell, certifying):  # noqa: F811
    certifying(op)
    gen = gen_for(cell)
    n, rows, keys = (cell.spec[k] for k in ("n", "rows", "keys"))
    fp8 = torch.float8_e4m3fn
    q = torch.randn(n, 64, 512, device=DEV, generator=gen).to(fp8)
    bank = torch.randn(rows, 512, device=DEV, generator=gen).to(fp8)
    idx = torch.randint(256, rows, (n, keys), generator=gen, device=DEV, dtype=torch.int32)
    lens = torch.randint(1, keys + 1, (n,), generator=gen, device=DEV, dtype=torch.int32)
    # A partial contiguous half must not read the unused NaN rows after its prefix.
    bank.view(torch.uint8)[72:128].fill_(127)
    idx[0, :71] = torch.arange(1, 72, device=DEV)
    lens[0] = 71
    idx.masked_fill_(torch.arange(keys, device=DEV)[None, :] >= lens[:, None], -1)
    bmm2 = torch.tensor([0.25], device=DEV)
    bmm1 = torch.cat((bmm2, bmm2 * math.log2(math.e))) * (512**-0.5)
    sink = torch.randn(64, generator=gen, device=DEV)
    pos = torch.randint(0, 4096, (n,), generator=gen, device=DEV, dtype=torch.int32)
    angles = torch.randn(4096, 32, generator=gen, device=DEV)
    table = torch.cat((angles.cos(), angles.sin()), dim=1)
    args = (q, bank, idx, lens, None, bmm1, bmm2, sink, pos, table, 8)
    with validating(op):
        data, scale = op(*args)
    assert scale.stride(1) == 1 and not scale[:, :, n:].any()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = op(*args)

    def dequantize(data, scale):
        return data.float() * scale[:, :, :n].transpose(1, 2).repeat_interleave(128, 2)

    def check(output):
        data, scale = output
        actual = dequantize(data, scale)
        # The native kernel rounds to BF16 before inverse RoPE. Compare both paths in FP32.
        expected = torch.empty_like(data)
        sf = torch.empty_like(scale, memory_format=torch.contiguous_format)
        torch.ops.trtllm.csa2_sparse_context(
            bank, q, None, idx, lens, bmm1, bmm2, sink, expected, sf, pos, table
        )
        native = dequantize(expected, sf)
        assert (actual - native).norm() < 0.07 * native.norm()
        # Limit the size of the gathered bank in the independent attention reference.
        m = 17
        ref = op.reference(
            q[:m], bank, idx[:m], lens[:m], None, bmm1, bmm2, sink, pos[:m], table, 8
        )
        for value in (actual, native):
            sample = value[:, :m].transpose(0, 1).reshape(m, -1)
            assert (sample - ref).norm() < 0.07 * ref.norm()

    check((data, scale))
    lens[0] = 64
    pos.add_(1).remainder_(4096)
    graph.replay()
    fresh_data, fresh_scale = op(*args)
    assert not torch.equal(data.view(torch.uint8), fresh_data.view(torch.uint8))
    assert torch.equal(replay[0].view(torch.uint8), fresh_data.view(torch.uint8))
    torch.testing.assert_close(replay[1], fresh_scale, atol=0, rtol=0)
    check(replay)

    # A contiguous subview can still violate the vector alignment of the CuTe kernel.
    storage = torch.empty(n + 1, dtype=pos.dtype, device=DEV)
    shifted = storage[1:].copy_(pos)
    fallback, fallback_sf = op(q, bank, idx, lens, None, bmm1, bmm2, sink, shifted, table, 8)
    assert fallback_sf.is_contiguous()
    reference = torch.empty_like(fallback)
    reference_sf = torch.empty_like(fallback_sf)
    torch.ops.trtllm.csa2_sparse_context(
        bank, q, None, idx, lens, bmm1, bmm2, sink, reference, reference_sf, pos, table
    )
    assert torch.equal(fallback.view(torch.uint8), reference.view(torch.uint8))
    torch.testing.assert_close(fallback_sf, reference_sf, atol=0, rtol=0)
