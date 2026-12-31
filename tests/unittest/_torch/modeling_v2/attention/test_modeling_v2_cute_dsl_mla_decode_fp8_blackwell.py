# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cute_dsl_mla_decode_fp8_blackwell catalog entry."""

from __future__ import annotations

import math
import zlib

import cutlass
import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401
from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLNVMlaDecodeBlackwellRunner
from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.attention.cute_dsl_mla_decode_fp8_blackwell import (
    cute_dsl_mla_decode_fp8_blackwell as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "cute_dsl_mla_decode_fp8_blackwell requires CUDA"
if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
    pytest.skip("requires Blackwell", allow_module_level=True)

_LATENT, _ROPE, _MAX_BATCH = 512, 64, 8


def _make_args(spec, seed):
    heads, s_q, kv_lens, page = spec["heads"], spec["seq_len_q"], spec["kv_lens"], spec["page_size"]
    batch = len(kv_lens)
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages_per_req = [math.ceil(n / page) for n in kv_lens]
    num_pages = sum(pages_per_req) + 2
    pool = (0.5 * torch.randn((num_pages, page, _LATENT + _ROPE), generator=g, device="cuda")).to(
        torch.float8_e4m3fn
    )
    q = (0.5 * torch.randn((batch, s_q, heads, _LATENT + _ROPE), generator=g, device="cuda")).to(
        torch.float8_e4m3fn
    )
    order = torch.randperm(num_pages, generator=g, device="cuda").to(torch.int32)
    table = torch.zeros((batch, max(pages_per_req) + 1), dtype=torch.int32, device="cuda")
    used = 0
    for r, p in enumerate(pages_per_req):
        table[r, :p] = order[used : used + p]
        used += p
    cache_seqs = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    kv_bounds = stats = None
    if spec["helix"]:
        kv_bounds = torch.tensor(
            [n - (s_q - 1 - t) - (t % 2) for n in kv_lens for t in range(s_q)],
            dtype=torch.int32,
            device="cuda",
        )
        stats = torch.empty((batch * s_q, heads, 2), dtype=torch.float32, device="cuda")
    out = torch.empty((batch, s_q, heads, _LATENT), dtype=torch.bfloat16, device="cuda")
    ws_bytes = CuteDSLNVMlaDecodeBlackwellRunner.get_max_padded_workspace_size(
        heads, s_q, _LATENT, _MAX_BATCH, cutlass.Float32
    )
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device="cuda")
    sm_scale = torch.tensor([1.0 / math.sqrt(128 + _ROPE)], dtype=torch.float32, device="cuda")
    out_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    return (
        q[..., :_LATENT].permute(2, 3, 1, 0),
        q[..., _LATENT:].permute(2, 3, 1, 0),
        pool[..., :_LATENT].permute(1, 2, 0),
        pool[..., _LATENT:].permute(1, 2, 0),
        table.t(),
        cache_seqs,
        out.permute(2, 3, 1, 0),
        ws,
        heads,
        s_q,
        page,
        sm_scale,
        out_scale,
        _MAX_BATCH,
        stats,
        kv_bounds,
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _make_args(cell.spec, zlib.crc32(cell.why.encode()) % 2**31)
    got = op(*args)
    with true_fp32_matmul():
        ref = op.reference(*args)
    assert got.shape == ref.shape and got.dtype == torch.bfloat16
    rel = ((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)).item()
    assert rel < 5e-2, f"rel err {rel:.3e}"
    if args[14] is not None:
        stats = args[14]
        assert torch.isfinite(stats).all()
        log_part = stats[..., 0] + torch.log(stats[..., 1])
        ref_lse = op.reference_softmax_stats(
            args[0],
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
            args[8],
            args[9],
            args[10],
            args[11],
            args[15],
        )
        torch.testing.assert_close(log_part, ref_lse, atol=5e-2, rtol=2e-2)


def test_guards_refuse_small_workspace_and_misaligned_table() -> None:
    args = list(_make_args(op.CELLS[0].spec, 11))
    args[7] = torch.empty((16,), dtype=torch.uint8, device="cuda")
    with pytest.raises(AssertionError, match="workspace too small"):
        with validating(op):
            op(*args)
    args2 = list(_make_args(op.CELLS[0].spec, 12))
    args2[5] = torch.cat([torch.zeros((1,), dtype=torch.int32, device="cuda"), args2[5]])[1:]
    with pytest.raises(AssertionError, match="16-byte aligned"):
        with validating(op):
            op(*args2)
