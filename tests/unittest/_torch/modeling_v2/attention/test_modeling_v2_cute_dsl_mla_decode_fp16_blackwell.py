# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cute_dsl_mla_decode_fp16_blackwell catalog entry."""

from __future__ import annotations

import math
import zlib

import cutlass
import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401
from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLNVMlaDecodeBlackwellRunner
from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.attention.cute_dsl_mla_decode_fp16_blackwell import (
    cute_dsl_mla_decode_fp16_blackwell as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "cute_dsl_mla_decode_fp16_blackwell requires CUDA"
if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
    pytest.skip("requires Blackwell", allow_module_level=True)

_LATENT, _ROPE, _MAX_BATCH = 512, 64, 8


def _make_args(spec, seed):
    heads, s_q, kv_lens, page, dtype = (
        spec["heads"],
        spec["seq_len_q"],
        spec["kv_lens"],
        spec["page_size"],
        spec["dtype"],
    )
    batch = len(kv_lens)
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages_per_req = [math.ceil(n / page) for n in kv_lens]
    num_pages = sum(pages_per_req) + 2
    pool = (0.3 * torch.randn((num_pages, page, _LATENT + _ROPE), generator=g, device="cuda")).to(
        dtype
    )
    q = (0.3 * torch.randn((batch, s_q, heads, _LATENT + _ROPE), generator=g, device="cuda")).to(
        dtype
    )
    order = torch.randperm(num_pages, generator=g, device="cuda").to(torch.int32)
    table = torch.zeros((batch, max(pages_per_req) + 1), dtype=torch.int32, device="cuda")
    used = 0
    for r, p in enumerate(pages_per_req):
        table[r, :p] = order[used : used + p]
        used += p
    cache_seqs = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    out = torch.empty((batch, s_q, heads, _LATENT), dtype=dtype, device="cuda")
    ws_bytes = CuteDSLNVMlaDecodeBlackwellRunner.get_max_padded_workspace_size(
        heads, s_q, _LATENT, _MAX_BATCH, cutlass.Float32
    )
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device="cuda")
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
        1.0 / math.sqrt(128 + _ROPE),
        1.0,
        _MAX_BATCH,
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _make_args(cell.spec, zlib.crc32(cell.why.encode()) % 2**31)
    got = op(*args)
    with true_fp32_matmul():
        ref = op.reference(*args)
    dtype = cell.spec["dtype"]
    assert got.shape == ref.shape and got.dtype == dtype
    # Permute back to [B, S_q, H, D] for row-wise ULP scoring.
    assert_within_ulp(
        got.permute(3, 2, 0, 1).contiguous(),
        ref.permute(3, 2, 0, 1).contiguous(),
        element_ulp=4.0,
        rms_ulp=2.0,
        ulp=ULP[dtype],
    )
    if cell.spec["seq_len_q"] > 1:
        # Exercise explicit kv_bounds + softmax_stats oracle on the existing MTP geometry.
        b, s_q, heads, page = (
            len(cell.spec["kv_lens"]),
            cell.spec["seq_len_q"],
            cell.spec["heads"],
            cell.spec["page_size"],
        )
        bounds = torch.tensor(
            [max(1, n - s_q + t) for n in cell.spec["kv_lens"] for t in range(s_q)],
            dtype=torch.int32,
            device="cuda",
        )
        stats = torch.empty((b * s_q, heads, 2), dtype=torch.float32, device="cuda")
        got_b = op(*args, softmax_stats=stats, kv_bounds=bounds)
        with true_fp32_matmul():
            ref_b = op.reference(*args, kv_bounds=bounds)
        assert_within_ulp(
            got_b.permute(3, 2, 0, 1).contiguous(),
            ref_b.permute(3, 2, 0, 1).contiguous(),
            element_ulp=4.0,
            rms_ulp=2.0,
            ulp=ULP[dtype],
        )
        ref_lse = op.reference_softmax_stats(
            args[0],
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
            heads,
            s_q,
            page,
            args[11],
            kv_bounds=bounds,
        )
        torch.testing.assert_close(
            stats[..., 0] + torch.log(stats[..., 1]), ref_lse, atol=2e-2, rtol=1e-2
        )


def test_guards_refuse_small_workspace_and_dtype_mismatch() -> None:
    args = list(_make_args(op.CELLS[0].spec, 11))
    args[7] = torch.empty((16,), dtype=torch.uint8, device="cuda")
    with pytest.raises(AssertionError, match="workspace too small"):
        with validating(op):
            op(*args)
    args2 = list(_make_args(op.CELLS[0].spec, 12))
    args2[6] = args2[6].float()
    with pytest.raises(AssertionError):
        with validating(op):
            op(*args2)
