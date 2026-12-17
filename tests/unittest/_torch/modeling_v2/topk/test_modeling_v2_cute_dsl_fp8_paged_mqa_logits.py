# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cute_dsl_fp8_paged_mqa_logits catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm import deep_gemm
from tensorrt_llm._torch.modeling_v2.catalog.topk.cute_dsl_fp8_paged_mqa_logits import (
    SCHEDULE_BLOCK_KV,
)
from tensorrt_llm._torch.modeling_v2.catalog.topk.cute_dsl_fp8_paged_mqa_logits import (
    cute_dsl_fp8_paged_mqa_logits as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "cute_dsl_fp8_paged_mqa_logits requires a CUDA device"


def _make_inputs(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    b, next_n, heads, d, page, ctx = (
        spec["batch"],
        spec["next_n"],
        spec["heads"],
        spec["head_dim"],
        spec["page"],
        spec["ctx"],
    )
    context_lens = torch.randint(
        max(page, ctx // 2), ctx + 1, (b,), dtype=torch.int32, device="cuda", generator=g
    )
    max_ctx = int(context_lens.max())
    blocks_per_seq = (context_lens + page - 1) // page
    max_blocks = int(blocks_per_seq.max())
    total_pages = int(blocks_per_seq.sum()) + 4
    perm = torch.randperm(total_pages, dtype=torch.int32, device="cuda", generator=g)
    block_table = torch.zeros((b, max_blocks), dtype=torch.int32, device="cuda")
    off = 0
    for i, nb in enumerate(blocks_per_seq.tolist()):
        block_table[i, :nb] = perm[off : off + nb]
        off += nb

    q = (torch.randn((b, next_n, heads, d), generator=g, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    k_codes = (torch.randn((total_pages, page, d), generator=g, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    k_scales = (0.5 + torch.rand((total_pages, page), generator=g, device="cuda")).float()
    kv_fused = torch.empty((total_pages, page * (d + 4)), dtype=torch.uint8, device="cuda")
    kv_fused[:, : page * d] = k_codes.view(torch.uint8).reshape(total_pages, page * d)
    kv_fused[:, page * d :] = k_scales.view(torch.uint8).reshape(total_pages, page * 4)
    kv_fused = kv_fused.view(total_pages, page, 1, d + 4)

    weights = torch.randn((b * next_n, heads), dtype=torch.float32, device="cuda", generator=g)
    sched = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens.view(-1, 1), SCHEDULE_BLOCK_KV, deep_gemm.get_num_sms()
    )
    return q, kv_fused, weights, context_lens, block_table, sched, max_ctx


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _make_inputs(cell.spec, zlib.crc32(cell.why.encode()) % 2**31)
    q, _, _, context_lens, _, _, _ = args
    next_n = q.shape[1]
    out = op(*args)
    ref = op.reference(*args)
    assert out.shape == ref.shape
    for i, n in enumerate(context_lens.tolist()):
        for t in range(next_n):
            row = i * next_n + t
            end = n - next_n + t + 1
            if end > 0:
                torch.testing.assert_close(out[row, :end], ref[row, :end], rtol=1e-2, atol=1e-2)


def test_guards_refuse_wrong_schedule_meta_and_overflow_ctx() -> None:
    args = list(_make_inputs(op.CELLS[0].spec, 13))
    bad_sched = list(args)
    bad_sched[5] = args[5][:-1]
    with pytest.raises(AssertionError, match="schedule_meta"):
        with validating(op):
            op(*bad_sched)
    bad_ctx = list(args)
    bad_ctx[6] = int(args[3].max()) - 1
    with pytest.raises(AssertionError, match="max_context_len"):
        with validating(op):
            op(*bad_ctx)
