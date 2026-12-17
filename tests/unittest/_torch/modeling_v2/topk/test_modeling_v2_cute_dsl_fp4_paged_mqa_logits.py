# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cute_dsl_fp4_paged_mqa_logits catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm import deep_gemm
from tensorrt_llm._torch.attention.backends.sparse.dsa.vanilla_backend import DSAVanillaIndexer
from tensorrt_llm._torch.modeling_v2.catalog.topk.cute_dsl_fp4_paged_mqa_logits import (
    cute_dsl_fp4_paged_mqa_logits as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "cute_dsl_fp4_paged_mqa_logits requires a CUDA device"


def _make_inputs(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    b, next_n, heads, page, ctx = (
        spec["batch"],
        spec["next_n"],
        spec["heads"],
        spec["page"],
        spec["ctx"],
    )
    remove_online = bool(spec.get("remove_online_sf_transpose", False))
    out_dtype = spec["output_dtype"]
    d = 128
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

    q_bf16 = torch.randn((b, next_n, heads, d), dtype=torch.bfloat16, device="cuda", generator=g)
    q_packed, sf_q_packed = DSAVanillaIndexer.quantize_fp4(
        q_bf16.view(-1, d), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
    )
    q_fp4 = q_packed.view(torch.uint8).view(b, next_n, heads, d // 2)
    sf_q = sf_q_packed.view(torch.int32).view(b, next_n, heads)

    k_bf16 = torch.randn(
        (total_pages, page, 1, d), dtype=torch.bfloat16, device="cuda", generator=g
    )
    k_packed, k_sf_packed = DSAVanillaIndexer.quantize_fp4(
        k_bf16.view(-1, d), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
    )
    kv_fused = torch.empty((total_pages, page * (d // 2 + 4)), dtype=torch.uint8, device="cuda")
    kv_fused[:, : page * d // 2] = k_packed.view(torch.uint8).view(total_pages, page * d // 2)
    k_sf_blk = k_sf_packed.view(torch.int32).view(total_pages, page)
    if remove_online and page == 128:
        k_sf_blk = (
            k_sf_blk.reshape(total_pages, 4, 32)
            .transpose(-1, -2)
            .contiguous()
            .reshape(total_pages, 128)
        )
    kv_fused[:, page * d // 2 :] = k_sf_blk.view(torch.uint8)
    kv_fused = kv_fused.view(total_pages, page, 1, d // 2 + 4)

    weights = torch.randn((b * next_n, heads), dtype=torch.float32, device="cuda", generator=g)
    sched = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens.view(-1, 1), 64, deep_gemm.get_num_sms()
    )
    return (
        q_fp4,
        sf_q,
        kv_fused,
        weights,
        context_lens,
        block_table,
        sched,
        max_ctx,
        1,
        torch.float32,
        out_dtype,
        remove_online,
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _make_inputs(cell.spec, zlib.crc32(cell.why.encode()) % 2**31)
    q, _, _, _, context_lens, _, _, _, _, _, out_dtype, _ = args
    next_n = q.shape[1]
    out = op(*args)
    ref = op.reference(*args)
    assert out.dtype == out_dtype and out.shape == ref.shape
    tol = (5e-5, 1e-5) if out_dtype == torch.float32 else (2e-2, 2e-2)
    for i, n in enumerate(context_lens.tolist()):
        for t in range(next_n):
            row = i * next_n + t
            end = n - next_n + t + 1
            if end > 0:
                torch.testing.assert_close(out[row, :end], ref[row, :end], atol=tol[0], rtol=tol[1])


def test_guards_refuse_bad_subtiles_and_schedule_meta() -> None:
    args = list(_make_inputs(op.CELLS[0].spec, 19))
    bad_sub = list(args)
    bad_sub[8] = 3
    with pytest.raises(AssertionError, match="num_epi_subtiles"):
        with validating(op):
            op(*bad_sub)
    bad_sched = list(args)
    bad_sched[6] = args[6][:-1]
    with pytest.raises(AssertionError, match="schedule_meta"):
        with validating(op):
            op(*bad_sched)
