# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for SM103 fast_attention_helpers OpWrappers and dispatch policy."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fast_attention_helpers import (  # noqa: E501
    ctx_idx_offset,
    decode_topk_varlen,
    should_bypass_ctx_workspace,
    strided_indexer_k_cache_update,
    warmup_decode_topk_varlen,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires GB300/SM103",
)


@pytest.mark.parametrize(
    "cell",
    ctx_idx_offset.CELLS,
    ids=[c.why[:44] for c in ctx_idx_offset.CELLS],
)
def test_ctx_idx_offset_cells(cell, certifying) -> None:  # noqa: F811
    certifying(ctx_idx_offset)
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    m, k, n_ctx = cell.spec["m"], cell.spec["k"], cell.spec["n_ctx"]
    idx = torch.randint(-1, 4096, (m, k), device="cuda", dtype=torch.int32, generator=g)
    req_idx = torch.randint(0, n_ctx, (m,), device="cuda", dtype=torch.int32, generator=g)
    ws_off = torch.arange(n_ctx, device="cuda", dtype=torch.int32) * 4096
    out = ctx_idx_offset(idx, req_idx, ws_off, n_ctx)
    ref = ctx_idx_offset.reference(idx, req_idx, ws_off, n_ctx)
    assert torch.equal(out, ref)


@pytest.mark.parametrize(
    "cell",
    strided_indexer_k_cache_update.CELLS,
    ids=[c.why[:44] for c in strided_indexer_k_cache_update.CELLS],
)
def test_strided_indexer_k_cache_update_cells(cell, certifying) -> None:  # noqa: F811
    certifying(strided_indexer_k_cache_update)
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    tokens, kw_cols = cell.spec["tokens"], cell.spec["kw_cols"]
    strided_cache, is_neox = cell.spec["strided_cache"], cell.spec["is_neox"]
    kw = (torch.randn(tokens, kw_cols, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    norm_w = torch.randn(128, device="cuda", dtype=torch.float32, generator=g) * 0.1 + 1.0
    norm_b = torch.randn(128, device="cuda", dtype=torch.float32, generator=g) * 0.1
    pos = torch.randint(0, 64, (tokens,), device="cuda", dtype=torch.int32, generator=g)
    rope = torch.randn(64, 64, device="cuda", dtype=torch.float32, generator=g)
    blocks, tpb = 8, 32
    slot_fp8 = torch.tensor(
        [(i // tpb) * tpb * 132 + (i % tpb) * 128 for i in range(tokens)],
        device="cuda",
        dtype=torch.int64,
    )
    slot_sc = torch.tensor(
        [(i // tpb) * tpb * 132 + tpb * 128 + (i % tpb) * 4 for i in range(tokens)],
        device="cuda",
        dtype=torch.int64,
    )
    if strided_cache:
        full_out = torch.zeros((blocks, 2, tpb, 132), device="cuda", dtype=torch.uint8)
        full_ref = full_out.clone()
        k_out = full_out[:, 0].view(blocks, 1, tpb, 132)
        k_ref_in = full_ref[:, 0].view(blocks, 1, tpb, 132)
    else:
        k_out = torch.zeros((blocks, tpb, 132), device="cuda", dtype=torch.uint8)
        k_ref_in = k_out.clone()
    strided_indexer_k_cache_update(
        kw, norm_w, norm_b, pos, rope, k_out, slot_fp8, slot_sc, tokens, is_neox=is_neox
    )
    k_ref = strided_indexer_k_cache_update.reference(
        kw, norm_w, norm_b, pos, rope, k_ref_in, slot_fp8, slot_sc, tokens, is_neox=is_neox
    )
    assert torch.equal(k_out.contiguous().view_as(k_ref), k_ref)


@pytest.mark.parametrize(
    "cell",
    decode_topk_varlen.CELLS,
    ids=[c.why[:44] for c in decode_topk_varlen.CELLS],
)
def test_decode_topk_varlen_cells(cell, certifying) -> None:  # noqa: F811
    certifying(decode_topk_varlen)
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    batch, next_n, width = cell.spec["batch"], cell.spec["next_n"], cell.spec["col_width"]
    rows = batch * next_n
    logits = torch.randn(rows, width, device="cuda", dtype=torch.float32, generator=g)
    kv_lens = torch.randint(
        3072, width + 1, (batch,), device="cuda", dtype=torch.int32, generator=g
    )
    out = torch.empty((rows, 2048), device="cuda", dtype=torch.int32)
    ref = torch.empty_like(out)
    warmup_decode_topk_varlen(
        2048, width, max_batch_size=batch, max_num_tokens=rows, batch_sizes=(batch,)
    )
    decode_topk_varlen(logits, kv_lens, out, next_n, width)
    decode_topk_varlen.reference(logits, kv_lens, ref, next_n, width)
    for r in range(rows):
        assert set(out[r].tolist()) == set(ref[r].tolist())


def test_should_bypass_ctx_workspace_boundaries() -> None:
    assert should_bypass_ctx_workspace(512, 524_288, is_tp4=True) is True
    assert should_bypass_ctx_workspace(1024, 524_288, is_tp4=True) is False
    assert should_bypass_ctx_workspace(256, 65_536, is_tp4=True, has_kept_ws=True) is True
    assert should_bypass_ctx_workspace(512, 65_536, is_tp4=True, has_kept_ws=True) is False
