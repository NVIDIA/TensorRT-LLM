# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference tests for SM107 vectorized NVFP4 index scoring epilogue and context union pack."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_nvfp4 import (
    index_key_store_nvfp4,
    index_scores_nvfp4,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_union import (
    index_union,
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not IS_CUTLASS_DSL_AVAILABLE,
    reason="CUDA and CUTLASS DSL required",
)
@pytest.mark.parametrize("rows,seq_len,block_m", [(8, 512, 8), (64, 2048, 32)])
def test_nvfp4_index_scores_vectorized_epilogue_matches_reference(
    rows: int, seq_len: int, block_m: int
) -> None:
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("SM100/SM103/SM107 required")
    torch.manual_seed(7)
    dev = torch.device("cuda")
    tpb, d = 32, 128
    bpt = d // 2 + d // 16
    pages = (seq_len + tpb - 1) // tpb
    cache = torch.zeros((pages + 4, tpb, 1, bpt), dtype=torch.uint8, device=dev)
    k_offsets = torch.arange(pages, dtype=torch.int32, device=dev).unsqueeze(0)
    keys = torch.randn((seq_len, d), dtype=torch.bfloat16, device=dev)
    req_zero = torch.zeros((seq_len,), dtype=torch.int32, device=dev)
    pos_seq = torch.arange(seq_len, dtype=torch.int32, device=dev)
    index_key_store_nvfp4(keys, cache, k_offsets, 1, req_zero, pos_seq)

    q = torch.randn((rows, d), dtype=torch.bfloat16, device=dev)
    row_req = torch.zeros((rows,), dtype=torch.int32, device=dev)
    row_len = torch.linspace(seq_len // 2, seq_len, rows, device=dev).to(torch.int32)
    tile_row0 = torch.arange(0, rows, block_m, dtype=torch.int32, device=dev)
    tile_rows = torch.minimum(
        torch.full_like(tile_row0, block_m),
        torch.tensor(rows, dtype=torch.int32, device=dev) - tile_row0,
    )
    is_decode = block_m <= 16
    logits = torch.full((rows, seq_len), float("-inf"), dtype=torch.float16, device=dev)
    logits_ref = torch.full((rows, seq_len), float("-inf"), dtype=torch.float16, device=dev)
    index_scores_nvfp4.is_valid(
        q,
        cache,
        k_offsets,
        1,
        row_req,
        row_len,
        tile_row0,
        tile_rows,
        logits,
        2,
        block_m,
        is_decode=is_decode,
    )
    index_scores_nvfp4(
        q,
        cache,
        k_offsets,
        1,
        row_req,
        row_len,
        tile_row0,
        tile_rows,
        logits,
        2,
        block_m,
        is_decode=is_decode,
    )
    ref = index_scores_nvfp4.reference(
        q,
        cache,
        k_offsets,
        1,
        row_req,
        row_len,
        tile_row0,
        tile_rows,
        logits_ref,
        2,
        block_m,
        is_decode=is_decode,
    )
    finite = torch.isfinite(ref)
    assert torch.equal(torch.isfinite(logits), finite)
    torch.testing.assert_close(logits[finite], ref[finite], rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not IS_CUTLASS_DSL_AVAILABLE,
    reason="CUDA and CUTLASS DSL required",
)
def test_fused_context_union_pack_matches_index_union() -> None:
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("SM100/SM103/SM107 required")
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.attention.fused_context_union_pack import (
        fused_context_union_pack,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.attention.sparse_context_attention import (
        _pack_kernel,
    )

    torch.manual_seed(11)
    dev = torch.device("cuda")
    rows, topk, max_pos = 16, 2048, 4096
    selected = torch.stack(
        [torch.randperm(max_pos, device=dev, dtype=torch.int32)[:topk] for _ in range(rows)]
    )
    lengths = torch.full((rows,), max_pos, dtype=torch.int32, device=dev)
    item_row0 = torch.tensor([0, 8], dtype=torch.int32, device=dev)
    item_rows = torch.tensor([8, 8], dtype=torch.int32, device=dev)
    item_kv_base = torch.tensor([0, 4096], dtype=torch.int32, device=dev)
    max_words = (max_pos + 31) // 32
    u_ref = torch.empty((2, 8 * topk), dtype=torch.int32, device=dev)
    c_ref = torch.empty((2,), dtype=torch.int32, device=dev)
    b_ref = torch.empty((rows, max_words), dtype=torch.int32, device=dev)
    scr = torch.empty((2, 2 * max_words), dtype=torch.int32, device=dev)
    index_union(selected, lengths, item_row0, item_rows, b_ref, scr, u_ref, c_ref, pad=False)

    tiles_cap = (max_pos + 127) // 128
    k_ref = torch.empty((2, tiles_cap * 128), dtype=torch.int32, device=dev)
    v_ref = torch.empty_like(k_ref)
    m_ref = torch.empty((2, tiles_cap * 8 * 4), dtype=torch.int32, device=dev)
    t_ref = torch.empty((2,), dtype=torch.int32, device=dev)
    _pack_kernel[(2, 4)](
        item_row0,
        item_rows,
        item_kv_base,
        u_ref,
        u_ref.stride(0),
        c_ref,
        b_ref,
        b_ref.stride(0),
        k_ref,
        v_ref,
        k_ref.stride(0),
        m_ref,
        m_ref.stride(0),
        t_ref,
        1,
        8192,
        ROWS=8,
        BLOCK=128,
        num_warps=4,
    )

    k_got = torch.empty_like(k_ref)
    v_got = torch.empty_like(k_ref)
    m_got = torch.empty_like(m_ref)
    t_got = torch.empty_like(t_ref)
    fused_context_union_pack(
        selected,
        lengths,
        item_row0,
        item_rows,
        item_kv_base,
        k_got,
        v_got,
        m_got,
        t_got,
        1,
        8192,
        8,
        max_width=max_pos,
    )
    assert torch.equal(t_got, t_ref)
    for i in range(2):
        nt = int(t_ref[i].item())
        assert torch.equal(k_got[i, : nt * 128], k_ref[i, : nt * 128])
        assert torch.equal(v_got[i, : nt * 128], v_ref[i, : nt * 128])
        assert torch.equal(m_got[i, : nt * 8 * 4], m_ref[i, : nt * 8 * 4])


@pytest.mark.cpu_only
def test_rubin_index_split_predictor_policies() -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_nvfp4 import (
        compute_effective_splits,
        compute_target_ctas,
    )

    assert compute_target_ctas(128, 16, 64, sm_count=212) == 3392
    assert compute_effective_splits(128, 16, 0, 64, sm_count=212) == 0
    assert compute_effective_splits(128, 16, 64, 64, is_decode=True, sm_count=212) == 53
    assert compute_effective_splits(128, 16, 65, 8, target_ctas_override=512) == 8
    assert compute_effective_splits(128, 16, 64, 64, is_decode=True) == 8
