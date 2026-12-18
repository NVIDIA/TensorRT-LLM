# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.qsa import (
    QSASparseMetadataParams,
    QSASparseParams,
)
from tensorrt_llm._torch.attention.backends.sparse.qsa.indexer import (
    QSAIndexer,
    QSASpeculativeRecord,
    _position_coordinates,
    average_pool_qsa_keys,
)
from tensorrt_llm._torch.attention.backends.sparse.qsa.kernels import (
    QSA_GENERATION_MAPPING_MAX_SEQS,
    _expand_launch,
    _expand_qsa_block_indices_kernel,
    _qsa_decode_token_mapping_kernel,
    _qsa_generation_token_mapping_kernel,
    _qsa_index_scores_query_tile,
    _qsa_merge_splitk_kernel,
    _qsa_paged_index_scores_kernel,
    _qsa_paged_index_scores_qtile_kernel,
    _qsa_paged_kv_store_kernel,
    _qsa_paged_sparse_gqa_splitk_kernel,
    _qsa_unscale_block_table_kernel,
    triton_qsa_decode_pre_indexer,
    triton_qsa_decode_token_mapping,
    triton_qsa_generation_token_mapping,
    triton_qsa_mtp_reuse_topk,
    triton_qsa_paged_index_scores,
    triton_qsa_paged_kv_store,
    triton_qsa_paged_sparse_gqa,
    triton_qsa_prefill_compress,
    triton_qsa_unscale_block_table,
)
from tensorrt_llm._torch.attention.backends.sparse.qsa.metadata import QSAAttentionMetadata
from tensorrt_llm._torch.attention.backends.sparse.qsa.module import (
    _capture_mtp_shared_topk,
    _store_paged_kv_reference,
    expand_qsa_block_indices,
    qsa_sparse_gqa,
    qsa_sparse_gqa_reference,
    select_qsa_paged_tokens,
    select_qsa_tokens,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import (
    QSA_SIDE_PLANES,
    Qwen4ExpHybridCacheManager,
)
from tensorrt_llm._torch.speculative.interface import (
    prepare_attn_metadata_for_draft_replay,
    restore_attn_metadata_after_draft_replay,
)
from tensorrt_llm.llmapi.llm_args import Eagle3DecodingConfig, MTPDecodingConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import PageIndexMode


def _params(
    token_topk: int = 8,
    seq_len_threshold: int | None = None,
    index_head_dim: int = 4,
) -> QSASparseParams:
    return QSASparseParams(
        index_n_heads=4,
        index_kv_heads=1,
        index_head_dim=index_head_dim,
        token_topk=token_topk,
        compress_ratio=4,
        seq_len_threshold=seq_len_threshold,
    )


def test_qsa_sparse_params_validate_geometry() -> None:
    assert _params().block_topk == 2
    assert _params().expanded_topk == 11
    assert _params().dense_seq_len_threshold == 8
    assert _params(seq_len_threshold=32).dense_seq_len_threshold == 32
    with pytest.raises(ValueError, match="one index KV head"):
        QSASparseParams(
            index_n_heads=4,
            index_kv_heads=2,
            index_head_dim=4,
            token_topk=8,
            compress_ratio=4,
        )
    with pytest.raises(ValueError, match="seq_len_threshold must be positive"):
        _params(seq_len_threshold=0)

    metadata_params = QSASparseMetadataParams(token_topk=8, compress_ratio=4)
    assert metadata_params.block_topk == 2
    with pytest.raises(ValueError, match="divisible"):
        QSASparseMetadataParams(token_topk=7, compress_ratio=4)


def test_average_pool_qsa_keys_uses_group_axis() -> None:
    keys = torch.arange(2 * 4 * 1 * 3, dtype=torch.bfloat16).reshape(2, 4, 1, 3)
    actual = average_pool_qsa_keys(keys)
    expected = keys.float().mean(dim=1).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected)


def test_expand_qsa_blocks_appends_incomplete_tail() -> None:
    blocks = torch.tensor([[1, 0], [0, -1]], dtype=torch.int32)
    actual = expand_qsa_block_indices(
        blocks,
        torch.tensor([9, 5]),
        torch.tensor([10, 6]),
        compress_ratio=4,
        token_topk=8,
    )
    assert actual.tolist() == [
        [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, -1],
        [0, 1, 2, 3, 4, 5, -1, -1, -1, -1, -1],
    ]


@pytest.mark.parametrize(
    "rows, final_topk, expected",
    [(1, 2051, (256, 4)), (127, 2051, (256, 4)), (128, 2051, (4096, 8)), (1, 11, (16, 4))],
)
def test_expand_launch_splits_columns_only_for_narrow_batches(
    rows: int, final_topk: int, expected: tuple[int, int]
) -> None:
    assert _expand_launch(rows, final_topk) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_expand_qsa_blocks_rejects_non_unit_inner_stride() -> None:
    """Only stride(0) reaches the kernel, so the other axes must be dense."""
    from tensorrt_llm._torch.attention.backends.sparse.qsa.kernels import (
        triton_expand_qsa_block_indices,
    )

    compress_ratio, token_topk = 4, 8
    block_topk = token_topk // compress_ratio
    rows = 2
    # A column-strided view: shape is right, inner stride is not.
    strided = torch.zeros((rows, block_topk * 2), dtype=torch.int32, device="cuda")[:, ::2]
    query_positions = torch.zeros(rows, dtype=torch.int32, device="cuda")
    sequence_lengths = torch.ones(rows, dtype=torch.int32, device="cuda")
    arguments = dict(compress_ratio=compress_ratio, token_topk=token_topk)

    with pytest.raises(ValueError, match="contiguous along their last dimension"):
        triton_expand_qsa_block_indices(strided, query_positions, sequence_lengths, **arguments)

    dense = strided.contiguous()
    with pytest.raises(ValueError, match="metadata must be contiguous"):
        triton_expand_qsa_block_indices(
            dense,
            torch.zeros(rows * 2, dtype=torch.int32, device="cuda")[::2],
            sequence_lengths,
            **arguments,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_expand_qsa_blocks_column_split_matches_whole_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(42)
    compress_ratio = 4
    token_topk = 2048
    block_topk = token_topk // compress_ratio
    # Full width with no tail, full width with a tail, and a row whose visible
    # prefix is too short to fill the selection.
    query_positions = torch.tensor([9215, 8190, 1234], dtype=torch.int32)
    block_indices = torch.full((3, block_topk), -1, dtype=torch.int32)
    for row, position in enumerate(query_positions.tolist()):
        visible_blocks = (position + 1) // compress_ratio
        width = min(block_topk, visible_blocks)
        block_indices[row, :width] = torch.randperm(visible_blocks, dtype=torch.int32)[:width]
    sequence_lengths = query_positions + 1

    arguments = dict(compress_ratio=compress_ratio, token_topk=token_topk)
    split = expand_qsa_block_indices(
        block_indices.cuda(),
        query_positions.cuda(),
        sequence_lengths.cuda(),
        **arguments,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.sparse.qsa.kernels._EXPAND_ROWS_FILLING_DEVICE",
        0,
    )
    whole_row = expand_qsa_block_indices(
        block_indices.cuda(),
        query_positions.cuda(),
        sequence_lengths.cuda(),
        **arguments,
    )
    reference = expand_qsa_block_indices(
        block_indices,
        query_positions,
        sequence_lengths,
        **arguments,
    )

    # Selected tokens must be bit-identical, not merely close: they index the
    # KV cache.
    assert torch.equal(split, whole_row)
    assert torch.equal(split.cpu(), reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_mtp_reuse_topk_appends_groups_completed_since_capture() -> None:
    """The reused row keeps the captured prefix and adds only newer groups."""
    block_topk = 8
    # request 0: 3 of 8 slots used at capture, so the 2 new groups fit after them.
    # request 1: all 8 slots used, so the 2 new groups displace the row's tail.
    shared = torch.tensor(
        [[5, 2, 9, -1, -1, -1, -1, -1], [7, 1, 4, 6, 3, 0, 8, 2]],
        device="cuda",
        dtype=torch.int32,
    )
    shared_visible = torch.tensor([10, 20], device="cuda", dtype=torch.int32)
    request_indices = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    visible_blocks = torch.tensor([12, 22], device="cuda", dtype=torch.int32)
    out = torch.full((2, block_topk), -99, device="cuda", dtype=torch.int32)

    triton_qsa_mtp_reuse_topk(
        shared_indices=shared,
        shared_visible_blocks=shared_visible,
        request_indices=request_indices,
        visible_blocks=visible_blocks,
        output=out,
    )

    assert out[0].tolist() == [5, 2, 9, 10, 11, -1, -1, -1]
    assert out[1].tolist() == [7, 1, 4, 6, 3, 0, 20, 21]
    for row in out:
        valid = [v for v in row.tolist() if v >= 0]
        assert len(valid) == len(set(valid)), "a reused row must not repeat a group"
        # Valid IDs stay a contiguous prefix, which the expansion kernel requires.
        assert row.tolist()[: len(valid)] == valid


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_mtp_reuse_topk_displace_oldest_shifts_a_full_row() -> None:
    """With `displace_oldest` a full row gives up its first ids and the rest move to the
    front, so an ascending row stays ascending and keeps its newest groups."""
    shared = torch.tensor(
        [[1, 2, 4, 6, 7, 9, 11, 12], [1, 2, 4, 6, 7, 9, -1, -1], [3, 5, 6, 8, 9, 10, 11, -1]],
        device="cuda",
        dtype=torch.int32,
    )
    out = torch.full((3, 8), -99, device="cuda", dtype=torch.int32)

    triton_qsa_mtp_reuse_topk(
        shared_indices=shared,
        shared_visible_blocks=torch.tensor([13, 10, 12], device="cuda", dtype=torch.int32),
        request_indices=torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32),
        visible_blocks=torch.tensor([15, 11, 14], device="cuda", dtype=torch.int32),
        output=out,
        displace_oldest=True,
    )

    assert out.tolist() == [
        [4, 6, 7, 9, 11, 12, 13, 14],  # full, 2 new: the 2 oldest go
        [1, 2, 4, 6, 7, 9, 10, -1],  # room: appended
        [5, 6, 8, 9, 10, 11, 12, 13],  # 7 ids, 2 new: the oldest goes
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_mtp_reuse_topk_is_verbatim_without_new_groups() -> None:
    """A draft step that completes no group reuses the captured row unchanged."""
    shared = torch.tensor([[5, 2, 9, -1]], device="cuda", dtype=torch.int32)
    out = torch.full((3, 4), -99, device="cuda", dtype=torch.int32)
    triton_qsa_mtp_reuse_topk(
        shared_indices=shared,
        shared_visible_blocks=torch.tensor([10], device="cuda", dtype=torch.int32),
        request_indices=torch.zeros(3, device="cuda", dtype=torch.int32),
        visible_blocks=torch.tensor([10, 10, 10], device="cuda", dtype=torch.int32),
        output=out,
    )
    assert out.tolist() == [[5, 2, 9, -1]] * 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_mtp_capture_uses_each_request_own_rows() -> None:
    """Requests of unequal length each capture their own last accepted row."""
    # Two single-row requests ahead of a four-row speculative one. The six rows
    # divide evenly by three requests, so a single stride would read rows 0, 2
    # and 5 and hand request 1 a row belonging to request 2.
    seq_lens = torch.tensor([1, 1, 4], device="cuda", dtype=torch.int32)
    indices = torch.arange(6, device="cuda", dtype=torch.int32).unsqueeze(1).repeat(1, 2)
    visible_blocks = torch.arange(100, 106, device="cuda", dtype=torch.int32)
    metadata = SimpleNamespace(
        num_seqs=3,
        seq_lens_cuda=seq_lens,
        qsa_mtp_num_accepted=torch.tensor([1, 1, 3], device="cuda", dtype=torch.int32),
        qsa_shared_topk_indices=torch.full((1, 3, 2), -99, device="cuda", dtype=torch.int32),
        qsa_shared_topk_visible_blocks=torch.full((1, 3), -99, device="cuda", dtype=torch.int32),
        qsa_shared_topk_captured_slots=set(),
    )

    _capture_mtp_shared_topk(metadata, 0, indices, visible_blocks)

    # Request 2 starts at row 2 and accepted three tokens, so it keeps row 4.
    assert metadata.qsa_shared_topk_indices[0, :, 0].tolist() == [0, 1, 4]
    assert metadata.qsa_shared_topk_visible_blocks[0].tolist() == [100, 101, 104]
    assert metadata.qsa_shared_topk_captured_slots == {0}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_mtp_capture_keeps_each_layer_in_its_own_slot() -> None:
    """Two sparse layers that rank the same requests differently both survive."""
    metadata = SimpleNamespace(
        num_seqs=2,
        seq_lens_cuda=torch.ones(2, device="cuda", dtype=torch.int32),
        qsa_mtp_num_accepted=None,
        qsa_shared_topk_indices=torch.full((2, 2, 2), -99, device="cuda", dtype=torch.int32),
        qsa_shared_topk_visible_blocks=torch.full((2, 2), -99, device="cuda", dtype=torch.int32),
        qsa_shared_topk_captured_slots=set(),
    )

    for slot, base in enumerate((10, 20)):
        indices = torch.tensor(
            [[base, base + 1], [base + 2, base + 3]], device="cuda", dtype=torch.int32
        )
        visible_blocks = torch.tensor([base, base], device="cuda", dtype=torch.int32)
        _capture_mtp_shared_topk(metadata, slot, indices, visible_blocks)

    assert metadata.qsa_shared_topk_indices.tolist() == [
        [[10, 11], [12, 13]],
        [[20, 21], [22, 23]],
    ]
    assert metadata.qsa_shared_topk_visible_blocks.tolist() == [[10, 10], [20, 20]]
    assert metadata.qsa_shared_topk_captured_slots == {0, 1}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_mtp_reuse_waits_for_the_calling_layer_to_capture() -> None:
    """A layer whose own slot is unset must score, not read the empty slot.

    The draft loop's first step can be a context pass, which captures nothing.
    The next step then captures layer by layer, so a layer can reach the reuse
    branch while its own slot still holds nothing.
    """
    params = _params(index_head_dim=16)
    tokens_per_block = 8
    index_cache = torch.zeros(
        2, tokens_per_block, 1, params.index_head_dim, dtype=torch.bfloat16, device="cuda"
    )
    block_table = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    for compressed_idx in range(4):
        logical = compressed_idx * params.compress_ratio + params.compress_ratio - 1
        page_column, within = divmod(logical, tokens_per_block)
        index_cache[int(block_table[0, page_column]), within, 0] = compressed_idx + 1

    q = torch.ones(
        1, params.index_n_heads, params.index_head_dim, dtype=torch.bfloat16, device="cuda"
    )
    query_positions = torch.tensor([5], device="cuda")
    sequence_lengths = torch.tensor([16], device="cuda")
    request_indices = torch.tensor([0], dtype=torch.int32, device="cuda")

    # Slot 0 captured this step. Slot 1 holds a sentinel standing in for the
    # contents of a slot no layer has written yet.
    shared = torch.zeros((2, 1, params.block_topk), dtype=torch.int32, device="cuda")
    shared[1].fill_(999)
    metadata = SimpleNamespace(
        qsa_block_table=block_table,
        kv_cache_manager=SimpleNamespace(tokens_per_block=tokens_per_block),
        qsa_indexer_skip_topk=True,
        qsa_shared_topk_captured_slots={0},
        qsa_shared_topk_indices=shared,
        qsa_shared_topk_visible_blocks=torch.full((2, 1), 1, dtype=torch.int32, device="cuda"),
        qsa_mtp_num_accepted=None,
        num_seqs=1,
        seq_lens_cuda=torch.tensor([1], dtype=torch.int32, device="cuda"),
    )

    selected = select_qsa_paged_tokens(
        q,
        index_cache,
        query_positions,
        sequence_lengths,
        request_indices,
        metadata,
        params,
        top_k_output=torch.empty((1, params.block_topk), dtype=torch.int32, device="cuda"),
        mtp_share_slot=1,
    )

    chosen = [token for token in selected[0].tolist() if token >= 0]
    assert chosen, "the visible block must still be selected"
    assert max(chosen) <= int(query_positions[0]), "the selection must stay causal"
    # Scoring ran for this layer, so its slot now carries a real selection
    # rather than what a premature reuse would have read back.
    assert metadata.qsa_shared_topk_captured_slots == {0, 1}
    assert 999 not in metadata.qsa_shared_topk_indices[1].tolist()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_prefill_compress_matches_gemma_norm_with_identity_rope() -> None:
    torch.manual_seed(42)
    tokens_per_block = 8
    num_tokens = 16
    head_dim = 16
    compress_ratio = 4
    eps = 1e-6
    index_cache = torch.randn(
        2,
        tokens_per_block,
        1,
        head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    original = index_cache.clone()
    position_cache = torch.zeros(
        2,
        tokens_per_block,
        3,
        device="cuda",
        dtype=torch.int32,
    )
    positions = torch.arange(num_tokens, device="cuda", dtype=torch.int32)
    position_cache.view(num_tokens, 3).copy_(positions[:, None].expand(-1, 3))
    block_table = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32)
    logical_positions = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
    request_indices = torch.zeros(num_tokens, device="cuda", dtype=torch.int32)
    norm_weight = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
    rotary_pairs = head_dim // 4
    cos_sin = torch.cat(
        (
            torch.ones(num_tokens, rotary_pairs, device="cuda", dtype=torch.bfloat16),
            torch.zeros(num_tokens, rotary_pairs, device="cuda", dtype=torch.bfloat16),
        ),
        dim=1,
    )

    triton_qsa_prefill_compress(
        logical_positions=logical_positions,
        request_indices=request_indices,
        block_table=block_table,
        index_cache=index_cache,
        position_cache=position_cache,
        k_norm_weight=norm_weight,
        cos_sin=cos_sin,
        eps=eps,
        tokens_per_block=tokens_per_block,
        compress_ratio=compress_ratio,
        mrope_section=None,
    )

    actual = index_cache.view(num_tokens, head_dim)
    expected = original.view(num_tokens, head_dim).clone()
    for anchor in range(compress_ratio - 1, num_tokens, compress_ratio):
        pooled = (
            original.view(num_tokens, head_dim)[anchor - compress_ratio + 1 : anchor + 1]
            .float()
            .mean(dim=0)
            .to(torch.bfloat16)
        )
        normalized = pooled.float() * torch.rsqrt(pooled.float().square().mean() + eps)
        expected[anchor] = (normalized * (norm_weight.float() + 1.0)).to(torch.bfloat16)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_qsa_selection_is_causal_and_score_ordered() -> None:
    q = torch.ones(2, 4, 4)
    compressed = torch.stack(
        (
            torch.ones(4),
            torch.full((4,), 2.0),
            torch.full((4,), 3.0),
        )
    )
    selected = select_qsa_tokens(
        q,
        compressed,
        torch.tensor([5, 9]),
        sequence_length=10,
        params=_params(),
    )
    assert selected[0].tolist() == [0, 1, 2, 3, 4, 5, -1, -1, -1, -1, -1]
    assert selected[1].tolist() == [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, -1]


def test_qsa_position_coordinates_preserve_scheduler_views() -> None:
    positions_1d = torch.arange(5, dtype=torch.int64)
    coordinates_1d = _position_coordinates(positions_1d, 5)
    assert coordinates_1d.shape == (5, 3)
    assert coordinates_1d.stride() == (1, 0)
    assert coordinates_1d.untyped_storage().data_ptr() == positions_1d.untyped_storage().data_ptr()

    positions_mrope = torch.arange(3 * 2 * 5, dtype=torch.int64).reshape(3, 2, 5)
    coordinates_mrope = _position_coordinates(positions_mrope, 10)
    assert coordinates_mrope.shape == (10, 3)
    assert coordinates_mrope.stride() == (1, 10)
    assert (
        coordinates_mrope.untyped_storage().data_ptr()
        == positions_mrope.untyped_storage().data_ptr()
    )

    with pytest.raises(ValueError, match="three coordinate axes"):
        _position_coordinates(torch.zeros(2, 1, 5, dtype=torch.int64), 5)


def test_qsa_fused_pre_indexer_requires_neox_rope_layout() -> None:
    indexer = object.__new__(QSAIndexer)
    indexer.params = SimpleNamespace(index_head_dim=128, compress_ratio=4)
    indexer.rotary_emb = SimpleNamespace(rope_params=SimpleNamespace(dim=64))
    rotary_cache = torch.empty(32, 2, 32)

    indexer._is_neox_rope = True
    assert indexer._supports_fused_rope(rotary_cache)
    indexer._is_neox_rope = False
    assert not indexer._supports_fused_rope(rotary_cache)


@pytest.mark.parametrize("rows", [1, 64, 257])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_decode_token_mapping_matches_reference(rows: int) -> None:
    seq_lens = torch.ones(rows, dtype=torch.int32, device="cuda")
    kv_lens = torch.arange(17, 17 + rows, dtype=torch.int32, device="cuda")
    request_indices = torch.empty(rows, dtype=torch.int32, device="cuda")
    logical_positions = torch.empty(rows, dtype=torch.int64, device="cuda")
    sequence_lengths = torch.empty(rows, dtype=torch.int32, device="cuda")
    visible_blocks = torch.empty(rows, dtype=torch.int32, device="cuda")

    triton_qsa_decode_token_mapping(
        kv_lens=kv_lens,
        seq_lens=seq_lens,
        request_indices=request_indices,
        logical_positions=logical_positions,
        sequence_lengths=sequence_lengths,
        visible_blocks=visible_blocks,
        compress_ratio=4,
    )

    torch.testing.assert_close(
        request_indices,
        torch.arange(rows, dtype=torch.int32, device="cuda"),
    )
    torch.testing.assert_close(logical_positions, (kv_lens - seq_lens).to(torch.int64))
    torch.testing.assert_close(sequence_lengths, kv_lens)
    torch.testing.assert_close(visible_blocks, ((kv_lens - seq_lens + 1) // 4))


def _general_token_mapping(kv_lens, seq_lens, num_tokens, compress_ratio):
    """The cumulative-sum and search mapping used for batches with context rows."""
    num_seqs = seq_lens.numel()
    cu_seq_lens = torch.zeros(num_seqs + 1, dtype=torch.int64, device=seq_lens.device)
    torch.cumsum(seq_lens, dim=0, dtype=torch.int64, out=cu_seq_lens[1:])
    token_ids = torch.arange(num_tokens, dtype=torch.int64, device=seq_lens.device)
    req_idx = torch.searchsorted(cu_seq_lens[1:], token_ids, right=True)
    cached_lens = kv_lens.to(torch.int64) - seq_lens.to(torch.int64)
    logical = cached_lens[req_idx] + token_ids - cu_seq_lens[:num_seqs][req_idx]
    return (
        req_idx.to(torch.int32),
        logical,
        kv_lens[req_idx],
        ((logical + 1) // compress_ratio).to(torch.int32),
    )


@pytest.mark.parametrize(
    "seq_lens",
    [
        [4],
        [4] * QSA_GENERATION_MAPPING_MAX_SEQS,
        [1, 4, 2, 0, 3, 4, 1],
        [0, 5],
    ],
    ids=["one", "batch-max", "ragged", "leading-empty"],
)
@pytest.mark.parametrize("cached", [3, 1029])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_generation_token_mapping_matches_general_mapping(
    seq_lens: list[int], cached: int
) -> None:
    seq_lens_cuda = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    kv_lens = seq_lens_cuda + cached + torch.arange(len(seq_lens), dtype=torch.int32, device="cuda")
    num_tokens = sum(seq_lens)
    outputs = (
        torch.full((num_tokens + 3,), -7, dtype=torch.int32, device="cuda"),
        torch.full((num_tokens + 3,), -7, dtype=torch.int64, device="cuda"),
        torch.full((num_tokens + 3,), -7, dtype=torch.int32, device="cuda"),
        torch.full((num_tokens + 3,), -7, dtype=torch.int32, device="cuda"),
    )

    triton_qsa_generation_token_mapping(
        kv_lens=kv_lens,
        seq_lens=seq_lens_cuda,
        request_indices=outputs[0],
        logical_positions=outputs[1],
        sequence_lengths=outputs[2],
        visible_blocks=outputs[3],
        num_rows=num_tokens,
        compress_ratio=4,
    )

    expected = _general_token_mapping(kv_lens, seq_lens_cuda, num_tokens, 4)
    for actual, reference in zip(outputs, expected):
        torch.testing.assert_close(actual[:num_tokens], reference, rtol=0, atol=0)
        # Rows past the batch are left untouched.
        assert (actual[num_tokens:] == -7).all()


def _at_offset(values: torch.Tensor, offset: int) -> torch.Tensor:
    """``values`` as a view ``offset`` elements into a larger vector (unaligned for odd offsets)."""
    view = torch.empty(offset + values.numel(), dtype=values.dtype, device=values.device)[offset:]
    return view.copy_(values)


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_token_mapping_compiles_once(decode: bool) -> None:
    """Every batch size and verify width reuses one compiled kernel."""
    kernel = _qsa_decode_token_mapping_kernel if decode else _qsa_generation_token_mapping_kernel
    compiled = []
    for num_seqs, width in ((1, 1), (1, 3), (16, 3), (17, 4), (64, 1), (256, 3)):
        width = 1 if decode else width
        seq_lens = torch.full((num_seqs,), width, dtype=torch.int32, device="cuda")
        kv_lens = seq_lens + 1029 + torch.arange(num_seqs, dtype=torch.int32, device="cuda")
        num_tokens = num_seqs * width
        outputs = (
            torch.empty(num_tokens, dtype=torch.int32, device="cuda"),
            torch.empty(num_tokens, dtype=torch.int64, device="cuda"),
            torch.empty(num_tokens, dtype=torch.int32, device="cuda"),
            torch.empty(num_tokens, dtype=torch.int32, device="cuda"),
        )
        mapping = dict(
            kv_lens=kv_lens,
            seq_lens=seq_lens,
            request_indices=outputs[0],
            logical_positions=outputs[1],
            sequence_lengths=outputs[2],
            visible_blocks=outputs[3],
            compress_ratio=4,
        )
        if decode:
            triton_qsa_decode_token_mapping(**mapping)
        else:
            triton_qsa_generation_token_mapping(**mapping, num_rows=num_tokens)
        expected = _general_token_mapping(kv_lens, seq_lens, num_tokens, 4)
        for actual, reference in zip(outputs, expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        compiled.append(len(kernel.device_caches[torch.cuda.current_device()][0]))
    assert len(set(compiled)) == 1, compiled


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_row_metadata_kernels_compile_once() -> None:
    """Block-index expansion, paged index scores (row-wise and query tile) and block-table unscale:
    one compiled kernel per launch class for every row count and metadata offset, with the
    results of aligned copies."""
    torch.manual_seed(3)
    device = torch.cuda.current_device()
    kernels = (
        _expand_qsa_block_indices_kernel,
        _qsa_paged_index_scores_kernel,
        _qsa_paged_index_scores_qtile_kernel,
        _qsa_unscale_block_table_kernel,
    )
    tokens_per_block, ratio, pages, heads, head_dim = 8, 4, 40, 4, 16
    block_table = torch.arange(4 * pages, dtype=torch.int32, device="cuda").view(4, pages)
    index_cache = torch.randn(4 * pages, tokens_per_block, 1, head_dim, device="cuda").bfloat16()

    def run(rows: int, offset: int) -> list:
        positions = torch.randint(100, pages * tokens_per_block, (rows,), device="cuda").int()
        requests = torch.randint(0, 4, (rows,), dtype=torch.int32, device="cuda")
        blocks = torch.randint(0, 25, (rows, 128), dtype=torch.int32, device="cuda")
        q = torch.randn(rows, heads, head_dim, device="cuda").bfloat16()
        scaled = torch.where(block_table < 0, block_table, block_table * 48).repeat(rows, 1)
        out = [
            expand_qsa_block_indices(
                blocks, _at_offset(positions, offset), _at_offset(positions + 1, offset),
                compress_ratio=ratio, token_topk=512,
            ),
            triton_qsa_paged_index_scores(
                q=q, index_cache=index_cache, block_table=block_table,
                query_positions=_at_offset(positions, offset),
                request_indices=_at_offset(requests, offset), tokens_per_block=tokens_per_block,
                compress_ratio=ratio, context_rows=rows > 256,
            ),
            torch.empty_like(scaled),
        ]  # fmt: skip
        triton_qsa_unscale_block_table(
            scaled_block_table=scaled, block_table=out[2], page_index_scale=48
        )
        return out

    run(8, 0)
    run(300, 0)
    compiled = [len(k.device_caches[device][0]) for k in kernels]
    for rows in (5, 64, 272, 513):
        for offset in (1, 3):
            state = torch.random.get_rng_state(), torch.cuda.get_rng_state()
            actual = run(rows, offset)
            torch.random.set_rng_state(state[0])
            torch.cuda.set_rng_state(state[1])
            for a, e in zip(actual, run(rows, 0)):
                torch.testing.assert_close(a, e, rtol=0, atol=0, equal_nan=True)
    assert [len(k.device_caches[device][0]) for k in kernels] == compiled


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_kv_store_and_splitk_compile_once_per_launch_class() -> None:
    """K/V store, split-K sparse GQA and its merge: one compiled kernel per launch class for every
    row count in the class (the split count and PDL follow the row bucket)."""
    torch.manual_seed(5)
    device = torch.cuda.current_device()
    kernels = (
        _qsa_paged_kv_store_kernel,
        _qsa_paged_sparse_gqa_splitk_kernel,
        _qsa_merge_splitk_kernel,
    )
    pages, tokens_per_block, head_dim, q_heads = 16, 8, 64, 4
    k_cache = torch.zeros(pages, 1, tokens_per_block, head_dim, dtype=torch.bfloat16, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    block_table = torch.arange(pages, dtype=torch.int32, device="cuda").view(2, pages // 2)

    def run(rows: int) -> None:
        requests = torch.randint(0, 2, (rows,), dtype=torch.int32, device="cuda")
        positions = torch.randint(0, pages // 2 * tokens_per_block, (rows,), device="cuda")
        kv = torch.randn(rows, 1, head_dim, dtype=torch.bfloat16, device="cuda")
        triton_qsa_paged_kv_store(
            k=kv,
            v=kv,
            k_cache=k_cache,
            v_cache=v_cache,
            request_indices=requests,
            logical_positions=positions,
            block_table=block_table,
            tokens_per_block=tokens_per_block,
        )
        triton_qsa_paged_sparse_gqa(
            q=torch.randn(rows, q_heads, head_dim, dtype=torch.bfloat16, device="cuda"),
            k_cache=k_cache,
            v_cache=v_cache,
            block_table=block_table,
            selected_tokens=torch.randint(0, 64, (rows, 512), dtype=torch.int32, device="cuda"),
            request_indices=requests,
            tokens_per_block=tokens_per_block,
            softmax_scale=head_dim**-0.5,
        )

    for first, others in ((2, (1, 3, 4)), (33, (32, 48, 100))):
        run(first)
        compiled = [len(k.device_caches[device][0]) for k in kernels]
        for rows in others:
            run(rows)
        assert [len(k.device_caches[device][0]) for k in kernels] == compiled, first


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_generation_token_mapping_floors_negative_positions() -> None:
    """Visible blocks floor like the general mapping even below position zero."""
    seq_lens = torch.tensor([4, 4], dtype=torch.int32, device="cuda")
    kv_lens = torch.tensor([1, 6], dtype=torch.int32, device="cuda")
    outputs = (
        torch.empty(8, dtype=torch.int32, device="cuda"),
        torch.empty(8, dtype=torch.int64, device="cuda"),
        torch.empty(8, dtype=torch.int32, device="cuda"),
        torch.empty(8, dtype=torch.int32, device="cuda"),
    )

    triton_qsa_generation_token_mapping(
        kv_lens=kv_lens,
        seq_lens=seq_lens,
        request_indices=outputs[0],
        logical_positions=outputs[1],
        sequence_lengths=outputs[2],
        visible_blocks=outputs[3],
        num_rows=8,
        compress_ratio=4,
    )

    expected = _general_token_mapping(kv_lens, seq_lens, 8, 4)
    assert expected[1].min() < -1
    for actual, reference in zip(outputs, expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_generation_token_mapping_rejects_batches_past_one_tile() -> None:
    num_seqs = QSA_GENERATION_MAPPING_MAX_SEQS + 1
    lengths = torch.ones(num_seqs, dtype=torch.int32, device="cuda")
    outputs = [
        torch.empty(num_seqs, dtype=dtype, device="cuda")
        for dtype in (torch.int32, torch.int64, torch.int32, torch.int32)
    ]
    with pytest.raises(ValueError, match="at most"):
        triton_qsa_generation_token_mapping(
            kv_lens=lengths,
            seq_lens=lengths,
            request_indices=outputs[0],
            logical_positions=outputs[1],
            sequence_lengths=outputs[2],
            visible_blocks=outputs[3],
            num_rows=num_seqs,
            compress_ratio=4,
        )


def _generation_mapping_arguments() -> dict:
    """Valid arguments: two requests of two rows each."""
    lengths = torch.full((2,), 2, dtype=torch.int32, device="cuda")
    return dict(
        kv_lens=lengths + 8,
        seq_lens=lengths,
        request_indices=torch.empty(4, dtype=torch.int32, device="cuda"),
        logical_positions=torch.empty(4, dtype=torch.int64, device="cuda"),
        sequence_lengths=torch.empty(4, dtype=torch.int32, device="cuda"),
        visible_blocks=torch.empty(4, dtype=torch.int32, device="cuda"),
        num_rows=4,
        compress_ratio=4,
    )


@pytest.mark.parametrize(
    ("argument", "invalid", "match"),
    [
        pytest.param("seq_lens", lambda t: t.view(1, -1), "one-dimensional", id="2d-lengths"),
        pytest.param("seq_lens", lambda t: t[:1], "matching shapes", id="length-count"),
        pytest.param("visible_blocks", lambda t: t[:3], "too small", id="short-output"),
        pytest.param("kv_lens", lambda t: t.long(), "int32 storage", id="int64-lengths"),
        pytest.param(
            "logical_positions", lambda t: t.int(), "incompatible dtypes", id="int32-positions"
        ),
        pytest.param("sequence_lengths", lambda t: t.cpu(), "CUDA tensors", id="host-output"),
        pytest.param("compress_ratio", lambda ratio: 0, "must be positive", id="zero-ratio"),
        pytest.param("compress_ratio", lambda ratio: -4, "must be positive", id="negative-ratio"),
    ],
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_generation_token_mapping_rejects_invalid_arguments(argument, invalid, match) -> None:
    arguments = _generation_mapping_arguments()
    arguments[argument] = invalid(arguments[argument])
    with pytest.raises(ValueError, match=match):
        triton_qsa_generation_token_mapping(**arguments)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_qsa_generation_token_mapping_rejects_outputs_on_another_device() -> None:
    arguments = _generation_mapping_arguments()
    arguments["visible_blocks"] = arguments["visible_blocks"].to("cuda:1")
    with pytest.raises(ValueError, match="same CUDA device"):
        triton_qsa_generation_token_mapping(**arguments)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_spec_dec_remaps_rows_after_the_draft_loop_packs_one_row_per_request() -> None:
    """The first draft step repacks the batch, so the row mapping must follow it."""
    num_seqs, rows_per_seq = 2, 2
    num_tokens = num_seqs * rows_per_seq
    metadata = object.__new__(QSAAttentionMetadata)
    metadata._seq_lens = torch.full((num_seqs,), rows_per_seq, dtype=torch.int32)
    metadata._seq_lens_cuda = metadata._seq_lens.cuda()
    metadata._num_contexts = 0
    metadata._num_tokens = num_tokens
    metadata.kv_lens_cuda_runtime = torch.tensor([40, 56], dtype=torch.int32, device="cuda")
    metadata.sparse_metadata_params = SimpleNamespace(compress_ratio=4)
    metadata.qsa_has_local_layers = True
    metadata.enable_flash_mla = False
    metadata._mla_scheduler_buffers_valid = True
    metadata._mla_ctx_cu_seqlens_valid = True
    metadata.qsa_req_idx_per_token = torch.zeros(num_tokens, dtype=torch.int32, device="cuda")
    metadata.qsa_logical_positions = torch.zeros(num_tokens, dtype=torch.int64, device="cuda")
    metadata.qsa_sequence_lengths = torch.zeros(num_tokens, dtype=torch.int32, device="cuda")
    metadata.qsa_visible_blocks = torch.zeros(num_tokens, dtype=torch.int32, device="cuda")
    metadata._qsa_cu_seq_lens = torch.zeros(num_seqs + 1, dtype=torch.int64, device="cuda")
    metadata._qsa_token_arange = torch.arange(num_tokens, dtype=torch.int64, device="cuda")

    metadata._refresh_qsa_token_mapping()
    assert metadata.qsa_req_idx_per_token.tolist() == [0, 0, 1, 1]

    # What the draft loop does to the metadata between its first two steps.
    metadata._seq_lens.fill_(1)
    metadata._seq_lens_cuda.fill_(1)
    metadata._num_tokens = num_seqs
    metadata.update_for_spec_dec()

    assert metadata.qsa_req_idx_per_token[:num_seqs].tolist() == [0, 1]
    torch.testing.assert_close(
        metadata.qsa_sequence_lengths[:num_seqs], metadata.kv_lens_cuda_runtime
    )


@pytest.mark.parametrize(
    ("num_seqs", "one_launch"),
    [
        pytest.param(QSA_GENERATION_MAPPING_MAX_SEQS, True, id="at-max"),
        pytest.param(QSA_GENERATION_MAPPING_MAX_SEQS + 1, False, id="past-max"),
    ],
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_metadata_maps_generation_rows_in_one_launch_up_to_the_max(
    monkeypatch, num_seqs: int, one_launch: bool
) -> None:
    """A generation-only step of verify groups maps its rows in one launch up to the maximum
    request count and with the general mapping past it; all four buffers match either way."""
    seq_lens = [1 + i % 4 for i in range(num_seqs)]
    num_tokens = sum(seq_lens)
    metadata = object.__new__(QSAAttentionMetadata)
    metadata._seq_lens = torch.tensor(seq_lens, dtype=torch.int32)
    metadata._seq_lens_cuda = metadata._seq_lens.cuda()
    metadata._num_contexts = 0
    metadata._num_tokens = num_tokens
    metadata.kv_lens_cuda_runtime = (
        metadata._seq_lens_cuda + 1029 + torch.arange(num_seqs, dtype=torch.int32, device="cuda")
    )
    metadata.sparse_metadata_params = SimpleNamespace(compress_ratio=4)
    buffers = (
        torch.full((num_tokens,), -7, dtype=torch.int32, device="cuda"),
        torch.full((num_tokens,), -7, dtype=torch.int64, device="cuda"),
        torch.full((num_tokens,), -7, dtype=torch.int32, device="cuda"),
        torch.full((num_tokens,), -7, dtype=torch.int32, device="cuda"),
    )
    (
        metadata.qsa_req_idx_per_token,
        metadata.qsa_logical_positions,
        metadata.qsa_sequence_lengths,
        metadata.qsa_visible_blocks,
    ) = buffers
    metadata._qsa_cu_seq_lens = torch.zeros(num_seqs + 1, dtype=torch.int64, device="cuda")
    metadata._qsa_token_arange = torch.arange(num_tokens, dtype=torch.int64, device="cuda")
    launches = []

    def recording_mapping(**kwargs) -> None:
        launches.append(kwargs["num_rows"])
        triton_qsa_generation_token_mapping(**kwargs)

    monkeypatch.setattr(
        sys.modules[QSAAttentionMetadata.__module__],
        "triton_qsa_generation_token_mapping",
        recording_mapping,
    )

    metadata._refresh_qsa_token_mapping()

    assert launches == ([num_tokens] if one_launch else [])
    expected = _general_token_mapping(
        metadata.kv_lens_cuda_runtime, metadata._seq_lens_cuda, num_tokens, 4
    )
    for actual, reference in zip(buffers, expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_paged_kv_store_matches_reference_for_packed_rows(cache_dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    rows = 8
    num_pages = 8
    num_kv_heads = 2
    tokens_per_block = 8
    head_dim = 256
    qkv = torch.randn(
        rows,
        5,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    k = qkv[:, 1:3]
    v = qkv[:, 3:5]
    block_table = torch.tensor(
        [[3, 0, 6, 2], [5, 7, 1, 4]],
        dtype=torch.int32,
        device="cuda",
    )
    # A cached context chunk crosses a page boundary. The verify group follows
    # it, with one padding row beyond the table's valid requests.
    request_indices = torch.tensor([0, 0, 0, 1, 1, 1, 1, 2], dtype=torch.int32, device="cuda")
    logical_positions = torch.tensor([6, 7, 8, 12, 13, 14, 15, 0], dtype=torch.int64, device="cuda")
    kv_cache = torch.full(
        (num_pages, 2, num_kv_heads, tokens_per_block, head_dim),
        -2.0,
        dtype=torch.bfloat16,
        device="cuda",
    ).to(cache_dtype)
    k_cache = kv_cache[:, 0]
    v_cache = kv_cache[:, 1]
    expected_cache = kv_cache.clone()
    _store_paged_kv_reference(
        k,
        v,
        expected_cache[:, 0],
        expected_cache[:, 1],
        request_indices,
        logical_positions,
        block_table,
        tokens_per_block,
    )

    triton_qsa_paged_kv_store(
        k=k,
        v=v,
        k_cache=k_cache,
        v_cache=v_cache,
        request_indices=request_indices,
        logical_positions=logical_positions,
        block_table=block_table,
        tokens_per_block=tokens_per_block,
    )

    torch.testing.assert_close(kv_cache.view(torch.uint8), expected_cache.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_paged_kv_store_skips_unallocated_pages() -> None:
    k = torch.ones(1, 2, 64, dtype=torch.bfloat16, device="cuda")
    v = torch.full_like(k, 2.0)
    k_cache = torch.zeros(2, 2, 8, 64, dtype=torch.bfloat16, device="cuda")
    v_cache = torch.zeros_like(k_cache)

    triton_qsa_paged_kv_store(
        k=k,
        v=v,
        k_cache=k_cache,
        v_cache=v_cache,
        request_indices=torch.zeros(1, dtype=torch.int32, device="cuda"),
        logical_positions=torch.zeros(1, dtype=torch.int64, device="cuda"),
        block_table=torch.full((1, 1), -1, dtype=torch.int32, device="cuda"),
        tokens_per_block=8,
    )

    torch.testing.assert_close(k_cache, torch.zeros_like(k_cache))
    torch.testing.assert_close(v_cache, torch.zeros_like(v_cache))


def test_qsa_paged_kv_store_rejects_unsupported_storage_dtypes() -> None:
    block_table = torch.zeros((1, 1), dtype=torch.int32)
    request_indices = torch.zeros(1, dtype=torch.int32)
    logical_positions = torch.zeros(1, dtype=torch.int64)
    fp32_k = torch.zeros(1, 1, 4)
    fp32_v = torch.zeros_like(fp32_k)
    bf16_cache = torch.zeros(1, 1, 1, 4, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="inputs must use BF16 or FP16"):
        triton_qsa_paged_kv_store(
            k=fp32_k,
            v=fp32_v,
            k_cache=bf16_cache,
            v_cache=bf16_cache.clone(),
            request_indices=request_indices,
            logical_positions=logical_positions,
            block_table=block_table,
            tokens_per_block=1,
        )

    bf16_k = fp32_k.to(torch.bfloat16)
    bf16_v = fp32_v.to(torch.bfloat16)
    fp32_cache = torch.zeros(1, 1, 1, 4)
    with pytest.raises(ValueError, match="cache must use BF16, FP16, or FP8 E4M3"):
        triton_qsa_paged_kv_store(
            k=bf16_k,
            v=bf16_v,
            k_cache=fp32_cache,
            v_cache=fp32_cache.clone(),
            request_indices=request_indices,
            logical_positions=logical_positions,
            block_table=block_table,
            tokens_per_block=1,
        )


@pytest.mark.parametrize("rows", [1, 64, 128])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_unscale_block_table_recovers_lifecycle_slots(rows: int) -> None:
    scale = 48
    slots = torch.arange(rows * 289, dtype=torch.int32, device="cuda").reshape(rows, 289)
    slots[:, -1] = -1
    scaled_storage = torch.zeros((rows, 2, 289), dtype=torch.int32, device="cuda")
    scaled = scaled_storage[:, 0, :]
    # V2 scales valid offsets but preserves BAD_PAGE_INDEX (-1).
    scaled.copy_(torch.where(slots < 0, slots, slots * scale))
    assert scaled.stride() == (2 * 289, 1)
    actual = torch.empty_like(slots)

    triton_qsa_unscale_block_table(
        scaled_block_table=scaled,
        block_table=actual,
        page_index_scale=scale,
    )

    torch.testing.assert_close(actual, slots)


@pytest.mark.parametrize("rows,head_dim", [(1, 16), (64, 24), (257, 16)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_paged_index_scores_match_reference(rows: int, head_dim: int) -> None:
    torch.manual_seed(42)
    tokens_per_block = 8
    compress_ratio = 4
    pages_per_request = 300
    num_heads = 4
    block_table = (
        torch.arange(
            pages_per_request,
            dtype=torch.int32,
            device="cuda",
        )
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    index_cache = torch.randn(
        pages_per_request,
        tokens_per_block,
        1,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    q = torch.randn(
        rows,
        num_heads,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    query_positions = (
        pages_per_request * tokens_per_block - 1 - torch.arange(rows, device="cuda") % 13
    )
    request_indices = torch.arange(
        rows,
        dtype=torch.int32,
        device="cuda",
    )

    actual = triton_qsa_paged_index_scores(
        q=q,
        index_cache=index_cache,
        block_table=block_table,
        query_positions=query_positions,
        request_indices=request_indices,
        tokens_per_block=tokens_per_block,
        compress_ratio=compress_ratio,
    )

    max_compressed_blocks = pages_per_request * tokens_per_block // compress_ratio
    block_indices = torch.arange(max_compressed_blocks, device="cuda")
    anchor_positions = block_indices * compress_ratio + compress_ratio - 1
    logical_pages = anchor_positions // tokens_per_block
    tokens_in_page = anchor_positions % tokens_per_block
    physical_pages = block_table[:, logical_pages]
    keys = index_cache[physical_pages, tokens_in_page, 0]
    expected = torch.einsum("rhd,rbd->rhb", q.float(), keys.float())
    expected = expected.clamp_min(0).sum(dim=1) * head_dim**-0.5
    visible = block_indices.unsqueeze(0) < ((query_positions + 1) // compress_ratio).unsqueeze(1)
    expected = expected.masked_fill(~visible, -float("inf"))

    assert torch.equal(torch.isfinite(actual), torch.isfinite(expected))
    torch.testing.assert_close(actual[visible], expected[visible], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "num_index_heads, expected",
    [(1, 128), (2, 64), (4, 32), (8, 16), (16, 8), (128, 1), (3, 1), (12, 1), (24, 1), (0, 1)],
)
def test_qsa_index_scores_query_tile_divides_the_dot_width(
    num_index_heads: int, expected: int
) -> None:
    query_tile = _qsa_index_scores_query_tile(num_index_heads)
    assert query_tile == expected
    if query_tile > 1:
        assert query_tile * num_index_heads == 128


def _paged_index_scores_reference(
    q: torch.Tensor,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_positions: torch.Tensor,
    request_indices: torch.Tensor,
    tokens_per_block: int,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_compressed_blocks = block_table.shape[1] * tokens_per_block // compress_ratio
    block_indices = torch.arange(max_compressed_blocks, device=q.device)
    anchor_positions = block_indices * compress_ratio + compress_ratio - 1
    physical_pages = block_table[request_indices.long()][
        :, anchor_positions // tokens_per_block
    ].long()
    keys = index_cache[physical_pages, anchor_positions % tokens_per_block, 0]
    scores = torch.einsum("rhd,rbd->rhb", q.float(), keys.float())
    scores = scores.clamp_min(0).sum(dim=1) * q.shape[-1] ** -0.5
    visible = block_indices.unsqueeze(0) < ((query_positions + 1) // compress_ratio).unsqueeze(1)
    return scores, visible


@pytest.mark.parametrize("only_visible_blocks", [False, True])
@pytest.mark.parametrize("rows_per_request", ["many", "one"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_paged_index_scores_query_tile_matches_row_wise(
    only_visible_blocks: bool, rows_per_request: str
) -> None:
    torch.manual_seed(7)
    tokens_per_block = 8
    compress_ratio = 4
    pages_per_request = 40
    num_heads = 4
    head_dim = 16
    # The query tile only replaces the row-wise kernel above the prefill row
    # boundary, so keep the launch there or the comparison is vacuous.
    assert _qsa_index_scores_query_tile(num_heads) == 32
    if rows_per_request == "many":
        # Request boundaries deliberately land inside a query tile.
        lengths = [101, 157, 42]
        cached = [0, 100, 60]
    else:
        # A tile whose rows all belong to different requests cannot share a
        # gather; every row must still be scored against its own block table.
        lengths = [1] * 300
        cached = [(17 * row) % 200 for row in range(300)]
    rows = sum(lengths)
    assert rows > 256

    request_indices = torch.tensor(
        [request for request, length in enumerate(lengths) for _ in range(length)],
        dtype=torch.int32,
        device="cuda",
    )
    query_positions = torch.tensor(
        [start + offset for length, start in zip(lengths, cached) for offset in range(length)],
        dtype=torch.int64,
        device="cuda",
    )
    pages = len(lengths) * pages_per_request
    block_table = torch.arange(pages, dtype=torch.int32, device="cuda").reshape(
        len(lengths), pages_per_request
    )
    index_cache = torch.randn(
        pages,
        tokens_per_block,
        1,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    q = torch.randn(rows, num_heads, head_dim, dtype=torch.bfloat16, device="cuda")

    arguments = {
        "q": q,
        "index_cache": index_cache,
        "block_table": block_table,
        "query_positions": query_positions,
        "request_indices": request_indices,
        "tokens_per_block": tokens_per_block,
        "compress_ratio": compress_ratio,
        "only_visible_blocks": only_visible_blocks,
    }
    row_wise = triton_qsa_paged_index_scores(**arguments, context_rows=False)
    tiled = triton_qsa_paged_index_scores(**arguments, context_rows=True)

    expected, visible = _paged_index_scores_reference(
        q,
        index_cache,
        block_table,
        query_positions,
        request_indices,
        tokens_per_block,
        compress_ratio,
    )
    torch.testing.assert_close(tiled[visible], expected[visible], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(tiled[visible], row_wise[visible], rtol=1e-6, atol=1e-6)
    if not only_visible_blocks:
        assert torch.equal(torch.isfinite(tiled), visible)
        assert torch.equal(torch.isfinite(row_wise), visible)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_paged_selection_torch_fallback_stays_causal() -> None:
    """The Torch Top-K fallback must not select blocks after the query row.

    This path calls ``triton_qsa_paged_index_scores`` with
    ``only_visible_blocks`` disabled, so the scorer writes every column rather
    than leaving the out-of-range ones unspecified. It still applies the
    per-row causal block bound in that mode, storing ``-inf`` beyond the
    boundary, which is what keeps the unbounded ``torch.topk`` below causal.
    The side cache here scores later blocks highest, so a scorer that dropped
    the bound would immediately surface as non-causal selection.
    """
    params = _params(index_head_dim=16)
    tokens_per_block = 8
    index_cache = torch.zeros(
        2,
        tokens_per_block,
        1,
        params.index_head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    block_table = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    # Strictly increasing per-block scores: an unmasked Top-K always prefers
    # the newest compressed blocks, which are exactly the non-causal ones.
    for compressed_idx in range(4):
        logical = compressed_idx * params.compress_ratio + params.compress_ratio - 1
        page_column, within = divmod(logical, tokens_per_block)
        page = int(block_table[0, page_column])
        index_cache[page, within, 0] = compressed_idx + 1

    q = torch.ones(
        1,
        params.index_n_heads,
        params.index_head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    # Position 5 sees compressed blocks [0, 1) only: (5 + 1) // 4 == 1.
    query_positions = torch.tensor([5], device="cuda")
    sequence_lengths = torch.tensor([16], device="cuda")
    request_indices = torch.tensor([0], dtype=torch.int32, device="cuda")
    metadata = SimpleNamespace(
        qsa_block_table=block_table,
        kv_cache_manager=SimpleNamespace(tokens_per_block=tokens_per_block),
    )

    selected = select_qsa_paged_tokens(
        q,
        index_cache,
        query_positions,
        sequence_lengths,
        request_indices,
        metadata,
        params,
    )

    chosen = [token for token in selected[0].tolist() if token >= 0]
    assert chosen, "the visible block must still be selected"
    assert max(chosen) <= int(query_positions[0]), (
        f"selected tokens {chosen} exceed the causal boundary {int(query_positions[0])}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_paged_selection_supports_multiple_rows_per_request() -> None:
    # Triton's dot primitive requires K >= 16 on SM100+. Production Qwen4
    # uses 128; keep this focused test at the smallest supported dimension.
    params = _params(index_head_dim=16)
    tokens_per_block = 8
    index_cache = torch.zeros(
        4,
        tokens_per_block,
        1,
        params.index_head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    block_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device="cuda")
    for request_idx in range(2):
        for compressed_idx in range(4):
            logical = compressed_idx * params.compress_ratio + params.compress_ratio - 1
            page_column, within = divmod(logical, tokens_per_block)
            page = int(block_table[request_idx, page_column])
            index_cache[page, within, 0] = compressed_idx + 1

    q = torch.ones(
        4,
        params.index_n_heads,
        params.index_head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    query_positions = torch.tensor([5, 9, 6, 13], device="cuda")
    # Runtime KV lengths are per request, so all verification rows for one
    # request observe the same final length. Query positions still enforce
    # each row's causal boundary in the selector and incomplete tail.
    sequence_lengths = torch.tensor([10, 10, 14, 14], device="cuda")
    request_indices = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device="cuda")
    metadata = SimpleNamespace(
        qsa_block_table=block_table,
        kv_cache_manager=SimpleNamespace(tokens_per_block=tokens_per_block),
    )

    actual = select_qsa_paged_tokens(
        q,
        index_cache,
        query_positions,
        sequence_lengths,
        request_indices,
        metadata,
        params,
    )

    from tensorrt_llm._torch.modules.top_k import TopK, TopKImplementation

    top_k = TopK(
        params.block_topk,
        prefill_implementation=TopKImplementation.CUDA_RADIX,
        decode_implementation=TopKImplementation.CUDA_RADIX,
        compress_ratio=params.compress_ratio,
    )
    top_k_output = torch.empty(
        (q.shape[0], params.block_topk),
        dtype=torch.int32,
        device="cuda",
    )
    top_k_row_starts = torch.zeros(q.shape[0], dtype=torch.int32, device="cuda")
    actual_radix = select_qsa_paged_tokens(
        q,
        index_cache,
        query_positions,
        sequence_lengths,
        request_indices,
        metadata,
        params,
        top_k=top_k,
        top_k_output=top_k_output,
        top_k_row_starts=top_k_row_starts,
    ).clone()

    assert actual[0].tolist() == [0, 1, 2, 3, 4, 5, -1, -1, -1, -1, -1]
    assert actual[1].tolist() == [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, -1]
    assert actual[2].tolist() == [0, 1, 2, 3, 4, 5, 6, -1, -1, -1, -1]
    assert actual[3].tolist() == [8, 9, 10, 11, 4, 5, 6, 7, 12, 13, -1]
    # The CUDA radix kernel returns the exact Top-K set but does not promise
    # score order. Sparse attention is invariant to a permutation of the
    # selected token axis.
    assert torch.equal(
        actual_radix.sort(dim=1).values,
        actual.sort(dim=1).values,
    )

    compressed_keys = torch.arange(
        1,
        1 + 4 * params.index_head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    ).reshape(4, params.index_head_dim)
    prefill_torch = select_qsa_tokens(
        q,
        compressed_keys,
        query_positions,
        16,
        params,
    )
    prefill_radix = select_qsa_tokens(
        q,
        compressed_keys,
        query_positions,
        16,
        params,
        top_k=top_k,
        top_k_output=top_k_output,
        top_k_row_starts=top_k_row_starts,
    )
    assert torch.equal(
        prefill_radix.sort(dim=1).values,
        prefill_torch.sort(dim=1).values,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_fused_decode_pre_indexer_matches_reference() -> None:
    torch.manual_seed(42)
    rows = 4
    num_heads = 4
    head_dim = 128
    rotary_pairs = head_dim // 4
    tokens_per_block = 8
    compress_ratio = 4
    max_positions = 32
    q = torch.randn(
        rows,
        num_heads,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    token_k = torch.randn(
        rows,
        1,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    q_reference_input = q.clone()
    token_k_reference = token_k.clone()
    request_indices = torch.arange(rows, dtype=torch.int32, device="cuda")
    logical_positions = torch.tensor([3, 4, 7, 8], dtype=torch.int64, device="cuda")
    block_table = torch.arange(rows * 2, dtype=torch.int32, device="cuda").reshape(rows, 2)
    index_cache = torch.randn(
        rows * 2,
        tokens_per_block,
        1,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    position_cache = torch.empty(
        rows * 2,
        tokens_per_block,
        3,
        dtype=torch.int32,
        device="cuda",
    )
    for request in range(rows):
        for logical in range(2 * tokens_per_block):
            page_column, within = divmod(logical, tokens_per_block)
            page = int(block_table[request, page_column])
            position_cache[page, within] = torch.tensor(
                [logical, logical + 1, logical + 2],
                dtype=torch.int32,
                device="cuda",
            )
    initial_index_cache = index_cache.clone()
    initial_position_cache = position_cache.clone()
    position_coordinates = torch.stack(
        (
            logical_positions,
            logical_positions + 2,
            logical_positions + 4,
        ),
        dim=0,
    ).transpose(0, 1)
    assert position_coordinates.dtype == torch.int64
    assert not position_coordinates.is_contiguous()
    q_weight = torch.randn(head_dim, dtype=torch.bfloat16, device="cuda") * 0.05
    k_weight = torch.randn(head_dim, dtype=torch.bfloat16, device="cuda") * 0.05
    angles = (
        torch.arange(max_positions, device="cuda", dtype=torch.float32)[:, None]
        * (torch.arange(rotary_pairs, device="cuda", dtype=torch.float32)[None, :] + 1)
        / 97.0
    )
    cos_sin = torch.stack((angles.cos(), angles.sin()), dim=1)
    mrope_section = (11, 11, 10)

    def reference_norm_rope(
        values: torch.Tensor,
        positions: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        normalized = values.float()
        normalized = normalized * torch.rsqrt(normalized.square().mean(dim=-1, keepdim=True) + 1e-6)
        normalized = (normalized * (1.0 + weight.float())).to(torch.bfloat16)
        pairs = torch.arange(rotary_pairs, device="cuda")
        height_pair = (pairs % 3 == 1) & (pairs < 3 * mrope_section[1])
        width_pair = (pairs % 3 == 2) & (pairs < 3 * mrope_section[2])
        selected_positions = torch.where(
            height_pair[None, :],
            positions[:, 1, None],
            torch.where(
                width_pair[None, :],
                positions[:, 2, None],
                positions[:, 0, None],
            ),
        )
        cosine = cos_sin[selected_positions, 0, pairs[None, :]]
        sine = cos_sin[selected_positions, 1, pairs[None, :]]
        first = normalized[..., :rotary_pairs]
        second = normalized[..., rotary_pairs : 2 * rotary_pairs]
        output = normalized.clone()
        output[..., :rotary_pairs] = first * cosine[:, None, :] - second * sine[:, None, :]
        output[..., rotary_pairs : 2 * rotary_pairs] = (
            second * cosine[:, None, :] + first * sine[:, None, :]
        )
        return output

    expected_q = reference_norm_rope(q_reference_input, position_coordinates, q_weight)
    expected_index_cache = initial_index_cache.clone()
    expected_position_cache = initial_position_cache.clone()
    for row in range(rows):
        request = int(request_indices[row])
        logical = int(logical_positions[row])
        page_column, within = divmod(logical, tokens_per_block)
        page = int(block_table[request, page_column])
        expected_position_cache[page, within] = position_coordinates[row]
        stored = token_k_reference[row, 0]
        if (logical + 1) % compress_ratio == 0:
            group = []
            for group_position in range(logical - compress_ratio + 1, logical + 1):
                if group_position == logical:
                    group.append(token_k_reference[row, 0])
                    continue
                group_page_column, group_within = divmod(group_position, tokens_per_block)
                group_page = int(block_table[request, group_page_column])
                group.append(initial_index_cache[group_page, group_within, 0])
            pooled = torch.stack(group).float().mean(dim=0).to(torch.bfloat16)
            first_logical = logical - compress_ratio + 1
            first_page_column, first_within = divmod(first_logical, tokens_per_block)
            first_page = int(block_table[request, first_page_column])
            first_position = initial_position_cache[first_page, first_within].reshape(1, 3)
            stored = reference_norm_rope(
                pooled.reshape(1, 1, head_dim),
                first_position,
                k_weight,
            )[0, 0]
        expected_index_cache[page, within, 0] = stored

    triton_qsa_decode_pre_indexer(
        q=q,
        token_k=token_k,
        position_coordinates=position_coordinates,
        request_indices=request_indices,
        logical_positions=logical_positions,
        block_table=block_table,
        index_cache=index_cache,
        position_cache=position_cache,
        q_norm_weight=q_weight,
        k_norm_weight=k_weight,
        cos_sin=cos_sin.view(max_positions, -1),
        eps=1e-6,
        tokens_per_block=tokens_per_block,
        compress_ratio=compress_ratio,
        mrope_section=mrope_section,
    )

    torch.testing.assert_close(q, expected_q, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(index_cache, expected_index_cache, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(position_cache, expected_position_cache)


def test_qsa_sparse_gqa_reads_hnd_paged_cache() -> None:
    k_cache = torch.empty(2, 1, 4, 2)
    v_cache = torch.empty_like(k_cache)
    for position in range(8):
        page, within = divmod(position, 4)
        k_cache[page, 0, within] = torch.tensor([position + 1.0, position + 2.0])
        v_cache[page, 0, within] = torch.tensor([position * 10.0, position * 10.0 + 1.0])
    selected = torch.tensor([[0, 3, 4, -1]], dtype=torch.int32)
    q = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    metadata = SimpleNamespace(
        qsa_block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        kv_cache_manager=SimpleNamespace(tokens_per_block=4),
    )

    actual = qsa_sparse_gqa(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        selected_tokens=selected,
        request_idx=0,
        metadata=metadata,
        softmax_scale=1.0,
    )

    keys = torch.stack((k_cache[0, 0, 0], k_cache[0, 0, 3], k_cache[1, 0, 0]))
    values = torch.stack((v_cache[0, 0, 0], v_cache[0, 0, 3], v_cache[1, 0, 0]))
    expected = torch.stack(tuple(torch.softmax(keys @ head, dim=0) @ values for head in q[0]))
    torch.testing.assert_close(actual, expected.unsqueeze(0))


def test_qsa_sparse_gqa_all_invalid_row_returns_zero() -> None:
    q = torch.randn(1, 2, 4)
    k_cache = torch.randn(1, 1, 4, 4)
    v_cache = torch.randn_like(k_cache)
    metadata = SimpleNamespace(
        qsa_block_table=torch.tensor([[0]], dtype=torch.int32),
        kv_cache_manager=SimpleNamespace(tokens_per_block=4),
    )

    actual = qsa_sparse_gqa_reference(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        selected_tokens=torch.full((1, 3), -1, dtype=torch.int32),
        request_indices=torch.tensor([0], dtype=torch.int32),
        metadata=metadata,
        softmax_scale=0.5,
    )

    torch.testing.assert_close(actual, torch.zeros_like(actual))


@pytest.mark.parametrize(
    "block_table",
    [torch.empty((0, 0), dtype=torch.int32), torch.tensor([[-1]], dtype=torch.int32)],
)
def test_qsa_reference_kv_store_skips_unallocated_pages(block_table: torch.Tensor) -> None:
    k_cache = torch.full((2, 1, 4, 2), 7.0)
    v_cache = torch.full_like(k_cache, 9.0)

    _store_paged_kv_reference(
        k=torch.randn(1, 1, 2),
        v=torch.randn(1, 1, 2),
        k_cache=k_cache,
        v_cache=v_cache,
        request_indices=torch.tensor([0], dtype=torch.int32),
        logical_positions=torch.tensor([0], dtype=torch.int32),
        block_table=block_table,
        tokens_per_block=4,
    )

    assert torch.all(k_cache == 7)
    assert torch.all(v_cache == 9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("head_dim", [64, 256])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_fused_qsa_sparse_gqa_matches_reference(head_dim: int, cache_dtype: torch.dtype) -> None:
    torch.manual_seed(41)
    rows = 4
    num_pages = 7
    num_kv_heads = 2
    num_q_heads = 6
    tokens_per_block = 8
    q = torch.randn(rows, num_q_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    k_cache = torch.randn(
        num_pages, num_kv_heads, tokens_per_block, head_dim, dtype=torch.bfloat16, device="cuda"
    ).to(cache_dtype)
    v_cache = torch.randn_like(k_cache, dtype=torch.bfloat16).to(cache_dtype)
    block_table = torch.tensor([[5, 0, 3, 1], [2, 6, 4, 0]], dtype=torch.int32, device="cuda")
    request_indices = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device="cuda")
    selected = torch.tensor(
        [
            list(range(32)) + [-1, -1, -1],
            list(range(3, 32)) + [-1] * 6,
            list(range(0, 32, 2)) + [-1] * 19,
            list(range(31, -1, -1)) + [-1, -1, -1],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    metadata = SimpleNamespace(
        qsa_block_table=block_table,
        kv_cache_manager=SimpleNamespace(tokens_per_block=tokens_per_block),
    )

    actual = qsa_sparse_gqa(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        selected_tokens=selected,
        request_indices=request_indices,
        metadata=metadata,
        softmax_scale=head_dim**-0.5,
    )
    expected = qsa_sparse_gqa_reference(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        selected_tokens=selected,
        request_indices=request_indices,
        metadata=metadata,
        softmax_scale=head_dim**-0.5,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_splitk_merge_output_gate_matches_separate_gate() -> None:
    torch.manual_seed(42)
    rows = 1
    num_pages = 289
    num_kv_heads = 2
    num_q_heads = 24
    tokens_per_block = 32
    head_dim = 256
    selected_width = 2051
    q = torch.randn(rows, num_q_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    k_cache = torch.randn(
        num_pages,
        num_kv_heads,
        tokens_per_block,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    v_cache = torch.randn_like(k_cache)
    block_table = torch.arange(num_pages, dtype=torch.int32, device="cuda").reshape(1, -1)
    request_indices = torch.zeros(rows, dtype=torch.int32, device="cuda")
    selected = torch.arange(selected_width, dtype=torch.int32, device="cuda").reshape(rows, -1)
    output_gate = torch.randn_like(q)
    metadata = SimpleNamespace(
        qsa_block_table=block_table,
        kv_cache_manager=SimpleNamespace(tokens_per_block=tokens_per_block),
    )

    attention = qsa_sparse_gqa(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        selected_tokens=selected,
        request_indices=request_indices,
        metadata=metadata,
        softmax_scale=head_dim**-0.5,
    )
    actual = qsa_sparse_gqa(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        selected_tokens=selected,
        request_indices=request_indices,
        metadata=metadata,
        softmax_scale=head_dim**-0.5,
        output_gate=output_gate,
    )
    # Compare against the kernel the unfused path actually runs, so the test
    # pins "fused == unfused" rather than "Triton sigmoid == torch sigmoid".
    from tensorrt_llm._torch.attention.kernels.fused_qk_norm_rope_gate import (
        fused_sigmoid_mul_inplace,
    )

    expected = attention.clone()
    fused_sigmoid_mul_inplace(expected.view(rows, num_q_heads * head_dim), output_gate)

    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fused_qsa_prefill_bounds_sparse_attention_to_visible_tokens() -> None:
    torch.manual_seed(43)
    rows = 257
    num_requests = 2
    num_kv_heads = 2
    num_q_heads = 6
    head_dim = 64
    tokens_per_block = 8
    compress_ratio = 4
    token_topk = 32
    final_topk = token_topk + compress_ratio - 1
    pages_per_request = 4
    q = torch.randn(rows, num_q_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    k_cache = torch.randn(
        num_requests * pages_per_request,
        num_kv_heads,
        tokens_per_block,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    v_cache = torch.randn_like(k_cache)
    block_table = torch.arange(
        num_requests * pages_per_request,
        dtype=torch.int32,
        device="cuda",
    ).reshape(num_requests, pages_per_request)
    request_indices = (torch.arange(rows, device="cuda") % num_requests).to(torch.int32)
    query_positions = torch.arange(rows, device="cuda") % (pages_per_request * tokens_per_block)
    visible_tokens = query_positions + 1
    selected = torch.full((rows, final_topk), -1, dtype=torch.int32, device="cuda")
    columns = torch.arange(final_topk, device="cuda").unsqueeze(0)
    selected.copy_(torch.where(columns < visible_tokens.unsqueeze(1), columns, -1))
    metadata = SimpleNamespace(
        qsa_block_table=block_table,
        kv_cache_manager=SimpleNamespace(tokens_per_block=tokens_per_block),
    )

    actual = qsa_sparse_gqa(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        selected_tokens=selected,
        request_indices=request_indices,
        metadata=metadata,
        softmax_scale=head_dim**-0.5,
        query_positions=query_positions,
        compress_ratio=compress_ratio,
    )
    expected = qsa_sparse_gqa_reference(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        selected_tokens=selected,
        request_indices=request_indices,
        metadata=metadata,
        softmax_scale=head_dim**-0.5,
    )

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def test_qsa_side_buffers_use_exact_geometry_and_one_position_role() -> None:
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager._qsa_enabled = True
    manager.qsa_index_dim = 128
    manager.qsa_index_kv_heads = 1
    manager.qsa_sparse_layer_ids = [7, 11]
    manager.layer_offsets = {7: 2, 11: 4}
    # bf16 K/V pages of 2 heads x 128 dims: no side page shares their size.
    manager._main_cache_page_sizes = lambda tokens_per_block: {2 * 128 * 2 * tokens_per_block}

    buffers = manager._extra_buffers_per_layer(tokens_per_block=128)

    assert buffers[2][0].size == 128 * 2 * 128
    assert len(buffers[2]) == 2
    assert len(buffers[4]) == 1
    assert manager.qsa_side_planes_size is None


def test_qsa_side_buffers_pack_when_a_page_size_matches_the_main_cache() -> None:
    """An index page the size of a K/V page would coalesce into the K/V pool,
    so both sparse layers' index pages and the position page become one
    buffer on the first layer, sized past every main-cache page size."""
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager._qsa_enabled = True
    manager.qsa_index_dim = 128
    manager.qsa_index_kv_heads = 1
    manager.qsa_sparse_layer_ids = [7, 11]
    manager.layer_offsets = {7: 2, 11: 4}
    index_page, position_page = 128 * 2 * 32, 3 * 4 * 32
    packed = 2 * index_page + position_page
    # NVFP4 at 32 tokens per block: K == V == index page; the scale page, and
    # a page that happens to equal the packed size, force it to grow once.
    manager._main_cache_page_sizes = lambda tokens_per_block: {index_page, 1024, packed}

    buffers = manager._extra_buffers_per_layer(tokens_per_block=32)

    assert list(buffers) == [2]
    (packed_buffer,) = buffers[2]
    assert packed_buffer.role == QSA_SIDE_PLANES
    assert packed_buffer.size == packed + 16
    assert manager.qsa_side_planes_size == packed + 16


def test_qsa_position_buffer_keeps_shared_index_mode_outside_dynamo() -> None:
    calls = []

    class _Impl:
        def get_mem_pool_base_address(self, layer_idx, role, index_mode):
            calls.append((layer_idx, role, index_mode))
            return 0

        def get_page_stride(self, layer_idx, role):
            del layer_idx, role
            return 0

    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager.qsa_position_layer_id = 7
    manager.qsa_side_planes_size = None
    manager.layer_offsets = {7: 2}
    manager.impl = _Impl()
    manager.tokens_per_block = 128

    with pytest.raises(RuntimeError, match="Slot-view page stride mismatch"):
        manager.get_qsa_position_buffer()

    assert len(calls) == 1
    assert calls[0][0] == 2
    assert calls[0][2] is PageIndexMode.SHARED


def _qsa_record_manager(
    records: dict[int, object] | None = None,
    spec_config: MTPDecodingConfig | Eagle3DecodingConfig | None = None,
) -> Qwen4ExpHybridCacheManager:
    """A V2 QSA manager reduced to the speculative records it holds for the indexers of a
    one-layer target, under one-model MTP unless `spec_config` says otherwise."""
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager._qsa_speculative_records = dict(records or {})
    manager.qsa_position_layer_id = 0
    manager.spec_config = spec_config or MTPDecodingConfig(max_draft_len=3)
    manager._pretrained_config = SimpleNamespace(num_hidden_layers=1)
    return manager


def test_qsa_speculative_commit_restores_rejected_side_cache_entries() -> None:
    index_cache = torch.arange(24, dtype=torch.float32).reshape(3, 2, 1, 4)
    position_cache = torch.arange(18, dtype=torch.int32).reshape(3, 2, 3)
    pages = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    within = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    record = QSASpeculativeRecord(
        request_indices=torch.zeros(4, dtype=torch.long),
        token_ordinals=torch.arange(4),
        pages=pages,
        within=within,
        index_values=index_cache[pages, within].clone(),
        index_cache=index_cache,
        position_values=position_cache[pages, within].clone(),
        position_cache=position_cache,
    )
    rejected_index = index_cache[pages[2:], within[2:]].clone()
    rejected_positions = position_cache[pages[2:], within[2:]].clone()
    index_cache[pages, within] = -1
    position_cache[pages, within] = -1

    record.commit(num_accepted_tokens=torch.tensor([2]))

    # Two accepted verification tokens retain their new values; later proposal
    # entries are restored to the snapshot.
    assert torch.all(index_cache[pages[:2], within[:2]] == -1)
    assert torch.all(position_cache[pages[:2], within[:2]] == -1)
    assert torch.equal(index_cache[pages[2:], within[2:]], rejected_index)
    assert torch.equal(position_cache[pages[2:], within[2:]], rejected_positions)


@pytest.mark.parametrize(
    ("sequence_lengths", "num_contexts", "expected"),
    [
        ([8, 1], 1, False),
        ([8, 4], 1, True),
        ([1, 1], 2, False),
        ([4, 1, 3], 1, True),
    ],
)
def test_qsa_speculative_snapshot_state_uses_host_lengths(
    sequence_lengths: list[int],
    num_contexts: int,
    expected: bool,
) -> None:
    metadata = object.__new__(QSAAttentionMetadata)
    metadata._seq_lens = torch.tensor(sequence_lengths, dtype=torch.int32)
    metadata._num_contexts = num_contexts

    metadata._refresh_qsa_speculative_snapshot_state()

    assert metadata.qsa_needs_speculative_snapshot is expected


def test_qsa_ordinary_mixed_batch_skips_speculative_cache_snapshot() -> None:
    indexer = object.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    manager = _qsa_record_manager({0: object()})
    metadata = SimpleNamespace(
        num_contexts=1,
        num_seqs=2,
        num_tokens=2,
        is_cuda_graph=False,
        qsa_needs_speculative_snapshot=False,
        kv_cache_manager=manager,
    )
    empty = torch.empty(0, dtype=torch.long)

    indexer._capture_speculative_cache_state(
        layer_idx=0,
        request_indices=empty,
        pages=empty,
        within=empty,
        index_cache=empty,
        position_cache=empty,
        metadata=metadata,
    )

    assert manager._qsa_speculative_records == {}


def _capture_four_token_verification(
    manager: Qwen4ExpHybridCacheManager, layer_idx: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Have a layer's indexer see one request verify four tokens. Returns the side caches and
    the entries of the four tokens in them."""
    indexer = object.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    metadata = SimpleNamespace(
        num_contexts=0,
        num_seqs=1,
        num_tokens=4,
        num_ctx_tokens=0,
        is_cuda_graph=False,
        qsa_needs_speculative_snapshot=True,
        seq_lens_cuda=torch.tensor([4], dtype=torch.int32),
        kv_cache_manager=manager,
    )
    pages = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    within = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    index_cache = torch.arange(24, dtype=torch.float32).reshape(3, 2, 1, 4)
    position_cache = torch.arange(18, dtype=torch.int32).reshape(3, 2, 3)

    indexer._capture_speculative_cache_state(
        layer_idx=layer_idx,
        request_indices=torch.zeros(4, dtype=torch.long),
        pages=pages,
        within=within,
        index_cache=index_cache,
        position_cache=position_cache,
        metadata=metadata,
    )
    return index_cache, position_cache, pages, within


_MTP_EAGLE_TREE = dict(
    max_draft_len=3, use_dynamic_tree=True, dynamic_tree_max_topK=2, max_total_draft_tokens=6
)


@pytest.mark.parametrize(
    "spec_config",
    [None, MTPDecodingConfig(use_mtp_vanilla=True, **_MTP_EAGLE_TREE)],
    ids=["mtp_eagle", "mtp_vanilla_with_the_tree_option"],
)
def test_qsa_multi_token_generation_captures_speculative_cache_snapshot(
    spec_config: MTPDecodingConfig | None,
) -> None:
    """MTPWorker serves vanilla MTP whatever the tree option says, and has the entries restored."""
    manager = _qsa_record_manager(spec_config=spec_config)

    index_cache, position_cache, pages, within = _capture_four_token_verification(manager, 0)

    record = manager._qsa_speculative_records[0]
    assert record.token_ordinals.tolist() == [0, 1, 2, 3]
    torch.testing.assert_close(record.index_values, index_cache[pages, within])
    torch.testing.assert_close(record.position_values, position_cache[pages, within])


def test_qsa_mixed_batch_restores_each_target_layers_rejected_entries() -> None:
    """A context request and two generation requests have three tokens each in two target
    layers. Each layer gets back the entries of its own rejected tokens, the positions come
    back from the layer that owns them, and the context request's entries stay as written."""
    manager = _qsa_record_manager()
    manager._pretrained_config = SimpleNamespace(num_hidden_layers=2)
    indexer = object.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    metadata = SimpleNamespace(
        num_contexts=1,
        num_seqs=3,
        num_tokens=9,
        num_ctx_tokens=3,
        is_cuda_graph=False,
        qsa_needs_speculative_snapshot=True,
        seq_lens_cuda=torch.tensor([3, 3, 3], dtype=torch.int32),
        kv_cache_manager=manager,
    )
    # Each request has a page of its own: token t of request r is entry [r, t].
    requests = torch.arange(3).repeat_interleave(3)
    ordinals = torch.arange(3).repeat(3)
    position_cache = torch.arange(27, dtype=torch.int32).reshape(3, 3, 3)
    index_caches = [
        torch.arange(36, dtype=torch.float32).reshape(3, 3, 1, 4) + 100 * layer_idx
        for layer_idx in range(2)
    ]
    caches = (*index_caches, position_cache)
    before = [cache.clone() for cache in caches]

    for layer_idx, index_cache in enumerate(index_caches):
        indexer._capture_speculative_cache_state(
            layer_idx=layer_idx,
            request_indices=requests,
            pages=requests,
            within=ordinals,
            index_cache=index_cache,
            position_cache=position_cache,
            metadata=metadata,
        )
        # The layer's forward then writes its entries; the first layer's also writes the positions.
        index_cache.fill_(-1)
        position_cache.fill_(-1)
    for record in manager._qsa_speculative_records.values():
        record.commit(num_accepted_tokens=torch.tensor([1, 1, 2]))

    # The first generation request accepts one token, the second two.
    restored = torch.tensor([[False, False, False], [False, True, True], [False, False, True]])
    for cache, was in zip(caches, before):
        assert torch.equal(cache[restored], was[restored])
        assert torch.all(cache[~restored] == -1)


@pytest.mark.parametrize(
    ("seq_lens", "num_contexts", "use_graph"),
    [
        ([2, 3, 1, 4], 2, False),
        ([4, 4], 0, True),
    ],
    ids=["mixed", "generation-graph"],
)
def test_qsa_speculative_snapshot_takes_the_generation_suffix(
    seq_lens: list[int], num_contexts: int, use_graph: bool
) -> None:
    """The snapshot covers exactly the generation rows, without a host sync in a mixed batch
    and with fresh values on CUDA-graph replay."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    device = "cuda"
    manager = _qsa_record_manager()
    indexer = object.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    num_tokens = sum(seq_lens)
    metadata = SimpleNamespace(
        num_contexts=num_contexts,
        num_seqs=len(seq_lens),
        num_tokens=num_tokens,
        num_ctx_tokens=sum(seq_lens[:num_contexts]),
        is_cuda_graph=use_graph,
        qsa_needs_speculative_snapshot=True,
        seq_lens_cuda=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        kv_cache_manager=manager,
    )
    request_indices = torch.tensor(
        [request for request, length in enumerate(seq_lens) for _ in range(length)],
        dtype=torch.int32,
        device=device,
    )
    tokens = torch.arange(num_tokens, device=device)
    pages, within = tokens // 2, tokens % 2
    num_pages = (num_tokens + 1) // 2
    index_cache = torch.arange(num_pages * 8, dtype=torch.float32, device=device).reshape(
        num_pages, 2, 1, 4
    )
    position_cache = torch.arange(num_pages * 6, dtype=torch.int32, device=device).reshape(
        num_pages, 2, 3
    )

    def capture_snapshot() -> None:
        indexer._capture_speculative_cache_state(
            layer_idx=0,
            request_indices=request_indices,
            pages=pages,
            within=within,
            index_cache=index_cache,
            position_cache=position_cache,
            metadata=metadata,
        )

    capture_snapshot()
    if use_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            capture_snapshot()
        index_cache.add_(1)
        position_cache.add_(1)
        graph.replay()
    else:
        previous_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            capture_snapshot()
        finally:
            torch.cuda.set_sync_debug_mode(previous_mode)

    record = manager._qsa_speculative_records[0]
    generation_rows = request_indices >= num_contexts
    expected_pages, expected_within = pages[generation_rows], within[generation_rows]
    torch.testing.assert_close(record.request_indices, request_indices[generation_rows].long())
    assert record.token_ordinals.tolist() == [
        ordinal for length in seq_lens[num_contexts:] for ordinal in range(length)
    ]
    torch.testing.assert_close(record.pages, expected_pages)
    torch.testing.assert_close(record.within, expected_within)
    torch.testing.assert_close(record.index_values, index_cache[expected_pages, expected_within])
    torch.testing.assert_close(
        record.position_values, position_cache[expected_pages, expected_within]
    )


@pytest.mark.parametrize(
    ("spec_config", "layer_idx"),
    [
        (None, 1),
        (Eagle3DecodingConfig(max_draft_len=3, speculative_model="draft"), 0),
        (MTPDecodingConfig(**_MTP_EAGLE_TREE), 0),
    ],
    ids=["mtp_draft_layer", "eagle3_target_layer", "mtp_eagle_tree_target_layer"],
)
def test_qsa_layer_whose_entries_no_acceptance_restores_takes_no_snapshot(
    spec_config: MTPDecodingConfig | Eagle3DecodingConfig | None, layer_idx: int
) -> None:
    """Acceptance restores rejected entries in the target's layers, under MTPWorker and
    MTPEagleWorker. A verification anywhere else drops the layer's earlier record and holds none."""
    manager = _qsa_record_manager({layer_idx: object()}, spec_config)

    _capture_four_token_verification(manager, layer_idx)

    assert manager._qsa_speculative_records == {}


class _QsaPageConverter:
    def __init__(self, scale: int) -> None:
        self.scale = scale
        self.expansion = 1


class _QsaPageImpl:
    def __init__(self, scale: int) -> None:
        self._scale = scale

    def get_page_index_converter(self, layer_idx, role):
        del layer_idx, role
        return _QsaPageConverter(self._scale)


def _qsa_layout_manager(
    *, sparse_layer_ids, pool_id, scale, num_pools, max_blocks_per_seq
) -> Qwen4ExpHybridCacheManager:
    """A V2 QSA manager reduced to the page layout the metadata reads."""
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager.qsa_sparse_layer_ids = list(sparse_layer_ids)
    manager.layer_offsets = {layer: local for local, layer in enumerate(sparse_layer_ids)}
    manager.qsa_position_layer_id = sparse_layer_ids[0]
    manager.layer_to_pool_mapping_dict = {local: pool_id for local in range(len(sparse_layer_ids))}
    manager.num_attention_op_pools = num_pools
    manager.max_blocks_per_seq = max_blocks_per_seq
    manager.impl = _QsaPageImpl(scale)
    manager.host_kv_cache_block_offsets = torch.zeros(
        (num_pools, 4, 2, max_blocks_per_seq), dtype=torch.int32
    )
    return manager


# Target: two sparse layers in pool 1 at scale 6. Draft: one MTP layer in pool 0 at
# scale 4, a narrower table, and slot numbers the target never uses.
_TARGET_LAYOUT = dict(
    sparse_layer_ids=[3, 7], pool_id=1, scale=6, num_pools=2, max_blocks_per_seq=8
)
_DRAFT_LAYOUT = dict(sparse_layer_ids=[48], pool_id=0, scale=4, num_pools=1, max_blocks_per_seq=4)


def _qsa_metadata_with_draft(
    monkeypatch,
    *,
    mtp_index_share: bool = False,
    draft_layout: dict | None = _DRAFT_LAYOUT,
    draft_manager=None,
):
    """QSA metadata over a target manager and, unless `draft_layout` is None, a separate
    draft manager (`draft_manager` replaces the one `draft_layout` describes)."""
    monkeypatch.setattr(TrtllmAttentionMetadata, "__post_init__", lambda self: None)
    metadata = object.__new__(QSAAttentionMetadata)
    metadata.kv_cache_manager = _qsa_layout_manager(**_TARGET_LAYOUT)
    if draft_manager is None and draft_layout is not None:
        draft_manager = _qsa_layout_manager(**draft_layout)
    metadata.draft_kv_cache_manager = draft_manager
    metadata.sparse_metadata_params = QSASparseMetadataParams(
        token_topk=8, compress_ratio=4, mtp_index_share=mtp_index_share
    )
    metadata.max_num_sequences = 4
    metadata.max_num_tokens = 16
    metadata.draft_replay_swapped_attrs = {}
    metadata.__post_init__()
    return metadata


def _set_qsa_offsets(metadata, num_seqs: int, generation: int):
    """Write fresh target and draft attention offsets; return the raw slots each
    manager's table must decode to."""
    slots = []
    for layout, base in ((_TARGET_LAYOUT, 0), (_DRAFT_LAYOUT, 1000)):
        width = layout["max_blocks_per_seq"]
        table = torch.arange(num_seqs * width, dtype=torch.int32, device="cuda")
        table = table.reshape(num_seqs, width) + base + 100 * generation
        table[:, -1] = -1
        # V2 offsets: the key role of the layer's pool holds slot * scale, unallocated
        # entries stay -1, and every other pool and role is noise.
        offsets = torch.full(
            (layout["num_pools"], num_seqs, 2, width), 7777, dtype=torch.int32, device="cuda"
        )
        offsets[layout["pool_id"], :, 0, :] = torch.where(table < 0, table, table * layout["scale"])
        slots.append(table)
        if layout is _TARGET_LAYOUT:
            metadata.kv_cache_block_offsets = offsets
        else:
            metadata.draft_kv_cache_block_offsets = offsets
    return slots


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_draft_block_table_exists_only_for_a_separate_draft_manager(monkeypatch) -> None:
    metadata = _qsa_metadata_with_draft(monkeypatch)

    # Each table is sized, and its pool and page scale taken, from its own manager.
    assert metadata.qsa_block_table.shape == (4, _TARGET_LAYOUT["max_blocks_per_seq"])
    assert metadata.qsa_draft_block_table.shape == (4, _DRAFT_LAYOUT["max_blocks_per_seq"])
    assert metadata.qsa_draft_block_table.data_ptr() != metadata.qsa_block_table.data_ptr()
    assert (metadata._qsa_attention_pool_id, metadata._qsa_page_index_scale) == (1, 6)
    assert (metadata._qsa_draft_attention_pool_id, metadata._qsa_draft_page_index_scale) == (0, 4)

    target_only = _qsa_metadata_with_draft(monkeypatch, draft_layout=None)
    assert target_only.qsa_draft_block_table is None
    assert target_only.prepare_for_draft_forward() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("kind", ("not_qsa", "no_local_layer"))
def test_qsa_draft_table_needs_a_qsa_draft_manager_with_local_layers(monkeypatch, kind) -> None:
    if kind == "not_qsa":
        draft_manager = SimpleNamespace(qsa_position_layer_id=0)
    else:
        draft_manager = _qsa_layout_manager(**_DRAFT_LAYOUT)
        draft_manager.qsa_position_layer_id = None
    metadata = _qsa_metadata_with_draft(monkeypatch, draft_manager=draft_manager)
    metadata._seq_lens = torch.ones(2, dtype=torch.int32)

    assert metadata.qsa_draft_block_table is None
    # The target's own manager is bound, as outside a draft loop, and the hook and the
    # refresh both leave the target bindings alone.
    metadata.prepare_for_draft_forward()
    metadata._refresh_qsa_draft_block_table()
    assert metadata.draft_replay_swapped_attrs == {}
    assert (metadata._qsa_attention_pool_id, metadata._qsa_page_index_scale) == (1, 6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "draft_layout, slots",
    (
        (dict(_DRAFT_LAYOUT, sparse_layer_ids=[48, 49, 50]), 3),  # draft wider than target
        (_DRAFT_LAYOUT, 2),  # target wider than draft
        (None, 2),  # no separate draft manager
    ),
    ids=("draft_wider", "target_wider", "no_draft"),
)
def test_qsa_shared_topk_slots_cover_the_wider_manager(monkeypatch, draft_layout, slots) -> None:
    """The shared selection buffers are addressed by whichever manager is bound."""
    metadata = _qsa_metadata_with_draft(
        monkeypatch, mtp_index_share=True, draft_layout=draft_layout
    )

    assert metadata.qsa_shared_topk_indices.shape[0] == slots
    assert metadata.qsa_shared_topk_visible_blocks.shape[0] == slots


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_draft_forward_addresses_the_draft_manager_pages(monkeypatch) -> None:
    """prepare() decodes both tables; the draft swap makes `qsa_block_table` the draft one
    and the restore puts the target's table, pool and scale back."""
    num_seqs = 3
    metadata = _qsa_metadata_with_draft(monkeypatch)
    metadata._seq_lens = torch.ones(num_seqs, dtype=torch.int32)
    target_slots, draft_slots = _set_qsa_offsets(metadata, num_seqs, generation=0)
    target_table = metadata.qsa_block_table

    metadata._refresh_qsa_block_table()
    metadata._refresh_qsa_draft_block_table()
    torch.testing.assert_close(target_table[:num_seqs], target_slots)
    torch.testing.assert_close(metadata.qsa_draft_block_table[:num_seqs], draft_slots)

    draft_manager = metadata.draft_kv_cache_manager
    saved = prepare_attn_metadata_for_draft_replay(metadata, draft_manager)
    assert saved is not None
    assert metadata.kv_cache_manager is draft_manager
    assert metadata.qsa_block_table is metadata.qsa_draft_block_table
    # Every operand of the table refresh is the draft manager's while swapped, so a
    # refresh rebuilds the draft table and leaves the target's alone.
    metadata._refresh_qsa_block_table()
    torch.testing.assert_close(metadata.qsa_block_table[:num_seqs], draft_slots)
    torch.testing.assert_close(target_table[:num_seqs], target_slots)

    restore_attn_metadata_after_draft_replay(metadata, saved)
    assert metadata.kv_cache_manager is not draft_manager
    assert metadata.qsa_block_table is target_table
    assert (metadata._qsa_attention_pool_id, metadata._qsa_page_index_scale) == (1, 6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_prepare_decodes_the_target_and_the_draft_table(monkeypatch) -> None:
    """`prepare()` is what refreshes both tables before every step and replay: a second
    generation of offsets reaches the target table and the draft table through it."""
    num_seqs = 3
    metadata = _qsa_metadata_with_draft(monkeypatch)
    metadata._seq_lens = torch.ones(num_seqs, dtype=torch.int32)
    # The parent's prepare and the row mapping are not under test here.
    monkeypatch.setattr(TrtllmAttentionMetadata, "prepare", lambda self: None)
    monkeypatch.setattr(QSAAttentionMetadata, "_refresh_qsa_token_mapping", lambda self: None)
    monkeypatch.setattr(
        QSAAttentionMetadata, "_refresh_qsa_speculative_snapshot_state", lambda self: None
    )
    for generation in (0, 1):
        target_slots, draft_slots = _set_qsa_offsets(metadata, num_seqs, generation)
        metadata.prepare()
        torch.testing.assert_close(metadata.qsa_block_table[:num_seqs], target_slots)
        torch.testing.assert_close(metadata.qsa_draft_block_table[:num_seqs], draft_slots)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_draft_forward_refuses_an_unswapped_manager(monkeypatch) -> None:
    metadata = _qsa_metadata_with_draft(monkeypatch)

    with pytest.raises(RuntimeError, match="draft KV cache manager"):
        metadata.prepare_for_draft_forward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_draft_table_replays_the_refreshed_draft_pages(monkeypatch) -> None:
    """A graph captured across the draft swap reads each table by address: the trunk
    segment the target table, the draft segment the draft one, and a refresh outside
    capture (as prepare() does before every replay) is what the replay sees."""
    num_seqs = 3
    metadata = _qsa_metadata_with_draft(monkeypatch)
    metadata._seq_lens = torch.ones(num_seqs, dtype=torch.int32)
    _set_qsa_offsets(metadata, num_seqs, generation=0)
    metadata._refresh_qsa_block_table()
    metadata._refresh_qsa_draft_block_table()
    draft_manager = metadata.draft_kv_cache_manager
    target_seen = torch.zeros_like(metadata.qsa_block_table[:num_seqs])
    draft_seen = torch.zeros_like(metadata.qsa_draft_block_table[:num_seqs])

    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        target_seen.copy_(metadata.qsa_block_table[:num_seqs])
        saved = prepare_attn_metadata_for_draft_replay(metadata, draft_manager)
        draft_seen.copy_(metadata.qsa_block_table[:num_seqs])
        restore_attn_metadata_after_draft_replay(metadata, saved)

    target_slots, draft_slots = _set_qsa_offsets(metadata, num_seqs, generation=1)
    metadata._refresh_qsa_block_table()
    metadata._refresh_qsa_draft_block_table()
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(target_seen, target_slots)
    torch.testing.assert_close(draft_seen, draft_slots)


def _steady_qsa_manager(*, layout: dict, base_slot: int) -> Any:
    """A V2 QSA manager supporting real ``batch_block_table_key`` and counted block-offset copies."""
    manager: Any = _qsa_layout_manager(**layout)
    manager.num_pools = layout["num_pools"]
    manager.max_batch_size = 4
    manager.max_seq_len = layout["max_blocks_per_seq"] * 64
    manager.tokens_per_block = 64
    manager.enable_swa_scratch_reuse = False
    manager.enable_block_reuse = False
    manager.max_beam_width = 1
    manager.max_attention_window_vec = [manager.max_seq_len]
    manager._use_per_layer_page_tables = False
    manager._sparse_kv_offload = None
    manager.kv_cache_map = {rid: SimpleNamespace(num_blocks=2) for rid in range(4)}
    manager.index_mapper = SimpleNamespace(get_index=lambda rid: rid)
    manager.copy_calls = 0

    def set_slots(generation: int, *, num_blocks: int = 2) -> torch.Tensor:
        width = layout["max_blocks_per_seq"]
        raw = torch.full((4, width), -1, dtype=torch.int32)
        for rid in range(4):
            manager.kv_cache_map[rid].num_blocks = num_blocks
            for blk in range(num_blocks):
                raw[rid, blk] = base_slot + 100 * generation + rid * 10 + blk
        manager.host_kv_cache_block_offsets.fill_(7777)
        scaled = torch.where(raw < 0, raw, raw * layout["scale"])
        manager.host_kv_cache_block_offsets[layout["pool_id"], :, 0, :] = scaled
        # Also write pool 0 key role so batch_block_table_key observes page changes on pool 0/1.
        manager.host_kv_cache_block_offsets[0, :, 0, :] = scaled
        return raw.cuda()

    def copy_batch_block_offsets(
        dst_tensor: torch.Tensor,
        request_ids,
        beam_width: int,
        num_context: int,
        num_seqs: int,
        max_blocks=None,
    ) -> None:
        del beam_width, num_context
        manager.copy_calls += 1
        cols = slice(None) if max_blocks is None else slice(0, max_blocks)
        for idx, rid in enumerate(request_ids[:num_seqs]):
            dst_tensor[:, idx, :, cols].copy_(
                manager.host_kv_cache_block_offsets[:, rid, :, cols], non_blocking=True
            )

    manager.set_slots = set_slots
    manager.copy_batch_block_offsets = copy_batch_block_offsets
    return manager


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_steady_decode_step_gating_and_block_table_skip(monkeypatch) -> None:
    """``QSAAttentionMetadata`` enables ``supports_steady_decode_step`` by default, skips
    target/draft block-offset copies and QSA unscale kernels while ``batch_block_table_key``
    is unchanged, and refreshes only the changed manager (or both on admission)."""
    from tensorrt_llm._torch.attention.backends.interface import KVCacheParams

    target_mgr = _steady_qsa_manager(layout=_TARGET_LAYOUT, base_slot=10)
    draft_mgr = _steady_qsa_manager(layout=_DRAFT_LAYOUT, base_slot=500)
    target_slots0 = target_mgr.set_slots(generation=0, num_blocks=2)
    draft_slots0 = draft_mgr.set_slots(generation=0, num_blocks=2)

    num_seqs = 3
    seq_lens = torch.tensor([4, 4, 4], dtype=torch.int32)
    metadata = QSAAttentionMetadata(
        max_num_requests=4,
        max_num_tokens=16,
        kv_cache_manager=target_mgr,
        draft_kv_cache_manager=draft_mgr,
        sparse_metadata_params=QSASparseMetadataParams(token_topk=8, compress_ratio=4),
        is_spec_decoding_enabled=True,
        num_contexts=0,
        seq_lens=seq_lens,
        request_ids=[0, 1, 2],
        prompt_lens=[16, 20, 24],
        kv_cache_params=KVCacheParams(
            use_cache=True,
            num_cached_tokens_per_seq=[32, 40, 48],
            num_extra_kv_tokens=3,
        ),
    )
    metadata.mamba_metadata = False

    assert metadata.supports_steady_decode_step is True

    class _CustomPrepareSubclass(QSAAttentionMetadata):
        def prepare(self) -> None:
            super().prepare()

    sub = object.__new__(_CustomPrepareSubclass)
    sub.__dict__.update(metadata.__dict__)
    assert sub.supports_steady_decode_step is False

    unscale_calls = {"target": 0, "draft": 0, "map": 0}
    orig_target_refresh = QSAAttentionMetadata._refresh_qsa_block_table
    orig_draft_refresh = QSAAttentionMetadata._refresh_qsa_draft_block_table
    orig_map_refresh = QSAAttentionMetadata._refresh_qsa_token_mapping

    def counted_target(self):
        unscale_calls["target"] += 1
        return orig_target_refresh(self)

    def counted_draft(self):
        unscale_calls["draft"] += 1
        return orig_draft_refresh(self)

    def counted_map(self):
        unscale_calls["map"] += 1
        return orig_map_refresh(self)

    monkeypatch.setattr(QSAAttentionMetadata, "_refresh_qsa_block_table", counted_target)
    monkeypatch.setattr(QSAAttentionMetadata, "_refresh_qsa_draft_block_table", counted_draft)
    monkeypatch.setattr(QSAAttentionMetadata, "_refresh_qsa_token_mapping", counted_map)

    # Step 0: full prepare() + key_prepared_block_offsets() (as SteadyMtpPrepare.record_batch runs).
    metadata.prepare()
    assert metadata._prepared_full_block_offsets is True
    metadata.key_prepared_block_offsets()
    assert metadata._steady_block_table_keys[0] is not None
    assert metadata._steady_block_table_keys[1] is not None
    torch.testing.assert_close(metadata.qsa_block_table[:num_seqs], target_slots0[:num_seqs])
    torch.testing.assert_close(metadata.qsa_draft_block_table[:num_seqs], draft_slots0[:num_seqs])
    assert (target_mgr.copy_calls, draft_mgr.copy_calls) == (1, 1)
    assert unscale_calls == {"target": 1, "draft": 1, "map": 1}

    # Step 1 (eager steady): unchanged block keys -> zero block-offset copies and zero unscales;
    # eager metadata still refreshes token mapping from staged kv_lens_cuda.
    next_kv = [38, 46, 54]
    metadata.kv_lens_cuda[:num_seqs].copy_(torch.tensor(next_kv, dtype=torch.int32, device="cuda"))
    metadata.prepare_steady_decode_step(next_kv)
    assert (target_mgr.copy_calls, draft_mgr.copy_calls) == (1, 1)
    assert unscale_calls == {"target": 1, "draft": 1, "map": 2}
    torch.testing.assert_close(
        metadata.qsa_sequence_lengths[:12],
        torch.tensor([38] * 4 + [46] * 4 + [54] * 4, dtype=torch.int32, device="cuda"),
    )

    # Step 2: target allocates a 3rd block while draft stays unchanged -> only target refreshes.
    target_slots1 = target_mgr.set_slots(generation=1, num_blocks=3)
    next_kv2 = [42, 50, 58]
    metadata.kv_lens_cuda[:num_seqs].copy_(torch.tensor(next_kv2, dtype=torch.int32, device="cuda"))
    metadata.prepare_steady_decode_step(next_kv2)
    assert (target_mgr.copy_calls, draft_mgr.copy_calls) == (2, 1)
    assert unscale_calls == {"target": 2, "draft": 1, "map": 3}
    torch.testing.assert_close(metadata.qsa_block_table[:num_seqs], target_slots1[:num_seqs])
    torch.testing.assert_close(metadata.qsa_draft_block_table[:num_seqs], draft_slots0[:num_seqs])

    # Step 3: draft allocates a 3rd block while target stays unchanged -> only draft refreshes.
    draft_slots1 = draft_mgr.set_slots(generation=1, num_blocks=3)
    next_kv3 = [45, 53, 61]
    metadata.kv_lens_cuda[:num_seqs].copy_(torch.tensor(next_kv3, dtype=torch.int32, device="cuda"))
    metadata.prepare_steady_decode_step(next_kv3)
    assert (target_mgr.copy_calls, draft_mgr.copy_calls) == (2, 2)
    assert unscale_calls == {"target": 2, "draft": 2, "map": 4}
    torch.testing.assert_close(metadata.qsa_draft_block_table[:num_seqs], draft_slots1[:num_seqs])

    # Step 4: admission (prompt_lens provided) forces a fresh copy + unscale even on identical keys.
    metadata.prepare_steady_decode_step(next_kv3, prompt_lens=[12, 14, 18])
    assert (target_mgr.copy_calls, draft_mgr.copy_calls) == (3, 3)
    assert unscale_calls == {"target": 3, "draft": 3, "map": 5}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_steady_decode_step_skips_mapping_only_for_captured_prologue_shape(monkeypatch) -> None:
    """When a decode prologue is captured in a CUDA graph on ``graph_md``,
    ``prepare_steady_decode_step`` skips the host-launched token mapping for that exact
    ``(num_seqs, num_tokens)`` shape and the replayed graph produces bitwise-identical QSA
    mapping tensors to full ``prepare()`` + prologue."""
    from tensorrt_llm._torch.attention.backends.interface import Buffers, KVCacheParams
    from tensorrt_llm._torch.attention.backends.sparse.qsa.kernels import (
        triton_qsa_generation_token_mapping,
    )

    def prologue(
        preparer, call_inputs, *, enable_spec_decode: bool, runtime_draft_len: int
    ) -> bool:
        assert enable_spec_decode and runtime_draft_len > 0
        assert not preparer._config.disable_overlap_scheduler
        md = call_inputs["attn_metadata"]
        p = call_inputs["position_ids"]
        n_seqs, n_toks = md.num_seqs, md.num_tokens
        p[:, :, :n_toks] += preparer._buffers.previous_pos_id_offsets_cuda[:n_toks]
        md.kv_lens_cuda[:n_seqs] += preparer._buffers.previous_kv_lens_offsets_cuda[:n_seqs]
        triton_qsa_generation_token_mapping(
            kv_lens=md.kv_lens_cuda[:n_seqs],
            seq_lens=md.seq_lens_cuda[:n_seqs],
            request_indices=md.qsa_req_idx_per_token,
            logical_positions=md.qsa_logical_positions,
            sequence_lengths=md.qsa_sequence_lengths,
            visible_blocks=md.qsa_visible_blocks,
            num_rows=n_toks,
            compress_ratio=md.sparse_metadata_params.compress_ratio,
        )
        if torch.cuda.is_current_stream_capturing() and md.is_cuda_graph:
            md._qsa_prologue_captured_shapes.add((n_seqs, n_toks))
        return True

    target_mgr = _steady_qsa_manager(layout=_TARGET_LAYOUT, base_slot=20)
    draft_mgr = _steady_qsa_manager(layout=_DRAFT_LAYOUT, base_slot=700)
    target_mgr.set_slots(generation=0, num_blocks=2)
    draft_mgr.set_slots(generation=0, num_blocks=2)

    num_seqs, draft_len = 2, 3
    num_tokens = num_seqs * (1 + draft_len)
    base_md = QSAAttentionMetadata(
        max_num_requests=4,
        max_num_tokens=16,
        kv_cache_manager=target_mgr,
        draft_kv_cache_manager=draft_mgr,
        sparse_metadata_params=QSASparseMetadataParams(token_topk=8, compress_ratio=4),
        is_spec_decoding_enabled=True,
        num_contexts=0,
        seq_lens=torch.tensor([4, 4], dtype=torch.int32),
        request_ids=[0, 1],
        prompt_lens=[16, 20],
        kv_cache_params=KVCacheParams(
            use_cache=True,
            num_cached_tokens_per_seq=[28, 36],
            num_extra_kv_tokens=3,
        ),
    )
    base_md.mamba_metadata = False
    graph_md = base_md.create_cuda_graph_metadata(num_seqs, False, draft_len, buffers=Buffers())
    assert graph_md.is_cuda_graph is True
    assert graph_md._qsa_prologue_captured_shapes == set()
    assert graph_md._qsa_prologue_captured_shapes is not base_md._qsa_prologue_captured_shapes

    graph_md.request_ids = [0, 1]
    graph_md.prompt_lens = [16, 20]
    setattr(graph_md, "num_chunked_ctx_requests", 0)
    graph_md.kv_cache_params = KVCacheParams(
        use_cache=True,
        num_cached_tokens_per_seq=[28, 36],
        num_extra_kv_tokens=3,
    )
    graph_md.prepare()
    graph_md.key_prepared_block_offsets()

    pos = (
        torch.arange(num_tokens, dtype=torch.int32, device="cuda")
        .view(1, 1, num_tokens)
        .repeat(3, 1, 1)
    )
    input_ids = torch.zeros(num_tokens, dtype=torch.int32, device="cuda")
    pos_off = torch.tensor([-1, -1, -1, -1, 0, 0, 0, 0], dtype=torch.int32, device="cuda")
    kv_off = torch.tensor([-1, 0], dtype=torch.int32, device="cuda")
    preparer = SimpleNamespace(
        _config=SimpleNamespace(disable_overlap_scheduler=False),
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        _buffers=SimpleNamespace(
            previous_pos_id_offsets_cuda=pos_off,
            previous_kv_lens_offsets_cuda=kv_off,
        ),
    )
    inputs = {"attn_metadata": graph_md, "position_ids": pos, "input_ids": input_ids}

    # Warmup outside capture does NOT mark the shape captured.
    assert prologue(preparer, inputs, enable_spec_decode=True, runtime_draft_len=draft_len) is True
    assert graph_md._qsa_prologue_captured_shapes == set()

    # Capture records (num_seqs, num_tokens) on graph_md (and prepare() preserves it).
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):
        with torch.cuda.graph(graph, stream=side):
            assert (
                prologue(preparer, inputs, enable_spec_decode=True, runtime_draft_len=draft_len)
                is True
            )
    torch.cuda.current_stream().wait_stream(side)
    assert graph_md._qsa_prologue_captured_shapes == {(num_seqs, num_tokens)}
    assert base_md._qsa_prologue_captured_shapes == set()

    graph_md.prepare()
    graph_md.key_prepared_block_offsets()
    assert graph_md._qsa_prologue_captured_shapes == {(num_seqs, num_tokens)}

    map_calls = []
    orig_map = QSAAttentionMetadata._refresh_qsa_token_mapping
    monkeypatch.setattr(
        QSAAttentionMetadata,
        "_refresh_qsa_token_mapping",
        lambda self: (map_calls.append(1), orig_map(self))[1],
    )

    # Steady step at captured shape skips host token mapping, then graph replay writes exact mapping.
    staged_kv = [44, 56]
    pos_init = torch.arange(100, 100 + num_tokens, dtype=torch.int32, device="cuda")
    pos.copy_(pos_init.view(1, 1, num_tokens).expand(3, 1, num_tokens))
    pos_off.copy_(torch.tensor([-2, -2, -2, -2, -1, -1, -1, -1], dtype=torch.int32, device="cuda"))
    kv_off.copy_(torch.tensor([-2, -1], dtype=torch.int32, device="cuda"))
    graph_md.kv_lens_cuda[:num_seqs].copy_(
        torch.tensor(staged_kv, dtype=torch.int32, device="cuda")
    )
    # Poison mapping buffers beforehand to prove node [0] of the graph overwrites all four.
    graph_md.qsa_req_idx_per_token.fill_(-99)
    graph_md.qsa_logical_positions.fill_(-99)
    graph_md.qsa_sequence_lengths.fill_(-99)
    graph_md.qsa_visible_blocks.fill_(-99)

    graph_md.prepare_steady_decode_step(staged_kv)
    assert map_calls == []
    graph.replay()
    torch.cuda.synchronize()

    actual = (
        graph_md.qsa_req_idx_per_token[:num_tokens].clone(),
        graph_md.qsa_logical_positions[:num_tokens].clone(),
        graph_md.qsa_sequence_lengths[:num_tokens].clone(),
        graph_md.qsa_visible_blocks[:num_tokens].clone(),
        pos.clone(),
    )

    # Reference: full prepare() + eager prologue on the exact same pre-replay state.
    ref_pos = pos_init.view(1, 1, num_tokens).repeat(3, 1, 1)
    graph_md.kv_cache_params = KVCacheParams(
        use_cache=True,
        num_cached_tokens_per_seq=[staged_kv[0] - 4, staged_kv[1] - 4],
        num_extra_kv_tokens=3,
    )
    graph_md.prepare()
    assert len(map_calls) == 1
    assert (
        prologue(
            preparer,
            {"attn_metadata": graph_md, "position_ids": ref_pos, "input_ids": input_ids},
            enable_spec_decode=True,
            runtime_draft_len=draft_len,
        )
        is True
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(actual[0], graph_md.qsa_req_idx_per_token[:num_tokens])
    torch.testing.assert_close(actual[1], graph_md.qsa_logical_positions[:num_tokens])
    torch.testing.assert_close(actual[2], graph_md.qsa_sequence_lengths[:num_tokens])
    torch.testing.assert_close(actual[3], graph_md.qsa_visible_blocks[:num_tokens])
    torch.testing.assert_close(actual[4], ref_pos)


def test_qsa_advance_spec_decode_step_mapping_and_final_skip() -> None:
    """``advance_spec_decode_step`` fuses ``kv_lens_cuda += 1`` with the 1-token QSA mapping when
    ``refresh_mapping=True``, and advances only ``kv_lens_cuda`` when ``refresh_mapping=False``."""
    from tensorrt_llm._torch.attention.backends.interface import KVCacheParams

    target_mgr = _steady_qsa_manager(layout=_TARGET_LAYOUT, base_slot=10)
    target_mgr.set_slots(generation=0, num_blocks=2)
    num_seqs = 3
    md = QSAAttentionMetadata(
        max_num_requests=4,
        max_num_tokens=16,
        kv_cache_manager=target_mgr,
        sparse_metadata_params=QSASparseMetadataParams(token_topk=8, compress_ratio=4),
        is_spec_decoding_enabled=True,
        num_contexts=0,
        seq_lens=torch.ones(num_seqs, dtype=torch.int32),
        request_ids=[0, 1, 2],
        prompt_lens=[16, 20, 24],
        kv_cache_params=KVCacheParams(
            use_cache=True,
            num_cached_tokens_per_seq=[31, 39, 47],
            num_extra_kv_tokens=0,
        ),
    )
    md.mamba_metadata = False
    md.prepare()
    # Initial kv_lens_cuda is [32, 40, 48].
    md.advance_spec_decode_step(num_seqs, refresh_mapping=True)
    torch.cuda.synchronize()
    torch.testing.assert_close(
        md.kv_lens_cuda[:num_seqs], torch.tensor([33, 41, 49], dtype=torch.int32, device="cuda")
    )
    torch.testing.assert_close(
        md.qsa_logical_positions[:num_seqs],
        torch.tensor([32, 40, 48], dtype=torch.int64, device="cuda"),
    )
    torch.testing.assert_close(
        md.qsa_sequence_lengths[:num_seqs],
        torch.tensor([33, 41, 49], dtype=torch.int32, device="cuda"),
    )
    torch.testing.assert_close(
        md.qsa_visible_blocks[:num_seqs],
        torch.tensor([33 // 4, 41 // 4, 49 // 4], dtype=torch.int32, device="cuda"),
    )

    # Final draft step (`refresh_mapping=False`): increments `kv_lens_cuda` without rewriting mapping.
    md.qsa_sequence_lengths[:num_seqs].fill_(-77)
    md.advance_spec_decode_step(num_seqs, refresh_mapping=False)
    torch.cuda.synchronize()
    torch.testing.assert_close(
        md.kv_lens_cuda[:num_seqs], torch.tensor([34, 42, 50], dtype=torch.int32, device="cuda")
    )
    torch.testing.assert_close(
        md.qsa_sequence_lengths[:num_seqs],
        torch.tensor([-77, -77, -77], dtype=torch.int32, device="cuda"),
    )
