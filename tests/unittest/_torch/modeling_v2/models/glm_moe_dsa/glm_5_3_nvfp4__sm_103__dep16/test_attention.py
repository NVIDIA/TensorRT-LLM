# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check packed requests, cache addressing and score dispatch without launching CUDA."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_3.attention import TOPK
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_3_nvfp4__sm_103__dep16 import (
    attention,
)

pytestmark = pytest.mark.cpu_only


def test_ragged_cache_append_and_read_use_each_requests_table(monkeypatch):
    md = SimpleNamespace(
        num_seqs=3,
        seq_lens_cuda=torch.tensor([3, 2, 1], dtype=torch.int32),
        kv_lens_cuda=torch.tensor([67, 129, 64], dtype=torch.int32),
    )
    owner = torch.tensor([0, 0, 0, 1, 1, 2])
    table = torch.tensor([[3, 4, 5], [0, 2, 6], [1, 7, 8]], dtype=torch.int32)
    positions = attention._cache_positions(md, owner)
    assert positions.tolist() == [64, 65, 66, 127, 128, 63]
    dst = attention._physical_rows(table, owner, positions, 3, 2)
    assert dst.tolist() == [896, 897, 898, 575, 1280, 383]
    # The same logical token is on a different physical page for each request.
    selected = torch.tensor([[2, 65], [2, 65]], dtype=torch.int32)
    expected = torch.tensor([[706, 897], [130, 513]], dtype=torch.int32)
    remap = Mock(return_value=expected)
    monkeypatch.setattr(torch.ops.trtllm, "convert_req_index_to_global", remap, raising=False)
    assert attention._physical_rows(table, torch.tensor([0, 1]), selected, 3, 2) is expected
    req, source, positions, block, topk, stride, layer_offset = remap.call_args.args
    assert req.dtype == torch.int32 and req.tolist() == [0, 1]
    assert source is table and positions is selected
    assert (block, topk, stride, layer_offset) == (64, 2, 192, 2)


def test_context_prefixes_include_cached_tokens(monkeypatch):
    md = SimpleNamespace(
        num_contexts=2,
        seq_lens=torch.tensor([3, 1, 6]),
        kv_lens_runtime=torch.tensor([2700, 5000, 9100]),
    )
    q = torch.arange(16).reshape(4, 4)
    lengths = torch.tensor([2698, 2699, 2700, 5000])
    pieces = []

    def prefix(q, weights, cache, md, ends, first_key, nkeys):
        pieces.append((first_key, nkeys, ends.tolist()))
        return q[:, :1]

    monkeypatch.setattr(attention, "_context_prefix", prefix)
    actual = attention._context_rows(q, q, None, md, lengths)
    assert torch.equal(actual, q[:, :1])
    assert pieces == [(0, 2700, [2698, 2699, 2700]), (2700, 5000, [5000])]


@pytest.mark.parametrize("batch,width", [(7, 8), (12, 6)])
def test_measured_decode_shapes_use_the_matching_schedule(monkeypatch, batch, width):
    rows = batch * width
    table = torch.arange((batch + 1) * 4).view(batch + 1, 4)
    md = SimpleNamespace(
        num_contexts=1,
        num_generations=batch,
        num_seqs=batch + 1,
        use_cute_dsl_paged_mqa_logits=True,
        is_ragged_verify=False,
        in_mtp_draft_loop=False,
        dsl_expand_factor=2,
        dsl_atom=4,
        get_indexer_max_seq_len=lambda: 4096,
        kv_lens_cuda=torch.arange(batch + 1) + 2050,
        kv_lens_expanded_cuda=torch.empty(batch * 2),
        indexer_k_cache_block_offsets=table,
        block_table_expanded=table[1:].repeat_interleave(2, 0),
        scheduler_metadata_buffer=torch.empty(4),
        scheduler_metadata_buffer_expanded=torch.empty(5),
        radix_aux_indices=None,
        radix_aux_logits=None,
    )
    q = torch.empty(rows, 32, 128, dtype=torch.float8_e4m3fn)
    weights = torch.empty(rows, 32)
    scores = torch.empty(rows, 256)
    four = Mock(return_value=scores)
    six = Mock(return_value=scores)
    monkeypatch.setattr(attention, "mtp7_paged_scores", four)
    monkeypatch.setattr(torch.ops.trtllm, "cute_dsl_fp8_paged_mqa_logits", six, raising=False)
    topk = Mock(return_value=torch.empty(rows, TOPK, dtype=torch.int32))
    monkeypatch.setattr(attention, "select_decode_scores", topk)
    selection = attention._generation_rows(q, weights, None, md, None, None)
    args = (four if width == 8 else six).call_args.args
    if width == 8:
        assert args[0] is q and args[4] is md.block_table_expanded
        assert args[5] is md.scheduler_metadata_buffer_expanded
        six.assert_not_called()
    else:
        assert args[0].shape == (batch, 6, 32, 128)
        assert torch.equal(args[4], table[1:]) and args[5] is md.scheduler_metadata_buffer
        four.assert_not_called()
    assert topk.call_args.args[0] is scores and topk.return_value is selection
    assert topk.call_args.args[2:4] == (width, 4096)
    assert torch.equal(topk.call_args.args[1], md.kv_lens_cuda[1:])


def test_mixed_context_skip_and_draft_acceptance(monkeypatch):
    # Two context rows and two verifier lanes of unequal sizes. Each lane keeps
    # its own accepted row for the next draft call.
    owners = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 2])
    ends = torch.tensor([4, 5, 30, 31, 32, 80, 81, 82, 83], dtype=torch.int32)
    rows = torch.arange(9).view(-1, 1).float()
    md = SimpleNamespace(
        num_ctx_tokens=2,
        num_contexts=1,
        num_seqs=3,
        num_generations=2,
        seq_lens_cuda=torch.tensor([2, 3, 4]),
        mtp_num_accepted=torch.tensor([0, 1, 3]),
        skip_indexer_for_ctx_reqs=True,
        skip_indexer_for_gen_reqs=False,
        in_mtp_draft_loop=True,
        indexer_skip_topk=False,
        topk_indices_buffer=torch.tensor([[100], [101]]),
        shared_topk_indices=torch.zeros(9, 1, dtype=torch.long),
        kv_cache_manager=SimpleNamespace(get_indexer_k_cache_buffers=lambda i: None),
    )
    monkeypatch.setattr(attention, "_scatter_index_keys", Mock())
    monkeypatch.setattr(attention, "_index_queries", lambda idx, x, *args: (x, x))

    def select(q, weights, cache, md, causal_ends, row_owners):
        assert torch.equal(row_owners, owners[2:])
        assert torch.equal(causal_ends, ends[2:])
        return q.long() + 200

    monkeypatch.setattr(attention, "_generation_rows", select)
    ids = attention._select(78, None, rows, rows, None, ends - 1, owners, md, None)
    assert ids[:, 0].tolist() == [100, 101, 202, 203, 204, 205, 206, 207, 208]
    assert md.shared_topk_indices[:3, 0].tolist() == [101, 202, 207]

    md.indexer_skip_topk = True
    ids = attention._select(78, None, rows, rows, None, ends - 1, owners, md, None)
    assert ids[:, 0].tolist() == [100, 101, 202, 202, 202, 207, 207, 207, 207]


def test_draft_crosses_prepared_prefix_into_its_own_reserved_pages():
    # The target prepared two verifier rows for request zero. The MTP draft
    # now has one query per request; the second request crosses a page edge.
    md = SimpleNamespace(
        in_mtp_draft_loop=True,
        num_tokens=2,
        num_seqs=2,
        req_idx_per_token=torch.tensor([0, 0, 1, 1]),
        block_table=torch.tensor([[3, -1], [1, -1]]),
        indexer_k_cache_block_offsets=torch.tensor([[15, 35], [5, 45]]),
        kv_cache_manager=SimpleNamespace(indexer_k_cache_page_scale=5),
        seq_lens_cuda=torch.tensor([1, 1], dtype=torch.int32),
        kv_lens_cuda=torch.tensor([63, 65], dtype=torch.int32),
    )
    owners, table = attention._request_pages(md)
    assert owners.tolist() == [0, 1]
    assert table.tolist() == [[3, 7], [1, 9]]
    positions = attention._cache_positions(md, owners)
    assert attention._physical_rows(table, owners, positions, 2, 1).tolist() == [510, 1216]
    md.in_mtp_draft_loop = False
    owners, table = attention._request_pages(md)
    assert table is md.block_table and owners.tolist() == [0, 0]
