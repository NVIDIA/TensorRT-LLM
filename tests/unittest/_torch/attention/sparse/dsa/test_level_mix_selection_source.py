# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The selection source of the least-recently-selected level policy on the DSA two-level read path.

``LevelMixBatch.gather_rows`` counts, where it gathers the rows every layer selected, the blocks each generation
row selected, while the reader carries a ``DsaSelectionSource``; the source reads the counters. The fixture and
the metadata of ``test_level_mix_read.py`` are used: a real native manager with two GPU levels, the real reader,
and what ``LevelMixBatch`` reads of a prepared metadata.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa
from tensorrt_llm._torch.kv_cache_compression.level_policy.dsa_selection import DsaSelectionSource

from .test_level_mix_read import (  # noqa: F401  (two_levels is a fixture)
    TOKENS,
    TOPK,
    _attention,
    _forward_args,
    _metadata,
    _selection,
    two_levels,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _batch(request_ids):
    return SimpleNamespace(
        generation_requests=[SimpleNamespace(py_request_id=request_id) for request_id in request_ids]
    )


def test_selected_blocks_of_generation_rows(two_levels, monkeypatch):
    state = two_levels
    source = DsaSelectionSource(state.reader)
    try:
        request_ids = [9, 7, 8]
        rows_per_request = 2
        rng = np.random.default_rng(7)
        expected = {request: set() for request in request_ids}
        expected_counts = None  # [request, block]: the selected KV positions that fell into the block
        # As in the executor: the metadata is created and the forward runs in inference mode (the counters are
        # inference tensors); the policy reads them from the executor loop, outside it.
        with torch.inference_mode():
            metadata = _metadata(state, request_ids, 0, rows_per_request, monkeypatch)
            batch = metadata.level_mix
            counts = batch._selection_counts
            assert counts.is_inference() and counts.shape == batch.block_table.shape and int(counts.sum()) == 0
            for layer in (0, 3):  # every layer's selection is counted
                topk = np.stack(
                    [
                        _selection(rng, state.kv_lens[request], count=24 + 5 * row)
                        for request in request_ids
                        for row in range(rows_per_request)
                    ]
                )
                if expected_counts is None:
                    expected_counts = np.zeros(tuple(counts.shape), dtype=np.int64)
                for query, row in enumerate(topk):
                    expected[request_ids[query // rows_per_request]].update(
                        int(token) // TOKENS for token in row if token >= 0
                    )
                    np.add.at(expected_counts[query // rows_per_request], row[row >= 0] // TOKENS, 1)
                batch.gather_rows(_attention(layer), metadata, torch.from_numpy(topk).cuda(), _forward_args(), True)
        assert not torch.is_inference_mode_enabled()
        # The device counters: per (request, block) how many selected KV positions fell into the block, over
        # both layers and both query rows of the request.
        assert np.array_equal(counts.cpu().numpy(), expected_counts) and int(expected_counts.sum()) > 0
        source.on_generation_step(_batch(request_ids))
        selected = source.selected_blocks(_batch(request_ids))
        assert {request: set(blocks) for request, blocks in selected.items()} == expected
        assert all(blocks == sorted(blocks) for blocks in selected.values())
        # The read zeroes the counters: nothing selected since.
        assert int(counts.sum()) == 0
        source.on_generation_step(_batch(request_ids))
        assert source.selected_blocks(_batch(request_ids)) == {request: [] for request in request_ids}

        # The rows of prefill are not counted.
        context = _metadata(state, [7], 1, 3, monkeypatch)
        topk = np.stack([_selection(rng, state.kv_lens[7], count=16) for _ in range(3)])
        context.level_mix.gather_rows(_attention(0), context, torch.from_numpy(topk).cuda(), _forward_args(), False)
        assert int(context.level_mix._selection_counts.sum()) == 0

        # Every metadata (one per CUDA graph) has counters of its own; a read sums them.
        other = _metadata(state, [8, 9], 0, 1, monkeypatch)
        first = np.stack([_selection(rng, state.kv_lens[request], count=8) for request in (8, 9)])
        second = np.stack([_selection(rng, state.kv_lens[request], count=8) for request in (8, 9)])
        other.level_mix.gather_rows(_attention(0), other, torch.from_numpy(first).cuda(), _forward_args(), True)
        again = _metadata(state, [8, 9], 0, 1, monkeypatch)
        again.level_mix.gather_rows(_attention(0), again, torch.from_numpy(second).cuda(), _forward_args(), True)
        source.on_generation_step(_batch([8, 9]))
        per_request = source.selection_counts(_batch([8, 9]))  # what a counting policy asks
        for row, request in enumerate((8, 9)):
            tokens = np.concatenate([first[row], second[row]])
            per_block = np.bincount(tokens[tokens >= 0] // TOKENS, minlength=per_request[request].size)
            assert np.array_equal(per_request[request], per_block), request

        # When the order of the generation rows changed between two reads, the counts cannot be told apart
        # and are dropped.
        other.level_mix.gather_rows(_attention(0), other, torch.from_numpy(first).cuda(), _forward_args(), True)
        source.on_generation_step(_batch([8, 9]))
        source.on_generation_step(_batch([9, 8]))
        dropped = source.dropped_reads
        assert source.selected_blocks(_batch([9, 8])) == {}
        assert source.dropped_reads == dropped + 1 and int(other.level_mix._selection_counts.sum()) == 0
    finally:
        source.release()
    # Without a source the read path counts nothing and allocates nothing, and nothing wraps it from outside.
    assert getattr(state.reader, "selection_source", None) is None
    assert other.level_mix._selection_counts is None  # the release dropped the counters of the live states
    plain = _metadata(state, [7], 0, 1, monkeypatch)
    assert plain.level_mix._selection_counts is None
    topk = torch.from_numpy(_selection(np.random.default_rng(1), state.kv_lens[7], TOPK)[None]).cuda()
    plain.level_mix.gather_rows(_attention(0), plain, topk, _forward_args(), True)
    assert not hasattr(lm_dsa.LevelMixBatch.gather_rows, "_selection_tap")
    assert lm_dsa.LevelMixBatch.gather_rows.__qualname__ == "LevelMixBatch.gather_rows"


def test_the_counting_is_replayed_by_a_cuda_graph(two_levels, monkeypatch):
    """The counting is fixed-shape tensor work on buffers allocated before the capture: a captured graph adds
    the selection of every replay."""
    state = two_levels
    source = DsaSelectionSource(state.reader)
    try:
        metadata = _metadata(state, [7], 0, 1, monkeypatch, check=False)
        batch = metadata.level_mix
        rng = np.random.default_rng(11)
        topk = torch.from_numpy(_selection(rng, state.kv_lens[7], TOPK)[None]).cuda()
        selection = topk.clone()
        # Outside the graph first (as the warm-up does), then captured.
        batch.gather_rows(_attention(0), metadata, selection, _forward_args(), True)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            batch.gather_rows(_attention(0), metadata, selection, _forward_args(), True)
        batch._selection_counts.zero_()
        seen = set()
        for _ in range(3):
            new = _selection(rng, state.kv_lens[7], TOPK)
            seen.update(int(token) // TOKENS for token in new if token >= 0)
            selection.copy_(torch.from_numpy(new[None]).cuda())
            graph.replay()
        torch.cuda.synchronize()
        source.on_generation_step(_batch([7]))
        assert set(source.selected_blocks(_batch([7]))[7]) == seen
    finally:
        source.release()
