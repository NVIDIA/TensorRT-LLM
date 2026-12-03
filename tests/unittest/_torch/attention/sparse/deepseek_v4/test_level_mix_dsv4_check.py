# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix, DeepSeek-V4: the check mode (``TRTLLM_KV_LEVEL_MIX_CHECK=1``) compares bytes.

Before, the check mode only asked that every selected compressed row HAS a source in exactly one GPU level. A row
read from the right level but the wrong slot, or through a page table of the device that is a step stale, passed
(``requests-to-read-path.md`` R4). Now a sample of the rows each gather hands to attention is read again through
the request's own native page tables (the level-0 row, or the dequantized record) and compared byte for byte.

The fixture of ``test_level_mix_dsv4.py`` is used (a real native manager with two GPU levels and the DeepSeek-V4
record codec, three requests with known bytes). Every test of that file that prepares a metadata runs with the
check on, so the positive case is covered there for ratio-4 and ratio-128 layers, generation and prefill; here:
what the check counts and says, and the wrong reads it must catch.
"""

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import level_mix as lm
from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa

from .test_level_mix_dsv4 import (  # noqa: F401  (two_levels is a fixture)
    CSA,
    HCA,
    RATIOS,
    ROWS,
    TOPK,
    _attention,
    _forward_args,
    _global_indices,
    _metadata,
    _selection,
    two_levels,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@pytest.fixture(autouse=True)
def _convert_read(monkeypatch):
    monkeypatch.setenv("TRTLLM_KV_LEVEL_MIX_READ", "convert")


def _gather(metadata, layer, topk, requests, input_type=AttentionInputType.generation_only):
    local = torch.from_numpy(topk).cuda()
    metadata.level_mix.gather_rows(
        _attention(layer),
        metadata,
        local,
        torch.tensor(requests, dtype=torch.int32, device="cuda"),
        _global_indices(topk),
        _forward_args(input_type),
    )
    if not torch.cuda.is_current_stream_capturing():
        torch.cuda.synchronize()


def _rows_of_block(block, layer, count=8):
    """A selection of ``count`` compressed rows that all lie in one block."""
    rows = ROWS[RATIOS[layer]]
    topk = np.full((1, TOPK), -1, dtype=np.int32)
    count = min(count, rows)
    topk[0, :count] = block * rows + np.arange(count)
    return topk


def test_check_mode_compares_rows_and_counts_them(two_levels, monkeypatch):
    state = two_levels
    lm_dsa._logged_once.clear()
    lines = []
    monkeypatch.setattr(lm_dsa.logger, "info", lambda message: lines.append(message))
    metadata = _metadata(state, [9, 7, 8], 0, monkeypatch)
    batch = metadata.level_mix
    assert batch.check and batch.read_counts()["check_rows"] == 0
    # What the check covers and what it does not is said once, when the check is on.
    (line,) = [line for line in lines if "Level-mix check" in line]
    assert "NOT covered: generation steps replayed from a CUDA graph" in line and "byte for byte" in line
    rng = np.random.default_rng(3)
    compared = 0
    for layer in (CSA[0], HCA[0]):
        topk = np.stack(
            [
                _selection(rng, length, min(40, length), TOPK)
                for length in (state.compressed_len(request, layer) for request in (9, 7, 8))
            ]
        )
        _gather(metadata, layer, topk, [0, 1, 2])
        compared += min(lm.CHECK_SAMPLE_ROWS, int((topk >= 0).sum()))
        assert batch.read_counts()["check_rows"] == compared
    assert batch.read_counts()["check_captured_calls"] == 0
    # Prefill rows (query rows that share a scratch row) are compared the same way.
    context = _metadata(state, [7, 8], 2, monkeypatch)
    layer = CSA[1]
    topk = np.stack([_selection(rng, state.compressed_len(request, layer), 30, TOPK) for request in (7, 8)])
    _gather(context, layer, topk, [0, 1], AttentionInputType.context_only)
    assert context.level_mix.read_counts()["check_rows"] == lm.CHECK_SAMPLE_ROWS
    # A gather that is being captured into a CUDA graph cannot be checked: it is counted, and its replays
    # (which run no Python) are what the log line names as not covered.
    graph_metadata = _metadata(state, [7], 0, monkeypatch)
    topk = _rows_of_block(1, CSA[0])
    _gather(graph_metadata, CSA[0], topk, [0])  # eagerly first: the scratch exists before the capture
    local = torch.from_numpy(topk).cuda()
    requests = torch.zeros(1, dtype=torch.int32, device="cuda")
    global_indices = _global_indices(topk)
    forward_args = _forward_args(AttentionInputType.generation_only)
    cuda_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cuda_graph):
        graph_metadata.level_mix.gather_rows(
            _attention(CSA[0]), graph_metadata, local, requests, global_indices, forward_args
        )
    cuda_graph.replay()  # a replay runs no Python: nothing is compared, nothing is counted
    torch.cuda.synchronize()
    counts = graph_metadata.level_mix.read_counts()
    assert counts["check_rows"] == 8 and counts["check_captured_calls"] == 1
    # Without the check nothing is compared and the counters are not reported.
    plain = _metadata(state, [7], 0, monkeypatch, check=False)
    _gather(plain, CSA[0], topk, [0])
    assert "check_rows" not in plain.level_mix.read_counts()


@pytest.mark.parametrize("layer", [CSA[0], HCA[0]])
def test_a_row_from_the_wrong_slot_of_the_read_in_place_level_is_caught(two_levels, monkeypatch, layer):
    """The device's read-in-place table names another slot of the same level (a stale table): every selected
    row still HAS a source in exactly one level, so only the byte comparison can tell."""
    state = two_levels
    levels = state.level_of_block(7)
    in_level1 = [block for block, (level, _) in enumerate(levels) if level == 1]
    assert len(in_level1) >= 2
    block, other = in_level1[0], in_level1[1]
    metadata = _metadata(state, [7], 0, monkeypatch)
    _gather(metadata, layer, _rows_of_block(block, layer), [0])  # the right table: clean
    metadata.level_mix.block_table[0, block] = int(metadata.level_mix.block_table[0, other])
    with pytest.raises(
        RuntimeError,
        match=rf"compressed row {block * ROWS[RATIOS[layer]]} of request 7 .*block {block}.*differs from the record "
        rf"of read-in-place slot {levels[block][1]} read through the request's own page tables",
    ):
        _gather(metadata, layer, _rows_of_block(block, layer), [0])


@pytest.mark.parametrize("layer", [CSA[0], HCA[0]])
def test_a_row_from_the_wrong_level_0_page_is_caught(two_levels, monkeypatch, layer):
    state = two_levels
    levels = state.level_of_block(9)  # request 9: every block is in level 0
    in_level0 = [block for block, (level, _) in enumerate(levels) if level == 0]
    assert len(in_level0) >= 2
    block, other = in_level0[0], in_level0[1]
    metadata = _metadata(state, [9], 0, monkeypatch)
    _gather(metadata, layer, _rows_of_block(block, layer), [0])
    table = metadata.compress_block_tables[RATIOS[layer]]
    table[0, block] = int(table[0, other])
    with pytest.raises(RuntimeError, match=rf"request 9 .*block {block}.*differs from the row of level-0 slot"):
        _gather(metadata, layer, _rows_of_block(block, layer), [0])


def test_a_row_of_another_request_is_caught(two_levels, monkeypatch):
    """The query row is attributed to the wrong batch row: it reads another request's (valid) row."""
    state = two_levels
    layer = CSA[0]
    metadata = _metadata(state, [9, 8], 0, monkeypatch)
    # Batch row 0 is request 9; give its table the pages of request 8 (batch row 1).
    table = metadata.compress_block_tables[RATIOS[layer]]
    level1 = metadata.level_mix.block_table
    table[0], level1[0] = table[1].clone(), level1[1].clone()
    with pytest.raises(RuntimeError, match="Level-mix check: .*request 9 .*differs from"):
        _gather(metadata, layer, _rows_of_block(0, layer), [0])
