# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Large CSA2 decode batches select from the scorer's block maxima with the masked TopK's results."""

from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.attention.backends.sparse.csa2 import block_select
from tensorrt_llm._torch.attention.backends.sparse.csa2 import indexer as csa2_indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2 import metadata as csa2_metadata
from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout, CSA2Params

from ._utils import _paged_decode_batch, _replay_paged_decode


def _tie_only(old, new, scores):
    """Rows of two increasing selections differ only by entries scoring the new k-th score."""
    for row in (old != new).any(1).nonzero().flatten().tolist():
        a = set(old[row][old[row] >= 0].tolist())
        b = set(new[row][new[row] >= 0].tolist())
        kth = scores[row, sorted(b)].min()
        assert bool((scores[row, sorted(a ^ b)] == kth).all()), f"row {row} differs beyond ties"


def _block_scores(logits, valid, visible):
    """Masked 8-position block maxima with the newest visible block pinned, as published."""
    width = logits.shape[1]
    columns = torch.arange(width, device=logits.device)
    ok = (columns[None, :] < visible[:, None]) & valid[:, columns // 64]
    masked = F.pad(logits.masked_fill(~ok, -torch.inf), (0, -width % 8), value=-torch.inf)
    blocks = masked.view(logits.shape[0], -1, 8).amax(-1)
    newest = ((visible - 1) // 8).clamp_min(0)
    return blocks.scatter(1, newest[:, None].long(), torch.inf)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="CSA2 block selection requires SM100, SM103 or SM107",
)
@pytest.mark.parametrize("next_n, graph_width", [(4, 0), (6, 0), (4, 1 << 17), (4, 1 << 20)])
@torch.inference_mode()
def test_block_select_matches_topk_decode(monkeypatch, next_n, graph_width):
    if graph_width and torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("SM103 mid-batch graph dispatch requires SM103")
    torch.manual_seed(4401 + next_n)
    # The 128K graph hits the native 64-row boundary. At 1M, use a batch above the CuTe minimum.
    batch = _paged_decode_batch(next_n, (4100, 1000), requests=16 if graph_width == 1 << 17 else 20)
    metadata, state, visible = batch.metadata, batch.state, batch.visible
    rows, width = batch.rows, batch.width
    native_launches = []
    if graph_width:
        # A graph can reserve a long context while the current visible rows are short.
        metadata.csa2_global_max_positions[0] = graph_width
        op = torch.ops.trtllm.csa2_block_select_sm103

        def record_native(logits, maxima, valid, visible, output, published, *args):
            native_launches.append((tuple(logits.shape), published is not None))
            return op(logits, maxima, valid, visible, output, published, *args)

        monkeypatch.setattr(torch.ops.trtllm, "csa2_block_select_sm103", record_native)
    options = CSA2Params(layout=batch.layout, enable_heuristic_topk=True)
    source, consumer = (CSA2Indexer(batch.layout, i, 32, 128, options) for i in (0, 1))
    # A FULL layer without a publication, block-selecting at this batch size too.
    plain_layout = CSA2Layout((1,), (0,), (0,), None, index_topk=512)
    plain = CSA2Indexer(
        plain_layout, 0, 32, 128, CSA2Params(layout=plain_layout, enable_heuristic_topk=True)
    )
    monkeypatch.setattr(csa2_metadata, "BLOCK_SELECT_FULL_MIN_ROWS", 1)
    scored = {}
    paged = source._paged_mqa_logits

    def keep_logits(*args, **kwargs):
        scored["split_heads"] = metadata.csa2_indexer_split_heads
        logits = paged(*args, **kwargs)
        scored["logits"] = logits[:, :width].clone()
        return logits

    monkeypatch.setattr(source, "_paged_mqa_logits", keep_logits)
    launched = []
    kernel = csa2_indexer.block_select_
    monkeypatch.setattr(
        csa2_indexer, "block_select_", lambda *a, **kw: launched.append(1) or kernel(*a, **kw)
    )

    def forward():
        metadata._csa2_forward_serial = getattr(metadata, "_csa2_forward_serial", 0) + 1
        selected = source(state, 0, rows)
        return selected, consumer(state, 0, rows), plain(state, 0, rows)

    def outputs_of_metadata():
        return (
            metadata.csa2_candidates[0],
            metadata.csa2_candidate_blocks[0],
            metadata.csa2_candidate_counts[0],
        )

    def outputs(result):
        return [t.clone() for t in (*result, *outputs_of_metadata(), scored["logits"])]

    min_rows = csa2_metadata.BLOCK_SELECT_SOURCE_MIN_ROWS

    def run(block_select):
        # A row bound above the batch keeps the plain scorer and the masked TopK.
        monkeypatch.setattr(
            csa2_metadata, "BLOCK_SELECT_SOURCE_MIN_ROWS", min_rows if block_select else 1 << 30
        )
        for _ in range(2):
            result = forward()
        assert scored["split_heads"] == (32 if next_n == 6 or block_select else 0)
        torch.cuda.synchronize()
        return outputs(result)

    def check(old, new):
        selected, chosen, full, published, blocks, counts, logits = new
        valid = metadata.csa2_indexer_valid_pages[:, : -(-width // 64)]
        # Both paths score every visible, backed position with DeepGEMM's bits.
        columns = torch.arange(width, device="cuda")
        seen = (columns[None, :] < visible[:, None]) & valid[:, columns // 64]
        assert torch.equal(
            logits[:, :width][seen].view(torch.int32), old[6][:, :width][seen].view(torch.int32)
        )
        _tie_only(old[0], selected, logits)
        _tie_only(old[2], full, logits)
        # Publications agree up to ties of the last selected block's score; consumers of rows
        # with equal publications select the same positions.
        same = (old[3] == published).all(1)
        if not bool(same.all()):
            scores = _block_scores(logits, valid, visible)
            _tie_only(old[3][~same][:, ::8] // 8, published[~same][:, ::8] // 8, scores[~same])
        assert torch.equal(old[1][same], chosen[same])
        assert torch.equal(old[4][same], blocks[same]) and torch.equal(old[5][same], counts[same])

    old = run(False)
    assert not launched
    new = run(True)
    assert len(launched) == 4
    if graph_width == 1 << 17:
        assert native_launches == [((64, graph_width), True), ((64, graph_width), False)] * 2
    elif graph_width == 1 << 20:
        assert native_launches == [((80, graph_width), False)] * 2
    check(old, new)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        # Eager forwards publish into new tensors: keep the graph's own.
        captured = (*forward(), *outputs_of_metadata(), scored["logits"])

    def check_replay():
        replayed = [t.clone() for t in captured]
        check(run(False), replayed)

    _replay_paged_decode(batch, graph, check_replay)


def test_block_select_dispatch_uses_tensor_device(monkeypatch):
    sm103, sm100 = torch.device("cuda:0"), torch.device("cuda:1")
    monkeypatch.setattr(torch.ops.trtllm, "csa2_block_select_sm103", object(), raising=False)
    monkeypatch.setattr(block_select, "sm103_indexer_supported", lambda device: device != sm100)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device: (10, 0 if device == sm100 else 3)
    )
    # At this width a non-publishing selector requires its native implementation.
    args = (512, 786440, 512, 0)
    assert csa2_metadata.block_select_batch(*args, device=sm103)
    assert not csa2_metadata.block_select_batch(*args, device=sm100)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="Native CSA2 BlockSelect requires SM103",
)
@pytest.mark.parametrize(
    "rows,width,publish_k",
    [(64, 131061, 2048), (192, 16421, 0), (1024, 4133, 0)],
    ids=["mid-slim-publication", "mid-radix", "high-l02"],
)
@torch.inference_mode()
def test_sm103_block_select_exact_with_fallback(monkeypatch, rows, width, publish_k):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import (
        DISABLE_SM103_INDEXER_ENV,
    )

    device = torch.device("cuda")
    monkeypatch.delenv(DISABLE_SM103_INDEXER_ENV, raising=False)
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    assert block_select.sm103_block_select_supported(rows, width, 512, publish_k, device)
    native_op = Mock(wraps=torch.ops.trtllm.csa2_block_select_sm103)
    monkeypatch.setattr(torch.ops.trtllm, "csa2_block_select_sm103", native_op)

    padded = -(-width // 128) * 128
    columns = torch.arange(padded, dtype=torch.int32, device=device)
    # Differences of a few FP32 ULPs (all round to the same BF16 value), with ties.
    scores = (0x3F800000 + (columns * 3) % 719).view(torch.float32)
    storage = scores.repeat(rows, 1)
    storage[1, :] = -0.0
    storage[1, 1::2] = 0.0
    storage[2, :] = (columns % 23).view(torch.float32)
    logits = storage[:, :width]
    valid = torch.ones((rows, padded // 64), dtype=torch.bool, device=device)
    valid[:, 3::7] = False
    valid[0, (width - 1) // 64] = False  # Included in the publication by its pin.
    visible = torch.full((rows,), width, dtype=torch.int32, device=device)
    visible[1:5] = torch.tensor([1701, 1563, 117, 0], dtype=torch.int32, device=device)

    def masks_and_maxima():
        backed = (columns < visible[:, None]) & valid[:, columns // 64]
        maxima = storage.masked_fill(~backed, -torch.inf).reshape(rows, -1, 32).amax(-1)
        return backed, maxima

    backed, maxima = masks_and_maxima()
    output = torch.empty((rows, 512), dtype=torch.int32, device=device)
    publication = None
    if publish_k:
        publication = (
            torch.empty((rows, 8 * publish_k), dtype=torch.int32, device=device),
            torch.empty((rows, publish_k), dtype=torch.int32, device=device),
            torch.empty(rows, dtype=torch.int32, device=device),
        )
    results = (output, *publication) if publication is not None else (output,)

    def launch(*, expect_native=True):
        native_op.reset_mock()
        block_select.block_select_(logits, maxima, valid, visible, output, publication, publish_k)
        if expect_native:
            native_op.assert_called_once()
        else:
            native_op.assert_not_called()

    def check_exact():
        native = [t.clone() for t in results]
        with monkeypatch.context() as patch:
            patch.setenv(DISABLE_SM103_INDEXER_ENV, "1")
            launch(expect_native=False)  # A fallback layer overwrites the same buffers.
        for actual, expected in zip(results, native):
            assert torch.equal(actual, expected)
        launch()  # A native layer can immediately reuse the fallback buffers.
        for actual, expected in zip(results, native):
            assert torch.equal(actual, expected)
        # Independent flat FP32 oracle with stable lowest-index ties.
        for row in range(5):
            live = columns[backed[row]]
            order = torch.argsort(storage[row, live], descending=True, stable=True)
            selected = live[order[:512]].sort().values
            assert torch.equal(output[row], F.pad(selected, (0, 512 - selected.numel()), value=-1))
        if publication is not None:
            positions, ids, counts = publication
            assert torch.equal(counts, (positions >= 0).sum(1))
            assert ids[0, counts[0].sub(1) // 8] == (int(visible[0]) - 1) // 8

    launch()
    check_exact()
    if publish_k:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        visible[0] -= 91
        backed, updated_maxima = masks_and_maxima()
        maxima.copy_(updated_maxima)
        graph.replay()
        check_exact()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="Native CSA2 BlockSelect requires SM103",
)
@torch.inference_mode()
def test_sm103_block_select_coarse_visible_tail():
    device = "cuda"
    width = (1 << 18) + 1  # The last visible position starts a new 128-position group.
    storage = torch.full((1, width + 127), -torch.inf, dtype=torch.float32, device=device)
    logits = storage[:, :width]
    logits.zero_()
    logits[0, -1] = 1.0
    maxima = storage.view(1, -1, 32).amax(-1)
    valid = torch.ones((1, -(-width // 64)), dtype=torch.bool, device=device)
    visible = torch.full((1,), width, dtype=torch.int32, device=device)
    output = torch.empty((1, 512), dtype=torch.int32, device=device)
    positions = torch.empty((1, 2048 * 8), dtype=torch.int32, device=device)
    ids = torch.empty((1, 2048), dtype=torch.int32, device=device)
    counts = torch.empty_like(visible)

    torch.ops.trtllm.csa2_block_select_sm103(
        logits, maxima, valid, visible, output, positions, ids, counts, False
    )

    # The last position wins outright. Ties fill the remaining slots from the front.
    expected = torch.arange(512, dtype=torch.int32, device=device)
    expected[-1] = width - 1
    assert torch.equal(output[0], expected)
    expected_ids = torch.arange(2048, dtype=torch.int32, device=device)
    expected_ids[-1] = (width - 1) // 8
    assert torch.equal(ids[0], expected_ids)
    expected_positions = torch.arange(2048 * 8, dtype=torch.int32, device=device)
    expected_positions[-8] = width - 1
    expected_positions[-7:] = -1
    assert torch.equal(positions[0], expected_positions)
    assert counts.item() == 2048 * 8 - 7


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="Native CSA2 BlockSelect requires SM103",
)
@torch.inference_mode()
def test_sm103_block_select_zero_publication_budget(monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import (
        DISABLE_SM103_INDEXER_ENV,
    )

    monkeypatch.delenv(DISABLE_SM103_INDEXER_ENV, raising=False)
    native_op = Mock(wraps=torch.ops.trtllm.csa2_block_select_sm103)
    monkeypatch.setattr(torch.ops.trtllm, "csa2_block_select_sm103", native_op)
    rows, width, device = 64, 512, "cuda"
    logits = torch.zeros((rows, width), dtype=torch.float32, device=device)
    maxima = logits.view(rows, -1, 32).amax(-1)
    valid = torch.ones((rows, width // 64), dtype=torch.bool, device=device)
    visible = torch.full((rows,), width, dtype=torch.int32, device=device)
    output = torch.empty((rows, 512), dtype=torch.int32, device=device)
    publication = (
        torch.full((rows, width), -7, dtype=torch.int32, device=device),
        torch.full((rows, width // 8), -7, dtype=torch.int32, device=device),
        torch.full((rows,), -7, dtype=torch.int32, device=device),
    )

    block_select.block_select_(
        logits, maxima, valid, visible, output, publication, publish_blocks=0
    )

    native_op.assert_called_once()
    assert all(torch.all(tensor == -7) for tensor in publication)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tensor validation")
def test_sm103_block_select_rejects_overlapping_output_rows():
    if not hasattr(torch.ops.trtllm, "csa2_block_select_sm103"):
        pytest.skip("Native CSA2 BlockSelect op unavailable")
    device = "cuda"
    logits = torch.empty((2, 64), dtype=torch.float32, device=device)
    maxima = torch.empty((2, 4), dtype=torch.float32, device=device)
    valid = torch.empty((2, 1), dtype=torch.bool, device=device)
    visible = torch.empty(2, dtype=torch.int32, device=device)
    output, positions, ids = (
        torch.empty((2, width), dtype=torch.int32, device=device) for width in (512, 64, 8)
    )
    counts = torch.empty_like(visible)
    select = torch.ops.trtllm.csa2_block_select_sm103
    for out, published, sparse_ids in (
        (output[:1].expand_as(output), positions, ids),
        (output, positions[:1].expand_as(positions), ids),
        (output, positions, ids.as_strided(ids.shape, (4, 1))),
    ):
        with pytest.raises(RuntimeError, match="unsupported .* geometry"):
            select(logits, maxima, valid, visible, out, published, sparse_ids, counts, False)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="Native CSA2 StageCD requires SM103",
)
@pytest.mark.parametrize("rows", [512, 513])
@torch.inference_mode()
def test_sm103_stagecd_pdl_preserves_staging_bytes(rows):
    assert torch.ops.trtllm.csa2_indexer_sm103_supported()
    device = torch.device("cuda")
    capacity = 160
    # Zero FP8 payload with unit scales, plus a real SWA and main descriptor.
    swa = torch.zeros((1, 528), dtype=torch.uint8, device=device)
    swa[:, 512:] = 127
    main = torch.zeros((1, 288), dtype=torch.uint8, device=device)
    main[:, 256:] = 0x38
    swa_slots = torch.zeros((rows, 128), dtype=torch.int64, device=device)
    desc = torch.full((rows, capacity), -1, dtype=torch.int32, device=device)
    desc[:, 0], desc[:, 128] = 1 << 30, 0
    tags = torch.full_like(desc, -1)
    own = torch.zeros(rows, dtype=torch.int32, device=device)
    primary = torch.empty((rows, 128, 512), dtype=torch.float8_e4m3fn, device=device)
    extra = torch.empty((rows, 32, 512), dtype=torch.float8_e4m3fn, device=device)
    counter = torch.empty(1, dtype=torch.int32, device=device)
    scale = torch.ones(1, dtype=torch.float32, device=device)
    staged = torch.zeros(2, dtype=torch.float32, device=device)
    bmm1, bmm2 = torch.empty_like(staged), torch.empty_like(scale)

    def launch(pdl):
        torch.ops.trtllm.csa2_stage_dequant_sm103(
            swa,
            main,
            swa_slots,
            desc,
            tags,
            own,
            primary,
            extra,
            counter,
            scale,
            staged,
            scale,
            scale,
            bmm1,
            bmm2,
            rows,
            128,
            capacity,
            0,
            0.125,
            False,
            pdl,
            pdl,
        )

    stage_rows = (primary[:, 0].view(torch.uint8), extra[:, 0].view(torch.uint8))
    launch(False)
    baseline = [t.clone() for t in (*stage_rows, counter, staged, bmm1, bmm2)]
    assert all(torch.count_nonzero(t).item() == 0 for t in baseline[:2])
    launch(True)
    for tensor in stage_rows:
        tensor.fill_(0x7F)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch(True)
        consumed = tuple(t.clone() for t in (*stage_rows, counter, staged, bmm1, bmm2))
    graph.replay()
    for actual, expected in zip(consumed, baseline):
        assert torch.equal(actual, expected)
