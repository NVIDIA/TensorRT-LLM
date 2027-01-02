# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 indexer contracts, candidate selection, native kernels and runtime workflows."""

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.attention.backends.sparse.csa2.compressor import CSA2CompressionBatch
from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import (
    _HAS_SPARSE_MQA_LOGITS,
    CSA2Indexer,
    full_prefill_workspace_bytes,
    prewarm_full_prefill_topk,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import (
    CSA2ForwardState,
    CSA2Layout,
    CSA2Params,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
    pack_rows,
    read_index_rows,
    unpack_rows,
    write_packed_index_rows,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import (
    DISABLE_SM103_INDEXER_ENV,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
from tensorrt_llm._torch.modules.top_k import TopK, TopKImplementation
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping

from ._utils import _plan_indexer, _prediction_reference, _run_indexer, _run_modes, _selection_state

skip_pre_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="This test requires Blackwell or newer",
)


def _reference_select_candidate_positions(
    scores: torch.Tensor,
    visible_lengths: torch.Tensor,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Return bounded candidate positions [queries, blocks * block_size], int64.

    Scores are float32 [queries, positions]. Unreachable positions are masked
    before block reduction. The newest visible block is always retained, as
    required by the trained hierarchical indexer. Invalid slots contain -1.
    """
    if scores.ndim != 2 or visible_lengths.shape != scores.shape[:1]:
        raise ValueError("Candidate scores and visible lengths must have matching query rows")
    if topk_blocks <= 0 or block_size <= 0:
        raise ValueError("Candidate block count and size must be positive")
    width = scores.shape[-1]
    positions = torch.arange(width, device=scores.device)
    reachable = positions[None, :] < visible_lengths[:, None]
    scores = scores.masked_fill(~reachable, -torch.inf)
    padded = F.pad(scores, (0, -width % block_size), value=-torch.inf)
    blocks = padded.reshape(scores.shape[0], padded.shape[-1] // block_size, block_size).amax(-1)
    block_ids = torch.arange(blocks.shape[-1], device=scores.device)
    latest = (visible_lengths - 1) // block_size
    blocks = blocks.masked_fill(block_ids[None, :] == latest[:, None], torch.inf)
    values, selected = blocks.topk(min(topk_blocks, blocks.shape[-1]), dim=-1, sorted=False)
    candidates = selected[:, :, None] * block_size + torch.arange(block_size, device=scores.device)
    valid = (values[:, :, None] > -torch.inf) & (candidates < visible_lengths[:, None, None])
    valid &= candidates < width
    return torch.where(valid, candidates, -1).flatten(1)


def _reference_index_scores(
    q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Rectified indexer scores with already-scaled per-head weights.

    Q is [queries, heads, dim], K is [positions, dim] or
    [queries, candidates, dim], weights is [queries, heads]. The gathered-K
    form bounds Reindex work by candidate count, independently of context size.
    """
    if k.ndim == 2:
        dots = torch.einsum("qhd,kd->qhk", q, k)
    elif k.ndim == 3:
        dots = torch.einsum("qhd,qkd->qhk", q, k)
    else:
        raise ValueError("Indexer keys must be shared or gathered per query")
    return (dots.relu() * weights.unsqueeze(-1)).sum(1).float()


def _prepared_indexer(heads=32, topk=32):
    return CSA2Indexer(CSA2Layout((1,), (0,), (0,), index_topk=topk), 0, heads, 128)


def _sparse_kernels_available():
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 10
        and _HAS_SPARSE_MQA_LOGITS
    )


def _canonical(indices):
    """Selections in ascending order with -1 last; the indexer keeps TopK order."""
    sentinel = torch.iinfo(torch.int32).max
    ordered = torch.where(indices < 0, sentinel, indices).sort(-1).values
    return torch.where(ordered == sentinel, -1, ordered)


@pytest.mark.cpu_only
@pytest.mark.parametrize("layer_idx", [0, 1])
def test_projection_free_lifecycle(layer_idx):
    layout = CSA2Layout((1, 1), (0,), (0, 1), index_topk=32)
    indexer = CSA2Indexer(layout, layer_idx, 32, 128)
    assert isinstance(indexer, Indexer)
    assert CSA2Indexer._call_mqa_logits is Indexer._call_mqa_logits
    assert CSA2Indexer._call_paged_mqa_logits is Indexer._call_paged_mqa_logits
    assert isinstance(indexer.top_k, TopK)
    assert list(indexer.parameters()) == []
    assert indexer.rotary_emb is None
    assert indexer.wq_b is indexer.wk is indexer.weights_proj is indexer.k_norm is None
    indexer.cache_derived_state()
    indexer.post_load_weights()
    with pytest.raises(RuntimeError, match="forward_prepared"):
        indexer.pre_indexer_proj(None, None, None)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_fp4", [False, True])
def test_prepared_default_row_local(use_fp4):
    indexer = _prepared_indexer()
    indexer.use_fp4 = use_fp4
    torch.manual_seed(913)
    q = torch.randn(2, 32, 128, device="cuda")
    k = torch.randn(258, 128, device="cuda")
    weights = torch.rand(2, 32, device="cuda")
    if use_fp4:
        qr, kr = pack_rows(q, "index"), pack_rows(k, "index")
        qd, kd = (
            qr[..., :64].contiguous().view(torch.int8),
            kr[:, :64].contiguous().view(torch.int8),
        )
        qs, ks = (
            qr[..., 64:].contiguous().view(torch.int32),
            kr[:, 64:].contiguous().view(torch.int32),
        )
        q, k = (
            unpack_rows(qr, 128, "index", torch.float32),
            unpack_rows(kr, 128, "index", torch.float32),
        )
    else:
        qd, kd = q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn)
        qs, ks = None, torch.ones(258, device="cuda")
        q, k = qd.float(), kd.float()
    starts = torch.tensor([0, 129], dtype=torch.int32, device="cuda")
    ends = starts + 129
    out = torch.empty((2, 32), dtype=torch.int32, device="cuda")
    Indexer.forward_prepared(indexer, qd, kd, ks, weights, starts, ends, out, qs)
    scores = _reference_index_scores(q, k, weights)
    expected = torch.stack((scores[0, :129].topk(32).indices, scores[1, 129:].topk(32).indices))
    torch.testing.assert_close(out.long().sort(-1).values, expected.sort(-1).values)


@skip_pre_blackwell
@pytest.mark.parametrize(
    "implementation, is_prefill",
    [
        ("dsl", False),
        ("dsl", True),
        ("self_sampling", False),
        ("self_sampling", True),
        ("default", True),
    ],
)
def test_topk_opt_in_native_and_graph(implementation, is_prefill):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("TopK optimizations require SM100")
    torch.manual_seed(6301)
    options = {
        "dsl": CSA2Params(use_self_sampling_topk=False),
        "self_sampling": CSA2Params(use_cute_dsl_topk=False, enable_heuristic_topk=True),
        "default": CSA2Params(),
    }[implementation]
    indexer = CSA2Indexer(CSA2Layout((1,), (0,), (0,), index_topk=512), 0, 64, 128, options)
    scores = torch.rand(2, 8192, device="cuda")
    starts = torch.zeros(2, dtype=torch.int32, device="cuda")
    ends = torch.tensor([8192, 4096], dtype=torch.int32, device="cuda")
    output = torch.empty(2, 512, dtype=torch.int32, device="cuda")
    aux_indices = torch.empty(2, 10, 512, dtype=torch.int32, device="cuda")
    aux_logits = torch.empty_like(aux_indices, dtype=torch.float32)
    selector = indexer.top_k
    # Prefill takes the exact self-sampling engine unless it is opted out.
    expected_impl = (
        TopKImplementation.CUTE_DSL_GVR
        if implementation == "self_sampling" or (implementation == "default" and is_prefill)
        else TopKImplementation.CUTE_DSL_RADIX
    )
    assert (
        selector.prefill_implementation if is_prefill else selector.decode_implementation
    ) == expected_impl

    def run():
        return indexer.select_prepared_scores(
            scores,
            output,
            starts,
            ends,
            is_prefill=is_prefill,
            radix_aux_indices=aux_indices,
            radix_aux_logits=aux_logits,
        )

    for _ in range(3):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for lengths in ([8192, 4096], [512, 1024]):
        ends.copy_(torch.tensor(lengths, dtype=torch.int32, device="cuda"))
        scores.copy_(torch.rand_like(scores))
        graph.replay()
        for row, length in enumerate(lengths):
            expected = scores[row, :length].topk(512).indices
            # These deterministic, continuous scores have no boundary ties.
            torch.testing.assert_close(output[row].long().sort().values, expected.sort().values)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 GVR selection",
)
@torch.inference_mode()
def test_sm107_capped_gvr_masks_holes_during_graph_replay(monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import INDEX_PAGE_ROWS

    width = 132096
    rows, top_k = 2, 512
    layout = CSA2Layout((1,), (0,), (0,), index_topk=top_k)
    indexer = CSA2Indexer(
        layout, 0, 8, 128, CSA2Params(enable_heuristic_topk=True, use_cute_dsl_topk=False)
    )
    assert indexer.top_k.decode_implementation == TopKImplementation.CUTE_DSL_GVR
    metadata = CSA2TrtllmMetadata(max_num_requests=rows, max_num_tokens=rows)
    metadata.mapping = Mapping(world_size=8, tp_size=8, rank=0)
    valid = torch.ones(rows, width // INDEX_PAGE_ROWS, device="cuda", dtype=torch.bool)
    visible = torch.tensor([width, 1024], device="cuda", dtype=torch.int32)
    metadata.csa2_indexer_valid_pages = valid
    metadata.csa2_indexer_visible_lengths = visible
    metadata.csa2_indexer_radix_aux_indices = None
    metadata.csa2_indexer_radix_aux_logits = None
    logits = torch.arange(width, device="cuda", dtype=torch.float32).repeat(rows, 1)
    output = torch.empty(rows, top_k, device="cuda", dtype=torch.int32)
    select = indexer.select_prepared_scores

    selection_captures = []

    def checked_select(*args, **kwargs):
        assert kwargs["gvr_r_cap"] == 4
        assert not kwargs["gvr_pdl"]
        assert kwargs["gvr_finalize"] is not None
        result = select(*args, **kwargs)
        assert kwargs["gvr_finalize"]["done"], "the cluster launch must finalize its own output"
        selection_captures.append(torch.cuda.is_current_stream_capturing())
        return result

    monkeypatch.setattr(indexer, "select_prepared_scores", checked_select)

    def run():
        indexer._select_paged_logits(metadata, logits.clone(), None, output, None)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    assert selection_captures == [False, True]

    columns = torch.arange(width, device="cuda")

    def check_replay():
        graph.replay()
        valid_columns = valid[:, columns // INDEX_PAGE_ROWS] & (columns < visible[:, None])
        expected = torch.full_like(output, -1, dtype=torch.long)
        for row, mask in enumerate(valid_columns):
            valid_indices = columns[mask]
            count = min(top_k, valid_indices.numel())
            selected = logits[row, valid_indices].topk(count).indices
            expected[row, :count] = valid_indices[selected].sort().values
        torch.testing.assert_close(output.long(), expected)

    # Keep scores fixed. Each metadata update removes columns from the previous Top-K.
    full_lengths = visible.new_tensor([width - 17, 768])
    visible.copy_(full_lengths)
    check_replay()
    valid[0, -2:] = False
    valid[1, 10] = False
    check_replay()

    visible.copy_(visible.new_tensor([0, top_k - 1]))
    check_replay()

    # Refill the output before shortening a row by invalidating pages alone.
    visible.copy_(full_lengths)
    check_replay()
    valid[1].fill_(False)
    valid[1, 1] = True
    check_replay()


def _reference_candidate_mask(
    logits: torch.Tensor,
    compress_lens: torch.Tensor,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """The reference algorithm, transcribed. Returns a dense bool mask."""
    width = logits.size(-1)
    pad = -width % block_size
    padded = F.pad(logits, (0, pad), value=float("-inf"))
    scores = padded.unflatten(-1, (-1, block_size)).amax(-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1).div(block_size, rounding_mode="floor")
    block_ar = torch.arange(num_blocks, device=logits.device)
    scores = scores.masked_fill(block_ar.unsqueeze(0) == last.unsqueeze(1), float("inf"))
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool)
    keep.scatter_(-1, top.indices, top.values > float("-inf"))
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def _candidate_indexer(width, block_size, topk_blocks):
    layout = CSA2Layout(
        (1, 1),
        (0,),
        (0, 1),
        candidate_source_layer_id=0,
        candidate_topk_blocks=topk_blocks,
        candidate_block_size=block_size,
        index_topk=4,
    )
    indexer = CSA2Indexer(layout, 0, 8, 128)
    indexer._configure_candidate_topk(width)
    return indexer


def _effective_mask(positions, width):
    columns = torch.arange(width)
    return (positions[:, :, None] == columns[None, None, :]).any(1)


def _publish_rows(indexer, scores, visible, start, output, ids=None, counts=None):
    """Publish rows ``start:`` of position-indexed ``scores`` into ``output``."""
    count, width = scores.shape
    rows = torch.zeros(count, dtype=torch.int32, device="cuda")
    widths = torch.full_like(rows, width)
    valid = torch.ones(max(width, 1), dtype=torch.bool, device="cuda")
    indexer._publish_block_candidates(
        scores, valid, 0, visible, start, rows, widths, widths, output, ids, counts
    )


def _publish_candidate_rows(indexer, scores, lengths, candidate_width=None, sparse=False):
    """Candidate positions (and sparse block ids and counts) of ``scores`` columns."""
    scores = scores.float().cuda()
    lengths = lengths.to(torch.int32).cuda()
    count, width = scores.shape
    block_size = indexer.layout.candidate_block_size
    if candidate_width is None:
        candidate_width = min(indexer.candidate_top_k.top_k, -(-width // block_size)) * block_size
    output = torch.full((count, candidate_width), -1, dtype=torch.int32, device="cuda")
    ids = counts = None
    if sparse:
        ids = torch.zeros(
            (count, candidate_width // indexer.sparse_block), dtype=torch.int32, device="cuda"
        )
        counts = torch.zeros((count, 1), dtype=torch.int32, device="cuda")
    if count and width:
        _publish_rows(indexer, scores, lengths, 0, output, ids, counts.view(-1) if sparse else None)
    return (output, ids, counts) if sparse else output


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "width,block_size", [(32, 4), (30, 4), (33, 8), (64, 8), (17, 3), (600000, 8)]
)
@pytest.mark.parametrize("topk_blocks", [1, 2, 3, 5, 99])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_candidates_match_reference_effective_mask(width, block_size, topk_blocks, dtype):
    if dtype == torch.bfloat16 and width > 256:
        pytest.skip("BF16 cannot keep wide integer scores unique")
    torch.manual_seed(0x4109 ^ width ^ (block_size << 8) ^ (topk_blocks << 16))
    lengths = torch.tensor([0, 1, block_size, block_size + 1, width - 1, width], dtype=torch.int32)
    # Integer scores remain unique in BF16, avoiding backend-specific top-k tie order.
    scores = torch.stack([torch.randperm(width).to(dtype) for _ in lengths])
    reachable = torch.arange(width)[None, :] < lengths[:, None]
    scores = scores.masked_fill(~reachable, -torch.inf)
    indexer = _candidate_indexer(width, block_size, topk_blocks)
    positions = _publish_candidate_rows(indexer, scores, lengths).cpu()
    expected = _reference_candidate_mask(scores, lengths, topk_blocks, block_size) & reachable
    assert torch.equal(_effective_mask(positions, width), expected)
    assert torch.all((positions == -1) | ((positions >= 0) & (positions < lengths[:, None])))


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_latest_partial_block_is_pinned_despite_lowest_score():
    indexer = _candidate_indexer(10, 4, 1)
    scores = torch.tensor([[100.0, 99.0, 98.0, 97.0, 50.0, 49.0, 48.0, 47.0, -20.0, -30.0]])
    positions = _publish_candidate_rows(indexer, scores, torch.tensor([9], dtype=torch.int32))
    assert positions.tolist() == [[8, -1, -1, -1]]


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("length", [0, 1, 31, 32, 33, 95, 96, 97])
def test_inert_boundary_and_first_dropped_block(length):
    width, block_size, blocks = 97, 32, 3
    indexer = _candidate_indexer(width, block_size, blocks)
    scores = torch.arange(width, dtype=torch.float32).neg()[None, :]
    scores[:, length:] = -torch.inf
    positions = _publish_candidate_rows(indexer, scores, torch.tensor([length], dtype=torch.int32))
    mask = _effective_mask(positions.cpu(), width)[0]
    if length <= block_size * blocks:
        assert torch.equal(mask, torch.arange(width) < length)
    else:
        # The newest block replaces the worst older block at the first active length.
        assert mask[96]
        assert mask[:64].all()
        assert not mask[64:96].any()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ragged_rows_and_tiled_publication_keep_query_order():
    indexer = _candidate_indexer(17, 4, 2)
    lengths = torch.tensor([17, 0, 3, 9], dtype=torch.int32)
    scores = torch.arange(68, dtype=torch.float32).reshape(4, 17)
    scores = scores.masked_fill(torch.arange(17)[None, :] >= lengths[:, None], -torch.inf)
    whole = _publish_candidate_rows(indexer, scores, lengths)
    tiled = torch.full_like(whole, -1)
    scores, lengths = scores.cuda(), lengths.cuda()
    for begin, end in ((0, 1), (1, 3), (3, 4)):
        _publish_rows(indexer, scores[begin:end], lengths, begin, tiled[begin:end])
    assert torch.equal(tiled, whole)
    assert (whole[1] == -1).all()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_candidate_selector_survives_warmup_and_draft_bounds():
    indexer = _candidate_indexer(17, 4, 8)
    selector = indexer.candidate_top_k
    assert selector.top_k == 8
    for width in (17, 33, 5, 0, 65, 17):
        indexer._configure_candidate_topk(width)
        assert indexer.candidate_top_k is selector
        lengths = torch.tensor([width, max(0, width - 3)], dtype=torch.int32)
        scores = torch.arange(width).float().expand(2, -1)
        reachable = torch.arange(width)[None, :] < lengths[:, None]
        scores = scores.masked_fill(~reachable, -torch.inf)
        actual = _publish_candidate_rows(indexer, scores, lengths)
        assert actual.shape == (2, min(8, (width + 3) // 4) * 4)
        if width:
            expected = _reference_candidate_mask(scores, lengths, 8, 4) & reachable
            torch.testing.assert_close(_effective_mask(actual.cpu(), width), expected)
        else:
            assert actual.numel() == 0

    with pytest.raises(ValueError, match="nonnegative"):
        indexer._configure_candidate_topk(-1)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_candidate_selector_keeps_captured_graphs_across_metadata_bounds():
    layout = CSA2Layout(
        (1,),
        (0,),
        (0,),
        candidate_source_layer_id=0,
        candidate_topk_blocks=8,
        candidate_block_size=4,
        index_topk=4,
    )
    indexer = CSA2Indexer(layout, 0, 8, 128)
    captures = []
    for width in (17, 33):
        indexer._configure_candidate_topk(width)
        scores = torch.arange(width, dtype=torch.float32, device="cuda").expand(2, -1).clone()
        lengths = torch.tensor([width, width - 3], dtype=torch.int32, device="cuda")
        published_width = min(8, (width + 3) // 4) * 4

        def run():
            # Native MQA may return aligned storage wider than its logical
            # domain. Deliberately large padding must never be published.
            logits = F.pad(scores, (0, 64 - width % 64), value=1e6)
            output = torch.full((2, published_width), -1, dtype=torch.int32, device="cuda")
            indexer._publish_block_candidates(
                logits,
                torch.ones(width, dtype=torch.bool, device="cuda"),
                0,
                lengths,
                0,
                torch.zeros_like(lengths),
                lengths,
                torch.full_like(lengths, width),
                output,
                None,
                None,
            )
            return output

        for _ in range(3):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run()
        captures.append((graph, scores, lengths, output, width, indexer.candidate_top_k))
    # Revisit the old graph after another metadata bound has used the layer.
    for entry in (captures[0], captures[1], captures[0]):
        graph, scores, lengths, output, width, selector = entry
        indexer._configure_candidate_topk(width)
        assert indexer.candidate_top_k is selector
        scores.neg_()
        lengths[1] = 1
        pointer = output.data_ptr()
        graph.replay()
        reachable = torch.arange(width)[None, :] < lengths.cpu()[:, None]
        expected = (
            _reference_candidate_mask(
                scores.cpu().masked_fill(~reachable, -torch.inf), lengths.cpu(), 8, 4
            )
            & reachable
        )
        torch.testing.assert_close(_effective_mask(output.cpu(), width), expected)
        assert output.data_ptr() == pointer


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("next_n", [1, 4, 17])
def test_verification_queries_pin_their_own_latest_candidate(ratio, next_n):
    """Future verification rows cannot steal an earlier query's pinned block."""
    endpoints = torch.tensor([33, 65], dtype=torch.int32)
    positions = endpoints[:, None] - next_n + torch.arange(next_n)[None, :]
    visible = ((positions.flatten() + 1) // ratio).int()
    scores = torch.arange(80).float().expand(visible.numel(), -1)
    actual = _publish_candidate_rows(_candidate_indexer(80, 8, 1), scores, visible).cpu()
    latest = ((visible - 1) // 8)[:, None] * 8
    expected = latest + torch.arange(8)[None, :]
    expected = torch.where(expected < visible[:, None], expected, -1)
    torch.testing.assert_close(actual, expected.to(actual.dtype))


def _index_pages_from_rows(rows):
    """Native page-footer index pages holding packed [n, 68] rows at slots 0..n-1."""
    pages = (rows.shape[0] + 63) // 64
    storage = torch.zeros(pages * 64 * 68, dtype=torch.uint8, device=rows.device)
    write_packed_index_rows(storage, torch.arange(rows.shape[0], device=rows.device), rows)
    return storage.view(pages, 64, 1, 68)


class _StridedOwner:
    """GLOBAL main/index fixture over the native index pages."""

    max_total_draft_tokens: int
    owner_buffers: dict[int, torch.Tensor]
    epoch: int
    request_epoch: Callable[[int], int]

    tokens_per_block = 128

    def __init__(self, layout, rows):
        self.layout = layout
        # Main records live in their own buffer; index rows live in the native
        # page-footer pages the paged kernels read in place.
        self.storage = torch.full((rows.shape[0], 288), 77, dtype=torch.uint8, device=rows.device)
        self.index_pages = _index_pages_from_rows(rows)

    def get_index_pages(self, layer):
        assert self.layout.layer(layer).kv_source == 0
        return self.index_pages

    def batch_page_table_key(self, spec):
        # Every owner's table converts on its own.
        return spec

    def index_pages_per_global_page(self, layer):
        return (self.tokens_per_block // self.layout.compress_ratios[layer]) // 64


@pytest.mark.cpu_only
def test_full_prefill_prewarm_skips_swa_only_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import indexer
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager

    manager = object.__new__(CSA2CacheManager)
    manager.layout = CSA2Layout((0,), (), ())
    manager.max_num_tokens = 4096
    monkeypatch.setattr(indexer, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(manager, "get_max_resource_count", lambda: 1 << 30)

    assert manager.get_cache_bytes_per_token() == 0
    assert prewarm_full_prefill_topk(manager) is None


class _FullPrefillOwner(_StridedOwner):
    def __init__(self, rows: int, width: int) -> None:
        keys = pack_rows(torch.randn(width, 128, device="cuda", dtype=torch.bfloat16), "index")
        super().__init__(CSA2Layout((2,), (0,), (0,)), keys)
        self.max_seq_len = width * 2 + 1
        self.max_num_tokens = rows
        self.indexer_logits_budget = 128 * width
        self.throwaway_topk = None
        self.table = torch.arange(width // 64, dtype=torch.int32).view(1, -1)

    def get_max_resource_count(self) -> int:
        return self.max_seq_len * self.get_cache_bytes_per_token()

    def get_cache_bytes_per_token(self) -> int:
        return 178

    def batch_intervals_mapped(
        self, specs: Any, begin: Any, counts: Any, width: int, rows: Any
    ) -> bool:
        assert begin.tolist() == [0] and rows.tolist() == [0]
        return bool((self.table[0, : counts[0]] >= 0).all())


def _full_prefill_case(
    rows: int, width: int
) -> tuple[CSA2Indexer, CSA2ForwardState, _FullPrefillOwner]:
    manager = _FullPrefillOwner(rows, width)
    prefix = width * 2 - rows + 1
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=rows)
    metadata.kv_cache_manager = manager
    metadata.mapping = Mapping()
    metadata.csa2_kv_sources = {0: 0}
    metadata.csa2_num_context_requests = 1
    metadata.csa2_request_query_ranges = [(0, rows)]
    metadata.csa2_request_start_positions = [prefix]
    metadata.csa2_token_requests = torch.zeros(rows, device="cuda", dtype=torch.int64)
    metadata.csa2_request_lengths = [rows]
    metadata.csa2_global_max_positions = {0: width}
    metadata.csa2_global_page_sizes = {0: 64}
    metadata.csa2_global_page_tables = {0: manager.table.cuda()}
    metadata.csa2_visible_lengths = {0: (torch.arange(rows, device="cuda") + prefix + 1) // 2}
    metadata.csa2_indices = {}
    metadata.indexer_q_split_threshold = -1
    q, _, weights = _projected(rows)
    state = CSA2ForwardState(
        metadata=metadata,
        swa_kv=torch.zeros(rows, 512, device="cuda", dtype=torch.bfloat16),
        index_q=q,
        index_weights=-weights,
    )
    return CSA2Indexer(manager.layout, 0, 32, 128), state, manager


@skip_pre_blackwell
@torch.inference_mode()
def test_sm103_full_prefill_throwaway(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare fused, declined and unmapped prefixes against the bounded FP32 path."""
    if get_sm_version() != 103:
        pytest.skip("SM103 only")
    monkeypatch.delenv(DISABLE_SM103_INDEXER_ENV, raising=False)
    from types import SimpleNamespace

    from tensorrt_llm._torch.attention.backends.sparse.csa2 import metadata as planning
    from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import CSA2TrtllmAttention
    from tensorrt_llm._torch.attention.kernels.blackwell.throwaway_topk.adapter.indexer_config import (
        resolve_model_config,
    )

    assert resolve_model_config(32, 128, 512, 2) is None
    assert resolve_model_config(32, 128, 512, 2, "CSA2") == "CSA2"
    # Use a small tail tile with the production key width and kernel specialization.
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    assert not planning.full_prefill_worthwhile(4096, 32768)
    assert planning.full_prefill_worthwhile(32768, 32768)
    monkeypatch.delenv("TRTLLM_THROWAWAY_TOPK", raising=False)
    test_layout = CSA2Layout((2,), (0,), (0,))
    tp = Mapping(world_size=8, tp_size=8, rank=0)
    assert full_prefill_workspace_bytes(test_layout, 32768, 65537, mapping=tp) == 0
    assert full_prefill_workspace_bytes(test_layout, 32768, 65537) > 0
    # Just below the split threshold a full request can still qualify.
    assert full_prefill_workspace_bytes(test_layout, 32768, 262145, mapping=tp) > 0
    monkeypatch.setattr(planning, "FULL_PREFILL_MIN_ROWS", 128)
    monkeypatch.setattr(planning, "_FULL_PREFILL_MIN_SCORES", 0)
    torch.manual_seed(3801)
    rows, width = 257, 32768
    indexer, state, manager = _full_prefill_case(rows, width)
    metadata = state.metadata
    metadata.indexer_max_chunk_size = rows
    _plan_indexer(metadata)
    assert len(metadata.csa2_indexer_groups[0]) == 3
    expected = indexer(state, 0, rows)
    # The estimator can use a smaller KV pool than the final executor.
    layout = vars(manager.layout).copy()
    layout["sliding_window"] = layout.pop("window_size")
    config = SimpleNamespace(
        pretrained_config=SimpleNamespace(**layout, num_attention_heads=128),
        sparse_attention_config=None,
        spec_config=None,
        max_seq_len=manager.max_seq_len,
        extra_attrs={},
    )

    def fixed_bytes() -> int:
        return CSA2TrtllmAttention.runtime_workspace_fixed_bytes(
            config,
            Mapping(),
            max_batch_size=1,
            max_num_tokens=rows,
            max_seq_len=1024,
            enable_cuda_graph=False,
        )

    monkeypatch.setenv("TRTLLM_THROWAWAY_TOPK", "0")
    baseline_bytes = fixed_bytes()
    assert prewarm_full_prefill_topk(manager) is None
    monkeypatch.delenv("TRTLLM_THROWAWAY_TOPK")
    with monkeypatch.context() as context:
        context.setattr(manager, "get_max_resource_count", lambda: 1024)
        assert prewarm_full_prefill_topk(manager) is None
    with monkeypatch.context() as context:
        context.setattr(torch.cuda, "mem_get_info", lambda: (0, 1 << 30))
        assert prewarm_full_prefill_topk(manager) is None
    with monkeypatch.context() as context:
        context.setattr(config, "modeling_v2_target", object, raising=False)
        assert full_prefill_workspace_bytes(test_layout, rows, 65537, config) == 0
    with monkeypatch.context() as context:
        context.setattr(
            config, "sparse_attention_config", SimpleNamespace(use_self_sampling_topk=False)
        )
        assert full_prefill_workspace_bytes(test_layout, rows, 65537, config) == 0
    reserved = fixed_bytes() - baseline_bytes
    before = torch.cuda.memory_allocated()
    runner = prewarm_full_prefill_topk(manager)
    assert runner is not None and runner.num_keys == width
    assert reserved >= torch.cuda.memory_allocated() - before > 0
    assert runner.logits_dtype == torch.float32
    manager.throwaway_topk = runner
    _plan_indexer(metadata)
    (group,) = metadata.csa2_indexer_groups[0]
    assert group.throwaway_prefix_len == 2 * width - rows + 1
    assert group.fallback_rows == 128
    calls = []
    run_chunk = runner.run_chunk

    def check_stage(
        q: torch.Tensor,
        weights: torch.Tensor,
        keys: torch.Tensor,
        scales: torch.Tensor,
        out: torch.Tensor,
        **kwargs: Any,
    ) -> bool:
        assert keys.data_ptr() == runner._k_stage.data_ptr()
        assert scales.data_ptr() == runner._k_scale_stage.data_ptr()
        calls.append(kwargs["kv_prefix_len"])
        return run_chunk(q, weights, keys, scales, out, **kwargs)

    accepted = []
    try_run = indexer._try_run_throwaway

    def record_selection(*args: Any) -> bool:
        result = try_run(*args)
        accepted.append(result)
        return result

    monkeypatch.setattr(indexer, "_try_run_throwaway", record_selection)
    monkeypatch.setattr(runner, "run_chunk", check_stage)
    actual = indexer(state, 0, rows)
    assert accepted == [True]
    assert calls == [2 * width - rows + 1]
    assert torch.equal(actual, expected)

    # Preserve an explicitly configured selector even with a runner present.
    with monkeypatch.context() as context:
        context.setattr(indexer.top_k, "gvr_deterministic", True)
        assert torch.equal(indexer(state, 0, rows), expected)
        context.setattr(indexer.top_k, "prefill_implementation", TopKImplementation.CUTE_DSL_RADIX)
        context.setattr(indexer.top_k, "gvr_deterministic", False)
        assert torch.equal(indexer(state, 0, rows), expected)
        assert accepted == [True, False, False]
        assert len(calls) == 1
    accepted.clear()
    # A TP shard starts at a local offset, while the gathered K starts at zero.
    with monkeypatch.context() as context:
        context.setattr(metadata, "mapping", Mapping(world_size=2, tp_size=2, rank=1))
        context.setattr(metadata, "indexer_q_split_threshold", 1)
        _plan_indexer(metadata)
        (shard,) = metadata.csa2_indexer_groups[0]
        assert shard.sizes == [128, 129]
        assert shard.throwaway_prefix_len == group.throwaway_prefix_len + 128

        def gather_shard(
            tensors: list[torch.Tensor], mapping: Mapping, dim: int, sizes: list[int]
        ) -> list[torch.Tensor]:
            (local,) = tensors
            assert torch.equal(local, expected[128:])
            return [torch.cat((expected[:128], local))]

        context.setattr(
            "tensorrt_llm._torch.attention.backends.sparse.csa2.indexer.allgather", gather_shard
        )
        assert torch.equal(indexer(state, 0, rows), expected)
        assert calls == [group.throwaway_prefix_len, shard.throwaway_prefix_len]
        assert accepted == [True]
    _plan_indexer(metadata)

    # Both ranks must reject the whole group if only the larger shard qualifies.
    with monkeypatch.context() as context:
        context.setattr(planning, "FULL_PREFILL_MIN_ROWS", 129)
        context.setattr(metadata, "indexer_q_split_threshold", 1)
        plans = []
        for rank in range(2):
            context.setattr(metadata, "mapping", Mapping(world_size=2, tp_size=2, rank=rank))
            _plan_indexer(metadata)
            groups = metadata.csa2_indexer_groups[0]
            assert all(g.throwaway_prefix_len is None for g in groups)
            plans.append([(g.first, g.last, g.sizes) for g in groups])
        assert plans[0] == plans[1]
    _plan_indexer(metadata)

    # A rejected first tile must survive the next plan's status reset.
    tiny_weights = state.index_weights.float().clone()
    tiny_weights[0, 0] = 2**-126
    tiny = dataclasses.replace(state, index_weights=tiny_weights)
    with monkeypatch.context() as context:
        context.setattr(metadata, "indexer_max_chunk_size", 128)
        _plan_indexer(metadata)
        calls.clear()
        accepted.clear()
        retried = indexer(tiny, 0, rows)
        assert accepted == [False]
        assert calls == [group.throwaway_prefix_len + offset for offset in (0, 128, 256)]
        context.setattr(manager, "throwaway_topk", None)
        _plan_indexer(metadata)
        assert torch.equal(retried, indexer(tiny, 0, rows))
    _plan_indexer(metadata)

    # Four heads cancel at the selection boundary. Left-to-right addition loses
    # one epsilon and ranks key 512 above key 511. DeepGEMM adds even heads first.
    query = torch.eye(32, 128, device="cuda", dtype=torch.bfloat16)
    keys = torch.zeros(width, 128, device="cuda", dtype=torch.bfloat16)
    keys[:511, 0] = 1
    keys[511, :4] = 1
    keys[512, 4] = 1
    eps = 2.0**-25
    head_weights = torch.zeros(rows, 32, device="cuda")
    head_weights[:, :5] = torch.tensor([1, eps, -1, eps, 1.5 * eps], device="cuda")
    boundary = dataclasses.replace(
        state, index_q=query.expand(rows, -1, -1).contiguous(), index_weights=head_weights
    )
    original = manager.index_pages
    manager.index_pages = _index_pages_from_rows(pack_rows(keys, "index"))
    accepted.clear()
    selected = indexer(boundary, 0, rows)
    assert accepted == [True]
    assert torch.equal(selected, torch.arange(512, device="cuda").expand_as(selected))
    # A wider runner compiles the direct-bounds filter and wide-cache selector.
    with monkeypatch.context() as context:
        context.setattr(manager, "max_seq_len", 8 * width + 1)
        wide = prewarm_full_prefill_topk(manager)
        assert wide is not None and wide.num_keys == 4 * width
        context.setattr(manager, "throwaway_topk", wide)
        _plan_indexer(metadata)
        accepted.clear()
        assert torch.equal(indexer(boundary, 0, rows), selected)
        assert accepted == [True]
    _plan_indexer(metadata)
    # The live endpoint can shrink after planning. A now-invisible winner
    # must not displace the last visible key from the selection.
    with monkeypatch.context() as context:
        context.setitem(metadata.csa2_visible_lengths, 0, metadata.csa2_visible_lengths[0] - 1)
        keys[-1, 0] = 2
        manager.index_pages = _index_pages_from_rows(pack_rows(keys, "index"))
        assert torch.equal(indexer(boundary, 0, rows), selected)
        assert accepted == [True, False]
        keys[-1, 0] = 0
    # At a tie either of the two equal boundary scores is valid.
    keys[512] = keys[511]
    manager.index_pages = _index_pages_from_rows(pack_rows(keys, "index"))
    tied = indexer(boundary, 0, rows)
    assert torch.equal(tied[:, :511], selected[:, :511])
    assert ((tied[:, 511] == 511) | (tied[:, 511] == 512)).all()
    manager.index_pages = original

    def decline(
        q: torch.Tensor,
        weights: torch.Tensor,
        keys: torch.Tensor,
        scales: torch.Tensor,
        out: torch.Tensor,
        **kwargs: Any,
    ) -> bool:
        keys.zero_()
        scales.zero_()
        out.fill_(-1)
        return False

    monkeypatch.setattr(runner, "run_chunk", decline)
    accepted.clear()
    assert torch.equal(indexer(state, 0, rows), expected)
    assert accepted == [False]
    with monkeypatch.context() as context:
        context.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        _plan_indexer(metadata)
        assert all(g.throwaway_prefix_len is None for g in metadata.csa2_indexer_groups[0])

    # A hole scores zero before masking. All valid keys here have nonpositive scores.
    manager.table[0, 1] = -1
    metadata.csa2_global_page_tables[0].copy_(manager.table)
    _plan_indexer(metadata)
    assert all(g.throwaway_prefix_len is None for g in metadata.csa2_indexer_groups[0])
    masked = indexer(state, 0, rows)
    manager.throwaway_topk = None
    _plan_indexer(metadata)
    assert torch.equal(masked, indexer(state, 0, rows))
    assert ((masked >= 0) & ((masked < 64) | (masked >= 128))).all()

    # A short neighbor on either side can share the tile. Neither request owns the stage.
    manager.throwaway_topk = runner
    manager.indexer_logits_budget = 272 * width
    metadata.indexer_max_chunk_size = rows
    metadata.csa2_num_context_requests = 2
    for split in (1, rows - 1):
        metadata.csa2_request_query_ranges = [(0, split), (split, rows)]
        metadata.csa2_request_start_positions = [2 * width - split, 2 * width - (rows - split)]
        _plan_indexer(metadata)
        (packed,) = metadata.csa2_indexer_groups[0]
        assert packed.keys == 2 * width
        assert packed.throwaway_prefix_len is None and packed.fallback_rows is None


class _TwoOwners:
    """Two GLOBAL owners (layers 0 and 1) with their own compression ratios and index pages."""

    tokens_per_block = 128
    max_total_draft_tokens = 1

    def __init__(self, layout, pages):
        self.layout = layout
        self.pages = pages

    def get_index_pages(self, layer):
        return self.pages[self.layout.layer(layer).kv_source]

    def batch_page_table_key(self, spec):
        # Every owner's table converts on its own.
        return spec

    def index_pages_per_global_page(self, layer):
        return (self.tokens_per_block // self.layout.compress_ratios[layer]) // 64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_paged_indexer_arena_is_refreshed_per_graph_copy_and_owner(monkeypatch):
    """Graph copies of one metadata share the paged-indexer arena, which holds one owner's
    descriptors at a time. A copy whose forward serial repeats another copy's (both copied from
    one base) must not take the arena's descriptors -- the last owner's, here of another ratio and
    width -- for its own owner's. A repeated prepare of one owner in one forward keeps them."""
    import copy

    torch.manual_seed(4319)
    layout = CSA2Layout((2, 1), (0, 1), (0, 1), index_topk=32)
    tokens = 256
    pages = {
        owner: _index_pages_from_rows(
            pack_rows(
                torch.randn(tokens // ratio, 128, device="cuda", dtype=torch.bfloat16), "index"
            )
        )
        for owner, ratio in ((0, 2), (1, 1))
    }
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=2)
    metadata.kv_cache_manager = _TwoOwners(layout, pages)
    metadata.mapping = Mapping()
    metadata.is_cuda_graph = True
    metadata.csa2_kv_sources = {0: 0, 1: 1}
    metadata.csa2_num_context_requests = 0
    metadata.csa2_request_query_ranges = [(0, 2)]
    metadata.csa2_request_start_positions = [tokens - 2]
    metadata.csa2_request_lengths = [2]
    metadata.csa2_global_max_positions = {0: tokens // 2, 1: tokens}
    metadata.csa2_global_page_sizes = {0: 64, 1: 128}
    metadata.csa2_global_page_tables = {
        owner: torch.tensor([[0, 1]], device="cuda", dtype=torch.int32) for owner in (0, 1)
    }
    metadata.csa2_visible_lengths = {
        0: torch.tensor([tokens // 2 - 1, tokens // 2], device="cuda", dtype=torch.int32),
        1: torch.tensor([tokens - 1, tokens], device="cuda", dtype=torch.int32),
    }
    metadata.csa2_token_requests = torch.zeros(2, device="cuda", dtype=torch.int64)
    metadata.csa2_indices = {}
    metadata.indexer_max_chunk_size = 16
    metadata.indexer_q_split_threshold = -1
    _plan_indexer(metadata)
    fills = []
    fill = CSA2TrtllmMetadata._fill_indexer_descriptors
    monkeypatch.setattr(
        CSA2TrtllmMetadata,
        "_fill_indexer_descriptors",
        staticmethod(lambda *args, **kwargs: fills.append(1) or fill(*args, **kwargs)),
    )

    def prepare(copy_, layer):
        bound = copy_.prepare_indexer(layer)
        return bound.csa2_indexer_context_lengths.flatten().clone(), bound.csa2_indexer_max_seq_len

    # Copy A: one forward over both owners leaves owner 1's (ratio 1) descriptors in the arena.
    metadata._csa2_forward_serial = 7
    own, width = prepare(metadata, 0)
    assert int(own.max()) <= width
    prepare(metadata, 1)
    assert len(fills) == 2
    # Copy B, copied from the same base, repeats copy A's serial.
    second = copy.copy(metadata)
    second._csa2_forward_serial = 7
    assert second._csa2_indexer_workspaces is metadata._csa2_indexer_workspaces
    lengths, width = prepare(second, 0)
    assert len(fills) == 3
    assert torch.equal(lengths, own) and int(lengths.max()) <= width
    # The same owner again in the same forward keeps the arena.
    prepare(second, 0)
    assert len(fills) == 3
    # A captured forward derives each owner once per stretch it holds the arena (the serial is
    # constant within the forward) and its replays follow the live visibility.
    second._csa2_forward_serial = 8
    fills.clear()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for layer in (0, 0, 1, 0):
            second.prepare_indexer(layer)
    assert len(fills) == 3
    for layer, shift in ((0, 40), (1, 80)):
        metadata.csa2_visible_lengths[layer].sub_(shift)
    graph.replay()
    torch.cuda.synchronize()
    replayed = second.csa2_indexer_context_lengths.flatten().clone()
    third = copy.copy(second)
    third._csa2_forward_serial = 9
    live, width = prepare(third, 0)
    assert torch.equal(replayed, live) and int(live.max()) <= width
    # Each prepare draws a serial no other metadata object has.
    metadata._finish_prepare_csa2(None, defer_outputs=False)
    second._finish_prepare_csa2(None, defer_outputs=False)
    assert metadata._csa2_forward_serial != second._csa2_forward_serial


def _projected(count):
    q = torch.randn(count, 32, 128, device="cuda", dtype=torch.bfloat16)
    packed = pack_rows(q, "index")
    weights = torch.rand(count, 32, device="cuda") / 32
    return q, packed, weights


def _assert_selection(actual, scores, valid, atol=0.005):
    """Accept boundary ties and any order, but require the correct valid set size and ranking.

    Selections keep TopK order. An invalid position (attention skips it) may
    only fill a row that has fewer valid positions than the TopK width.
    """
    for row in range(actual.shape[0]):
        chosen = actual[row][actual[row] >= 0].long()
        count = min(actual.shape[1], int(valid[row].sum()))
        selected = chosen[
            valid[row, chosen.clamp(max=valid.shape[1] - 1)] & (chosen < valid.shape[1])
        ]
        assert selected.numel() == count
        assert selected.unique().numel() == count
        assert count < actual.shape[1] or selected.numel() == chosen.numel()
        if count:
            cutoff = scores[row].masked_fill(~valid[row], -torch.inf).topk(count).values[-1]
            assert bool((scores[row, selected] >= cutoff - atol).all())


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("ratio", [1, 2])
# Verification queries per request; a uniform count is scored per request.
@pytest.mark.parametrize("queries", [(2, 1), (2, 2)])
@torch.inference_mode()
def test_native_paged_owner_indexer_and_graph(monkeypatch, ratio, queries):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Native FP4 paged CSA2 integration requires SM100 family")
    torch.manual_seed(4302)
    layout = CSA2Layout(
        (ratio,),
        (0,),
        (0,),
        index_topk=32,
        candidate_source_layer_id=0 if ratio == 1 else None,
        candidate_topk_blocks=2,
    )
    packed_keys = pack_rows(torch.randn(512, 128, device="cuda", dtype=torch.bfloat16), "index")
    manager = _StridedOwner(layout, packed_keys)
    # One request carries two verification queries; declare that arena width.
    manager.max_total_draft_tokens = 1
    tokens = sum(queries)
    q, _, weights = _projected(tokens)
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=tokens)
    metadata.kv_cache_manager = manager
    metadata.mapping = Mapping()
    metadata.is_cuda_graph = True
    metadata.csa2_kv_sources = {0: 0}
    metadata.csa2_num_context_requests = 0
    metadata.csa2_request_query_ranges = [(0, 2), (2, tokens)]
    metadata.csa2_request_start_positions = [125, 128 - queries[1]]
    metadata.csa2_request_lengths = list(queries)
    metadata.csa2_global_max_positions = {0: 128}
    page_size = 128 // ratio
    metadata.csa2_global_page_sizes = {0: page_size}
    table = torch.tensor([[0, 1], [2, 3]], device="cuda", dtype=torch.int32)
    visible = torch.tensor([63] * (tokens - 1) + [64], device="cuda", dtype=torch.int32)
    metadata.csa2_global_page_tables = {0: table}
    metadata.csa2_visible_lengths = {0: visible}
    metadata.csa2_token_requests = torch.tensor(
        [0] * 2 + [1] * queries[1], device="cuda", dtype=torch.int64
    )
    metadata.csa2_indices = {}
    metadata.csa2_candidates = {}
    metadata.csa2_candidate_blocks = {}
    metadata.csa2_candidate_counts = {}
    metadata.indexer_max_chunk_size = 16
    metadata.indexer_q_split_threshold = -1
    _plan_indexer(metadata)
    state = CSA2ForwardState(
        metadata=metadata,
        swa_kv=torch.zeros(tokens, 512, device="cuda", dtype=torch.bfloat16),
        index_q=q,
        index_weights=weights,
    )
    indexer = CSA2Indexer(layout, 0, 32, 128)
    native_calls = []
    topk_calls = []
    original_topk = TopK.forward

    def topk(selector, *args, **kwargs):
        topk_calls.append((selector.top_k, kwargs["is_prefill"]))
        return original_topk(selector, *args, **kwargs)

    monkeypatch.setattr(TopK, "forward", topk)
    original = indexer._call_paged_mqa_logits

    def paged(*args, **kwargs):
        native_calls.append(args[0].shape)
        return original(*args, **kwargs)

    monkeypatch.setattr(indexer, "_call_paged_mqa_logits", paged)
    monkeypatch.setattr(
        indexer, "_call_mqa_logits", lambda *a, **kw: pytest.fail("Dense path used")
    )
    for _ in range(3):
        output = indexer(state, 0, tokens)
    batched = (2, 2) if queries == (2, 2) else (tokens, 1)
    assert native_calls and all(shape[:2] == batched for shape in native_calls)
    assert (32, False) not in topk_calls
    if ratio == 1:
        assert metadata.csa2_candidates[0].shape[0] == tokens  # Candidate blocks were published.
    bound = metadata.prepare_indexer(0)
    assert metadata.csa2_indexer_max_seq_len == metadata.csa2_global_max_positions[0]
    ptrs = (
        bound.csa2_indexer_k_cache.data_ptr(),
        bound.csa2_indexer_block_table.data_ptr(),
        bound.csa2_indexer_scheduler_metadata.data_ptr(),
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = indexer(state, 0, tokens)
        # No consumer layer joins the source's side-stream publication in this capture.
        metadata.wait_candidates(0)
    for lengths, pages in (
        ([0, 1, 32], [[0, 1], [2, 3]]),
        ([64, 65, 96], [[2, 3], [0, 1]]),
        ([63, 63, 64], [[1, 0], [3, 2]]),
    ):
        lengths = lengths[:2] + lengths[2:] * queries[1]
        visible.copy_(torch.tensor(lengths, device="cuda", dtype=torch.int32))
        table.copy_(torch.tensor(pages, device="cuda", dtype=torch.int32))
        q.neg_()
        graph.replay()
        torch.cuda.synchronize()
        selected = output.clone()
        refreshed = metadata.prepare_indexer(0)
        assert ptrs == (
            refreshed.csa2_indexer_k_cache.data_ptr(),
            refreshed.csa2_indexer_block_table.data_ptr(),
            refreshed.csa2_indexer_scheduler_metadata.data_ptr(),
        )
        positions = torch.arange(128, device="cuda").expand(tokens, -1)
        req = metadata.csa2_token_requests
        physical = table[req[:, None], positions // page_size]
        valid = (physical >= 0) & (positions < visible[:, None])
        rows = read_index_rows(
            manager.get_index_pages(0),
            (physical.clamp_min(0) * page_size + positions % page_size).long(),
        )
        decoded_k = unpack_rows(rows, 128, "index").float()
        decoded_q = unpack_rows(pack_rows(q, "index"), 128, "index").float()
        scores = (
            torch.einsum("qhd,qkd->qhk", decoded_q, decoded_k).relu() * weights[..., None]
        ).sum(1)
        _assert_selection(selected, scores, valid)
    assert bool((manager.storage == 77).all())
    with pytest.raises(ValueError, match="complete model query batch"):
        indexer(state, 1, 2)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("count", [5, 1])
# chunk_size 2 makes the source and consumer layers split queries across ranks differently.
@pytest.mark.parametrize("chunk_size", [16, 2])
@pytest.mark.parametrize("mixed", [False, True])
@torch.inference_mode()
def test_multi_rank_candidate_publication_and_reindex(count, chunk_size, mixed, monkeypatch):
    from tensorrt_llm._utils import mpi_rank, mpi_world_size

    world_size = mpi_world_size()
    if world_size not in (2, 4):
        pytest.skip("Run with two or four MPI ranks and one CUDA device per rank")
    if not _sparse_kernels_available():
        pytest.skip("DeepGEMM sparse MQA logits required")
    for budget in (8, 32):
        torch.manual_seed(4303)
        layout = CSA2Layout(
            (1, 1),
            (0,),
            (0, 1),
            0,
            candidate_topk_blocks=budget,
            candidate_block_size=8,
            index_topk=32,
        )
        keys = pack_rows(torch.randn(128, 128, device="cuda", dtype=torch.bfloat16), "index")
        manager = _StridedOwner(layout, keys)
        total = count + int(mixed)
        q, _, weights = _projected(total)
        metadata = CSA2TrtllmMetadata(max_num_requests=1 + int(mixed), max_num_tokens=total)
        metadata.kv_cache_manager = manager
        metadata.mapping = Mapping(world_size=world_size, rank=mpi_rank(), tp_size=world_size)
        metadata.csa2_kv_sources = {0: 0, 1: 0}
        metadata.csa2_num_context_requests = 1
        query_ranges = [(0, count)]
        start_positions = [59]
        request_lengths = [count]
        metadata.csa2_request_query_ranges = query_ranges
        metadata.csa2_request_start_positions = start_positions
        metadata.csa2_request_lengths = request_lengths
        metadata.csa2_global_max_positions = {0: 128}
        metadata.csa2_global_page_sizes = {0: 128}
        metadata.csa2_global_page_tables = {0: torch.zeros(1, 1, device="cuda", dtype=torch.int32)}
        visible = torch.arange(60, 60 + count, device="cuda", dtype=torch.int32)
        metadata.csa2_visible_lengths = {0: visible, 1: visible}
        metadata.csa2_token_requests = torch.zeros(count, device="cuda", dtype=torch.int64)
        if mixed:
            query_ranges.append((count, total))
            start_positions.append(42)
            request_lengths.append(1)
            metadata.csa2_global_page_tables[0] = torch.zeros(
                2, 1, device="cuda", dtype=torch.int32
            )
            visible = torch.cat((visible, torch.tensor([43], device="cuda", dtype=torch.int32)))
            metadata.csa2_visible_lengths = {0: visible, 1: visible}
            metadata.csa2_token_requests = torch.cat(
                (metadata.csa2_token_requests, torch.ones(1, device="cuda", dtype=torch.int64))
            )
            # Generation row -> generation request, as metadata prepare maps it.
            metadata.csa2_decode_row_requests = torch.zeros(1, device="cuda", dtype=torch.int32)
        metadata.csa2_indices = {}
        metadata.csa2_candidates = {}
        metadata.csa2_candidate_blocks = {}
        metadata.csa2_candidate_counts = {}
        metadata.indexer_max_chunk_size = chunk_size
        metadata.indexer_q_split_threshold = 0
        _plan_indexer(metadata)
        state = CSA2ForwardState(
            metadata=metadata,
            swa_kv=torch.zeros(total, 512, device="cuda", dtype=torch.bfloat16),
            index_q=q,
            index_weights=weights,
        )
        source = CSA2Indexer(layout, 0, 32, 128)
        source_result = source(state, 0, total).clone()
        # Decode rows publish on the CSA2 side stream; read them as a consumer layer does.
        metadata.wait_candidates(0)
        gathered_candidates = metadata.csa2_candidates[0].clone()
        gathered_blocks = metadata.csa2_candidate_blocks[0].clone()
        gathered_counts = metadata.csa2_candidate_counts[0].clone()
        consumer = CSA2Indexer(layout, 1, 32, 128)
        state.index_q = -q
        shared_calls = []
        original_logits = consumer._sparse_candidate_logits

        def record_shared(*args, **kwargs):
            if kwargs.get("keys") is not None:
                shared_calls.append(True)
            return original_logits(*args, **kwargs)

        with monkeypatch.context() as context:
            context.setattr(consumer, "_sparse_candidate_logits", record_shared)
            consumer_result = consumer(state, 0, total).clone()
        local_count = (mpi_rank() + 1) * count // world_size - mpi_rank() * count // world_size
        # Sparse prefill consumers score the shared prefix once per rank.
        assert len(shared_calls) == int(local_count > 0)
        # Execute the same requests without query splitting, including the rank
        # with zero local Q.
        metadata.mapping = Mapping()
        _plan_indexer(metadata)
        metadata.csa2_indices = {}
        metadata.csa2_candidates = {}
        metadata.csa2_candidate_blocks = {}
        metadata.csa2_candidate_counts = {}
        state.index_q = q
        expected_source = source(state, 0, total).clone()
        metadata.wait_candidates(0)
        expected_candidates = metadata.csa2_candidates[0].clone()
        expected_blocks = metadata.csa2_candidate_blocks[0].clone()
        expected_counts = metadata.csa2_candidate_counts[0].clone()
        state.index_q = -q
        expected_consumer = consumer(state, 0, total).clone()
        torch.testing.assert_close(
            _canonical(source_result), _canonical(expected_source), atol=0, rtol=0
        )
        torch.testing.assert_close(gathered_candidates, expected_candidates, atol=0, rtol=0)
        torch.testing.assert_close(gathered_blocks, expected_blocks, atol=0, rtol=0)
        torch.testing.assert_close(gathered_counts, expected_counts, atol=0, rtol=0)
        torch.testing.assert_close(
            _canonical(consumer_result), _canonical(expected_consumer), atol=0, rtol=0
        )
        assert bool((gathered_candidates >= 0).any(1).all())


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("candidate_source", [False, True])
@torch.inference_mode()
def test_packed_prefill_matches_per_request_path(candidate_source, monkeypatch):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Packed FP4 prefill MQA requires SM100 family")
    torch.manual_seed(4307)
    # A candidate source owns an uncompressed cache.
    ratio = 1 if candidate_source else 2
    layout = (
        CSA2Layout(
            (ratio,), (0,), (0,), 0, candidate_topk_blocks=4, candidate_block_size=8, index_topk=32
        )
        if candidate_source
        else CSA2Layout((ratio,), (0,), (0,), index_topk=32)
    )
    keys = pack_rows(torch.randn(1024, 128, device="cuda", dtype=torch.bfloat16), "index")
    manager = _StridedOwner(layout, keys)
    lengths, prefixes = [5, 7, 3], [200, 90, 300]
    total = sum(lengths)
    q, _, weights = _projected(total)
    weights.neg_()
    metadata = CSA2TrtllmMetadata(max_num_requests=3, max_num_tokens=total)
    metadata.kv_cache_manager = manager
    metadata.mapping = Mapping()
    metadata.csa2_kv_sources = {0: 0}
    metadata.csa2_num_context_requests = 3
    metadata.csa2_request_query_ranges = [(0, 5), (5, 12), (12, 15)]
    metadata.csa2_request_start_positions = prefixes
    metadata.csa2_request_lengths = lengths
    metadata.csa2_global_max_positions = {0: 512 // ratio}
    metadata.csa2_global_page_sizes = {0: 128 // ratio}
    # The last request has no page for its second page of logical positions.
    metadata.csa2_global_page_tables = {
        0: torch.tensor(
            [[0, 1, -1, -1], [2, -1, -1, -1], [3, -1, 4, -1]], device="cuda", dtype=torch.int32
        )
    }
    requests = torch.repeat_interleave(torch.arange(3, device="cuda"), torch.tensor(lengths).cuda())
    offsets = torch.cat([torch.arange(n, device="cuda") for n in lengths])
    visible = (torch.tensor(prefixes, device="cuda")[requests] + offsets + 1) // ratio
    metadata.csa2_visible_lengths = {0: visible}
    metadata.csa2_token_requests = requests
    # Splits the second request and packs its tail with the third request.
    metadata.indexer_max_chunk_size = 6
    metadata.indexer_q_split_threshold = -1
    _plan_indexer(metadata)
    state = CSA2ForwardState(
        metadata=metadata,
        swa_kv=torch.zeros(total, 512, device="cuda", dtype=torch.bfloat16),
        index_q=q,
        index_weights=weights,
    )
    indexer = CSA2Indexer(layout, 0, 32, 128)

    def run():
        metadata.csa2_indices = {}
        metadata.csa2_candidates = {}
        metadata.csa2_candidate_blocks = {}
        metadata.csa2_candidate_counts = {}
        output = indexer(state, 0, total).clone()
        published = (
            metadata.csa2_candidates,
            metadata.csa2_candidate_blocks,
            metadata.csa2_candidate_counts,
        )
        return output, [dict(table) for table in published]

    calls = []
    original = indexer._call_mqa_logits

    def record(*args, **kwargs):
        calls.append((args[0].shape[0], kwargs.get("max_seqlen_k", 0)))
        return original(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(indexer, "_call_mqa_logits", record)
        output, published = run()
    widths = [208, 96, 304] if candidate_source else [104, 48, 152]
    assert calls == list(zip([5, 6, 4], widths))
    # Plan the requests unmerged, as for the decoded MQA fallback.
    with monkeypatch.context() as context:
        context.setattr(CSA2TrtllmMetadata, "indexer_sm", 90)
        _plan_indexer(metadata)
    expected, expected_published = run()
    torch.testing.assert_close(_canonical(output), _canonical(expected), atol=0, rtol=0)
    for table, expected_table in zip(published, expected_published):
        assert table.keys() == expected_table.keys()
        for layer in table:
            torch.testing.assert_close(table[layer], expected_table[layer], atol=0, rtol=0)
    positions = torch.arange(512 // ratio, device="cuda").expand(total, -1)
    slots = metadata.global_slot_tile(0, 0, total, positions)
    valid = (slots >= 0) & (positions < visible[:, None])
    rows = read_index_rows(manager.get_index_pages(0), slots.clamp_min(0))
    decoded_k = unpack_rows(rows, 128, "index").float()
    decoded_q = unpack_rows(pack_rows(q, "index"), 128, "index").float()
    scores = (torch.einsum("qhd,qkd->qhk", decoded_q, decoded_k).relu() * weights[..., None]).sum(1)
    _assert_selection(output, scores, valid)


@pytest.mark.cpu_only
def test_metadata_v2_indexer_caches_follow_owner_plans(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep query geometry fixed while the CSA2 owner replaces its groups and prefixes."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.attention.backends.sparse.csa2 import indexer as indexer_module
    from tensorrt_llm._torch.attention.metadata.base import _Registry
    from tensorrt_llm._torch.attention.metadata.core import TrtllmCoreMetadata
    from tensorrt_llm._torch.attention.metadata.csa2 import CSA2Metadata

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(CSA2Metadata, "indexer_sm", 100)
    monkeypatch.setattr(indexer_module, "get_sm_version", lambda: 100)
    monkeypatch.setattr(indexer_module, "_HAS_SPARSE_MQA_LOGITS", True)
    monkeypatch.setattr(indexer_module, "maybe_pin_memory", lambda tensor: tensor)
    monkeypatch.setattr(
        indexer_module,
        "get_mqa_logits_metadata",
        lambda starts, ends, keys, heads: torch.tensor([keys]),
        raising=False,
    )
    registry = _Registry()
    root = object.__new__(TrtllmCoreMetadata)
    owner = object.__new__(CSA2Metadata)
    for metadata in (root, owner):
        metadata._registry = registry
        registry.add(metadata)
    registry.sealed = True
    layout = CSA2Layout((1, 1), (0,), (0, 1), candidate_source_layer_id=0, index_topk=32)
    root.kv_cache_manager = SimpleNamespace(layout=layout)
    root.mapping = Mapping()
    root.is_cuda_graph = False
    owner.csa2_num_context_requests = 2
    owner.csa2_request_query_ranges = [(0, 1), (1, 2)]
    owner.csa2_global_max_positions = {0: 256}
    owner.indexer_q_split_threshold = -1
    owner.indexer_max_chunk_size = 2
    indexer = CSA2Indexer(layout, 0, 32, 128)
    visible = torch.tensor([128, 1], dtype=torch.int32)
    starts = torch.zeros_like(visible)

    def schedule() -> torch.Tensor:
        group = owner.csa2_indexer_groups[0][0]
        result = indexer._packed_group_schedule(
            root, 0, group, visible, starts, visible, 32, tile_start=group.lo
        )
        assert result is not None
        return result

    owner.csa2_request_start_positions = [127, 0]
    owner._prepare_indexer_plans(lambda name, rows: torch.from_numpy(rows))
    first = schedule()
    assert first.item() == 129
    assert schedule() is first
    plan = indexer._batched_candidate_plan(root, 0, visible.device)
    assert indexer._batched_candidate_plan(root, 0, visible.device) is plan
    assert plan[0][4].tolist() == [0, 128 // indexer.sparse_block]

    # The first prefix crosses the 128-key alignment boundary for the second request.
    owner.csa2_request_start_positions = [128, 0]
    visible[0] = 129
    owner._prepare_indexer_plans(lambda name, rows: torch.from_numpy(rows))
    assert schedule().item() == 130
    updated = indexer._batched_candidate_plan(root, 0, visible.device)
    assert updated[0][4].tolist() == [0, 256 // indexer.sparse_block]


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_packed_prefill_logits_schedule_matches_grid_stride(monkeypatch):
    """A packed group mixing short and long prefixes selects the same keys with DeepGEMM's
    per-SM schedule as with its grid-stride default, and layers of one prepare share it."""
    if not _sparse_kernels_available():
        pytest.skip("Packed FP4 prefill MQA with a schedule requires SM100-family DeepGEMM")
    import tensorrt_llm._torch.attention.backends.sparse.csa2.indexer as csa2_indexer

    torch.manual_seed(4309)
    ratio, page = 2, 64
    layout = CSA2Layout((ratio,), (0,), (0,), index_topk=64)
    lengths, prefixes = [300, 60, 200], [40_000, 1_000, 100_000]
    pages = [-(-(prefix + length) // (page * ratio)) for prefix, length in zip(prefixes, lengths)]
    firsts = [sum(pages[:i]) for i in range(len(pages))]
    keys = pack_rows(
        torch.randn(sum(pages) * page, 128, device="cuda", dtype=torch.bfloat16), "index"
    )
    manager = _StridedOwner(layout, keys)
    total = sum(lengths)
    q, _, weights = _projected(total)
    metadata = CSA2TrtllmMetadata(max_num_requests=3, max_num_tokens=total)
    metadata.kv_cache_manager = manager
    metadata.mapping = Mapping()
    metadata.csa2_kv_sources = {0: 0}
    metadata.csa2_num_context_requests = 3
    ends = torch.tensor(lengths).cumsum(0).tolist()
    metadata.csa2_request_query_ranges = list(zip([0, *ends[:-1]], ends))
    metadata.csa2_request_start_positions = prefixes
    metadata.csa2_request_lengths = lengths
    metadata.csa2_global_max_positions = {0: max(pages) * page}
    metadata.csa2_global_page_sizes = {0: page}
    table = torch.full((3, max(pages)), -1, device="cuda", dtype=torch.int32)
    for request, (first, count) in enumerate(zip(firsts, pages)):
        table[request, :count] = torch.arange(first, first + count, device="cuda")
    metadata.csa2_global_page_tables = {0: table}
    requests = torch.repeat_interleave(torch.arange(3, device="cuda"), torch.tensor(lengths).cuda())
    offsets = torch.cat([torch.arange(n, device="cuda") for n in lengths])
    visible = (torch.tensor(prefixes, device="cuda")[requests] + offsets + 1) // ratio
    metadata.csa2_visible_lengths = {0: visible}
    metadata.csa2_token_requests = requests
    metadata.indexer_max_chunk_size = 32768
    metadata.indexer_q_split_threshold = -1
    _plan_indexer(metadata)
    assert len(metadata.csa2_indexer_groups[0]) == 1
    state = CSA2ForwardState(
        metadata=metadata,
        swa_kv=torch.zeros(total, 512, device="cuda", dtype=torch.bfloat16),
        index_q=q,
        index_weights=weights,
    )
    indexer = CSA2Indexer(layout, 0, 32, 128)
    built = []
    original = csa2_indexer.get_mqa_logits_metadata

    def counted(*args):
        built.append(args[2:])
        return original(*args)

    def run():
        metadata.csa2_indices = {}
        metadata.csa2_candidates = {}
        metadata.csa2_candidate_blocks = {}
        metadata.csa2_candidate_counts = {}
        return indexer(state, 0, total).clone()

    with monkeypatch.context() as context:
        context.setattr(csa2_indexer, "get_mqa_logits_metadata", counted)
        scheduled = run()
        # A second layer of the same prepare reuses the schedule.
        again = run()
    assert built == [(metadata.csa2_indexer_groups[0][0].keys, 32)]
    with monkeypatch.context() as context:
        context.setattr(CSA2Indexer, "_packed_group_schedule", lambda *args: None)
        grid_stride = run()
    torch.testing.assert_close(scheduled, grid_stride, atol=0, rtol=0)
    torch.testing.assert_close(again, grid_stride, atol=0, rtol=0)

    graph = torch.cuda.CUDAGraph()
    with monkeypatch.context() as context:
        context.setattr(csa2_indexer, "get_mqa_logits_metadata", counted)
        with torch.cuda.graph(graph):
            captured = run()
    # Capture must build a live schedule rather than reuse the eager schedule.
    assert len(built) == 2
    original_visible = visible.clone()
    for shrink in (512, 0):
        visible.copy_((original_visible - shrink).clamp_min(0))
        graph.replay()
        actual = captured.clone()
        with monkeypatch.context() as context:
            context.setattr(CSA2Indexer, "_packed_group_schedule", lambda *args: None)
            expected = run()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # Each local scoring tile needs its own row bounds. Reuse both schedules across layers.
    group = metadata.csa2_indexer_groups[0][0]
    group.fallback_rows = 320
    metadata._csa2_packed_group_schedules = None
    built.clear()
    with monkeypatch.context() as context:
        context.setattr(csa2_indexer, "get_mqa_logits_metadata", counted)
        tiled = run()
        again = run()
    assert built == [(group.keys, 32)] * 2
    torch.testing.assert_close(tiled, grid_stride, atol=0, rtol=0)
    torch.testing.assert_close(again, grid_stride, atol=0, rtol=0)

    # Score mixed-width requests with explicit wide and narrow score_tiles.
    mixed_lengths, mixed_prefixes = [4, 60], [40_000, 1_000]
    mixed_pages = [
        -(-(prefix + length) // (page * ratio))
        for prefix, length in zip(mixed_prefixes, mixed_lengths)
    ]
    mixed_firsts = [sum(mixed_pages[:i]) for i in range(len(mixed_pages))]
    mixed_total = sum(mixed_lengths)
    mixed_metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=mixed_total)
    mixed_metadata.kv_cache_manager = manager
    mixed_metadata.mapping = Mapping()
    mixed_metadata.csa2_kv_sources = {0: 0}
    mixed_metadata.csa2_num_context_requests = 2
    mixed_ends = torch.tensor(mixed_lengths).cumsum(0).tolist()
    mixed_metadata.csa2_request_query_ranges = list(zip([0, *mixed_ends[:-1]], mixed_ends))
    mixed_metadata.csa2_request_start_positions = mixed_prefixes
    mixed_metadata.csa2_request_lengths = mixed_lengths
    mixed_metadata.csa2_global_max_positions = {0: max(mixed_pages) * page}
    mixed_metadata.csa2_global_page_sizes = {0: page}
    mixed_table = torch.full((2, max(mixed_pages)), -1, device="cuda", dtype=torch.int32)
    for request, (first, count) in enumerate(zip(mixed_firsts, mixed_pages)):
        mixed_table[request, :count] = torch.arange(first, first + count, device="cuda")
    mixed_metadata.csa2_global_page_tables = {0: mixed_table}
    mixed_requests = torch.repeat_interleave(
        torch.arange(2, device="cuda"), torch.tensor(mixed_lengths, device="cuda")
    )
    mixed_offsets = torch.cat([torch.arange(n, device="cuda") for n in mixed_lengths])
    mixed_metadata.csa2_visible_lengths = {
        0: (torch.tensor(mixed_prefixes, device="cuda")[mixed_requests] + mixed_offsets + 1)
        // ratio
    }
    mixed_metadata.csa2_token_requests = mixed_requests
    mixed_metadata.indexer_max_chunk_size = 32768
    mixed_metadata.indexer_q_split_threshold = -1
    _plan_indexer(mixed_metadata)
    assert len(mixed_metadata.csa2_indexer_groups[0]) == 1
    mixed_state = CSA2ForwardState(
        metadata=mixed_metadata,
        swa_kv=torch.zeros(mixed_total, 512, device="cuda", dtype=torch.bfloat16),
        index_q=q[:mixed_total],
        index_weights=weights[:mixed_total],
    )

    def run_mixed():
        mixed_metadata.csa2_indices = {}
        mixed_metadata.csa2_candidates = {}
        mixed_metadata.csa2_candidate_blocks = {}
        mixed_metadata.csa2_candidate_counts = {}
        return indexer(mixed_state, 0, mixed_total).clone()

    untiled = run_mixed()
    wide_width = (mixed_prefixes[0] + mixed_lengths[0]) // ratio
    narrow_width = (mixed_prefixes[1] + mixed_lengths[1]) // ratio
    mixed_group = mixed_metadata.csa2_indexer_groups[0][0]
    assert mixed_group.width == wide_width
    mixed_group.score_tiles = [(0, 8, wide_width), (8, mixed_total, narrow_width)]
    mixed_metadata._csa2_packed_group_schedules = None
    seen_widths = []
    call_mqa = CSA2Indexer._call_mqa_logits

    def record_mqa(self, *args, **kwargs):
        seen_widths.append(kwargs["max_seqlen_k"])
        return call_mqa(self, *args, **kwargs)

    built.clear()
    with monkeypatch.context() as context:
        context.setattr(csa2_indexer, "get_mqa_logits_metadata", counted)
        context.setattr(CSA2Indexer, "_call_mqa_logits", record_mqa)
        score_tiled = run_mixed()
        score_tiled_again = run_mixed()
    expected_widths = [-(-wide_width // 8) * 8, -(-narrow_width // 8) * 8]
    assert seen_widths == expected_widths * 2
    assert built == [(mixed_group.keys, 32)] * 2
    torch.testing.assert_close(score_tiled, untiled, atol=0, rtol=0)
    torch.testing.assert_close(score_tiled_again, untiled, atol=0, rtol=0)


def _single_request_state(heads=8, two_owners=False, *, max_num_tokens=1):
    layout = (
        CSA2Layout((2, 1), (0, 1), (0, 1), index_topk=32)
        if two_owners
        else CSA2Layout((2,), (0,), (0,), index_topk=32)
    )
    keys = torch.full((512, 128), -1.0, device="cuda", dtype=torch.bfloat16)
    keys[64:128].fill_(1)
    keys[128:].fill_(3)
    manager = _StridedOwner(layout, pack_rows(keys, "index"))
    if two_owners:
        manager.owner_buffers = {
            0: manager.index_pages,
            1: _index_pages_from_rows(pack_rows(-keys, "index")),
        }
        manager.get_index_pages = lambda layer: manager.owner_buffers[layout.layer(layer).kv_source]
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=max_num_tokens)
    metadata.kv_cache_manager = manager
    metadata.mapping = Mapping()
    metadata.csa2_kv_sources = {i: i for i in layout.kv_source_layer_ids}
    metadata.csa2_num_context_requests = 0
    metadata.csa2_request_query_ranges = [(0, 1)]
    metadata.csa2_request_start_positions = [3]
    metadata.csa2_request_lengths = [1]
    metadata.csa2_global_max_positions = {
        i: 256 // layout.compress_ratios[i] for i in layout.kv_source_layer_ids
    }
    metadata.csa2_global_page_sizes = {
        i: 128 // layout.compress_ratios[i] for i in layout.kv_source_layer_ids
    }
    metadata.csa2_global_page_tables = {
        i: torch.tensor([[0, 1]], device="cuda", dtype=torch.int32)
        for i in layout.kv_source_layer_ids
    }
    metadata.csa2_visible_lengths = {
        i: torch.tensor([4 // layout.compress_ratios[i]], device="cuda", dtype=torch.int32)
        for i in layout.kv_source_layer_ids
    }
    metadata.csa2_token_requests = torch.zeros(1, device="cuda", dtype=torch.int64)
    metadata.csa2_indices = {}
    metadata.csa2_candidates = {}
    metadata.csa2_candidate_blocks = {}
    metadata.csa2_candidate_counts = {}
    metadata.indexer_max_chunk_size = 16
    metadata.indexer_q_split_threshold = -1
    _plan_indexer(metadata)
    state = CSA2ForwardState(
        metadata=metadata,
        swa_kv=torch.zeros(1, 512, device="cuda", dtype=torch.bfloat16),
        index_q=torch.ones(1, heads, 128, device="cuda", dtype=torch.bfloat16),
        index_weights=torch.full((1, heads), 1.0 / heads, device="cuda"),
    )
    return layout, manager, metadata, state


@skip_pre_blackwell
@torch.inference_mode()
def test_packed_prefill_direct_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate the two contributions to an equal TP gather and check the output slice."""
    from types import SimpleNamespace

    if not _sparse_kernels_available():
        pytest.skip("Packed FP4 prefill MQA requires SM100-family DeepGEMM")
    torch.manual_seed(4311)
    # Exceed Top-K so the all-visible shortcut cannot bypass the gather.
    count, prefix = 4, 180
    layout, _, metadata, state = _single_request_state(heads=32, max_num_tokens=count)
    keys = torch.randn(512, 128, device="cuda", dtype=torch.bfloat16)
    metadata.kv_cache_manager = _StridedOwner(layout, pack_rows(keys, "index"))
    metadata.csa2_num_context_requests = 1
    metadata.csa2_request_query_ranges = [(0, count)]
    metadata.csa2_request_start_positions = [prefix]
    metadata.csa2_request_lengths = [count]
    metadata.csa2_visible_lengths = {
        0: (torch.arange(1, count + 1, device="cuda", dtype=torch.int32) + prefix) // 2
    }
    metadata.csa2_token_requests = torch.zeros(count, device="cuda", dtype=torch.int64)
    state.swa_kv = state.swa_kv.expand(count, -1).contiguous()
    state.index_q, _, state.index_weights = _projected(count)
    indexer = CSA2Indexer(layout, 0, 32, 128)
    _plan_indexer(metadata)
    expected = indexer(state, 0, count).clone()
    metadata.indexer_q_split_threshold = 0
    destinations = []

    def gather(
        source: torch.Tensor, destination: torch.Tensor, group: list[int], name: str | None
    ) -> None:
        assert source.shape == (2, 32)
        assert destination.shape == expected.shape
        assert source.data_ptr() != destination[2 * rank :].data_ptr()
        assert group == [0, 1]
        destinations.append(destination.data_ptr())
        destination.copy_(expected)
        destination[2 * rank : 2 * rank + 2].copy_(source)

    monkeypatch.setattr(torch.ops.trtllm, "allgather_into_tensor", gather)
    for rank in range(2):
        metadata.mapping = SimpleNamespace(
            tp_size=2,
            tp_rank=rank,
            cp_size=1,
            enable_attention_dp=False,
            tp_group=[0, 1],
            tp_group_name="tp",
        )
        metadata.csa2_indices = {}
        _plan_indexer(metadata)
        actual = indexer(state, 0, count)
        assert destinations == [actual.data_ptr()]
        destinations.clear()
        torch.testing.assert_close(_canonical(actual), _canonical(expected), atol=0, rtol=0)


def _assert_state_selection(output, state, owner):
    metadata = state.metadata
    manager = metadata.kv_cache_manager
    width = metadata.csa2_global_max_positions[owner]
    positions = torch.arange(width, device="cuda").unsqueeze(0)
    slots = metadata.global_slot_tile(owner, 0, 1, positions)
    valid = (slots >= 0) & (positions < metadata.csa2_visible_lengths[owner][:, None])
    rows = read_index_rows(manager.get_index_pages(owner), slots.clamp_min(0))
    keys = unpack_rows(rows, 128, "index").float()
    query = unpack_rows(pack_rows(state.index_q, "index"), 128, "index").float()
    scores = (
        torch.einsum("qhd,qkd->qhk", query, keys).relu() * state.index_weights[..., None]
    ).sum(1)
    _assert_selection(output, scores, valid)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_gathered_decode_graph_grows_past_warmup_prefix(monkeypatch):
    layout, manager, metadata, state = _single_request_state()
    metadata.is_cuda_graph = True
    # More index heads than the native paged kernels serve: decode rows are packed.
    manager.layout = dataclasses.replace(layout, index_heads=128)
    _plan_indexer(metadata)
    indexer = CSA2Indexer(layout, 0, 8, 128)
    calls = []
    original = indexer._call_mqa_logits

    def logits(*args, **kwargs):
        calls.append(kwargs["max_seqlen_k"])
        return original(*args, **kwargs)

    monkeypatch.setattr(indexer, "_call_mqa_logits", logits)
    # Exercise the packed decode path independently of native head coverage.
    monkeypatch.setattr(metadata, "prepare_indexer", lambda layer, **_: None)
    monkeypatch.setattr(
        indexer,
        "_call_paged_mqa_logits",
        lambda *a, **kw: pytest.fail("Unavailable native staging requires the packed path"),
    )
    for _ in range(3):
        output = indexer(state, 0, 1)
    # Decode graphs score the admitted bound so replays see newly published keys.
    assert calls == [128] * 3
    torch.testing.assert_close(
        _canonical(output)[0, :2], torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = indexer(state, 0, 1)
    for length, second_page in ((96, 1), (96, 2), (0, -1), (65, 1)):
        metadata.csa2_visible_lengths[0].fill_(length)
        metadata.csa2_global_page_tables[0][0, 1] = second_page
        graph.replay()
        torch.cuda.synchronize()
        _assert_state_selection(output, state, 0)
        if length > 64:
            assert bool((output >= 64).any())
    assert bool((manager.storage == 77).all())


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_paged_metadata_eager_growth_reuses_bounded_arena():
    layout, manager, metadata, state = _single_request_state(32, two_owners=True)
    metadata.is_cuda_graph = False
    previous = None
    previous_capacity = 0
    for visible in (1, 2, 31, 32, 63, 64, 65, 66, 96, 127, 128):
        metadata.csa2_request_start_positions = [visible * 2 - 1]
        metadata.csa2_visible_lengths[0].fill_(visible)
        metadata.csa2_visible_lengths[1].fill_(visible * 2)
        for owner in layout.kv_source_layer_ids:
            binding = metadata.prepare_indexer(owner)
            assert len(metadata._csa2_indexer_workspaces) == 1
            # Index pages are read in place; only descriptors are retained,
            # and not per exact sequence length or per owner.
            assert (
                binding.csa2_indexer_k_cache.data_ptr() == manager.get_index_pages(owner).data_ptr()
            )
            capacity = binding.csa2_indexer_block_table.numel()
            pointer = binding.csa2_indexer_block_table.data_ptr()
            if previous is not None and capacity == previous_capacity:
                assert pointer == previous
            previous, previous_capacity = pointer, capacity
    assert previous_capacity <= 4
    # A changed packed-query geometry must replace its eager arena too.
    metadata.csa2_request_query_ranges = [(0, 2)]
    metadata.csa2_request_lengths = [2]
    metadata.csa2_request_start_positions = [0]
    metadata.csa2_token_requests = torch.zeros(2, device="cuda", dtype=torch.int64)
    metadata.csa2_visible_lengths = {
        owner: torch.ones(2, device="cuda", dtype=torch.int32)
        for owner in layout.kv_source_layer_ids
    }
    metadata.prepare_indexer(0)
    assert len(metadata._csa2_indexer_workspaces) == 1


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_native_graph_switches_ratio_two_and_one_owner():
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Native FP4 paged CSA2 integration requires SM100 family")
    layout, manager, metadata, state = _single_request_state(32, two_owners=True)
    metadata.is_cuda_graph = True
    indexers = [CSA2Indexer(layout, owner, 32, 128) for owner in layout.kv_source_layer_ids]

    def run():
        # Each output is independently owned even though both calls reuse
        # the same descriptor buffers; each owner reads its own index pages.
        return tuple(indexer(state, 0, 1) for indexer in indexers)

    for _ in range(3):
        run()
    pointers = []
    for owner in layout.kv_source_layer_ids:
        metadata.prepare_indexer(owner)
        pointers.append(
            (
                metadata.csa2_indexer_k_cache.data_ptr(),
                metadata.csa2_indexer_block_table.data_ptr(),
                metadata.csa2_indexer_scheduler_metadata.data_ptr(),
            )
        )
    assert pointers[0][1] == pointers[1][1]
    assert pointers[0][0] == manager.get_index_pages(0).data_ptr()
    assert pointers[1][0] == manager.get_index_pages(1).data_ptr()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    for first, second in ((65, 129), (1, 2), (0, 0), (96, 191)):
        metadata.csa2_visible_lengths[0].fill_(first)
        metadata.csa2_visible_lengths[1].fill_(second)
        state.index_q.neg_()
        graph.replay()
        torch.cuda.synchronize()
        for owner, output in enumerate(outputs):
            _assert_state_selection(output, state, owner)
            binding = metadata.prepare_indexer(owner)
            assert pointers[owner] == (
                binding.csa2_indexer_k_cache.data_ptr(),
                binding.csa2_indexer_block_table.data_ptr(),
                binding.csa2_indexer_scheduler_metadata.data_ptr(),
            )
    assert len(metadata._csa2_indexer_workspaces) == 1


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_paged_descriptors_refresh_when_the_manager_changes():
    """Target and draft managers share the descriptor arena and advance serials in lockstep."""
    layout, manager, metadata, state = _single_request_state()
    metadata.is_cuda_graph = True
    metadata.csa2_visible_lengths[0].fill_(96)
    assert metadata.prepare_indexer(0) is metadata
    assert metadata.csa2_indexer_block_table.tolist() == [[0, 1]]
    keys = torch.ones(512, 128, device="cuda", dtype=torch.bfloat16)
    draft = _StridedOwner(layout, pack_rows(keys, "index"))
    metadata.kv_cache_manager = draft
    metadata.csa2_global_page_tables[0].copy_(
        torch.tensor([[3, 2]], device="cuda", dtype=torch.int32)
    )
    # Same forward serial, different manager: descriptors must follow the draft.
    assert metadata.prepare_indexer(0) is metadata
    assert metadata.csa2_indexer_k_cache.data_ptr() == draft.index_pages.data_ptr()
    assert metadata.csa2_indexer_block_table.tolist() == [[3, 2]]


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("heads", [2, 8, 16, 32, 64])
@pytest.mark.parametrize("use_dsl", [False, True])
@torch.inference_mode()
def test_native_paged_head_coverage_and_optional_dsl(monkeypatch, heads, use_dsl):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Native FP4 paged variants require SM100")
    layout, _, metadata, state = _single_request_state(heads=heads)
    metadata.is_cuda_graph = True
    metadata.csa2_visible_lengths[0].fill_(96)
    indexer = CSA2Indexer(
        layout, 0, heads, 128, options=CSA2Params(use_cute_dsl_paged_mqa_logits=use_dsl)
    )
    calls = []
    native = indexer._paged_mqa_logits

    def record(*args, **kwargs):
        calls.append(True)
        return native(*args, **kwargs)

    monkeypatch.setattr(indexer, "_paged_mqa_logits", record)
    for _ in range(3):
        output = indexer(state, 0, 1)
    assert len(calls) == 3
    _assert_state_selection(output, state, 0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = indexer(state, 0, 1)
    for length, page in ((65, 1), (96, 2), (0, -1)):
        metadata.csa2_visible_lengths[0].fill_(length)
        metadata.csa2_global_page_tables[0][0, 1] = page
        graph.replay()
        _assert_state_selection(output, state, 0)


def _temporal_gvr_case(monkeypatch, emission, *, page_holes=False, candidate_source=False):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Temporal GVR requires SM100")
    torch.manual_seed(7302)
    width, heads = 65536, 64
    layout = CSA2Layout(
        (1,),
        (0,),
        (0,),
        index_topk=512,
        candidate_source_layer_id=0 if candidate_source else None,
        candidate_topk_blocks=4,
    )
    manager = _StridedOwner(
        layout, pack_rows(torch.randn(width, 128, device="cuda", dtype=torch.bfloat16), "index")
    )
    manager.epoch = 1
    manager.request_epoch = lambda request: manager.epoch
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=1)
    metadata.kv_cache_manager = manager
    metadata.mapping = Mapping()
    metadata.request_ids = [13]
    metadata._num_ctx_tokens = 0
    metadata._num_contexts = 0
    metadata._num_tokens = 1
    metadata._num_generations = 1
    metadata.csa2_kv_sources = {0: 0}
    metadata.csa2_num_context_requests = 0
    metadata.csa2_request_query_ranges = [(0, 1)]
    metadata.csa2_request_start_positions = [32767]
    metadata.csa2_request_lengths = [1]
    metadata.csa2_global_max_positions = {0: width}
    metadata.csa2_global_page_sizes = {0: 128}
    metadata.csa2_global_page_tables = {
        0: torch.arange(width // 128, device="cuda", dtype=torch.int32)[None, :]
    }
    if page_holes:
        metadata.csa2_global_page_tables[0][0, 2] = -1
    metadata.csa2_visible_lengths = {0: torch.tensor([32768], device="cuda", dtype=torch.int32)}
    metadata.csa2_token_requests = torch.zeros(1, device="cuda", dtype=torch.int64)
    metadata.csa2_indices = {}
    metadata.csa2_candidates = {}
    metadata.csa2_candidate_blocks = {}
    metadata.csa2_candidate_counts = {}
    metadata.indexer_max_chunk_size = 16
    metadata.indexer_q_split_threshold = -1
    _plan_indexer(metadata)
    metadata._csa2_forward_serial = 0
    state = CSA2ForwardState(
        metadata=metadata,
        swa_kv=torch.zeros(1, 512, device="cuda", dtype=torch.bfloat16),
        index_q=torch.randn(1, heads, 128, device="cuda", dtype=torch.bfloat16),
        index_weights=torch.rand(1, heads, device="cuda") / heads,
    )
    if page_holes:
        state.index_weights.neg_()
    indexer = CSA2Indexer(
        layout,
        0,
        heads,
        128,
        options=CSA2Params(
            enable_heuristic_topk=True,
            use_self_sampling_topk=False,
            use_cute_dsl_paged_mqa_logits=emission,
            use_gvr_emission=emission,
        ),
    )
    assert indexer.top_k.needs_gvr_prior
    resets, emitted = [], []
    original_reset = indexer.top_k.reset_gvr_emission_rows
    original_logits = indexer._paged_mqa_logits

    def reset(rows):
        resets.append(True)
        original_reset(rows)

    def logits(*args, **kwargs):
        emitted.append(bool(kwargs.get("emission_kwargs")))
        return original_logits(*args, **kwargs)

    monkeypatch.setattr(indexer.top_k, "reset_gvr_emission_rows", reset)
    monkeypatch.setattr(indexer, "_paged_mqa_logits", logits)
    metadata.is_cuda_graph = True
    for _ in range(3):
        output = indexer(state, 0, 1)
    _assert_state_selection(output, state, 0)
    assert any(emitted) == emission
    metadata.is_cuda_graph = True
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = indexer(state, 0, 1)
        # No consumer layer joins the source's side-stream publication in this capture.
        metadata.wait_candidates(0)
    graph.replay()
    for start, epoch, expect_hint in ((32768, 1, True), (32769, 2, False), (511, 2, False)):
        metadata.csa2_request_start_positions = [start]
        metadata.csa2_visible_lengths[0].fill_(start + 1)
        manager.epoch = epoch
        metadata._csa2_forward_serial += 1
        resets_before = len(resets)
        prior = metadata.prepare_indexer_prior(0, 512)
        assert bool((prior >= 0).any()) == expect_hint
        if not expect_hint:
            assert len(resets) > resets_before
        state.index_q.copy_(torch.randn_like(state.index_q))
        if page_holes:
            metadata.csa2_global_page_tables[0][0, 2] = 2 if expect_hint else -1
        graph.replay()
        _assert_state_selection(output, state, 0)
        if candidate_source:
            candidates = metadata.csa2_candidates[0]
            assert candidates.shape == (1, 32)
            slots = metadata.global_slot_tile(0, 0, 1, candidates)
            assert bool(((candidates < 0) | (slots >= 0)).all())


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("emission", [False, True])
@torch.inference_mode()
def test_temporal_gvr_prior_rewind_epoch_and_graph(monkeypatch, emission):
    _temporal_gvr_case(monkeypatch, emission)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("candidate_source", [False, True])
@torch.inference_mode()
def test_emission_masks_page_holes_and_signed_scores(monkeypatch, candidate_source):
    _temporal_gvr_case(monkeypatch, True, page_holes=True, candidate_source=candidate_source)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_packed_query_state_avoids_requantization(monkeypatch):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Packed-query native integration requires SM100")
    layout, _, metadata, state = _single_request_state(heads=64)
    metadata.is_cuda_graph = True
    metadata.csa2_visible_lengths[0].fill_(96)
    indexer = CSA2Indexer(layout, 0, 64, 128)
    expected = indexer(state, 0, 1)
    packed = pack_rows(state.index_q, "index")
    state.index_q = packed[..., :64].contiguous().view(torch.int8)
    state.index_q_scale = packed[..., 64:].contiguous().view(torch.int32).squeeze(-1)
    calls = []
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import indexer as implementation

    native_pack = implementation.pack_index_queries_split

    def record(*args, **kwargs):
        calls.append(True)
        return native_pack(*args, **kwargs)

    monkeypatch.setattr(implementation, "pack_index_queries_split", record)
    for _ in range(3):
        actual = indexer(state, 0, 1)
    torch.testing.assert_close(actual, expected)
    assert not calls
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = indexer(state, 0, 1)
    graph.replay()
    torch.testing.assert_close(actual, expected)
    assert not calls


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["eager", "bounded_graph", "growing_graph"])
@torch.inference_mode()
def test_decode_short_skip_respects_graph_admission(monkeypatch, mode):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Native decode routing check requires SM100")
    layout, manager, metadata, state = _single_request_state(heads=64)
    metadata.is_cuda_graph = mode != "eager"
    if mode == "bounded_graph":
        metadata.csa2_global_max_positions[0] = 16
    metadata.csa2_visible_lengths[0].fill_(12)
    metadata.csa2_request_start_positions = [23]
    indexer = CSA2Indexer(layout, 0, 64, 128)
    calls = []
    native = indexer._paged_mqa_logits

    def record(*args, **kwargs):
        if mode != "growing_graph":
            pytest.fail("Eligible short decode must skip paged MQA")
        calls.append(True)
        return native(*args, **kwargs)

    monkeypatch.setattr(indexer, "_paged_mqa_logits", record)
    if mode != "growing_graph":

        def unexpected(*args, **kwargs):
            pytest.fail("Eligible short decode must not gather/repack indexer cache")

        monkeypatch.setattr(indexer, "_call_mqa_logits", unexpected)
    for _ in range(3):
        output = indexer(state, 0, 1)
    _assert_state_selection(output, state, 0)
    if mode == "eager":
        metadata.csa2_global_page_tables[0][0, 0] = -1
        output = indexer(state, 0, 1)
        assert bool((output == -1).all())
        return
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = indexer(state, 0, 1)
    metadata.csa2_visible_lengths[0].fill_(96 if mode == "growing_graph" else 16)
    graph.replay()
    _assert_state_selection(output, state, 0)
    assert bool(calls) == (mode == "growing_graph")


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_short_candidate_source_still_computes_block_scores(monkeypatch):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Native candidate-source routing check requires SM100")
    _, manager, metadata, state = _single_request_state(heads=64)
    layout = CSA2Layout(
        (1,),
        (0,),
        (0,),
        candidate_source_layer_id=0,
        candidate_topk_blocks=2,
        candidate_block_size=4,
        index_topk=32,
    )
    manager.layout = layout
    metadata.csa2_global_page_sizes[0] = 128
    metadata.csa2_global_max_positions[0] = 16
    metadata.csa2_visible_lengths[0].fill_(4)
    metadata.csa2_request_start_positions = [3]
    indexer = CSA2Indexer(layout, 0, 64, 128)
    calls = []
    native = indexer._paged_mqa_logits

    def record(*args, **kwargs):
        calls.append(True)
        return native(*args, **kwargs)

    monkeypatch.setattr(indexer, "_paged_mqa_logits", record)
    output = indexer(state, 0, 1)
    assert len(calls) == 1
    assert metadata.csa2_candidates[0].shape == (1, 8)
    _assert_state_selection(output, state, 0)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("query_width", [3, 17])
@torch.inference_mode()
def test_live_acceptance_graph_refreshes_native_paged_indexer(monkeypatch, query_width):
    """Real native FP4 logits/scheduler follow changed accepted device endpoints."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Native FP4 paged logits require SM100 family")
    from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
        pack_rows,
        unpack_rows,
    )
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    layout, manager, metadata, state = _single_request_state(
        32, two_owners=True, max_num_tokens=query_width
    )
    manager.max_total_draft_tokens = query_width - 1
    metadata.is_cuda_graph = True
    metadata._num_tokens = query_width
    metadata.csa2_request_query_ranges = [(0, query_width)]
    metadata.csa2_request_lengths = [query_width]
    metadata.csa2_request_start_positions = [127]
    device = torch.device("cuda")
    metadata._csa2_ready_for_kv_update = True
    metadata._csa2_query_base = torch.tensor([127], dtype=torch.int32, device=device)
    metadata._csa2_query_lengths = torch.tensor([query_width], dtype=torch.int32, device=device)
    metadata._csa2_query_offsets = torch.arange(query_width, dtype=torch.int32, device=device)
    metadata.csa2_token_requests = torch.zeros(query_width, dtype=torch.int64, device=device)
    metadata.csa2_positions = torch.empty(query_width, dtype=torch.int32, device=device)
    metadata.csa2_replay_start_positions = torch.zeros(1, dtype=torch.int64, device=device)
    metadata._csa2_swa_page_tables = {
        owner: torch.tensor([[0, 1]], dtype=torch.int32, device=device) for owner in (0, 1)
    }
    metadata._csa2_buffers = {}
    metadata._csa2_swa_descriptors = metadata._swa_table_descriptors(2)
    metadata._csa2_swa_ratios = metadata._swa_ratio_tensor(layout.compress_ratios)
    # The forward resolves the SWA slots; keep them for the checks.
    kept = {
        owner: tuple(torch.empty(query_width, dtype=torch.int64, device=device) for _ in range(2))
        for owner in (0, 1)
    }
    metadata._csa2_source_geometry = {
        owner: (metadata._csa2_query_base, metadata._csa2_query_lengths) for owner in (0, 1)
    }
    metadata.csa2_main_write_slots = {
        owner: torch.empty(query_width, dtype=torch.int64, device=device) for owner in (0, 1)
    }
    metadata._csa2_compressed_positions = {
        owner: torch.empty(query_width, dtype=torch.int32, device=device) for owner in (0, 1)
    }
    metadata._csa2_compression = {
        0: CSA2CompressionBatch(
            torch.empty(0, device=device),
            torch.empty(0, device=device),
            torch.empty(0, device=device),
            torch.empty(0, device=device),
            torch.empty(1, dtype=torch.int32, device=device),
            torch.empty(1, dtype=torch.int32, device=device),
            torch.tensor([0, query_width], dtype=torch.int32, device=device),
            torch.empty(2, dtype=torch.int32, device=device),
            query_width,
            128,
            query_width,
        )
    }
    metadata._csa2_owner_descriptors = metadata._owner_slot_descriptors()
    state.index_q = state.index_q.expand(query_width, -1, -1).clone()
    state.index_weights = state.index_weights.expand(query_width, -1).clone()
    state.swa_kv = state.swa_kv.expand(query_width, -1).clone()
    indexers = [CSA2Indexer(layout, owner, 32, 128) for owner in (0, 1)]
    for indexer in indexers:
        monkeypatch.setattr(
            indexer,
            "_call_mqa_logits",
            lambda *a, **kw: pytest.fail("Expected native paged logits, not gathered fallback"),
        )

    def run():
        metadata.on_update_kv_lens()
        metadata._ensure_swa_slots()  # As entering the first layer does.
        for owner in (0, 1):
            kept[owner][0].copy_(metadata.csa2_swa_write_slots[owner])
            kept[owner][1].copy_(metadata.csa2_visible_lengths[owner])
        return tuple(indexer(state, 0, query_width) for indexer in indexers)

    metadata.kv_lens_cuda[0] = 130
    for _ in range(3):
        run()
    pointers = (
        metadata.csa2_positions.data_ptr(),
        metadata.csa2_main_write_slots[0].data_ptr(),
        metadata.csa2_indexer_scheduler_metadata.data_ptr(),
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run()
    for endpoint in (129, 130, 128, 131):
        metadata.kv_lens_cuda[0] = endpoint
        state.index_q.neg_()
        graph.replay()
        torch.cuda.synchronize()
        positions = torch.arange(endpoint - query_width, endpoint, device=device)
        torch.testing.assert_close(metadata.csa2_positions.long(), positions)
        torch.testing.assert_close(kept[0][0], positions)
        for owner, selected in enumerate(output):
            ratio = layout.compress_ratios[owner]
            visible = (positions + 1) // ratio
            torch.testing.assert_close(kept[owner][1], visible)
            groups = list(range((endpoint - query_width) // ratio, endpoint // ratio))
            assert metadata.csa2_main_write_slots[owner].tolist() == groups + [-1] * (
                query_width - len(groups)
            )
            width = metadata.csa2_global_max_positions[owner]
            logical = torch.arange(width, device=device).expand(query_width, -1)
            slots = metadata.global_slot_tile(owner, 0, query_width, logical)
            keys = unpack_rows(
                read_index_rows(manager.get_index_pages(owner), slots.clamp_min(0)), 128, "index"
            ).float()
            query = unpack_rows(pack_rows(state.index_q, "index"), 128, "index").float()
            scores = (
                torch.einsum("qhd,qkd->qhk", query, keys).relu() * state.index_weights[..., None]
            ).sum(1)
            _assert_selection(selected, scores, (slots >= 0) & (logical < visible[:, None]))
        batch = metadata._csa2_compression[0]
        assert batch.start_positions.item() == endpoint - query_width
        assert batch.kv_lengths.item() == endpoint
        assert batch.cu_compressed_lengths.tolist() == [
            0,
            endpoint // 2 - (endpoint - query_width) // 2,
        ]
        # The serialized ratio-one owner ran last, so its native scheduling
        # inputs and refreshed schedule occupy the shared arena now.
        expected_context = (positions + 1).int().clamp_min(1)[:, None]
        torch.testing.assert_close(metadata.csa2_indexer_context_lengths, expected_context)
        # One request of up to four queries is scheduled per request.
        expected_schedule = get_paged_mqa_logits_metadata(
            expected_context.view(-1, query_width if query_width <= 4 else 1),
            64,
            torch.cuda.get_device_properties(device).multi_processor_count,
        )
        torch.testing.assert_close(metadata.csa2_indexer_scheduler_metadata, expected_schedule)
        assert pointers == (
            metadata.csa2_positions.data_ptr(),
            metadata.csa2_main_write_slots[0].data_ptr(),
            metadata.csa2_indexer_scheduler_metadata.data_ptr(),
        )


@pytest.mark.skipif(
    not _sparse_kernels_available(), reason="Candidate consumers need DeepGEMM sparse MQA logits"
)
def test_candidates_pin_latest_block_and_mask_future():
    # Older blocks score higher, but a one-block budget keeps the newest visible
    # block; its positions at or past the visible length 21 (scored highest) are masked.
    values = [6.0] * 8 + [4.0] * 8 + [1.0, 2.0, 3.0, 0.5, 0.25, 6.0, 6.0, 6.0]
    keys = torch.tensor(values, dtype=torch.bfloat16)[:, None].expand(-1, 128)
    layout, state = _selection_state(1, keys, torch.tensor([21]))
    _run_indexer(layout, 0, state)
    candidates = state.metadata.csa2_candidates[0]
    assert candidates[:, :8].tolist() == [[16, 17, 18, 19, 20, -1, -1, -1]]
    assert bool((candidates[:, 8:] == -1).all())
    state.main_kv = state.index_k = None
    _run_indexer(layout, 1, state)
    assert _canonical(state.metadata.csa2_indices[1]).tolist() == [[16, 17, 18]]


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("queries,width", [(0, 0), (0, 8), (2, 0), (2, 8)])
def test_empty_visibility(queries, width):
    layout, state = _selection_state(
        queries,
        torch.zeros(width, 128, dtype=torch.bfloat16),
        torch.zeros(queries, dtype=torch.int32),
    )
    _run_indexer(layout, 0, state)
    assert state.metadata.csa2_indices[0].shape == (queries, 3)
    assert torch.all(state.metadata.csa2_indices[0] == -1)
    assert torch.all(state.metadata.csa2_candidates[0] == -1)


@pytest.mark.skipif(
    not _sparse_kernels_available(), reason="Candidate consumers need DeepGEMM sparse MQA logits"
)
def test_full_reuse_reindex_private_swa_and_shared_sink():
    outputs, routing, cache, batch = _run_modes("cuda")
    assert routing.csa2_indices[0].tolist() == [[0]]
    assert routing.csa2_indices[2].tolist() == [[1]]
    # q=0 means selected global KV, private SWA, and sink each get 1/3.
    for actual, expected in zip(outputs, [2.0, 3.0, 5.0]):
        torch.testing.assert_close(
            actual.float(), torch.full_like(actual.float(), expected), atol=0.02, rtol=0
        )
    layout = CSA2Layout((1, 1), (0,), (0,))
    with pytest.raises(ValueError, match="across forwards"):
        routing.enter_layer(layout.layer(0))
    device = batch.csa2_token_requests.device
    q = torch.zeros(1, 1, 128, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="source did not run"):
        batch.reset_routing()
        _prediction_reference(layout, 1, q, q[:, 0], torch.zeros(1, device=device), batch)


@pytest.mark.skipif(
    not _sparse_kernels_available(), reason="Candidate consumers need DeepGEMM sparse MQA logits"
)
def test_all_modes_cuda_graph_changed_routing():
    # Preserve the independent analytical oracle before exercising replay changes.
    outputs, routing, _, _ = _run_modes("cuda")
    torch.cuda.synchronize()
    assert routing.csa2_indices[2].tolist() == [[1]]
    torch.testing.assert_close(outputs[-1], torch.full_like(outputs[-1], 5.0), atol=0.02, rtol=0)
    _run_modes("cuda", graph_replay=True)


# Candidate blocks (of 8 positions) hand-published by the decode fixtures: an
# unordered list with a duplicate and an out-of-range block, as a source would
# never publish them but the publication helper below must normalize them.
_MANUAL_BLOCKS = [22, 0, 15, 16, 23, 22, 40, 4]


def _publish_manual_candidates(metadata, layer, block_ids, block_size=8):
    """Publish hand-written candidate blocks the way a candidate source does.

    Per query row the blocks are filtered to visible, allocated positions,
    sorted and de-duplicated; the positions form a valid prefix per row, the
    sparse block ids repeat the last valid block, and ``counts`` holds the valid
    column count. Existing publications are updated in place so captured graphs
    keep reading the same buffers. Also binds the generation-row -> request map.
    """
    visible = metadata.csa2_visible_lengths[layer + 1].to(torch.int64)
    count = visible.shape[0]
    device = visible.device
    max_positions = metadata.csa2_global_max_positions[0]
    table = metadata.csa2_global_page_tables[0]
    page_size = metadata.csa2_global_page_sizes[0]
    requests = metadata.csa2_token_requests.long()
    width = -(-len(block_ids) // 4) * 4 * block_size
    ids = torch.tensor(sorted(set(block_ids)), dtype=torch.int64, device=device)
    first = ids * block_size
    page = table[requests[:, None], (first // page_size).clamp(0, table.shape[1] - 1)]
    reachable = (first[None, :] < visible[:, None]) & (first[None, :] < max_positions)
    reachable &= page >= 0
    sentinel = torch.iinfo(torch.int32).max
    ordered = torch.where(reachable, ids, sentinel).sort(dim=1).values
    positions = ordered[..., None] * block_size + torch.arange(block_size, device=device)
    valid = (ordered != sentinel)[..., None] & (positions < visible[:, None, None])
    candidates = F.pad(
        torch.where(valid, positions, -1).flatten(1),
        (0, width - ids.numel() * block_size),
        value=-1,
    ).int()
    num_valid = (ordered != sentinel).sum(1, keepdim=True)
    last = torch.where(num_valid > 0, ordered.gather(1, (num_valid - 1).clamp_min(0)), 0)
    blocks = torch.where(ordered == sentinel, last, ordered)
    blocks = torch.cat((blocks, last.expand(-1, width // block_size - blocks.shape[1])), 1).int()
    counts = (candidates >= 0).sum(1, keepdim=True).int()
    for store, value in (
        (metadata.csa2_candidates, candidates),
        (metadata.csa2_candidate_blocks, blocks),
        (metadata.csa2_candidate_counts, counts),
    ):
        if layer in store and store[layer].shape == value.shape:
            store[layer].copy_(value)
        else:
            store[layer] = value.clone()
    contexts = metadata.csa2_num_context_requests
    ranges = metadata.csa2_request_query_ranges
    decode_start = ranges[contexts][0] if contexts < len(ranges) else count
    rows = (requests[decode_start:] - contexts).int()
    existing = getattr(metadata, "csa2_decode_row_requests", None)
    # Captured graphs read this map by address as well: update it in place.
    if existing is not None and existing.shape == rows.shape:
        existing.copy_(rows)
    else:
        metadata.csa2_decode_row_requests = rows


def _candidate_decode_fixture(*, mixed=False, random=False):
    layout = CSA2Layout(
        (1, 1), (0,), (0, 1), candidate_source_layer_id=0, candidate_topk_blocks=32, index_topk=4
    )
    torch.manual_seed(7413)
    identifiers = ((torch.arange(512, device="cuda") * 37) % 512) ^ 173
    identifiers[52], identifiers[436] = 511, 510
    keys = torch.zeros(512, 128, dtype=torch.bfloat16, device="cuda")
    keys[:, :9] = ((identifiers[:, None] >> torch.arange(9, device="cuda")) & 1).bfloat16()
    if random:
        keys.normal_()
    manager = _StridedOwner(layout, pack_rows(keys, "index"))
    manager.max_total_draft_tokens = 1
    count = 4 if mixed else 3
    metadata = CSA2TrtllmMetadata(max_num_requests=3 if mixed else 2, max_num_tokens=count)
    metadata.kv_cache_manager = manager
    metadata.mapping = Mapping()
    metadata.is_cuda_graph = True
    metadata.csa2_kv_sources = {0: 0, 1: 0}
    metadata.csa2_num_context_requests = int(mixed)
    metadata.csa2_request_query_ranges = [(0, 1), (1, 3), (3, 4)] if mixed else [(0, 2), (2, 3)]
    metadata.csa2_request_start_positions = [191, 191, 192] if mixed else [191, 192]
    metadata.csa2_request_lengths = [1, 2, 1] if mixed else [2, 1]
    metadata.csa2_global_max_positions = {0: 256}
    metadata.csa2_global_page_sizes = {0: 128}
    metadata.csa2_global_page_tables = {
        0: torch.tensor(
            [[3, 2], [1, 0], [2, 3]] if mixed else [[1, 0], [2, 3]],
            dtype=torch.int32,
            device="cuda",
        )
    }
    metadata.csa2_visible_lengths = {1: torch.full((count,), 192, dtype=torch.int64, device="cuda")}
    metadata.csa2_token_requests = torch.tensor([0, 1, 1, 2] if mixed else [0, 0, 1], device="cuda")
    metadata.csa2_indices = {}
    metadata.csa2_candidates = {}
    metadata.csa2_candidate_blocks = {}
    metadata.csa2_candidate_counts = {}
    _publish_manual_candidates(metadata, 0, _MANUAL_BLOCKS)
    metadata.indexer_max_chunk_size = 16
    metadata.indexer_q_split_threshold = -1
    _plan_indexer(metadata)
    q = torch.zeros(count, 32, 128, dtype=torch.bfloat16, device="cuda")
    q[:, :9, :9] = torch.eye(9, dtype=torch.bfloat16, device="cuda")
    weights = torch.zeros(count, 32, device="cuda")
    for row in range(count):
        weights[row, :9] = 2.0 ** (
            torch.arange(9, device="cuda") if row % 2 else torch.arange(8, -1, -1, device="cuda")
        )
    if random:
        q.normal_()
        weights.uniform_(0, 1.0 / 32)
    state = CSA2ForwardState(
        metadata=metadata,
        swa_kv=torch.zeros(count, 512, dtype=torch.bfloat16, device="cuda"),
        index_q=q,
        index_weights=weights,
    )
    indexer = CSA2Indexer(
        layout, 1, 32, 128, options=CSA2Params(layout=layout, skip_indexer_for_short_seqs=False)
    )
    return indexer, state


def _candidate_decode_run(indexer, state, monkeypatch):
    """Run the consumer.

    Returns the selection, the masked scores of every query in the order of its
    published candidate columns (whatever column order the scoring path used),
    and the number of sparse kernel calls per path.
    """
    metadata = state.metadata
    captured, calls = [], {"sparse_prefill": 0, "sparse_paged": 0}
    select = indexer._select_mapped_logits
    sparse = indexer._sparse_candidate_logits
    candidates = metadata.csa2_candidates[0]
    width = max(metadata.csa2_global_max_positions[0], int(candidates.max()) + 1)
    rows_done = [0]

    def collect(logits, positions, output, counts, *args, **kwargs):
        rows = slice(rows_done[0], rows_done[0] + logits.shape[0])
        rows_done[0] += logits.shape[0]
        visible = metadata.csa2_visible_lengths[indexer.layer_idx][rows]
        columns = torch.arange(positions.shape[1], device=logits.device)
        valid = (columns < counts.reshape(-1, 1)) & (positions >= 0)
        valid &= positions < visible[:, None]
        scores = logits[:, : positions.shape[1]].float().masked_fill(~valid, -torch.inf)
        # Re-key the scores from the path's column order to the candidate order.
        by_position = torch.full((logits.shape[0], width + 1), -torch.inf, device=logits.device)
        by_position.scatter_(1, torch.where(valid, positions.long(), width), scores)
        ordered = by_position.gather(1, candidates[rows].clamp_min(0).long())
        captured.append(ordered.masked_fill(candidates[rows] < 0, -torch.inf))
        return select(logits, positions, output, counts, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(indexer, "_select_mapped_logits", collect)

        def count_sparse(*args, **kwargs):
            calls["sparse_paged" if kwargs.get("paged") is not None else "sparse_prefill"] += 1
            return sparse(*args, **kwargs)

        context.setattr(indexer, "_sparse_candidate_logits", count_sparse)
        output = indexer(state, 0, state.swa_kv.shape[0]).clone()
    return output, torch.cat(captured), calls


def _reference_candidate_scores(indexer, state):
    """FP32 scores of every published candidate column from decoded index rows and queries.

    Columns without a backed slot or beyond the query's visible length are ``-inf``.
    """
    metadata = state.metadata
    candidates = metadata.csa2_candidates[0]
    count = candidates.shape[0]
    slots = metadata.global_slot_tile(indexer.layer_idx, 0, count, candidates)
    pages = metadata.kv_cache_manager.get_index_pages(0)
    keys = unpack_rows(read_index_rows(pages, slots), 128, "index", torch.float32)
    queries = unpack_rows(pack_rows(state.index_q, "index"), 128, "index", torch.float32)
    scores = (
        torch.einsum("qhd,qkd->qhk", queries, keys).relu() * state.index_weights[..., None]
    ).sum(1)
    visible = metadata.csa2_visible_lengths[indexer.layer_idx][:count]
    valid = (slots >= 0) & (candidates >= 0) & (candidates < visible[:, None])
    return scores.masked_fill(~valid, -torch.inf)


def _bf16_tolerance(scores):
    """Absolute tolerance for bf16 sparse logits against fp32 reference scores."""
    finite = scores[torch.isfinite(scores)]
    return float(finite.abs().max()) * 2**-7 if finite.numel() else 0.0


def _check_candidate_multiset(output, scores, candidates, tolerance):
    from collections import Counter

    for row in range(output.shape[0]):
        ids = output[row][output[row] >= 0].tolist()
        valid = scores[row] > -torch.inf
        possible = Counter(candidates[row][valid].tolist())
        assert not (Counter(ids) - possible)
        values = [scores[row][candidates[row] == identity][0] for identity in ids]
        actual = torch.stack(values).sort(descending=True).values if values else scores.new_empty(0)
        expected = scores[row][valid].topk(min(output.shape[1], int(valid.sum()))).values
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=0)


@pytest.mark.skipif(not _sparse_kernels_available(), reason="DeepGEMM sparse MQA logits on SM100")
@pytest.mark.parametrize("mixed", [False, True])
@torch.inference_mode()
def test_candidate_decode_batched_exact_and_mixed(monkeypatch, mixed):
    indexer, state = _candidate_decode_fixture(mixed=mixed)
    # Keep active queries on both requests, plus an empty first query and a hole.
    state.metadata.csa2_visible_lengths[1][0] = 0
    state.metadata.csa2_global_page_tables[0][0, 0] = -1
    _publish_manual_candidates(state.metadata, 0, _MANUAL_BLOCKS)
    candidate = state.metadata.csa2_candidates[0].clone()
    scores = _reference_candidate_scores(indexer, state)
    actual, new_scores, calls = _candidate_decode_run(indexer, state, monkeypatch)
    assert calls == {"sparse_prefill": int(mixed), "sparse_paged": 1}
    # The sparse kernels emit bf16 logits; the decoded reference is fp32.
    torch.testing.assert_close(new_scores, scores, atol=0, rtol=2**-7)
    torch.testing.assert_close(state.metadata.csa2_candidates[0], candidate, atol=0, rtol=0)
    _check_candidate_multiset(actual, scores, candidate, _bf16_tolerance(scores))
    if mixed:
        # SM100 metadata plans no prefix for decode rows, so they must take the
        # native paged sparse decode.
        with monkeypatch.context() as context:
            context.setattr(state.metadata, "prepare_sparse_indexer", lambda *a, **k: None)
            with pytest.raises(ValueError, match="native paged sparse decode"):
                _candidate_decode_run(indexer, state, monkeypatch)
    # An admitted domain wider than the candidate pool changes nothing: only
    # the published candidate blocks are scored.
    state.metadata.csa2_global_max_positions[0] = 257
    _plan_indexer(state.metadata)
    wider, wider_scores, wider_calls = _candidate_decode_run(indexer, state, monkeypatch)
    assert wider_calls == calls
    _check_candidate_multiset(wider, scores, candidate, _bf16_tolerance(scores))
    torch.testing.assert_close(wider_scores, scores, atol=0, rtol=2**-7)


@pytest.mark.skipif(not _sparse_kernels_available(), reason="DeepGEMM sparse MQA logits on SM100")
@torch.inference_mode()
def test_candidate_decode_batched_graph_refresh(monkeypatch):
    indexer, state = _candidate_decode_fixture()
    metadata = state.metadata
    for _ in range(3):
        indexer(state, 0, 3)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = indexer(state, 0, 3)
    pointers = (
        metadata.csa2_indexer_k_cache.data_ptr(),
        metadata.csa2_indexer_block_table.data_ptr(),
    )
    for step, lengths in enumerate(([192, 193, 190], [0, 0, 0], [129, 191, 192])):
        metadata.csa2_visible_lengths[1].copy_(torch.tensor(lengths, device="cuda"))
        metadata.csa2_global_page_tables[0][0, 1] = -1 if step == 0 else 0
        # A source republishes candidates for the new visibility/pages every step
        _publish_manual_candidates(
            metadata, 0, _MANUAL_BLOCKS[step:] + [40 + i for i in range(step)]
        )
        state.index_q[:, :9, :9].copy_(torch.eye(9, device="cuda").roll(step, dims=1))
        scores = _reference_candidate_scores(indexer, state)
        graph.replay()
        torch.cuda.synchronize()
        _check_candidate_multiset(
            actual, scores, metadata.csa2_candidates[0], _bf16_tolerance(scores)
        )
        assert pointers == (
            metadata.csa2_indexer_k_cache.data_ptr(),
            metadata.csa2_indexer_block_table.data_ptr(),
        )


@pytest.mark.skipif(not _sparse_kernels_available(), reason="DeepGEMM sparse MQA logits on SM100")
@pytest.mark.parametrize("phase", ["decode", "prefill"])
@torch.inference_mode()
def test_candidate_batched_random_logits(monkeypatch, phase):
    if phase == "decode":
        indexer, state = _candidate_decode_fixture(random=True)
        actual, new_scores, _ = _candidate_decode_run(indexer, state, monkeypatch)
    else:
        indexer, state = _candidate_prefill_fixture(random=True)
        actual, new_scores, _, _ = _candidate_prefill_run(indexer, state, monkeypatch)
    scores = _reference_candidate_scores(indexer, state)
    candidates = state.metadata.csa2_candidates[0]
    values, columns = scores.topk(actual.shape[1], dim=1)
    expected = torch.where(torch.isfinite(values), candidates.gather(1, columns), -1)
    valid = torch.isfinite(scores)
    assert torch.equal(valid, torch.isfinite(new_scores))
    difference = torch.where(valid, new_scores - scores, 0)
    top = scores.topk(5).values
    gaps = top[:, 3] - top[:, 4]
    # Existing native selection tests allow only 0.005 absolute cutoff error.
    torch.testing.assert_close(new_scores[valid], scores[valid], atol=0.005, rtol=2**-7)
    _check_candidate_multiset(actual, scores, candidates, 0.005 + _bf16_tolerance(scores))
    separated = gaps > 2 * difference.abs().amax(1)
    torch.testing.assert_close(
        _canonical(actual[separated]), _canonical(expected[separated]), atol=0, rtol=0
    )


def _candidate_prefill_fixture(*, random=False):
    indexer, state = _candidate_decode_fixture(mixed=True, random=random)
    metadata = state.metadata
    count = 206
    rows = torch.arange(count, device="cuda") % state.index_q.shape[0]
    state.index_q = state.index_q[rows]
    state.index_weights = state.index_weights[rows]
    state.swa_kv = torch.zeros(count, 512, dtype=torch.bfloat16, device="cuda")
    metadata.is_cuda_graph = False
    metadata.csa2_num_context_requests = 2
    metadata.csa2_request_query_ranges = [(0, 137), (137, 204), (204, 206)]
    metadata.csa2_request_start_positions = [32, 144, 192]
    metadata.csa2_request_lengths = [137, 67, 2]
    metadata.csa2_token_requests = torch.tensor([0] * 137 + [1] * 67 + [2] * 2, device="cuda")
    metadata.csa2_global_page_tables = {
        0: torch.tensor([[1, 0], [2, 3], [0, 1]], device="cuda", dtype=torch.int32)
    }
    metadata.csa2_visible_lengths[1] = torch.cat(
        (
            torch.arange(33, 170, device="cuda"),
            torch.arange(145, 212, device="cuda"),
            torch.tensor([193, 194], device="cuda"),
        )
    )
    metadata.csa2_visible_lengths[1][5] = 0
    metadata.csa2_global_page_tables[0][0, 1] = -1
    _publish_manual_candidates(metadata, 0, _MANUAL_BLOCKS)
    _plan_indexer(metadata)
    return indexer, state


def _candidate_prefill_run(indexer, state, monkeypatch):
    shapes = []
    original_sparse = indexer._sparse_candidate_logits

    def sparse(*args, **kwargs):
        if kwargs.get("paged") is None:
            shapes.append((args[0].shape[0], kwargs["keys"][0].shape[0]))
        return original_sparse(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(indexer, "_sparse_candidate_logits", sparse)
        result = _candidate_decode_run(indexer, state, monkeypatch)
    return (*result, shapes)


@pytest.mark.skipif(not _sparse_kernels_available(), reason="DeepGEMM sparse MQA logits on SM100")
@torch.inference_mode()
def test_candidate_shared_prefill_exact_and_mixed(monkeypatch):
    indexer, state = _candidate_prefill_fixture()
    candidates = state.metadata.csa2_candidates[0].clone()
    scores = _reference_candidate_scores(indexer, state)
    actual, new_scores, calls, shapes = _candidate_prefill_run(indexer, state, monkeypatch)
    assert calls == {"sparse_prefill": 1, "sparse_paged": 1}
    # One sparse logits call over both requests' prefixes at 128-key aligned offsets.
    assert shapes == [(204, 512)]
    torch.testing.assert_close(new_scores, scores, atol=0, rtol=2**-7)
    _check_candidate_multiset(actual, scores, candidates, _bf16_tolerance(scores))
    torch.testing.assert_close(state.metadata.csa2_candidates[0], candidates, atol=0, rtol=0)


@pytest.mark.cpu_only
def test_candidate_shared_prefill_tile_bounds(monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import indexer as implementation

    layout = CSA2Layout(
        (1, 1),
        (0,),
        (0, 1),
        candidate_source_layer_id=0,
        candidate_topk_blocks=1 << 20,
        index_topk=4,
    )
    indexer = CSA2Indexer(layout, 1, 32, 128)
    # The DSV4.1 pool (16K positions) is bounded by the per-query transient budget.
    assert indexer._candidate_prefill_tile_size(16384) == 2340
    # Very wide pools still tile, bounded by the per-query transient budget.
    assert 0 < indexer._candidate_prefill_tile_size(2000000) < 32
    with monkeypatch.context() as limited:
        limited.setattr(implementation, "_INDEXER_MQA_LOGITS_ELEM_BUDGET", 8191)
        assert indexer._candidate_prefill_tile_size(16384) == 1


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "count,layout_name",
    [
        (5, "contiguous"),
        (7, "strided"),
    ],
    ids=[
        "5-contiguous-bf16",
        "7-strided-bf16",
    ],
)
@torch.inference_mode()
def test_query_pack_reuses_exact_index_quantizer(count, layout_name, monkeypatch):
    from types import SimpleNamespace

    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Exact fused query packing requires SM100 family")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(91)
    heads = 32
    shape = (count, heads, 128)
    dtype = torch.bfloat16
    if layout_name == "strided":
        query = torch.empty(count, heads, 256, dtype=dtype, device=device)[..., ::2]
    else:
        query = torch.empty(shape, dtype=dtype, device=device)
    edges = torch.tensor(
        [
            0.0,
            -0.0,
            0.25,
            -0.25,
            0.75,
            -0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5.0,
            6.0,
            6 * 2.0**-126,
            2.0**-126,
            2.0**-125,
            1.0,
            float("inf"),
            -float("inf"),
            float("nan"),
            torch.finfo(torch.bfloat16).max,
        ],
        dtype=dtype,
        device=device,
    )
    values = torch.randn(shape, device=device, dtype=dtype)
    # Separate quantization groups exercise nonfinite and finite edges.
    values.flatten()[: edges.numel() * 32].copy_(edges.repeat_interleave(32))
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=device, dtype=dtype)
    adjacent = torch.cat(
        (
            midpoints,
            torch.nextafter(midpoints, torch.full_like(midpoints, -float("inf"))),
            torch.nextafter(midpoints, torch.full_like(midpoints, float("inf"))),
        )
    )
    offset = edges.numel() * 32
    values.flatten()[offset : offset + adjacent.numel()].copy_(adjacent)
    values.flatten()[offset + 31] = 6  # Force scale=1 for midpoint groups.

    query.copy_(values)
    layer = CSA2Layout((2,), (0,), (0,), index_topk=32)
    indexer = CSA2Indexer(layer, 0, heads, 128)
    state = SimpleNamespace(
        metadata=SimpleNamespace(kv_cache_manager=object()),
        index_q=query,
        index_q_scale=None,
        index_weights=torch.ones(count, heads, device=device),
        swa_kv=torch.empty(count, 512, device=device, dtype=torch.bfloat16),
    )

    def observe(metadata, swa, data, *args, q_scale):
        assert data.is_contiguous() and q_scale.is_contiguous()
        assert data.shape == (count, heads, 64) and q_scale.shape == (count, heads, 4)
        return torch.cat((data.view(torch.uint8), q_scale), dim=-1)

    from tensorrt_llm._torch.attention.backends.sparse.csa2 import kernel

    calls = []
    quantize = kernel.quantize_index_queries

    def witnessed_quantize(values, data, scales):
        calls.append((values.shape, data.shape, scales.shape))
        return quantize(values, data, scales)

    monkeypatch.setattr(kernel, "quantize_index_queries", witnessed_quantize)
    monkeypatch.setattr(indexer, "sparse_attn_indexer", observe)
    expected = pack_rows(query, "index")
    actual = indexer(state, 0, count)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    # The fused quantizer writes the split data/scale outputs directly.
    assert calls == [((count * heads, 128), (count * heads, 64), (count * heads, 4))]
    graph = torch.cuda.CUDAGraph()
    capture_stream = torch.cuda.Stream(device=device)
    assert capture_stream.device == query.device
    with torch.cuda.graph(graph, stream=capture_stream):
        captured = indexer(state, 0, count)
    query.copy_(-values)
    graph.replay()
    torch.testing.assert_close(captured, pack_rows(query, "index"), atol=0, rtol=0)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_constant_rows_retained_only_for_captured_graphs():
    """Eager constants are transient; rows a graph captured stay alive across geometries."""
    indexer = _prepared_indexer()
    device = torch.device("cuda")
    eager = indexer._constant_rows(5, 0, device)
    assert indexer._constant_rows(5, 0, device) is not eager
    assert not indexer.__dict__.get("_constant_row_cache")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = indexer._constant_rows(7, 3, device)
        assert indexer._constant_rows(7, 3, device) is captured
    # Many eager geometries never evict the rows a graph replays against.
    for count in range(1, 200):
        indexer._constant_rows(count, 0, device)
    assert indexer._constant_rows(7, 3, device) is captured
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, torch.full((7,), 3, dtype=torch.int32, device=device))


# ---- DeepGEMM sparse (candidate-only) MQA logits ----


def _sparse_candidate_layout(topk_blocks=4, block_size=8, topk=32):
    """Source layer 0 publishes candidates; Reindex layer 1 consumes them."""
    return CSA2Layout(
        (1, 1),
        (0,),
        (0, 1),
        0,
        candidate_topk_blocks=topk_blocks,
        candidate_block_size=block_size,
        index_topk=topk,
    )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("block_size,sparse_block", [(8, 8), (16, 16), (32, 16)])
def test_publish_candidates_sparse_blocks(block_size, sparse_block):
    source = CSA2Indexer(_sparse_candidate_layout(4, block_size), 0, 32, 128)
    assert source.sparse_block == sparse_block
    ratio = block_size // sparse_block
    torch.manual_seed(4310)
    width = 12 * block_size + 5
    lengths = torch.tensor([width, 3 * block_size + 1, 1, 0], dtype=torch.int32)
    scores = torch.rand(4, width)
    reference = _reference_select_candidate_positions(scores, lengths, 4, block_size)
    # The source scores arrive masked to the visible prefix
    scores = scores.masked_fill(torch.arange(width)[None, :] >= lengths[:, None], -torch.inf)
    source._configure_candidate_topk(width)
    positions, blocks, counts = (
        value.cpu()
        for value in _publish_candidate_rows(source, scores, lengths, 4 * block_size, sparse=True)
    )
    assert blocks.dtype == torch.int32 and blocks.shape == (4, 4 * ratio)
    assert counts.dtype == torch.int32 and counts.shape == (4, 1)
    assert positions.shape == (4, 4 * block_size)
    for row in range(4):
        expected = set(reference[row][reference[row] >= 0].tolist())
        assert set(positions[row][positions[row] >= 0].tolist()) == expected
        # Valid columns are a prefix, in ascending block order.
        valid = positions[row] >= 0
        assert int(counts[row]) == int(valid.sum()) and bool(valid[: int(counts[row])].all())
        assert bool((positions[row][valid].diff() > 0).all())
        # Every sparse sub-block of a selected candidate block is listed, in order.
        expected_blocks = sorted(
            {(p // block_size) * ratio + j for p in expected for j in range(ratio)}
        )
        assert blocks[row][: len(expected_blocks)].tolist() == expected_blocks
        # Padding repeats the last candidate block (all of its sparse sub-blocks).
        last = expected_blocks[-1] // ratio if expected_blocks else 0
        assert set(blocks[row][len(expected_blocks) :].tolist()) <= set(
            range(last * ratio, (last + 1) * ratio)
        )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("block_size,topk_blocks", [(8, 4), (16, 3), (8, 99), (8, 2048)])
@torch.inference_mode()
def test_publish_candidates_sparse_blocks_cuda_matches_torch(block_size, topk_blocks):
    """Publication matches the PyTorch positions, sparse block ids and valid counts."""
    torch.manual_seed(4311)
    width = 12 * block_size + 5
    source = CSA2Indexer(_sparse_candidate_layout(topk_blocks, block_size), 0, 32, 128)
    source._configure_candidate_topk(width)
    lengths = torch.tensor([width, 3 * block_size + 1, 1, 0, width - 2], dtype=torch.int32)
    scores = torch.rand(5, width)
    scores.masked_fill_(torch.arange(width)[None, :] >= lengths[:, None], -torch.inf)
    scores[0, block_size : 3 * block_size] = -torch.inf
    expected = _canonical(
        _reference_select_candidate_positions(scores, lengths, topk_blocks, block_size)
    ).to(torch.int32)
    published_width = min(topk_blocks, -(-width // block_size)) * block_size
    positions, ids, counts = (
        value.cpu()
        for value in _publish_candidate_rows(source, scores, lengths, published_width, sparse=True)
    )
    torch.testing.assert_close(positions, expected, atol=0, rtol=0)
    ratio = block_size // source.sparse_block
    for row in range(len(lengths)):
        selected = expected[row][expected[row] >= 0].tolist()
        blocks = sorted(
            {(position // block_size) * ratio + j for position in selected for j in range(ratio)}
        )
        assert counts[row].item() == len(selected)
        assert ids[row, : len(blocks)].tolist() == blocks
        last = blocks[-1] // ratio if blocks else 0
        assert set(ids[row, len(blocks) :].tolist()) <= set(range(last * ratio, (last + 1) * ratio))


@skip_pre_blackwell
@pytest.mark.skipif(not _sparse_kernels_available(), reason="DeepGEMM sparse MQA on SM100")
# 6 blocks of 8 positions are not a multiple of 4 sparse blocks; the source pads its row.
@pytest.mark.parametrize("topk_blocks", [4, 6])
@torch.inference_mode()
def test_sparse_candidate_paged_decode_and_graph(monkeypatch, topk_blocks):
    from tensorrt_llm import deep_gemm

    torch.manual_seed(4312)
    layout = _sparse_candidate_layout(topk_blocks, 8)
    packed_keys = pack_rows(torch.randn(512, 128, device="cuda", dtype=torch.bfloat16), "index")
    manager = _StridedOwner(layout, packed_keys)
    manager.max_total_draft_tokens = 1
    q, _, weights = _projected(3)
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=3)
    metadata.kv_cache_manager = manager
    metadata.mapping = Mapping()
    metadata.is_cuda_graph = True
    metadata.csa2_kv_sources = {0: 0, 1: 0}
    metadata.csa2_num_context_requests = 0
    metadata.csa2_request_query_ranges = [(0, 2), (2, 3)]
    metadata.csa2_request_start_positions = [125, 127]
    metadata.csa2_request_lengths = [2, 1]
    metadata.csa2_global_max_positions = {0: 128}
    metadata.csa2_global_page_sizes = {0: 128}
    table = torch.tensor([[0, 1], [2, 3]], device="cuda", dtype=torch.int32)
    visible = torch.tensor([63, 63, 64], device="cuda", dtype=torch.int32)
    metadata.csa2_global_page_tables = {0: table}
    metadata.csa2_visible_lengths = {0: visible, 1: visible}
    metadata.csa2_token_requests = torch.tensor([0, 0, 1], device="cuda", dtype=torch.int64)
    metadata.csa2_decode_row_requests = torch.tensor([0, 0, 1], device="cuda", dtype=torch.int32)
    metadata.csa2_indices = {}
    metadata.csa2_candidates = {}
    metadata.csa2_candidate_blocks = {}
    metadata.csa2_candidate_counts = {}
    metadata.indexer_max_chunk_size = 16
    metadata.indexer_q_split_threshold = -1
    _plan_indexer(metadata)
    state = CSA2ForwardState(
        metadata=metadata,
        swa_kv=torch.zeros(3, 512, device="cuda", dtype=torch.bfloat16),
        index_q=q,
        index_weights=weights,
    )
    source = CSA2Indexer(layout, 0, 32, 128)
    consumer = CSA2Indexer(layout, 1, 32, 128)
    sparse_calls = []
    original = consumer._sparse_candidate_logits

    def sparse(*args, **kwargs):
        logits = original(*args, **kwargs)
        sparse_calls.append((args[0].shape, logits.dtype))
        return logits

    monkeypatch.setattr(consumer, "_sparse_candidate_logits", sparse)
    monkeypatch.setattr(
        consumer, "_paged_mqa_logits", lambda *a, **kw: pytest.fail("Dense paged path used")
    )
    monkeypatch.setattr(
        consumer, "_call_mqa_logits", lambda *a, **kw: pytest.fail("Dense path used")
    )

    def forward():
        metadata._csa2_forward_serial = getattr(metadata, "_csa2_forward_serial", 0) + 1
        source(state, 0, 3)
        return consumer(state, 0, 3)

    for _ in range(2):
        output = forward()
    assert sparse_calls and all(
        shape == (3, 32, 64) and dtype == torch.bfloat16 for shape, dtype in sparse_calls
    )
    descriptors = metadata.prepare_sparse_indexer(1, consumer.sparse_block)
    assert descriptors is not None
    pages, block_table, context_lens, rows, schedule = descriptors
    assert schedule is not None and schedule.is_cuda
    # The schedule is shared by every consumer layer of a forward
    assert metadata.prepare_sparse_indexer(1, consumer.sparse_block)[4] is schedule
    blocks = metadata.csa2_candidate_blocks[0]
    num_sms = deep_gemm.get_num_sms()
    cached = metadata.__dict__["_csa2_sparse_schedules"]
    rebuilt = torch.empty(0, dtype=torch.uint8, device="cuda")
    # Keep the forward and the other geometry fields fixed for each change.
    for candidate_blocks, sparse_block, sms in (
        (torch.cat((blocks, blocks[:, :4]), dim=1), consumer.sparse_block, num_sms),
        (blocks, 16, num_sms),
        (blocks, consumer.sparse_block, num_sms - 1),
    ):
        with monkeypatch.context() as changed:
            changed.setattr(metadata, "_csa2_sparse_schedules", cached.copy())
            changed.setitem(metadata.csa2_candidate_blocks, 0, candidate_blocks)
            changed.setattr(deep_gemm, "get_num_sms", lambda sms=sms: sms)
            changed.setattr(
                deep_gemm, "get_paged_sparse_mqa_logits_metadata", lambda *args: rebuilt
            )
            result = metadata.prepare_sparse_indexer(1, sparse_block)
            assert result is not None and result[4] is rebuilt
    assert pages.shape[1:] == (64, 1, 68)
    assert block_table.shape[0] == 3 and context_lens.shape == (3,)
    assert rows.tolist() == [0, 0, 1]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = forward()
    for lengths, pages_ in (
        ([40, 41, 100], [[0, 1], [2, 3]]),
        ([64, 65, 96], [[2, 3], [0, -1]]),
        ([63, 63, 64], [[1, 0], [3, 2]]),
    ):
        visible.copy_(torch.tensor(lengths, device="cuda", dtype=torch.int32))
        table.copy_(torch.tensor(pages_, device="cuda", dtype=torch.int32))
        q.neg_()
        graph.replay()
        torch.cuda.synchronize()
        selected = output.clone()
        candidates = metadata.csa2_candidates[0].clone()
        positions = torch.arange(128, device="cuda").expand(3, -1)
        req = metadata.csa2_token_requests
        physical = table[req[:, None], positions // 128]
        valid = (physical >= 0) & (positions < visible[:, None])
        rows_ = read_index_rows(
            manager.get_index_pages(0),
            (physical.clamp_min(0) * 128 + positions % 128).long(),
        )
        decoded_k = unpack_rows(rows_, 128, "index").float()
        decoded_q = unpack_rows(pack_rows(q, "index"), 128, "index").float()
        scores = (
            torch.einsum("qhd,qkd->qhk", decoded_q, decoded_k).relu() * weights[..., None]
        ).sum(1)
        # The source selects its blocks over every visible position...
        expected = _reference_select_candidate_positions(
            scores.masked_fill(~valid, -torch.inf), visible, topk_blocks, 8
        )
        assert set(candidates[0][candidates[0] >= 0].tolist()) == set(
            expected[0][expected[0] >= 0].tolist()
        )
        # ...and the consumer's Top-K stays inside the published candidates, ranked
        # up to the sparse kernel's query quantization.
        in_pool = torch.zeros_like(valid)
        rows_in, cols_in = (candidates >= 0).nonzero(as_tuple=True)
        in_pool[rows_in, candidates[rows_in, cols_in].long()] = True
        _assert_selection(selected, scores, valid & in_pool, atol=0.05)
    assert bool((manager.storage == 77).all())

    # A holey prefix has fewer candidates than visible KV blocks. Repeated
    # padding must not enter DeepGEMM's paired-query merge (CI124 regression).
    layout = _sparse_candidate_layout(1024, 8)
    manager.layout = layout
    source = CSA2Indexer(layout, 0, 32, 128)
    consumer = CSA2Indexer(layout, 1, 32, 128)
    metadata.is_cuda_graph = False
    metadata.csa2_global_max_positions[0] = 8192
    metadata.csa2_request_start_positions = [3246, 0]
    table = torch.full((2, 64), -1, dtype=torch.int32, device="cuda")
    table[:, 0] = torch.tensor([0, 2], device="cuda")
    table[:, 25] = torch.tensor([1, 3], device="cuda")
    metadata.csa2_global_page_tables[0] = table
    visible.copy_(torch.tensor([3247, 3248, 0], dtype=torch.int32, device="cuda"))

    def check_holey(actual: torch.Tensor, counts: list[int]) -> None:
        assert metadata.csa2_candidate_counts[0].flatten().tolist() == counts
        scores = _reference_candidate_scores(consumer, state)
        _check_candidate_multiset(
            actual, scores, metadata.csa2_candidates[0], _bf16_tolerance(scores)
        )

    for num_contexts, decode_start in ((0, 0), (1, 2), (2, 3)):
        metadata.csa2_num_context_requests = num_contexts
        metadata.csa2_decode_row_requests = (
            metadata.csa2_token_requests[decode_start:].int() - num_contexts
        )
        _plan_indexer(metadata)
        actual = forward().clone()
        torch.cuda.synchronize()
        check_holey(actual, [175, 176, 0])
        if num_contexts < 2:
            counts = metadata.prepare_sparse_indexer(1, consumer.sparse_block)[2]
            assert counts.tolist() == [175, 176, 0][decode_start:]

    metadata.csa2_num_context_requests = 0
    metadata.csa2_decode_row_requests = metadata.csa2_token_requests.int()
    metadata.is_cuda_graph = True
    _plan_indexer(metadata)
    for _ in range(2):
        forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward()
    for lengths, counts in (
        ([0, 9, 13], [0, 9, 13]),
        ([3247, 3248, 0], [175, 176, 0]),
    ):
        visible.copy_(torch.tensor(lengths, dtype=torch.int32, device="cuda"))
        graph.replay()
        torch.cuda.synchronize()
        check_holey(captured.clone(), counts)


def _candidate_prefill_outputs(monkeypatch, batched: bool, random: bool):
    with monkeypatch.context() as context:
        if not batched:
            context.setattr(
                CSA2Indexer, "_run_candidate_prefill_batched", lambda *args, **kwargs: False
            )
        indexer, state = _candidate_prefill_fixture(random=random)
        output, scores, calls, shapes = _candidate_prefill_run(indexer, state, monkeypatch)
    torch.cuda.synchronize()
    return output.clone(), scores.clone(), calls, shapes


@pytest.mark.skipif(not _sparse_kernels_available(), reason="DeepGEMM sparse MQA logits on SM100")
@pytest.mark.parametrize("random", [True], ids=["random"])
@pytest.mark.parametrize("budget", [None, 300], ids=["one-batch", "split-batches"])
@torch.inference_mode()
def test_batched_candidate_prefill_matches_per_request(monkeypatch, random, budget):
    """Batched candidate prefill selects and scores exactly like one scoring sequence per request."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import indexer as implementation

    if budget is not None:
        # A key budget below the two requests' aligned spans (256 + 256) makes two batches.
        monkeypatch.setattr(implementation, "_BATCHED_CANDIDATE_KEYS", budget)
    per_request = _candidate_prefill_outputs(monkeypatch, False, random)
    batched = _candidate_prefill_outputs(monkeypatch, True, random)
    # The same selections and the same scores of every published candidate column.
    assert torch.equal(per_request[0], batched[0])
    assert torch.equal(per_request[1], batched[1])
    assert per_request[2] == {"sparse_prefill": 2, "sparse_paged": 1}
    assert batched[2] == {"sparse_prefill": 1 if budget is None else 2, "sparse_paged": 1}
    assert per_request[3] == [(137, 169), (67, 211)]
    assert batched[3] == ([(204, 512)] if budget is None else [(137, 256), (67, 256)])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="SM103 block-mapped candidate prefill",
)
@torch.inference_mode()
def test_sm103_candidate_prefill_block_map(monkeypatch: pytest.MonkeyPatch) -> None:
    """GVR can pick different columns tied at K. The block mapper must match the exact DSL."""
    from unittest.mock import Mock

    from tensorrt_llm._torch.attention.backends.sparse.csa2 import indexer as implementation
    from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits.sparse_logits_topk_dsl import (
        sparse_logits_topk_,
    )

    monkeypatch.delenv(DISABLE_SM103_INDEXER_ENV, raising=False)
    torch.manual_seed(28)
    indexer = CSA2Indexer(_sparse_candidate_layout(2048, 8, 512), 1, 32, 128)
    short = [0, 1, 7, 9, 511, 512]
    unique = [513, 4095, 4096, 4097, 16383, 16384]
    tied = [513, 7777, 16384]
    counts = torch.tensor(short + unique + tied, dtype=torch.int32, device="cuda")
    rows = counts.numel()
    blocks = torch.arange(2048, device="cuda", dtype=torch.int32).repeat(rows, 1)
    positions = torch.arange(16384, device="cuda", dtype=torch.int32).repeat(rows, 1)
    logits = torch.randint(16, positions.shape, device="cuda").bfloat16()
    logits[: len(short), ::2] = torch.nan
    # Shuffle distinct finite BF16 bit patterns. Casting consecutive integers creates ties.
    values = torch.arange(0x1000, 0x5000, device="cuda", dtype=torch.int16).view(torch.bfloat16)
    logits[len(short) : -len(tied)] = values[torch.randperm(16384, device="cuda")]
    out = torch.empty((rows, 512), dtype=torch.int32, device="cuda")
    reference = sparse_logits_topk_(logits, counts, positions, torch.empty_like(out))
    baseline = indexer._select_mapped_logits(
        logits.float(), positions, torch.empty_like(out), counts, True
    )
    assert torch.equal(reference[: -len(tied)], baseline[: -len(tied)])
    assert torch.equal(
        reference[: len(short)],
        positions[: len(short), :512].masked_fill(
            torch.arange(512, device="cuda") >= counts[: len(short), None], -1
        ),
    )

    def scores(indices: torch.Tensor) -> torch.Tensor:
        tail = slice(-len(tied), None)
        return logits[tail].gather(1, indices[tail].long()).sort(dim=1).values

    assert torch.equal(scores(reference), scores(baseline))
    native = Mock(wraps=torch.ops.trtllm.csa2_sparse_topk_blocks_sm103)
    monkeypatch.setattr(torch.ops.trtllm, "csa2_sparse_topk_blocks_sm103", native)
    for pdl in (False, True):
        monkeypatch.setattr(implementation, "get_env_enable_pdl", lambda enabled=pdl: enabled)
        out.fill_(-2)
        indexer._select_mapped_logits(logits, positions, out, counts, True, sparse_blocks=blocks)
        assert torch.equal(out, reference)
    assert [call.args[-1] for call in native.call_args_list] == [False, True]

    fallback = Mock(wraps=indexer.select_prepared_scores)
    monkeypatch.setattr(indexer, "select_prepared_scores", fallback)
    for deterministic in (True, False):
        with monkeypatch.context() as ctx:
            if deterministic:
                ctx.setattr(
                    indexer,
                    "top_k",
                    TopK(
                        512,
                        prefill_implementation=TopKImplementation.CUTE_DSL_GVR,
                        gvr_deterministic=True,
                    ),
                )
            else:
                ctx.setenv(DISABLE_SM103_INDEXER_ENV, "1")
            out.fill_(-2)
            indexer._select_mapped_logits(
                logits, positions, out, counts, True, sparse_blocks=blocks
            )
            assert torch.equal(out[: -len(tied)], baseline[: -len(tied)])
            assert torch.equal(scores(out), scores(baseline))
    # A single padded row passes is_contiguous() even when its row stride exceeds its width.
    row = slice(len(short), len(short) + 1)
    padded = F.pad(logits[row], (0, 512))[:, :16384]
    assert padded.stride(0) == 16896
    monkeypatch.setenv(DISABLE_SM103_INDEXER_ENV, "1")
    out[row].fill_(-2)
    indexer._select_mapped_logits(
        padded, positions[row], out[row], counts[row], True, sparse_blocks=blocks[row]
    )
    assert fallback.call_args.args[0].stride(0) == 16384
    assert torch.equal(out[row], baseline[row])
    assert native.call_count == 2
    assert fallback.call_count == 3
    for call in fallback.call_args_list:
        assert call.args[0].dtype == torch.float32 and call.args[0].is_contiguous()


@pytest.mark.skipif(
    not _sparse_kernels_available() or get_sm_version() != 103,
    reason="DeepGEMM sparse MQA logits and SM103 block-mapped prefill",
)
@pytest.mark.parametrize("requests", [1, 2])
@torch.inference_mode()
def test_sm103_candidate_prefill_deepgemm(requests: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Batch offsets address gathered keys only. Map results with request-local blocks."""
    from unittest.mock import Mock

    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
        pack_index_queries_split,
    )
    from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits.sparse_logits_topk_dsl import (
        sparse_logits_topk_,
    )

    monkeypatch.delenv(DISABLE_SM103_INDEXER_ENV, raising=False)
    torch.manual_seed(28)
    layout = _sparse_candidate_layout(2048, 8, 512)
    indexer = CSA2Indexer(layout, 1, 32, 128)
    rows = 4 * requests
    keys = torch.randn(768 * requests, 128, device="cuda", dtype=torch.bfloat16)
    metadata = CSA2TrtllmMetadata(max_num_requests=requests, max_num_tokens=rows)
    metadata.kv_cache_manager = _StridedOwner(layout, pack_rows(keys, "index"))
    metadata.mapping = Mapping()
    metadata.is_cuda_graph = False
    metadata.csa2_num_context_requests = requests
    metadata.csa2_request_query_ranges = [(i, i + 4) for i in range(0, rows, 4)]
    metadata.csa2_request_start_positions = [600, 700][:requests]
    metadata.csa2_global_max_positions = {0: 768}
    metadata.csa2_global_page_sizes = {0: 128}
    metadata.csa2_global_page_tables = {
        0: torch.arange(6 * requests, dtype=torch.int32, device="cuda").view(requests, 6)
    }
    metadata.csa2_token_requests = torch.arange(requests, device="cuda").repeat_interleave(4)
    visible = torch.tensor([601, 602, 603, 604, 701, 702, 703, 704][:rows], device="cuda")
    metadata.csa2_visible_lengths = {1: visible}
    metadata.csa2_candidates = {}
    metadata.csa2_candidate_blocks = {}
    metadata.csa2_candidate_counts = {}
    metadata.indexer_max_chunk_size = 16
    metadata.indexer_q_split_threshold = -1
    _plan_indexer(metadata)
    _publish_manual_candidates(metadata, 0, list(range(1, 2049)))
    positions = metadata.csa2_candidates[0]
    blocks = metadata.csa2_candidate_blocks[0]
    counts = metadata.csa2_candidate_counts[0].view(-1)
    assert (counts > 512).all()
    query, _, weights = _projected(rows)
    data, scale = pack_index_queries_split(query)
    out = torch.empty((rows, 512), device="cuda", dtype=torch.int32)
    native = Mock(wraps=torch.ops.trtllm.csa2_sparse_topk_blocks_sm103)
    monkeypatch.setattr(torch.ops.trtllm, "csa2_sparse_topk_blocks_sm103", native)
    indexer._run_candidate_prefill(
        metadata, 0, positions, blocks, counts, data, weights, scale, visible, out
    )
    native.assert_called_once()
    logits, _, mapped_blocks, _, _ = native.call_args.args
    assert torch.equal(mapped_blocks, blocks)
    expected = sparse_logits_topk_(logits, counts, positions, torch.empty_like(out))
    assert torch.equal(out, expected)


@skip_pre_blackwell
@pytest.mark.skipif(
    not _sparse_kernels_available() or get_sm_version() != 103,
    reason="SM103 TMA SparseTopK V2, Pre-MQA 4->1, and FullLogits require SM103",
)
@torch.inference_mode()
def test_sm103_sparse_topk_v2_pre_mqa_and_full_logits_bitwise_exact(monkeypatch):
    """Verify SM103 TMA SparseTopK V2, fused Pre-MQA metadata, and 2D FullLogits are bitwise exact."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.decode_select import (
        sm103_sparse_topk_blocks_,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.full_logits import full_logits_
    from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits.sparse_logits_topk_dsl import (
        sparse_logits_topk_,
    )
    from tensorrt_llm.deep_gemm import fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata

    assert torch.ops.trtllm.csa2_indexer_sm103_supported()
    torch.manual_seed(202604)

    # 1. TMA SparseTopK V2 vs CuTe-DSL sparse_logits_topk_ (including ties, +/-0, NaN, n <= 512).
    rows = 32
    logits = torch.randn(rows, 16384, device="cuda", dtype=torch.bfloat16)
    logits[0, :1024] = 0.0
    logits[0, 1024:2048] = -0.0
    logits[1, ::5] = 2.0
    logits[2, 17] = float("nan")
    # Row 3: negative NaN (0xFFC0) in a low-scoring group with 512 distinct higher-scoring groups
    # verifies per-element ordered-key pruning matches sparse_logits_topk_ bit-for-bit.
    logits[3].fill_(-10.0)
    logits[3, 0:8] = -10.0
    logits[3].view(torch.uint16)[0] = 0xFFC0
    logits[3, 8 : 8 + 512 * 8 : 8] = torch.linspace(
        1.0, 10.0, 512, device="cuda", dtype=torch.bfloat16
    )
    counts = torch.full((rows,), 16384, device="cuda", dtype=torch.int32)
    counts[0] = 300
    counts[1] = 512
    counts[2] = 7777
    sparse_blocks = (
        torch.arange(2048, device="cuda", dtype=torch.int32)[None, :].expand(rows, -1).contiguous()
        + torch.arange(rows, device="cuda", dtype=torch.int32)[:, None]
    )
    positions = (
        sparse_blocks[:, :, None] * 8 + torch.arange(8, device="cuda", dtype=torch.int32)
    ).reshape(rows, 16384)
    out_sm103 = torch.empty((rows, 512), device="cuda", dtype=torch.int32)
    out_dsl = torch.empty_like(out_sm103)
    sm103_sparse_topk_blocks_(logits, counts, sparse_blocks, out_sm103, pdl=True)
    sparse_logits_topk_(logits, counts, positions, out_dsl, pdl=False)
    assert torch.equal(out_sm103, out_dsl)
    # Overlapping output rows must be rejected before launch.
    with pytest.raises(RuntimeError, match="non-overlapping"):
        torch.ops.trtllm.csa2_sparse_topk_blocks_sm103(
            logits, counts, sparse_blocks, out_sm103[:1].expand(rows, 512), True
        )

    # 2. Pre-MQA 4->1 metadata vs _fill_indexer_descriptors + get_paged_mqa_logits_metadata
    #    (both masked and unmasked, both split_heads=False and True, shrinking lengths).
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    n_reqs, next_n, src_pages, pps = 6, 4, 12, 4
    count = n_reqs * next_n
    owner_pages = src_pages * pps
    table = torch.randint(0, 32, (n_reqs, src_pages), device="cuda", dtype=torch.int32)
    table[:, 0] = torch.arange(n_reqs, device="cuda", dtype=torch.int32)
    table[:, 2] = -1  # deterministic unbacked hole page to verify DEEPGEMM_MASKED_PAGE (1 << 30)
    tok_req = torch.arange(n_reqs, device="cuda", dtype=torch.int64).repeat_interleave(next_n)
    dec_vis = torch.tensor(
        [100 + 300 * r + t for r in range(n_reqs) for t in range(next_n)],
        device="cuda",
        dtype=torch.int64,
    )
    for split_heads in (False, True):
        for with_masked in (False, True):
            b_sm = torch.full((count, owner_pages), 99, device="cuda", dtype=torch.int32)
            b_rf = torch.full_like(b_sm, 99)
            m_sm = torch.full_like(b_sm, 99) if with_masked else None
            m_rf = torch.full_like(b_sm, 99) if with_masked else None
            c_sm = torch.empty((count, 1), device="cuda", dtype=torch.int32)
            c_rf = torch.empty_like(c_sm)
            v_sm = torch.empty(count, device="cuda", dtype=torch.int32)
            v_rf = torch.empty_like(v_sm)
            val_sm = torch.ones((count, owner_pages), device="cuda", dtype=torch.bool)
            val_rf = torch.ones_like(val_sm)
            rc_sm = torch.empty(n_reqs, device="cuda", dtype=torch.int32) if split_heads else None
            sched_sm = torch.empty((num_sms + 1, 2), device="cuda", dtype=torch.int32)

            torch.ops.trtllm.csa2_pre_mqa_metadata_sm103(
                table,
                tok_req,
                dec_vis,
                0,
                pps,
                b_sm,
                c_sm.view(-1),
                v_sm,
                val_sm,
                m_sm,
                rc_sm,
                sched_sm,
                next_n,
                num_sms,
                256,
                split_heads,
                True,
            )
            from tensorrt_llm._torch.attention.backends.sparse.csa2 import kernel as csa2_kernel

            csa2_kernel.fill_indexer_descriptors(
                table, tok_req, dec_vis, 0, pps, b_rf, c_rf, v_rf, val_rf, m_rf
            )
            rc_rf = c_rf.view(-1, next_n)[:, -1].contiguous()
            sched_rf = get_paged_mqa_logits_metadata(
                rc_rf.view(-1, 1) if split_heads else c_rf.view(-1, next_n),
                64,
                num_sms,
            )
            assert torch.equal(b_sm, b_rf)
            assert torch.equal(c_sm, c_rf)
            assert torch.equal(v_sm, v_rf)
            assert torch.equal(val_sm, val_rf)
            if with_masked:
                assert torch.equal(m_sm, m_rf)
            if split_heads:
                assert torch.equal(rc_sm, rc_rf)
            assert torch.equal(sched_sm, sched_rf)

    # 3. 2D FullLogits (num_reqs=1 and num_reqs=4) vs DeepGEMM fp8_fp4_paged_mqa_logits + mask.
    for num_reqs in (1, 4):
        fl_next_n = 4
        fl_rows = num_reqs * fl_next_n
        fl_pages = 16
        width = fl_pages * 64
        packed_k = pack_rows(
            torch.randn(num_reqs * fl_pages * 64, 128, device="cuda", dtype=torch.bfloat16), "index"
        )
        index_pages = _index_pages_from_rows(packed_k)
        q_raw = torch.randn(fl_rows, 32, 128, device="cuda", dtype=torch.bfloat16)
        packed_q = pack_rows(q_raw.view(-1, 128), "index").view(fl_rows, 32, 68)
        q_data = packed_q[:, :, :64].contiguous().view(torch.int8)
        sf_q = packed_q[:, :, 64:].contiguous().view(torch.int32).reshape(fl_rows, 32)
        w = torch.randn(fl_rows, 32, device="cuda", dtype=torch.float32)
        bt = torch.arange(num_reqs * fl_pages, device="cuda", dtype=torch.int32).view(
            num_reqs, fl_pages
        )
        valid_pages = torch.ones((fl_rows, fl_pages), device="cuda", dtype=torch.bool)
        # Introduce one unbacked hole page in request 0 to verify in-kernel -inf masking.
        valid_pages[:fl_next_n, 2] = False
        masked_bt = bt.clone()
        masked_bt[0, 2] = 1 << 30
        vis = torch.tensor(
            [
                width - 10 * r - (fl_next_n - 1 - t)
                for r in range(num_reqs)
                for t in range(fl_next_n)
            ],
            device="cuda",
            dtype=torch.int32,
        )
        ctx = vis.clamp_min(1)
        out_fl = torch.empty((fl_rows, width), device="cuda", dtype=torch.float32)
        full_logits_(
            q_data,
            sf_q,
            w,
            index_pages,
            bt[0] if num_reqs == 1 else bt,
            ctx,
            out_fl,
            visible=vis,
            valid=valid_pages,
            num_reqs=num_reqs,
        )
        sched = get_paged_mqa_logits_metadata(ctx.view(num_reqs, fl_next_n), 64, num_sms)
        out_dg = fp8_fp4_paged_mqa_logits(
            (q_data.view(num_reqs, fl_next_n, 32, 64), sf_q.view(num_reqs, fl_next_n, 32)),
            index_pages,
            w,
            ctx.view(num_reqs, fl_next_n),
            masked_bt,
            sched,
            width,
            page_mask=True,
        )
        for r in range(fl_rows):
            vlen = int(vis[r].item())
            assert torch.equal(out_fl[r, :vlen], out_dg[r, :vlen])

    # 3b. Skewed & multi-tile FullLogits (exercises dynamic SM balancing, kv_empty/acc_empty waits,
    #     16-tile table/valid refresh, and diverse (num_reqs, next_n) shapes).
    skew_pages = 80  # 5120 keys -> 40 tiles; with num_ctas=8 long req runs >16 tiles per CTA.
    skew_width = skew_pages * 64
    skew_pool = _index_pages_from_rows(
        pack_rows(
            torch.randn(skew_pages * 2 * 64, 128, device="cuda", dtype=torch.bfloat16), "index"
        )
    )
    for num_reqs, fl_next_n, req_lens, test_ctas in (
        (4, 2, [skew_width - 7, 128, 64, 192], 8),
        (4, 2, [128, skew_width - 13, 64, 192], 8),
        (3, 6, [skew_width - 3, 256, 1024], 12),
        # Single CTA processes all 40 tiles, crossing the 16-tile table & valid refresh guards.
        (1, 1, [skew_width - 5], 1),
    ):
        fl_rows = num_reqs * fl_next_n
        q_raw = torch.randn(fl_rows, 32, 128, device="cuda", dtype=torch.bfloat16)
        packed_q = pack_rows(q_raw.view(-1, 128), "index").view(fl_rows, 32, 68)
        q_data = packed_q[:, :, :64].contiguous().view(torch.int8)
        sf_q = packed_q[:, :, 64:].contiguous().view(torch.int32).reshape(fl_rows, 32)
        w = torch.randn(fl_rows, 32, device="cuda", dtype=torch.float32)
        bt = torch.randint(
            0, skew_pool.shape[0], (num_reqs, skew_pages), device="cuda", dtype=torch.int32
        )
        valid_pages = torch.ones((fl_rows, skew_pages), device="cuda", dtype=torch.bool)
        # Hole on page 35 tests post-16-tile valid refresh.
        valid_pages[:fl_next_n, 35] = False
        masked_bt = bt.clone()
        masked_bt[0, 35] = 1 << 30
        vis = torch.tensor(
            [
                max(1, req_lens[r] - (fl_next_n - 1 - t))
                for r in range(num_reqs)
                for t in range(fl_next_n)
            ],
            device="cuda",
            dtype=torch.int32,
        )
        ctx = vis.clamp_min(1)
        out_fl = torch.empty((fl_rows, skew_width), device="cuda", dtype=torch.float32)
        full_logits_(
            q_data,
            sf_q,
            w,
            skew_pool,
            bt[0] if num_reqs == 1 else bt,
            ctx,
            out_fl,
            visible=vis,
            valid=valid_pages,
            num_ctas=test_ctas,
            num_reqs=num_reqs,
        )
        sched = get_paged_mqa_logits_metadata(ctx.view(num_reqs, fl_next_n), 64, num_sms)
        out_dg = fp8_fp4_paged_mqa_logits(
            (q_data.view(num_reqs, fl_next_n, 32, 64), sf_q.view(num_reqs, fl_next_n, 32)),
            skew_pool,
            w,
            ctx.view(num_reqs, fl_next_n),
            masked_bt,
            sched,
            skew_width,
            page_mask=True,
        )
        for r in range(fl_rows):
            vlen = int(vis[r].item())
            assert torch.equal(out_fl[r, :vlen], out_dg[r, :vlen])

    # 4. End-to-end CSA2Indexer._paged_decode dispatch -> _full_logits + mask_logits_ skip.
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import indexer as idx_mod

    for num_reqs in (1, 4):
        fl_next_n = 4
        fl_rows = num_reqs * fl_next_n
        fl_pages = 16
        width = fl_pages * 64
        layout = CSA2Layout((1,), (0,), (0,), index_topk=512)
        packed_k = pack_rows(
            torch.randn(num_reqs * fl_pages * 64, 128, device="cuda", dtype=torch.bfloat16), "index"
        )
        manager = _StridedOwner(layout, packed_k)
        setattr(manager, "max_total_draft_tokens", fl_next_n - 1)
        metadata = CSA2TrtllmMetadata(max_num_requests=num_reqs, max_num_tokens=fl_rows)
        metadata.kv_cache_manager = manager
        metadata.mapping = Mapping()
        metadata.csa2_kv_sources = {0: 0}
        metadata.csa2_num_context_requests = 0
        metadata.csa2_request_query_ranges = [
            (r * fl_next_n, (r + 1) * fl_next_n) for r in range(num_reqs)
        ]
        metadata.csa2_request_start_positions = [
            width - 16 * r - fl_next_n for r in range(num_reqs)
        ]
        metadata.csa2_request_lengths = [fl_next_n] * num_reqs
        metadata.csa2_global_max_positions = {0: width}
        metadata.csa2_global_page_sizes = {0: 128}
        src_pages = fl_pages // 2
        tbl = torch.arange(num_reqs * src_pages, device="cuda", dtype=torch.int32).view(
            num_reqs, src_pages
        )
        tbl[0, 1] = -1  # unbacked 128-token global block -> hole at index columns 128..255
        row_req = torch.arange(num_reqs, device="cuda").repeat_interleave(fl_next_n)
        vis_e2e = torch.tensor(
            [width - 16 * r - fl_next_n + t + 1 for r in range(num_reqs) for t in range(fl_next_n)],
            device="cuda",
            dtype=torch.int32,
        )
        metadata.csa2_global_page_tables = {0: tbl}
        metadata.csa2_visible_lengths = {0: vis_e2e}
        metadata.csa2_token_requests = row_req.to(torch.int64)
        metadata.csa2_decode_row_requests = row_req.to(torch.int32)
        metadata.csa2_indices = {}
        metadata.indexer_max_chunk_size = 16
        metadata.indexer_q_split_threshold = -1
        _plan_indexer(metadata)
        q_e2e = torch.randn(fl_rows, 32, 128, device="cuda", dtype=torch.bfloat16)
        w_e2e = torch.randn(fl_rows, 32, device="cuda", dtype=torch.float32)
        state = CSA2ForwardState(
            metadata=metadata,
            swa_kv=torch.zeros(fl_rows, 512, device="cuda", dtype=torch.bfloat16),
            index_q=q_e2e,
            index_weights=w_e2e,
        )
        indexer_obj = CSA2Indexer(layout, 0, 32, 128)
        fl_hits: list[bool] = []
        mask_hits: list[bool] = []
        seen_logits: list[torch.Tensor] = []
        orig_fl = indexer_obj._full_logits
        orig_mask = idx_mod.mask_logits_
        orig_sel = indexer_obj._select_paged_logits

        def spy_fl(*args, **kwargs):
            res = orig_fl(*args, **kwargs)
            fl_hits.append(res is not None)
            return res

        def spy_mask(*args, **kwargs):
            mask_hits.append(True)
            return orig_mask(*args, **kwargs)

        def spy_sel(md, logits_in, *args, **kwargs):
            out_sel = orig_sel(md, logits_in, *args, **kwargs)
            seen_logits.append(logits_in.clone())
            return out_sel

        with monkeypatch.context() as patch:
            patch.setattr(indexer_obj, "_full_logits", spy_fl)
            patch.setattr(indexer_obj, "_deepgemm_page_mask", lambda *a, **kw: False)
            patch.setattr(indexer_obj, "_select_paged_logits", spy_sel)
            patch.setattr(idx_mod, "mask_logits_", spy_mask)
            patch.setattr(idx_mod, "fused_decode_select_supported", lambda *a, **kw: False)
            metadata._csa2_forward_serial = 10 + num_reqs
            out_with_fl = indexer_obj(state, 0, fl_rows).clone()
        assert fl_hits == [True]
        assert not mask_hits

        with monkeypatch.context() as patch:
            patch.setattr(indexer_obj, "_full_logits", lambda *a, **kw: None)
            patch.setattr(indexer_obj, "_deepgemm_page_mask", lambda *a, **kw: False)
            patch.setattr(indexer_obj, "_select_paged_logits", spy_sel)
            patch.setattr(idx_mod, "mask_logits_", spy_mask)
            patch.setattr(idx_mod, "fused_decode_select_supported", lambda *a, **kw: False)
            metadata._csa2_forward_serial = 20 + num_reqs
            out_without_fl = indexer_obj(state, 0, fl_rows).clone()
        assert mask_hits, "control run must call mask_logits_"
        logits_fl, logits_dg = seen_logits
        for r in range(fl_rows):
            vlen = int(metadata.csa2_indexer_visible_lengths[r].item())
            assert torch.equal(logits_fl[r, :vlen], logits_dg[r, :vlen])
        # Unbacked global page 1 (columns 128..255) of request 0 must be -inf and never selected.
        assert torch.isneginf(logits_fl[:fl_next_n, 128:256]).all()
        assert not ((out_with_fl[:fl_next_n] >= 128) & (out_with_fl[:fl_next_n] < 256)).any()
        assert torch.equal(
            logits_fl.gather(1, out_with_fl.long()).sort(dim=1).values,
            logits_dg.gather(1, out_without_fl.long()).sort(dim=1).values,
        )

    # 5. FullLogits CUDA-graph capture: warm capture uses FullLogits, cold capture falls back
    #    cleanly to DeepGEMM with identical visible logits.
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import full_logits as fl_mod

    fl_next_n = 4
    fl_pages = 16
    width = fl_pages * 64
    layout = CSA2Layout((1,), (0,), (0,), index_topk=512)
    packed_k = pack_rows(
        torch.randn(fl_pages * 64, 128, device="cuda", dtype=torch.bfloat16), "index"
    )
    manager = _StridedOwner(layout, packed_k)
    setattr(manager, "max_total_draft_tokens", fl_next_n - 1)
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=fl_next_n)
    metadata.kv_cache_manager = manager
    metadata.mapping = Mapping()
    metadata.is_cuda_graph = True
    metadata.csa2_kv_sources = {0: 0}
    metadata.csa2_num_context_requests = 0
    metadata.csa2_request_query_ranges = [(0, fl_next_n)]
    metadata.csa2_request_start_positions = [width - fl_next_n]
    metadata.csa2_request_lengths = [fl_next_n]
    metadata.csa2_global_max_positions = {0: width}
    metadata.csa2_global_page_sizes = {0: 128}
    tbl = torch.arange(fl_pages // 2, device="cuda", dtype=torch.int32).view(1, fl_pages // 2)
    tbl[0, 1] = -1
    row_req = torch.zeros(fl_next_n, device="cuda", dtype=torch.int32)
    vis_g = torch.tensor(
        [width - fl_next_n + t + 1 for t in range(fl_next_n)], device="cuda", dtype=torch.int32
    )
    metadata.csa2_global_page_tables = {0: tbl}
    metadata.csa2_visible_lengths = {0: vis_g}
    metadata.csa2_token_requests = row_req.to(torch.int64)
    metadata.csa2_decode_row_requests = row_req
    metadata.csa2_indices = {}
    metadata.indexer_max_chunk_size = 16
    metadata.indexer_q_split_threshold = -1
    _plan_indexer(metadata)
    q_g = torch.randn(fl_next_n, 32, 128, device="cuda", dtype=torch.bfloat16)
    w_g = torch.randn(fl_next_n, 32, device="cuda", dtype=torch.float32)
    state_g = CSA2ForwardState(
        metadata=metadata,
        swa_kv=torch.zeros(fl_next_n, 512, device="cuda", dtype=torch.bfloat16),
        index_q=q_g,
        index_weights=w_g,
    )
    indexer_g = CSA2Indexer(layout, 0, 32, 128)
    # Warm up DeepGEMM and FullLogits once before testing cold vs warm capture.
    metadata._csa2_forward_serial = 100
    warm_eager = indexer_g(state_g, 0, fl_next_n).clone()
    with monkeypatch.context() as patch:
        patch.setattr(indexer_g, "_full_logits", lambda *a, **kw: None)
        metadata._csa2_forward_serial = 101
        indexer_g(state_g, 0, fl_next_n)
    torch.cuda.synchronize()

    # Warm capture: FullLogits caches are populated, so capture records FullLogits.
    warm_fl_hits: list[bool] = []
    orig_fl_g = indexer_g._full_logits

    def spy_fl_g(*args, **kwargs):
        res = orig_fl_g(*args, **kwargs)
        warm_fl_hits.append(res is not None)
        return res

    with monkeypatch.context() as patch:
        patch.setattr(indexer_g, "_full_logits", spy_fl_g)
        metadata._csa2_forward_serial = 102
        graph_warm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_warm):
            warm_cap_out = indexer_g(state_g, 0, fl_next_n)
    assert warm_fl_hits == [True]
    graph_warm.replay()
    torch.cuda.synchronize()
    assert torch.equal(warm_cap_out, warm_eager)

    # Cold capture: clear FullLogits caches so capture falls back to DeepGEMM without raising.
    cold_fl_hits: list[bool] = []

    def spy_fl_cold(*args, **kwargs):
        res = orig_fl_g(*args, **kwargs)
        cold_fl_hits.append(res is not None)
        return res

    with monkeypatch.context() as patch:
        patch.setattr(fl_mod, "_TENSOR_MAPS", {})
        patch.setattr(indexer_g, "_full_logits", spy_fl_cold)
        metadata._csa2_forward_serial = 103
        graph_cold = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_cold):
            cold_cap_out = indexer_g(state_g, 0, fl_next_n)
    assert cold_fl_hits == [False]
    graph_cold.replay()
    torch.cuda.synchronize()
    assert torch.equal(cold_cap_out, warm_cap_out)
