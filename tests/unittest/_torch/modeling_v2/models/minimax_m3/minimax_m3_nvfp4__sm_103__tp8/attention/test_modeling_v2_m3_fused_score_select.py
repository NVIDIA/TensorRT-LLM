# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m3_fused_score_select entry: MSA index scoring and top-16 block selection of a decode
span of at most two requests in one launch (``target_ops().minimax_m3_tp8_fused_score_select``).

Every cell is held to the entry's ``reference`` (``m3_select_long.reference`` over the per-KV-head maxima of
``m3_index_score.reference``). The selection is a table of block ids picked by comparing scores the kernel computes in
its own summation order, so two blocks whose scores are within that order's error may swap at the 16th place; the
test compares the reference scores of the blocks each side selected (see ``_assert_same_selection``).
"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops import (  # noqa: E501
    m3_fused_score_select as fss,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops.attention.m3_fused_score_select import (  # noqa: E501
    MAX_REQUESTS,
    scratch_shape,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops.attention.m3_fused_score_select import (  # noqa: E501
    m3_fused_score_select as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops.attention.m3_index_score import (  # noqa: E501
    SPLIT_K,
    m3_index_score,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_select_long_sm103 import (  # noqa: E501
    TOPK,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying, validating  # noqa: E402, F401 — needs the path declared above

assert torch.cuda.is_available(), "m3_fused_score_select requires a CUDA device"

PAGE = 128
HEADS = 1  # index heads per rank at TP8
HEAD_DIM = 128


def _n_valid(seq_lens, qlen: int) -> torch.Tensor:
    """Each query row's causal valid-block count, as the metadata stages it (``per_token_valid_blocks``)."""
    vals = [
        (max(seq - qlen + offset + 1, 0) + PAGE - 1) // PAGE
        for seq in seq_lens
        for offset in range(qlen)
    ]
    return torch.tensor(vals, dtype=torch.int32, device="cuda")


def _inputs(spec, seed: int, dtype=torch.float8_e4m3fn):
    """Random FP8 index Q [T, 1, 128] and paged index-K [pages, 128, 128] behind a shuffled block table (as the index
    scorer's test builds them), the request lengths and the rows' valid-block counts."""
    seq_lens, qlen = spec["seq_lens"], spec["qlen"]
    g = torch.Generator(device="cuda").manual_seed(seed)
    batch = len(seq_lens)
    max_blocks = (max(seq_lens) + PAGE - 1) // PAGE
    pages = batch * max_blocks
    block_table = (
        torch.randperm(pages, device="cuda", generator=g).to(torch.int32).view(batch, max_blocks)
    )
    idx_q = torch.randn(batch * qlen, HEADS, HEAD_DIM, device="cuda", generator=g).to(dtype)
    index_k = torch.randn(pages, PAGE, HEAD_DIM, device="cuda", generator=g).to(dtype)
    seq = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)
    return idx_q, index_k, block_table, seq, _n_valid(seq_lens, qlen)


def _out(total_q: int, num_kv_heads: int) -> torch.Tensor:
    """The [total_q, num_kv_heads, 16] view of a head-major backing, as the target hands it over."""
    return torch.full((num_kv_heads, total_q, TOPK), -7, dtype=torch.int32, device="cuda").permute(
        1, 0, 2
    )


def _args(spec, inputs, out, scratch, counters):
    idx_q, index_k, block_table, seq, n_valid = inputs
    return (
        idx_q,
        index_k,
        block_table,
        seq,
        n_valid,
        out,
        scratch,
        counters,
        spec["qlen"],
        spec["num_kv_heads"],
        spec["init_blocks"],
        spec["local_blocks"],
        spec["max_tiles"],
        False,
    )


def _workspace(max_tiles: int):
    """Scratch filled with garbage (the op needs no initialization) and zeroed counters."""
    scratch = torch.full(scratch_shape(max_tiles), float("nan"), device="cuda")
    counters = torch.zeros(MAX_REQUESTS, dtype=torch.int32, device="cuda")
    return scratch, counters


def _reference_scores(spec, inputs) -> torch.Tensor:
    """fp32 [total_q, num_kv_heads, max_tiles]: the per-KV-head maxima of ``m3_index_score.reference``, the scores the
    entry's reference selects from (``-inf`` past a row's blocks)."""
    idx_q, index_k, block_table, seq, _ = inputs
    total_q = idx_q.shape[0]
    max_tiles, kv = spec["max_tiles"], spec["num_kv_heads"]
    placeholder = torch.empty(HEADS, total_q, max_tiles, device="cuda")
    scores = m3_index_score.reference(
        idx_q, index_k, block_table, seq, placeholder, spec["qlen"], SPLIT_K, False
    )
    return scores.view(kv, HEADS // kv, total_q, max_tiles).amax(dim=1).permute(1, 0, 2)


def _assert_same_selection(
    out: torch.Tensor, ref: torch.Tensor, scores: torch.Tensor, what: str
) -> None:
    """The blocks ``out`` selects score as the blocks ``ref`` selects, row by row (sorted, -1 slots as -inf).

    Tolerance: atol=2^-8, rtol=0. A block's score is the page maximum of 128-term dot products of E4M3 values, exact
    products summed in FP32; the kernel's sums are within 2^-9 of the reference's (derivation in
    test_modeling_v2_m3_index_score). The kernel picks block b over block a only if its score of b is at least its
    score of a, so the reference scores of the two are within 2 x 2^-9; the forced init / local blocks are chosen
    without comparing scores and so are the same on both sides. A wrong page or a missed block moves a selected score
    by far more.
    """

    def picked(table: torch.Tensor) -> torch.Tensor:
        ids = table.long()
        got = torch.gather(scores, 2, ids.clamp_min(0))
        got = torch.where(ids < 0, torch.full_like(got, -float("inf")), got)
        return got.sort(dim=-1, descending=True).values

    assert_close_to_reference(picked(out), picked(ref), atol=2.0**-8, rtol=0.0, what=what)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    inputs = _inputs(spec, zlib.crc32(cell.why.encode()) % 2**31)
    assert len(spec["seq_lens"]) == spec["batch"]
    total_q = inputs[0].shape[0]
    out = _out(total_q, spec["num_kv_heads"])
    scratch, counters = _workspace(spec["max_tiles"])
    args = _args(spec, inputs, out, scratch, counters)
    certifying(op)
    op(*args)
    ref = op.reference(*args)
    torch.cuda.synchronize()

    assert out.dtype is torch.int32 and out.shape == (total_q, spec["num_kv_heads"], TOPK)
    scores = _reference_scores(spec, inputs)
    _assert_same_selection(out, ref, scores, "selected blocks' scores")
    assert not bool(counters.any()), "the arrival counters must be back at zero after the call"

    # A second call on the same scratch and counters (as the next sparse layer makes) is held to the reference too.
    again = _out(total_q, spec["num_kv_heads"])
    op(*_args(spec, inputs, again, scratch, counters))
    torch.cuda.synchronize()
    _assert_same_selection(again, ref, scores, "second call's selected blocks' scores")
    assert not bool(counters.any())


def test_the_geometry_check_refuses_what_the_kernel_does_not_take() -> None:
    spec = op.CELLS[0].spec
    idx_q, index_k, *_ = _inputs(spec, 5)
    assert "not FP8" in fss.supported(idx_q.bfloat16(), index_k, 4, 1, 8192)
    assert "geometry" in fss.supported(idx_q, index_k, 5, 1, 8192)
    wide_q = idx_q.expand(-1, 4, -1).contiguous()
    assert "geometry" in fss.supported(wide_q, index_k, 4, 1, 8192)
    assert "stage ring" in fss.supported(idx_q, index_k, 4, 1, 16384)


def _nonzero_counters(spec):
    inputs = _inputs(spec, 7)
    scratch, counters = _workspace(spec["max_tiles"])
    counters[0] = 1
    return _args(spec, inputs, _out(inputs[0].shape[0], 1), scratch, counters)


def _request_past_its_block_table(spec):
    idx_q, index_k, block_table, seq, n_valid = _inputs(spec, 9)
    seq = seq.clone()
    seq[1] = block_table.shape[1] * PAGE + 1
    scratch, counters = _workspace(spec["max_tiles"])
    inputs = (idx_q, index_k, block_table, seq, n_valid)
    return _args(spec, inputs, _out(idx_q.shape[0], 1), scratch, counters)


@pytest.mark.parametrize(
    "cell_index,build,match",
    [
        # Stale arrival counters let a CTA select before every score of its row has arrived.
        (0, _nonzero_counters, "counters must be zero"),
        # The block-table and score rows are read up to ceil(seq_len / 128) with no bound.
        (4, _request_past_its_block_table, "past its block-table row"),
    ],
    ids=["nonzero_counters", "request_past_block_table"],
)
def test_guard_refuses_inputs_the_kernel_misreads(cell_index, build, match) -> None:
    args = build(op.CELLS[cell_index].spec)
    with pytest.raises(AssertionError, match=match):
        with validating(op):
            op(*args)
