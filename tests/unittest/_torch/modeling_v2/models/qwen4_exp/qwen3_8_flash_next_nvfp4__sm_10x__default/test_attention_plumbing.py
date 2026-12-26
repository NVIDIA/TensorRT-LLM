# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The q strides of the target's request-grouped sparse GQA calls.

* **The FP8 KV range probe** (`TRTLLM_MODELING_V2_VALIDATE` over an fp8 pool). The pool stores
  K/V at the unit scale, so a magnitude past the e4m3 maximum saturates. The probe reports the
  largest magnitude of the first eager forward's attention layers, once, and never reads a
  tensor under CUDA graph capture.
* **The context pass over an NVFP4 pool, a group of requests at a time**, at one rank (24 / 2
  heads, the family's row-tile pass) and at a tp4 / tep4 rank (6 / 1 heads, the target's). The
  context rows read a bf16 scratch of their requests' pages (`_nvfp4_context_plan`), filled and
  attended one group of consecutive requests at a time, so it holds the largest group's pages
  rather than the step's. Under a budget of a few pages, with one request longer than the
  budget, a prefill step's rows match one group over the whole step bitwise: its requests'
  rows come in multiples of the row-tile pass's groups (10 rows at 24 / 2 heads, 20 at 6 / 1),
  so a launch per group splits none of them and every row takes the same pass as in the one
  launch. At 6 / 1 heads the pass agrees with the NVFP4 per-row prefill kernel.
* **MTP IndexShare.** The selection (`_selection`) in its cluster, one-CTA and two-launch forms
  (and 40 rows at an attention-DP rank's cluster cap of 40 and 39, generation and context),
  the capture of each request's draft-extend row into the shared buffers (decode and
  mixed-batch forms), and the reuse entry's order over canonical captures. The targets are
  built without weights: the capture methods read only their arguments, the metadata and the
  core's draft binding.
* **Score tables past the int32 range.** A part whose rows times the table's columns would
  reach 2^31 is scored and selected in chunks under it, each row once, with its part's
  context flag; at the checkpoint's `max_seq_len` (65568 columns) 32752 rows are one call.
* **The q strides of the grouped calls.** The request-grouped kernel compiles per q strides,
  and the engine's warm-up runs decode steps only. Over an fp8 pool a mixed or draft-extend
  step's grouped call reads q with the strides the decode step at its layout reads q with, so it
  runs the kernels that step's warm-up compiled, and it takes the step's generation rows' q and
  request indices. The kernels are stubbed over CPU tensors; the grouped entry's own `serves`
  decides.
"""

import contextlib
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_mtp_reuse_topk import (
    qsa_mtp_reuse_topk as reuse,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
    modeling as M,
)

_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="runs on a CUDA device")
_served = pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"the sparse attention kernels run on {archs.served_names()}",
)
DEV = "cuda"


# ---- the FP8 KV range probe ---------------------------------------------------------------

LAST = 11


def _kv(peak: float = 1.0):
    """K and V of one layer, 5 rows x 2 heads x 8 dims, with `peak` as V's largest value."""
    k = torch.linspace(-1.0, 1.0, 80, device=DEV).reshape(5, 2, 8).to(torch.bfloat16)
    v = torch.linspace(-0.5, 0.5, 80, device=DEV).reshape(5, 2, 8).to(torch.bfloat16)
    v[3, 1, 4] = peak
    return k, v


def _run_forward(probe, peaks):
    """One forward's attention layers 3, 7 and LAST; returns each `observe` result."""
    return [probe.observe(layer, *_kv(peak)) for layer, peak in zip((3, 7, LAST), peaks)]


@_cuda
def test_a_forward_within_the_e4m3_range_is_silent(monkeypatch):
    logger = Mock()
    monkeypatch.setattr(M, "logger", logger)

    assert _run_forward(M._KvRangeProbe(LAST), (1.0, 300.0, 448.0)) == [True, True, False]

    logger.warning.assert_not_called()


@_cuda
@pytest.mark.parametrize("peak", [-600.0, float("nan")])
def test_a_magnitude_past_the_e4m3_maximum_is_reported_once(monkeypatch, peak):
    """A negative value counts by its magnitude; a NaN counts as out of range."""
    logger = Mock()
    monkeypatch.setattr(M, "logger", logger)

    # The oversized value is in a middle layer: the report waits for the forward's last one.
    assert _run_forward(M._KvRangeProbe(LAST), (1.0, peak, 1.0)) == [True, True, False]

    logger.warning.assert_called_once()
    assert "e4m3 maximum 448" in logger.warning.call_args.args[0]


@pytest.mark.cpu_only
def test_the_probe_runs_only_when_asked_over_an_fp8_pool():
    core = SimpleNamespace(quant_mode=M.QM_FP8_KV_CACHE, attn_layers=[3, 7, LAST])
    assert M._KvRangeProbe.for_target(core, True)._last == LAST
    assert M._KvRangeProbe.for_target(core, False) is None
    for quant_mode in (0, M.QM_NVFP4_KV_CACHE):
        other = SimpleNamespace(quant_mode=quant_mode, attn_layers=core.attn_layers)
        assert M._KvRangeProbe.for_target(other, True) is None


@_cuda
def test_observing_under_capture_reads_nothing(monkeypatch):
    logger = Mock()
    monkeypatch.setattr(M, "logger", logger)
    probe = M._KvRangeProbe(LAST)
    k, v = _kv(1000.0)
    scratch = torch.zeros(1, device=DEV)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        scratch.add_(1)  # warm the allocator off the capture stream
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    kept = []
    with torch.cuda.graph(graph):
        scratch.add_(1)
        # The last layer, with an out-of-range value: a read here would fail the capture
        # (a host sync) and a report would fire.
        kept.append(probe.observe(LAST, k, v))

    assert kept == [True], "a captured forward does not end the probe"
    logger.warning.assert_not_called()
    # The first eager forward after capture is what reports.
    assert _run_forward(probe, (1.0, 1.0, 1000.0)) == [True, True, False]
    logger.warning.assert_called_once()


# ---- the context pass over an NVFP4 pool ---------------------------------------------------

TPB, D, RATIO, TOPK = 32, 256, 4, 2048
# (cached, new) tokens a context request: 10, 30, 1 (2 at tp4), 47 and 4 pages. Each request's
# rows are a multiple of the row-tile pass's groups: 10 rows at 24 / 2 heads, 20 at 6 / 1.
SEGMENTS = ((0, 300), (900, 40), (20, 10), (1400, 100), (64, 60))
TP4_SEGMENTS = ((0, 300), (900, 40), (20, 20), (1400, 100), (64, 60))
# (one rank, query heads, KV heads, segments, the whole step's pages)
GEOMETRIES = {
    "tp1": (True, 24, 2, SEGMENTS, 92),
    "tp4": (False, 6, 1, TP4_SEGMENTS, 93),
}
BUDGET_PAGES = 32  # request 3's 47 pages form a group of their own


def _context_step(geometry: str, seed: int = 5):
    one_rank, qh, hkv, segments, _ = GEOMETRIES[geometry]
    gen = torch.Generator(device=DEV).manual_seed(seed)
    kv_lens = [s + n for s, n in segments]
    pages = [math.ceil(k / TPB) for k in kv_lens]
    pool_pages = sum(pages) + 3
    shape = (pool_pages, 2, hkv, TPB)
    data = torch.randint(0, 256, (*shape, D // 2), generator=gen, device=DEV).to(torch.uint8)
    scales = torch.randint(0x08, 0x31, (*shape, D // 16), generator=gen, device=DEV)
    scales = scales.to(torch.uint8)
    slots = 2 * len(segments)
    slot_of = torch.randperm(slots, generator=torch.Generator().manual_seed(seed))
    slot_of = slot_of[: len(segments)].to(DEV, torch.int32)
    page_ids = torch.randperm(pool_pages, generator=gen, device=DEV).to(torch.int32)
    block_table = torch.full((slots, max(pages)), -1, dtype=torch.int32, device=DEV)
    cursor = 0
    for slot, count in zip(slot_of.tolist(), pages):
        block_table[slot, :count] = page_ids[cursor : cursor + count]
        cursor += count
    new = torch.tensor([n for _, n in segments], dtype=torch.int32)
    md = SimpleNamespace(
        num_contexts=len(segments),
        kv_lens_runtime=torch.tensor(kv_lens, dtype=torch.int32),
        kv_lens_cuda_runtime=torch.tensor(kv_lens, dtype=torch.int32, device=DEV),
        seq_lens=new,
        seq_lens_cuda=new.to(DEV),
    )
    logical = torch.cat([torch.arange(s, s + n, device=DEV) for s, n in segments])
    rows = logical.numel()
    # Every visible token, as the expansion lays out a selection under its top-k.
    column = torch.arange(TOPK + RATIO - 1, device=DEV)[None, :]
    selected = torch.where(column <= logical[:, None], column, -1).to(torch.int32)
    core = SimpleNamespace(
        one_rank=one_rank,
        heads_kv=hkv,
        head_dim=D,
        q_width=qh * D,
        kv_scale_quant_orig=torch.ones(3, dtype=torch.float32, device=DEV),
        softmax_scale=D**-0.5,
        compress_ratio=RATIO,
    )
    kv = SimpleNamespace(k=data[:, 0], v=data[:, 1], k_scale=scales[:, 0], v_scale=scales[:, 1])
    return dict(
        core=core,
        kv=kv,
        md=md,
        block_table=block_table,
        req_idx=slot_of.repeat_interleave(new.to(DEV).long()),
        q=torch.randn(rows, qh, D, generator=gen, device=DEV).to(torch.bfloat16),
        selected=selected,
        logical=logical.to(torch.int32),
        rows=rows,
    )


def _context_pass(step):
    plan = M._nvfp4_context_plan(
        step["core"], step["md"], step["req_idx"], step["block_table"], TPB
    )
    out = torch.empty(step["rows"], step["core"].q_width, dtype=torch.bfloat16, device=DEV)
    M._sparse_gqa_nvfp4_context(
        step["core"],
        step["kv"],
        plan,
        step["q"],
        step["block_table"],
        step["selected"],
        step["req_idx"],
        step["logical"],
        TPB,
        step["rows"],
        out,
        1,
    )
    return plan, out


@_served
@pytest.mark.parametrize("geometry", sorted(GEOMETRIES))
def test_grouped_context_pass_equals_one_group(monkeypatch, geometry) -> None:
    step = _context_step(geometry)
    whole, want = _context_pass(step)
    assert len(whole[0]) == 1 and whole[2].shape[0] == GEOMETRIES[geometry][4]

    page_bytes = 2 * step["core"].heads_kv * TPB * D * 2
    monkeypatch.setattr(M, "_NVFP4_CONTEXT_SCRATCH_BYTES", BUDGET_PAGES * page_bytes)
    (groups, _, k_scratch, _), got = _context_pass(step)
    # Requests [0], [1, 2], [3] (over the budget, alone), [4].
    ends = [0, 300]
    for _, n in GEOMETRIES[geometry][3][1:]:
        ends.append(ends[-1] + n)
    del ends[2]  # requests 1 and 2 share a group
    assert [(g[0], g[1]) for g in groups] == list(zip(ends, ends[1:]))
    assert k_scratch.shape[0] == 47
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@_served
def test_the_tp4_context_pass_matches_the_per_row_kernel() -> None:
    """At a tp4 / tep4 rank (6 / 1 heads) the context rows take the target's row-tile pass over
    the dequantized scratch, and agree with the NVFP4 per-row prefill kernel over the pool."""
    step = _context_step("tp4")
    _, got = _context_pass(step)
    want = M._sparse_gqa(
        step["core"],
        step["kv"],
        step["q"],
        step["block_table"],
        step["selected"],
        step["req_idx"],
        TPB,
        step["logical"],
    ).reshape(got.shape)
    err = (got.float() - want.float()).norm() / want.float().norm()
    assert err < 1e-2, err


# ---- MTP IndexShare -----------------------------------------------------------------------

K = 512
SLOT = 1
COLS = 2080


def _target(cls):
    target = object.__new__(cls)
    target.core = SimpleNamespace(_draft_bound=SimpleNamespace(share_slot=SLOT))
    return target


def _metadata(batch: int, accepted, seq_lens=None, num_contexts: int = 0):
    return SimpleNamespace(
        num_seqs=batch,
        num_contexts=num_contexts,
        seq_lens_cuda=None
        if seq_lens is None
        else torch.tensor(seq_lens, dtype=torch.int32, device=DEV),
        qsa_mtp_num_accepted=torch.tensor(accepted, dtype=torch.int32, device=DEV),
        qsa_shared_topk_indices=torch.full((3, 8, K), -7, dtype=torch.int32, device=DEV),
        qsa_shared_topk_visible_blocks=torch.full((3, 8), -7, dtype=torch.int32, device=DEV),
        qsa_shared_topk_captured_slots=set(),
    )


def _scores_and_windows(rows: int, gen: torch.Generator):
    """Relu-shaped scores (half zeros: ties at the budget's last score whenever fewer than
    K are positive) over windows of 0 to 3K groups; the columns past a window are NaN."""
    ends = torch.randint(0, COLS + 1, (rows,), generator=gen).to(torch.int32).to(DEV)
    scores = torch.relu(torch.randn(rows, COLS, generator=gen)).to(DEV)
    scores = scores * (torch.rand(rows, COLS, generator=gen).to(DEV) < 0.3)
    outside = torch.arange(COLS, device=DEV)[None, :] >= ends[:, None]
    scores.masked_fill_(outside, float("nan"))
    return scores, torch.zeros(rows, dtype=torch.int32, device=DEV), ends


def _select(scores, starts, ends) -> torch.Tensor:
    out = torch.empty((scores.shape[0], K), dtype=torch.int32, device=DEV)
    M._select(SimpleNamespace(block_topk=K), scores, starts, ends, out)
    return out


@_served
@pytest.mark.parametrize(
    "width, form",
    # The cluster launch serves the 65600-wide table only (2080 is below its narrowest).
    [(2080, "fused"), (2080, "apart"), (65600, "cluster"), (65600, "fused"), (65600, "apart")],
)
def test_selection_matches_the_canonical_composition(width, form, monkeypatch):
    """The selection keeps the canonical tie order and expansion in each of its three forms:
    the cluster launch (`qsa_topk_expand_cluster`, where its table widths reach), the
    one-CTA-a-row launch, and the selection and the expansion apart."""
    table = torch.empty((4, width), device=DEV)
    assert M._topk_expand_cluster_supports(table) == (width == 65600)
    positions = torch.tensor([2043, 2047, 84000, 99999], dtype=torch.int64, device=DEV)
    visible = ((positions + 1) // 4).to(torch.int32)
    visible.clamp_(max=width)
    positions = torch.minimum(positions, (visible.to(torch.int64) * 4 + 2))
    lengths = (positions + 3).to(torch.int32)
    starts = torch.zeros_like(visible)
    generator = torch.Generator(device=DEV).manual_seed(85)
    scores = torch.relu(torch.randn((4, width), generator=generator, device=DEV) - 1.8)
    cols = torch.arange(width, device=DEV)
    scores.masked_fill_(cols[None, :] >= visible[:, None], float("nan"))
    expected = torch.empty((4, K), dtype=torch.int32, device=DEV)
    core = SimpleNamespace(block_topk=K, compress_ratio=4, token_topk=2048)
    M._select(core, scores, starts, visible, expected)
    expected_tokens = M.qsa_expand_block_indices(
        expected, positions, lengths, compress_ratio=4, token_topk=2048
    )
    if form != "cluster":
        monkeypatch.setattr(M, "_topk_expand_cluster_supports", lambda scores, max_rows: False)
    if form == "apart":
        monkeypatch.setattr(M, "_topk_expand_supports", lambda scores: False)
    launched = []
    for name in ("qsa_topk_expand_cluster", "qsa_topk_expand_decode"):
        real = getattr(M, name)
        monkeypatch.setattr(
            M,
            name,
            lambda *a, _real=real, _name=name, **k: (launched.append(_name), _real(*a, **k))[1],
        )
    result = torch.full_like(expected, -7)
    selected = torch.full_like(expected_tokens, -7)
    M._selection(core, scores, visible, positions, lengths, result, starts, selected)
    assert (
        launched
        == {
            "cluster": ["qsa_topk_expand_cluster"],
            "fused": ["qsa_topk_expand_decode"],
            "apart": [],
        }[form]
    )
    assert torch.equal(result, expected)
    assert torch.equal(selected, expected_tokens)


@_served
@pytest.mark.parametrize(
    "cap, context, launch",
    [(40, False, "cluster"), (39, False, "fused"), (40, True, "fused")],
)
def test_forty_rows_take_the_cluster_launch_at_a_cap_of_forty(cap, context, launch, monkeypatch):
    """An attention-DP rank's cluster top-k rows past the op's own 37 (`dp_topk_cluster_rows`,
    `DP_TOPK_CLUSTER_ROWS_ENV`), through the real predicate over the 65600-wide table: 40
    generation rows take one cluster launch at a cap of 40 and the one-CTA launch at 39; 40
    context rows keep the one-CTA launch (its context form) at a cap of 40. Every form gives the
    canonical block selection and expansion bit for bit."""
    rows, width = 40, 65600
    assert rows > M._TOPK_CLUSTER_MAX_ROWS
    gen = torch.Generator(device=DEV).manual_seed(4040)
    drawn = torch.randint(2051, 262000, (rows - 4,), generator=gen, device=DEV)
    edges = torch.tensor([2043, 2047, 84000, 99999], dtype=torch.int64, device=DEV)
    positions = torch.cat([edges, drawn.to(torch.int64)])
    visible = ((positions + 1) // 4).to(torch.int32)
    visible.clamp_(max=width)
    positions = torch.minimum(positions, (visible.to(torch.int64) * 4 + 2))
    lengths = (positions + 3).to(torch.int32)
    starts = torch.zeros_like(visible)
    scores = torch.relu(torch.randn((rows, width), generator=gen, device=DEV) - 1.8)
    cols = torch.arange(width, device=DEV)
    scores.masked_fill_(cols[None, :] >= visible[:, None], float("nan"))
    expected = torch.empty((rows, K), dtype=torch.int32, device=DEV)
    core = SimpleNamespace(
        block_topk=K, compress_ratio=4, token_topk=2048, dp_topk_cluster_rows=cap
    )
    M._select(core, scores, starts, visible, expected)
    expected_tokens = M.qsa_expand_block_indices(
        expected, positions, lengths, compress_ratio=4, token_topk=2048
    )
    assert M._topk_expand_cluster_supports(scores, max_rows=cap) == (cap >= rows)
    launched = []
    for name in ("qsa_topk_expand_cluster", "qsa_topk_expand_decode"):
        real = getattr(M, name)
        monkeypatch.setattr(
            M,
            name,
            lambda *a, _real=real, _name=name, **k: (
                launched.append((_name, k.get("context"))),
                _real(*a, **k),
            )[1],
        )
    result = torch.full_like(expected, -7)
    selected = torch.full_like(expected_tokens, -7)
    M._selection(
        core, scores, visible, positions, lengths, result, starts, selected, context=context
    )
    assert (
        launched
        == {
            "cluster": [("qsa_topk_expand_cluster", None)],
            "fused": [("qsa_topk_expand_decode", context)],
        }[launch]
    )
    assert torch.equal(result, expected)
    assert torch.equal(selected, expected_tokens)


@_cuda
def test_decode_capture_at_draft_seven_takes_row_s_times_8_plus_a_minus_1():
    """max_draft_len 7: eight rows per request, accepted 1..8, so the captured row is
    `s * 8 + a - 1` -- the first and the last row of a block included."""
    p, batch = 8, 4
    accepted = [1, 8, 5, 3]
    topk = torch.arange(batch * p * K, dtype=torch.int32, device=DEV).reshape(batch * p, K)
    visible = torch.arange(300, 300 + batch * p, dtype=torch.int32, device=DEV)
    md = _metadata(batch, accepted)

    _target(M.DecodeTarget)._capture_selection(md, topk, visible, batch, p)

    rows = [s * p + a - 1 for s, a in enumerate(accepted)]
    assert rows == [0, 15, 20, 26]
    torch.testing.assert_close(md.qsa_shared_topk_indices[SLOT, :batch], topk[rows])
    torch.testing.assert_close(md.qsa_shared_topk_visible_blocks[SLOT, :batch], visible[rows])
    # Other slots and rows past the batch are untouched.
    assert torch.all(md.qsa_shared_topk_indices[SLOT, batch:] == -7)
    assert torch.all(md.qsa_shared_topk_indices[0] == -7)
    assert md.qsa_shared_topk_captured_slots == {SLOT}


@_cuda
@pytest.mark.parametrize("compact", [False, True])
def test_prefill_capture_at_draft_seven(compact):
    """A mixed batch at max_draft_len 7: two context chunks of 5 and 3 rows, then three
    generation requests of 8 rows with 8, 1 and 6 accepted. A context request captures its
    chunk's last row whatever accepted count the worker left there. A `compact` selection
    (the draft-extend step's kept rows under attention TP) holds each context request's last
    row, then every generation row."""
    seq_lens = [5, 3, 8, 8, 8]
    accepted = [2, 3, 8, 1, 6]
    rows = [4, 7, 8 + 7, 16 + 0, 24 + 5]
    if compact:
        seq_lens_rows = [1, 1, 8, 8, 8]
        rows = [0, 1, 2 + 7, 10 + 0, 18 + 5]
    else:
        seq_lens_rows = seq_lens
    rows_total = sum(seq_lens_rows)
    topk = torch.arange(rows_total * K, dtype=torch.int32, device=DEV).reshape(rows_total, K)
    visible = torch.arange(400, 400 + rows_total, dtype=torch.int32, device=DEV)
    md = _metadata(5, accepted, seq_lens=seq_lens, num_contexts=2)
    md.num_ctx_tokens = 8

    _target(M.PrefillTarget)._capture_selection(md, topk, visible, compact=compact)

    torch.testing.assert_close(md.qsa_shared_topk_indices[SLOT, :5], topk[rows])
    torch.testing.assert_close(md.qsa_shared_topk_visible_blocks[SLOT, :5], visible[rows])
    assert md.qsa_shared_topk_captured_slots == {SLOT}


def _reuse_case(fresh: int):
    """A canonical capture of 16 requests and the reuse call's arguments for it."""
    gen = torch.Generator().manual_seed(11 + fresh)
    batch = 16
    scores, starts, ends = _scores_and_windows(batch, gen)
    captured_visible = ends.cpu()
    captured = _select(scores, starts, ends)
    shared = torch.full((8, 32, K), -1, dtype=torch.int32, device=DEV)
    shared[SLOT, :batch] = captured
    shared_visible = torch.zeros((8, 32), dtype=torch.int32, device=DEV)
    shared_visible[SLOT, :batch] = captured_visible.to(DEV)
    args = dict(
        shared_indices=shared[SLOT],
        shared_visible_blocks=shared_visible[SLOT],
        request_indices=torch.arange(batch, dtype=torch.int32, device=DEV),
        visible_blocks=(captured_visible + fresh).to(DEV),
        output=torch.empty((batch, K), dtype=torch.int32, device=DEV),
    )
    return args, captured_visible


@_cuda
def test_reuse_of_a_canonical_capture_stays_ascending():
    """A canonical capture plus the groups completed since is still ascending: appended ids
    are newer than every captured one, and a full row gives up its oldest ids to them, so
    the newest captured groups -- the ones next to the new ones -- are kept."""
    for fresh in (0, 2):
        args, captured_visible = _reuse_case(fresh)

        out = reuse(**args)

        assert torch.equal(out, reuse.reference(**args))
        for row, shared_row, vis in zip(
            out.cpu().tolist(), args["shared_indices"].cpu().tolist(), captured_visible.tolist()
        ):
            ids = [i for i in row if i >= 0]
            assert row == ids + [-1] * (K - len(ids)), "padding must stay last"
            assert ids == sorted(ids) and len(set(ids)) == len(ids)
            assert len(ids) == min(vis + fresh, K)
            assert all(i < vis + fresh for i in ids)
            captured = [i for i in shared_row if i >= 0]
            kept = captured[max(0, len(captured) + fresh - K) :]
            assert ids == kept + list(range(vis, vis + fresh))


# ---- score tables past the int32 range ----------------------------------------------------


def _chunked_calls(monkeypatch, rows: int, pages: int, parts, limit=None):
    """`_score_and_select` over `rows` rows and a `pages`-page table (32 tokens, compression
    4), with the scoring and the selection recorded: `(first row, rows, context_rows)` per
    scoring call, and `selected` with each row's position in its first column."""
    columns = pages * 32 // 4
    calls = []

    def scores_op(*, q, query_positions, context_rows, **_):
        calls.append((int(query_positions[0]), q.shape[0], context_rows))
        assert q.shape[0] * columns < (limit or M._SCORE_TABLE_ELEMENTS)
        return q[:, 0, :1].expand(q.shape[0], columns)

    def selection(core, scores, visible, logical, seq_lens, topk, starts, out, live_cols, context):
        assert scores.shape == (logical.shape[0], columns) and live_cols == 7
        assert context == calls[-1][2]  # the scoring call's context rows pick the launch
        out.copy_(logical[:, None].to(out.dtype).expand_as(out))

    monkeypatch.setattr(M, "qsa_paged_index_scores", scores_op)
    monkeypatch.setattr(M, "_selection", selection)
    if limit is not None:
        monkeypatch.setattr(M, "_SCORE_TABLE_ELEMENTS", limit)
    logical = torch.arange(rows)
    selected = torch.full((rows, 3), -1, dtype=torch.int32)
    table = torch.zeros(2, pages, dtype=torch.int32)
    rows_q = logical.float()[:, None, None]
    M._score_and_select(
        SimpleNamespace(compress_ratio=4),
        None,
        rows_q,
        table,
        logical,
        logical,
        32,
        parts,
        logical,
        logical,
        logical,
        logical,
        selected,
        7,
    )
    assert torch.equal(selected[:, 0], logical.to(torch.int32)), "every row selected once"
    return calls


@pytest.mark.cpu_only
def test_a_part_past_the_score_table_bound_goes_in_chunks(monkeypatch) -> None:
    # 4 pages: 32 columns; a bound of 5 x 32 + 1 elements takes 5 rows a call.
    calls = _chunked_calls(monkeypatch, 13, 4, [(0, 11, True), (11, 13, False)], 5 * 32 + 1)
    assert calls == [(0, 5, True), (5, 5, True), (10, 1, True), (11, 2, False)]


@pytest.mark.cpu_only
def test_at_max_seq_len_262144_a_call_takes_32752_rows(monkeypatch) -> None:
    # 8196 pages (262144 tokens plus the generation lead, padded to 4 pages): 65568 columns.
    assert 32752 * 65568 < 2**31 <= 32753 * 65568
    assert _chunked_calls(monkeypatch, 8192, 8196, [(0, 8192, True)]) == [(0, 8192, True)]
    assert _chunked_calls(monkeypatch, 40000, 8196, [(0, 40000, True)]) == [
        (0, 32752, True),
        (32752, 7248, True),
    ]


@pytest.mark.cpu_only
def test_score_and_select_forwards_context_flag_through_selection(monkeypatch) -> None:
    """`_score_and_select` forwards each part's `context` flag through the real `_selection`
    to `qsa_topk_expand_decode` (`True` for context slices, `False` for generation slices)."""
    columns = 32
    seen = []

    def scores_op(*, q, **_):
        return torch.zeros(q.shape[0], columns)

    def fake_topk_expand(scores, *args, out, context=False, **kwargs):
        seen.append((scores.shape[0], context))
        out.zero_()

    monkeypatch.setattr(M, "qsa_paged_index_scores", scores_op)
    monkeypatch.setattr(M, "_topk_expand_supports", lambda scores: True)
    monkeypatch.setattr(M, "qsa_topk_expand_decode", fake_topk_expand)

    rows = 10
    logical = torch.arange(rows, dtype=torch.int32)
    selected = torch.full((rows, 7), -1, dtype=torch.int32)
    table = torch.zeros(2, 4, dtype=torch.int32)
    rows_q = torch.zeros(rows, 1, 1)
    M._score_and_select(
        SimpleNamespace(compress_ratio=4, token_topk=4),
        None,
        rows_q,
        table,
        logical,
        logical,
        32,
        [(0, 7, True), (7, 10, False)],
        logical,
        logical,
        torch.zeros(rows, 1, dtype=torch.int32),
        logical,
        selected,
        columns,
    )
    assert seen == [(7, True), (3, False)]


@pytest.mark.cpu_only
def test_inforward_snapshot_64_token_cap_declared_on_model() -> None:
    """Qwen3.8 NVFP4 Modeling V2 declares the 64-token in-forward snapshot tail cap."""
    cls = M.ModelingV2Qwen38FlashNextNvfp4Sm10xDefault
    assert cls.inforward_snapshot_max_tail == 64
    assert cls.inforward_snapshot_min_main == 1


# ---- the q strides of the grouped calls (kernels stubbed, CPU tensors) ---------------------

_D, _TPB = 256, 32
#: (q heads, KV heads, fused input projection row heads): one rank, and a tp2 / tep2 rank.
_LAYOUT = {True: (24, 2, 55), False: (12, 1, 29)}
_NO_STREAM = SimpleNamespace(wait_stream=lambda other: None)
#: The draft layer's fused input projection weight, as `_draft_mm` is handed it at one rank.
_DRAFT_ATTN_IN = object()


def _ids(rows: int, width: int) -> torch.Tensor:
    """`[rows, width]` bf16, every element of row r equal to r: a row's identifier wherever it
    goes (exact to 256 rows)."""
    return torch.arange(rows).to(torch.bfloat16)[:, None].expand(rows, width).contiguous()


def _gqa_stubs(monkeypatch) -> SimpleNamespace:
    """Stub the sparse GQA kernels the attention paths reach over an e4m3 pool: each returns
    zeros, and `strides`, `q` and `requests` collect the grouped calls' q row strides, q and
    request indices. The grouped entry keeps its own `serves`, on SM103; CUDA streams are
    no-ops."""
    rec = SimpleNamespace(strides=[], q=[], requests=[])

    class Grouped:
        serves = staticmethod(M.qsa_sparse_gqa_grouped_cute.serves)

        def __call__(self, q, k, v, table, selected, request_indices, *args, **kwargs):
            rec.strides.append(q.stride(0))
            rec.q.append(q.float().clone())
            rec.requests.append(request_indices.clone())
            return torch.zeros(q.shape, dtype=q.dtype)

    class PerRow:
        @staticmethod
        def fuses_output_gate(q, k, sel, gate):
            return True

        def __call__(self, *, q, **_):
            return torch.zeros(q.shape, dtype=q.dtype)

    _stub(
        monkeypatch,
        qsa_sparse_gqa_grouped_cute=Grouped(),
        qsa_paged_sparse_gqa=PerRow(),
        _sparse_decode_supports=lambda q, k, sel: False,
        fused_sigmoid_mul_inplace=lambda out, gate, **k: None,
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: archs.SM_103)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _NO_STREAM)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    return rec


def _stub(monkeypatch, **stubs) -> None:
    for name, value in stubs.items():
        monkeypatch.setattr(M, name, value)


def _dsp_core(one_rank: bool):
    """A core at one rank (24 q / 2 KV heads) or at a tep2 rank (12 / 1 heads) over one layer of
    an e4m3 pool of 4 pages, with what the attention paths read; returns `(core, kv)`."""
    hq, hk, row = _LAYOUT[one_rank]
    data = torch.empty(4, hk, _TPB, _D, dtype=torch.float8_e4m3fn)
    kv = SimpleNamespace(k=data, v=data, k_scale=None, v_scale=None)
    pools = SimpleNamespace(kv=[kv], index_cache=[None], position_cache=None, pool_idx=[0])
    core = SimpleNamespace(
        one_rank=one_rank, heads_q=hq, heads_kv=hk, head_dim=_D, attn_in_width=row * _D,
        attn_in_tail_heads=row - hq - hk, qkv_width=(hq + 2 * hk) * _D, q_width=hq * _D,
        index_scratch_width=(row - 2 * hq - 2 * hk) * _D, index_col=(2 * hq + 2 * hk) * _D,
        index_heads=4, index_kv_heads=1, index_head_dim=128, token_topk=2048, compress_ratio=4,
        softmax_scale=_D**-0.5, rotary_dim=64, eps=1e-6, mrope_section1=11, mrope_section2=10,
        kv_scale_quant_orig=None, kv_scale_orig_quant=None, quant_mode=0, dense_threshold=0,
        mtp_enabled=True, mtp_index_share=False, dp_size=1, stream=8, decode_mm=None,
        _cos_sin=None, _mtp_cos_sin=None, _side_stream=_NO_STREAM,
        _bound=SimpleNamespace(pools=pools),
        _mtp=SimpleNamespace(q_norm=None, k_norm=None, idx_qn=None, idx_kn=None, o=None),
        _mtp_attn_in=_DRAFT_ATTN_IN, _mtp_gemv8={}, tp_sum=lambda t: t,
    )  # fmt: skip
    return core, kv


def _selection_stubs(monkeypatch, rows: int) -> torch.Tensor:
    """Stub the index kernels and return the step's [rows, block_topk] selection buffer."""
    _stub(
        monkeypatch,
        _index_query=lambda core, scratch: scratch,
        _index_plane=lambda *a, **k: None,
        _index_anchors_fp8=lambda *a, **k: None,
        _store_kv=lambda *a, **k: None,
        _score_and_select=lambda *a, **k: None,
        _decode_index_scores=lambda *a, **k: torch.zeros(a[1].shape[0], 8),
        _index_scores=lambda *a, **k: torch.zeros(k["q"].shape[0], 8),
        qsa_paged_index_scores=lambda **k: torch.zeros(k["q"].shape[0], 8),
        _topk_expand_supports=lambda scores: False,
        _selection=lambda *a, **k: None,
        _live_score_columns=lambda core, md, batch: 0,
    )
    return torch.zeros(rows, K, dtype=torch.int32)


_LAYER = SimpleNamespace(
    **dict.fromkeys(
        ("attn_in", "attn_in8", "attn_in_g", "attn_in_m", "o", "o8", "o_g", "o_m", "q_norm",
         "k_norm", "idx_qn", "idx_kn")
    )
)  # fmt: skip


def _decode_step(monkeypatch, one_rank: bool, requests: int, rpr: int):
    """A generation-only step, `requests` requests of `rpr` rows, through the decode target's
    attention block (`_attention_one_rank` at one rank)."""
    rec = _gqa_stubs(monkeypatch)
    core, _ = _dsp_core(one_rank)
    rows = requests * rpr
    proj = _ids(rows, core.attn_in_width)
    topk = _selection_stubs(monkeypatch, rows)
    _stub(
        monkeypatch,
        _dense_mm=lambda x, w, w8, mm, kind, *a, **k: proj if kind == "in" else x,
        one_rank_attn_decode_prologue=lambda *a, **k: None,
        qwen4_exp_attn_decode_prologue=lambda *a, **k: None,
        _attention_rope=lambda *a: None,
    )
    z = torch.zeros(rows, dtype=torch.int32)
    table = torch.zeros(64, 8, dtype=torch.int32)
    req = torch.arange(rows, dtype=torch.int32)
    qsa = (req, z.long(), z, z, topk, z, table, _TPB, None, None, None, True)
    target = SimpleNamespace(core=core, _kv_probe=None, _attention_prologue=lambda *a, **k: None)
    target._attention_one_rank = lambda *a, **k: M.DecodeTarget._attention_one_rank(target, *a, **k)
    bf16 = torch.bfloat16
    M.DecodeTarget._attention_block(
        target, torch.zeros(rows, 8, dtype=bf16), 0, _LAYER,
        _ids(rows, core.qkv_width), torch.zeros(rows, core.index_scratch_width, dtype=bf16),
        torch.zeros(rows, core.q_width, dtype=bf16), qsa, {"predicted_tokens_per_seq": rpr}, False,
    )  # fmt: skip
    return rec


def _mixed_step(monkeypatch, one_rank: bool, requests: int, rpr: int):
    """A step with 5 context rows, then `requests` generation requests of `rpr` rows, through
    the prefill target's attention core."""
    rec = _gqa_stubs(monkeypatch)
    core, _ = _dsp_core(one_rank)
    num_ctx = 5
    rows = num_ctx + requests * rpr
    topk = _selection_stubs(monkeypatch, rows)
    z = torch.zeros(rows, dtype=torch.int32)
    table = torch.zeros(64, 8, dtype=torch.int32)
    step = SimpleNamespace(
        qsa=(torch.arange(rows, dtype=torch.int32), z.long(), z, z, topk, z, table, _TPB, None, True),
        num_tokens=rows, stage=False, nvfp4_context=None, fp8_pages=None, live_cols=None,
        attn={"num_ctx_tokens": num_ctx, "predicted_tokens_per_seq": rpr},
    )  # fmt: skip
    target = SimpleNamespace(core=core, _layers=[None], _step=step, _kv_probe=None)
    t, bf16 = rows + 3, torch.bfloat16
    M.PrefillTarget._attention_core(
        target, _ids(t, core.attn_in_width), _ids(t, core.qkv_width),
        torch.zeros(t, core.index_scratch_width, dtype=bf16),
        torch.zeros(t, core.q_width, dtype=bf16), 0,
    )  # fmt: skip
    return rec


def _draft_stubs(monkeypatch, core, rows: int, contexts: list, requests: int, rpr: int):
    """The draft layer's step around its attention: projections, index branch and tail stubbed
    (packed q, k, v rows and the interleaved gate, as `_mtp_qkv` returns them). Returns the
    step's metadata (`contexts`: the context requests' row counts) and the draft binding."""
    topk = _selection_stubs(monkeypatch, rows)
    proj = _ids(rows, core.attn_in_width)
    qkv = _ids(rows, core.qkv_width)
    qg = _ids(rows, core.heads_q * 2 * _D).view(rows, core.heads_q, 2 * _D)
    _stub(
        monkeypatch,
        TrtllmAttentionMetadata=object,
        _draft_mm=lambda x, w, packed, gemm: proj if w is _DRAFT_ATTN_IN else x,
        qwen4_exp_qk_norm_rope=lambda *a, **k: None,
        qsa_paged_index_store=lambda *a, **k: None,
        qsa_prefill_compress=lambda *a, **k: None,
        _draft_pad_rows=lambda core, counts, rows: 0,
        _draft_positions=lambda positions: (None, None, None),
        _mtp_front=lambda core, mtp, embed, ids, hidden: (hidden, hidden, hidden),
        _mtp_qkv=lambda core, mtp, mixed, pos3: (qkv, qg[:, :, _D:], None, None),
        _mtp_index_branch=lambda *a, **k: torch.zeros(rows, 4, 128),
        _mtp_tail=lambda core, mtp, x, attn, inject, pad_rows: x,
    )
    z = torch.zeros(rows, dtype=torch.int32)
    seqs = len(contexts) + requests
    md = SimpleNamespace(
        num_ctx_tokens=sum(contexts), num_contexts=len(contexts), num_seqs=seqs, num_tokens=rows,
        kv_lens_runtime=torch.ones(seqs, dtype=torch.int32),
        seq_lens_cuda=torch.tensor(contexts + [rpr] * requests, dtype=torch.int32),
        qsa_in_mtp_draft_loop=False, qsa_indexer_skip_topk=False,
        qsa_req_idx_per_token=torch.arange(rows, dtype=torch.int32),
        qsa_logical_positions=z.long(), qsa_block_table=torch.zeros(64, 8, dtype=torch.int32),
        tokens_per_block=_TPB, qsa_topk_indices=topk, qsa_visible_blocks=z, qsa_sequence_lengths=z,
        qsa_topk_row_starts=z,
    )  # fmt: skip
    draft = SimpleNamespace(kv=core._bound.pools.kv[0], index_cache=None, position_cache=None)
    core._draft_step_bind = lambda md: (draft, 0)
    return md, draft


def _draft_decode_step(monkeypatch, one_rank: bool, requests: int, rpr: int):
    """The draft loop's draft-extend step over a generation-only batch, `rpr` rows a request:
    `_mtp_attention` at one rank, `mtp_forward` at a tep2 rank."""
    rec = _gqa_stubs(monkeypatch)
    core, _ = _dsp_core(one_rank)
    rows = requests * rpr
    md, draft = _draft_stubs(monkeypatch, core, rows, [], requests, rpr)
    hidden = torch.zeros(rows, core.stream, dtype=torch.bfloat16)
    if one_rank:
        target = object.__new__(M.DecodeTarget)
        target.core = core
        M.DecodeTarget._mtp_attention(
            target, hidden, md, {}, draft, 0, rows, requests, rpr, True,
            False, False, None, None, None,
        )  # fmt: skip
    else:
        target = object.__new__(M.DecodeTarget)
        target.core = core
        target.step_args = lambda md: {}
        target._trunk_pos3 = None
        positions = torch.zeros(3, rows, dtype=torch.int32)
        M.DecodeTarget.mtp_forward(target, None, None, positions[0], positions, hidden, md)
    return rec


def _draft_extend_step(monkeypatch, one_rank: bool, requests: int, rpr: int):
    """The draft-extend step of a batch with two context requests (3 and 4 rows) and `requests`
    generation requests of `rpr` rows: each context request's last row and every generation row
    are attended."""
    rec = _gqa_stubs(monkeypatch)
    core, _ = _dsp_core(one_rank)
    rows = 7 + requests * rpr
    md, _ = _draft_stubs(monkeypatch, core, rows, [3, 4], requests, rpr)
    target = SimpleNamespace(core=core, step_args=lambda md: {})
    hidden = torch.zeros(rows, core.stream, dtype=torch.bfloat16)
    ids = torch.zeros(rows, dtype=torch.int32)
    M.PrefillTarget.mtp_forward(target, None, None, ids, None, hidden, md)
    return rec


@pytest.mark.cpu_only
@pytest.mark.parametrize("one_rank", [True, False], ids=["one rank", "tep2"])
def test_mixed_grouped_calls_read_q_with_the_decode_steps_strides(one_rank, monkeypatch) -> None:
    """The grouped kernel compiles per q strides, and the engine's warm-up runs decode steps
    only: a mixed step's grouped call reads q with the strides of the decode step at its layout
    (off the projection row at one rank, off the packed rows elsewhere), the trunk's and the
    draft layer's alike. Each grouped call takes its step's generation rows, q and request
    indices alike (every row's inputs carry its row number): all rows of a decode step, the rows
    past the 5 context rows of a mixed step, past the two context requests' 7 of a draft-extend
    step."""
    core, _ = _dsp_core(one_rank)
    want = core.attn_in_width if one_rank else core.qkv_width
    requests, rpr = 32, 4
    rows = requests * rpr
    first_gen = {_decode_step: 0, _mixed_step: 5, _draft_decode_step: 0, _draft_extend_step: 7}
    for decode, mixed in ((_decode_step, _mixed_step), (_draft_decode_step, _draft_extend_step)):
        recs = [step(monkeypatch, one_rank, requests, rpr) for step in (decode, mixed)]
        strides = [rec.strides for rec in recs]
        assert strides == [[want], [want]], (decode.__name__, strides)
        for step, rec in zip((decode, mixed), recs):
            gen = torch.arange(first_gen[step], first_gen[step] + rows)
            (q,), (req,) = rec.q, rec.requests
            assert torch.equal(q, gen.float()[:, None, None].expand(rows, *q.shape[1:])), (
                step.__name__
            )
            assert torch.equal(req.long(), gen), step.__name__


@pytest.mark.cpu_only
@pytest.mark.parametrize("one_rank", [True, False], ids=["one rank", "tep2"])
def test_draft_decode_q_is_the_rows_packed_q(one_rank) -> None:
    """A draft-extend step's generation rows' q, gathered with the draft decode step's strides."""
    core, _ = _dsp_core(one_rank)
    qkv = torch.randn(9, core.qkv_width).to(torch.bfloat16)
    rows = torch.tensor([2, 6, 7, 8])
    q = M._draft_decode_q(core, qkv, rows)
    assert torch.equal(q, M._packed_q(core, qkv)[rows])
    assert q.stride(0) == (core.attn_in_width if one_rank else core.qkv_width)
