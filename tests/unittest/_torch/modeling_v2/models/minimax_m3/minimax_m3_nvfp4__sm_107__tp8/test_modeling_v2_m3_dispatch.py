# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tp8 (Rubin, two trays) decode target's fast-path table (``modeling.py``: the row ranges and the selection
functions): its row ranges against the catalog cells that certify them, and the selections where another choice
would compute a wrong result (an uncertified shape, a decode step wider than the decode buffers, an activation format
the path does not read, a push no boundary consumes, a capacity past the entry's).

CPU only: nothing here launches a kernel.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8 import (  # noqa: E501
    modeling as dispatch,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops import (  # noqa: E501
    m3_draft_step as draft_step_kernel,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.comm import (  # noqa: E501
    m3_boundary_allreduce_norm as boundary_entry,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.gemm import (  # noqa: E501
    m3_projection as projection,
)

ROWS = range(1, dispatch.DECODE_MAX_TOKENS + 2)  # every decode row count and the first one past it
_DECODE_ROWS = range(1, dispatch.DECODE_MAX_TOKENS + 1)

#: Every TP8 per-rank MXFP8 projection (N, K): sparse-layer QKV + index, dense QKV, o_proj, shared gate_up / down,
#: dense gate_up / down.
TP8_PROJECTIONS = (
    (1536, 6144),
    (1280, 6144),
    (6144, 1024),
    (768, 6144),
    (6144, 384),
    (3072, 6144),
    (6144, 1536),
)


@pytest.fixture(autouse=True)
def _policy():
    """Every test starts outside require mode with nothing logged, and leaves it so."""
    dispatch.set_require(False)
    dispatch.reset_logged()
    yield
    dispatch.set_require(False)
    dispatch.reset_logged()


@pytest.mark.parametrize("fast_path", dispatch.FAST_PATHS, ids=lambda r: r.path)
def test_every_covered_shape_is_a_certified_cell(fast_path) -> None:
    uncertified = fast_path.keys - fast_path.certified()
    assert not uncertified, (
        f"{fast_path.path} covers {sorted(uncertified, key=str)} but "
        f"{type(fast_path.entry).__name__}.CELLS certifies none of them: add a cell or narrow the range"
    )


def test_the_decode_layer_covers_every_decode_row() -> None:
    """Two requests verifying 1 + 3 drafts; a wider step runs the generic layer. The decode layer takes every one of
    those rows with no row check of its own: the fused embedding, the MoE engine, the boundary pushes and the GEMV
    tables all cover 1..DECODE_MAX_TOKENS."""
    assert dispatch.DECODE_MAX_TOKENS == 8
    for bound in (
        dispatch.EMBED_FIRSTNORM_MAX_TOKENS,
        dispatch.MOE_ENGINE_MAX_TOKENS,
        dispatch.ATTN_PUSH_MAX_TOKENS,
        dispatch.DENSE_PUSH_MAX_TOKENS,
        dispatch.MOE_PUSH_MAX_TOKENS,
        projection.DECODE_MAX_TOKENS,
    ):
        assert bound == dispatch.DECODE_MAX_TOKENS


# ------------------------------------------------------------------ the sparse layers' block selection


def test_the_384_thread_select_launches_without_the_early_trigger() -> None:
    """The select's cells certify the launch without the early PDL trigger; releasing the dependents before the
    selection is written would let them read a stale one."""
    assert dispatch.LONG_SELECT_DSL.keys == frozenset(dispatch.LONG_SELECT_DSL_KEY_WIDTHS)
    keys = dispatch.long_select_dsl_keys()
    assert [key[1:] for key in keys] == [(False, dispatch.SELECT_LONG_TRIGGER_PHASE)]


def test_an_index_score_cell_of_another_schedule_certifies_nothing() -> None:
    spec = dict(seq_lens=(165521,), qlen=4, heads=1, split_k=512, early=True)
    assert tuple(dispatch.INDEX_SCORE.certifies(spec)) == ()
    assert tuple(dispatch.INDEX_SCORE.certifies(dict(spec, split_k=1272, heads=2))) == ()
    assert tuple(dispatch.INDEX_SCORE.certifies(dict(spec, split_k=1272))) == (1,)


# ------------------------------------------------------------------ the dense layers' full-context decode


def test_the_fullctx_entry_cells_run_at_the_forward_plan_capacity() -> None:
    """The forward takes KV lengths up to its plan capacity; the entry is built for exactly that capacity."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.attention import (  # noqa: E501
        m3_fullctx_decode as entry,
    )

    assert entry.MAX_KV_LEN == dispatch.FULLCTX_DECODE_MAX_KV_LEN


# ------------------------------------------------------------------ the decode MXFP8 GEMVs (GEMM/AR lane)


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("nk", (*TP8_PROJECTIONS, (256, 512)), ids=str)
def test_every_linear_path_reads_its_activation_format(nk, rows) -> None:
    """An MXFP8 activation (a producer quantized it) goes to a path that reads MXFP8 and a bf16 one to a path that
    reads bf16, at every projection (and an unknown one), every decode row and past it; which of the two is perf."""
    assert projection.linear_path(*nk, rows, prequant=True) in (
        projection.MX_GEMV_PATH,
        projection.PREQUANT_GEMM_PATH,
    )
    assert projection.linear_path(*nk, rows, prequant=False) in (
        projection.MX_GEMV_BF16_PATH,
        projection.GENERIC_GEMM_PATH,
    )


# ------------------------------------------------------------------ the fused first drafter inputs


def test_one_decision_selects_every_fused_path() -> None:
    """A fused step (the fused verify's (draft length, requests)) is covered by every fused path the step then takes:
    the first drafter inputs, their capture norm rows, the draft loop, its draft inputs and boundaries."""
    for draft_len, requests in dispatch.SHARD_ACCEPT.keys | dispatch.SAMPLED_ACCEPT.keys:
        rows = requests * (draft_len + 1)
        assert dispatch.DRAFT_STEP.covers((draft_len, requests))
        assert dispatch.FUSED_FIRST_INPUTS.covers(requests)
        assert dispatch.CAPTURE_NORM.covers(rows)
        assert dispatch.DRAFT_INPUT.covers(rows) and dispatch.DRAFT_INPUT.covers(requests)
        assert dispatch.DRAFT_MC_AR.covers(rows) and rows <= dispatch.DRAFT_BOUNDARY_MAX_ROWS


# ------------------------------------------------------- the multicast boundary all-reduce (GEMM/AR lane)


def test_both_boundaries_take_the_multicast_all_reduce() -> None:
    """One 8-token bucket for the whole decode step (both boundaries multicast, the MoE boundary publishing the next
    QKV's MXFP8 rows), and the generic boundaries (prefill, mixed steps, wide decode steps) stay within the certified
    8-token bucket on the multicast kernel (``m3_boundary_allreduce_norm``)."""
    assert dispatch.MC_ALLREDUCE.keys == frozenset(_DECODE_ROWS)
    assert dispatch.m3_mc_allreduce.BUCKETS[0] == dispatch.DECODE_MAX_TOKENS
    # The MoE pushes only from its engine, at the engine's rows.
    assert dispatch.MOE_PUSH_MAX_TOKENS == dispatch.MOE_ENGINE_MAX_TOKENS == 8
    assert boundary_entry.MC_ROWS == dispatch.DECODE_MAX_TOKENS


# ------------------------------------------------------------------ the drafter's head


def test_prebuild_draft_head_is_idempotent_and_keeps_replaced_copies(monkeypatch) -> None:
    """A repeated cache_derived_state with an unchanged head weight keeps the built (placed) copy; a changed weight
    rebuilds it and keeps the old copy alive, so a CUDA graph captured earlier never reads unmapped memory."""

    import torch

    built = []

    def fake_prepare(lm_head, tp_rank):
        head = SimpleNamespace(weight=lm_head.weight)
        built.append(head)
        return head

    monkeypatch.setattr(draft_step_kernel, "prepare_head", fake_prepare)
    worker = object.__new__(dispatch.M3Eagle3Worker)
    worker._m3_draft_head = None
    worker._m3_draft_head_version = None
    worker._m3_draft_head_graveyard = []
    worker.mapping = SimpleNamespace(tp_rank=0)
    monkeypatch.setattr(worker, "_m3_drafter_supported", lambda dm: True, raising=False)
    model = SimpleNamespace(lm_head=SimpleNamespace(weight=torch.zeros(4, 4)))

    assert worker.prebuild_draft_head(model) and len(built) == 1
    first = worker._m3_draft_head
    assert worker.prebuild_draft_head(model) and len(built) == 1 and worker._m3_draft_head is first
    model.lm_head.weight.add_(1.0)  # new values: version bump
    assert worker.prebuild_draft_head(model) and len(built) == 2
    assert worker._m3_draft_head is built[1] and worker._m3_draft_head_graveyard == [first]
