# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the forward-tail spec fold (ops/m3_fold_tail and M3SpecStepFold.in_forward).

The tail must write exactly what the sampler's store (slot_scatter) and then the engine's next-step gathers
(step_gather, rows = the stored rows in order, first previous row 0) write, for the rows the step armed, and nothing
when the step was not armed.
"""

import types

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8 import modeling
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops import (
    m3_fold_tail,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import m3_spec_tail_sm107 as m3_spec_tail

if not torch.cuda.is_available():
    pytest.skip("m3_fold_tail requires a CUDA device", allow_module_level=True)

VOCAB = 200064
NUM_SLOTS = 9
MAX_ROWS = 8
STALE = -4


def _store(widths, g):
    wn, wx, wd = widths
    i32 = dict(dtype=torch.int32, device="cuda")
    return types.SimpleNamespace(
        new_tokens=torch.randint(
            0, VOCAB, (wn, NUM_SLOTS, 1), generator=g, device="cuda", dtype=torch.int32
        ),
        next_new_tokens=torch.randint(
            0, VOCAB, (wx, NUM_SLOTS, 1), generator=g, device="cuda", dtype=torch.int32
        ),
        next_draft_tokens=torch.randint(
            0, VOCAB, (NUM_SLOTS, wd), generator=g, device="cuda", dtype=torch.int32
        ),
        new_tokens_lens=torch.randint(1, 5, (NUM_SLOTS,), generator=g, **i32),
    )


def _clone(ns):
    return types.SimpleNamespace(**{k: v.clone() for k, v in vars(ns).items()})


def _outputs(rows, t, g):
    d = t - 1
    return {
        "new_tokens": torch.randint(
            0, VOCAB, (rows, t), generator=g, device="cuda", dtype=torch.int32
        ),
        "next_new_tokens": torch.randint(
            0, VOCAB, (rows, t), generator=g, device="cuda", dtype=torch.int32
        ),
        "next_draft_tokens": torch.randint(
            0, VOCAB, (rows, d), generator=g, device="cuda", dtype=torch.int32
        ),
        "new_tokens_lens": torch.randint(
            1, t + 1, (rows,), generator=g, device="cuda", dtype=torch.int32
        ),
    }


def _engine(t):
    i32 = dict(dtype=torch.int32, device="cuda")
    return (
        torch.full((MAX_ROWS * t,), STALE, **i32),
        torch.full((MAX_ROWS * (t - 1),), STALE, **i32),
        torch.full((MAX_ROWS * t,), STALE, **i32),
        torch.full((MAX_ROWS,), STALE, **i32),
    )


def _reference(store, engine, slots, out, t):
    """slot_scatter into the store, then step_gather of the next step's inputs from it."""
    assert m3_spec_tail.slot_scatter(
        slots,
        out["new_tokens"],
        store.new_tokens.squeeze(-1).T,
        out["next_new_tokens"],
        store.next_new_tokens.squeeze(-1).T,
        out["new_tokens_lens"],
        store.new_tokens_lens,
        out["next_draft_tokens"],
        store.next_draft_tokens,
    )
    p = slots.numel()
    ids, draft, pos_off, kv_off = engine
    slots32 = slots.to(torch.int32)
    assert m3_spec_tail.step_gather(
        store.next_new_tokens,
        store.next_draft_tokens,
        store.new_tokens_lens,
        slots32,
        slots32.repeat_interleave(t),
        p,
        t,
        t - 1,
        ids,
        0,
        draft,
        0,
        pos_off,
        kv_off,
        0,
    )


def _tail(store, engine, ctrl, slots_buf, out, t, rows, cpp=False, one_warp=False):
    ids, draft, pos_off, kv_off = engine
    assert m3_fold_tail.fold_tail(
        ctrl,
        slots_buf,
        rows,
        out["new_tokens"],
        store.new_tokens.squeeze(-1).T,
        out["next_new_tokens"],
        store.next_new_tokens.squeeze(-1).T,
        out["next_draft_tokens"],
        store.next_draft_tokens,
        out["new_tokens_lens"],
        store.new_tokens_lens,
        ids,
        draft,
        pos_off,
        kv_off,
        t,
        cpp=cpp,
        one_warp=one_warp,
    )


# MV2-EXCEPTION(unit-test): bit identity with the sampler's slot_scatter then the engine's step_gather is this op's
# contract: it does no floating point arithmetic (integer copies of token ids and lengths, and kv_off = lens - T)
@pytest.mark.parametrize("armed", [True, False], ids=["armed", "unarmed"])
@pytest.mark.parametrize("cpp", [False, True], ids=["triton", "cpp"])
@pytest.mark.parametrize("rows", [1, 2, 4, 8])
@pytest.mark.parametrize("widths", [(4, 4, 3), (8, 8, 7)], ids=["store=step", "store wider"])
def test_tail_matches_scatter_then_gather(rows, widths, cpp, armed) -> None:
    """Armed (ctrl[0] = rows): the store bit for bit; engine rows [0, P*T) / [0, P) bit for bit (the forward reads
    only those rows). Unarmed (ctrl[0] = 0, the step was not armed): the store and the engine buffers are untouched."""
    t = 4
    g = torch.Generator(device="cuda").manual_seed(1000 * rows + widths[0])
    store = _store(widths, g)
    out = _outputs(rows, t, g)
    slots = torch.randperm(NUM_SLOTS, generator=g, device="cuda")[:rows]
    ref_store, tail_store = _clone(store), _clone(store)
    ref_engine, tail_engine = _engine(t), _engine(t)
    if armed:
        _reference(ref_store, ref_engine, slots, out, t)
    ctrl = torch.tensor([rows if armed else 0], dtype=torch.int32, device="cuda")
    slots_buf = torch.zeros(MAX_ROWS, dtype=torch.long, device="cuda")
    slots_buf[:rows] = slots
    _tail(tail_store, tail_engine, ctrl, slots_buf, out, t, rows, cpp)
    torch.cuda.synchronize()
    for name in vars(store):
        assert torch.equal(getattr(ref_store, name), getattr(tail_store, name)), name
    spans = (rows * t, rows * (t - 1), rows * t, rows) if armed else (0, 0, 0, 0)
    for k, (ref, got, n) in enumerate(zip(ref_engine, tail_engine, spans)):
        assert torch.equal(ref[:n], got[:n]), k
        assert torch.all(got[n:] == STALE), k


def _fold():
    fold = modeling.M3SpecStepFold()
    t = 4
    engine = _engine(t)
    fold.bind_engine_buffers(*engine, max_batch_size=MAX_ROWS)
    g = torch.Generator(device="cuda").manual_seed(11)
    fold.bind_sampler_store(_store((4, 4, 3), g))
    return fold, g, t


def test_fold_handshake_stages_only_confirmed_rows() -> None:
    """begin_step arms; the sampler confirms only the armed rows from the tail's outputs; the next step is staged only
    for exactly those rows in that order. Outputs the tail did not run on (another dict, a mixed step, an unarmed
    step) are never reported stored."""
    fold, g, t = _fold()
    assert fold.begin_step([3, 5], 2) is False  # nothing staged before the first forward
    out = _outputs(2, t, g)
    fold.store_in_forward(out)
    assert fold.sampler_rows_stored(out, 0, [3, 5]) is True
    assert fold.begin_step([3, 5], 2) is True
    out = _outputs(2, t, g)
    fold.store_in_forward(out)
    assert (
        fold.sampler_rows_stored(out, 0, [5, 3]) is False
    )  # other order: the sampler stores itself
    assert fold.begin_step([5, 3], 2) is False

    fold, g, t = _fold()
    fold.begin_step([1], 1)
    fold.store_in_forward(_outputs(1, t, g))
    assert fold.sampler_rows_stored(_outputs(1, t, g), 0, [1]) is False
    fold.begin_step(None, 1)
    out = _outputs(1, t, g)
    fold.store_in_forward(out)
    assert fold.sampler_rows_stored(out, 0, [1]) is False
    fold.begin_step([1], 1)
    out = _outputs(1, t, g)
    fold.store_in_forward(out)
    assert fold.sampler_rows_stored(out, 1, [1]) is False  # rows were skipped (chunked context)


def test_a_padded_step_after_an_armed_one_writes_nothing() -> None:
    """K3 #150 check #5: CUDA-graph padding rows carry no seq slot, so the engine passes rows=None for a padded step.
    Even right after an armed step, that step uploads ctrl 0 and its forward tail leaves the store and the engine
    buffers untouched (a dummy row never writes a live slot)."""
    fold, g, t = _fold()
    fold.begin_step([2, 4], 2)
    fold.store_in_forward(_outputs(2, t, g))
    torch.cuda.synchronize()
    assert int(fold._ctrl.item()) == 2

    fold.begin_step(None, 4)
    torch.cuda.synchronize()
    assert int(fold._ctrl.item()) == 0
    store_before = _clone(fold.store)
    engine_before = [buf.clone() for buf in fold.step_inputs]
    fold.store_in_forward(_outputs(4, t, g))
    torch.cuda.synchronize()
    for name in vars(store_before):
        assert torch.equal(getattr(store_before, name), getattr(fold.store, name)), name
    for before, buf in zip(engine_before, fold.step_inputs):
        assert torch.equal(before, buf)


# MV2-EXCEPTION(unit-test): bit identity with the one-CTA-per-row fold-tail kernel is this op's contract: it does no
# floating point arithmetic (the in-kernel one-warp form the drafter's last draft_step pass runs writes the same
# integer copies)
@pytest.mark.parametrize("rows", [1, 2, 4, 8])
@pytest.mark.parametrize("widths", [(4, 4, 3), (8, 8, 7)], ids=["store=step", "store wider"])
def test_one_warp_form_is_bitwise_the_kernel(rows, widths) -> None:
    """The in-kernel form (one warp over the rows: what the drafter's last-pass draft_step runs in its last CTA, H-R2-3)
    writes exactly what the one-CTA-per-row kernel writes, armed and unarmed."""
    t = 4
    for trial in range(3):
        g = torch.Generator(device="cuda").manual_seed(100 * rows + trial)
        store, out, engine = _store(widths, g), _outputs(rows, t, g), _engine(t)
        slots_buf = torch.randperm(NUM_SLOTS, generator=g, device="cuda")[:MAX_ROWS].to(torch.long)
        for armed in (rows, 0):
            ctrl = torch.tensor([armed], dtype=torch.int32, device="cuda")
            a_store, a_engine = _clone(store), tuple(e.clone() for e in engine)
            b_store, b_engine = _clone(store), tuple(e.clone() for e in engine)
            _tail(a_store, a_engine, ctrl, slots_buf, out, t, rows, cpp=True)
            _tail(b_store, b_engine, ctrl, slots_buf, out, t, rows, cpp=True, one_warp=True)
            torch.cuda.synchronize()
            for k in vars(a_store):
                assert torch.equal(getattr(a_store, k), getattr(b_store, k)), (k, armed, trial)
            for x, y in zip(a_engine, b_engine):
                assert torch.equal(x, y), (armed, trial)


def test_the_store_wait_precedes_only_a_plain_launch_under_capture():
    """The store wait is an external-event wait node under graph capture, which drops the next kernel's PDL edge:
    it may precede the fold tail (a plain launch); any other launch fails the capture (eager steps are not checked)."""
    # Kept (graph-specific, not a per-op graph test): the behavior is the fold's store wait under capture (a wait node
    # that drops the next launch's PDL edge, refused before any launch but the plain fold tail), which belongs to no
    # single op and exists only in a captured step.
    fold = modeling.M3SpecStepFold()
    device = torch.device("cuda")
    call_input_ids, call_draft_tokens, call_position_id_offsets, call_kv_lens_offsets = (
        torch.zeros(8, dtype=torch.int32, device=device) for _ in range(4)
    )
    fold.bind_engine_buffers(
        call_input_ids, call_draft_tokens, call_position_id_offsets, call_kv_lens_offsets, 4
    )
    assert fold.STORE_WAIT_BEFORE == frozenset({"fold_tail"})
    fold._wait_store_copies(before="draft_step")  # eager: allowed
    x = torch.zeros(4, device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fold._wait_store_copies(before="fold_tail")
            x.add_(1)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(x, torch.ones(4, device=device))
        bad = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="PDL edge"):
            with torch.cuda.graph(bad, stream=stream):
                fold._wait_store_copies(before="draft_step")
