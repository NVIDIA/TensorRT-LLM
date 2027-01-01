# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every target's core `on_step` gives each request scheduled in a step its own Engram look-back row, as stock's history
does, however many there are, and seeds a request new to the engine with its look-back tokens read through
`get_tokens_range` (only the `max_ngram - 1` tokens before its first position, as the engine's
`prepare_disagg_generation_request` reads them), never the whole history (`get_tokens`, O(prompt) host time for a
~1M-token generation request); the ring holds those tokens (compressed ids) at their positions. A released request's
row goes to the next request; an unscheduled one keeps its row. On dep / tep8 (which skip a step with the same requests
in the same rows) a churn step re-places the rows and a released request rescheduled in its old row is seeded again."""

import importlib
from types import SimpleNamespace as NS

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_history_slots import (
    EngramHistorySlots,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="imports the target (CUDA build)"
)
_PKG = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41"
ALL = ["dep", "tep8_moe_tp4_ep2", "dep2", "cep2"]
SKIPPING = ["dep", "tep8_moe_tp4_ep2"]  # the targets whose on_step skips an unchanged step
DEV = "cuda"


def _mod(target):
    return importlib.import_module(f"{_PKG}.flash_nvfp4__sm_103__{target}.modeling")


class _Core(NS):
    """The core's on_step state; `hist` / `req_slot` are the slots helper's, as on the core."""

    hist = property(lambda self: self.engram_slots.hist)
    req_slot = property(lambda self: self.engram_slots.req_slot)


class _Req:
    def __init__(self, rid, tokens, context=False):
        self.py_request_id, self.tokens = rid, tokens
        self.is_context_init_state = context
        self.context_current_position = len(tokens) if context else 0
        self.ranges = []

    def get_num_tokens(self, beam):
        return len(self.tokens)

    def get_tokens_range(self, beam, start, end):
        self.ranges.append((start, end))
        return self.tokens[start:end]

    def get_tokens(self, beam):
        raise AssertionError("on_step must not read a request's whole history")


def _core(mod, vocab=64):
    return _Core(
        engram_slots=EngramHistorySlots(mod._RING, -7, mod._MAX_REQS, DEV),
        cfg=NS(engram_max_ngram_size=3), _prev_reqs=0, _prev_ids=None, _staging={},
        engram_hash=NS(token_map=torch.arange(vocab, device=DEV, dtype=torch.int64) * 3),
        _host_token_map=None,
    )  # fmt: skip


def _stepper(mod, core):
    def step(reqs, kvm=None):
        mod.ModelingV2Core.on_step(core, NS(context_requests=[], generation_requests=reqs), kvm)

    return step


def test_cep2_prompt_length_follows_the_current_step() -> None:
    mod = _mod("cep2")
    core = _core(mod)
    core._swa_tables, core.rope, core.mapping = None, {}, NS()
    rows = torch.arange(2, device=DEV)
    long = _Req(11, [1, 2], context=True)
    other = _Req(12, [3, 4], context=True)
    long.orig_prompt_len = 262144

    kvm = NS(is_estimating_kv_cache=False)

    def check(context: list, generation: list, expected: int) -> None:
        requests = NS(context_requests=context, generation_requests=generation)
        mod.ModelingV2Core.on_step(core, requests, kvm)
        assert core._cp_prompt_len == expected
        for cp_rows in (rows, None):
            step = mod._Step(
                n=2,
                nreq=len(context) + len(generation),
                positions=rows,
                tok_req=rows,
                cs=rows,
                ce=rows,
                bounds=[],
                uniform=True,
                capturing=False,
                cp_rows=cp_rows,
            )
            ctx = mod.ModelingV2Core._step_ctx(core, step, NS(kv_cache_manager=None), [], False)
            assert ctx.cp_prompt_len == (expected if cp_rows is not None else 0)

    check([long], [], 262144)
    long.is_dummy = True
    check([long], [], 0)
    long.is_dummy = False
    kvm.is_estimating_kv_cache = True
    check([long], [], 0)
    kvm.is_estimating_kv_cache = False
    check([long], [], 262144)
    check([other], [], 0)
    check([long], [], 262144)
    check([long, other], [], 0)
    check([long], [], 262144)
    check([], [long], 0)


@pytest.mark.parametrize("target", ALL)
@pytest.mark.parametrize("history", [1, 1000003])
@pytest.mark.parametrize("context", [False, True])
def test_new_request_seeds_only_the_look_back(target, history, context):
    mod = _mod(target)
    core = _core(mod)
    tokens = [(7 * i + 1) % 64 for i in range(history + (0 if context else 1))]
    req = _Req(11, tokens, context)
    mod.ModelingV2Core.on_step(
        core,
        NS(context_requests=[req] if context else [], generation_requests=[] if context else [req]),
        None,
    )
    torch.cuda.synchronize()
    p0 = history if context else len(tokens) - 1
    lo = max(0, p0 - 2)
    assert req.ranges == ([(lo, p0)] if p0 > lo else [])
    slot = core.engram_slots.row_of(11)
    for pos in range(lo, p0):
        assert int(core.hist[slot, pos % mod._RING]) == tokens[pos] * 3, pos
    assert int(core.req_slot[0]) == slot


@pytest.mark.parametrize("target", ALL)
def test_600_requests_in_one_step(target):
    """Stock's history keeps a row for every request the rank holds: 600 distinct requests scheduled in one step (the
    KV cache manager holds 640) each get their own row and their seeds; none is taken from another live request."""
    mod = _mod(target)
    core = _core(mod)
    reqs = [_Req(1000 + i, [(3 * i + k) % 64 for k in range(6)]) for i in range(600)]
    _stepper(mod, core)(reqs, NS(max_batch_size=640))
    torch.cuda.synchronize()
    rows = [core.engram_slots.row_of(r.py_request_id) for r in reqs]
    assert len(set(rows)) == 600 and core.engram_slots.dummy >= 640
    assert max(rows) < core.engram_slots.dummy
    assert core.req_slot[:600].tolist() == rows
    for r, row in zip(reqs, rows):  # both look-back tokens of a 3-gram before the step's position 5
        assert core.hist[row, 3 % mod._RING].item() == r.tokens[3] * 3
        assert core.hist[row, 4 % mod._RING].item() == r.tokens[4] * 3


@pytest.mark.parametrize("target", ALL)
def test_a_released_row_is_reused_and_an_unscheduled_request_keeps_its_row(target):
    mod = _mod(target)
    core = _core(mod)
    step = _stepper(mod, core)
    a, b, c = (_Req(i, [(5 * i + k) % 64 for k in range(10)]) for i in (1, 2, 3))
    step([a, b])
    row_a, row_b = core.engram_slots.row_of(1), core.engram_slots.row_of(2)
    step([b])  # a is not scheduled this step: it keeps its row and its history
    assert core.engram_slots.row_of(1) == row_a
    mod.ModelingV2Core.release_request_state(
        core, 1
    )  # the engine released a: its row goes to the next request
    step([b, c])
    torch.cuda.synchronize()
    assert core.engram_slots.row_of(1) is None and core.engram_slots.row_of(3) == row_a
    assert core.engram_slots.row_of(2) == row_b
    for pos in (7, 8):  # c's own look-back seeds replaced a's in the reused row
        assert core.hist[row_a, pos % mod._RING].item() == c.tokens[pos] * 3 != a.tokens[pos] * 3


@pytest.mark.parametrize("target", SKIPPING)
def test_churn_replaces_the_rows(target):
    """A step with the same requests in the same rows leaves the rows alone; a churn step re-places them, seeds the
    new request, and pads the stale rows past the requests."""
    mod = _mod(target)
    core = _core(mod)
    step = _stepper(mod, core)
    a, b, c = (_Req(i, [(5 * i + k) % 64 for k in range(10)]) for i in (1, 2, 3))
    step([a, b])
    torch.cuda.synchronize()
    a.ranges.clear(), b.ranges.clear()
    step([b, c])  # a left, c entered: rows re-placed, c seeded, a's slot kept for it
    torch.cuda.synchronize()
    assert core.req_slot[:2].tolist() == [core.engram_slots.row_of(2), core.engram_slots.row_of(3)]
    assert int(core.req_slot[2]) == core.engram_slots.dummy
    assert c.ranges == [(7, 9)] and not b.ranges
    step([b])  # fewer rows: the stale row past the requests is padded
    torch.cuda.synchronize()
    assert core.req_slot[:2].tolist() == [core.engram_slots.row_of(2), core.engram_slots.dummy]


@pytest.mark.parametrize("target", SKIPPING)
def test_a_released_request_rescheduled_in_the_same_rows_is_reseeded(target):
    """`release_request_state` frees the request's row: the same ids in the same order with no `on_step` in between (a
    recompute pause readmitted next) are placed again, the request on a fresh row with its look-back seeded, instead of
    keeping the freed row's stale ring."""
    mod = _mod(target)
    core = _core(mod)
    step = _stepper(mod, core)
    a = _Req(1, [(5 + k) % 64 for k in range(10)])
    step([a])
    torch.cuda.synchronize()
    a.ranges.clear()
    mod.ModelingV2Core.release_request_state(core, 1)
    step([a])
    torch.cuda.synchronize()
    assert a.ranges == [
        (len(a.tokens) - 3, len(a.tokens) - 1)
    ]  # seeded again: the look-back of a new request
    assert int(core.req_slot[0]) == core.engram_slots.row_of(1)


def test_tep8_seed_fills_match_base():
    """A one-request generation server's host token map (`_fill_seeds` writes steps of at most four values): every step
    of random admissions, releases, ring wraps and padding leaves `hist` and `req_slot` exactly as the device upload
    path does."""
    import random

    mod = _mod("tep8_moe_tp4_ep2")
    base, fast = _core(mod), _core(mod)
    fast._host_token_map = fast.engram_hash.token_map.cpu().numpy()
    fills = []

    def fill_seeds(*args):
        fills.append(args[0])
        mod.ModelingV2Core._fill_seeds(fast, *args)

    fast._fill_seeds = fill_seeds
    rng = random.Random(3)
    active, next_id = [], 1
    for _ in range(300):
        if len(active) < 5 and (not active or rng.random() < 0.3):
            # Histories of every length mod the ring: the seeds wrap around its end.
            active.append(_Req(next_id, [rng.randrange(64) for _ in range(rng.randrange(1, 40))]))
            next_id += 1
        elif active and rng.random() < 0.2:
            done = active.pop(rng.randrange(len(active)))
            for core in (base, fast):
                mod.ModelingV2Core.release_request_state(core, done.py_request_id)
        if len(active) > 1 and rng.random() < 0.2:
            rng.shuffle(active)
        for core in (base, fast):
            mod.ModelingV2Core.on_step(
                core,
                NS(context_requests=[], generation_requests=list(active)),
                NS(max_batch_size=8),
            )
        torch.cuda.synchronize()
        assert torch.equal(fast.hist, base.hist)
        assert torch.equal(fast.req_slot, base.req_slot)
    assert fills
