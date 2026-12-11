# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_KV_CONNECTOR_TOKEN_ARRAY (default off; exact): context prompts reach the connector scheduler as views of the
executor's int32 prompt array instead of Python lists.

1. PromptTokenView is the list it stands for: len, indexing (Python ints, negative), slices, iteration, equality both
   ways, pickling (as the list), bool;
2. the per-request report: with views on, every RequestData field equals the list path's for one-chunk and chunked
   prompts, with and without TOKEN_DELTA, and the prompt is never converted with get_tokens(0); a request whose array
   no longer holds every token, or that is not a context request, takes the list path (and the reported tokens turn
   back into a list); the mock FAIL (a view of the wrong range) differs;
3. the Mooncake scheduler's ``_absorb_new_tokens``: the same ``len(state.tokens)`` and the same hash chain as the list
   path for one-chunk, chunked and mixed reports; a shifted view (mock FAIL) gives a different chain;
4. wiring: off by default; on, the output manager uses views for a follower (no scheduler) and for a scheduler that
   declares ``accepts_prompt_token_views`` (the Mooncake store's does), not for one that does not.
"""

import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as kvc
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as msched
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState

pytestmark = pytest.mark.cpu_only

TPB = 32


def _prompt(n, seed=7):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 200000, size=n, dtype=np.int64).tolist()


# ---------------------------------------------------------------------------------------------------------------------
# 1. PromptTokenView
# ---------------------------------------------------------------------------------------------------------------------
def test_view_is_the_list_it_stands_for():
    tokens = _prompt(100)
    array = np.asarray(tokens, dtype=np.int32)
    view = kvc.PromptTokenView(array, 10, 60)
    ref = tokens[10:60]
    assert len(view) == 50 and list(view) == ref and view.tolist() == ref
    assert view[0] == ref[0] and type(view[0]) is int and view[-1] == ref[-1]
    assert view[3:7] == ref[3:7] and view[::5] == ref[::5]
    assert view == ref and ref == view and not (view != ref) and not (ref != view)
    assert view != ref[:-1] and ref[:-1] != view
    assert (
        pickle.loads(pickle.dumps(view)) == ref and type(pickle.loads(pickle.dumps(view))) is list
    )
    assert bool(view) and not bool(kvc.PromptTokenView(array, 5, 5))
    with pytest.raises(IndexError):
        view[50]
    with pytest.raises(ValueError):
        kvc.PromptTokenView(array, 60, 10)


# ---------------------------------------------------------------------------------------------------------------------
# 2. the per-request report
# ---------------------------------------------------------------------------------------------------------------------
class _Req:
    """A stand-in context request (the fields update_and_build_data reads)."""

    def __init__(self, tokens, chunk, array=True):
        self.request_id = 1
        self._tokens = list(tokens)
        self.state = LlmRequestState.CONTEXT_INIT
        self.context_current_position = 0
        self.context_chunk_size = chunk
        self.kv_cache_retention_config = None
        self.cache_salt = None
        self.get_tokens_calls = 0
        self.py_draft_tokens = None
        if array:
            self.py_prompt_tokens_i32 = np.asarray(tokens, dtype=np.int32)

    @property
    def context_remaining_length(self):
        return len(self._tokens) - self.context_current_position

    def get_tokens(self, beam):
        self.get_tokens_calls += 1
        return list(self._tokens)

    def get_num_tokens(self, beam):
        return len(self._tokens)


class _Mgr:
    """A non-V2 KV cache manager stand-in (the fields the report reads)."""

    def __init__(self, req):
        self.req = req

    def get_cache_indices(self, req):
        return list(range((req.context_current_position + req.context_chunk_size + TPB - 1) // TPB))

    def commit_and_get_block_hashes(self, req):
        return []


def _rows(views, tokens, chunk, delta=False, monkeypatch=None, array=True):
    if monkeypatch is not None:
        monkeypatch.setattr(kvc, "_TOKEN_DELTA", delta)
    req = _Req(tokens, chunk, array=array)
    out = kvc.KvCacheConnectorSchedulerOutputRequest()
    out.prompt_token_views = views
    mgr = _Mgr(req)
    rows = []
    while req.context_remaining_length > 0:
        d = out.update_and_build_data(req, mgr)
        rows.append(
            (
                d.request_id,
                list(d.new_tokens),
                list(d.new_block_ids),
                d.computed_position,
                d.num_scheduled_tokens,
                list(d.block_hashes),
                d.priorities,
                d.cache_salt,
            )
        )
        req.context_current_position += min(chunk, req.context_remaining_length)
    return rows, req, out


@pytest.mark.parametrize("delta", [False, True])
@pytest.mark.parametrize("n, chunk", [(1000, 4096), (5000, 2048), (64, 64)])
def test_views_report_the_same_data(monkeypatch, n, chunk, delta):
    tokens = _prompt(n)
    ref, ref_req, _ = _rows(False, tokens, chunk, delta, monkeypatch)
    got, req, out = _rows(True, tokens, chunk, delta, monkeypatch)
    assert got == ref
    assert (
        req.get_tokens_calls == 0 and ref_req.get_tokens_calls >= 1
    )  # the view path never builds the list
    assert isinstance(out.tokens, kvc.PromptTokenView) and out.tokens == tokens


def test_list_path_when_the_array_cannot_serve(monkeypatch):
    monkeypatch.setattr(kvc, "_TOKEN_DELTA", False)
    tokens = _prompt(300)
    ref, _, _ = _rows(False, tokens, 128, monkeypatch=monkeypatch)
    got, req, _ = _rows(
        True, tokens, 128, monkeypatch=monkeypatch, array=False
    )  # no array: list path
    assert got == ref and req.get_tokens_calls >= 1
    # The array first serves, then a token is appended (the array no longer holds every token): back to the list.
    req = _Req(tokens, 4096)
    out = kvc.KvCacheConnectorSchedulerOutputRequest()
    out.prompt_token_views = True
    first = out.update_and_build_data(req, _Mgr(req))
    assert isinstance(first.new_tokens, kvc.PromptTokenView) and first.new_tokens == tokens
    req.context_current_position = len(tokens)
    req._tokens.append(4242)
    req.state = LlmRequestState.GENERATION_IN_PROGRESS
    second = out.update_and_build_data(req, _Mgr(req))
    assert (
        second.new_tokens == [4242]
        and isinstance(out.tokens, list)
        and out.tokens == tokens + [4242]
    )


def test_mock_fail_a_view_of_the_wrong_tokens_is_caught(monkeypatch):
    """The comparison above must catch a view that does not hold the request's tokens (one token off)."""
    monkeypatch.setattr(kvc, "_TOKEN_DELTA", False)
    tokens = _prompt(500)
    ref, _, _ = _rows(False, tokens, 4096, monkeypatch=monkeypatch)
    real = kvc._prompt_token_view

    def wrong(req):
        view = real(req)
        if view is None:
            return None
        bad = view.array.copy()
        bad[7] += 1
        return kvc.PromptTokenView(bad, 0, view.end)

    monkeypatch.setattr(kvc, "_prompt_token_view", wrong)
    got, _, _ = _rows(True, tokens, 4096, monkeypatch=monkeypatch)
    assert got != ref


# ---------------------------------------------------------------------------------------------------------------------
# 3. the Mooncake scheduler's token absorption
# ---------------------------------------------------------------------------------------------------------------------
def _state():
    return SimpleNamespace(tokens=[], chain=BlockHashChain(TPB))


def _absorb_all(reports):
    state = _state()
    for new in reports:
        msched._absorb_new_tokens(state, new)
    return len(state.tokens), list(state.chain.hashes), list(state.tokens)


@pytest.mark.parametrize("cuts", [[1000], [64, 640, 1000], [33, 1000], [0, 1000]])
def test_absorb_views_gives_the_same_tokens_and_chain(cuts):
    tokens = _prompt(1000)
    array = np.asarray(tokens, dtype=np.int32)
    bounds = [0] + cuts
    as_lists = [tokens[a:b] for a, b in zip(bounds, bounds[1:])]
    as_views = [kvc.PromptTokenView(array, a, b) for a, b in zip(bounds, bounds[1:])]
    assert _absorb_all(as_views) == _absorb_all(as_lists)
    # mixed: a view, then generated tokens as a list
    assert _absorb_all([as_views[0], [5, 6, 7]]) == _absorb_all([as_lists[0], [5, 6, 7]])


def test_absorb_mock_fail_a_shifted_view_changes_the_chain():
    tokens = _prompt(640)
    array = np.asarray(tokens, dtype=np.int32)
    shifted = np.asarray([tokens[0]] + tokens[:-1], dtype=np.int32)
    good = _absorb_all([kvc.PromptTokenView(array, 0, 640)])
    bad = _absorb_all([kvc.PromptTokenView(shifted, 0, 640)])
    assert good[1] != bad[1]


# ---------------------------------------------------------------------------------------------------------------------
# 4. wiring
# ---------------------------------------------------------------------------------------------------------------------
def test_off_by_default_and_the_scheduler_gate(monkeypatch):
    assert msched.MooncakeStoreConnectorScheduler.accepts_prompt_token_views is True

    def build(scheduler, on):
        monkeypatch.setattr(kvc, "_TOKEN_ARRAY", on)
        monkeypatch.setattr(kvc, "mpi_rank", lambda: 1 if scheduler is None else 0)
        lines = []
        monkeypatch.setattr(kvc.logger, "info", lambda msg, *a, **k: lines.append(msg))
        worker = SimpleNamespace(
            capacity_only=False,
            rank_local_lookup=True,
            local_lookup_answer=True,
            probe_at_enqueue=False,
        )
        manager = kvc.KvCacheConnectorManager(worker, scheduler)
        return manager.scheduler_output_manager, lines

    om, lines = build(None, False)
    assert om.prompt_token_views is False and not any("TOKEN_ARRAY" in line for line in lines)
    om, lines = build(None, True)
    assert om.prompt_token_views is True and om.requests[5].prompt_token_views is True
    assert any(
        line.startswith("KV connector rank 1: TRTLLM_KV_CONNECTOR_TOKEN_ARRAY=1")
        and "views: on" in line
        for line in lines
    )
    om, _ = build(SimpleNamespace(), True)  # a scheduler that does not take views
    assert om.prompt_token_views is False and om.requests[5].prompt_token_views is False
