# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SpecSampler.update_requests stops real requests exactly as add_token + handle_stop_criteria."""

import contextlib
import random
import sys
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm import SamplingParams
from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmRequest,
    LlmRequestState,
    SamplingConfig,
    get_effective_draft_token_length,
)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.sampler.sampler_common import add_token
from tensorrt_llm._torch.pyexecutor.sampler.sampler_features import handle_stop_criteria
from tensorrt_llm._torch.speculative import spec_host
from tensorrt_llm._torch.speculative import spec_sampler_base as spec_sampler_mod
from tensorrt_llm._torch.speculative.spec_sampler_base import (
    SampleStateSpec,
    SampleStateTensorsSpec,
    SpecSampler,
)
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.logger import logger

pytestmark = pytest.mark.cpu_only

DRAFT_LEN = 3
MAX_SEQ_LEN = 64
# A small vocabulary, so end ids and stop words come up often.
VOCAB = 10
END_ID = 5
END_IDS = (END_ID, END_ID, None, -1)
STOP_WORDS = (
    None,
    [],
    [[7]],
    [[3, 4]],
    [[9], [2, 8, 2]],
    [[1, 2, 3, 4, 5, 6]],
)
NUM_REQUESTS = 32
NUM_STEPS = 10
# Requests 0 and 1 run through every step: no end id, no stop words, and at most
# NUM_STEPS * (DRAFT_LEN + 1) new tokens after a 1-token prompt stay below MAX_SEQ_LEN.
NUM_LONG_RUNNERS = 2


def _request(request_id, rng):
    if request_id < NUM_LONG_RUNNERS:
        prompt_len, max_new_tokens, end_id, stop_words = 1, 1000, None, None
    else:
        prompt_len = rng.choice((1, 8, 40, 60, 63, MAX_SEQ_LEN))
        max_new_tokens = rng.randint(1, 30)
        end_id = rng.choice(END_IDS)
        stop_words = rng.choice(STOP_WORDS)
    request = LlmRequest(
        request_id=request_id,
        seq_slot=NUM_REQUESTS - 1 - request_id,
        max_new_tokens=max_new_tokens,
        input_tokens=[rng.randrange(VOCAB) for _ in range(prompt_len)],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        is_streaming=False,
        end_id=end_id,
        stop_words_list=stop_words,
    )
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    return request


def _reference_update(requests, new_tokens, new_tokens_lens):
    """The accepted-token loop as add_token + handle_stop_criteria."""
    for request in requests:
        if request.state == LlmRequestState.GENERATION_COMPLETE:
            continue
        for step in range(new_tokens_lens[request.py_seq_slot]):
            new_token = add_token(request, new_tokens, beam_idx=0, step=step)
            if handle_stop_criteria(request, new_token, max_seq_len=MAX_SEQ_LEN, beam_idx=0):
                break


def _state(
    requests,
    new_tokens,
    new_tokens_lens,
    *,
    runtime_draft_len=DRAFT_LEN,
    verify_lens=None,
    draft_lens=...,
    log_probs=None,
    unscored_request_ids=None,
):
    host = SampleStateTensorsSpec(
        new_tokens=torch.tensor(new_tokens, dtype=torch.int32),
        new_tokens_lens=torch.tensor(new_tokens_lens, dtype=torch.int32),
        next_draft_tokens=torch.arange(len(new_tokens_lens) * DRAFT_LEN, dtype=torch.int32).view(
            -1, DRAFT_LEN
        ),
        verify_lens=verify_lens,
        log_probs=log_probs,
        unscored_request_ids=unscored_request_ids,
    )
    return SampleStateSpec(
        requests=requests,
        device=host,
        host=host,
        sampler_event=SimpleNamespace(synchronize=lambda: None),
        runtime_draft_len=runtime_draft_len,
        draft_lens=[DRAFT_LEN] * len(requests) if draft_lens is ... else draft_lens,
    )


@pytest.mark.parametrize("seed", [0])
@pytest.mark.parametrize("native", [False, True])
def test_update_requests_matches_handle_stop_criteria(monkeypatch, seed, native):
    for var in (spec_host.SPEC_HOST_ACCEL_ENV_VAR, spec_host.SPEC_HOST_FUSED_UPDATE_ENV_VAR):
        monkeypatch.delenv(var, raising=False)
    if native:
        assert spec_host.available(), "bindings.internal.spec_host must be built into bindings"
        monkeypatch.setenv(spec_host.SPEC_HOST_FUSED_UPDATE_ENV_VAR, "1")
    before_calls = spec_host.counters().get("fused_update_calls", 0)
    reasons = {}
    finish_by = LlmRequest.finish_by

    def recording_finish_by(request, reason, beam):
        reasons.setdefault(id(request), []).append((reason, beam))
        finish_by(request, reason, beam)

    monkeypatch.setattr(LlmRequest, "finish_by", recording_finish_by)
    sampler = SpecSampler.__new__(SpecSampler)
    sampler.max_seq_len = MAX_SEQ_LEN
    sampler.draft_len = DRAFT_LEN
    sampler.max_accepted_path_len = DRAFT_LEN + 1

    # Two copies of one workload: update_requests drives one, the reference the other.
    actual = [_request(i, random.Random(seed * 1000 + i)) for i in range(NUM_REQUESTS)]
    expected = [_request(i, random.Random(seed * 1000 + i)) for i in range(NUM_REQUESTS)]
    py_copy = [_request(i, random.Random(seed * 1000 + i)) for i in range(NUM_REQUESTS)]
    rng = random.Random(seed)
    # Requests that completed before this batch are skipped.
    for index in rng.sample(range(NUM_LONG_RUNNERS, NUM_REQUESTS), 3):
        actual[index].state = expected[index].state = py_copy[index].state = (
            LlmRequestState.GENERATION_COMPLETE
        )

    for step in range(NUM_STEPS):
        # new_tokens: [DRAFT_LEN + 1, slots, beam]
        new_tokens = [
            [[rng.randrange(VOCAB)] for _ in range(NUM_REQUESTS)] for _ in range(DRAFT_LEN + 1)
        ]
        new_tokens_lens = [rng.randint(1, DRAFT_LEN + 1) for _ in range(NUM_REQUESTS)]
        draft_lens = [rng.randint(0, DRAFT_LEN) for _ in range(NUM_REQUESTS)]
        sampler.update_requests(_state(actual, new_tokens, new_tokens_lens, draft_lens=draft_lens))
        _reference_update(expected, new_tokens, new_tokens_lens)
        if native:
            monkeypatch.setenv(spec_host.SPEC_HOST_FUSED_UPDATE_ENV_VAR, "0")
            sampler.update_requests(
                _state(py_copy, new_tokens, new_tokens_lens, draft_lens=draft_lens)
            )
            monkeypatch.setenv(spec_host.SPEC_HOST_FUSED_UPDATE_ENV_VAR, "1")
        for got, want, py_got in zip(actual, expected, py_copy):
            label = f"seed {seed} step {step} request {got.py_request_id}"
            assert got.get_tokens(0) == want.get_tokens(0), label
            assert got.state == want.state, label
            assert reasons.get(id(got)) == reasons.get(id(want)), label
            if native:
                got_v = {
                    name: value
                    for name, value in vars(got).items()
                    if name not in ("py_result", "py_arrival_seq")
                }
                py_v = {
                    name: value
                    for name, value in vars(py_got).items()
                    if name not in ("py_result", "py_arrival_seq")
                }
                assert got_v == py_v, label

    # The workload reaches every finish reason; the long runners are still running.
    finished = [reasons[id(r)][0][0] for r in expected if id(r) in reasons]
    assert {FinishReason.END_ID, FinishReason.LENGTH, FinishReason.STOP_WORDS} <= set(finished)
    for runner in actual[:NUM_LONG_RUNNERS]:
        assert runner.state == LlmRequestState.GENERATION_IN_PROGRESS
        assert len(runner.get_tokens(0)) >= 1 + NUM_STEPS
    if native:
        assert spec_host.counters()["fused_update_calls"] == before_calls + NUM_STEPS
    else:
        assert spec_host.counters().get("fused_update_calls", 0) == before_calls


_SITE_ENVS = (
    spec_host.SPEC_HOST_FUSED_UPDATE_ENV_VAR,
    spec_host.SPEC_HOST_SCAN_SAMPLE_ENV_VAR,
    spec_host.SPEC_HOST_ACCUMULATE_STATS_ENV_VAR,
)


def _clear_envs(mp: pytest.MonkeyPatch) -> None:
    for v in (spec_host.SPEC_HOST_ACCEL_ENV_VAR, *_SITE_ENVS):
        mp.delenv(v, raising=False)


def _spec_req(
    rid: int,
    *,
    slot: int | None = None,
    cls: type[LlmRequest] = LlmRequest,
    logprobs: bool = False,
) -> LlmRequest:
    sc = SamplingConfig(SamplingParams()._get_sampling_config())
    seq_slot = rid if slot is None else slot
    req = cls(
        request_id=rid,
        seq_slot=seq_slot,
        max_new_tokens=16,
        input_tokens=[1, 2],
        sampling_config=sc,
        is_streaming=False,
        end_id=END_ID,
        return_log_probs=logprobs,
        logprobs_simple_format=logprobs,
    )
    req.state = LlmRequestState.GENERATION_IN_PROGRESS
    return req


class _RecordingReq(LlmRequest):
    def __init__(self, *args: object, **kwargs: object) -> None:
        object.__setattr__(self, "_writes", [])
        super().__init__(*args, **kwargs)

    def __setattr__(self, k: str, v: object) -> None:
        self._writes.append(k)
        super().__setattr__(k, v)


def test_spec_host_switches_guards_and_plain_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default-OFF switches, env parsing, cache hits, bookkeeping parity, and fallbacks."""
    _clear_envs(monkeypatch)
    monkeypatch.setattr(logger, "_appeared_keys", set())
    fu, sc = spec_host.SPEC_HOST_FUSED_UPDATE_ENV_VAR, spec_host.SPEC_HOST_SCAN_SAMPLE_ENV_VAR
    assert spec_host.available() and not any(spec_host.enabled(v) for v in _SITE_ENVS)
    before, ex = dict(spec_host.counters()), PyExecutor.__new__(PyExecutor)
    ex.max_draft_len = DRAFT_LEN
    ex._accumulate_spec_dec_stats(SimpleNamespace(requests=[_spec_req(0)]))
    assert spec_host.counters() == before
    monkeypatch.setenv(spec_host.SPEC_HOST_ACCEL_ENV_VAR, "1")
    assert all(spec_host.enabled(v) for v in _SITE_ENVS)
    # Empty per-site value inherits master; explicit falsy disables; invalid warns once & inherits.
    monkeypatch.setenv(fu, "  ")
    assert spec_host.enabled(fu)
    monkeypatch.setenv(fu, "false")
    assert not spec_host.enabled(fu) and spec_host.enabled(sc)
    monkeypatch.setenv(fu, "enable")
    assert spec_host.enabled(fu)
    assert ("spec_host", "bad_env", fu, "enable") in logger._appeared_keys
    _clear_envs(monkeypatch)
    monkeypatch.setenv(fu, "1")
    assert spec_host.enabled(fu) and not spec_host.enabled(sc)
    assert spec_host.type_check(LlmRequest) == (True, "")
    hits0 = spec_host.counters()["plain_cache_hits"]
    assert spec_host.type_check(LlmRequest) == (True, "")
    assert spec_host.counters()["plain_cache_hits"] >= hits0 + 1

    sampler = SpecSampler.__new__(SpecSampler)
    sampler.max_seq_len, sampler.draft_len, sampler.max_accepted_path_len = (
        MAX_SEQ_LEN,
        DRAFT_LEN,
        DRAFT_LEN + 1,
    )
    req_a = _spec_req(0)
    req_a.py_end_id = type("AliasEndId", (int,), {"__eq__": lambda _s, o: o == 7})(5)
    calls_a = spec_host.counters()["fused_update_calls"]
    sampler.update_requests(_state([req_a], [[[3]], [[7]], [[5]], [[9]]], [4]))
    assert spec_host.counters()["fused_update_calls"] == calls_a + 1
    assert req_a.get_tokens(0) == [1, 2, 3, 7]
    assert req_a.state == LlmRequestState.GENERATION_COMPLETE
    bk = (
        "py_num_accepted_draft_tokens py_num_draft_tokens_verified"
        " py_rewind_len py_draft_tokens py_decoding_iter"
    ).split()
    nt2 = [[[2], [3]], [[4], [6]], [[7], [8]], [[9], [1]]]

    def _snap(rs: list[LlmRequest]) -> list[tuple[list[int], list[object]]]:
        return [(r.get_tokens(0), [getattr(r, f) for f in bk]) for r in rs]

    for rlen, lens, dl in ((0, [2, 1], [3, 3]), (2, [0, 3], None), (3, [2, 1], [1, 3])):
        py_r, cpp_r = (
            [_spec_req(0, slot=1), _spec_req(1, slot=0)],
            [
                _spec_req(0, slot=1),
                _spec_req(1, slot=0),
            ],
        )
        for val, rs in (("0", py_r), ("1", cpp_r)):
            monkeypatch.setenv(fu, val)
            c_before = spec_host.counters()["fused_update_calls"]
            sampler.update_requests(_state(rs, nt2, lens, runtime_draft_len=rlen, draft_lens=dl))
            assert spec_host.counters()["fused_update_calls"] == c_before + (1 if val == "1" else 0)
        assert _snap(cpp_r) == _snap(py_r)
        if rlen == 3:
            assert [r.py_num_draft_tokens_verified for r in cpp_r] == [1, 3]
    for mode, expected_reason in (
        ("new_tokens", "non-int32"),
        ("new_tokens_lens", "non-int32"),
        ("next_draft_tokens", "non-int32"),
        ("noncontig", "non-contiguous"),
    ):
        py_r, cpp_r = (
            [_spec_req(0, slot=1), _spec_req(1, slot=0)],
            [
                _spec_req(0, slot=1),
                _spec_req(1, slot=0),
            ],
        )
        st_py, st_cpp = _state(py_r, nt2, [2, 1]), _state(cpp_r, nt2, [2, 1])
        for st in (st_py, st_cpp):
            h = st.host
            if mode == "noncontig":
                h.new_tokens = torch.cat([h.new_tokens] * 2, dim=1)[:, ::2, :]
                assert not h.new_tokens.is_contiguous()
            else:
                setattr(h, mode, getattr(h, mode).long())
        monkeypatch.setattr(logger, "_appeared_keys", set())
        monkeypatch.setenv(fu, "0")
        sampler.update_requests(st_py)
        calls_u = spec_host.counters()["fused_update_calls"]
        monkeypatch.setenv(fu, "1")
        sampler.update_requests(st_cpp)
        assert spec_host.counters()["fused_update_calls"] == calls_u and _snap(cpp_r) == _snap(py_r)
        assert any(
            isinstance(k, tuple) and len(k) == 4 and expected_reason in str(k[3])
            for k in logger._appeared_keys
        )
    nt_u = torch.ones((4, 2, 1), dtype=torch.int32)
    l_u = torch.tensor([1, 2], dtype=torch.int32)
    dr_empty = torch.empty((2, 0), dtype=torch.int32)
    mod_fu = spec_host.get(fu)
    p2 = (LlmRequestState.GENERATION_COMPLETE, FinishReason.END_ID, FinishReason.LENGTH, None)
    assert mod_fu.fused_update(
        [_spec_req(1)], nt_u, l_u, dr_empty, 0, [3], MAX_SEQ_LEN, 4, *p2, 0
    ) == (True, "")
    with pytest.raises(ValueError, match="beam_idx == 0"):
        mod_fu.fused_update([_spec_req(1)], nt_u, l_u, dr_empty, 0, [3], MAX_SEQ_LEN, 4, *p2, 1)
    with pytest.raises(TypeError):
        mod_fu.fused_update([_spec_req(1)], nt_u.long(), l_u, dr_empty, 0, [3], MAX_SEQ_LEN, 4, *p2)
    with pytest.raises(ValueError, match="negative new_tokens_lens"):
        sampler.update_requests(_state([_spec_req(0)], [[[1]], [[2]], [[3]], [[4]]], [-1]))
    with pytest.raises(AssertionError, match="accepted 5 tokens"):
        sampler.update_requests(_state([_spec_req(0)], [[[1]], [[2]], [[3]], [[4]]], [5]))
    monkeypatch.setattr(logger, "_appeared_keys", set())
    calls0, rr = spec_host.counters()["fused_update_calls"], _spec_req(0)
    vl = torch.tensor([2], dtype=torch.int32)
    sampler.update_requests(_state([rr], [[[2]], [[3]], [[4]], [[6]]], [2], verify_lens=vl))
    assert (
        spec_host.counters()["fused_update_calls"] == calls0
        and rr.py_num_draft_tokens_verified == 1
        and ("spec_host", "declined", "fused_update", "ragged verify_lens") in logger._appeared_keys
    )
    lp_ask, lp_peer = _spec_req(10, slot=1, logprobs=True), _spec_req(11, slot=0)
    lp_scores = torch.tensor(
        [[-0.1, -0.2, -0.3, -0.4], [-0.5, -0.6, -0.7, -0.8]], dtype=torch.float32
    )
    nt_lp = [[[3], [4]], [[6], [END_ID]], [[8], [6]], [[0], [9]]]
    sampler.update_requests(_state([lp_ask, lp_peer], nt_lp, [3, 4], log_probs=lp_scores))
    assert spec_host.counters()["fused_update_calls"] == calls0
    assert ("spec_host", "declined", "fused_update", "target logprobs") in logger._appeared_keys
    assert lp_ask.get_tokens(0) == [1, 2, 4, END_ID]
    assert lp_ask.state == LlmRequestState.GENERATION_COMPLETE
    assert lp_ask.py_result.log_probs == [lp_scores[0, :2].tolist()]
    assert lp_peer.get_tokens(0) == [1, 2, 3, 6, 8]
    assert lp_peer.state == LlmRequestState.GENERATION_IN_PROGRESS
    assert lp_peer.py_result.log_probs is None
    us_ask, us_peer = _spec_req(12, slot=0, logprobs=True), _spec_req(13, slot=1)
    nt_us = [[[4], [3]], [[END_ID], [6]], [[6], [8]], [[0], [0]]]
    sampler.update_requests(_state([us_peer, us_ask], nt_us, [3, 2], unscored_request_ids=[12]))
    assert spec_host.counters()["fused_update_calls"] == calls0
    assert (
        "spec_host",
        "declined",
        "fused_update",
        "unscored target logprobs",
    ) in logger._appeared_keys
    assert us_ask.state == LlmRequestState.GENERATION_COMPLETE
    assert us_ask.is_finished_due_to_cancellation
    assert us_ask.get_tokens(0) == [1, 2] and us_ask.py_result.log_probs is None
    assert us_peer.state == LlmRequestState.GENERATION_IN_PROGRESS
    assert us_peer.get_tokens(0) == [1, 2, 3, 6]
    emp_req = _spec_req(14, slot=0)
    sampler.update_requests(
        _state([emp_req], [[[3]], [[4]], [[6]], [[8]]], [2], unscored_request_ids=[])
    )
    assert spec_host.counters()["fused_update_calls"] == calls0 + 1
    assert emp_req.get_tokens(0) == [1, 2, 3, 4]
    dyn_req = type("DynReq", (LlmRequest,), {})
    assert _spec_req(0, cls=dyn_req).py_seq_slot == 0
    assert spec_host.type_check(dyn_req) == (True, "")
    dyn_hits0 = spec_host.counters()["plain_cache_hits"]
    assert spec_host.type_check(dyn_req) == (True, "")
    assert spec_host.counters()["plain_cache_hits"] >= dyn_hits0 + 1
    dyn_req.py_rewind_len = property(lambda _s: 0)
    for cls, sub in (
        (_RecordingReq, "__setattr__"),
        (type("GetAttrReq", (LlmRequest,), {"__getattr__": lambda _s, k: 1 / 0}), "__getattr__"),
        (type("SlottedOnly", (), {"__slots__": ("py_seq_slot",)}), "__dict__"),
        (type("SlottedField", (LlmRequest,), {"__slots__": ("py_seq_slot",)}), "MRO"),
        (type("PropField", (LlmRequest,), {"py_rewind_len": property(lambda _s: 0)}), "MRO"),
        (dyn_req, "MRO"),
    ):
        plain, reason = spec_host.type_check(cls)
        assert not plain and sub in reason
    req_plain, req_sa = _spec_req(0, slot=0), _spec_req(1, slot=1, cls=_RecordingReq)
    declines0 = spec_host.counters()["fused_update_declines"]
    req_sa._writes.clear()
    mixed_nt = [[[3], [8]], [[END_ID], [9]], [[4], [1]], [[6], [2]]]
    sampler.update_requests(_state([req_plain, req_sa], mixed_nt, [1, 2]))
    assert spec_host.counters()["fused_update_declines"] == declines0 + 1
    assert req_plain.get_tokens(0) == [1, 2, 3] and req_plain.py_decoding_iter == 1
    assert req_sa.get_tokens(0) == [1, 2, 8, 9] and req_sa.py_decoding_iter == 1
    assert {"py_draft_tokens", "py_decoding_iter"} <= set(req_sa._writes)

    bi = sys.modules["tensorrt_llm.bindings.internal"]
    key = "tensorrt_llm.bindings.internal.spec_host"
    for fake, expect_reason in (
        (None, "import failed"),
        (SimpleNamespace(ABI_VERSION=spec_host.ABI_VERSION + 1, ABI_TAG=spec_host.ABI_TAG), "ABI"),
        (SimpleNamespace(ABI_VERSION=spec_host.ABI_VERSION, ABI_TAG="wrong-tag"), "ABI"),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(logger, "_appeared_keys", set())
            mp.setattr(spec_host, "_module", None)
            mp.setattr(spec_host, "_available", None)
            mp.setenv(spec_host.SPEC_HOST_ACCUMULATE_STATS_ENV_VAR, "1")
            if fake is None:
                mp.delattr(bi, "spec_host", raising=False)
                mp.delitem(sys.modules, key, raising=False)
            else:
                mp.setattr(bi, "spec_host", fake)
                mp.setitem(sys.modules, key, fake)
            assert spec_host.get(fu) is None and spec_host.counters() == {}
            assert not spec_host.type_check(LlmRequest)[0]
            assert any(
                isinstance(k, tuple)
                and k[:2] == ("spec_host", "unavailable")
                and expect_reason in str(k[2])
                for k in logger._appeared_keys
            )
            r_fb = _spec_req(0)
            sampler.update_requests(_state([r_fb], [[[3]], [[END_ID]], [[4]], [[6]]], [2]))
            assert r_fb.get_tokens(0) == [1, 2, 3, END_ID] and r_fb.py_decoding_iter == 1
            r_fb.py_num_draft_tokens_verified, r_fb.py_num_accepted_draft_tokens = 2, 1
            r_fb.py_per_pos_drafted, r_fb.py_per_pos_accepted = [0, 0], [0, 0]
            ex._accumulate_spec_dec_stats(SimpleNamespace(requests=[r_fb]))
            assert r_fb.py_num_draft_tokens_verified == 0
            assert r_fb.py_total_draft_tokens == 2 and r_fb.py_total_accepted_draft_tokens == 1
            assert r_fb.py_per_pos_drafted == [1, 1] and r_fb.py_per_pos_accepted == [1, 0]


def test_spec_host_scan_accumulate_and_store_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify scan_sample2, production Store sample_async+update_requests, and spec-stats parity."""
    _clear_envs(monkeypatch)
    monkeypatch.setenv(spec_host.SPEC_HOST_ACCEL_ENV_VAR, "1")
    mod = spec_host.get(spec_host.SPEC_HOST_SCAN_SAMPLE_ENV_VAR)
    assert mod is not None
    reqs = [_spec_req(i, slot=4 - i) for i in range(4)] + [_spec_req(4, slot=0, cls=_RecordingReq)]
    reqs[0].py_draft_tokens, reqs[0].py_draft_tokens_effective_len = [1, 2, 3], 2
    reqs[1].py_draft_tokens, reqs[1].py_draft_tokens_effective_len = [4, 5], None
    reqs[2].py_draft_tokens, reqs[2].py_draft_tokens_effective_len = [], 3
    reqs[2].py_verify_len, reqs[3].py_draft_tokens = 3, None
    reqs[4].py_draft_tokens, reqs[4].py_draft_tokens_effective_len = [9, 8, 7], 1
    gen0 = spec_host.counters()["scan2_generic_types"]
    lens, slots, any_v = mod.scan_sample2(reqs, check_verify_len=True)
    want = [get_effective_draft_token_length(r) for r in reqs]
    assert lens == want == [2, 2, 0, 0, 1] and slots == [r.py_seq_slot for r in reqs]
    assert any_v and not mod.scan_sample2(reqs, check_verify_len=False)[2]
    assert spec_host.counters()["scan2_generic_types"] >= gen0 + 1
    sched = SimpleNamespace(
        context_requests_chunking=[],
        context_requests_last_chunk=[],
        generation_requests=[SimpleNamespace()],
    )
    scan_bad0 = spec_host.counters()["scan2_calls"]
    with pytest.raises(ValueError, match="verification-window markers must be boolean"):
        SpecSampler.__new__(SpecSampler).sample_async(
            sched, {"native_uniform_verify": torch.tensor([1, 2])}, []
        )
    assert spec_host.counters()["scan2_calls"] == scan_bad0
    sched_ragged = SimpleNamespace(
        context_requests_chunking=[], context_requests_last_chunk=[], generation_requests=[reqs[2]]
    )
    scan_rag0 = spec_host.counters()["scan2_calls"]
    with pytest.raises(ValueError, match="ragged producers must publish"):
        SpecSampler.__new__(SpecSampler).sample_async(sched_ragged, {}, [])
    assert spec_host.counters()["scan2_calls"] == scan_rag0 + 1

    # Exercise production SpecSampler.Store.allocate layout through sample_async + update_requests.
    orig_to = torch.Tensor.to
    scattered_slots: list[list[int]] = []

    def _to_cpu(tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        if kwargs.get("device") == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        return orig_to(tensor, *args, **kwargs)

    def _scatter(
        sl: torch.Tensor,
        new: torch.Tensor,
        next_new: torch.Tensor,
        n_lens: torch.Tensor,
        drafts: torch.Tensor,
        s_new: torch.Tensor,
        s_next: torch.Tensor,
        s_lens: torch.Tensor,
        s_drafts: torch.Tensor,
    ) -> None:
        scattered_slots.append(sl.tolist())
        s_new.T.index_copy_(0, sl, new)
        s_next.T.index_copy_(0, sl, next_new)
        s_lens.index_copy_(0, sl, n_lens)
        s_drafts.index_copy_(0, sl, drafts)

    monkeypatch.setattr(torch.Tensor, "to", _to_cpu)
    monkeypatch.setattr(spec_sampler_mod, "spec_store_scatter", _scatter)

    def _run_store_step(native: bool) -> tuple[list[int], list[int], list[tuple[list[int], dict]]]:
        monkeypatch.setenv(spec_host.SPEC_HOST_ACCEL_ENV_VAR, "1" if native else "0")
        s = SpecSampler.__new__(SpecSampler)
        s.draft_len, s.max_accepted_path_len, s.max_seq_len = 3, 4, MAX_SEQ_LEN
        s.store = SpecSampler.Store.allocate(
            num_slots=5, accepted_len=4, draft_len=3, beam_width=1, device="cpu"
        )
        s.store.host_read.zero_()
        s.store.next_new_tokens.zero_()
        s._last_slot_index = s._store_snapshot_done = s._async_worker = None
        s._store_scatter = s._slot_table_buffer = s._store_copies_done = None
        s._copy_to_host = lambda t: t.clone()

        @contextlib.contextmanager
        def _copier():
            yield SimpleNamespace(stage_copy_to_host=lambda t: t.clone(), event=None)

        s._make_side_stream_copier = _copier
        s._record_sampler_event = lambda side_stream_event=None: SimpleNamespace(
            synchronize=lambda: None
        )
        s._async_worker_active = lambda: True
        ctx_r = _spec_req(10, slot=3)
        ctx_r.state = LlmRequestState.CONTEXT_INIT
        ctx_r.py_draft_tokens = []
        gen1, gen2 = _spec_req(11, slot=1), _spec_req(12, slot=0)
        gen1.py_draft_tokens, gen1.py_draft_tokens_effective_len = [8, 9, 10], 2
        gen2.py_draft_tokens, gen2.py_draft_tokens_effective_len = [7, 6, 5], 1
        step_sched = SimpleNamespace(
            context_requests_chunking=[object()],
            context_requests_last_chunk=[ctx_r],
            generation_requests=[gen1, gen2],
        )
        outputs = {
            "new_tokens": torch.arange(20, dtype=torch.int32).reshape(5, 4),
            "new_tokens_lens": torch.tensor([1, 1, 2, 3, 1], dtype=torch.int32),
            "next_draft_tokens": torch.arange(15, dtype=torch.int32).reshape(5, 3),
            "next_new_tokens": torch.arange(20, dtype=torch.int32).reshape(5, 4),
            "native_uniform_verify": True,
        }
        scattered_slots.clear()
        st = s.sample_async(step_sched, outputs, [])
        s.update_requests(st)
        return (
            list(st.draft_lens),
            scattered_slots[-1],
            [
                (
                    r.get_tokens(0),
                    {
                        name: value
                        for name, value in vars(r).items()
                        if name not in ("py_result", "py_arrival_seq")
                    },
                )
                for r in (ctx_r, gen1, gen2)
            ],
        )

    c_pre = spec_host.counters()
    off_res = _run_store_step(False)
    c0 = spec_host.counters()
    assert c0["scan2_calls"] == c_pre["scan2_calls"]
    assert c0["fused_update_calls"] == c_pre["fused_update_calls"]
    on_res = _run_store_step(True)
    c1 = spec_host.counters()
    assert on_res == off_res and on_res[0] == [0, 2, 1] and on_res[1] == [3, 1, 0]
    assert [toks for toks, _ in on_res[2]] == [[1, 2, 4], [1, 2, 8, 9], [1, 2, 12, 13, 14]]
    assert c1["scan2_calls"] == c0["scan2_calls"] + 1
    assert c1["fused_update_calls"] == c0["fused_update_calls"] + 1

    def _acc_batch() -> list[LlmRequest]:
        b = [_spec_req(0), _spec_req(1), _spec_req(2, cls=_RecordingReq)]
        b[0].py_num_draft_tokens_verified, b[0].py_num_accepted_draft_tokens = 4, 2
        b[0].py_total_draft_tokens, b[0].py_per_pos_drafted = 1 << 62, [1]
        b[0].py_per_pos_accepted, b[1].py_num_draft_tokens_verified = [], 0
        b[2].py_num_draft_tokens_verified, b[2].py_num_accepted_draft_tokens = 2, 1
        return b

    ex, py_b, cpp_b = PyExecutor.__new__(PyExecutor), _acc_batch(), _acc_batch()
    ex.max_draft_len = 3
    acc_pre = spec_host.counters()["accumulate_calls"]
    monkeypatch.setenv(spec_host.SPEC_HOST_ACCUMULATE_STATS_ENV_VAR, "0")
    ex._accumulate_spec_dec_stats(SimpleNamespace(requests=py_b))
    acc0 = spec_host.counters()["accumulate_calls"]
    assert acc0 == acc_pre
    cpp_b[2]._writes.clear()
    monkeypatch.setenv(spec_host.SPEC_HOST_ACCUMULATE_STATS_ENV_VAR, "1")
    ex._accumulate_spec_dec_stats(SimpleNamespace(requests=cpp_b))
    af = (
        "py_num_draft_tokens_verified py_total_draft_tokens"
        " py_total_accepted_draft_tokens py_per_pos_drafted py_per_pos_accepted"
    ).split()
    assert spec_host.counters()["accumulate_calls"] == acc0 + 1
    want_acc = [[getattr(r, f) for f in af] for r in py_b]
    assert [[getattr(r, f) for f in af] for r in cpp_b] == want_acc
    assert "py_total_draft_tokens" in cpp_b[2]._writes
    # Re-running accumulation without a new sampler step must be a no-op despite nonzero accepted counts.
    ex._accumulate_spec_dec_stats(SimpleNamespace(requests=cpp_b))
    assert spec_host.counters()["accumulate_calls"] == acc0 + 2
    assert [[getattr(r, f) for f in af] for r in cpp_b] == want_acc
    mut_int = type("MutInt", (int,), {"__iadd__": lambda s, o: (target.pop(), int(s) + o)[1]})
    r_mut = _spec_req(0)
    for ml, ppd in (([r_mut, _spec_req(1)], [mut_int(1), 2]), ([r_mut], [mut_int(1), 2])):
        target = ml if len(ml) > 1 else ppd
        r_mut.py_num_draft_tokens_verified, r_mut.py_per_pos_drafted = 2, ppd
        with pytest.raises(RuntimeError, match="mutated"):
            mod.fast_accumulate_spec_stats(ml, 3)
