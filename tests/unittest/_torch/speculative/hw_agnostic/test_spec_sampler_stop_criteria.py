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
    get_draft_token_length,
)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.sampler.sampler_common import add_token
from tensorrt_llm._torch.pyexecutor.sampler.sampler_features import handle_stop_criteria
from tensorrt_llm._torch.speculative import spec_host
from tensorrt_llm._torch.speculative.spec_sampler_base import (
    SampleStateSpec,
    SampleStateTensorsSpec,
    SpecSampler,
)
from tensorrt_llm.bindings.executor import FinishReason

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
        seq_slot=request_id,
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
):
    host = SampleStateTensorsSpec(
        new_tokens=torch.tensor(new_tokens, dtype=torch.int32),
        new_tokens_lens=torch.tensor(new_tokens_lens, dtype=torch.int32),
        next_draft_tokens=torch.arange(len(new_tokens_lens) * DRAFT_LEN, dtype=torch.int32).view(
            -1, DRAFT_LEN
        ),
        verify_lens=verify_lens,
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
    before_calls = spec_host.counters().get("native_calls", 0)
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
    rng = random.Random(seed)
    # Requests that completed before this batch are skipped.
    for index in rng.sample(range(NUM_LONG_RUNNERS, NUM_REQUESTS), 3):
        actual[index].state = expected[index].state = LlmRequestState.GENERATION_COMPLETE

    for step in range(NUM_STEPS):
        # new_tokens: [DRAFT_LEN + 1, slots, beam]
        new_tokens = [
            [[rng.randrange(VOCAB)] for _ in range(NUM_REQUESTS)] for _ in range(DRAFT_LEN + 1)
        ]
        new_tokens_lens = [rng.randint(1, DRAFT_LEN + 1) for _ in range(NUM_REQUESTS)]
        sampler.update_requests(_state(actual, new_tokens, new_tokens_lens))
        _reference_update(expected, new_tokens, new_tokens_lens)
        for got, want in zip(actual, expected):
            label = f"seed {seed} step {step} request {got.py_request_id}"
            assert got.get_tokens(0) == want.get_tokens(0), label
            assert got.state == want.state, label
            assert reasons.get(id(got)) == reasons.get(id(want)), label

    # The workload reaches every finish reason; the long runners are still running.
    finished = [reasons[id(r)][0][0] for r in expected if id(r) in reasons]
    assert {FinishReason.END_ID, FinishReason.LENGTH, FinishReason.STOP_WORDS} <= set(finished)
    for runner in actual[:NUM_LONG_RUNNERS]:
        assert runner.state == LlmRequestState.GENERATION_IN_PROGRESS
        assert len(runner.get_tokens(0)) >= 1 + NUM_STEPS
    if native:
        assert spec_host.counters()["native_calls"] == before_calls + NUM_STEPS
    else:
        assert spec_host.counters().get("native_calls", 0) == before_calls


_SITE_ENVS = (
    spec_host.SPEC_HOST_FUSED_UPDATE_ENV_VAR,
    spec_host.SPEC_HOST_SCAN_SAMPLE_ENV_VAR,
    spec_host.SPEC_HOST_ACCUMULATE_STATS_ENV_VAR,
    spec_host.SPEC_HOST_FILTER_RESPONSES_ENV_VAR,
)


def _clear_envs(mp) -> None:
    for v in (spec_host.SPEC_HOST_ACCEL_ENV_VAR, *_SITE_ENVS):
        mp.delenv(v, raising=False)


def _spec_req(rid: int, *, streaming: bool = False, cls: type[LlmRequest] = LlmRequest):
    sc = SamplingConfig(SamplingParams()._get_sampling_config())
    kw = dict(request_id=rid, seq_slot=rid, max_new_tokens=16, input_tokens=[1, 2], end_id=END_ID)
    req = cls(sampling_config=sc, is_streaming=streaming, **kw)
    req.state = LlmRequestState.GENERATION_IN_PROGRESS
    return req


class _RecordingReq(LlmRequest):
    _writes: list[str] = []

    def __setattr__(self, k, v):
        self._writes.append(k)
        super().__setattr__(k, v)


def test_spec_host_switches_guards_and_plain_fallback(monkeypatch):
    """Default-OFF switches, bookkeeping parity, guards, and non-plain declines."""
    _clear_envs(monkeypatch)
    fu, sc = spec_host.SPEC_HOST_FUSED_UPDATE_ENV_VAR, spec_host.SPEC_HOST_SCAN_SAMPLE_ENV_VAR
    assert spec_host.available() and not any(spec_host.enabled(v) for v in _SITE_ENVS)
    before, ex = dict(spec_host.counters()), PyExecutor.__new__(PyExecutor)
    ex.max_draft_len = DRAFT_LEN
    ex._accumulate_spec_dec_stats(SimpleNamespace(requests=[_spec_req(0)]))
    assert spec_host.counters() == before
    monkeypatch.setenv(spec_host.SPEC_HOST_ACCEL_ENV_VAR, "1")
    assert all(spec_host.enabled(v) for v in _SITE_ENVS)
    monkeypatch.setenv(fu, "0")
    assert not spec_host.enabled(fu) and spec_host.enabled(sc)
    _clear_envs(monkeypatch)
    monkeypatch.setenv(fu, "1")
    assert spec_host.enabled(fu) and not spec_host.enabled(sc)
    assert spec_host.type_check(LlmRequest) == (True, "")
    sampler = SpecSampler.__new__(SpecSampler)
    sampler.max_seq_len, sampler.draft_len, sampler.max_accepted_path_len = (
        MAX_SEQ_LEN,
        DRAFT_LEN,
        DRAFT_LEN + 1,
    )
    req_a = _spec_req(0)
    req_a.py_end_id = type("AliasEndId", (int,), {"__eq__": lambda _s, o: o == 7})(5)
    sampler.update_requests(_state([req_a], [[[3]], [[7]], [[5]], [[9]]], [4]))
    assert req_a.get_tokens(0) == [1, 2, 3, 7]
    assert req_a.state == LlmRequestState.GENERATION_COMPLETE
    bk = (
        "py_num_accepted_draft_tokens py_num_draft_tokens_verified"
        " py_rewind_len py_draft_tokens py_decoding_iter"
    ).split()
    nt2 = [[[2], [3]], [[4], [6]], [[7], [8]], [[9], [1]]]

    def _snap(rs):
        return [(r.get_tokens(0), [getattr(r, f) for f in bk]) for r in rs]

    for rlen, lens, dl in ((0, [2, 1], [3, 3]), (2, [0, 3], None)):
        py_r, cpp_r = [_spec_req(0), _spec_req(1)], [_spec_req(0), _spec_req(1)]
        for val, rs in (("0", py_r), ("1", cpp_r)):
            monkeypatch.setenv(fu, val)
            sampler.update_requests(_state(rs, nt2, lens, runtime_draft_len=rlen, draft_lens=dl))
        assert _snap(cpp_r) == _snap(py_r)
    for mode in ("int64", "noncontig"):
        py_r, cpp_r = [_spec_req(0), _spec_req(1)], [_spec_req(0), _spec_req(1)]
        st_py, st_cpp = _state(py_r, nt2, [2, 1]), _state(cpp_r, nt2, [2, 1])
        for st in (st_py, st_cpp):
            h = st.host
            if mode == "int64":
                h.new_tokens, h.new_tokens_lens = h.new_tokens.long(), h.new_tokens_lens.long()
                h.next_draft_tokens = h.next_draft_tokens.long()
            else:
                h.new_tokens = torch.cat([h.new_tokens] * 2, dim=1)[:, ::2, :]
                assert not h.new_tokens.is_contiguous()
        monkeypatch.setenv(fu, "0")
        sampler.update_requests(st_py)
        calls_u = spec_host.counters()["native_calls"]
        monkeypatch.setenv(fu, "1")
        sampler.update_requests(st_cpp)
        assert spec_host.counters()["native_calls"] == calls_u and _snap(cpp_r) == _snap(py_r)
    nt_u, l_u = torch.ones((4, 2, 1), dtype=torch.int32), torch.tensor([1, 2], dtype=torch.int32)
    p1 = ([_spec_req(1)], nt_u.data_ptr(), l_u.data_ptr(), 0, 2, 4, 3, 0, [3], MAX_SEQ_LEN, 4)
    p2 = (LlmRequestState.GENERATION_COMPLETE, FinishReason.END_ID, FinishReason.LENGTH, None, 0)
    assert spec_host.get(fu).fused_update(*p1, *p2) == (True, "")
    with pytest.raises(ValueError, match="negative new_tokens_lens"):
        sampler.update_requests(_state([_spec_req(0)], [[[1]], [[2]], [[3]], [[4]]], [-1]))
    with pytest.raises(AssertionError, match="accepted 5 tokens"):
        sampler.update_requests(_state([_spec_req(0)], [[[1]], [[2]], [[3]], [[4]]], [5]))
    calls0, rr = spec_host.counters()["native_calls"], _spec_req(0)
    vl = torch.tensor([2], dtype=torch.int32)
    sampler.update_requests(_state([rr], [[[2]], [[3]], [[4]], [[6]]], [2], verify_lens=vl))
    assert spec_host.counters()["native_calls"] == calls0 and rr.py_num_draft_tokens_verified == 1
    dyn_req = type("DynReq", (LlmRequest,), {})
    assert spec_host.type_check(dyn_req) == (True, "")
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
    req_sa, declines0 = _spec_req(0, cls=_RecordingReq), spec_host.counters()["declines"]
    _RecordingReq._writes.clear()
    sampler.update_requests(_state([req_sa], [[[3]], [[END_ID]], [[4]], [[6]]], [2]))
    assert spec_host.counters()["declines"] == declines0 + 1
    assert req_sa.get_tokens(0) == [1, 2, 3, END_ID]
    assert {"py_draft_tokens", "py_decoding_iter"} <= set(_RecordingReq._writes)
    bi, key = (
        sys.modules["tensorrt_llm.bindings.internal"],
        "tensorrt_llm.bindings.internal.spec_host",
    )
    for fake in (
        None,
        SimpleNamespace(ABI_VERSION=spec_host.ABI_VERSION + 1, ABI_TAG=spec_host.ABI_TAG),
        SimpleNamespace(ABI_VERSION=spec_host.ABI_VERSION, ABI_TAG="wrong-tag"),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(spec_host, "_module", None)
            mp.setattr(spec_host, "_available", None)
            mp.setitem(sys.modules, key, fake)
            mp.delattr(bi, "spec_host", raising=False) if fake is None else mp.setattr(
                bi, "spec_host", fake
            )
            assert spec_host.get(fu) is None and spec_host.counters() == {}
            assert not spec_host.type_check(LlmRequest)[0]
            r_fb = _spec_req(0)
            sampler.update_requests(_state([r_fb], [[[3]], [[END_ID]], [[4]], [[6]]], [2]))
            assert r_fb.get_tokens(0) == [1, 2, 3, END_ID] and r_fb.py_decoding_iter == 1


def test_spec_host_scan_accumulate_and_filter_parity(monkeypatch):
    """Verify scan_sample2, fast_accumulate_spec_stats, and fast_filter_in_prog_responses."""
    _clear_envs(monkeypatch)
    monkeypatch.setenv(spec_host.SPEC_HOST_ACCEL_ENV_VAR, "1")
    mod = spec_host.get(spec_host.SPEC_HOST_SCAN_SAMPLE_ENV_VAR)
    assert mod is not None
    reqs = [_spec_req(i) for i in range(4)] + [_spec_req(4, cls=_RecordingReq)]
    reqs[0].py_draft_tokens, reqs[0].py_draft_tokens_effective_len = [1, 2, 3], 2
    reqs[1].py_draft_tokens, reqs[1].py_draft_tokens_effective_len = [4, 5], None
    reqs[2].py_draft_tokens, reqs[2].py_verify_len, reqs[3].py_draft_tokens = [], 3, None
    reqs[4].py_draft_tokens, reqs[4].py_draft_tokens_effective_len = [9, 8, 7], 1
    gen0 = spec_host.counters()["scan2_generic_types"]
    lens, slots, any_v = mod.scan_sample2(reqs, check_verify_len=True)
    want = [
        min(r.py_draft_tokens_effective_len, get_draft_token_length(r))
        if r.py_draft_tokens_effective_len is not None
        else get_draft_token_length(r)
        for r in reqs
    ]
    assert lens == want == [2, 2, 0, 0, 1] and slots == [r.py_seq_slot for r in reqs]
    assert any_v and not mod.scan_sample2(reqs, check_verify_len=False)[2]
    assert spec_host.counters()["scan2_generic_types"] >= gen0 + 1
    sched = SimpleNamespace(
        context_requests_chunking=[], context_requests_last_chunk=[], generation_requests=[reqs[0]]
    )
    with pytest.raises(ValueError, match="verification-window markers must be boolean"):
        SpecSampler.__new__(SpecSampler).sample_async(
            sched, {"native_uniform_verify": torch.tensor([1, 2])}, []
        )

    def _acc_batch():
        b = [_spec_req(0), _spec_req(1), _spec_req(2, cls=_RecordingReq)]
        b[0].py_num_draft_tokens_verified, b[0].py_num_accepted_draft_tokens = 4, 2
        b[0].py_total_draft_tokens, b[0].py_per_pos_drafted = 1 << 62, [1]
        b[0].py_per_pos_accepted, b[1].py_num_draft_tokens_verified = [], 0
        b[2].py_num_draft_tokens_verified, b[2].py_num_accepted_draft_tokens = 2, 1
        return b

    ex, py_b, cpp_b = PyExecutor.__new__(PyExecutor), _acc_batch(), _acc_batch()
    ex.max_draft_len = 3
    monkeypatch.setenv(spec_host.SPEC_HOST_ACCUMULATE_STATS_ENV_VAR, "0")
    ex._accumulate_spec_dec_stats(SimpleNamespace(requests=py_b))
    acc0 = spec_host.counters()["accumulate_calls"]
    _RecordingReq._writes.clear()
    monkeypatch.setenv(spec_host.SPEC_HOST_ACCUMULATE_STATS_ENV_VAR, "1")
    ex._accumulate_spec_dec_stats(SimpleNamespace(requests=cpp_b))
    af = (
        "py_num_draft_tokens_verified py_total_draft_tokens"
        " py_total_accepted_draft_tokens py_per_pos_drafted py_per_pos_accepted"
    ).split()
    assert spec_host.counters()["accumulate_calls"] == acc0 + 1
    assert [[getattr(r, f) for f in af] for r in cpp_b] == [
        [getattr(r, f) for f in af] for r in py_b
    ]
    assert "py_total_draft_tokens" in _RecordingReq._writes

    def _run_filter(native: bool):
        batch = [_spec_req(i, streaming=(i in (1, 2))) for i in range(6)]
        batch[0].py_decoding_iter, batch[0].py_draft_tokens = 3, [11, 12]
        batch[1].py_decoding_iter, batch[1].py_draft_tokens = 4, [21]
        batch[2].py_decoding_iter, batch[2].py_draft_tokens = 3, [31, 32]
        batch[3].state, batch[3].py_decoding_iter = LlmRequestState.GENERATION_COMPLETE, 5
        batch[4].is_attention_dp_dummy, batch[5].py_decoding_iter = True, 1
        enq, term, ex_f = [], [], PyExecutor.__new__(PyExecutor)
        ex_f.__dict__.update(
            dist=SimpleNamespace(rank=0),
            _has_pending_preemption=lambda: False,
            perf_manager=SimpleNamespace(enabled=False, get_timestamp=lambda: 0.0),
            stream_interval=4,
            first_content_emit_iters=1,
            disable_overlap_scheduler=True,
            force_terminate_ctx_for_partial_reuse=False,
            active_requests=batch,
            _enqueue_responses=enq.extend,
            _create_request_response=lambda r, _c: f"r-{r.py_request_id}",
            _terminate_request=lambda r: term.append(r.py_request_id),
            _disagg_coordinator=SimpleNamespace(fail_timed_out=lambda _r: None),
        )
        monkeypatch.setenv(spec_host.SPEC_HOST_FILTER_RESPONSES_ENV_VAR, "1" if native else "0")
        ex_f._handle_responses()
        meta = [(batch[i].decoding_iter, list(batch[i].draft_tokens)) for i in (0, 2)]
        return [r.py_request_id for r in ex_f.active_requests], enq, term, meta

    py_out, c0 = _run_filter(False), spec_host.counters()
    cpp_out, c1 = _run_filter(True), spec_host.counters()
    assert c1["filter_calls"] == c0["filter_calls"] + 1
    assert c1["filter_generic_types"] == c0["filter_generic_types"]
    assert cpp_out == py_out and cpp_out[0] == [0, 1, 2, 5]
    assert cpp_out[3] == [(3, [11, 12]), (3, [31, 32])]
    gip = LlmRequestState.GENERATION_IN_PROGRESS.value
    fk = (
        "is_attention_dp_dummy py_kv_transfer_timed_out"
        " return_perf_metrics is_finished py_gen_first_emitted"
    )
    base = dict.fromkeys(fk.split(), False) | dict(
        py_decoding_iter=3, state_value=gip, streaming=True, is_generation_only_request=True
    )
    mocks = [
        SimpleNamespace(**(base | {"is_finished": True, "streaming": False})),
        SimpleNamespace(**{k: v for k, v in base.items() if k != "is_finished"}),
        SimpleNamespace(**base),
        SimpleNamespace(**(base | {"py_gen_first_emitted": True})),
        SimpleNamespace(**(base | {"return_perf_metrics": True, "streaming": False})),
    ]
    assert mod.fast_filter_in_prog_responses(mocks, gip, 4, 1) == ([mocks[3]], [0, 1, 2, 4])
    assert mod.fast_filter_in_prog_responses([mocks[3]], gip, 0, 1) == ([], [0])
    assert mod.fast_filter_in_prog_responses([mocks[3]], gip, 4, 3) == ([], [0])
    mut_int = type("MutInt", (int,), {"__iadd__": lambda s, o: (target.pop(), int(s) + o)[1]})
    r_mut = _spec_req(0)
    for ml, ppd in (([r_mut, _spec_req(1)], [mut_int(1), 2]), ([r_mut], [mut_int(1), 2])):
        target = ml if len(ml) > 1 else ppd
        r_mut.py_num_draft_tokens_verified, r_mut.py_per_pos_drafted = 2, ppd
        with pytest.raises(RuntimeError, match="mutated"):
            mod.fast_accumulate_spec_stats(ml, 3)
