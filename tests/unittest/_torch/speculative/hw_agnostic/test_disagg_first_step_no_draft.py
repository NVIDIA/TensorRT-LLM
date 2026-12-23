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
"""Disaggregated first step under rejection sampling: the placeholder drafts
are verified against the one-hot placeholder row.

A generation-only request's first-step drafts were not proposed on the
generation server: the context server supplies placeholders (a DFlash block
worker drafts no context row: [0] * K) or sends none and the receipt fills
[0] * K. The receipt flags the request (rejection sampling on, no forced
acceptance, knob on; greedy requests included): its drafts become [0] * K and
py_needs_onehot_draft_probs makes input preparation write the one-hot row
(q = 1 at token 0), i.e. speculative sampling with a deterministic proposal,
exact at every position.
"""

import os
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.sampler.two_model_spec_dec import (
    get_rejected_indices,
    sample_rejected,
)
from tensorrt_llm._torch.speculative import interface
from tensorrt_llm._torch.speculative.interface import (
    DISAGG_FIRST_STEP_NO_DRAFT_ENV_VAR,
    FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR,
    disagg_first_step_draft_tokens,
    disagg_first_step_no_draft_enabled,
    disagg_first_step_no_draft_summary,
    mark_disagg_first_step_no_draft,
)

pytestmark = pytest.mark.cpu_only

K = 7


def _env(knob=None, force=None):
    env = {}
    if knob is not None:
        env[DISAGG_FIRST_STEP_NO_DRAFT_ENV_VAR] = knob
    if force is not None:
        env[FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR] = force
    return env


def _clean_env():
    return {
        k: v
        for k, v in os.environ.items()
        if k not in (DISAGG_FIRST_STEP_NO_DRAFT_ENV_VAR, FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR)
    }


def _request(temperature=1.0, top_k=None, top_p=None, min_p=None):
    return SimpleNamespace(
        sampling_config=SimpleNamespace(
            temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p
        ),
        py_needs_onehot_draft_probs=False,
    )


def _counts():
    return dict(interface._DISAGG_FIRST_STEP_COUNTS)


# ---------------- the flag ---------------------------------------------------


@pytest.mark.parametrize(
    "knob, force, enabled",
    [
        (None, None, True),
        ("1", "0", True),
        ("0", None, False),
        (None, "3.05", False),
        ("1", "2", False),
    ],
)
def test_enabled_by_default_and_off_under_force_or_knob(knob, force, enabled):
    with patch.dict(os.environ, {**_clean_env(), **_env(knob, force)}, clear=True):
        assert disagg_first_step_no_draft_enabled() is enabled


@pytest.mark.parametrize(
    "fields",
    [
        dict(temperature=1.0),
        dict(temperature=0.6, top_p=0.95),
        # greedy requests are flagged too: in a mixed batch their rows are
        # verified by rejection sampling against the same slot row
        dict(temperature=0.0),
        dict(temperature=1.0, top_k=1),
        dict(temperature=None, top_k=None, top_p=None),
    ],
)
def test_mark_flags_every_request_under_rejection_sampling(fields):
    request = _request(**fields)
    with patch.dict(os.environ, _clean_env(), clear=True):
        assert mark_disagg_first_step_no_draft(request, rejection_on=True)
    assert request.py_needs_onehot_draft_probs


@pytest.mark.parametrize(
    "rejection_on, env",
    [
        (False, {}),
        (True, _env(knob="0")),
        (True, _env(force="3.05")),
    ],
)
def test_mark_is_inert_without_rejection_or_when_off(rejection_on, env):
    request = _request(temperature=1.0)
    with patch.dict(os.environ, {**_clean_env(), **env}, clear=True):
        assert not mark_disagg_first_step_no_draft(request, rejection_on=rejection_on)
    assert not request.py_needs_onehot_draft_probs


# ---------------- the receipt helper, both handoffs --------------------------


@pytest.mark.parametrize(
    "ctx_drafts",
    [
        [0] * K,  # the context server's placeholders (DFlash)
        [1] * K,  # another placeholder spelling
        [11, 12, 13, 14, 15, 16, 17],  # drafts the generation server has no q for
        [0] * 3,  # a shorter handoff keeps its length
    ],
)
@pytest.mark.parametrize("temperature", [1.0, 0.0])
def test_context_supplied_drafts_verify_as_placeholders(ctx_drafts, temperature):
    request = _request(temperature=temperature)
    before = _counts()
    with patch.dict(os.environ, _clean_env(), clear=True):
        out = disagg_first_step_draft_tokens(request, list(ctx_drafts), True)
    assert out == [0] * len(ctx_drafts)
    assert request.py_needs_onehot_draft_probs
    after = _counts()
    assert after["first_steps"] == before["first_steps"] + 1
    assert after["flagged"] == before["flagged"] + 1
    assert after["eligible"] == before["eligible"] + 1


@pytest.mark.parametrize(
    "env, rejection_on, outcome",
    [
        (_env(force="3.05"), True, "force"),
        (_env(knob="0"), True, "knob"),
        ({}, False, "rs_off"),
        # the first matching reason wins: rs off, force, knob
        (_env(force="3.05", knob="0"), False, "rs_off"),
        (_env(force="3.05", knob="0"), True, "force"),
    ],
)
def test_context_supplied_drafts_pass_through_when_not_flagged(env, rejection_on, outcome):
    request = _request(temperature=1.0)
    ctx_drafts = [11, 12, 13, 14, 15, 16, 17]
    before = _counts()
    with patch.dict(os.environ, {**_clean_env(), **env}, clear=True):
        out = disagg_first_step_draft_tokens(request, ctx_drafts, rejection_on)
    assert out is ctx_drafts  # the very list the receipt had: unchanged
    assert not request.py_needs_onehot_draft_probs
    after = _counts()
    delta = {k: after[k] - before[k] for k in after}
    assert delta == {**{k: 0 for k in after}, "first_steps": 1, outcome: 1}


@pytest.mark.parametrize("ctx_drafts", [[], None])
def test_nothing_to_verify_is_neither_changed_nor_counted(ctx_drafts):
    request = _request(temperature=1.0)
    before = _counts()
    with patch.dict(os.environ, _clean_env(), clear=True):
        assert disagg_first_step_draft_tokens(request, ctx_drafts, True) is ctx_drafts
    assert _counts() == before
    assert not request.py_needs_onehot_draft_probs


# ---------------- the real receipt (PyExecutor), both handoffs --------------


def _receipt_executor(rejection_on=True, spec_decode=True):
    """A PyExecutor with only what _prepare_disagg_gen_transmission_complete
    reads (the receive coordinator, the slot manager, the sampler setup, the
    model engine's speculative settings) stubbed."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType

    executor = object.__new__(PyExecutor)
    executor._disagg_coordinator = SimpleNamespace(
        commit_deferred_gen_receives=lambda: None,
        completed_gen_receives=lambda batch: list(batch.generation_requests),
        try_finish_gen_receive=lambda req, defer_commit=False: True,
    )
    executor.resource_manager = SimpleNamespace(
        resource_managers={
            ResourceManagerType.SEQ_SLOT_MANAGER: SimpleNamespace(
                prepare_resources=lambda requests: None
            )
        }
    )
    executor.sampler = SimpleNamespace(setup_sampler_step=lambda requests: None)
    executor.model_engine = SimpleNamespace(
        enable_spec_decode=spec_decode,
        max_total_draft_tokens=K,
        spec_config=SimpleNamespace(use_rejection_sampling=rejection_on),
    )
    executor._defer_gen_reuse_commit = False
    executor._update_sampler_state_for_disagg_gen_request = (
        lambda req, beam_width, first_gen_tokens: True
    )
    executor._maybe_prepend_logprobs_and_logits = lambda req, beam_width: None
    return executor


def _gen_request(ctx_drafts, temperature=1.0):
    request = _request(temperature=temperature)
    request.context_phase_params = SimpleNamespace(first_gen_tokens=[42], draft_tokens=ctx_drafts)
    request.py_beam_width = 1
    request.py_request_id = 1
    request.py_draft_tokens = None
    request.decoding_iter = request.py_decoding_iter = 0
    request.new_tokens = []
    request.add_new_token = lambda token, beam: request.new_tokens.append(token)
    return request


def _receive(executor, request):
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests

    batch = ScheduledRequests()
    batch.generation_requests = [request]
    executor._prepare_disagg_gen_transmission_complete(batch)


@pytest.mark.parametrize(
    "ctx_drafts",
    [[0] * K, [1] * K, None, []],
    ids=["ctx_zeros", "ctx_ones", "ctx_none", "ctx_empty"],
)
@pytest.mark.parametrize("temperature", [1.0, 0.0], ids=["T1", "T0"])
def test_the_receipt_flags_both_handoffs(ctx_drafts, temperature):
    # ctx_zeros: a DFlash context server's placeholders (shared draft KV, the
    # production path); ctx_none / ctx_empty: the receipt's own dummy fill.
    request = _gen_request(ctx_drafts, temperature)
    with patch.dict(os.environ, _clean_env(), clear=True):
        _receive(_receipt_executor(), request)
    assert request.py_draft_tokens == [0] * K
    assert request.py_needs_onehot_draft_probs
    assert request.new_tokens == [42]


@pytest.mark.parametrize("env", [_env(force="3.05"), _env(knob="0")])
def test_the_receipt_keeps_context_drafts_when_not_flagged(env):
    ctx = [5, 6, 7, 8, 9, 10, 11]
    request = _gen_request(list(ctx))
    with patch.dict(os.environ, {**_clean_env(), **env}, clear=True):
        _receive(_receipt_executor(), request)
    assert request.py_draft_tokens == ctx
    assert not request.py_needs_onehot_draft_probs


def test_the_receipt_without_rejection_sampling_keeps_its_drafts():
    request = _gen_request([0] * K)
    with patch.dict(os.environ, _clean_env(), clear=True):
        _receive(_receipt_executor(rejection_on=False), request)
    assert request.py_draft_tokens == [0] * K
    assert not request.py_needs_onehot_draft_probs


def test_the_receipt_without_speculation_verifies_nothing():
    request = _gen_request(None)
    with patch.dict(os.environ, _clean_env(), clear=True):
        _receive(_receipt_executor(spec_decode=False), request)
    assert request.py_draft_tokens == []
    assert not request.py_needs_onehot_draft_probs


def test_summary_line_format_and_totals():
    line = disagg_first_step_no_draft_summary()
    m = re.search(
        r"first-step no-draft: flagged (?P<n>\d+) of (?P<e>\d+) eligible "
        r"disaggregated first steps \((?P<m>\d+) total; ineligible: "
        r"rs off (?P<r>\d+), force (?P<f>\d+), knob (?P<k>\d+)\)",
        line,
    )
    assert m is not None, line
    v = {k: int(x) for k, x in m.groupdict().items()}
    counts = _counts()
    assert v == {
        "n": counts["flagged"],
        "e": counts["eligible"],
        "m": counts["first_steps"],
        "r": counts["rs_off"],
        "f": counts["force"],
        "k": counts["knob"],
    }
    assert v["n"] == v["e"]
    assert v["m"] == v["e"] + v["r"] + v["f"] + v["k"]


# ---------------- the law (reference rejection rule) -------------------------

VOCAB = 16
TRIALS = 20000
# chi-square upper tail 1e-6 (Wilson-Hilferty) for VOCAB - 1 = 15 dof: 57.4.
CHI2_LIMIT = 57.4


def _chi2(tokens, p):
    counts = torch.bincount(torch.tensor(tokens), minlength=VOCAB).double()
    expected = p.double() * len(tokens)
    return float(((counts - expected) ** 2 / expected).sum())


def _rows(generator, p0=0.25, rows=K + 1):
    out = []
    for _ in range(rows):
        p = torch.rand(VOCAB, generator=generator, dtype=torch.float64) + 0.2
        p[0] = 0.0
        p = (1.0 - p0) * p / p.sum()
        p[0] = p0  # the placeholder token carries real mass
        out.append(p.float())
    return torch.stack(out)


def _emitted(draft_probs, target, generator):
    """One step of the reference rejection rule (two_model_spec_dec) on the
    placeholder drafts [0] * K, NO clamp: the accepted placeholders, then the
    first rejection's residual draw (or the bonus row)."""
    rejected = get_rejected_indices(draft_probs, target, generator, [0] * K)
    r = int(rejected[0, 0]) if rejected.shape[0] > 0 else K
    if r == K:
        bonus = torch.multinomial(target[K], 1, generator=generator).item()
        return [0] * K + [int(bonus)]
    return [0] * r + [sample_rejected(draft_probs, target, generator, r)]


def test_onehot_rows_emit_the_target_law_at_every_position():
    """Position 0 ~ p_0 and, given the drafted zeros before it, position 1 ~
    p_1: speculative sampling with a deterministic proposal is exact without
    any accepted-count clamp."""
    generator = torch.Generator().manual_seed(1234)
    target = _rows(generator)
    onehot = torch.zeros(K, VOCAB)
    onehot[:, 0] = 1.0
    seqs = [_emitted(onehot, target, generator) for _ in range(TRIALS)]
    assert _chi2([s[0] for s in seqs], target[0]) < CHI2_LIMIT
    second = [s[1] for s in seqs if s[0] == 0]
    assert len(second) > 3000
    assert _chi2(second, target[1]) < CHI2_LIMIT


def test_stale_row_without_the_fix_is_detected():
    # Negative control: a stale row with q_0 = 0 accepts the placeholder
    # whenever p_0 > 0, the reported "token 0 x K" symptom.
    generator = torch.Generator().manual_seed(1234)
    target = _rows(generator)
    stale = torch.zeros(K, VOCAB)
    stale[:, 5] = 1.0
    first = [_emitted(stale, target, generator)[0] for _ in range(2000)]
    assert first.count(0) == len(first)
    assert _chi2(first, target[0]) > CHI2_LIMIT


def test_greedy_row_with_a_stale_onehot_q_on_its_argmax():
    """A greedy row (target one-hot on a != 0) in a mixed rejection-sampling
    batch: a stale row one-hot on a leaves an empty residual (the chain's -1),
    the placeholder row (one-hot on 0) leaves e_a, so the argmax is emitted."""
    a = 9
    p = torch.zeros(VOCAB)
    p[a] = 1.0
    stale = torch.zeros(VOCAB)
    stale[a] = 1.0
    onehot = torch.zeros(VOCAB)
    onehot[0] = 1.0
    assert float(torch.clamp(p - stale, min=0).sum()) == 0.0  # empty residual
    residual = torch.clamp(p - onehot, min=0)
    assert float(residual.sum()) == 1.0 and int(residual.argmax()) == a
    generator = torch.Generator().manual_seed(7)
    target = torch.stack([p] * (K + 1))
    rows = torch.stack([onehot] * K)
    for _ in range(64):
        assert _emitted(rows, target, generator)[0] == a
