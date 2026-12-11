# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ctx host-path post-processing knobs (default off):

- TRTLLM_CTX_TOKEN_ARRAY: non-generation-only requests built from the int32 prompt array.
- TRTLLM_DISAGG_GEN_STATUS_SKIP_IDLE: the generation transfer-status poll is skipped until the first generation receive
  is admitted (TP only).
"""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor import llm_request as lr
from tensorrt_llm._torch.pyexecutor import py_executor as pe
from tensorrt_llm.bindings import executor as tllm_executor

GEN_ONLY = tllm_executor.RequestType.REQUEST_TYPE_GENERATION_ONLY
CTX_ONLY = tllm_executor.RequestType.REQUEST_TYPE_CONTEXT_ONLY
CTX_AND_GEN = tllm_executor.RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION


# --- TRTLLM_CTX_TOKEN_ARRAY ----------------------------------------------------------------------------------------


def _fake(request_type):
    return SimpleNamespace(
        request_type=request_type, input_token_ids=[1, 2, 3], input_token_ids_np="ARRAY"
    )


@pytest.fixture
def _reset_token_flags(monkeypatch):
    monkeypatch.setattr(lr, "_GEN_TOKEN_ARRAY", None)
    monkeypatch.setattr(lr, "_CTX_TOKEN_ARRAY", None)
    yield
    lr._GEN_TOKEN_ARRAY = None
    lr._CTX_TOKEN_ARRAY = None


@pytest.mark.parametrize("rtype", [GEN_ONLY, CTX_ONLY, CTX_AND_GEN])
def test_ctx_token_array_default_off_uses_list(monkeypatch, _reset_token_flags, rtype):
    monkeypatch.delenv("TRTLLM_CTX_TOKEN_ARRAY", raising=False)
    monkeypatch.delenv("TRTLLM_DISAGG_GEN_TOKEN_ARRAY", raising=False)
    assert lr._gen_only_input_tokens(_fake(rtype)) == [1, 2, 3]


@pytest.mark.parametrize("rtype", [CTX_ONLY, CTX_AND_GEN])
def test_ctx_token_array_on_takes_array(monkeypatch, _reset_token_flags, rtype):
    monkeypatch.setenv("TRTLLM_CTX_TOKEN_ARRAY", "1")
    monkeypatch.setattr(
        lr.ExecutorRequest, "input_token_ids_np", property(lambda self: None), raising=False
    )
    assert lr._gen_only_input_tokens(_fake(rtype)) == "ARRAY"


def test_ctx_token_array_leaves_generation_only_to_its_own_knob(monkeypatch, _reset_token_flags):
    monkeypatch.setenv("TRTLLM_CTX_TOKEN_ARRAY", "1")
    monkeypatch.delenv("TRTLLM_DISAGG_GEN_TOKEN_ARRAY", raising=False)
    monkeypatch.setattr(
        lr.ExecutorRequest, "input_token_ids_np", property(lambda self: None), raising=False
    )
    assert lr._gen_only_input_tokens(_fake(GEN_ONLY)) == [1, 2, 3]
    lr._GEN_TOKEN_ARRAY = None
    monkeypatch.setenv("TRTLLM_DISAGG_GEN_TOKEN_ARRAY", "1")
    assert lr._gen_only_input_tokens(_fake(GEN_ONLY)) == "ARRAY"


def test_gen_token_array_alone_keeps_ctx_on_list(monkeypatch, _reset_token_flags):
    monkeypatch.delenv("TRTLLM_CTX_TOKEN_ARRAY", raising=False)
    monkeypatch.setenv("TRTLLM_DISAGG_GEN_TOKEN_ARRAY", "1")
    monkeypatch.setattr(
        lr.ExecutorRequest, "input_token_ids_np", property(lambda self: None), raising=False
    )
    assert lr._gen_only_input_tokens(_fake(CTX_ONLY)) == [1, 2, 3]


def test_ctx_token_array_without_accessor_fails_loudly(monkeypatch, _reset_token_flags):
    monkeypatch.setattr(lr, "ExecutorRequest", type("ExecutorRequestWithoutAccessor", (), {}))
    monkeypatch.setenv("TRTLLM_CTX_TOKEN_ARRAY", "1")
    with pytest.raises(RuntimeError, match="input_token_ids_np"):
        lr._gen_only_input_tokens(_fake(CTX_ONLY))


@pytest.mark.skipif(
    not hasattr(lr.ExecutorRequest, "input_token_ids_np"), reason="needs the int32 accessor"
)
@pytest.mark.parametrize("rtype", [CTX_ONLY, CTX_AND_GEN])
def test_ctx_token_array_llm_request_identical(monkeypatch, _reset_token_flags, rtype):
    """The LlmRequest built with the knob holds the same tokens and lengths as the list path."""
    toks = [(i * 7919) % 200_000 for i in range(70_001)]
    req = tllm_executor.Request(input_token_ids=toks, max_tokens=4, type=rtype)

    def build(on):
        lr._CTX_TOKEN_ARRAY = None
        if on:
            monkeypatch.setenv("TRTLLM_CTX_TOKEN_ARRAY", "1")
        else:
            monkeypatch.delenv("TRTLLM_CTX_TOKEN_ARRAY", raising=False)
        return lr.executor_request_to_llm_request(11, req, [], False)

    a, b = build(False), build(True)
    assert a.get_tokens(0) == b.get_tokens(0) == toks
    assert a.prompt_len == b.prompt_len == len(toks)
    assert a.orig_prompt_len == b.orig_prompt_len
    assert a.llm_request_type == b.llm_request_type
    assert a.max_new_tokens == b.max_new_tokens


# --- TRTLLM_DISAGG_GEN_STATUS_SKIP_IDLE ----------------------------------------------------------------------------


def _executor(skip, adp=False, pp=1, recv_session=False, rank=0):
    ex = object.__new__(pe.PyExecutor)
    ex._gen_poll_skip_idle = skip
    ex._gen_receive_admitted = False
    ex._gen_poll_skipped = 0
    ex.dist = SimpleNamespace(
        rank=rank, mapping=SimpleNamespace(enable_attention_dp=adp, pp_size=pp)
    )
    ex.kv_cache_transceiver = SimpleNamespace(_ever_had_recv_session=recv_session)
    ex._disagg_coordinator = Mock()
    return ex


def test_skip_idle_off_polls_every_call():
    ex = _executor(skip=False)
    for _ in range(5):
        ex._poll_gen_transfers()
    assert ex._disagg_coordinator.poll_gen_transfers.call_count == 5
    assert ex._gen_poll_skipped == 0


def test_skip_idle_on_skips_until_admission_then_polls():
    ex = _executor(skip=True)
    for _ in range(3):
        ex._poll_gen_transfers()
    assert ex._disagg_coordinator.poll_gen_transfers.call_count == 0
    assert ex._gen_poll_skipped == 3
    ex._gen_receive_admitted = True  # set by the receive_gen_init call sites
    ex.kv_cache_transceiver._ever_had_recv_session = True
    for _ in range(4):
        ex._poll_gen_transfers()
    assert ex._disagg_coordinator.poll_gen_transfers.call_count == 4
    assert ex._gen_poll_skipped == 3


def test_skip_idle_ranks_stay_in_lockstep():
    """Every TP rank sees the same admissions, so every rank makes the same poll calls."""
    ranks = [_executor(skip=True, rank=r) for r in range(4)]
    admitted_at = 7
    for it in range(20):
        for ex in ranks:
            if it == admitted_at:
                ex._gen_receive_admitted = True
            ex._poll_gen_transfers()
    counts = {ex._disagg_coordinator.poll_gen_transfers.call_count for ex in ranks}
    assert counts == {20 - admitted_at}


@pytest.mark.parametrize("adp,pp", [(True, 1), (False, 2)])
def test_skip_idle_refuses_adp_and_pp(adp, pp):
    ex = _executor(skip=True, adp=adp, pp=pp)
    with pytest.raises(RuntimeError, match="attention DP"):
        ex._poll_gen_transfers()


def test_skip_idle_fails_loudly_on_unseen_receive():
    ex = _executor(skip=True, recv_session=True)
    with pytest.raises(RuntimeError, match="desynchronize"):
        ex._poll_gen_transfers()


def test_admission_sites_set_flag_before_receive_gen_init():
    """Both executor admission sites mark the admission before handing the requests to receive_gen_init."""
    src = inspect.getsource(pe.PyExecutor)
    for name in ("fitting_disagg_gen_init_requests", "admitted_disagg_gen_init_requests"):
        call = f"self.disagg.receive_gen_init({name})"
        assert src.count(call) == 1, name
        before = src[: src.index(call)].rstrip().splitlines()[-2:]
        assert before[0].strip() == f"if {name}:", before
        assert before[1].strip() == "self._gen_receive_admitted = True", before
    assert src.count("self.disagg.poll_gen_transfers()") == 1  # only inside _poll_gen_transfers
