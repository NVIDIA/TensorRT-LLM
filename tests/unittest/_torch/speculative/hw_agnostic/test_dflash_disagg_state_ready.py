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
"""DFlash disaggregated drafter state: warmup captures must not hold the context staging pool.

Served symptom (Option A context role): the executor's warmup / estimation dummy requests (ids 0..N-1)
were each staged, never bound to a send, and kept every staging slot until the 300 s unbound TTL, so the
first real requests after ready found the pool full ("no free staging slot", ctx_pool_exhausted). The
executor's is_warmup transitions now drive ``set_disagg_state_warmup``: no captures while warming up, and
every unbound capture released at ready. The hook is looked up with a no-op default, so on code without it
these tests fail on the pool state itself (the negative control), not on a missing name.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.speculative import dflash
from tensorrt_llm._torch.speculative.dflash import DFlashDisaggState, DFlashWorker
from tensorrt_llm.llmapi import DFlashDecodingConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="staging slots live on the GPU"
)

L, CAP, NKV, HD = 2, 40, 2, 16
ARENA = 4
POOL = 4


def _hook(in_warmup: bool) -> None:
    getattr(dflash, "set_disagg_state_warmup", lambda _v: None)(in_warmup)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(dflash, "_DISAGG_STATE", None)
    if hasattr(dflash, "_DISAGG_STATE_WARMUP"):
        monkeypatch.setattr(dflash, "_DISAGG_STATE_WARMUP", False)


def _worker(monkeypatch) -> DFlashWorker:
    monkeypatch.setenv("TRTLLM_DFLASH_WINDOWED_CTX_ARENA", "1")
    w = DFlashWorker(DFlashDecodingConfig(max_draft_len=7), Mapping())
    shape = (ARENA, L, CAP, NKV, HD)
    w._ctx_k_buf = torch.ones(shape, dtype=torch.bfloat16, device="cuda")
    w._ctx_v_buf = torch.ones(shape, dtype=torch.bfloat16, device="cuda")
    w._ctx_len = torch.full((ARENA,), 100, dtype=torch.long, device="cuda")
    w._ctx_base = torch.zeros(ARENA, dtype=torch.long, device="cuda")
    w._ctx_len_host = [100] * ARENA
    w._ctx_base_host = [0] * ARENA
    w._ctx_keep = 32
    w._ctx_buf_inited = True
    w._dummy_slot = ARENA - 1
    return w


def _registry(monkeypatch) -> DFlashDisaggState:
    st = DFlashDisaggState()
    st.attach(lambda ptr, n: None)
    assert st.ensure_pool(L, CAP, NKV, HD, torch.bfloat16, default_slots=POOL)
    monkeypatch.setattr(dflash, "_DISAGG_STATE", st)
    return st


def _boot(st: DFlashDisaggState, w: DFlashWorker, flagged: bool) -> None:
    """The executor's warmup: dummy context requests 0..POOL-1 run through the drafter's context store."""
    if flagged:
        _hook(True)
    for rid in range(POOL):
        st.capture(w, rid, rid % (ARENA - 1))
    _hook(True)  # (no-op if already set) the executor is still in warmup ...
    _hook(False)  # ... and becomes ready


def _serve_first_requests(st: DFlashDisaggState, w: DFlashWorker, n: int = POOL) -> None:
    for rid in range(1000, 1000 + n):
        st.capture(w, rid, rid % (ARENA - 1))


def test_warmup_dummies_leave_the_whole_pool_free_at_ready(monkeypatch):
    w = _worker(monkeypatch)
    st = _registry(monkeypatch)
    _boot(st, w, flagged=True)
    assert len(st._free) == POOL, (
        f"free_slots={len(st._free)}/{POOL} at ready (counters {dict(st.counters)})"
    )
    _serve_first_requests(st, w)
    assert st.counters["ctx_pool_exhausted"] == 0, dict(st.counters)
    assert sorted(st._ctx_by_req) == list(range(1000, 1000 + POOL))


def test_captures_made_before_warmup_was_flagged_are_released_at_ready(monkeypatch):
    w = _worker(monkeypatch)
    st = _registry(monkeypatch)
    _boot(st, w, flagged=False)  # e.g. an estimation pass outside the flag: captured, never bound
    assert len(st._free) == POOL, (
        f"free_slots={len(st._free)}/{POOL} at ready (counters {dict(st.counters)})"
    )
    assert st.counters["ctx_ready_released"] == POOL
    _serve_first_requests(st, w)
    assert st.counters["ctx_pool_exhausted"] == 0, dict(st.counters)


def test_a_bound_capture_survives_ready(monkeypatch):
    w = _worker(monkeypatch)
    st = _registry(monkeypatch)
    st.capture(w, 7, 0)
    st.bind(7, 7)  # a real request whose KV is already being published
    _hook(True)
    _hook(False)
    assert st._ctx_by_key == {7: st._ctx_by_key[7]} and len(st._free) == POOL - 1
    assert st.counters["ctx_bound"] == 1


def test_no_registry_no_effect(monkeypatch):
    _hook(True)
    _hook(False)  # TRTLLM_DFLASH_DISAGG_STATE unset: nothing to release, nothing raised


def test_the_executor_warmup_flag_drives_the_hook(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    calls = []
    monkeypatch.setattr(dflash, "set_disagg_state_warmup", lambda v: calls.append(v), raising=False)
    ex = PyExecutor.__new__(PyExecutor)
    ex.model_engine = SimpleNamespace(is_warmup=False)
    ex.draft_model_engine = None
    ex.is_warmup = True
    ex.is_warmup = False
    assert calls == [True, False]
