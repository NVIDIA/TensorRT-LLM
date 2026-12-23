# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Queue-gated decode cap of a disaggregated generation worker (TLLM_GEN_BURST_GATE).

``_GenBurstCap`` runs the worker at BASE decode rows, raises the cap to MHI while the
waiting queue holds >= QTHR requests and lowers it once the queue holds <= QOFF; rows
above BASE then drain (the cap only falls while low). The executor's admission
capacity follows the cap (plus the prefetch seats). The executor is partially built
(``object.__new__``); the methods under test run as written.
"""

import types

import pytest

from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor, _GenBurstCap

pytestmark = pytest.mark.cpu_only

ENV = {"TLLM_GEN_BURST_BASE": "4", "TLLM_GEN_BURST_MHI": "5", "TLLM_GEN_BURST_QTHR": "4"}


def test_defaults():
    g = _GenBurstCap(6, ENV)
    assert (g.base, g.m_hi, g.q_thr, g.q_off, g.cap, g.high) == (4, 5, 4, 0, 4, False)
    g = _GenBurstCap(4, {})
    assert (g.base, g.m_hi) == (4, 4) and g.update(9, 4) == 4  # no-op configuration


def test_raise_hold_and_drain():
    g = _GenBurstCap(6, ENV)
    seq = [(0, 3), (3, 4), (4, 4), (2, 5), (0, 5), (0, 5), (1, 5)]  # (queue, decoding rows)
    out = [(g.update(q, d), g.high) for q, d in seq]
    assert [c for c, _ in out] == [4, 4, 5, 5, 5, 5, 5]
    assert [h for _, h in out] == [False, False, True, True, False, False, False]
    assert g.update(0, 6) == 5  # low: the cap never rises above the previous cap
    assert g.update(0, 4) == 4 and g.update(0, 2) == 4 and g.update(0, 6) == 4
    assert (g.raises, g.high_iters, g.max_queue, g.max_rows) == (1, 2, 4, 6)


def test_hysteresis_qoff():
    g = _GenBurstCap(
        8,
        {
            "TLLM_GEN_BURST_BASE": "4",
            "TLLM_GEN_BURST_MHI": "8",
            "TLLM_GEN_BURST_QTHR": "7",
            "TLLM_GEN_BURST_QOFF": "1",
        },
    )
    assert g.update(6, 4) == 4 and g.update(7, 4) == 8
    assert g.update(2, 8) == 8  # still high above QOFF
    assert g.update(1, 8) == 8 and not g.high  # low again: rows above the base drain
    assert g.update(0, 6) == 6 and g.update(0, 3) == 4


@pytest.mark.parametrize(
    "bad",
    [
        {"TLLM_GEN_BURST_BASE": "7"},
        {"TLLM_GEN_BURST_MHI": "8"},
        {"TLLM_GEN_BURST_QTHR": "0"},
        {"TLLM_GEN_BURST_QOFF": "4"},
        {"TLLM_GEN_BURST_BASE": "0"},
    ],
)
def test_rejects_bad_config(bad):
    with pytest.raises(ValueError):
        _GenBurstCap(6, dict(ENV, **bad))


def test_admission_capacity_follows_the_cap():
    ex = object.__new__(PyExecutor)
    ex.enable_attention_dp = False
    ex.max_num_active_requests = 8
    ex.disagg_gen_prefetch_requests = 3
    assert ex._get_request_admission_capacity() == 11  # no gate: max_batch_size + prefetch seats
    ex._gen_burst_cap = _GenBurstCap(8, {"TLLM_GEN_BURST_BASE": "4", "TLLM_GEN_BURST_MHI": "8"})
    assert ex._get_request_admission_capacity() == 7
    ex._gen_burst_cap.update(9, 4)
    assert ex._get_request_admission_capacity() == 11


def test_logs_on_rank0_only(monkeypatch):
    import tensorrt_llm._torch.pyexecutor.py_executor as m

    lines = []
    monkeypatch.setattr(m, "logger", types.SimpleNamespace(info=lines.append))
    g = _GenBurstCap(6, ENV)
    g._last_log -= 2 * g.LOG_S
    g.maybe_log(1)
    assert not lines
    g.maybe_log(0)
    assert len(lines) == 1 and lines[0].startswith("[gen-burst-cap]")
