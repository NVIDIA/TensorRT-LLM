# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TLLM_EXECUTOR_GC_FREEZE (py_executor._freeze_gc_after_warmup), on CPU: off by default (no gc call at all); on, once
at the end of warmup a full collection, gc.freeze() and generation 0's threshold raised (TLLM_EXECUTOR_GC_GEN0,
default 50,000), the other generations' thresholds kept; bad values refused."""

import sys
import types

import pytest

import tensorrt_llm._torch.pyexecutor.py_executor as pe


class FakeGc:
    def __init__(self):
        self.calls = []
        self.threshold = (700, 10, 10)

    def collect(self):
        self.calls.append("collect")

    def freeze(self):
        self.calls.append("freeze")

    def get_threshold(self):
        return self.threshold

    def set_threshold(self, *t):
        self.calls.append(("set_threshold", t))
        self.threshold = t


def test_off_by_default_touches_nothing():
    gc = FakeGc()
    assert pe._freeze_gc_after_warmup({}, gc) is None and gc.calls == []
    assert pe._freeze_gc_after_warmup({pe.GC_FREEZE_ENV: "0"}, gc) is None and gc.calls == []


def test_on_collects_freezes_and_raises_generation_zero_only():
    gc = FakeGc()
    assert pe._freeze_gc_after_warmup({pe.GC_FREEZE_ENV: "1"}, gc) == (50000, 10, 10)
    assert gc.calls == ["collect", "freeze", ("set_threshold", (50000, 10, 10))]
    gc = FakeGc()
    assert pe._freeze_gc_after_warmup({pe.GC_FREEZE_ENV: "1", pe.GC_GEN0_ENV: "20000"}, gc) == (
        20000,
        10,
        10,
    )


@pytest.mark.parametrize(
    "env",
    [
        {pe.GC_FREEZE_ENV: "yes"},
        {pe.GC_FREEZE_ENV: "1", pe.GC_GEN0_ENV: "x"},
        {pe.GC_FREEZE_ENV: "1", pe.GC_GEN0_ENV: "0"},
    ],
)
def test_bad_values_are_refused(env):
    with pytest.raises(ValueError):
        pe._freeze_gc_after_warmup(env, FakeGc())


def test_the_warmup_setter_freezes_once_when_warmup_ends(monkeypatch):
    calls = []
    monkeypatch.setattr(pe, "_freeze_gc_after_warmup", lambda: calls.append(1) or (50000, 10, 10))

    class Engine:
        is_warmup = False

    ex = object.__new__(pe.PyExecutor)
    ex.model_engine = Engine()
    ex.draft_model_engine = None
    # the setter's `from ..speculative.dflash import set_disagg_state_warmup`: a stand-in module (found in
    # sys.modules by its full name, nothing of the real package imported)
    dflash = types.ModuleType("dflash")
    dflash.set_disagg_state_warmup = lambda v: None
    monkeypatch.setitem(
        sys.modules, pe.__package__.rpartition(".")[0] + ".speculative.dflash", dflash
    )
    ex.is_warmup = True  # warmup starts: nothing
    assert calls == []
    ex.is_warmup = False  # warmup ends: once
    ex.is_warmup = True
    ex.is_warmup = False  # a second warmup (e.g. a resize): not again
    assert calls == [1] and ex._gc_frozen
