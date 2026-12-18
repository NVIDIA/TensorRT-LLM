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
"""The executor's hang dump (hang_dump.py): once per stall, nothing while the HangDetector is disarmed, every thread's
stack plus each provider's state, a provider stuck past its deadline reported as stuck instead of stalling the dump."""

import threading
import time

from tensorrt_llm._torch.pyexecutor import hang_dump as HD
from tensorrt_llm._torch.pyexecutor.hang_detector import HangDetector


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def make(idle, **kwargs):
    clock = Clock()
    box = {"idle": idle}
    dump = HD.HangDump(0, 10.0, lambda: box["idle"], clock=clock, start=False, **kwargs)
    return dump, box, clock


def test_dumps_once_per_stall_and_never_while_disarmed(capfd):
    dump, box, clock = make(None)
    calls = []
    dump.add_provider("state", lambda: calls.append(1) or "gate: pass 7, 1 ticket claimed")
    assert not dump.check()  # disarmed (the loop waits for requests)
    box["idle"] = 9.0
    assert not dump.check()
    box["idle"] = 12.0
    assert dump.check()
    out = capfd.readouterr().err
    assert "HANG DUMP rank 0" in out and "no executor checkpoint for 12 s" in out
    assert "Current thread" in out or "Thread 0x" in out  # faulthandler: every thread's stack
    assert "---- state ----\ngate: pass 7, 1 ticket claimed" in out
    clock.now += 5.0
    box["idle"] = 17.0  # the same stall, 5 s later
    assert not dump.check()
    box["idle"] = 0.5  # progress, then a new stall
    assert not dump.check()
    clock.now += 30.0
    box["idle"] = 11.0
    assert dump.check()
    assert calls == [1, 1] and dump.dumps == 2


def test_a_stuck_provider_costs_its_deadline(capfd, monkeypatch):
    monkeypatch.setattr(HD, "PROVIDER_DEADLINE_S", 0.2)
    dump, box, _ = make(20.0)
    release = threading.Event()
    dump.add_provider("cuda queries", lambda: release.wait(5.0) and "late")
    dump.add_provider("host state", lambda: "loader 2: stream sync for 3.0 s")
    began = time.monotonic()
    assert dump.check()
    assert time.monotonic() - began < 2.0
    release.set()
    out = capfd.readouterr().err
    assert "---- cuda queries (STUCK) ----" in out
    assert "loader 2: stream sync for 3.0 s" in out  # the next provider still ran


def test_missing_pyspy_is_reported(capfd):
    dump, _, _ = make(20.0, pyspy="/nonexistent/py-spy")
    assert dump.check()
    assert "py-spy: /nonexistent/py-spy not found" in capfd.readouterr().err


def test_pyspy_without_native_unwinding_falls_back_to_python_frames(capfd, tmp_path):
    fake = tmp_path / "py-spy"
    native = "echo 'Collecting stack traces from native extensions (`--native`) is not supported on your platform.'"
    fallback = 'echo "Thread 1 (idle): MainThread"; exit 0'
    fake.write_text(f'#!/bin/sh\ncase "$2" in --native) {native}; exit 1;; *) {fallback};; esac\n')
    fake.chmod(0o755)
    dump, _, _ = make(20.0, pyspy=str(fake))
    assert dump.check()
    out = capfd.readouterr().err
    assert (
        "py-spy dump --native (rc 1" in out
        and "py-spy dump (rc 0" in out
        and "Thread 1 (idle): MainThread" in out
    )


def test_from_env_off_by_default(monkeypatch):
    monkeypatch.delenv(HD.HANG_DUMP_ENV, raising=False)
    assert HD.from_env(0, lambda: None) is None


def test_hang_detector_idle_seconds():
    detector = HangDetector(timeout=300)
    assert detector.seconds_since_checkpoint() is None  # not started
    detector.start()
    try:
        assert detector.seconds_since_checkpoint() is None  # started, not armed yet
        detector.checkpoint()
        idle = detector.seconds_since_checkpoint()
        assert idle is not None and 0.0 <= idle < 5.0
        with detector.pause():
            assert detector.seconds_since_checkpoint() is None
        assert detector.seconds_since_checkpoint() is not None
    finally:
        detector.stop()
    assert detector.seconds_since_checkpoint() is None


def _count_allow_ptrace(monkeypatch):
    calls = []
    monkeypatch.setattr(HD, "allow_ptrace", lambda: calls.append(1) or True)
    return calls


def test_serving_process_ptrace_off_by_default(monkeypatch):
    """No switch: the serving process calls no prctl (allow_ptrace untouched, None returned)."""
    calls = _count_allow_ptrace(monkeypatch)
    assert HD.allow_ptrace_if_enabled({}) is None
    assert HD.allow_ptrace_if_enabled({HD.SERVE_ALLOW_PTRACE_ENV: "0"}) is None
    assert calls == []


def test_serving_process_ptrace_on_with_its_switch_or_a_pyspy(monkeypatch):
    """TLLM_SERVE_ALLOW_PTRACE=1, or TLLM_HANG_DUMP_PYSPY naming a py-spy: one allow_ptrace() call, its result back."""
    calls = _count_allow_ptrace(monkeypatch)
    assert HD.allow_ptrace_if_enabled({HD.SERVE_ALLOW_PTRACE_ENV: "1"}) is True
    assert HD.allow_ptrace_if_enabled({HD.HANG_DUMP_PYSPY_ENV: "/pyspy/py-spy"}) is True
    assert calls == [1, 1]


def test_trtllm_serve_makes_the_call_through_the_switch(monkeypatch):
    """`trtllm-serve` (commands/serve.py) goes through allow_ptrace_if_enabled before anything else, and only the
    switch decides: with it off the prctl is never reached."""
    from tensorrt_llm.commands import serve as serve_mod

    seen = []
    monkeypatch.setattr(
        HD, "allow_ptrace_if_enabled", lambda environ=None: seen.append("asked") or None
    )
    calls = _count_allow_ptrace(monkeypatch)
    serve_mod._allow_serving_process_ptrace()
    assert seen == ["asked"] and calls == []
