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
"""The hang dump's own files and its GIL-free watchdog (hang_dump.py, TLLM_HANG_DUMP_DIR / TLLM_HANG_DUMP_NATIVE).

* with a directory, a dump goes to this process's file, created up front, and stderr gets one pointer line;
* ``tick`` re-arms faulthandler's watchdog at most every quarter of TLLM_HANG_DUMP_S; ``pause_native`` cancels it for a
  wait for requests and ``resume_native`` re-arms it at once;
* a thread stuck in a native call that holds the GIL (the Python dump thread cannot run then) still gets its stack
  written by the watchdog, in a subprocess; a wait for requests between ``pause_native`` and ``resume_native`` writes
  none;
* a long wait for requests (HangDetector paused, the same iteration) writes one "idle" line and every thread's stack,
  not a dump.
The module is loaded on its own (it imports nothing of tensorrt_llm), so these run without torch.
"""

import importlib.util
import os
import subprocess
import sys
import textwrap

import pytest

PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "..",
    "..",
    "tensorrt_llm",
    "_torch",
    "pyexecutor",
    "hang_dump.py",
)

pytestmark = pytest.mark.cpu_only


def _load():
    spec = importlib.util.spec_from_file_location("hang_dump_under_test", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def HD():
    return _load()


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class FakeFaulthandler:
    def __init__(self, real):
        self.real = real
        self.calls = []

    def dump_traceback_later(self, timeout, repeat=False, file=None, exit=False):
        self.calls.append(("arm", timeout, repeat, exit))

    def cancel_dump_traceback_later(self):
        self.calls.append(("cancel",))

    def dump_traceback(self, file=None, all_threads=True):
        self.real.dump_traceback(file=file, all_threads=all_threads)


def test_a_dump_goes_to_its_own_file_and_stderr_gets_one_pointer_line(HD, tmp_path, capfd):
    box = {"idle": 12.0}
    dump = HD.HangDump(
        3, 10.0, lambda: box["idle"], clock=Clock(), start=False, out_dir=str(tmp_path / "hd")
    )
    dump.add_provider("executor", lambda: "iter 7, active requests 0")
    assert os.path.basename(dump.path).startswith("hang_dump_") and dump.path.endswith(
        f"_r3_p{os.getpid()}.txt"
    )
    assert os.path.exists(dump.path)  # created up front, before any stall

    assert dump.check()

    text = open(dump.path).read()
    assert "==== HANG DUMP rank 3" in text and "no executor checkpoint for 12 s" in text
    assert "Thread 0x" in text or "Current thread" in text
    assert (
        "---- executor ----\niter 7, active requests 0" in text
        and "==== END HANG DUMP rank 3 ====" in text
    )
    for t in list(__import__("threading").enumerate()):
        if t.name == "hang-dump-note":
            t.join(5.0)
    err = capfd.readouterr().err
    assert "Thread 0x" not in err and "Current thread" not in err  # the stacks are not on stderr
    assert f"written to {dump.path}" in err


def test_tick_rearms_at_most_every_quarter_period_and_pause_resume_bracket_a_wait(
    HD, tmp_path, monkeypatch
):
    fake = FakeFaulthandler(HD.faulthandler)
    monkeypatch.setattr(HD, "faulthandler", fake)
    clock = Clock()
    it = {"n": 0}
    dump = HD.HangDump(
        0,
        60.0,
        lambda: None,
        clock=clock,
        start=False,
        out_dir=str(tmp_path),
        native=True,
        progress=lambda: it["n"],
    )
    for _ in range(100):  # iterations 0.1 s apart: one arm, then nothing until 15 s passed
        dump.tick()
        clock.now += 0.1
        it["n"] += 1
    assert fake.calls == [("arm", 60.0, True, False)]
    clock.now += 5.1  # 15.1 s since the arm
    dump.tick()
    assert fake.calls[-1] == ("arm", 60.0, True, False) and dump.native_arms == 2

    dump.pause_native()  # every rank waits for requests
    assert fake.calls[-1] == ("cancel",)
    dump.pause_native()  # already cancelled: nothing
    clock.now += 3600.0
    dump.resume_native()  # requests came: armed at once, not at the next tick
    assert fake.calls[-1] == ("arm", 60.0, True, False) and dump.native_arms == 3
    dump.resume_native()  # not paused: nothing
    assert dump.native_arms == 3
    lines = open(dump.native_path).read().splitlines()
    assert (
        len(lines) == 3
        and all(line.startswith("armed ") for line in lines)
        and "iter 100" in lines[1]
    )


def test_native_off_ticks_nothing(HD, tmp_path, monkeypatch):
    fake = FakeFaulthandler(HD.faulthandler)
    monkeypatch.setattr(HD, "faulthandler", fake)
    dump = HD.HangDump(0, 60.0, lambda: None, start=False, out_dir=str(tmp_path), native=False)
    dump.tick()
    dump.pause_native()
    dump.resume_native()
    assert fake.calls == [] and dump.native_path is None


def test_a_long_wait_for_requests_writes_one_idle_line_and_no_dump(HD, tmp_path):
    clock = Clock()
    it = {"n": 41}
    dump = HD.HangDump(
        1,
        10.0,
        lambda: None,
        clock=clock,
        start=False,
        out_dir=str(tmp_path),
        progress=lambda: it["n"],
    )
    dump.add_provider("executor", lambda: "iter 41, active requests 0, request queue 0")
    for _ in range(5):
        assert not dump.check()
        clock.now += 5.0
    assert dump.idle_notes == 1 and dump.dumps == 0
    it["n"] = 42  # the loop iterated: a new wait starts
    for _ in range(3):
        dump.check()
        clock.now += 5.0
    assert dump.idle_notes == 2
    text = open(dump.path).read()
    assert text.count("idle -- the executor loop has waited for requests") == 2
    assert "at iter 41" in text and "executor: iter 41, active requests 0, request queue 0" in text
    assert (
        text.count("Current thread") + text.count("Thread 0x") >= 2
    )  # every thread's stack, once per wait
    assert "HANG DUMP" not in text


def test_from_env(HD, tmp_path, monkeypatch):
    for k in (
        HD.HANG_DUMP_ENV,
        HD.HANG_DUMP_DIR_ENV,
        HD.HANG_DUMP_NATIVE_ENV,
        HD.HANG_DUMP_PYSPY_ENV,
    ):
        monkeypatch.delenv(k, raising=False)
    assert HD.from_env(0, lambda: None) is None
    monkeypatch.setenv(HD.HANG_DUMP_ENV, "60")
    monkeypatch.setenv(HD.HANG_DUMP_DIR_ENV, str(tmp_path / "d"))
    dump = HD.from_env(5, lambda: None, progress=lambda: 0)
    try:
        assert dump.native and os.path.exists(dump.path) and os.path.exists(dump.native_path)
    finally:
        dump.stop()
    monkeypatch.setenv(HD.HANG_DUMP_NATIVE_ENV, "0")
    monkeypatch.delenv(HD.HANG_DUMP_DIR_ENV)
    dump = HD.from_env(5, lambda: None)
    try:
        assert not dump.native and dump.path is None
    finally:
        dump.stop()


_CHILD = textwrap.dedent("""
    import importlib.util, os, sys, threading, time
    spec = importlib.util.spec_from_file_location("hd", sys.argv[1])
    HD = importlib.util.module_from_spec(spec); spec.loader.exec_module(HD)
    out, mode = sys.argv[2], sys.argv[3]
    last = {"t": time.monotonic()}
    dump = HD.HangDump(0, 0.5, lambda: time.monotonic() - last["t"], out_dir=out, native=True,
                       progress=lambda: 7)
    dump.tick()

    def stuck_in_native_code_holding_the_gil():
        # One big-int pow: seconds in C that never release the GIL, so no other Python thread runs meanwhile (the
        # dump thread included); only faulthandler's C watchdog can report it.
        pow(3, 16_000_000)

    if mode == "gil":
        stuck_in_native_code_holding_the_gil()
    else:  # a wait for requests, bracketed
        dump.pause_native()
        time.sleep(2.0)
        dump.resume_native()
        dump.stop_native()
    print(dump.native_path)
""")


@pytest.mark.parametrize("mode", ["gil", "idle"])
def test_the_watchdog_writes_the_stack_of_a_thread_holding_the_gil_and_nothing_for_a_wait(
    tmp_path, mode
):
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, PATH, str(tmp_path), mode],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    native = open(proc.stdout.strip().splitlines()[-1]).read()
    if mode == "gil":
        assert "Timeout (0:00:00.500000)!" in native
        assert (
            "stuck_in_native_code_holding_the_gil" in native
        )  # the stuck frame, written without the GIL
    else:
        assert "Timeout" not in native and native.count("armed ") == 2
