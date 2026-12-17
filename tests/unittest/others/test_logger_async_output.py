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
"""Non-blocking executor output: a stalled stdout/stderr never blocks the writing thread.

CPU only.
"""

import contextlib
import gc
import importlib
import sys
import threading
import time
import weakref

import pytest

from tensorrt_llm.logger import AsyncOutput, _AsyncStream, logger

# The module itself: the package exports its ``logger`` instance under the module's name.
logger_module = importlib.import_module("tensorrt_llm.logger")

pytestmark = pytest.mark.cpu_only


class _Stream:
    """Records writes; while ``gate`` is clear every write blocks (a pipe nobody drains)."""

    def __init__(self, sink, tag, gate=None):
        self.sink = sink
        self.tag = tag
        self.gate = gate

    def write(self, text):
        if self.gate is not None:
            self.gate.wait()
        self.sink.append((self.tag, text))
        return len(text)

    def flush(self):
        if self.gate is not None:
            self.gate.wait()

    def lines(self):
        return [line for tag, text in self.sink if tag == self.tag for line in text.splitlines()]


@contextlib.contextmanager
def _async_output(**kwargs):
    """An ``AsyncOutput`` whose writer thread is closed and joined when the block exits.

    Inside the test body, because the thread-leak check runs before fixture teardown.
    """
    out = AsyncOutput(**kwargs)
    try:
        yield out
    finally:
        assert out.close(5.0)
        assert not out._thread.is_alive()


def test_close_stops_the_writer_after_writing_out_the_queue():
    stream = _Stream([], "out")
    out = AsyncOutput()
    print("last line", file=_AsyncStream(stream, out))
    assert out.close(5.0)
    assert not out._thread.is_alive()
    assert stream.lines() == ["last line"]
    print("after close", file=_AsyncStream(stream, out))
    assert out.dropped == 1 and stream.lines() == ["last line"]


def test_close_on_a_stalled_full_queue_stops_the_writer_once_the_stream_drains():
    gate = threading.Event()
    stream = _Stream([], "out", gate)
    out = AsyncOutput(max_lines=2)
    proxy = _AsyncStream(stream, out)
    print("line 0", file=proxy)
    deadline = time.monotonic() + 5.0
    while not out._queue.empty():
        assert time.monotonic() < deadline, "the writer never took the first line"
        time.sleep(0.001)
    # The writer is blocked on line 0; lines 1 and 2 fill the queue.
    print("line 1", file=proxy)
    print("line 2", file=proxy)
    assert out._queue.full()
    assert not out.close(0.1)
    assert out._thread.is_alive()
    gate.set()
    out._thread.join(5.0)
    assert not out._thread.is_alive()
    assert out.close(5.0)
    assert stream.lines() == ["line 0", "line 1", "line 2"]


def test_blocked_stream_never_blocks_the_writer_and_counts_drops():
    gate = threading.Event()
    stream = _Stream([], "out", gate)
    with _async_output(max_lines=64) as out:
        proxy = _AsyncStream(stream, out)
        n = 5000
        t0 = time.monotonic()
        for i in range(n):
            print(f"line {i}", file=proxy, flush=True)
        assert time.monotonic() - t0 < 2.0, "writes blocked on a stalled stream"
        assert out.dropped > 0
        gate.set()
        assert out.drain(5.0)
        lines = stream.lines()
        data = [int(line.split()[1]) for line in lines if line.startswith("line ")]
        notices = [line for line in lines if "async output dropped" in line]
        assert data == sorted(data) and len(set(data)) == len(data)
        assert data[0] == 0
        assert len(data) + out.dropped == n
        assert sum(int(x.split("dropped ")[1].split()[0]) for x in notices) == out.dropped


def test_order_within_process_is_kept_across_streams_and_threads():
    sink = []
    with _async_output(max_lines=100000) as out:
        a = _AsyncStream(_Stream(sink, "a"), out)
        b = _AsyncStream(_Stream(sink, "b"), out)
        for i in range(2000):
            # print() writes the text and the newline separately; lines stay whole.
            print(f"{i}", file=a if i % 3 else b)
        assert out.drain(5.0)
        assert out.dropped == 0
        seq = [(tag, int(line)) for tag, text in sink for line in text.splitlines()]
        assert [i for _, i in seq] == list(range(2000))
        assert all((tag == "a") == bool(i % 3) for tag, i in seq)

        sink.clear()

        def worker(k):
            for i in range(500):
                a.write(f"t{k} ")
                a.write(f"{i}\n")

        threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert out.drain(5.0)
        per_thread = {}
        for _, text in sink:
            for line in text.splitlines():
                k, i = line.split()
                per_thread.setdefault(k, []).append(int(i))
        assert {k: v for k, v in per_thread.items()} == {
            f"t{k}": list(range(500)) for k in range(4)
        }


def test_partial_line_is_written_on_flush_and_drain():
    stream = _Stream([], "out")
    with _async_output() as out:
        proxy = _AsyncStream(stream, out)
        proxy.write("no newline yet")
        assert out.drain(5.0)
        assert stream.sink == [("out", "no newline yet")]
        proxy.write("x")
        proxy.flush()
        assert out.drain(5.0)
        assert stream.sink[-1] == ("out", "x")


@contextlib.contextmanager
def _stalled_sys_streams():
    """Point the logger, sys.stdout and sys.stderr at streams that block until the gate opens.

    Set inside the test body: pytest's own capture re-binds sys.stdout between fixture setup and the call.
    """
    gate = threading.Event()
    sink = []
    out_stream, err_stream = _Stream(sink, "stdout", gate), _Stream(sink, "stderr", gate)
    saved = (logger._handler.stream, sys.stdout, sys.stderr)
    logger.disable_async_output()
    logger._handler.stream, sys.stdout, sys.stderr = out_stream, out_stream, err_stream
    try:
        yield gate, sink
    finally:
        gate.set()
        logger.disable_async_output()
        logger._handler.stream, sys.stdout, sys.stderr = saved


def test_logger_and_hook_prints_do_not_block_on_a_stalled_stdout():
    with _stalled_sys_streams() as (gate, sink):
        output = logger.enable_async_output()
        assert output is not None and logger.async_output is output
        t0 = time.monotonic()
        for i in range(20000):
            logger.python_logger.critical(f"iter = {i}")  # the expose_metrics write path
            print(f"stall stat rank=0 i={i}", file=sys.stderr, flush=True)  # hook _emit
        elapsed = time.monotonic() - t0
        dropped = output.dropped
        gate.set()
        logger.disable_async_output()
        restored = not isinstance(sys.stdout, _AsyncStream) and not isinstance(
            sys.stderr, _AsyncStream
        )
    assert elapsed < 5.0, "the caller blocked on a stalled stdout"
    assert dropped > 0 and restored
    assert any("iter = 0" in text for tag, text in sink if tag == "stdout")
    assert any("stall stat rank=0 i=0" in text for tag, text in sink if tag == "stderr")


def test_process_hooks_register_once_and_do_not_keep_closed_outputs_alive(monkeypatch):
    fork_hooks, exit_hooks = [], []
    monkeypatch.setattr(logger_module, "_OUTPUT_HOOKS_REGISTERED", False)
    monkeypatch.setattr(
        logger_module.os,
        "register_at_fork",
        lambda after_in_child: fork_hooks.append(after_in_child),
    )
    monkeypatch.setattr(logger_module.atexit, "register", lambda fn: exit_hooks.append(fn))
    with _async_output() as first, _async_output() as second:
        assert {first, second} <= set(logger_module._LIVE_OUTPUTS)
    assert fork_hooks == [logger_module._restart_outputs_in_child]
    assert exit_hooks == [logger_module._drain_outputs_at_exit]
    assert first not in logger_module._LIVE_OUTPUTS and second not in logger_module._LIVE_OUTPUTS
    refs = [weakref.ref(first), weakref.ref(second)]
    del first, second
    gc.collect()
    assert [ref() for ref in refs] == [None, None]
