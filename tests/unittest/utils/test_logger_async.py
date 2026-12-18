# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TLLM_LOG_ASYNC: the TRT-LLM logger's background-writer handler (default on; ``0`` turns it off).

The module under test is loaded from its file, so these tests run without the compiled package.
"""

import importlib.util
import io
import logging
import os
import pathlib
import tempfile
import threading
import time
import warnings

import pytest

pytestmark = pytest.mark.cpu_only

_LOGGER_PY = pathlib.Path(__file__).resolve().parents[3] / "tensorrt_llm" / "logger.py"
_spec = importlib.util.spec_from_file_location("_tllm_logger_async_under_test", _LOGGER_PY)
L = importlib.util.module_from_spec(_spec)
_before = list(logging.getLogger("TRT-LLM").handlers)
_spec.loader.exec_module(L)
# The copy's module-level Logger() added a second stdout handler to the shared "TRT-LLM" logger; drop it so the rest of
# the session does not print every TRT-LLM line twice.
logging.getLogger("TRT-LLM").handlers[:] = _before


class BlockingStream(io.StringIO):
    """A stream whose write waits until ``release`` is set (a full stdout pipe)."""

    def __init__(self):
        super().__init__()
        self.release = threading.Event()
        self.writes = 0

    def write(self, s):
        self.release.wait()
        self.writes += 1
        return super().write(s)


def _logger_with(handler, name):
    lg = logging.getLogger(name)
    lg.propagate = False
    lg.handlers[:] = [handler]
    lg.setLevel(logging.DEBUG)
    return lg


def test_default_is_the_async_handler_and_off_is_the_plain_stream_handler():
    buf = io.StringIO()
    h = L._make_stdout_handler(environ={}, stream=buf)
    try:
        assert isinstance(h, L._AsyncStreamHandler)
    finally:
        h.close()
    h = L._make_stdout_handler(environ={"TLLM_LOG_ASYNC": "0"}, stream=buf)
    assert type(h) is logging.StreamHandler
    assert h.stream is buf
    assert h.formatter._fmt == "[%(asctime)s] %(message)s"
    assert h.formatter.datefmt == "%m/%d/%Y-%H:%M:%S"
    for off in ("0", " ", "true", "yes"):
        assert (
            type(L._make_stdout_handler(environ={"TLLM_LOG_ASYNC": off}, stream=buf))
            is logging.StreamHandler
        )


def test_switch_selects_the_async_handler_with_the_same_format():
    buf = io.StringIO()
    h = L._make_stdout_handler(environ={"TLLM_LOG_ASYNC": "1"}, stream=buf)
    try:
        assert isinstance(h, L._AsyncStreamHandler)
        assert h.formatter._fmt == "[%(asctime)s] %(message)s"
        assert h.max_chars == L.DEFAULT_ASYNC_MAX_MB << 20
        lg = _logger_with(h, "tllm_async_fmt")
        sync = io.StringIO()
        ref = logging.StreamHandler(sync)
        ref.setFormatter(logging.Formatter("%(message)s"))
        h.setFormatter(logging.Formatter("%(message)s"))
        lg.info("[TRT-LLM] [I] same text")
        h.flush()
        ref.handle(
            logging.makeLogRecord({"msg": "[TRT-LLM] [I] same text", "levelno": logging.INFO})
        )
        assert buf.getvalue() == sync.getvalue() == "[TRT-LLM] [I] same text\n"
    finally:
        h.close()


def test_max_mb_is_validated():
    for bad in ("0", "-3", "x"):
        with pytest.raises(ValueError):
            L._make_stdout_handler(
                environ={"TLLM_LOG_ASYNC": "1", "TLLM_LOG_ASYNC_MAX_MB": bad}, stream=io.StringIO()
            )
    h = L._make_stdout_handler(
        environ={"TLLM_LOG_ASYNC": "1", "TLLM_LOG_ASYNC_MAX_MB": "3"}, stream=io.StringIO()
    )
    try:
        assert h.max_chars == 3 << 20
    finally:
        h.close()


def test_a_log_call_does_not_wait_for_a_blocked_stream_and_order_is_kept():
    s = BlockingStream()
    h = L._AsyncStreamHandler(s)
    h.setFormatter(logging.Formatter("%(message)s"))
    lg = _logger_with(h, "tllm_async_block")
    try:
        t0 = time.monotonic()
        for i in range(200):
            lg.info("line %d", i)
        assert time.monotonic() - t0 < 0.5  # the stream has not accepted a single write yet
        assert s.getvalue() == ""
        s.release.set()
        h.flush()
        assert s.getvalue().splitlines() == [f"line {i}" for i in range(200)]
        assert s.writes <= 200  # batched writes
    finally:
        s.release.set()
        h.close()


def test_the_time_stamp_is_the_call_time_not_the_write_time():
    s = BlockingStream()
    h = L._AsyncStreamHandler(s)
    h.setFormatter(logging.Formatter("%(created).6f %(message)s"))
    lg = _logger_with(h, "tllm_async_time")
    try:
        before = time.time()
        lg.info("a")
        time.sleep(0.2)
        released = time.time()
        s.release.set()
        h.flush()
        created = float(s.getvalue().split()[0])
        assert before <= created < released - 0.1
    finally:
        s.release.set()
        h.close()


def test_backlog_cap_drops_info_counts_them_and_keeps_errors():
    s = BlockingStream()
    h = L._AsyncStreamHandler(s, max_chars=100, error_wait_s=0.05)
    h.setFormatter(logging.Formatter("%(message)s"))
    lg = _logger_with(h, "tllm_async_cap")
    try:
        for i in range(50):
            lg.info("info %04d", i)  # 10 characters with the newline
        lg.error("an error over the cap")
        s.release.set()
        h.flush()
        out = s.getvalue().splitlines()
        kept = [x for x in out if x.startswith("info ")]
        assert kept == [f"info {i:04d}" for i in range(len(kept))]
        assert len(kept) == 10  # 100 characters
        assert "an error over the cap" in out
        notice = [x for x in out if "dropped" in x]
        assert len(notice) == 1 and "dropped 40 log records" in notice[0]
        lg.info("after the backlog")
        h.flush()
        assert s.getvalue().splitlines()[-1] == "after the backlog"
    finally:
        s.release.set()
        h.close()


def test_close_drains_and_later_records_are_written_inline():
    s = BlockingStream()
    h = L._AsyncStreamHandler(s)
    h.setFormatter(logging.Formatter("%(message)s"))
    lg = _logger_with(h, "tllm_async_close")
    lg.info("queued")
    threading.Timer(0.1, s.release.set).start()
    h.close()
    assert s.getvalue() == "queued\n"
    lg.info("after close")
    assert s.getvalue() == "queued\nafter close\n"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_logs_through_its_own_writer():
    with tempfile.TemporaryFile("w+") as f:
        h = L._AsyncStreamHandler(f)
        h.setFormatter(logging.Formatter("%(message)s"))
        lg = _logger_with(h, "tllm_async_fork")
        try:
            lg.info("parent before fork")
            h.flush()
            with warnings.catch_warnings():
                warnings.simplefilter(
                    "ignore", DeprecationWarning
                )  # fork with threads (the writer) is what we test
                pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    lg.info("child line")
                    h.flush()
                    code = 0
                finally:
                    os._exit(code)
            _, status = os.waitpid(pid, 0)
            assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
            lg.info("parent after fork")
            h.flush()
            f.seek(0)
            lines = f.read().splitlines()
            assert lines[0] == "parent before fork"
            assert sorted(lines[1:]) == ["child line", "parent after fork"]
        finally:
            h.close()


def test_logger_singleton_uses_the_switch(monkeypatch):
    saved = dict(L.Singleton._instances)
    py_logger = logging.getLogger(L.Logger.PREFIX)
    saved_handlers = list(py_logger.handlers)
    try:
        for value, kind in (
            ("1", L._AsyncStreamHandler),
            (None, L._AsyncStreamHandler),
            ("0", logging.StreamHandler),
        ):
            if value is None:
                monkeypatch.delenv("TLLM_LOG_ASYNC", raising=False)
            else:
                monkeypatch.setenv("TLLM_LOG_ASYNC", value)
            L.Singleton._instances.clear()
            py_logger.handlers[:] = []
            lg = L.Logger()
            assert len(lg._logger.handlers) == 1 and type(lg._logger.handlers[0]) is kind
            lg._logger.handlers[0].close()
    finally:
        L.Singleton._instances.clear()
        L.Singleton._instances.update(saved)
        py_logger.handlers[:] = saved_handlers
