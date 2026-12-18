# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TLLM_LOG_DIR and the uvicorn routing of the TRT-LLM logger.

TLLM_LOG_DIR puts each process's TRT-LLM log records in a file of its own (stdout only for warnings and up);
``route_uvicorn_logs`` keeps an HTTP server's access log off a blocking stdout.

The module under test is loaded from its file, so these tests run without the compiled package.
"""

import importlib.util
import io
import logging
import os
import pathlib
import threading
import time

import pytest

pytestmark = pytest.mark.cpu_only

_LOGGER_PY = pathlib.Path(__file__).resolve().parents[3] / "tensorrt_llm" / "logger.py"
_spec = importlib.util.spec_from_file_location("_tllm_logger_file_under_test", _LOGGER_PY)
L = importlib.util.module_from_spec(_spec)
_before = list(logging.getLogger("TRT-LLM").handlers)
_spec.loader.exec_module(L)
logging.getLogger("TRT-LLM").handlers[:] = (
    _before  # the copy's Logger() added a handler to the shared logger
)


class BlockingStream(io.StringIO):
    """A stream whose write waits until ``release`` is set (a full stdout pipe)."""

    def __init__(self):
        super().__init__()
        self.release = threading.Event()

    def write(self, s):
        self.release.wait()
        return super().write(s)


def _logger_with(handlers, name):
    lg = logging.getLogger(name)
    lg.propagate = False
    lg.handlers[:] = handlers
    lg.setLevel(logging.DEBUG)
    return lg


def _flush(handlers):
    for h in handlers:
        h.flush()


@pytest.fixture
def uvicorn_loggers():
    names = ("uvicorn", "uvicorn.error", "uvicorn.access")
    saved = {
        n: (
            list(logging.getLogger(n).handlers),
            logging.getLogger(n).propagate,
            logging.getLogger(n).level,
        )
        for n in names
    }
    for n in (
        "uvicorn.error",
        "uvicorn.access",
    ):  # what uvicorn.Config(log_level="info", log_config=None) sets
        logging.getLogger(n).setLevel(logging.INFO)
    yield
    for n, (handlers, propagate, level) in saved.items():
        logging.getLogger(n).handlers[:] = handlers
        logging.getLogger(n).propagate = propagate
        logging.getLogger(n).setLevel(level)


def _files(directory):
    return sorted(p for p in pathlib.Path(directory).iterdir() if p.name.startswith("trtllm_"))


def test_unset_only_the_stdout_handler():
    off = {"TLLM_LOG_ASYNC": "0"}
    handlers = L._make_handlers(environ=off, stream=io.StringIO())
    assert len(handlers) == 1 and type(handlers[0]) is logging.StreamHandler
    assert not L.nonblocking_logs(off)
    assert L.nonblocking_logs({})  # TLLM_LOG_ASYNC is on by default


def test_log_dir_writes_every_record_to_its_file_and_stdout_keeps_warnings(tmp_path):
    out = io.StringIO()
    env = {"TLLM_LOG_DIR": str(tmp_path / "logs"), "SLURM_PROCID": "3"}
    handlers = L._make_handlers(environ=env, stream=out)
    lg = _logger_with(handlers, "t25a.file")
    lg.info("[TRT-LLM] [I] [RANK 7] iter = 1")
    lg.warning("[TRT-LLM] [W] [RANK 7] something to see")
    _flush(handlers)
    (path,) = _files(tmp_path / "logs")
    assert path.name == f"trtllm_{os.uname().nodename.split('.')[0]}_t3_p{os.getpid()}.log"
    text = path.read_text()
    assert (
        "iter = 1" in text and "something to see" in text and text.startswith("[")
    )  # time-stamped as on stdout
    assert "iter = 1" not in out.getvalue() and "something to see" in out.getvalue()
    assert L.nonblocking_logs(env)


def test_the_stdout_level_is_configurable_and_validated(tmp_path):
    out = io.StringIO()
    env = {"TLLM_LOG_DIR": str(tmp_path), "TLLM_LOG_STDOUT_LEVEL": "info"}
    handlers = L._make_handlers(environ=env, stream=out)
    _logger_with(handlers, "t25a.level").info("both")
    _flush(handlers)
    assert "both" in out.getvalue()
    with pytest.raises(ValueError):
        L._make_handlers(
            environ={"TLLM_LOG_DIR": str(tmp_path), "TLLM_LOG_STDOUT_LEVEL": "loud"}, stream=out
        )


def test_a_slow_file_never_waits_a_log_call(tmp_path, monkeypatch):
    env = {"TLLM_LOG_DIR": str(tmp_path)}
    handlers = L._make_handlers(environ=env, stream=io.StringIO())
    gate = threading.Event()
    real_write = L._PerProcessFile.write
    monkeypatch.setattr(
        L._PerProcessFile, "write", lambda self, text: gate.wait() and real_write(self, text)
    )
    lg = _logger_with(handlers, "t25a.slow")
    began = time.monotonic()
    for i in range(100):
        lg.info(f"line {i}")
    assert time.monotonic() - began < 0.5
    gate.set()
    _flush(handlers)
    assert (_files(tmp_path)[0].read_text().count("line ")) == 100


def test_a_forked_child_writes_its_own_file(tmp_path):
    env = {"TLLM_LOG_DIR": str(tmp_path)}
    handlers = L._make_handlers(environ=env, stream=io.StringIO())
    lg = _logger_with(handlers, "t25a.fork")
    lg.info("parent before")
    _flush(handlers)
    pid = os.fork()
    if pid == 0:
        lg.info("child line")
        _flush(handlers)
        os._exit(0)
    os.waitpid(pid, 0)
    files = _files(tmp_path)
    assert len(files) == 2
    texts = {p.name: p.read_text() for p in files}
    assert (
        texts[f"trtllm_{os.uname().nodename.split('.')[0]}_tx_p{os.getpid()}.log"].count(
            "child line"
        )
        == 0
    )
    assert sum(t.count("child line") for t in texts.values()) == 1


def test_uvicorn_access_lines_do_not_wait_for_a_blocked_stdout(uvicorn_loggers):
    stream = BlockingStream()
    env = {"TLLM_LOG_ASYNC": "1"}
    handlers = L._make_handlers(environ=env, stream=stream)
    assert L.route_uvicorn_logs(handlers=handlers, environ=env)
    began = time.monotonic()
    for i in range(50):  # what uvicorn's protocol does once per response, on the event loop
        logging.getLogger("uvicorn.access").info(
            '%s - "%s %s HTTP/%s" %d', f"10.0.0.1:{i}", "POST", "/v1/chat/completions", "1.1", 200
        )
    logging.getLogger("uvicorn.error").info("Started server process [%d]", 1)
    assert time.monotonic() - began < 0.5  # the event loop is not held by the full pipe
    stream.release.set()
    _flush(handlers)
    text = stream.getvalue()
    assert (
        text.count('"POST /v1/chat/completions HTTP/1.1" 200') == 50
        and "Started server process [1]" in text
    )


def test_with_a_log_dir_uvicorn_lines_go_to_the_file_only(tmp_path, uvicorn_loggers):
    out = io.StringIO()
    env = {"TLLM_LOG_DIR": str(tmp_path)}
    handlers = L._make_handlers(environ=env, stream=out)
    assert L.route_uvicorn_logs(handlers=handlers, environ=env)
    logging.getLogger("uvicorn.access").info(
        '%s - "%s %s HTTP/%s" %d', "10.0.0.1:1", "POST", "/x", "1.1", 200
    )
    _flush(handlers)
    assert '"POST /x HTTP/1.1" 200' in _files(tmp_path)[0].read_text() and out.getvalue() == ""


def test_blocking_logging_leaves_uvicorn_alone(uvicorn_loggers):
    marker = logging.NullHandler()
    logging.getLogger("uvicorn.access").handlers[:] = [marker]
    assert not L.route_uvicorn_logs(
        handlers=[logging.StreamHandler(io.StringIO())], environ={"TLLM_LOG_ASYNC": "0"}
    )
    assert logging.getLogger("uvicorn.access").handlers == [marker]
