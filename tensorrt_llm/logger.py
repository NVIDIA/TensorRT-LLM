# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import atexit
import logging
import os
import queue
import re
import sys
import threading
import time
import weakref
from collections.abc import Mapping
from typing import Dict, Optional

try:
    from polygraphy.logger import G_LOGGER
except ImportError:
    G_LOGGER = None

# Numeric ordering for severity comparison.  Lower value = more verbose.
_SEVERITY_NUMERIC = {
    "trace": 0,
    "debug": 10,
    "verbose": 10,
    "info": 20,
    "warning": 30,
    "error": 40,
    "internal_error": 50,
}

# Map severity tag constants (e.g. "[I]") to level names used in _SEVERITY_NUMERIC.
_TAG_TO_LEVEL_NAME = {
    "[F]": "internal_error",
    "[E]": "error",
    "[W]": "warning",
    "[I]": "info",
    "[V]": "verbose",
    "[D]": "debug",
}


def _extract_module(qualname: str) -> str:
    """Extract the first sub-package after ``tensorrt_llm`` from a dotted module name.

    Examples:
        ``tensorrt_llm.runtime.generation``    -> ``runtime``
        ``tensorrt_llm._torch.pyexecutor.foo`` -> ``_torch``
        ``tensorrt_llm.logger``                -> ``logger``
        ``__main__``                           -> ``""``
    """
    parts = qualname.split(".")
    # Find the last occurrence of "tensorrt_llm" (mirrors the C++ rfind approach).
    idx = -1
    for i, p in enumerate(parts):
        if p == "tensorrt_llm":
            idx = i
    if idx >= 0 and idx + 1 < len(parts):
        return parts[idx + 1]
    return ""


_MODULE_WIDTH = 8

# Abbreviation table for module names exceeding _MODULE_WIDTH characters.
_MODULE_ABBREVIATIONS = {
    "auto_parallel": "autoprll",
    "deep_gemm": "deepgemm",
    "flash_mla": "flashmla",
    "quantization": "quantize",
    "scaffolding": "scaffold",
    "visual_gen": "vis_gen",
    "__pycache__": "pycache",
    "tokenizer": "tokenizr",
}


def _format_module(name: str) -> str:
    """Return a display string for *name*.

    Long names are abbreviated via ``_MODULE_ABBREVIATIONS``; no padding is
    applied, so short names print at their natural width.
    """
    display = _MODULE_ABBREVIATIONS.get(name, name)
    return display[:_MODULE_WIDTH]


# Cache: filename -> module name (avoids repeated frame inspection).
_filename_to_module: Dict[str, str] = {}


def _get_caller_module() -> str:
    """Walk the call stack to find the first frame outside logger.py and return its module."""
    frame = sys._getframe(1)
    logger_file = __file__
    while frame is not None:
        if frame.f_code.co_filename != logger_file:
            break
        frame = frame.f_back
    if frame is None:
        return ""
    filename = frame.f_code.co_filename
    # Only cache real file paths (not <string>, <stdin>, etc.)
    if not filename.startswith("<"):
        cached = _filename_to_module.get(filename)
        if cached is not None:
            return cached
    module = _extract_module(frame.f_globals.get("__name__", ""))
    if not filename.startswith("<"):
        _filename_to_module[filename] = module
    return module


def _parse_module_levels(env_value: str) -> Dict[str, int]:
    """Parse ``TLLM_LOG_LEVEL_BY_MODULE`` env-var value.

    Format: ``"level:mod1,mod2;level:mod3,mod4"``
    Example: ``"debug:runtime,_torch;info:serve;warning:executor"``

    Returns a dict mapping module name -> numeric severity threshold.
    """
    result: Dict[str, int] = {}
    for group in env_value.split(";"):
        group = group.strip()
        if not group:
            continue
        if ":" not in group:
            print(
                f'[TRT-LLM][WARNING] TLLM_LOG_LEVEL_BY_MODULE: skipping malformed group "{group}"',
                file=sys.stderr,
            )
            continue
        level_str, _, module_list = group.partition(":")
        level_str = level_str.strip().lower()
        numeric = _SEVERITY_NUMERIC.get(level_str)
        if numeric is None:
            print(
                f'[TRT-LLM][WARNING] TLLM_LOG_LEVEL_BY_MODULE: unknown level "{level_str}"',
                file=sys.stderr,
            )
            continue
        for mod in module_list.split(","):
            mod = mod.strip()
            if mod:
                result[mod] = numeric
    return result


# The open ``AsyncOutput``s of this process, held weakly: one fork hook restarts their writers in a child and one exit
# hook drains them, and an output nobody holds any more is not kept alive by either hook.
_LIVE_OUTPUTS: "weakref.WeakSet[AsyncOutput]" = weakref.WeakSet()
_OUTPUT_HOOKS_REGISTERED = False


def _restart_outputs_in_child() -> None:
    for output in list(_LIVE_OUTPUTS):
        output._start_in_child()


def _drain_outputs_at_exit() -> None:
    for output in list(_LIVE_OUTPUTS):
        output.drain(5.0)


def _track_output(output: "AsyncOutput") -> None:
    """Add ``output`` to the live outputs; register the process hooks once, with the first output."""
    global _OUTPUT_HOOKS_REGISTERED
    _LIVE_OUTPUTS.add(output)
    if _OUTPUT_HOOKS_REGISTERED:
        return
    _OUTPUT_HOOKS_REGISTERED = True
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_restart_outputs_in_child)
    atexit.register(_drain_outputs_at_exit)


class AsyncOutput:
    """Non-blocking line output for the ranks of a multi-rank executor.

    ``Logger.set_rank`` turns it on. Each rank of a multi-rank MPI executor
    calls ``set_rank``, and a Ray executor calls it on ranks 2 and up only.
    Other processes keep blocking output unless they call
    ``Logger.enable_async_output``.

    One rank of a multi-rank executor must never block on its stdout or
    stderr: when the output relay stops draining (e.g. the single
    ``srun --output`` relay of a many-rank job backs up) the pipe fills, the
    next write blocks, and every peer rank waits for this one in its next
    collective. Writes are cut into whole lines, put on one bounded FIFO
    without blocking and written by one daemon thread, so lines of both
    streams keep their order within the process. When the queue is full a
    line is dropped and counted, and the writer reports the count once the
    stream drains again.
    """

    DEFAULT_MAX_LINES = 8192
    # How often (s) an idle writer checks whether ``close`` asked it to stop.
    _STOP_POLL = 0.05
    # A partial line longer than this is queued without waiting for its newline.
    _MAX_PARTIAL = 1 << 16

    def __init__(self, max_lines: int = DEFAULT_MAX_LINES):
        self.max_lines = max(1, max_lines)
        self.dropped = 0
        self._reported = 0
        self._partial = threading.local()
        self._closed = False
        self._start()
        _track_output(self)

    def _start_in_child(self):
        if not self._closed:
            self._start()

    def _start(self):
        # Also the fork child hook: the parent's writer thread does not exist there.
        self._queue = queue.Queue(maxsize=self.max_lines)
        self._stop = threading.Event()
        self._partial = threading.local()
        self._thread = threading.Thread(target=self._run, name="trtllm-async-output", daemon=True)
        self._thread.start()

    def put(self, stream, text: str) -> None:
        """Queue ``text`` for ``stream`` without blocking; complete lines only, unless flushed."""
        if not text:
            return
        buffers = getattr(self._partial, "buffers", None)
        if buffers is None:
            buffers = self._partial.buffers = {}
        pending = buffers.pop(id(stream), (stream, ""))[1] + text
        cut = pending.rfind("\n") + 1
        if 0 < len(pending) - cut < self._MAX_PARTIAL:
            buffers[id(stream)] = (stream, pending[cut:])
            pending = pending[:cut]
        if pending:
            self._offer(stream, pending)

    def flush_partial(self, stream=None) -> None:
        """Queue the calling thread's unterminated text for ``stream`` (all streams when None); never blocks."""
        buffers = getattr(self._partial, "buffers", None)
        if not buffers:
            return
        keys = list(buffers) if stream is None else [id(stream)]
        for key in keys:
            if key in buffers:
                target, pending = buffers.pop(key)
                self._offer(target, pending)

    def _offer(self, stream, text: str) -> None:
        if self._closed:
            self.dropped += text.count("\n") or 1
            return
        try:
            self._queue.put_nowait((stream, text))
        except queue.Full:
            self.dropped += text.count("\n") or 1

    def _run(self):
        # Returns once ``close`` set the stop event and the queue is empty, so it always exits after the stream drains.
        q, stop = self._queue, self._stop
        while True:
            try:
                item = q.get(timeout=self._STOP_POLL)
            except queue.Empty:
                if stop.is_set():
                    return
                continue
            touched = {}
            batch = 1
            try:
                while True:
                    stream, text = item
                    touched[id(stream)] = stream
                    stream.write(text)
                    try:
                        item = q.get_nowait()
                    except queue.Empty:
                        break
                    batch += 1
                dropped = self.dropped
                if dropped != self._reported and touched:
                    stream.write(
                        f"[TRT-LLM] [W] async output dropped {dropped - self._reported} lines "
                        f"(total {dropped}): the output stream was not draining\n"
                    )
                    self._reported = dropped
                for s in touched.values():
                    s.flush()
            except (OSError, ValueError):
                # A closed or broken stream loses these lines, as a blocking write would; keep writing.
                pass
            finally:
                for _ in range(batch):
                    q.task_done()

    def drain(self, timeout: float = 5.0) -> bool:
        """Wait up to ``timeout`` s until every queued line is written (atexit, tests)."""
        self.flush_partial()
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks:
            if time.monotonic() >= deadline or not self._thread.is_alive():
                return False
            time.sleep(0.001)
        return True

    def close(self, timeout: float = 5.0) -> bool:
        """Write out what is queued (up to ``timeout`` s), then stop and join the writer thread.

        Lines put after ``close`` are dropped and counted. Returns whether every line was written and the writer
        stopped. A writer blocked on a stalled stream is left behind (it is a daemon thread). It writes the lines
        still queued when the stream drains again, and then stops.
        """
        if self._closed:
            return not self._thread.is_alive()
        drained = self.drain(timeout)
        self._closed = True
        _LIVE_OUTPUTS.discard(self)
        self._stop.set()
        self._thread.join(timeout)
        return drained and not self._thread.is_alive()


class _AsyncStream:
    """File-like proxy that sends text writes of ``stream`` through an ``AsyncOutput``."""

    def __init__(self, stream, output: AsyncOutput):
        self._target = stream
        self._output = output

    def write(self, text):
        self._output.put(self._target, text)
        return len(text)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        self._output.flush_partial(self._target)

    def __getattr__(self, name):
        return getattr(self._target, name)


class Singleton(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]


class Logger(metaclass=Singleton):
    ENV_VARIABLE = "TLLM_LOG_LEVEL"
    PREFIX = "TRT-LLM"
    DEFAULT_LEVEL = "error"

    INTERNAL_ERROR = "[F]"
    ERROR = "[E]"
    WARNING = "[W]"
    INFO = "[I]"
    VERBOSE = "[V]"
    DEBUG = "[D]"

    def __init__(self):
        environ_severity = os.environ.get(self.ENV_VARIABLE)
        self._set_from_env = environ_severity is not None

        self.rank: Optional[int] = None

        min_severity = environ_severity.lower() if self._set_from_env else self.DEFAULT_LEVEL
        invalid_severity = min_severity not in severity_map
        if invalid_severity:
            min_severity = self.DEFAULT_LEVEL

        self._min_severity = min_severity
        self._logger = logging.getLogger(self.PREFIX)
        self._logger.propagate = False
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setFormatter(
            logging.Formatter(fmt="[%(asctime)s] %(message)s", datefmt="%m/%d/%Y-%H:%M:%S")
        )
        self._logger.addHandler(handler)
        self._handler = handler
        self._async_output: Optional[AsyncOutput] = None
        self._sync_streams = None

        # Parse per-module log level overrides.
        self._module_levels: Dict[str, int] = {}
        module_env = os.environ.get("TLLM_LOG_LEVEL_BY_MODULE")
        if module_env:
            self._module_levels = _parse_module_levels(module_env)

        # Set the underlying Python logger to the minimum of all configured
        # levels so that per-module overrides more verbose than the global
        # level are not silently dropped by Python's logging framework.
        global_py_level = severity_map[min_severity][0]
        if self._module_levels:
            # Map our numeric levels to Python logging levels.
            _numeric_to_py = {
                0: logging.DEBUG,
                10: logging.DEBUG,
                20: logging.INFO,
                30: logging.WARNING,
                40: logging.ERROR,
                50: logging.CRITICAL,
            }
            min_module_py = min(
                _numeric_to_py.get(v, logging.DEBUG) for v in self._module_levels.values()
            )
            self._logger.setLevel(min(global_py_level, min_module_py))
        else:
            self._logger.setLevel(global_py_level)

        self._polygraphy_logger = G_LOGGER
        if self._polygraphy_logger is not None:
            self._polygraphy_logger.module_severity = severity_map[min_severity][1]

        # For log_once
        self._appeared_keys = set()

        if invalid_severity:
            self.warning(
                f"Requested log level {environ_severity} is invalid. Using '{self.DEFAULT_LEVEL}' instead"
            )

    @property
    def _global_numeric_level(self) -> int:
        return _SEVERITY_NUMERIC.get(self._min_severity, 0)

    def is_severity_enabled(self, severity_tag: str, module: str = "") -> bool:
        """Check whether a message with *severity_tag* should be emitted.

        If *module* is non-empty and has a per-module override, that takes
        precedence over the global level.
        """
        msg_level = _SEVERITY_NUMERIC.get(_TAG_TO_LEVEL_NAME.get(severity_tag, ""), 0)
        if module and self._module_levels:
            mod_threshold = self._module_levels.get(module)
            if mod_threshold is not None:
                return msg_level >= mod_threshold
        return msg_level >= self._global_numeric_level

    def set_rank(self, rank: int):
        """Tag lines with ``rank`` and switch to non-blocking output (``AsyncOutput``)."""
        self.rank = rank
        self.enable_async_output()

    def enable_async_output(self) -> AsyncOutput:
        """Route this logger, ``sys.stdout`` and ``sys.stderr`` through one ``AsyncOutput``.

        Idempotent.
        """
        if self._async_output is not None:
            return self._async_output
        output = AsyncOutput()
        proxies = {}

        def proxy(stream):
            if stream is None or isinstance(stream, _AsyncStream):
                return stream
            if id(stream) not in proxies:
                proxies[id(stream)] = _AsyncStream(stream, output)
            return proxies[id(stream)]

        self._sync_streams = (self._handler.stream, sys.stdout, sys.stderr)
        # Plain assignment: StreamHandler.setStream flushes the old stream, which may be the blocked one.
        self._handler.stream = proxy(self._handler.stream)
        sys.stdout = proxy(sys.stdout)
        sys.stderr = proxy(sys.stderr)
        self._async_output = output
        self.info(f"Async output on: non-blocking stdout/stderr (max_lines={output.max_lines})")
        return output

    def disable_async_output(self, timeout: float = 5.0) -> None:
        """Restore the blocking streams, write out what is queued (up to ``timeout`` s) and stop the writer."""
        if self._async_output is None:
            return
        for stream in (sys.stdout, sys.stderr):
            if isinstance(stream, _AsyncStream):
                stream.flush()
        self._handler.stream, sys.stdout, sys.stderr = self._sync_streams
        self._async_output.close(timeout)
        self._async_output = None

    @property
    def async_output(self) -> Optional[AsyncOutput]:
        """The active ``AsyncOutput`` (its ``dropped`` counts lost lines), or None."""
        return self._async_output

    def _func_wrapper(self, severity):
        if severity == self.INTERNAL_ERROR:
            return self._logger.critical
        elif severity == self.ERROR:
            return self._logger.error
        elif severity == self.WARNING:
            return self._logger.warning
        elif severity == self.INFO:
            return self._logger.info
        elif severity == self.VERBOSE or severity == self.DEBUG:
            return self._logger.debug
        else:
            raise AttributeError(f"No such severity: {severity}")

    # A %-conversion specifier (not an escaped %%): %s, %d, %.3f, %(name)s...
    _PERCENT_SPEC = re.compile(
        r"%(?!%)(\([^)]*\))?[-+ #0]*(\d+|\*)?(\.(\d+|\*))?[hlL]?[diouxXeEfFgGcrsa]"
    )

    @classmethod
    def _percent_format(cls, msg) -> Optional[str]:
        """printf-style support: the formatted message, or None to space-join.

        Call sites are widely written in the stdlib-logging style
        ``logger.warning("fell back to %s", choice)``; joining used to print
        the format string literally with the argument appended.  Mirror the
        stdlib rules: a lone Mapping argument feeds ``%(name)s`` fields,
        otherwise the argument tuple is applied.  A message whose arguments do
        not match its specifiers falls back to the historical join rather
        than raising from inside a log call.
        """
        if len(msg) < 2 or not isinstance(msg[0], str):
            return None
        if cls._PERCENT_SPEC.search(msg[0]) is None:
            return None
        args = msg[1:]
        if len(args) == 1 and isinstance(args[0], Mapping):
            args = args[0]
        try:
            return msg[0] % args
        except (TypeError, ValueError, KeyError):
            return None

    def log(self, severity, *msg):
        # Without per-module levels the caller's module only matters for an emitted message;
        # a filtered one returns before the stack walk.
        if not self._module_levels and not self.is_severity_enabled(severity):
            return
        module = _get_caller_module()
        if not self.is_severity_enabled(severity, module):
            return
        parts = [f"[{self.PREFIX}]"]
        parts.append(severity)
        module_rank = ""
        if module:
            module_rank += f"[{_format_module(module)}]"
        if self.rank is not None:
            module_rank += f"[RANK {self.rank}]"
        if module_rank:
            parts.append(module_rank)
        formatted = self._percent_format(msg)
        if formatted is not None:
            parts.append(formatted)
        else:
            parts.extend(map(str, msg))
        self._func_wrapper(severity)(" ".join(parts))

    def log_once(self, severity, *msg, key):
        assert key is not None, "key is required for log_once"
        if key not in self._appeared_keys:
            self._appeared_keys.add(key)
            self.log(severity, *msg)

    def critical(self, *msg):
        self.log(self.INTERNAL_ERROR, *msg)

    def critical_once(self, *msg, key):
        self.log_once(self.INTERNAL_ERROR, *msg, key=key)

    fatal = critical
    fatal_once = critical_once

    def error(self, *msg):
        self.log(self.ERROR, *msg)

    def error_once(self, *msg, key):
        self.log_once(self.ERROR, *msg, key=key)

    def warning(self, *msg):
        self.log(self.WARNING, *msg)

    def warning_once(self, *msg, key):
        self.log_once(self.WARNING, *msg, key=key)

    def info(self, *msg):
        self.log(self.INFO, *msg)

    def info_once(self, *msg, key):
        self.log_once(self.INFO, *msg, key=key)

    def debug(self, *msg):
        self.log(self.VERBOSE, *msg)

    def debug_once(self, *msg, key):
        self.log_once(self.VERBOSE, *msg, key=key)

    def is_debug_enabled(self) -> bool:
        """Whether a ``debug()`` call from the caller's module would be emitted.

        Guards debug messages whose *arguments* are expensive to build, so that
        the guard and the emission agree on one predicate. Comparing
        ``logger.level`` against the literal ``"debug"`` does not: ``verbose``
        and ``trace`` are at least as verbose, and a per-module
        ``TLLM_LOG_LEVEL_BY_MODULE`` override can enable or disable the
        caller's module independently of the global level.
        """
        if not self._module_levels:
            return self.is_severity_enabled(self.VERBOSE)
        return self.is_severity_enabled(self.VERBOSE, _get_caller_module())

    @property
    def level(self) -> str:
        return self._min_severity

    @property
    def python_logger(self) -> logging.Logger:
        """The standard-library logger every record goes through, e.g. to add a filter."""
        return self._logger

    def set_level(self, min_severity):
        if self._set_from_env:
            self.warning(
                f"Logger level already set from environment. Discard new verbosity: {min_severity}"
            )
            return
        self._min_severity = min_severity
        self._logger.setLevel(severity_map[min_severity][0])
        if self._polygraphy_logger is not None:
            self._polygraphy_logger.module_severity = severity_map[min_severity][1]


severity_map = {
    # [0] Python logging level; [1] polygraphy level (appended below when
    # polygraphy is installed).
    "internal_error": [logging.CRITICAL],
    "error": [logging.ERROR],
    "warning": [logging.WARNING],
    "info": [logging.INFO],
    "verbose": [logging.DEBUG],
    "debug": [logging.DEBUG],
    "trace": [logging.DEBUG],
}

if G_LOGGER is not None:
    g_logger_severity_map = {
        "internal_error": G_LOGGER.CRITICAL,
        "error": G_LOGGER.ERROR,
        "warning": G_LOGGER.WARNING,
        "info": G_LOGGER.INFO,
        "verbose": G_LOGGER.SUPER_VERBOSE,
        "debug": G_LOGGER.SUPER_VERBOSE,
        "trace": G_LOGGER.SUPER_VERBOSE,
    }
    for key, value in g_logger_severity_map.items():
        severity_map[key].append(value)

logger = Logger()


def set_level(min_severity):
    logger.set_level(min_severity)
