# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Function/class-level per-test coverage tracker via sys.monitoring PY_START (Python 3.12+)."""

from __future__ import annotations

import configparser
import contextlib
import os
import secrets
import socket
import sys
import threading
from fnmatch import fnmatchcase
from pathlib import Path
from types import CodeType, FunctionType
from typing import Iterable, Mapping, Optional

from cbts.coverage.collection.compact_db import canonicalize_path, write_leaf_database
from cbts.coverage.collection.native_runtime import (
    NATIVE_PORTAL_SENTINEL,
    install_native_runtime_probes,
    portal_tracker,
    record_c_call_event,
    scan_loaded_native_modules,
)

_MON = getattr(sys, "monitoring", None)
_DEFAULT_TOOL_ID = int(os.environ.get("CBTS_PYSTART_TOOL_ID", "4"))
REPOSITORY_ROOT = str(Path(__file__).resolve().parents[6])

# (process_uid, context, kind, reason) nobody can vouch for.
Taint = tuple[str, str, str, str]


def read_source_config(path: str | os.PathLike[str] | None = None) -> configparser.ConfigParser:
    """Read collection settings with the checkout path resolved in this process."""
    config = configparser.ConfigParser(defaults={"repository_root": REPOSITORY_ROOT})
    with open(path or Path(__file__).with_name("coveragerc.template"), encoding="utf-8") as stream:
        config.read_file(stream)
    return config


class PyStartTracker:
    """Per-process tracker; one SQLite data file per process, merged (unioned) downstream."""

    def __init__(
        self,
        source_roots: Iterable[str],
        data_dir: str,
        stage: str = "stage",
        tool_id: int = _DEFAULT_TOOL_ID,
        *,
        repository_root: Optional[str] = None,
        include: Iterable[str] = (),
        sync_env_test_id: bool = False,
    ) -> None:
        self.source_roots = tuple(os.path.realpath(p).rstrip("/") + "/" for p in source_roots if p)
        self.repository_root = os.path.realpath(repository_root) if repository_root else None
        self._repo_prefix = (self.repository_root or REPOSITORY_ROOT).rstrip("/") + "/"
        self.include = tuple(include)
        self.data_dir = data_dir
        self.stage = stage
        self.tool_id = tool_id
        self._sync_env_test_id = sync_env_test_id
        self._init_pid = os.getpid()
        self._ctx_lock = threading.RLock()
        self._save_lock = threading.Lock()  # serialize periodic-thread and atexit saves
        self._ctx: str = os.environ.get("CBTS_TEST_ID", "") or ""
        self._data: dict[str, set[tuple[str, str]]] = {}  # context -> set((filename, qualname))
        self._outcomes: dict[str, str] = {}  # context -> pytest outcome (outer pytest only)
        self._taints: set[Taint] = set()
        self._diagnostics: dict[str, dict[str, str]] = {}  # process_uid -> {key: value}
        # co_filename -> absolute source path, or "" if excluded.
        self._source_files: dict[str, str] = {}
        # co_filename -> True when CALL events at `(code, offset)` should remain enabled.
        self._call_site_keep: dict[str, bool] = {}
        self._active = False
        self._was_started = False
        self._finalized = False
        self._suffix = ""
        self._new_suffix()

    def _check_fork(self) -> None:
        cur_pid = os.getpid()
        if cur_pid != self._init_pid:
            self._init_pid = cur_pid
            self._ctx_lock = threading.RLock()
            self._save_lock = threading.Lock()
            self._data = {}
            self._outcomes = {}
            self._taints = set()
            self._diagnostics = {}
            self._finalized = False
            portal_tracker.reset_after_fork()

    @property
    def process_uid(self) -> str:
        """Identity of this process's leaf database, stable for its lifetime."""
        return f"{self.stage}/{self._suffix}.pid{os.getpid()}"

    @property
    def available(self) -> bool:
        return _MON is not None and bool(self.source_roots)

    def _new_suffix(self) -> None:
        # No pid here: save() adds the live pid, so a forked child writes to a distinct file without
        # an os.register_at_fork handler (which is unsafe to run in an MPI/UCX/Ray process's fork).
        self._suffix = f"{socket.gethostname()}.X{secrets.token_urlsafe(6)}"

    def _in_source(self, filename: str) -> bool:
        if not filename or filename[0] == "<" or not filename.endswith(".py"):
            return False
        absolute = os.path.realpath(filename)
        if not absolute.startswith(self.source_roots):
            return False
        relative = canonicalize_path(absolute, self.repository_root)
        return not self.include or any(fnmatchcase(relative, pattern) for pattern in self.include)

    # Skip synthetic genexpr / lambda frames. See COLLECTION.md §5.1 for detail.
    _SKIP_QUALNAMES = frozenset(("<genexpr>", "<lambda>"))
    # Standard-library generic callback forwarders (`loop.call_soon(cpp_fn)`, thread pools, partial)
    # stay enabled so C++ bound methods invoked through event loops or executors are still recorded.
    _STDLIB_CALLBACK_DISPATCH_SUFFIXES = (
        "/asyncio/events.py",
        "/concurrent/futures/thread.py",
        "/functools.py",
    )

    def _keep_call_site(self, filename: str) -> bool:
        if not filename:
            return False
        if filename in ("<string>", "<stdin>"):
            return True
        if filename[0] == "<":
            return False
        absolute = os.path.realpath(filename)
        if absolute.startswith(self.source_roots) or absolute.startswith(self._repo_prefix):
            return True
        norm = absolute.replace("\\", "/")
        if norm.endswith(self._STDLIB_CALLBACK_DISPATCH_SUFFIXES):
            return True
        if "/site-packages/" in norm or "/dist-packages/" in norm or "/lib/python" in norm:
            return False
        return True

    def _on_py_start(self, code: CodeType, offset: int):
        # A tracker fault must never propagate into monitored host code.
        with contextlib.suppress(Exception):
            if os.getpid() != self._init_pid:
                self._check_fork()
            filename = code.co_filename
            fn = self._source_files.get(filename)
            if fn is None:
                fn = self._source_files[filename] = (
                    os.path.realpath(filename) if self._in_source(filename) else ""
                )
            if fn:
                qual = code.co_qualname
                if qual.rpartition(".")[2] not in self._SKIP_QUALNAMES:
                    with self._ctx_lock:
                        self._data.setdefault(self._ctx, set()).add((fn, qual))
        # Disable this code object's PY_START (for this tool) until the next test's restart_events().
        return _MON.DISABLE

    def _on_py_call(self, code: CodeType, offset: int, fn: object, arg0: object):
        if type(fn) is not FunctionType:
            if os.getpid() != self._init_pid:
                self._check_fork()
            record_c_call_event(fn, arg0)
        # Keep `CALL` active for repository/wheel/test frames and stdlib callback dispatchers so
        # polymorphic call sites (`for cb in ...: cb()`) never mute C-extension callables, while
        # returning `_MON.DISABLE` on third-party `site-packages` (e.g. `uvicorn`/`fastapi`/`pydantic`)
        # and internal stdlib frames so high-QPS serving loops run at native Python throughput.
        filename = code.co_filename
        keep = self._call_site_keep.get(filename)
        if keep is None:
            keep = self._call_site_keep[filename] = self._keep_call_site(filename)
        return None if keep else _MON.DISABLE

    def start(self) -> bool:
        self._check_fork()
        if not self.available:
            return False
        try:
            _MON.use_tool_id(self.tool_id, "cbts-pystart")
        except ValueError:
            return False
        try:
            events = _MON.events.PY_START
            _MON.register_callback(self.tool_id, _MON.events.PY_START, self._on_py_start)
            call_ev = getattr(_MON.events, "CALL", 0)
            if call_ev:
                _MON.register_callback(self.tool_id, call_ev, self._on_py_call)
                events |= call_ev
            _MON.set_events(self.tool_id, events)
        except Exception:
            with contextlib.suppress(Exception):
                _MON.free_tool_id(self.tool_id)
            return False
        with self._ctx_lock:
            self._active = True
            self._was_started = True
            self._finalized = False
        if self.data_dir:
            os.environ.setdefault("CBTS_NATIVE_SPOOL_DIR", self.data_dir)
        with contextlib.suppress(Exception):
            install_native_runtime_probes(self.source_roots)
        return True

    def _flush_native_portals_locked(self) -> None:
        try:
            hits, had_overflow = portal_tracker.drain_with_status()
            if self._ctx:
                sticky = portal_tracker.sticky_portals()
                if sticky:
                    hits = hits | sticky
            if hits:
                bucket = self._data.setdefault(self._ctx, set())
                for h in hits:
                    if isinstance(h, str) and h:
                        bucket.add((NATIVE_PORTAL_SENTINEL, h))
            if had_overflow:
                # Stage-scope (`nodeid=""`) because an overflowed stream/graph table in one test
                # could under-record a graph replayed in a later test of the same stage.
                self.note_taint(None, "", "incomplete", "native_cuda_hook_overflow")
            for fail_reason in portal_tracker.latched_drain_failures():
                self.note_taint(None, "", "incomplete", fail_reason)
        except Exception:
            with contextlib.suppress(Exception):
                portal_tracker.note_drain_failure("native_portal_flush_failed")
                self.note_taint(None, "", "incomplete", "native_portal_flush_failed")

    def _flush_native_portals(self) -> None:
        self._check_fork()
        with self._ctx_lock:
            self._flush_native_portals_locked()

    def _sync_env_id_locked(self, nodeid: str) -> None:
        if not self._sync_env_test_id:
            return
        if nodeid:
            os.environ["CBTS_TEST_ID"] = nodeid
        else:
            os.environ.pop("CBTS_TEST_ID", None)

    def switch_test_context(self, nodeid: Optional[str]) -> None:
        self._check_fork()
        new_ctx = nodeid or ""
        with self._ctx_lock:
            if self._finalized:
                return
            is_active = self._active
            if is_active:
                self._flush_native_portals_locked()
            self._ctx = new_ctx
            self._sync_env_id_locked(new_ctx)
        if is_active:
            # Guard native module discovery and Python event restart independently so a broken
            # lazy module or `Path` `__file__` never skips `_MON.restart_events()`.
            with contextlib.suppress(Exception):
                scan_loaded_native_modules()
            with contextlib.suppress(Exception):
                _MON.restart_events()

    def record_outcome(self, nodeid: Optional[str], outcome: str) -> None:
        """Record a test's pytest outcome (passed/failed/skipped) for the completeness signal."""
        self._check_fork()
        with self._ctx_lock:
            self._outcomes[nodeid or ""] = outcome

    def note_taint(
        self, process_uid: Optional[str], nodeid: Optional[str], kind: str, reason: str
    ) -> None:
        """Record that a process's coverage for a test cannot be vouched for.

        ``process_uid=None`` means this process: the one that owns the context channel
        also records taints about the subscribers it lost, so a taint always names whose
        rows are in doubt, and an empty string (an unidentified subscriber) must not be
        conflated with "this process" -- only ``None`` substitutes ``self.process_uid``.
        """
        self._check_fork()
        with self._ctx_lock:
            self._taints.add(
                (
                    self.process_uid if process_uid is None else process_uid,
                    nodeid or "",
                    kind,
                    reason,
                )
            )

    def note_process_diagnostic(self, process_uid: str, facts: Mapping[str, str]) -> None:
        """Record arbitrary ``{key: value}`` facts about another process."""
        self._check_fork()
        if process_uid and facts:
            with self._ctx_lock:
                self._diagnostics.setdefault(process_uid, {}).update(facts)

    def _record_final_native_diagnostics_locked(self) -> None:
        if portal_tracker._forked_child and not self._was_started:
            return
        facts = {
            "cbts_native_final": "1",
            "cbts_cuda_probe": "1" if portal_tracker.cuda_probe_ready() else "0",
            "cbts_torch_probe": "1" if portal_tracker.torch_probe_ready() else "0",
            "cbts_cuda_dlsym": "1" if portal_tracker.cuda_has_dlsym_interposer() else "0",
        }
        self._diagnostics.setdefault(self.process_uid, {}).update(facts)

    def save(self, *, final: bool = False) -> Optional[str]:
        # Hold `_save_lock` from snapshot through atomic replacement, while releasing `_ctx_lock`
        # before SQLite I/O so monitoring callbacks never wait on disk writes.
        self._check_fork()
        with self._save_lock:
            with self._ctx_lock:
                if self._active:
                    self._flush_native_portals_locked()
                is_final_commit = final or (self._was_started and not self._active)
                if is_final_commit:
                    self._record_final_native_diagnostics_locked()
                if final:
                    self._finalized = True
                touches = {context: set(symbols) for context, symbols in self._data.items()}
                outcomes = dict(self._outcomes)
                taints = set(self._taints)
                diagnostics = {uid: dict(facts) for uid, facts in self._diagnostics.items()}
                process_uid = self.process_uid

            if not touches and not outcomes and not taints and not diagnostics:
                return None

            os.makedirs(self.data_dir, exist_ok=True)
            path = os.path.join(
                self.data_dir, f".cbtscov.{self.stage}.{self._suffix}.pid{os.getpid()}.sqlite"
            )
            # Keep in-progress files outside the .cbtscov.* input namespace. A report or archive
            # running concurrently must only ever discover the atomically published final path.
            tmp = os.path.join(self.data_dir, f".tmp-{os.path.basename(path)}")
            if os.path.exists(tmp):
                os.remove(tmp)
            write_leaf_database(
                tmp,
                stage=self.stage,
                process_uid=process_uid,
                touches=touches,
                outcomes=outcomes,
                taints=taints,
                diagnostics=diagnostics,
                repository_root=self.repository_root,
            )
            os.replace(tmp, path)
            return path

    def stop(self) -> None:
        self._check_fork()
        with self._ctx_lock:
            if self._sync_env_test_id:
                os.environ.pop("CBTS_TEST_ID", None)
            if not self._active:
                return
            self._active = False
        with contextlib.suppress(Exception):
            _MON.set_events(self.tool_id, 0)
            _MON.free_tool_id(self.tool_id)
