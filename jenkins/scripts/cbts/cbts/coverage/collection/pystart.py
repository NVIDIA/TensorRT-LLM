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

import atexit
import configparser
import contextlib
import json
import os
import secrets
import socket
import sys
import sysconfig
import threading
import weakref
from fnmatch import fnmatchcase
from pathlib import Path
from types import CodeType, FunctionType
from typing import Iterable, Mapping, Optional

from cbts.coverage.collection.compact_db import (
    _INSTALLED_RE,
    canonicalize_path,
    write_leaf_database,
)
from cbts.coverage.collection.native_runtime import (
    NATIVE_PORTAL_SENTINEL,
    _wheel_matches,
    clear_roster_ticket,
    install_native_runtime_probes,
    is_native_collection_enabled,
    issue_roster_ticket,
    portal_tracker,
    promote_roster_ticket_stage_wide,
    record_c_call_event,
    scan_loaded_native_modules,
    strip_own_cuda_hook_preload,
)

_MON = getattr(sys, "monitoring", None)
_DEFAULT_TOOL_ID = int(os.environ.get("CBTS_PYSTART_TOOL_ID", "4"))
_FORK_GEN = 0
_NATIVE_OWNER_LOCK = threading.Lock()
_CBTS_OWN_SCRIPTS_PREFIX = os.path.realpath(str(Path(__file__).resolve().parents[3])) + os.sep
_NATIVE_OWNER_STATE: tuple[int, int, int] = (-1, -1, 0)
_LIVE_TRACKERS: weakref.WeakSet[PyStartTracker] = weakref.WeakSet()


def _on_after_fork_in_child() -> None:
    global _FORK_GEN, _NATIVE_OWNER_LOCK, _NATIVE_OWNER_STATE
    next_gen = _FORK_GEN + 1
    for trk in list(_LIVE_TRACKERS):
        was_owner = bool(getattr(trk, "_owns_native", False))
        trk._inherited_native_owner = was_owner
        trk._ctx_lock = threading.RLock()
        trk._save_lock = threading.Lock()
    _NATIVE_OWNER_LOCK = threading.Lock()
    _NATIVE_OWNER_STATE = (-1, -1, 0)
    _FORK_GEN = next_gen


def _notify_fork_child_portal() -> None:
    for trk in list(_LIVE_TRACKERS):
        trk._check_fork()
        if trk._is_fork_child and trk._inherited_native_owner and not trk._fork_child_observed:
            with trk._ctx_lock:
                trk._ensure_fork_child_ticket_locked()


portal_tracker.set_fork_child_record_hook(_notify_fork_child_portal)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_on_after_fork_in_child)
REPOSITORY_ROOT = str(Path(__file__).resolve().parents[6])
_SYSCONFIG_SITE_PREFIXES = tuple(
    dict.fromkeys(
        os.path.realpath(p).rstrip("/") + "/"
        for k in ("purelib", "platlib")
        if (p := sysconfig.get_paths().get(k))
    )
)
_STDLIB_PREFIX = (
    os.path.realpath(_sp).rstrip("/") + "/" if (_sp := sysconfig.get_path("stdlib")) else ""
)

Taint = tuple[str, str, str, str]


def read_source_config(path: str | os.PathLike[str] | None = None) -> configparser.ConfigParser:
    """Read collection settings with the checkout path resolved in this process."""
    config = configparser.ConfigParser(defaults={"repository_root": REPOSITORY_ROOT})
    with open(path or Path(__file__).with_name("coveragerc.template"), encoding="utf-8") as stream:
        config.read_file(stream)
    return config


class PyStartTracker:
    """Per-process tracker; one SQLite data file per process, merged (unioned) downstream."""

    _SKIP_QUALNAMES = frozenset(("<genexpr>", "<lambda>"))
    _RUNNER_SITE_SEGMENTS = ("/_pytest/", "/pluggy/")

    def __init__(
        self,
        source_roots: Iterable[str],
        data_dir: str,
        stage: str = "stage",
        tool_id: int = _DEFAULT_TOOL_ID,
        *,
        repository_root: Optional[str] = None,
        include: Iterable[str] = (),
        process_role: str = "",
        sync_env_test_id: bool = False,
    ) -> None:
        self.source_roots = tuple(os.path.realpath(p).rstrip("/") + "/" for p in source_roots if p)
        self.repository_root = os.path.realpath(repository_root) if repository_root else None
        self._repo_prefix = (self.repository_root or REPOSITORY_ROOT).rstrip("/") + "/"
        self.include = tuple(include)
        self.data_dir, self.stage, self.tool_id = data_dir, stage, tool_id
        self.process_role = process_role
        self._sync_env_test_id = sync_env_test_id
        self._init_pid = os.getpid()
        self._fork_gen = _FORK_GEN
        self._ctx: str = os.environ.get("CBTS_TEST_ID", "") or ""
        self._source_files: dict[str, str] = {}
        self._file_inst_raw: dict[str, str] = {}
        self._file_in_repo: set[str] = set()
        self._call_site_keep: dict[str, int] = {}
        self._active = self._was_started = False
        self._inherited_native_owner = False
        self._is_fork_child = False
        self._fork_child_observed = False
        self._suffix = ""
        self._reset_proc_state()
        self._new_suffix()
        _LIVE_TRACKERS.add(self)

    def _reset_proc_state(self, *, in_fork_child: bool = False) -> None:
        if not in_fork_child:
            self._ctx_lock = threading.RLock()
            self._save_lock = threading.Lock()
        self._data: dict[str, set[tuple[str, str]]] = {}
        self._outcomes: dict[str, str] = {}
        self._taints: set[Taint] = set()
        self._diagnostics: dict[str, dict[str, str]] = {}
        self._finalized = self._set_spool_env = self._post_stop_unnamed = False
        self._owns_native = bool(in_fork_child and getattr(self, "_inherited_native_owner", False))
        self._atexit_registered = self._torch_missed_while_active = False
        self._roster_ticket = ""
        self._roster_init_ctx = ""
        self._revision = 0
        self._saved_revision = -1
        self._saved_pid: Optional[int] = None
        self._saved_path: Optional[str] = None
        self._saved_final_rev: int = -1
        self._saw_installed_file: str = ""
        self._saw_checkout_touch: bool = False

    def _check_fork(self) -> None:
        if self._fork_gen != _FORK_GEN:
            self._fork_gen = _FORK_GEN
            self._init_pid = os.getpid()
            self._is_fork_child = True
            self._fork_child_observed = False
            self._ctx = ""
            self._reset_proc_state(in_fork_child=True)
            portal_tracker.reset_after_fork()
            if self._active and not self._atexit_registered:
                self._atexit_registered = True
                atexit.register(self._atexit_flush_final)

    def _ensure_fork_child_ticket_locked(self) -> None:
        global _NATIVE_OWNER_STATE
        if not self._is_fork_child or self._fork_child_observed:
            return
        self._fork_child_observed = True
        self._was_started = True
        if self._owns_native:
            cur_pid = os.getpid()
            with _NATIVE_OWNER_LOCK:
                o_pid, o_gen, o_id = _NATIVE_OWNER_STATE
                if (o_pid, o_gen) != (cur_pid, _FORK_GEN) or o_id in (0, id(self)):
                    _NATIVE_OWNER_STATE = (cur_pid, _FORK_GEN, id(self))
                else:
                    self._owns_native = False
        if self._owns_native and not self._roster_ticket:
            self._roster_ticket = issue_roster_ticket(
                self.stage,
                default_dir=self.data_dir or os.environ.get("CBTS_NATIVE_SPOOL_DIR", ""),
                init_test="",
                process_uid=self.process_uid,
            )
        if not self._ctx:
            self._taints.add((self.process_uid, "", "attribution", "not_subscribed"))
            self._revision += 1
        if not self._atexit_registered:
            self._atexit_registered = True
            atexit.register(self._atexit_flush_final)

    @property
    def process_uid(self) -> str:
        """Identity of this process's leaf database, stable for its lifetime."""
        role = f"{self.process_role}/" if self.process_role else ""
        return f"{self.stage}/{role}{self._suffix}.pid{os.getpid()}"

    @property
    def available(self) -> bool:
        return _MON is not None and bool(self.source_roots)

    @property
    def active(self) -> bool:
        return self._active

    def has_touches(self, nodeid: str) -> bool:
        """Return whether this process entered Python source code for the current test."""
        self._check_fork()
        with self._ctx_lock:
            return any(f != NATIVE_PORTAL_SENTINEL for f, _ in self._data.get(nodeid, ()))

    def note_rank_flush(
        self,
        nodeid: str,
        token: str,
        *,
        expected_ranks: Optional[list[int]] = None,
        scope: str = "",
    ) -> None:
        """Publish flush provenance alongside the data it acknowledges."""
        self.note_process_diagnostic(
            self.process_uid,
            {
                f"multi_node_flush:{token}": json.dumps(
                    {
                        "stage": self.stage,
                        "test": nodeid.removeprefix(f"{self.stage}/"),
                        "token": token,
                        "touched": self.has_touches(nodeid),
                        **(
                            {"expected_ranks": expected_ranks} if expected_ranks is not None else {}
                        ),
                        **({"scope": scope} if scope else {}),
                    }
                )
            },
        )

    def _new_suffix(self) -> None:
        self._suffix = f"{socket.gethostname()}.X{secrets.token_urlsafe(6)}"

    def _resolve_source_file(self, filename: str) -> str:
        if not filename or filename[0] == "<" or not filename.endswith(".py"):
            return ""
        absolute = os.path.realpath(filename)
        if not absolute.startswith(self.source_roots):
            return ""
        relative = canonicalize_path(absolute, self.repository_root)
        if self.include and not any(fnmatchcase(relative, pattern) for pattern in self.include):
            return ""
        if _INSTALLED_RE.search(filename.replace("\\", "/")) or _INSTALLED_RE.search(
            absolute.replace("\\", "/")
        ):
            self._file_inst_raw[filename] = filename
        elif absolute.startswith(self._repo_prefix):
            self._file_in_repo.add(filename)
        return relative

    def _in_source(self, filename: str) -> bool:
        return bool(self._resolve_source_file(filename))

    in_source = _in_source

    def _classify_call_site(self, filename: str) -> int:
        """Return 0 (synthetic internal frame: disable if non-portal) or 1/2 (keep armed)."""
        if not filename:
            return 0
        if filename in ("<string>", "<stdin>"):
            return 1
        if filename[0] == "<":
            return 0
        absolute = os.path.realpath(filename)
        if absolute.startswith(_CBTS_OWN_SCRIPTS_PREFIX):
            return 0
        if absolute.startswith(self.source_roots) or absolute.startswith(self._repo_prefix):
            return 1
        norm = absolute.replace("\\", "/")
        if (
            _STDLIB_PREFIX
            and absolute.startswith(_STDLIB_PREFIX)
            and not (
                absolute.startswith(_SYSCONFIG_SITE_PREFIXES)
                or "/site-packages/" in norm
                or "/dist-packages/" in norm
            )
        ):
            return 2
        if (
            absolute.startswith(_SYSCONFIG_SITE_PREFIXES)
            or "/site-packages/" in norm
            or "/dist-packages/" in norm
        ):
            return 1 if any(seg in norm for seg in self._RUNNER_SITE_SEGMENTS) else 2
        if "/lib/python" in norm:
            return 2
        return 1

    def _on_py_start(self, code: CodeType, offset: int):
        with contextlib.suppress(Exception):
            if self._fork_gen != _FORK_GEN:
                self._check_fork()
            filename = code.co_filename
            if (fn := self._source_files.get(filename)) is None:
                fn = self._source_files[filename] = self._resolve_source_file(filename)
            if fn and (qual := code.co_qualname).rpartition(".")[2] not in self._SKIP_QUALNAMES:
                inst_f = self._file_inst_raw.get(filename, "")
                in_repo_f = not inst_f and filename in self._file_in_repo
                with self._ctx_lock:
                    self._ensure_fork_child_ticket_locked()
                    if inst_f and not self._saw_installed_file:
                        self._saw_installed_file = inst_f
                    elif in_repo_f:
                        self._saw_checkout_touch = True
                    eff_ctx = "" if self._post_stop_unnamed else self._ctx
                    bucket = self._data.setdefault(eff_ctx, set())
                    prev_len = len(bucket)
                    bucket.add((fn, qual))
                    if len(bucket) != prev_len:
                        self._revision += 1
        return _MON.DISABLE

    def _on_py_call(self, code: CodeType, offset: int, fn: object, arg0: object):
        _ = offset
        if not self._active:
            return None
        if sys.meta_path is None:
            return _MON.DISABLE
        try:
            c_keep = False
            if type(fn) is not FunctionType:
                if self._fork_gen != _FORK_GEN:
                    self._check_fork()
                if self._is_fork_child and not self._owns_native:
                    c_keep = False
                else:
                    c_keep = record_c_call_event(fn, arg0)
                    if c_keep and self._is_fork_child and not self._fork_child_observed:
                        with self._ctx_lock:
                            self._ensure_fork_child_ticket_locked()
            filename = code.co_filename
            if (mode := self._call_site_keep.get(filename)) is None:
                mode = self._call_site_keep[filename] = self._classify_call_site(filename)
            # Keep repo (`mode == 1`) and stdlib/site-packages (`mode == 2`, polymorphic higher-order
            # callback safety per #27/#42/#89) CALL offsets armed; disable synthetic internal frames (`mode == 0`).
            return _MON.DISABLE if (mode == 0 and not c_keep) else None
        except Exception:
            return None

    def _atexit_flush_final(self) -> None:
        with contextlib.suppress(Exception):
            self._check_fork()
            if (
                self._is_fork_child
                and self._inherited_native_owner
                and not self._fork_child_observed
                and (
                    portal_tracker._hits
                    or portal_tracker._sticky_portals
                    or portal_tracker._latched_drain_failures
                )
            ):
                with self._ctx_lock:
                    self._ensure_fork_child_ticket_locked()
            if (
                (self._owns_native or self._fork_child_observed)
                and self._was_started
                and os.getpid() == self._init_pid
            ):
                with self._ctx_lock:
                    if (self._owns_native or self._fork_child_observed) and (
                        self._active or self._was_started
                    ):
                        self._flush_native_portals_locked(
                            check_unrecovered_probes=self._owns_native, bump_epoch=bool(self._ctx)
                        )
                    self._post_stop_unnamed = True
                self.save(final=True, only_if_dirty=True)

    def start(self) -> bool:
        global _NATIVE_OWNER_STATE
        self._check_fork()
        explicit_native_off = os.environ.get("CBTS_NATIVE_COLLECTION_FLAG", "").strip().lower() in (
            "0",
            "false",
            "no",
            "off",
        )
        if explicit_native_off:
            os.environ["CBTS_DISABLE_CUDA_HOOK"] = "1"
            portal_tracker.disable_cuda_in_process()
            if "LD_PRELOAD" in os.environ:
                stripped_p = strip_own_cuda_hook_preload(os.environ["LD_PRELOAD"])
                if stripped_p:
                    os.environ["LD_PRELOAD"] = stripped_p
                else:
                    os.environ.pop("LD_PRELOAD", None)
        if not self.available:
            return False
        exp_c = (os.environ.get("CBTS_EXPECTED_COMMIT") or "").strip() or None
        eff_stage = self.stage or os.environ.get("CBTS_STAGE", "")
        native_ok = (
            is_native_collection_enabled(eff_stage)
            and os.environ.get("CBTS_EXTERNAL_WHEEL", "").lower() != "true"
            and (exp_c is None or _wheel_matches(exp_c))
        )
        cur_pid = os.getpid()
        prev_owner_state = _NATIVE_OWNER_STATE
        handoff_from: Optional[PyStartTracker] = None
        owns_native = False
        if native_ok and not (self._is_fork_child and not self._inherited_native_owner):
            with _NATIVE_OWNER_LOCK:
                prev_owner_state = _NATIVE_OWNER_STATE
                o_pid, o_gen, o_id = prev_owner_state
                if (o_pid, o_gen) != (cur_pid, _FORK_GEN) or o_id in (0, id(self)):
                    _NATIVE_OWNER_STATE = (cur_pid, _FORK_GEN, id(self))
                    owns_native = True
                else:
                    holder = next((t for t in list(_LIVE_TRACKERS) if id(t) == o_id), None)
                    if holder is not None and getattr(holder, "_is_fork_child", False):
                        _NATIVE_OWNER_STATE = (cur_pid, _FORK_GEN, id(self))
                        owns_native = True
                        handoff_from = holder
        try:
            _MON.use_tool_id(self.tool_id, "cbts-pystart")
        except ValueError:
            if owns_native:
                with _NATIVE_OWNER_LOCK:
                    if _NATIVE_OWNER_STATE == (cur_pid, _FORK_GEN, id(self)):
                        _NATIVE_OWNER_STATE = prev_owner_state
            return False
        try:
            events = _MON.events.PY_START
            _MON.register_callback(self.tool_id, _MON.events.PY_START, self._on_py_start)
            if owns_native and (call_ev := getattr(_MON.events, "CALL", 0)):
                _MON.register_callback(self.tool_id, call_ev, self._on_py_call)
                events |= call_ev
            _MON.set_events(self.tool_id, events)
        except Exception:
            if owns_native:
                with _NATIVE_OWNER_LOCK:
                    if _NATIVE_OWNER_STATE == (cur_pid, _FORK_GEN, id(self)):
                        _NATIVE_OWNER_STATE = prev_owner_state
            with contextlib.suppress(Exception):
                _MON.free_tool_id(self.tool_id)
            return False
        if handoff_from is not None:
            with handoff_from._ctx_lock:
                handoff_from._owns_native = False
                if handoff_from._roster_ticket:
                    clear_roster_ticket(handoff_from._roster_ticket)
                    handoff_from._roster_ticket = ""
        with self._ctx_lock:
            self._is_fork_child = False
            self._post_stop_unnamed = False
            self._active = self._was_started = True
            self._finalized = False
            self._native_eligible = owns_native
            self._owns_native = owns_native
            self._set_stage_env = False
            if owns_native and self.stage and "CBTS_STAGE" not in os.environ:
                os.environ["CBTS_STAGE"] = self.stage
                self._set_stage_env = True
            if owns_native and self.data_dir and "CBTS_NATIVE_SPOOL_DIR" not in os.environ:
                os.environ["CBTS_NATIVE_SPOOL_DIR"] = self.data_dir
                self._set_spool_env = True
            if owns_native:
                has_stage_taint = any(t[1] == "" for t in self._taints)
                init_t = "" if has_stage_taint else self._ctx
                self._roster_init_ctx = init_t
                portal_tracker.set_process_uid(self.process_uid)
                self._roster_ticket = issue_roster_ticket(
                    self.stage,
                    default_dir=self.data_dir or os.environ.get("CBTS_NATIVE_SPOOL_DIR", ""),
                    init_test=init_t,
                    process_uid=self.process_uid,
                )
                if not self._atexit_registered:
                    self._atexit_registered = True
                    atexit.register(self._atexit_flush_final)
            elif native_ok:
                self._diagnostics.setdefault(self.process_uid, {})["cbts_aux_tracker"] = "1"
                self._revision += 1
        if owns_native:
            with contextlib.suppress(Exception):
                install_native_runtime_probes(self.source_roots)
        return True

    def _flush_native_portals_locked(
        self, *, check_unrecovered_probes: bool = False, bump_epoch: bool = False
    ) -> None:
        if not getattr(self, "_owns_native", False):
            return
        with _NATIVE_OWNER_LOCK:
            if _NATIVE_OWNER_STATE not in ((os.getpid(), _FORK_GEN, id(self)), (-1, -1, 0)):
                return
        try:
            eff_ctx = "" if self._post_stop_unnamed else self._ctx
            hits, had_overflow, had_loss = portal_tracker.drain_with_flags(bump_epoch=bump_epoch)
            if eff_ctx and (sticky := portal_tracker.sticky_portals()):
                hits = hits | sticky
            if hits:
                bucket = self._data.setdefault(eff_ctx, set())
                prev_len = len(bucket)
                bucket.update((NATIVE_PORTAL_SENTINEL, h) for h in hits if isinstance(h, str) and h)
                if len(bucket) != prev_len:
                    self._revision += 1
            if had_overflow:
                self.note_taint(None, "", "incomplete", "native_cuda_hook_overflow")
            if had_loss:
                self.note_taint(None, eff_ctx or "", "incomplete", "native_cuda_graph_loss")
            if (
                self._ctx or check_unrecovered_probes
            ) and portal_tracker._torch_dispatch_load_failed:
                portal_tracker.note_drain_failure("native_torch_dispatch_drain_failed")
            for fail_reason in portal_tracker.latched_drain_failures():
                self.note_taint(None, "", "incomplete", fail_reason)
        except Exception:
            with contextlib.suppress(Exception):
                portal_tracker.note_drain_failure("native_portal_flush_failed")
                self.note_taint(None, "", "incomplete", "native_portal_flush_failed")

    def switch_test_context(self, nodeid: Optional[str]) -> None:
        self._check_fork()
        new_ctx = nodeid or ""
        with self._ctx_lock:
            if self._finalized:
                return
            if is_active := self._active:
                if self._owns_native and self._ctx:
                    t_mod = sys.modules.get("torch")
                    if bool(t_mod is not None and getattr(t_mod, "__file__", None)):
                        if not portal_tracker.torch_probe_ready():
                            self._torch_missed_while_active = True
                self._flush_native_portals_locked(bump_epoch=new_ctx != self._ctx)
            prev_init = getattr(self, "_roster_init_ctx", "")
            if (
                self._owns_native
                and prev_init
                and new_ctx
                and new_ctx != prev_init
                and getattr(self, "_roster_ticket", "")
            ):
                self._roster_init_ctx = ""
                promote_roster_ticket_stage_wide(
                    self._roster_ticket, self.stage, process_uid=self.process_uid
                )
            self._ctx = new_ctx
            if self._sync_env_test_id:
                if new_ctx:
                    os.environ["CBTS_TEST_ID"] = new_ctx
                else:
                    os.environ.pop("CBTS_TEST_ID", None)
        if is_active:
            if self._owns_native:
                with contextlib.suppress(Exception):
                    scan_loaded_native_modules()
            with contextlib.suppress(Exception):
                _MON.restart_events()

    def record_outcome(self, nodeid: Optional[str], outcome: str) -> None:
        """Record a test's pytest outcome (passed/failed/skipped) for the completeness signal."""
        self._check_fork()
        key = nodeid or ""
        with self._ctx_lock:
            if self._outcomes.get(key) != outcome:
                self._outcomes[key] = outcome
                self._revision += 1

    def note_taint(
        self, process_uid: Optional[str], nodeid: Optional[str], kind: str, reason: str
    ) -> None:
        """Record that a process's coverage for a test cannot be vouched for."""
        self._check_fork()
        with self._ctx_lock:
            entry = (
                self.process_uid if process_uid is None else process_uid,
                nodeid or "",
                kind,
                reason,
            )
            prev_len = len(self._taints)
            self._taints.add(entry)
            if len(self._taints) != prev_len:
                self._revision += 1

    def note_process_diagnostic(self, process_uid: str, facts: Mapping[str, str]) -> None:
        self._check_fork()
        if process_uid and facts:
            with self._ctx_lock:
                bucket = self._diagnostics.setdefault(process_uid, {})
                changed = False
                for key, value in facts.items():
                    if key.startswith("cbts_") and key != "cbts_born_test":
                        continue
                    if bucket.get(key) != value:
                        bucket[key] = value
                        changed = True
                if changed:
                    self._revision += 1

    def save(self, *, final: bool = False, only_if_dirty: bool = False) -> Optional[str]:
        global _NATIVE_OWNER_STATE
        self._check_fork()
        is_final_diag = False
        with self._save_lock:
            pid = os.getpid()
            with self._ctx_lock:
                if self._finalized and not final:
                    return self._saved_path
                if self._owns_native and (self._active or (final and self._was_started)):
                    self._flush_native_portals_locked(
                        check_unrecovered_probes=final, bump_epoch=False
                    )
                if self._owns_native and self._was_started and not self._is_fork_child:
                    is_final_diag = bool(final)
                    t_mod = sys.modules.get("torch")
                    torch_loaded = bool(t_mod is not None and getattr(t_mod, "__file__", None))
                    diag_entry: dict[str, str] = {
                        "cbts_aux_tracker": "0",
                        "cbts_cuda_probe": "1" if portal_tracker.cuda_probe_ready() else "0",
                        "cbts_torch_probe": "1" if portal_tracker.torch_probe_ready() else "0",
                        "cbts_torch_loaded": "1" if torch_loaded else "0",
                        "cbts_cuda_dlsym": "1"
                        if portal_tracker.cuda_has_dlsym_interposer()
                        else "0",
                    }
                    if not final and self._ctx:
                        diag_entry["cbts_flushed_test"] = self._ctx
                    if (
                        portal_tracker._torch_dispatch_load_failed
                        or self._torch_missed_while_active
                    ):
                        diag_entry["cbts_torch_failed"] = "1"
                    dbucket = self._diagnostics.setdefault(self.process_uid, {})
                    for dk, dv in diag_entry.items():
                        if dbucket.get(dk) != dv:
                            dbucket[dk] = dv
                            self._revision += 1
                elif self._is_fork_child and (
                    self._data
                    or self._outcomes
                    or self._taints
                    or self._diagnostics
                    or (final and self._owns_native and self._fork_child_observed)
                ):
                    dbucket = self._diagnostics.setdefault(self.process_uid, {})
                    if dbucket.get("cbts_aux_tracker") != "1":
                        dbucket["cbts_aux_tracker"] = "1"
                        self._revision += 1
                    if final and self._owns_native:
                        is_final_diag = True
                revision = self._revision
                if (
                    only_if_dirty
                    and revision == self._saved_revision
                    and pid == self._saved_pid
                    and self._saved_path is not None
                    and (not final or self._saved_final_rev == revision)
                ):
                    if final:
                        self._finalized = True
                    return self._saved_path
                if (
                    final
                    and self._finalized
                    and revision == self._saved_final_rev
                    and pid == self._saved_pid
                    and self._saved_path is not None
                ):
                    return self._saved_path
                touches = {ctx: set(syms) for ctx, syms in self._data.items()}
                outcomes, taints = dict(self._outcomes), set(self._taints)
                diagnostics = {uid: dict(facts) for uid, facts in self._diagnostics.items()}
                process_uid = self.process_uid
                if is_final_diag and not self._is_fork_child:
                    diagnostics.setdefault(process_uid, {})["cbts_native_final"] = "1"

            if not (touches or outcomes or taints or diagnostics):
                if final:
                    self._finalized = True
                if is_final_diag:
                    if getattr(self, "_roster_ticket", ""):
                        clear_roster_ticket(self._roster_ticket)
                        self._roster_ticket = ""
                    portal_tracker.notify_python_final_saved()
                return None

            os.makedirs(self.data_dir, exist_ok=True)
            path = os.path.join(
                self.data_dir, f".cbtscov.{self.stage}.{self._suffix}.pid{pid}.sqlite"
            )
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
                repository_root=self.repository_root or REPOSITORY_ROOT,
                installed_touch_file=self._saw_installed_file,
                checkout_touch=self._saw_checkout_touch,
                repo_root_canonical=True,
            )
            os.replace(tmp, path)
            self._saved_revision = revision
            self._saved_pid = pid
            self._saved_path = path
            if final:
                self._finalized = True
                self._saved_final_rev = revision
            if is_final_diag:
                if not self._is_fork_child:
                    with self._ctx_lock:
                        self._diagnostics.setdefault(process_uid, {})["cbts_native_final"] = "1"
                if getattr(self, "_roster_ticket", ""):
                    clear_roster_ticket(self._roster_ticket)
                    self._roster_ticket = ""
                if not self._is_fork_child:
                    portal_tracker.notify_python_final_saved()
            if final and self._owns_native and not self._active:
                with _NATIVE_OWNER_LOCK:
                    if _NATIVE_OWNER_STATE == (pid, _FORK_GEN, id(self)):
                        _NATIVE_OWNER_STATE = (-1, -1, 0)
            return path

    def stop(self) -> None:
        global _NATIVE_OWNER_STATE
        self._check_fork()
        cur_pid = os.getpid()
        with self._ctx_lock:
            if self._sync_env_test_id and self._owns_native:
                os.environ.pop("CBTS_TEST_ID", None)
            if self._set_spool_env:
                os.environ.pop("CBTS_NATIVE_SPOOL_DIR", None)
                self._set_spool_env = False
            if getattr(self, "_set_stage_env", False):
                os.environ.pop("CBTS_STAGE", None)
                self._set_stage_env = False
            if not self._active:
                return
            if self._owns_native:
                self._flush_native_portals_locked(check_unrecovered_probes=True, bump_epoch=False)
            self._active = False
            self._post_stop_unnamed = True
        with contextlib.suppress(Exception):
            _MON.set_events(self.tool_id, 0)
            _MON.free_tool_id(self.tool_id)
        with self._ctx_lock:
            if self._owns_native and not self._finalized:
                self._flush_native_portals_locked(check_unrecovered_probes=True)
            if self._owns_native and self._finalized:
                with _NATIVE_OWNER_LOCK:
                    if _NATIVE_OWNER_STATE == (cur_pid, _FORK_GEN, id(self)):
                        _NATIVE_OWNER_STATE = (-1, -1, 0)
