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
"""Compact, hierarchically mergeable SQLite storage for CBTS coverage."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import sys
from collections.abc import Iterable, Mapping, Set
from pathlib import Path
from typing import Optional

SCHEMA_VERSION = "5"
STORAGE_SCHEMA = "compact-v1"

_CANON_RE = re.compile(r"(?:^|/)(tensorrt_llm/.*)$")
_INSTALLED_RE = re.compile(r"(?:^|/)(?:site-packages|dist-packages)/(tensorrt_llm/.*)$")
_REQUIRED_COLUMNS = {
    "stage": {"id", "name"},
    "case_stage": {"id", "test", "stage_id"},
    "file": {"id", "path"},
    "symbol": {"id", "file_id", "qualname"},
    "process": {"id", "uid", "stage_id"},
    "touch": {"case_stage_id", "symbol_id"},
    "test_result": {
        "process_id",
        "case_stage_id",
        "outcome",
    },
    "taint": {"process_id", "case_stage_id", "kind", "reason"},
    "process_diagnostic": {"process_id", "key", "value"},
    "meta": {"key", "value"},
    "touch_rows": {"test", "file", "qualname", "stage"},
    "taint_rows": {"process", "test", "stage", "kind", "reason"},
    "process_diagnostic_rows": {"process", "stage", "key", "value"},
    "test_case_meta": {
        "test",
        "stage",
        "outcome",
        "tainted",
    },
}


def canonicalize_path(path: str, repository_root: Optional[str] = None) -> str:
    """Collapse a checkout or installed-package path to its repository-relative form."""
    if not os.path.isabs(path):
        return path
    absolute = os.path.realpath(path)
    match = _INSTALLED_RE.search(absolute)
    if match:
        return match.group(1)
    if repository_root:
        root = os.path.realpath(repository_root).rstrip("/") + "/"
        if absolute.startswith(root):
            return absolute[len(root) :]
    match = _CANON_RE.search(absolute)
    return match.group(1) if match else absolute


def _bare_test_id(test: str, stage: str) -> str:
    prefix = f"{stage}/"
    return test[len(prefix) :] if stage and test.startswith(prefix) else test


def database_sha1(path: str | os.PathLike[str]) -> str:
    """Hash a SQLite database in bounded O(1) memory across Python 3.10+."""
    digest = hashlib.sha1()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def read_only_uri(path: str | os.PathLike[str]) -> str:
    """Return a SQLite URI that cannot create or mutate ``path``."""
    return f"{Path(path).resolve().as_uri()}?mode=ro"


def _configure_writer(connection: sqlite3.Connection) -> None:
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA temp_store=FILE")


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE stage (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL UNIQUE
        );
        CREATE TABLE case_stage (
            id INTEGER PRIMARY KEY,
            test TEXT NOT NULL,
            stage_id INTEGER NOT NULL REFERENCES stage(id),
            UNIQUE(test, stage_id)
        );
        CREATE TABLE file (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL UNIQUE
        );
        CREATE TABLE symbol (
            id INTEGER PRIMARY KEY,
            file_id INTEGER NOT NULL REFERENCES file(id),
            qualname TEXT NOT NULL,
            UNIQUE(file_id, qualname)
        );
        CREATE TABLE process (
            id INTEGER PRIMARY KEY,
            uid TEXT NOT NULL,
            stage_id INTEGER NOT NULL REFERENCES stage(id),
            UNIQUE(uid, stage_id)
        );
        CREATE TABLE touch (
            case_stage_id INTEGER NOT NULL REFERENCES case_stage(id),
            symbol_id INTEGER NOT NULL REFERENCES symbol(id),
            PRIMARY KEY(case_stage_id, symbol_id)
        ) WITHOUT ROWID;
        CREATE TABLE test_result (
            process_id INTEGER NOT NULL REFERENCES process(id),
            case_stage_id INTEGER NOT NULL REFERENCES case_stage(id),
            outcome TEXT NOT NULL,
            PRIMARY KEY(process_id, case_stage_id, outcome)
        ) WITHOUT ROWID;
        -- kind says which half of the data is in doubt: 'attribution' means the rows
        -- present here may belong to another test, 'incomplete' means the rows present
        -- are right but some are missing. One event usually produces both, against
        -- different tests.
        CREATE TABLE taint (
            process_id INTEGER NOT NULL REFERENCES process(id),
            case_stage_id INTEGER NOT NULL REFERENCES case_stage(id),
            kind TEXT NOT NULL,
            reason TEXT NOT NULL,
            PRIMARY KEY(process_id, case_stage_id, kind, reason)
        ) WITHOUT ROWID;
        -- Per-process facts: subscriber cmdline / inherited pytest case plus internal
        -- `cbts_*` native probe readiness flags used by `file-v3` stage certification.
        -- A process with no diagnostic rows does not affect Python-only selection.
        CREATE TABLE process_diagnostic (
            process_id INTEGER NOT NULL REFERENCES process(id),
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            PRIMARY KEY(process_id, key)
        ) WITHOUT ROWID;
        CREATE TABLE meta (
            key TEXT PRIMARY KEY,
            value TEXT
        );
        CREATE TABLE native_touch (
            case_stage_id INTEGER NOT NULL REFERENCES case_stage(id),
            target TEXT NOT NULL,
            kind TEXT NOT NULL,
            PRIMARY KEY(case_stage_id, target, kind)
        ) WITHOUT ROWID;

        CREATE VIEW touch_rows AS
        SELECT CASE
                   WHEN case_stage.test = '' THEN ''
                   WHEN stage.name = '' THEN case_stage.test
                   ELSE stage.name || '/' || case_stage.test
               END AS test,
               file.path AS file,
               symbol.qualname AS qualname,
               stage.name AS stage
        FROM touch
        JOIN case_stage ON case_stage.id = touch.case_stage_id
        JOIN stage ON stage.id = case_stage.stage_id
        JOIN symbol ON symbol.id = touch.symbol_id
        JOIN file ON file.id = symbol.file_id;

        CREATE VIEW taint_rows AS
        SELECT process.uid AS process,
               CASE
                   WHEN case_stage.test = '' THEN ''
                   WHEN stage.name = '' THEN case_stage.test
                   ELSE stage.name || '/' || case_stage.test
               END AS test,
               stage.name AS stage,
               taint.kind AS kind,
               taint.reason AS reason
        FROM taint
        JOIN process ON process.id = taint.process_id
        JOIN case_stage ON case_stage.id = taint.case_stage_id
        JOIN stage ON stage.id = case_stage.stage_id;

        -- Long format (one row per fact): join on ``process`` to pair a taint_rows row
        -- with whatever diagnostics its process has, e.g. ``SELECT t.*, d.key, d.value
        -- FROM taint_rows t JOIN process_diagnostic_rows d ON d.process = t.process``.
        CREATE VIEW process_diagnostic_rows AS
        SELECT process.uid AS process,
               stage.name AS stage,
               process_diagnostic.key AS key,
               process_diagnostic.value AS value
        FROM process_diagnostic
        JOIN process ON process.id = process_diagnostic.process_id
        JOIN stage ON stage.id = process.stage_id;

        CREATE VIEW test_case_meta AS
        WITH per_process AS (
            SELECT process_id,
                   case_stage_id,
                   SUM(CASE WHEN outcome != '' THEN 1 ELSE 0 END) AS outcome_count,
                   MAX(CASE WHEN outcome = 'passed' THEN 1 ELSE 0 END) AS has_passed,
                   MAX(CASE WHEN outcome NOT IN ('', 'passed', 'skipped') THEN 1 ELSE 0 END)
                       AS has_failure
            FROM test_result
            GROUP BY process_id, case_stage_id
        ),
        result_summary AS (
            SELECT case_stage_id,
                   SUM(outcome_count) AS outcome_count,
                   MAX(has_passed) AS has_passed,
                   MAX(has_failure) AS has_failure
            FROM per_process
            GROUP BY case_stage_id
        ),
        taint_summary AS (
            SELECT case_stage_id, COUNT(*) AS taint_rows
            FROM taint
            WHERE reason NOT LIKE 'native_%'
            GROUP BY case_stage_id
        ),
        -- A taint on the empty context is stage-scoped: whoever recorded it could not
        -- say which tests it covers, so it covers all of them.
        session_taint AS (
            SELECT DISTINCT case_stage.stage_id AS stage_id
            FROM taint
            JOIN case_stage ON case_stage.id = taint.case_stage_id
            WHERE case_stage.test = ''
              AND taint.reason NOT LIKE 'native_%'
        )
        SELECT CASE
                   WHEN case_stage.test = '' THEN ''
                   WHEN stage.name = '' THEN case_stage.test
                   ELSE stage.name || '/' || case_stage.test
               END AS test,
               stage.name AS stage,
               CASE
                   WHEN COALESCE(result_summary.outcome_count, 0) = 0 THEN NULL
                   WHEN result_summary.has_failure != 0 OR result_summary.has_passed = 0
                       THEN 'incomplete'
                   ELSE 'passed'
               END AS outcome,
               CASE
                   WHEN COALESCE(taint_summary.taint_rows, 0) > 0 THEN 1
                   WHEN session_taint.stage_id IS NOT NULL THEN 1
                   ELSE 0
               END AS tainted
        FROM case_stage
        JOIN stage ON stage.id = case_stage.stage_id
        LEFT JOIN result_summary ON result_summary.case_stage_id = case_stage.id
        LEFT JOIN taint_summary ON taint_summary.case_stage_id = case_stage.id
        LEFT JOIN session_taint ON session_taint.stage_id = case_stage.stage_id;
        """
    )
    connection.executemany(
        "INSERT INTO meta(key, value) VALUES (?, ?)",
        (("schema_version", SCHEMA_VERSION), ("storage_schema", STORAGE_SCHEMA)),
    )


def create_query_indexes(connection: sqlite3.Connection) -> None:
    """Create the reverse indexes used by reports and coverage selection."""
    connection.executescript(
        """
        CREATE INDEX IF NOT EXISTS ix_case_test ON case_stage(test);
        CREATE INDEX IF NOT EXISTS ix_case_stage ON case_stage(stage_id, id);
        CREATE INDEX IF NOT EXISTS ix_touch_symbol ON touch(symbol_id, case_stage_id);
        CREATE INDEX IF NOT EXISTS ix_native_touch_target
            ON native_touch(kind, target, case_stage_id);
        CREATE INDEX IF NOT EXISTS ix_test_result_case
            ON test_result(case_stage_id, process_id);
        CREATE INDEX IF NOT EXISTS ix_taint_case
            ON taint(case_stage_id, reason);
        ANALYZE main;
        """
    )


def _new_database(path: str | os.PathLike[str]) -> sqlite3.Connection:
    output_path = Path(path)
    if output_path.exists():
        output_path.unlink()
    connection = sqlite3.connect(Path(os.path.abspath(output_path)).as_uri(), uri=True)
    _configure_writer(connection)
    _create_schema(connection)
    return connection


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def validate_database(path: str | os.PathLike[str]) -> None:
    """Raise ``ValueError`` unless ``path`` is a compact CBTS database."""
    database_path = Path(path).resolve()
    try:
        connection = sqlite3.connect(read_only_uri(database_path), uri=True)
    except sqlite3.Error as exc:
        raise ValueError(f"{database_path}: unable to open compact CBTS database: {exc}") from exc

    try:
        for table, required in _REQUIRED_COLUMNS.items():
            missing = required - _table_columns(connection, table)
            if missing:
                raise ValueError(f"{database_path}: {table} is missing columns: {sorted(missing)}")
        metadata = dict(connection.execute("SELECT key, value FROM meta"))
        if metadata.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"{database_path}: expected schema {SCHEMA_VERSION}, "
                f"found {metadata.get('schema_version')}"
            )
        if metadata.get("storage_schema") != STORAGE_SCHEMA:
            raise ValueError(
                f"{database_path}: expected storage {STORAGE_SCHEMA}, "
                f"found {metadata.get('storage_schema')}"
            )
    except sqlite3.Error as exc:
        raise ValueError(f"{database_path}: unable to read compact CBTS database: {exc}") from exc
    finally:
        connection.close()


_OFFICIAL_COMMIT_URL_PREFIX = "https://github.com/nvidia/tensorrt-llm/commit/"


def _git_head_sha(repo_dir: str | os.PathLike[str]) -> str:
    import subprocess as _sp_mod

    try:
        pr = _sp_mod.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        cand = pr.stdout.strip().lower() if pr.returncode == 0 else ""
        return cand if (len(cand) == 40 and all(ch in "0123456789abcdef" for ch in cand)) else ""
    except Exception:
        return ""


def inspect_installed_wheel_commit(pkg_file: Optional[str] = None) -> tuple[str, Optional[str]]:
    """Inspect installed `tensorrt-llm` distribution provenance.

    Returns one of:
    - `("absent", None)` when no matching `tensorrt-llm` distribution is installed;
    - `("valid", "<40-hex>")` when a unique official `Source Commit` `Project-URL` is present;
    - `("editable_unstamped", "<dir_or_empty>")` for an editable install lacking `Source Commit`;
    - `("missing", None)` for a non-editable install lacking `Source Commit`;
    - `("invalid", None)` for malformed, non-official, or conflicting `Source Commit` entries.
    """
    import importlib.metadata
    import json
    import urllib.parse

    dist = None
    if pkg_file:
        norm_pf = pkg_file.replace("\\", "/")
        m_pkg = re.search(r"^(.*)/tensorrt_llm(?:/|$)", norm_pf)
        if m_pkg and m_pkg.group(1):
            search_dirs = [m_pkg.group(1)]
            rp_parent = re.search(
                r"^(.*)/tensorrt_llm(?:/|$)", os.path.realpath(pkg_file).replace("\\", "/")
            )
            if rp_parent and rp_parent.group(1) and rp_parent.group(1) not in search_dirs:
                search_dirs.append(rp_parent.group(1))
            for d_cand in importlib.metadata.distributions(name="tensorrt-llm", path=search_dirs):
                d_nm = (d_cand.metadata.get("Name") or "").strip().lower().replace("_", "-")
                if d_nm == "tensorrt-llm":
                    dist = d_cand
                    break
            if dist is None:
                try:
                    fb_dist = importlib.metadata.distribution("tensorrt-llm")
                except importlib.metadata.PackageNotFoundError:
                    return "absent", None
                fb_direct = fb_dist.read_text("direct_url.json")
                if fb_direct:
                    try:
                        fb_obj = json.loads(fb_direct)
                        if (
                            isinstance(fb_obj, dict)
                            and isinstance(fb_obj.get("dir_info"), dict)
                            and fb_obj["dir_info"].get("editable") is True
                            and str(fb_obj.get("url") or "").startswith("file://")
                        ):
                            fb_dir = urllib.parse.unquote(
                                urllib.parse.urlparse(str(fb_obj["url"])).path
                            )
                            if fb_dir and os.path.realpath(fb_dir) in {
                                os.path.realpath(d) for d in search_dirs
                            }:
                                dist = fb_dist
                    except ValueError:
                        return "invalid", None
                if dist is None:
                    return "absent", None
    if dist is None:
        try:
            dist = importlib.metadata.distribution("tensorrt-llm")
        except importlib.metadata.PackageNotFoundError:
            return "absent", None
    urls = dist.metadata.get_all("Project-URL") or ()
    commits: list[str] = []
    for entry in urls:
        label, _, url = entry.partition(",")
        if label.strip() == "Source Commit":
            u_low = url.strip().lower()
            if not u_low.startswith(_OFFICIAL_COMMIT_URL_PREFIX):
                return "invalid", None
            cand = u_low[len(_OFFICIAL_COMMIT_URL_PREFIX) :]
            if len(cand) == 40 and all(ch in "0123456789abcdef" for ch in cand):
                commits.append(cand)
            else:
                return "invalid", None
    if len(commits) > 1:
        return "invalid", None
    if len(commits) == 1:
        return "valid", commits[0]
    raw_direct = dist.read_text("direct_url.json")
    if raw_direct:
        try:
            d_obj = json.loads(raw_direct)
            if isinstance(d_obj, dict) and isinstance(d_obj.get("dir_info"), dict):
                if d_obj["dir_info"].get("editable") is True:
                    f_url = str(d_obj.get("url") or "")
                    ed_dir = ""
                    if f_url.startswith("file://"):
                        ed_dir = urllib.parse.unquote(urllib.parse.urlparse(f_url).path)
                    return "editable_unstamped", ed_dir
        except ValueError:
            return "invalid", None
    return "missing", None


def write_leaf_database(
    path: str | os.PathLike[str],
    *,
    stage: str,
    process_uid: str,
    touches: Mapping[str, Set[tuple[str, str]]],
    outcomes: Mapping[str, str],
    taints: Iterable[tuple[str, str, str, str]] = (),
    diagnostics: Optional[Mapping[str, Mapping[str, str]]] = None,
    repository_root: Optional[str] = None,
    installed_touch_file: str = "",
    checkout_touch: bool = False,
    repo_root_canonical: bool = False,
) -> None:
    """Write one process snapshot in the same compact schema used by aggregates.

    ``taints`` is ``(process_uid, test, kind, reason)`` for coverage nobody can vouch for. The
    named process is usually this one, but a process that watches others records theirs too.
    ``diagnostics`` is ``process_uid -> {key: value}``, arbitrary and diagnostic only -- see
    ``ContextServer.diagnostics``.
    """
    diagnostics = diagnostics or {}
    connection = _new_database(path)
    try:
        stage_id = connection.execute("INSERT INTO stage(name) VALUES (?)", (stage,)).lastrowid
        process_id = connection.execute(
            "INSERT INTO process(uid, stage_id) VALUES (?, ?)", (process_uid, stage_id)
        ).lastrowid

        taint_records = sorted(
            {(str(uid), str(test), str(kind), str(reason)) for uid, test, kind, reason in taints}
        )
        source_tests = set(touches) | set(outcomes)
        source_tests |= {test for _uid, test, _kind, _reason in taint_records}
        bare_tests = {test: _bare_test_id(test, stage) for test in source_tests}
        tests = sorted(set(bare_tests.values()))
        connection.executemany(
            "INSERT INTO case_stage(test, stage_id) VALUES (?, ?)",
            ((test, stage_id) for test in tests),
        )
        case_ids = dict(connection.execute("SELECT test, id FROM case_stage"))

        unique_raw_files = {
            f
            for symbols in touches.values()
            for f, _ in symbols
            if f not in ("<native_portal>", "<native>")
        }
        repo_abs: Optional[str] = None

        def _get_repo_abs() -> str:
            nonlocal repo_abs
            if repo_abs is None:
                if not repository_root:
                    repo_abs = ""
                elif repo_root_canonical:
                    repo_abs = repository_root.rstrip("/") + "/"
                else:
                    repo_abs = os.path.realpath(repository_root).rstrip("/") + "/"
            return repo_abs

        canon_cache: dict[str, str] = {}
        saw_installed_file = installed_touch_file
        saw_checkout_file = checkout_touch
        for raw_f in unique_raw_files:
            if not os.path.isabs(raw_f):
                canon_cache[raw_f] = raw_f
                if not raw_f.startswith("tensorrt_llm/"):
                    saw_checkout_file = True
                continue
            abs_f = os.path.realpath(raw_f)
            m_inst = _INSTALLED_RE.search(raw_f.replace("\\", "/")) or _INSTALLED_RE.search(
                abs_f.replace("\\", "/")
            )
            if m_inst:
                canon_cache[raw_f] = m_inst.group(1)
                if not saw_installed_file:
                    saw_installed_file = raw_f
            else:
                r_pfx = _get_repo_abs()
                if r_pfx and abs_f.startswith(r_pfx):
                    canon_cache[raw_f] = abs_f[len(r_pfx) :]
                    saw_checkout_file = True
                else:
                    m_can = _CANON_RE.search(abs_f)
                    canon_cache[raw_f] = m_can.group(1) if m_can else abs_f

        canonical_touches: dict[str, set[tuple[str, str]]] = {}
        native_rows: list[tuple[int, str, str]] = []
        for test, symbols in touches.items():
            cs_id = case_ids[_bare_test_id(test, stage)]
            py_set: set[tuple[str, str]] = set()
            for file, qualname in symbols:
                if file in ("<native_portal>", "<native>"):
                    if qualname:
                        native_rows.append((cs_id, qualname, "portal"))
                elif qualname == "<native>":
                    native_rows.append((cs_id, canon_cache[file], "file"))
                elif qualname == "<native_report_only>":
                    native_rows.append((cs_id, canon_cache[file], "report_only"))
                else:
                    py_set.add((canon_cache[file], qualname))
            if py_set:
                canonical_touches[test] = py_set

        symbol_keys = {symbol for symbols in canonical_touches.values() for symbol in symbols}
        files = sorted({file for file, _ in symbol_keys})
        connection.executemany("INSERT INTO file(path) VALUES (?)", ((file,) for file in files))
        file_ids = dict(connection.execute("SELECT path, id FROM file"))
        connection.executemany(
            "INSERT INTO symbol(file_id, qualname) VALUES (?, ?)",
            ((file_ids[file], qualname) for file, qualname in sorted(symbol_keys)),
        )
        symbol_ids = {
            (file, qualname): symbol_id
            for file, qualname, symbol_id in connection.execute(
                "SELECT file.path, symbol.qualname, symbol.id "
                "FROM symbol JOIN file ON file.id = symbol.file_id"
            )
        }

        other_uids = {uid for uid, _t, _k, _r in taint_records} | set(diagnostics)
        for uid in sorted(other_uids - {process_uid}):
            connection.execute(
                "INSERT OR IGNORE INTO process(uid, stage_id) VALUES (?, ?)", (uid, stage_id)
            )
        process_ids = dict(connection.execute("SELECT uid, id FROM process"))
        connection.executemany(
            "INSERT OR IGNORE INTO taint(process_id, case_stage_id, kind, reason) "
            "VALUES (?, ?, ?, ?)",
            (
                (process_ids[uid], case_ids[_bare_test_id(test, stage)], kind, reason)
                for uid, test, kind, reason in taint_records
            ),
        )
        connection.executemany(
            "INSERT OR IGNORE INTO process_diagnostic(process_id, key, value) VALUES (?, ?, ?)",
            (
                (process_ids[uid], key, value)
                for uid, facts in diagnostics.items()
                if uid in process_ids
                for key, value in facts.items()
            ),
        )

        connection.executemany(
            "INSERT OR IGNORE INTO touch(case_stage_id, symbol_id) VALUES (?, ?)",
            (
                (case_ids[_bare_test_id(test, stage)], symbol_ids[symbol])
                for test, symbols in canonical_touches.items()
                for symbol in symbols
            ),
        )
        if native_rows:
            connection.executemany(
                "INSERT OR IGNORE INTO native_touch(case_stage_id, target, kind) VALUES (?, ?, ?)",
                native_rows,
            )
        connection.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('db_role', 'leaf')")
        pin_commit = (os.environ.get("CBTS_EXPECTED_COMMIT") or "").strip()
        amb_commit = (os.environ.get("gitlabCommit") or os.environ.get("GIT_COMMIT") or "").strip()
        pin_valid = len(pin_commit) == 40 and all(c in "0123456789abcdefABCDEF" for c in pin_commit)
        amb_valid = len(amb_commit) == 40 and all(c in "0123456789abcdefABCDEF" for c in amb_commit)
        env_commit = pin_commit.lower() if pin_valid else (amb_commit.lower() if amb_valid else "")

        ext_pkg_file = saw_installed_file
        loaded_outside_repo = bool(saw_installed_file)
        tllm_mod = sys.modules.get("tensorrt_llm")
        tllm_file = getattr(tllm_mod, "__file__", None) if tllm_mod is not None else None
        if isinstance(tllm_file, str) and tllm_file:
            if _INSTALLED_RE.search(tllm_file.replace("\\", "/")):
                is_inst_mod, mod_abs = True, ""
            else:
                mod_abs = os.path.realpath(tllm_file)
                is_inst_mod = bool(_INSTALLED_RE.search(mod_abs.replace("\\", "/")))
            if is_inst_mod or not ((r_pfx := _get_repo_abs()) and mod_abs.startswith(r_pfx)):
                loaded_outside_repo = True
                if not ext_pkg_file:
                    ext_pkg_file = tllm_file
        eff_commit = ""
        mark_conflict = bool(pin_commit and not pin_valid)
        unstamped_wheel = False
        if not mark_conflict and loaded_outside_repo:
            w_kind, w_val = inspect_installed_wheel_commit(ext_pkg_file or None)
            if w_kind == "editable_unstamped" and w_val:
                if ed_sha := _git_head_sha(w_val):
                    w_kind, w_val = "valid", ed_sha
            if w_kind == "valid" and w_val:
                if (
                    saw_checkout_file
                    and repository_root
                    and (Path(repository_root) / ".git").exists()
                ):
                    head_c = _git_head_sha(repository_root)
                    if not head_c or head_c != w_val:
                        mark_conflict = True
                if not mark_conflict:
                    if env_commit and w_val != env_commit:
                        mark_conflict = True
                    else:
                        eff_commit = w_val
            elif w_kind in ("missing", "absent", "editable_unstamped"):
                unstamped_wheel = True
            else:
                mark_conflict = True
        elif not mark_conflict and env_commit:
            eff_commit = env_commit
        if unstamped_wheel and not mark_conflict and (saw_installed_file or env_commit):
            empty_cs = case_ids.get("")
            if empty_cs is None:
                connection.execute(
                    "INSERT OR IGNORE INTO case_stage(test, stage_id) VALUES ('', ?)", (stage_id,)
                )
                empty_cs = int(
                    connection.execute(
                        "SELECT id FROM case_stage WHERE test='' AND stage_id=?", (stage_id,)
                    ).fetchone()[0]
                )
                case_ids[""] = empty_cs
            connection.execute(
                "INSERT OR IGNORE INTO taint(process_id, case_stage_id, kind, reason) "
                "VALUES (?, ?, 'incomplete', 'missing_wheel_source_commit')",
                (process_id, empty_cs),
            )
        if mark_conflict:
            connection.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('commit_conflict', '1')"
            )
        elif eff_commit:
            connection.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('commit', ?)",
                (eff_commit,),
            )
        connection.executemany(
            "INSERT OR IGNORE INTO test_result "
            "(process_id, case_stage_id, outcome) VALUES (?, ?, ?)",
            (
                (
                    process_id,
                    case_ids[_bare_test_id(test, stage)],
                    outcomes.get(test) or "",
                )
                for test in sorted(outcomes)
            ),
        )
        connection.commit()
    finally:
        connection.close()


def _merge_attached(connection: sqlite3.Connection) -> None:
    has_src_native = (
        connection.execute(
            "SELECT 1 FROM source.sqlite_master WHERE type='table' AND name='native_touch'"
        ).fetchone()
        is not None
    )
    connection.executescript(
        """
        INSERT OR IGNORE INTO main.stage(name)
        SELECT name FROM source.stage;

        INSERT OR IGNORE INTO main.case_stage(test, stage_id)
        SELECT source_case.test, target_stage.id
        FROM source.case_stage AS source_case
        JOIN source.stage AS source_stage ON source_stage.id = source_case.stage_id
        JOIN main.stage AS target_stage ON target_stage.name = source_stage.name;

        INSERT OR IGNORE INTO main.file(path)
        SELECT path FROM source.file;

        INSERT OR IGNORE INTO main.symbol(file_id, qualname)
        SELECT target_file.id, source_symbol.qualname
        FROM source.symbol AS source_symbol
        JOIN source.file AS source_file ON source_file.id = source_symbol.file_id
        JOIN main.file AS target_file ON target_file.path = source_file.path;

        INSERT OR IGNORE INTO main.process(uid, stage_id)
        SELECT source_process.uid, target_stage.id
        FROM source.process AS source_process
        JOIN source.stage AS source_stage ON source_stage.id = source_process.stage_id
        JOIN main.stage AS target_stage ON target_stage.name = source_stage.name;

        INSERT OR IGNORE INTO main.touch(case_stage_id, symbol_id)
        SELECT target_case.id, target_symbol.id
        FROM source.touch AS source_touch
        JOIN source.case_stage AS source_case
          ON source_case.id = source_touch.case_stage_id
        JOIN source.stage AS source_stage ON source_stage.id = source_case.stage_id
        JOIN main.stage AS target_stage ON target_stage.name = source_stage.name
        JOIN main.case_stage AS target_case
          ON target_case.test = source_case.test
         AND target_case.stage_id = target_stage.id
        JOIN source.symbol AS source_symbol ON source_symbol.id = source_touch.symbol_id
        JOIN source.file AS source_file ON source_file.id = source_symbol.file_id
        JOIN main.file AS target_file ON target_file.path = source_file.path
        JOIN main.symbol AS target_symbol
          ON target_symbol.file_id = target_file.id
         AND target_symbol.qualname = source_symbol.qualname;

        INSERT OR IGNORE INTO main.test_result(
            process_id, case_stage_id, outcome
        )
        SELECT target_process.id,
               target_case.id,
               source_result.outcome
        FROM source.test_result AS source_result
        JOIN source.process AS source_process ON source_process.id = source_result.process_id
        JOIN source.stage AS process_stage ON process_stage.id = source_process.stage_id
        JOIN main.stage AS target_process_stage ON target_process_stage.name = process_stage.name
        JOIN main.process AS target_process
          ON target_process.uid = source_process.uid
         AND target_process.stage_id = target_process_stage.id
        JOIN source.case_stage AS source_case
          ON source_case.id = source_result.case_stage_id
        JOIN source.stage AS case_stage ON case_stage.id = source_case.stage_id
        JOIN main.stage AS target_case_stage ON target_case_stage.name = case_stage.name
        JOIN main.case_stage AS target_case
          ON target_case.test = source_case.test
         AND target_case.stage_id = target_case_stage.id;

        INSERT OR IGNORE INTO main.taint(process_id, case_stage_id, kind, reason)
        SELECT target_process.id,
               target_case.id,
               source_taint.kind,
               source_taint.reason
        FROM source.taint AS source_taint
        JOIN source.process AS source_process ON source_process.id = source_taint.process_id
        JOIN source.stage AS process_stage ON process_stage.id = source_process.stage_id
        JOIN main.stage AS target_process_stage ON target_process_stage.name = process_stage.name
        JOIN main.process AS target_process
          ON target_process.uid = source_process.uid
         AND target_process.stage_id = target_process_stage.id
        JOIN source.case_stage AS source_case
          ON source_case.id = source_taint.case_stage_id
        JOIN source.stage AS case_stage ON case_stage.id = source_case.stage_id
        JOIN main.stage AS target_case_stage ON target_case_stage.name = case_stage.name
        JOIN main.case_stage AS target_case
          ON target_case.test = source_case.test
         AND target_case.stage_id = target_case_stage.id;

        INSERT INTO main.process_diagnostic(process_id, key, value)
        SELECT target_process.id,
               source_diagnostic.key,
               source_diagnostic.value
        FROM source.process_diagnostic AS source_diagnostic
        JOIN source.process AS source_process ON source_process.id = source_diagnostic.process_id
        JOIN source.stage AS process_stage ON process_stage.id = source_process.stage_id
        JOIN main.stage AS target_process_stage ON target_process_stage.name = process_stage.name
        JOIN main.process AS target_process
          ON target_process.uid = source_process.uid
         AND target_process.stage_id = target_process_stage.id
        WHERE TRUE
        ON CONFLICT(process_id, key) DO UPDATE SET value = CASE
            WHEN excluded.key IN (
                'cbts_cuda_probe', 'cbts_torch_probe', 'cbts_cuda_dlsym', 'cbts_dlsym_hook',
                'cbts_native_final', 'cbts_aux_tracker'
            ) THEN CASE
                WHEN main.process_diagnostic.value = '1' AND excluded.value = '1' THEN '1'
                ELSE '0'
            END
            WHEN excluded.key IN (
                'cbts_torch_loaded', 'cbts_torch_imported', 'cbts_torch_failed'
            ) AND (main.process_diagnostic.value = '1' OR excluded.value = '1') THEN '1'
            ELSE excluded.value
        END;
        """
    )
    if has_src_native:
        connection.executescript(
            """
            INSERT OR IGNORE INTO main.native_touch(case_stage_id, target, kind)
            SELECT target_case.id, source_nt.target, source_nt.kind
            FROM source.native_touch AS source_nt
            JOIN source.case_stage AS source_case ON source_case.id = source_nt.case_stage_id
            JOIN source.stage AS source_stage ON source_stage.id = source_case.stage_id
            JOIN main.stage AS target_stage ON target_stage.name = source_stage.name
            JOIN main.case_stage AS target_case
              ON target_case.test = source_case.test
             AND target_case.stage_id = target_stage.id;
            """
        )


def merge_databases(
    inputs: Iterable[str | os.PathLike[str]],
    output_path: str | os.PathLike[str],
    *,
    query_indexes: bool = True,
) -> sqlite3.Connection:
    """Union compact inputs into a compact output and return its open connection."""
    input_paths = [Path(path).resolve() for path in inputs]
    for input_path in input_paths:
        validate_database(input_path)

    output = Path(output_path).resolve()
    if output in input_paths:
        raise ValueError(f"output database is also an input: {output}")
    connection = _new_database(output)
    seen_commits: set[str] = set()
    all_spool_only = bool(input_paths)
    has_commit_conflict = False
    has_unstamped_rows = False
    has_unstamped_unnamed = False
    unstamped_stage_names: set[str] = set()
    single_meta: Optional[dict[str, str]] = None
    merged_graph_digests: dict[str, str] = {}
    graph_digest_conflict = False
    try:
        for input_path in input_paths:
            connection.execute("ATTACH DATABASE ? AS source", (read_only_uri(input_path),))
            try:
                src_meta = dict(connection.execute("SELECT key, value FROM source.meta"))
                if src_meta.get("commit_conflict") == "1":
                    has_commit_conflict = True
                if src_meta.get("native_graph_digest_conflict") == "1":
                    graph_digest_conflict = True
                c_primary = (src_meta.get("commit") or "").strip()
                c_legacy = (src_meta.get("collection_commit") or "").strip()
                if c_primary and c_legacy and c_primary.lower() != c_legacy.lower():
                    has_commit_conflict = True
                for raw_cv in (c_primary, c_legacy):
                    if raw_cv:
                        if len(raw_cv) == 40 and all(
                            ch in "0123456789abcdefABCDEF" for ch in raw_cv
                        ):
                            seen_commits.add(raw_cv.lower())
                        else:
                            has_commit_conflict = True
                if raw_vc := src_meta.get("verified_commits_json"):
                    import json as _json_vc

                    try:
                        vc_obj = _json_vc.loads(raw_vc)
                        if isinstance(vc_obj, list) and all(
                            isinstance(x, str)
                            and len(x) == 40
                            and all(ch in "0123456789abcdefABCDEF" for ch in x)
                            for x in vc_obj
                        ):
                            seen_commits.update(x.lower() for x in vc_obj)
                        else:
                            has_commit_conflict = True
                    except ValueError:
                        has_commit_conflict = True
                if raw_gd := src_meta.get("native_graph_digests_json"):
                    import json as _json_mod

                    try:
                        gd_obj = _json_mod.loads(raw_gd)
                        if isinstance(gd_obj, dict):
                            for ga_k, ga_v in gd_obj.items():
                                if isinstance(ga_k, str) and isinstance(ga_v, str) and ga_v:
                                    if merged_graph_digests.get(ga_k, ga_v) != ga_v:
                                        graph_digest_conflict = True
                                    else:
                                        merged_graph_digests[ga_k] = ga_v
                        else:
                            graph_digest_conflict = True
                    except ValueError:
                        graph_digest_conflict = True
                if src_meta.get("spool_only") != "1":
                    all_spool_only = False
                    if (
                        not c_primary
                        and not c_legacy
                        and not src_meta.get("verified_commits_json")
                        and connection.execute("SELECT 1 FROM source.case_stage LIMIT 1").fetchone()
                        is not None
                    ):
                        has_unstamped_rows = True
                        if (
                            connection.execute(
                                "SELECT 1 FROM source.case_stage JOIN source.stage "
                                "ON source.stage.id = source.case_stage.stage_id "
                                "WHERE source.stage.name = '' LIMIT 1"
                            ).fetchone()
                            is not None
                        ):
                            has_unstamped_unnamed = True
                        unstamped_stage_names.update(
                            str(r[0])
                            for r in connection.execute(
                                "SELECT name FROM source.stage WHERE name != ''"
                            )
                        )
                if len(input_paths) == 1:
                    single_meta = src_meta
                _merge_attached(connection)
                connection.commit()
            except sqlite3.Error:
                connection.rollback()
                raise
            finally:
                connection.execute("DETACH DATABASE source")
        if has_unstamped_unnamed and (seen_commits or unstamped_stage_names):
            has_commit_conflict = True
        if seen_commits and has_unstamped_rows and unstamped_stage_names:
            for u_st in sorted(unstamped_stage_names):
                st_row = connection.execute("SELECT id FROM stage WHERE name=?", (u_st,)).fetchone()
                if st_row is None:
                    continue
                st_id_u = int(st_row[0])
                puid_u = f"{u_st}/cbts_native_spool/unstamped_merge"
                connection.execute(
                    "INSERT OR IGNORE INTO process(uid, stage_id) VALUES (?, ?)", (puid_u, st_id_u)
                )
                pid_u = int(
                    connection.execute(
                        "SELECT id FROM process WHERE uid=? AND stage_id=?", (puid_u, st_id_u)
                    ).fetchone()[0]
                )
                connection.execute(
                    "INSERT OR IGNORE INTO case_stage(test, stage_id) VALUES ('', ?)", (st_id_u,)
                )
                cs_u = int(
                    connection.execute(
                        "SELECT id FROM case_stage WHERE test='' AND stage_id=?", (st_id_u,)
                    ).fetchone()[0]
                )
                connection.execute(
                    "INSERT OR IGNORE INTO taint(process_id, case_stage_id, kind, reason) "
                    "VALUES (?, ?, 'incomplete', 'unstamped_contributor_stage')",
                    (pid_u, cs_u),
                )
        if len(seen_commits) > 1 or has_commit_conflict:
            connection.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('commit_conflict', '1')"
            )
        elif len(seen_commits) == 1:
            import json as _json_vc2

            connection.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('verified_commits_json', ?)",
                (_json_vc2.dumps(sorted(seen_commits)),),
            )
            if not has_unstamped_rows:
                connection.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('commit', ?)",
                    (next(iter(seen_commits)),),
                )
                if single_meta is not None and not graph_digest_conflict:
                    for mk, mv in single_meta.items():
                        if mk.startswith("native_") or mk in ("db_role", "spool_only"):
                            connection.execute(
                                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (mk, mv)
                            )
                elif merged_graph_digests and not graph_digest_conflict:
                    connection.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES ('native_graph_digests_json', ?)",
                        (_json_vc2.dumps(merged_graph_digests, sort_keys=True),),
                    )
        if graph_digest_conflict:
            connection.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('native_graph_digest_conflict', '1')"
            )
        if all_spool_only and input_paths:
            connection.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('spool_only', '1')")
        if query_indexes:
            create_query_indexes(connection)
        connection.commit()
        return connection
    except (OSError, sqlite3.Error, ValueError):
        connection.close()
        output.unlink(missing_ok=True)
        raise
