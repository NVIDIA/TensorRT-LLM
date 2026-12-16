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
"""Read-only accessor for a compact merged CBTS touch DB (`cbts_touchmap.sqlite`).

Implements the TOUCH_DB_CONTRACT.md queries. Two real-data details:
  - the `test` column is `<stage>/<nodeid>` (stage-prefixed);
  - unit tests are recorded wrapped as
    `test_unittests.py::test_unittests_v2[<inner>]`, while test-db YAML lists
    the bare `<inner>` entry.
"""

from __future__ import annotations

import json
import posixpath
import re
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Optional

from cbts.blocks import normalize_test_id
from cbts.coverage.collection.compact_db import canonicalize_path

NATIVE_SCHEMA_VERSION = "file-v1"
_NATIVE_EXT_RE = re.compile(
    r"\.(?:c|cc|cpp|cxx|cu|h|hh|hpp|hxx|cuh|inl|inc|tpp|ipp|cubin|ptx|fatbin)$"
    r"|\.cubin\.tar\.zst$"
)

# A DB test value is `<stage>/<nodeid>`; unit tests wrap the inner entry.
_UNITTEST_WRAP_RE = re.compile(r"::test_unittests_v2\[(?P<inner>.+)\]$")

# Trailing `-<split_id>` of a pytest-split shard name.
_SPLIT_SUFFIX_RE = re.compile(r"-\d+(_of_\d+)?(-cbts)?$")

# Completeness-heuristic constants consumed by `untrusted_tests()`.
_WORKER_SENTINEL = "tensorrt_llm/_torch/pyexecutor/py_executor.py"
_LAUNCH_MARKERS: tuple[tuple[str, str], ...] = (
    ("tensorrt_llm/llmapi/llm.py", "generate"),
    ("tensorrt_llm/executor/executor.py", "GenerationExecutor.generate"),
    ("tensorrt_llm/llmapi/engine_client/executor.py", "GenerationExecutor.generate"),
)
# Stage-name markers whose GPU worker is uninstrumented, so capture is partial.
_UNTRUSTED_STAGE_MARKERS: tuple[str, ...] = ("-Ray-",)
_MIN_FUNCS = 30
_SCHEMA_VERSION = "5"
_STORAGE_SCHEMA = "compact-v1"

_QUALIFIED_TEST_SQL = (
    "CASE WHEN case_stage.test='' THEN '' "
    "WHEN stage.name='' THEN case_stage.test "
    "ELSE stage.name || '/' || case_stage.test END"
)


def canon(path: str) -> str:
    """Use collection's file identity, preserving repository-relative paths."""
    return canonicalize_path(path)


def split_stage(test: str) -> tuple[str, str]:
    """Split a DB `test` value `<stage>/<nodeid>` into `(stage, nodeid)`; `("", test)` if no `/`."""
    stage, sep, nodeid = test.partition("/")
    return (stage, nodeid) if sep else ("", test)


def stage_family(stage: str) -> str:
    """Collapse a pytest-split shard name to its family (`A10-PyTorch-2` -> `A10-PyTorch`)."""
    return _SPLIT_SUFFIX_RE.sub("", stage)


def unwrap_unittest(nodeid: str) -> Optional[str]:
    """Return the inner `unittest/...` entry of a wrapped unittest nodeid, else None.

    `test_unittests.py::test_unittests_v2[unittest/x.py -m "part0"]`
        -> `unittest/x.py -m "part0"`
    """
    m = _UNITTEST_WRAP_RE.search(nodeid)
    return m.group("inner") if m else None


def db_key(entry: str) -> Optional[str]:
    """Map a test-db YAML `tests:` entry to the DB nodeid form, or None if not 1:1.

    Unit tests wrap as `test_unittests.py::test_unittests_v2[<inner>]`; a `-k`
    keyword entry expands to many nodeids (no single DB key) -> None.
    """
    e = normalize_test_id(entry)
    if e.startswith("unittest/"):
        return f"test_unittests.py::test_unittests_v2[{e}]"
    if " -k " in e:
        return None
    return e


class TouchDB:
    """Read-only view over a merged `cbts_touchmap.sqlite`."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._known_native_files: Optional[frozenset[str]] = None
        self._native_host_archs: Optional[frozenset[str]] = None
        self._native_covered_stages: Optional[frozenset[str]] = None
        self._native_covered_families: Optional[frozenset[str]] = None
        self._native_dlopen_files: Optional[frozenset[str]] = None
        self._native_target_cones: Optional[dict[str, tuple[frozenset[str], frozenset[str]]]] = None
        self._native_mv2_files: Optional[dict[str, tuple[str, ...]]] = None
        self._native_weak_hooks: Optional[frozenset[str]] = None

    @classmethod
    def open(cls, sqlite_path: Path | str) -> "TouchDB":
        """Open the DB read-only (`mode=ro`) and verify the compact schema."""
        path = Path(sqlite_path).resolve()
        uri = f"file:{path}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True)
        except sqlite3.Error as exc:
            raise ValueError(f"{path}: unable to open compact touch database: {exc}") from exc

        try:
            touch_cols = {row[1] for row in conn.execute("PRAGMA table_info(touch)")}
            row_cols = {row[1] for row in conn.execute("PRAGMA table_info(touch_rows)")}
            test_meta_cols = {row[1] for row in conn.execute("PRAGMA table_info(test_case_meta)")}
            metadata = dict(conn.execute("SELECT key, value FROM meta"))
        except sqlite3.Error as exc:
            conn.close()
            raise ValueError(f"{path}: unable to read compact touch database: {exc}") from exc
        if (
            not {"case_stage_id", "symbol_id"} <= touch_cols
            or not {
                "test",
                "file",
                "qualname",
                "stage",
            }
            <= row_cols
            or not {
                "test",
                "stage",
                "outcome",
                "tainted",
            }
            <= test_meta_cols
            or metadata.get("schema_version") != _SCHEMA_VERSION
            or metadata.get("storage_schema") != _STORAGE_SCHEMA
        ):
            conn.close()
            raise ValueError(
                "unexpected compact touch schema, "
                f"touch_columns={sorted(touch_cols)}, row_columns={sorted(row_cols)}, "
                f"test_meta_columns={sorted(test_meta_cols)}, "
                f"schema_version={metadata.get('schema_version')}, "
                f"storage_schema={metadata.get('storage_schema')}"
            )
        return cls(conn)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "TouchDB":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # -- meta (every key optional; read with a default) --

    def meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        try:
            row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        except sqlite3.OperationalError:
            return default
        return row[0] if row is not None else default

    def schema_version(self) -> Optional[str]:
        return self.meta("schema_version")

    def collection_commit(self) -> Optional[str]:
        """Commit the DB was collected at, or None if not recorded."""
        return self.meta("commit") or self.meta("collection_commit")

    # -- reverse lookup (the core of selection); always `test != ''` --

    def tests_touching_file(self, file: str) -> set[str]:
        """Stage-prefixed tests that entered any function in `file` (file-level)."""
        return {
            row[0]
            for row in self._conn.execute(
                f"SELECT DISTINCT {_QUALIFIED_TEST_SQL} "
                "FROM file "
                "JOIN symbol ON symbol.file_id=file.id "
                "JOIN touch ON touch.symbol_id=symbol.id "
                "JOIN case_stage ON case_stage.id=touch.case_stage_id "
                "JOIN stage ON stage.id=case_stage.stage_id "
                "WHERE file.path=? AND case_stage.test!=''",
                (file,),
            )
        }

    def tests_touching_func(self, file: str, qualname: str) -> set[str]:
        """Stage-prefixed tests that entered `qualname` in `file` (function-level)."""
        return {
            row[0]
            for row in self._conn.execute(
                f"SELECT DISTINCT {_QUALIFIED_TEST_SQL} "
                "FROM file "
                "JOIN symbol ON symbol.file_id=file.id "
                "JOIN touch ON touch.symbol_id=symbol.id "
                "JOIN case_stage ON case_stage.id=touch.case_stage_id "
                "JOIN stage ON stage.id=case_stage.stage_id "
                "WHERE file.path=? AND symbol.qualname=? AND case_stage.test!=''",
                (file, qualname),
            )
        }

    def file_has_touch_rows(self, file: str) -> bool:
        """True iff any instrumented test entered a function in `file`."""
        row = self._conn.execute(
            "SELECT 1 "
            "FROM file "
            "JOIN symbol ON symbol.file_id=file.id "
            "JOIN touch ON touch.symbol_id=symbol.id "
            "JOIN case_stage ON case_stage.id=touch.case_stage_id "
            "WHERE file.path=? AND case_stage.test!='' LIMIT 1",
            (file,),
        ).fetchone()
        return row is not None

    # -- universe / per-stage --

    def known_tests(self) -> set[str]:
        """Every stage-prefixed test with coverage data."""
        return {
            row[0]
            for row in self._conn.execute(
                f"SELECT DISTINCT {_QUALIFIED_TEST_SQL} "
                "FROM touch JOIN case_stage ON case_stage.id=touch.case_stage_id "
                "JOIN stage ON stage.id=case_stage.stage_id "
                "WHERE case_stage.test!=''"
            )
        }

    def per_test_footprint(self) -> dict[str, int]:
        """`{test -> functions entered}` over all stage-prefixed tests."""
        return {
            row[0]: row[1]
            for row in self._conn.execute(
                f"SELECT {_QUALIFIED_TEST_SQL}, COUNT(*) "
                "FROM touch JOIN case_stage ON case_stage.id=touch.case_stage_id "
                "JOIN stage ON stage.id=case_stage.stage_id "
                "WHERE case_stage.test!='' GROUP BY case_stage.id"
            )
        }

    def instrumented_stages(self) -> set[str]:
        """Stage names the DB has data for — the stages coverage may narrow."""
        return {stage for stage, _ in map(split_stage, self.known_tests()) if stage}

    def known_by_stage(self) -> dict[str, set[str]]:
        """`{stage -> {bare nodeid, ...}}` over all known tests."""
        out: dict[str, set[str]] = {}
        for test in self.known_tests():
            stage, nodeid = split_stage(test)
            if stage:
                out.setdefault(stage, set()).add(nodeid)
        return out

    def known_by_family(self) -> dict[str, set[str]]:
        """`{stage family -> {bare nodeid, ...}}` — a stage's shards unioned."""
        out: dict[str, set[str]] = {}
        for test in self.known_tests():
            stage, nodeid = split_stage(test)
            if stage:
                out.setdefault(stage_family(stage), set()).add(nodeid)
        return out

    # -- forward lookup (debug / explain-why) --

    def files_touched_by(self, test: str) -> list[tuple[str, str]]:
        """`(file, qualname)` rows for a stage-prefixed `test`."""
        stage, nodeid = split_stage(test)
        predicate = "case_stage.test=?"
        parameters: tuple[str, ...] = (nodeid,)
        if stage:
            predicate += " AND stage.name=?"
            parameters += (stage,)
        return [
            (row[0], row[1])
            for row in self._conn.execute(
                "SELECT file.path, symbol.qualname "
                "FROM case_stage "
                "JOIN stage ON stage.id=case_stage.stage_id "
                "JOIN touch ON touch.case_stage_id=case_stage.id "
                "JOIN symbol ON symbol.id=touch.symbol_id "
                "JOIN file ON file.id=symbol.file_id "
                f"WHERE {predicate}",
                parameters,
            )
        ]

    def incomplete_capture_tests(self) -> set[str]:
        """Tests not safe to skip, for either of two independent reasons.

        Only the latter is actually about capture reliability; ``outcome`` is not, and is
        included here purely because it has the same effect on the skip decision -- a test
        that failed outright still needs to keep running regardless of how trustworthy its
        (possibly perfectly complete) coverage is.

        - ``outcome``: no pass was recorded, or a failure was recorded. Skipped
          observations do not invalidate a pass from another attempt of the same stage.
        - ``tainted``: a process saved, but the context channel could not confirm it was
          recording against the right test.
        """
        # Older schema-5 artifacts embed a view that treats any skipped observation
        # as incomplete. Reduce their raw outcomes too, without rewriting the artifact.
        rows = self._conn.execute(
            "SELECT test FROM test_case_meta WHERE test != '' AND "
            "(tainted != 0 OR test NOT IN ("
            f"SELECT {_QUALIFIED_TEST_SQL} "
            "FROM test_result "
            "JOIN case_stage ON case_stage.id=test_result.case_stage_id "
            "JOIN stage ON stage.id=case_stage.stage_id "
            "GROUP BY case_stage.id "
            "HAVING MAX(CASE WHEN outcome='passed' THEN 1 ELSE 0 END)=1 "
            "AND MAX(CASE WHEN outcome NOT IN ('', 'passed', 'skipped') "
            "THEN 1 ELSE 0 END)=0))"
        )
        # Tests that recorded nothing are not selection candidates.
        return {row[0] for row in rows} & self.known_tests()

    # -- coverage-completeness heuristic --

    def untrusted_tests(
        self,
        worker_file: str,
        launch_markers: tuple[tuple[str, str], ...],
        min_funcs: int,
        untrusted_stage_markers: tuple[str, ...] = (),
    ) -> set[str]:
        """Tests missing `worker_file` after driving execution, near-empty, or on an untrusted stage."""
        drove_execution: set[str] = set()
        for file, qual_substr in launch_markers:
            drove_execution |= {
                row[0]
                for row in self._conn.execute(
                    f"SELECT DISTINCT {_QUALIFIED_TEST_SQL} "
                    "FROM file "
                    "JOIN symbol ON symbol.file_id=file.id "
                    "JOIN touch ON touch.symbol_id=symbol.id "
                    "JOIN case_stage ON case_stage.id=touch.case_stage_id "
                    "JOIN stage ON stage.id=case_stage.stage_id "
                    "WHERE file.path=? AND symbol.qualname LIKE ? AND case_stage.test!=''",
                    (file, f"%{qual_substr}%"),
                )
            }
        missing_worker = drove_execution - self.tests_touching_file(worker_file)
        tiny = {
            row[0]
            for row in self._conn.execute(
                f"SELECT {_QUALIFIED_TEST_SQL} "
                "FROM touch JOIN case_stage ON case_stage.id=touch.case_stage_id "
                "JOIN stage ON stage.id=case_stage.stage_id "
                "WHERE case_stage.test!='' "
                "GROUP BY case_stage.id HAVING COUNT(*) < ?",
                (min_funcs,),
            )
        }
        on_untrusted_stage: set[str] = set()
        if untrusted_stage_markers:
            on_untrusted_stage = {
                test
                for test in self.known_tests()
                if any(marker in split_stage(test)[0] for marker in untrusted_stage_markers)
            }
        return missing_worker | tiny | on_untrusted_stage | self.incomplete_capture_tests()

    # -- native file-v1 metadata and reverse lookups --

    def has_native_file_v1(self) -> bool:
        """True iff this TouchDB carries `file-v1` Post-Merge native coverage rows."""
        return self.meta("native_schema") == NATIVE_SCHEMA_VERSION

    def native_host_archs(self) -> frozenset[str]:
        """Host CPU architectures (`'x86_64'`, `'aarch64'`) fused into this TouchDB."""
        if self._native_host_archs is None:
            raw = self.meta("native_host_archs_json")
            self._native_host_archs = frozenset(json.loads(raw)) if raw else frozenset()
        return self._native_host_archs

    def native_covered_stages(self) -> frozenset[str]:
        """Exact stage shard names (e.g. `'A10-PyTorch-1'`) that recorded `>= 1` `<native>` touch row."""
        if self._native_covered_stages is None:
            rows = self._conn.execute(
                "SELECT DISTINCT stage.name "
                "FROM touch "
                "JOIN symbol ON symbol.id=touch.symbol_id "
                "JOIN case_stage ON case_stage.id=touch.case_stage_id "
                "JOIN stage ON stage.id=case_stage.stage_id "
                "WHERE symbol.qualname='<native>' AND case_stage.test!='' AND stage.name!=''"
            )
            self._native_covered_stages = frozenset(r[0] for r in rows)
        return self._native_covered_stages

    def native_covered_stage_families(self) -> frozenset[str]:
        """GPU stage families where EVERY instrumented shard recorded `>= 1` `<native>` touch row."""
        if self._native_covered_families is None:
            cov_stages = self.native_covered_stages()
            inst_stages = self.instrumented_stages()
            blind_families = {stage_family(st) for st in inst_stages if st not in cov_stages}
            self._native_covered_families = (
                frozenset(stage_family(st) for st in cov_stages) - blind_families
            )
        return self._native_covered_families

    def known_native_files(self) -> frozenset[str]:
        """Controlled native repository files tracked in `native_known_files_json`."""
        if self._known_native_files is None:
            raw = self.meta("native_known_files_json")
            self._known_native_files = frozenset(json.loads(raw)) if raw else frozenset()
        return self._known_native_files

    def native_dlopen_initializer_files(self) -> frozenset[str]:
        """Native files reachable from non-registration `.init_array` static constructors."""
        if self._native_dlopen_files is None:
            raw = self.meta("native_dlopen_files_json")
            self._native_dlopen_files = frozenset(json.loads(raw)) if raw else frozenset()
        return self._native_dlopen_files

    def native_weak_hook_symbols(self) -> frozenset[str]:
        """Non-COMDAT `STB_WEAK` hook symbols (`__attribute__((weak))`) preemptible across TUs."""
        if self._native_weak_hooks is None:
            raw = self.meta("native_weak_hooks_json")
            self._native_weak_hooks = frozenset(json.loads(raw)) if raw else frozenset()
        return self._native_weak_hooks

    def _target_cones_map(self) -> dict[str, tuple[frozenset[str], frozenset[str]]]:
        if self._native_target_cones is None:
            raw = self.meta("native_target_cones_json")
            parsed = json.loads(raw) if raw else {}
            self._native_target_cones = {
                k: (frozenset(v[0]), frozenset(v[1])) for k, v in parsed.items()
            }
        return self._native_target_cones

    def has_target_cone_drift_conflict(self, path: str, drift_files: Iterable[str]) -> bool:
        """True if `db_commit..merge_base` `drift_files` intersect `path`'s CMake target cone or parent CMake scope."""
        cones = self._target_cones_map()
        entry = cones.get(path)
        drift_list = list(drift_files)
        if entry is None:
            return bool(drift_list)
        f_direct, f_rev = entry
        for raw_g in drift_list:
            g = canon(raw_g)
            if g == path:
                return True
            if g.startswith(("docs/", "docker/", "enroot/", "cpp/micro_benchmarks/")):
                continue
            if g == "scripts/build_wheel.py":
                return True
            if g.endswith("CMakeLists.txt"):
                cm_dir = posixpath.dirname(g)
                if cm_dir in ("", ".") or path.startswith(f"{cm_dir}/"):
                    return True
            g_entry = cones.get(g)
            if g_entry is None:
                if (
                    g.endswith(("CMakeLists.txt", ".cmake", "Makefile"))
                    or _NATIVE_EXT_RE.search(g)
                    or (g.startswith("cpp/") and not g.startswith("cpp/tests/"))
                ):
                    return True
                continue
            g_direct, g_rev = g_entry
            if (g_direct & f_rev) or (f_direct & g_rev):
                return True
        return False

    def tests_touching_mv2_family(self, family: str) -> set[str]:
        """Stage-prefixed tests touching any native source in `modeling_v2/models/<family>/csrc/`."""
        if self._native_mv2_files is None:
            raw = self.meta("native_mv2_files_json")
            parsed = json.loads(raw) if raw else {}
            self._native_mv2_files = {k: tuple(v) for k, v in parsed.items()}
        out: set[str] = set()
        for fpath in self._native_mv2_files.get(family, ()):
            out |= self.tests_touching_file(fpath)
        return out
