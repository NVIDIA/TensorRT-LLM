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
"""Read-only accessor for a compact merged CBTS touch DB (`cbts_touchmap.sqlite`)."""

from __future__ import annotations

import json
import posixpath
import re
import sqlite3
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Optional

from cbts.blocks import ALWAYS_RUN_STAGE_PREFIX, normalize_test_id
from cbts.coverage.collection.compact_db import canonicalize_path
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME
from cbts.coverage.collection.toolchain_probe import FACTS_SCHEMA, ToolchainFacts

NATIVE_SCHEMA_VERSION = "file-v1"
_UNITTEST_WRAP_RE = re.compile(r"::test_unittests_v2\[(?P<inner>.+)\]$")
_SPLIT_SUFFIX_RE = re.compile(r"-\d+(_of_\d+)?(-cbts)?$")

_WORKER_SENTINEL = "tensorrt_llm/_torch/pyexecutor/py_executor.py"
_LAUNCH_MARKERS: tuple[tuple[str, str], ...] = (
    ("tensorrt_llm/llmapi/llm.py", "generate"),
    ("tensorrt_llm/executor/executor.py", "GenerationExecutor.generate"),
    ("tensorrt_llm/llmapi/engine_client/executor.py", "GenerationExecutor.generate"),
)
_UNTRUSTED_STAGE_MARKERS: tuple[str, ...] = ("-Ray-",)
_MIN_FUNCS = 30
_SCHEMA_VERSION = "5"
_STORAGE_SCHEMA = "compact-v1"

_NATIVE_ONLY_DRAIN_TAINT_REASONS: tuple[str, ...] = tuple(
    "native_cuda_drain_failed native_cuda_overflow_read_failed "
    "native_torch_dispatch_drain_failed native_portal_flush_failed "
    "native_cuda_graph_loss".split()
)
_PARTICIPANT_LOSS_TAINT_REASONS: frozenset[str] = frozenset(
    "did_not_finish_before_deadline subscriber_stopped_recording subscriber_confirmed_dead "
    "context_not_acknowledged unreachable_on_subscribe no_context_channel "
    "context_channel_unreachable pool_env_unavailable context_switch_failed "
    "session_teardown_failed".split()
)
_HARMLESS_DOC_EXTS: tuple[str, ...] = (".md", ".rst", ".txt")
_HARMLESS_TOP_LEVEL_DOCS: frozenset[str] = frozenset(
    "README.md README.rst README.txt SECURITY.md CONTRIBUTING.md CHANGELOG.md CODE_OF_CONDUCT.md".split()
)
_PROVEN_EXTERNAL_TORCH_NAMESPACES: frozenset[str] = frozenset(
    "aten prim prims profiler inductor quantized c10d c10d_functional _c10d_functional "
    "torchvision torchaudio autograd higher_order".split()
)
_PROVEN_EXTERNAL_SO_PREFIXES: tuple[str, ...] = tuple(
    "libc.so libm.so libdl.so libpthread.so librt.so libstdc++.so libgcc_s.so ld-linux "
    "libpython libsqlite3.so _sqlite3 libz.so libzstd.so libssl.so libcrypto.so libcuda.so "
    "libcudart.so libcublas libcudnn libcufft libcurand libcusolver libcusparse libnvrtc "
    "libnvJitLink libnccl.so libtorch libc10 libshm.so libucp.so libuct.so libucs.so libucm.so".split()
)
_PROVEN_EXTERNAL_PY_MODULES: frozenset[str] = frozenset(
    "builtins sqlite3 _sqlite3 ctypes os sys math operator functools collections "
    "collections.abc unittest.mock mock".split()
)

_DEFAULT_FACTS = ToolchainFacts()
_QUALIFIED_TEST_SQL = (
    "CASE WHEN case_stage.test='' THEN '' "
    "WHEN stage.name='' THEN case_stage.test "
    "ELSE stage.name || '/' || case_stage.test END"
)
_TOUCH_JOIN_SQL = (
    "FROM file JOIN symbol ON symbol.file_id=file.id "
    "JOIN touch ON touch.symbol_id=symbol.id "
    "JOIN case_stage ON case_stage.id=touch.case_stage_id "
    "JOIN stage ON stage.id=case_stage.stage_id"
)


def merge_toolchain_facts(
    a: Optional[ToolchainFacts], b: Optional[ToolchainFacts]
) -> Optional[ToolchainFacts]:
    """Union two `ToolchainFacts` profiles without losing host/repo couplings."""
    if a is None or b is None:
        return b if a is None else a

    def _u(ta: tuple[str, ...], tb: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*ta, *tb)))

    merged_scan = {
        k: tuple(
            sorted(
                set(a.source_scan_prefix_map.get(k, ())) | set(b.source_scan_prefix_map.get(k, ()))
            )
        )
        for k in sorted(set(a.source_scan_prefix_map) | set(b.source_scan_prefix_map))
    }
    return ToolchainFacts(
        schema=a.schema or b.schema or FACTS_SCHEMA,
        cxx_compiler=a.cxx_compiler or b.cxx_compiler,
        cuda_compiler=a.cuda_compiler or b.cuda_compiler,
        clone_suffixes=_u(a.clone_suffixes, b.clone_suffixes),
        synth_init_patterns=_u(a.synth_init_patterns, b.synth_init_patterns),
        nvcc_sti_patterns=_u(a.nvcc_sti_patterns, b.nvcc_sti_patterns),
        cuda_stub_markers=_u(a.cuda_stub_markers, b.cuda_stub_markers),
        cuda_rt_prefixes=_u(a.cuda_rt_prefixes, b.cuda_rt_prefixes),
        ignored_init_data_patterns=_u(a.ignored_init_data_patterns, b.ignored_init_data_patterns),
        cxx_abi_prefixes=_u(a.cxx_abi_prefixes, b.cxx_abi_prefixes),
        sys_weak_undef_prefixes=_u(a.sys_weak_undef_prefixes, b.sys_weak_undef_prefixes),
        external_namespaces=_u(a.external_namespaces, b.external_namespaces),
        framework_reg_prefixes=_u(a.framework_reg_prefixes, b.framework_reg_prefixes),
        driver_wrapper_prefixes=tuple(
            sorted(set(a.driver_wrapper_prefixes) | set(b.driver_wrapper_prefixes))
        ),
        source_scan_prefix_map=merged_scan,
        source_scan_keywords={**b.source_scan_keywords, **a.source_scan_keywords},
    )


def query_untainted_native_stages(con: sqlite3.Connection) -> list[tuple[int, str]]:
    """Return `(stage_id, stage_name)` for stages with `<native>` hits and no native/session taint."""
    candidates = [
        (int(sid), str(sname))
        for sid, sname in con.execute(
            "SELECT DISTINCT stage.id, stage.name FROM touch "
            "JOIN symbol ON symbol.id=touch.symbol_id "
            "JOIN case_stage ON case_stage.id=touch.case_stage_id "
            "JOIN stage ON stage.id=case_stage.stage_id "
            "WHERE symbol.qualname=? AND case_stage.test!='' AND stage.name!=''",
            (NATIVE_TOUCH_QUALNAME,),
        )
    ]
    if not candidates:
        return []
    tainted_sids = {
        int(r[0])
        for r in con.execute(
            "SELECT DISTINCT case_stage.stage_id FROM taint "
            "JOIN case_stage ON case_stage.id=taint.case_stage_id "
            "WHERE case_stage.test='' "
            "OR (taint.reason LIKE 'native_%' AND taint.reason != 'native_cuda_graph_loss')"
        )
    }
    for sid, reason in con.execute(
        "SELECT DISTINCT process.stage_id, taint.reason FROM taint JOIN process ON process.id=taint.process_id"
    ):
        r_str = str(reason)
        if (r_str.startswith("native_") and r_str != "native_cuda_graph_loss") or (
            r_str in _PARTICIPANT_LOSS_TAINT_REASONS
        ):
            tainted_sids.add(int(sid))
    has_results = con.execute("SELECT 1 FROM test_result LIMIT 1").fetchone() is not None
    passed_sids = (
        {
            int(r[0])
            for r in con.execute(
                "SELECT DISTINCT case_stage.stage_id FROM test_result "
                "JOIN case_stage ON case_stage.id=test_result.case_stage_id "
                "WHERE test_result.outcome='passed'"
            )
        }
        if has_results
        else set()
    )
    return [
        (sid, sname)
        for sid, sname in candidates
        if sid not in tainted_sids and (not has_results or sid in passed_sids)
    ]


def canon(path: str) -> str:
    return canonicalize_path(path)


def is_harmless_native_drift_path(path: str) -> bool:
    """Return True iff `path` is pure documentation strictly harmless to native builds/tests."""
    if not isinstance(path, str) or not path or "\x00" in path:
        return False
    raw = path.strip()
    if not raw or raw.startswith("/"):
        return False
    while raw.startswith("./"):
        raw = raw[2:]
    norm = posixpath.normpath(canon(raw))
    if not norm or norm in (".", "..") or norm.startswith(("/", "../")) or "/../" in f"/{norm}/":
        return False
    if "/" not in norm:
        if norm in _HARMLESS_TOP_LEVEL_DOCS:
            return True
        if norm in ("LICENSE", "LICENCE") or norm.startswith(
            ("LICENSE.", "LICENSE-", "LICENCE.", "LICENCE-")
        ):
            return "." not in norm or norm.lower().endswith(_HARMLESS_DOC_EXTS)
        return False
    if norm.startswith("docs/"):
        base = posixpath.basename(norm)
        low = base.lower()
        return (
            base != "CMakeLists.txt"
            and not low.startswith("requirements")
            and low.endswith(_HARMLESS_DOC_EXTS)
        )
    return False


def _is_proven_external_lib_or_module(so_base: str, raw_target: str) -> bool:
    if not so_base and not raw_target:
        return True
    if raw_target in _PROVEN_EXTERNAL_PY_MODULES or raw_target.startswith(
        ("numpy.", "scipy.", "unittest.mock.")
    ):
        return True
    if "tensorrt_llm" in raw_target or "trtllm" in raw_target:
        return False
    return any(so_base.startswith(pfx) for pfx in _PROVEN_EXTERNAL_SO_PREFIXES)


def _is_potentially_in_repo_portal(portal_key: str, facts: Optional[ToolchainFacts] = None) -> bool:
    """Return True unless `portal_key` is a proven external/stdlib/framework event (#39)."""
    if (
        not isinstance(portal_key, str)
        or not portal_key
        or (portal_key.startswith("<") and portal_key.endswith(">"))
    ):
        return False
    active_facts = facts or _DEFAULT_FACTS
    ext_torch_ns = _PROVEN_EXTERNAL_TORCH_NAMESPACES | frozenset(active_facts.external_namespaces)
    if portal_key.startswith("torch_op:"):
        op_body = portal_key[len("torch_op:") :]
        return (op_body.split("::", 1)[0] if "::" in op_body else "") not in ext_torch_ns
    if portal_key.startswith("portal:"):
        so_or_mod, _, qual = portal_key[len("portal:") :].partition(":")
        if so_or_mod == "torch_classes":
            return (qual.split(".", 1)[0] if "." in qual else "") not in ext_torch_ns
        return not _is_proven_external_lib_or_module(posixpath.basename(so_or_mod), so_or_mod)
    if portal_key.startswith("so_sym:"):
        so_b, _, _ = portal_key[len("so_sym:") :].partition(":")
        return not _is_proven_external_lib_or_module(posixpath.basename(so_b), so_b)
    if portal_key.startswith("cuda_kernel:"):
        kern = portal_key[len("cuda_kernel:") :]
        if "tensorrt_llm" in kern or "trtllm" in kern or "fastertransformer" in kern:
            return True
        ext_kern_pfxs = tuple(
            p
            for p in active_facts.std_or_framework_mangled_prefixes
            if p not in ("_ZSt", "_ZNSt", "_ZNKSt")
        ) + ("ncclDevKernel", "ncclKernel")
        return not (
            kern.startswith(ext_kern_pfxs)
            or any(f"{ns}::" in kern for ns in active_facts.external_namespaces if ns != "std")
        )
    return True


def split_stage(test: str) -> tuple[str, str]:
    stage, sep, nodeid = test.partition("/")
    return (stage, nodeid) if sep else ("", test)


def stage_family(stage: str) -> str:
    return _SPLIT_SUFFIX_RE.sub("", stage)


def unwrap_unittest(nodeid: str) -> Optional[str]:
    m = _UNITTEST_WRAP_RE.search(nodeid)
    return m.group("inner") if m else None


def db_key(entry: str) -> Optional[str]:
    e = normalize_test_id(entry)
    if e.startswith("unittest/"):
        return f"test_unittests.py::test_unittests_v2[{e}]"
    return None if " -k " in e else e


class TouchDB:
    """Read-only view over a merged `cbts_touchmap.sqlite`."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._cache: dict[str, Any] = {}

    @classmethod
    def open(cls, sqlite_path: Path | str) -> "TouchDB":
        """Open the DB read-only (`mode=ro`) and verify the compact schema."""
        path = Path(sqlite_path).resolve()
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        except sqlite3.Error as exc:
            raise ValueError(f"{path}: unable to open compact touch database: {exc}") from exc
        try:
            cols = {
                tbl: {row[1] for row in conn.execute(f"PRAGMA table_info({tbl})")}
                for tbl in ("touch", "touch_rows", "test_case_meta")
            }
            metadata = dict(conn.execute("SELECT key, value FROM meta"))
        except sqlite3.Error as exc:
            conn.close()
            raise ValueError(f"{path}: unable to read compact touch database: {exc}") from exc
        if (
            not {"case_stage_id", "symbol_id"} <= cols["touch"]
            or not {"test", "file", "qualname", "stage"} <= cols["touch_rows"]
            or not {"test", "stage", "outcome", "tainted"} <= cols["test_case_meta"]
            or metadata.get("schema_version") != _SCHEMA_VERSION
            or metadata.get("storage_schema") != _STORAGE_SCHEMA
        ):
            conn.close()
            raise ValueError(
                f"unexpected compact touch schema, touch_columns={sorted(cols['touch'])}, "
                f"row_columns={sorted(cols['touch_rows'])}, test_meta_columns={sorted(cols['test_case_meta'])}, "
                f"schema_version={metadata.get('schema_version')}, storage_schema={metadata.get('storage_schema')}"
            )
        return cls(conn)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "TouchDB":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        try:
            row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        except sqlite3.OperationalError:
            return default
        return row[0] if row is not None else default

    def _meta_frozenset(self, meta_key: str) -> frozenset[str]:
        if meta_key not in self._cache:
            raw = self.meta(meta_key)
            self._cache[meta_key] = frozenset(json.loads(raw)) if raw else frozenset()
        return self._cache[meta_key]

    def _query_tests(self, body_sql: str, params: tuple[object, ...] = ()) -> set[str]:
        return {
            str(r[0])
            for r in self._conn.execute(f"SELECT DISTINCT {_QUALIFIED_TEST_SQL} {body_sql}", params)
        }

    def schema_version(self) -> Optional[str]:
        return self.meta("schema_version")

    def collection_commit(self) -> Optional[str]:
        return self.meta("commit") or self.meta("collection_commit")

    def toolchain_facts(self) -> Optional[ToolchainFacts]:
        """Deserialized `ToolchainFacts` from `native_toolchain_facts_json`, or `None`."""
        if "toolchain_facts" not in self._cache:
            raw = self.meta("native_toolchain_facts_json")
            facts: Optional[ToolchainFacts] = None
            if raw:
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        facts = ToolchainFacts.from_dict(parsed)
                except ValueError:
                    facts = None
            self._cache["toolchain_facts"] = facts
        return self._cache["toolchain_facts"]

    def tests_touching_file(self, file: str) -> set[str]:
        return self._query_tests(
            f"{_TOUCH_JOIN_SQL} WHERE file.path=? AND case_stage.test!=''", (file,)
        )

    def tests_touching_func(self, file: str, qualname: str) -> set[str]:
        return self._query_tests(
            f"{_TOUCH_JOIN_SQL} WHERE file.path=? AND symbol.qualname=? AND case_stage.test!=''",
            (file, qualname),
        )

    def file_has_touch_rows(self, file: str) -> bool:
        return (
            self._conn.execute(
                "SELECT 1 FROM file JOIN symbol ON symbol.file_id=file.id "
                "JOIN touch ON touch.symbol_id=symbol.id "
                "JOIN case_stage ON case_stage.id=touch.case_stage_id "
                "WHERE file.path=? AND case_stage.test!='' LIMIT 1",
                (file,),
            ).fetchone()
            is not None
        )

    def known_tests(self) -> set[str]:
        return self._query_tests(
            "FROM touch JOIN case_stage ON case_stage.id=touch.case_stage_id "
            "JOIN stage ON stage.id=case_stage.stage_id WHERE case_stage.test!=''"
        )

    def per_test_footprint(self) -> dict[str, int]:
        return {
            str(r[0]): int(r[1])
            for r in self._conn.execute(
                f"SELECT {_QUALIFIED_TEST_SQL}, "
                "SUM(CASE WHEN file.path != ? AND symbol.qualname != ? THEN 1 ELSE 0 END) "
                f"{_TOUCH_JOIN_SQL} WHERE case_stage.test!='' GROUP BY case_stage.id",
                (NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME),
            )
        }

    def instrumented_stages(self) -> set[str]:
        return {stage for stage, _ in map(split_stage, self.known_tests()) if stage}

    def _group_known(self, key_fn: Callable[[str], str]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for test in self.known_tests():
            stage, nodeid = split_stage(test)
            if stage:
                out.setdefault(key_fn(stage), set()).add(nodeid)
        return out

    def known_by_stage(self) -> dict[str, set[str]]:
        return self._group_known(lambda s: s)

    def known_by_family(self) -> dict[str, set[str]]:
        return self._group_known(stage_family)

    def files_touched_by(self, test: str) -> list[tuple[str, str]]:
        stage, nodeid = split_stage(test)
        where = "case_stage.test=?" + (" AND stage.name=?" if stage else "")
        params: tuple[str, ...] = (nodeid, stage) if stage else (nodeid,)
        return [
            (r[0], r[1])
            for r in self._conn.execute(
                f"SELECT file.path, symbol.qualname {_TOUCH_JOIN_SQL} WHERE {where}", params
            )
        ]

    def incomplete_capture_tests(self) -> set[str]:
        ph = ",".join("?" for _ in _NATIVE_ONLY_DRAIN_TAINT_REASONS)
        params = (*_NATIVE_ONLY_DRAIN_TAINT_REASONS, *_NATIVE_ONLY_DRAIN_TAINT_REASONS)
        flagged = self._query_tests(
            "FROM case_stage JOIN stage ON stage.id=case_stage.stage_id WHERE case_stage.test != '' AND ("
            f"EXISTS (SELECT 1 FROM taint WHERE taint.case_stage_id=case_stage.id AND taint.reason NOT IN ({ph})) "
            "OR EXISTS (SELECT 1 FROM taint JOIN case_stage AS empty_cs ON empty_cs.id=taint.case_stage_id "
            f"WHERE empty_cs.stage_id=case_stage.stage_id AND empty_cs.test='' AND taint.reason NOT IN ({ph})) "
            "OR case_stage.id NOT IN ("
            "SELECT case_stage_id FROM test_result GROUP BY case_stage_id "
            "HAVING MAX(CASE WHEN outcome='passed' THEN 1 ELSE 0 END)=1 "
            "AND MAX(CASE WHEN outcome NOT IN ('', 'passed', 'skipped') THEN 1 ELSE 0 END)=0))",
            params,
        )
        return flagged & self.known_tests()

    def untrusted_tests(
        self,
        worker_file: str,
        launch_markers: tuple[tuple[str, str], ...],
        min_funcs: int,
        untrusted_stage_markers: tuple[str, ...] = (),
    ) -> set[str]:
        drove: set[str] = set()
        for file, qual_substr in launch_markers:
            drove |= self._query_tests(
                f"{_TOUCH_JOIN_SQL} WHERE file.path=? AND symbol.qualname LIKE ? AND case_stage.test!=''",
                (file, f"%{qual_substr}%"),
            )
        missing_worker = drove - self.tests_touching_file(worker_file)
        tiny = {
            str(r[0])
            for r in self._conn.execute(
                f"SELECT {_QUALIFIED_TEST_SQL} {_TOUCH_JOIN_SQL} WHERE case_stage.test!='' GROUP BY case_stage.id "
                "HAVING SUM(CASE WHEN file.path != ? AND symbol.qualname != ? THEN 1 ELSE 0 END) < ?",
                (NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME, min_funcs),
            )
        }
        on_untrusted = (
            {
                t
                for t in self.known_tests()
                if any(m in split_stage(t)[0] for m in untrusted_stage_markers)
            }
            if untrusted_stage_markers
            else set()
        )
        return missing_worker | tiny | on_untrusted | self.incomplete_capture_tests()

    def has_native_file_v1(self) -> bool:
        return (
            self.meta("native_schema") == NATIVE_SCHEMA_VERSION and self.meta("spool_only") != "1"
        )

    def has_driver_wrapper_hook(self) -> bool:
        return self.meta("native_cuda_dlsym_hook") == "1"

    def native_host_archs(self) -> frozenset[str]:
        return self._meta_frozenset("native_host_archs_json")

    def _raw_eligible_native_stages(self) -> frozenset[str]:
        if self.meta("spool_only") == "1":
            return frozenset()
        return frozenset(sname for _, sname in query_untainted_native_stages(self._conn))

    def native_covered_stages(self) -> frozenset[str]:
        if "native_covered_stages" not in self._cache:
            raw_eligible = self._raw_eligible_native_stages()
            raw_verified_json = self.meta("native_verified_stages_json")
            if raw_verified_json is not None:
                try:
                    parsed = json.loads(raw_verified_json)
                except ValueError:
                    parsed = []
                verified = (
                    frozenset(str(x) for x in parsed if isinstance(x, str))
                    if isinstance(parsed, list)
                    else frozenset()
                )
                self._cache["native_covered_stages"] = raw_eligible & verified
            else:
                try:
                    has_diag = (
                        self._conn.execute(
                            "SELECT 1 FROM process_diagnostic pd JOIN process p ON p.id=pd.process_id "
                            "WHERE p.uid NOT LIKE '%/cbts_native_spool%' LIMIT 1"
                        ).fetchone()
                        is not None
                    )
                except sqlite3.OperationalError:
                    has_diag = False
                self._cache["native_covered_stages"] = frozenset() if has_diag else raw_eligible
        return self._cache["native_covered_stages"]

    def native_covered_stage_families(
        self, groovy_stages: Optional[Mapping[str, object]] = None
    ) -> frozenset[str]:
        if "native_covered_families" not in self._cache:
            cov_stages = self.native_covered_stages()
            blind = {stage_family(st) for st in self.instrumented_stages() if st not in cov_stages}
            self._cache["native_covered_families"] = (
                frozenset(stage_family(st) for st in cov_stages) - blind
            )
        base_families: frozenset[str] = self._cache["native_covered_families"]
        if groovy_stages is None:
            return base_families
        cov_stages = self.native_covered_stages()
        scheduled: set[str] = set()
        missing: set[str] = set()
        for raw_name in groovy_stages:
            sname = str(raw_name)
            if (
                not sname
                or "_Nodes" in sname
                or sname.startswith(ALWAYS_RUN_STAGE_PREFIX)
                or any(m in sname for m in _UNTRUSTED_STAGE_MARKERS)
            ):
                continue
            norm_s = sname.removesuffix("-cbts")
            fam = stage_family(norm_s)
            scheduled.add(fam)
            if norm_s not in cov_stages and sname not in cov_stages:
                missing.add(fam)
        return (base_families & scheduled) - missing

    def native_unresolved_portal_cases(self) -> tuple[frozenset[str], frozenset[str]]:
        if "unresolved_portals" not in self._cache:
            named_tests: set[str] = set()
            empty_stages: set[str] = set()
            facts = self.toolchain_facts()

            def _record(sname: str, test: str) -> None:
                if test == "":
                    if sname:
                        empty_stages.add(sname)
                else:
                    named_tests.add(f"{sname}/{test}" if sname else test)

            for sname_raw, test_raw, qual_raw in self._conn.execute(
                f"SELECT stage.name, case_stage.test, symbol.qualname {_TOUCH_JOIN_SQL} WHERE file.path=?",
                (NATIVE_PORTAL_SENTINEL,),
            ):
                if _is_potentially_in_repo_portal(str(qual_raw), facts):
                    _record(str(sname_raw), str(test_raw))

            for sname_raw, test_raw in self._conn.execute(
                "SELECT stage.name, case_stage.test FROM taint "
                "JOIN case_stage ON case_stage.id=taint.case_stage_id "
                "JOIN stage ON stage.id=case_stage.stage_id WHERE taint.reason='native_cuda_graph_loss'"
            ):
                _record(str(sname_raw), str(test_raw))

            self._cache["unresolved_portals"] = (frozenset(named_tests), frozenset(empty_stages))
        return self._cache["unresolved_portals"]

    def native_collection_time_stages(
        self, files: Optional[Iterable[str]] = None
    ) -> frozenset[str]:
        _, empty_unresolved = self.native_unresolved_portal_cases()
        if files is None:
            rows = self._conn.execute(
                "SELECT DISTINCT stage.name FROM touch JOIN symbol ON symbol.id=touch.symbol_id "
                "JOIN case_stage ON case_stage.id=touch.case_stage_id JOIN stage ON stage.id=case_stage.stage_id "
                "WHERE case_stage.test='' AND stage.name!='' AND symbol.qualname=?",
                (NATIVE_TOUCH_QUALNAME,),
            )
            return frozenset(str(r[0]) for r in rows) | empty_unresolved
        target_files = sorted({canon(f) for f in files if isinstance(f, str) and f})
        if not target_files:
            return frozenset()
        ph = ",".join("?" for _ in target_files)
        rows = self._conn.execute(
            f"SELECT DISTINCT stage.name {_TOUCH_JOIN_SQL} "
            f"WHERE case_stage.test='' AND stage.name!='' AND symbol.qualname=? AND file.path IN ({ph})",
            (NATIVE_TOUCH_QUALNAME, *target_files),
        )
        return frozenset(str(r[0]) for r in rows) | empty_unresolved

    def known_native_files(self) -> frozenset[str]:
        return self._meta_frozenset("native_known_files_json")

    def native_dlopen_initializer_files(self) -> frozenset[str]:
        return self._meta_frozenset("native_dlopen_files_json")

    def native_weak_hook_symbols(self) -> frozenset[str]:
        return self._meta_frozenset("native_weak_hooks_json")

    def has_target_cone_drift_conflict(
        self, path: str, drift_files: Optional[Iterable[str]]
    ) -> bool:
        del path
        return drift_files is None or any(
            not isinstance(g, str) or not is_harmless_native_drift_path(g) for g in drift_files
        )

    def mv2_family_files(self, family: str) -> tuple[str, ...]:
        if "native_mv2_files" not in self._cache:
            raw = self.meta("native_mv2_files_json")
            self._cache["native_mv2_files"] = {
                k: tuple(v) for k, v in (json.loads(raw) if raw else {}).items()
            }
        return self._cache["native_mv2_files"].get(family, ())

    def tests_touching_mv2_family(self, family: str) -> set[str]:
        out: set[str] = set()
        for fpath in self.mv2_family_files(family):
            out |= self.tests_touching_file(fpath)
        return out
