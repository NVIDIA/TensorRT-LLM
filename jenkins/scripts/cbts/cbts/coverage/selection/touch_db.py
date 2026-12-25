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

import contextlib
import functools
import importlib.metadata
import importlib.util
import json
import posixpath
import re
import sqlite3
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any, Optional

from cbts.blocks import ALWAYS_RUN_STAGE_PREFIX, infer_stage_host_arch, normalize_test_id
from cbts.coverage.collection.compact_db import canonicalize_path
from cbts.coverage.collection.native_runtime import (
    NATIVE_PORTAL_SENTINEL,
    NATIVE_REPORT_ONLY_QUALNAME,
    NATIVE_TOUCH_QUALNAME,
    is_native_cbts_stage,
)
from cbts.coverage.collection.toolchain_probe import FACTS_SCHEMA, ToolchainFacts

NATIVE_SCHEMA_VERSION = "file-v3"
_UNITTEST_WRAP_RE = re.compile(r"::test_unittests_v2\[(?P<inner>.+)\]$")
_SPLIT_SUFFIX_RE = re.compile(r"-\d+(_of_\d+)?(-cbts)?$")
REAL_TRACKER_UID_RE = re.compile(r"\.X[A-Za-z0-9_-]{8}\.pid\d+$")

_WORKER_SENTINEL = "tensorrt_llm/_torch/pyexecutor/py_executor.py"
_LAUNCH_MARKERS: tuple[tuple[str, str], ...] = (
    ("tensorrt_llm/llmapi/llm.py", "generate"),
    ("tensorrt_llm/executor/executor.py", "GenerationExecutor.generate"),
    ("tensorrt_llm/llmapi/engine_client/executor.py", "GenerationExecutor.generate"),
)
_UNTRUSTED_STAGE_MARKERS, _MIN_FUNCS = ("-Ray-",), 30
_SCHEMA_VERSION, _STORAGE_SCHEMA = "5", "compact-v1"

_NATIVE_ONLY_DRAIN_TAINT_REASONS: tuple[str, ...] = tuple(
    "native_cuda_drain_failed native_cuda_overflow_read_failed native_cuda_loss_read_failed "
    "native_torch_dispatch_drain_failed native_portal_flush_failed native_cuda_graph_loss "
    "native_cuda_hook_abi_mismatch".split()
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
_STDLIB_PY_MODULES: frozenset[str] = sys.stdlib_module_names | frozenset(sys.builtin_module_names)
_DEFAULT_FACTS = ToolchainFacts()
_QUALIFIED_TEST_SQL = (
    "CASE WHEN case_stage.test='' THEN '' WHEN stage.name='' THEN case_stage.test "
    "ELSE stage.name || '/' || case_stage.test END"
)
_TOUCH_JOIN_SQL = (
    "FROM file JOIN symbol ON symbol.file_id=file.id JOIN touch ON touch.symbol_id=symbol.id "
    "JOIN case_stage ON case_stage.id=touch.case_stage_id JOIN stage ON stage.id=case_stage.stage_id"
)
_NON_PY_CTE_SQL = (
    "WITH non_py(id) AS MATERIALIZED ("
    "SELECT sym.id FROM symbol sym JOIN file f ON f.id = sym.file_id "
    "WHERE f.path = ? OR sym.qualname IN (?, ?)), "
)


def merge_toolchain_facts(
    a: Optional[ToolchainFacts], b: Optional[ToolchainFacts]
) -> Optional[ToolchainFacts]:
    """Union two `ToolchainFacts` profiles dynamically across all dataclass fields."""
    if a is None or b is None:
        return b if a is None else a
    kw: dict[str, Any] = {}
    for f in fields(ToolchainFacts):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if f.name == "schema":
            kw[f.name] = va or vb or FACTS_SCHEMA
        elif f.name == "driver_wrapper_prefixes":
            kw[f.name] = tuple(sorted(set(va) | set(vb)))
        elif isinstance(va, tuple) or isinstance(vb, tuple):
            kw[f.name] = tuple(dict.fromkeys((*va, *vb)))
        elif f.name == "source_scan_prefix_map":
            kw[f.name] = {
                k: tuple(sorted(set(va.get(k, ())) | set(vb.get(k, ()))))
                for k in sorted(set(va) | set(vb))
            }
        elif isinstance(va, dict) or isinstance(vb, dict):
            kw[f.name] = {**vb, **va}
        else:
            kw[f.name] = va or vb
    return ToolchainFacts(**kw)


def _has_native_touch_table(con: sqlite3.Connection) -> bool:
    return (
        con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_touch'"
        ).fetchone()
        is not None
    )


def query_native_touch_stages(
    con: sqlite3.Connection,
    *,
    require_named_test: bool = True,
    only_empty_test: bool = False,
) -> list[tuple[int, str]]:
    """Return `(stage_id, stage_name)` for stages with verified native file touches."""
    pred = (
        " AND cs.test=''" if only_empty_test else (" AND cs.test!=''" if require_named_test else "")
    )
    if _has_native_touch_table(con):
        nt_kinds = "('file', 'retention')" if only_empty_test else "('file')"
        rows = con.execute(
            "SELECT s.id, s.name FROM stage s WHERE s.name != '' AND EXISTS ("
            f"SELECT 1 FROM case_stage cs WHERE cs.stage_id = s.id{pred} AND EXISTS ("
            f"SELECT 1 FROM native_touch nt WHERE nt.case_stage_id = cs.id AND nt.kind IN {nt_kinds}))"
        ).fetchall()
        if rows:
            return [(int(sid), str(sname)) for sid, sname in rows]
    return [
        (int(sid), str(sname))
        for sid, sname in con.execute(
            "WITH nat_sym(id) AS MATERIALIZED (SELECT id FROM symbol WHERE qualname = ?), "
            "nat_bounds AS (SELECT MIN(id) AS lo, MAX(id) AS hi FROM nat_sym) "
            "SELECT s.id, s.name FROM stage s, nat_bounds nb "
            "WHERE nb.lo IS NOT NULL AND s.name != '' AND EXISTS ("
            f"SELECT 1 FROM case_stage cs WHERE cs.stage_id = s.id{pred} AND EXISTS ("
            "SELECT 1 FROM touch tc WHERE tc.case_stage_id = cs.id "
            "AND tc.symbol_id BETWEEN nb.lo AND nb.hi AND tc.symbol_id IN (SELECT id FROM nat_sym)))",
            (NATIVE_TOUCH_QUALNAME,),
        )
    ]


def query_untainted_native_stages(con: sqlite3.Connection) -> list[tuple[int, str]]:
    """Return `(stage_id, stage_name)` for stages with `<native>` hits and no native/session taint."""
    if not (candidates := query_native_touch_stages(con, require_named_test=True)):
        return []
    tainted_sids = {
        int(sid)
        for (sid,) in con.execute(
            "SELECT DISTINCT case_stage.stage_id FROM taint "
            "JOIN case_stage ON case_stage.id=taint.case_stage_id "
            "WHERE case_stage.test='' OR taint.kind='attribution' "
            "OR (taint.reason LIKE 'native_%' AND taint.reason != 'native_cuda_graph_loss')"
        )
    } | {
        int(sid)
        for sid, kind, r in con.execute(
            "SELECT DISTINCT process.stage_id, taint.kind, taint.reason "
            "FROM taint JOIN process ON process.id=taint.process_id "
            "JOIN case_stage ON case_stage.id=taint.case_stage_id "
            "WHERE case_stage.test='' OR taint.reason!='subscriber_confirmed_dead'"
        )
        if str(kind) == "attribution"
        or ((rs := str(r)).startswith("native_") and rs != "native_cuda_graph_loss")
        or rs in _PARTICIPANT_LOSS_TAINT_REASONS
    }
    passed_sids = {
        int(sid)
        for (sid,) in con.execute(
            "SELECT DISTINCT case_stage.stage_id FROM test_result "
            "JOIN case_stage ON case_stage.id=test_result.case_stage_id WHERE test_result.outcome='passed'"
        )
    }
    has_results = bool(passed_sids) or (
        con.execute("SELECT 1 FROM test_result LIMIT 1").fetchone() is not None
    )
    return [
        (s, n)
        for s, n in candidates
        if s not in tainted_sids and (not has_results or s in passed_sids)
    ]


def canon(path: str) -> str:
    return canonicalize_path(path)


def is_harmless_native_drift_path(path: str) -> bool:
    """Return True iff `path` is pure documentation strictly harmless to native builds/tests."""
    if (
        not isinstance(path, str)
        or "\x00" in path
        or not (raw := path.strip())
        or raw.startswith("/")
    ):
        return False
    norm = posixpath.normpath(canon(raw))
    if not norm or norm in (".", "..") or norm.startswith(("/", "../")) or "/../" in f"/{norm}/":
        return False
    if "/" not in norm:
        return norm in _HARMLESS_TOP_LEVEL_DOCS or (
            (
                norm in ("LICENSE", "LICENCE")
                or norm.startswith(("LICENSE.", "LICENSE-", "LICENCE.", "LICENCE-"))
            )
            and ("." not in norm or norm.lower().endswith(_HARMLESS_DOC_EXTS))
        )
    base = posixpath.basename(norm)
    return (
        norm.startswith("docs/")
        and base != "CMakeLists.txt"
        and not base.lower().startswith("requirements")
        and base.lower().endswith(_HARMLESS_DOC_EXTS)
    )


@functools.lru_cache(maxsize=256)
def _is_external_py_top_module(top: str) -> bool:
    if not top or not top.isidentifier() or top in ("tensorrt_llm", "trtllm"):
        return False
    if top in _STDLIB_PY_MODULES:
        return True
    with contextlib.suppress(ImportError, ValueError):
        if (spec := importlib.util.find_spec(top)) is not None:
            locs = (spec.origin or "", *(spec.submodule_search_locations or ()))
            if any("site-packages" in p or "dist-packages" in p for p in locs):
                return True
    with contextlib.suppress(importlib.metadata.PackageNotFoundError, ValueError):
        importlib.metadata.distribution(top)
        return True
    return False


def _is_proven_external_lib_or_module(
    so_base: str, raw_target: str, active_facts: ToolchainFacts
) -> bool:
    if not so_base and not raw_target:
        return True
    if "tensorrt_llm" in raw_target or "trtllm" in raw_target:
        return False
    ext_so_pfxs = tuple(active_facts.external_so_prefixes or _DEFAULT_FACTS.external_so_prefixes)
    if so_base.endswith(".so") or ".so." in so_base:
        mod_stem = so_base.split(".", 1)[0]
        is_std_ext = (".cpython-" in so_base or ".abi3." in so_base) and (
            mod_stem in _STDLIB_PY_MODULES
            or _is_external_py_top_module(mod_stem)
            or mod_stem.startswith(("flash_attn", "flashinfer"))
        )
        return is_std_ext or so_base.startswith(ext_so_pfxs)
    top = raw_target.split(".", 1)[0]
    return _is_external_py_top_module(top)


def _is_potentially_in_repo_portal(portal_key: str, facts: Optional[ToolchainFacts] = None) -> bool:
    """Return True unless `portal_key` is a proven external, stdlib, or framework event."""
    if (
        not isinstance(portal_key, str)
        or not portal_key
        or (portal_key[0] == "<" and portal_key[-1] == ">")
    ):
        return False
    active_facts = facts or _DEFAULT_FACTS
    ext_torch_ns = (
        frozenset(
            active_facts.external_torch_namespaces or _DEFAULT_FACTS.external_torch_namespaces
        )
        | frozenset(active_facts.external_namespaces)
        | {"flash_attn", "flashinfer", "triton"}
    )
    if portal_key.startswith(("torch_op:", "torch_op_meta:")):
        raw_op = portal_key.split(":", 1)[1]
        ns, sep, _ = raw_op.partition("::")
        ns_key = ns if sep else ""
        return ns_key not in ext_torch_ns
    if portal_key.startswith(("portal:", "so_sym:")):
        target, _, qual = portal_key[7:].partition(":")
        if portal_key.startswith("portal:") and target == "torch_classes":
            ns, sep, _ = qual.partition(".")
            return (ns if sep else "") not in ext_torch_ns
        return not _is_proven_external_lib_or_module(
            posixpath.basename(target), target, active_facts
        )
    if portal_key.startswith("cuda_kernel:"):
        kern = portal_key[12:]
        if "tensorrt_llm" in kern or "trtllm" in kern or "fastertransformer" in kern:
            return True
        ext_kern_pfxs = tuple(
            p
            for p in active_facts.std_or_framework_mangled_prefixes
            if p not in ("_ZSt", "_ZNSt", "_ZNKSt")
        ) + (
            "ncclDevKernel",
            "ncclKernel",
            "_ZN14at_cuda_detail",
            "_ZN13pytorch_flash",
            "_ZN5flash16flash_fwd_kernel",
            "_Z19compute_cuda_kernel",
            "triton_poi_",
            "triton_per_",
            "triton_red_",
            "triton_unk_",
        )
        ext_kern_markers = (
            "cublas",
            "cudnn",
            "cufft",
            "cusparse",
            "cusolver",
            "PyTorchMemEffAttention",
            "flashinfer",
            "flash_attn",
            "N2at6native",
            "s16816gemm_",
            "s1688gemm_",
            "s161616gemm_",
        )
        return not (
            kern.startswith(ext_kern_pfxs)
            or any(m in kern for m in ext_kern_markers)
            or any(
                kern.startswith(f"{ns}::") for ns in active_facts.external_namespaces if ns != "std"
            )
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
    return (
        f"test_unittests.py::test_unittests_v2[{e}]"
        if e.startswith("unittest/")
        else (None if " -k " in e else e)
    )


class TouchDB:
    """Read-only view over a merged `cbts_touchmap.sqlite`."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._cache: dict[Any, Any] = {}
        with contextlib.suppress(sqlite3.Error):
            conn.execute("PRAGMA cache_size=-65536")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA mmap_size=268435456")

    @classmethod
    def open(cls, sqlite_path: Path | str) -> "TouchDB":
        """Open the DB read-only (`mode=ro`) and verify the compact schema."""
        path = Path(sqlite_path).resolve()
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            cols = {
                tbl: {row[1] for row in conn.execute(f"PRAGMA table_info({tbl})")}
                for tbl in ("touch", "touch_rows", "test_case_meta")
            }
            metadata = dict(conn.execute("SELECT key, value FROM meta"))
        except sqlite3.Error as exc:
            if conn is not None:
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

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        if "_meta_all" not in self._cache:
            rows: dict[str, str] = {}
            with contextlib.suppress(sqlite3.OperationalError):
                rows = {
                    str(k): str(v) for k, v in self._conn.execute("SELECT key, value FROM meta")
                }
            self._cache["_meta_all"] = rows
        return self._cache["_meta_all"].get(key, default)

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

    def _cached_tests(self, key: object, where: str, params: tuple[object, ...]) -> frozenset[str]:
        if key not in self._cache:
            self._cache[key] = frozenset(
                self._query_tests(f"{_TOUCH_JOIN_SQL} WHERE {where}", params)
            )
        return self._cache[key]

    def schema_version(self) -> Optional[str]:
        return self.meta("schema_version")

    def collection_commit(self) -> Optional[str]:
        return self.meta("commit") or self.meta("collection_commit")

    def toolchain_facts(self) -> Optional[ToolchainFacts]:
        """Deserialized `ToolchainFacts` from `native_toolchain_facts_json`, or `None`."""
        if "toolchain_facts" not in self._cache:
            facts: Optional[ToolchainFacts] = None
            if raw := self.meta("native_toolchain_facts_json"):
                with contextlib.suppress(ValueError):
                    if isinstance(parsed := json.loads(raw), dict):
                        facts = ToolchainFacts.from_dict(parsed)
            self._cache["toolchain_facts"] = facts
        return self._cache["toolchain_facts"]

    def tests_touching_file(self, file: str) -> set[str]:
        res = set(
            self._cached_tests(
                ("file_tests", file),
                "file.path=? AND symbol.qualname!=? AND case_stage.test!=''",
                (file, NATIVE_REPORT_ONLY_QUALNAME),
            )
        )
        if not file.endswith(".py") and _has_native_touch_table(self._conn):
            nt_key = ("nt_file_tests", file)
            if nt_key not in self._cache:
                self._cache[nt_key] = frozenset(
                    self._query_tests(
                        "FROM native_touch JOIN case_stage ON case_stage.id=native_touch.case_stage_id "
                        "JOIN stage ON stage.id=case_stage.stage_id "
                        "WHERE native_touch.target=? AND native_touch.kind IN ('file', 'retention') "
                        "AND case_stage.test!=''",
                        (file,),
                    )
                )
            res |= self._cache[nt_key]
        return res

    def native_tests_touching_file(self, file: str) -> set[str]:
        cov = self.native_covered_stages()
        if not cov:
            return set()
        key = ("native_file_tests", file)
        if key not in self._cache:
            cov_json = json.dumps(sorted(cov))
            if _has_native_touch_table(self._conn):
                verified = set(
                    self._query_tests(
                        "FROM native_touch JOIN case_stage ON case_stage.id=native_touch.case_stage_id "
                        "JOIN stage ON stage.id=case_stage.stage_id "
                        "WHERE native_touch.target=? AND native_touch.kind='file' "
                        "AND case_stage.test!='' AND stage.name IN (SELECT value FROM json_each(?))",
                        (file, cov_json),
                    )
                )
                if verified:
                    ret = set(
                        self._query_tests(
                            "FROM native_touch JOIN case_stage ON case_stage.id=native_touch.case_stage_id "
                            "JOIN stage ON stage.id=case_stage.stage_id "
                            "WHERE native_touch.target=? AND native_touch.kind='retention' "
                            "AND case_stage.test!='' AND stage.name IN (SELECT value FROM json_each(?))",
                            (file, cov_json),
                        )
                    )
                    self._cache[key] = frozenset(verified | ret)
                    return set(self._cache[key])
            self._cache[key] = frozenset(
                self._query_tests(
                    f"{_TOUCH_JOIN_SQL} WHERE file.path=? AND symbol.qualname=? "
                    "AND case_stage.test!='' AND stage.name IN (SELECT value FROM json_each(?))",
                    (file, NATIVE_TOUCH_QUALNAME, cov_json),
                )
            )
        return set(self._cache[key])

    def tests_touching_func(self, file: str, qualname: str) -> set[str]:
        return set(
            self._cached_tests(
                ("func_tests", file, qualname),
                "file.path=? AND symbol.qualname=? AND case_stage.test!=''",
                (file, qualname),
            )
        )

    def file_has_touch_rows(self, file: str) -> bool:
        if ("file_tests", file) in self._cache:
            return bool(self._cache[("file_tests", file)])
        ck = ("file_has_rows", file)
        if ck not in self._cache:
            sql = (
                "SELECT 1 FROM file JOIN symbol ON symbol.file_id=file.id "
                "JOIN touch ON touch.symbol_id=symbol.id JOIN case_stage ON case_stage.id=touch.case_stage_id "
                "WHERE file.path=? AND case_stage.test!='' LIMIT 1"
            )
            self._cache[ck] = self._conn.execute(sql, (file,)).fetchone() is not None
        return bool(self._cache[ck])

    def _ensure_case_py_caps(self, cap: int = _MIN_FUNCS) -> dict[str, int]:
        req_cap = max(_MIN_FUNCS, cap, 1)
        if "per_test_footprint" in self._cache:
            return self._cache["per_test_footprint"]
        if "case_py_caps" not in self._cache or self._cache.get("case_py_cap_limit", 0) < req_cap:
            has_nt = _has_native_touch_table(self._conn)
            nt_pred = (
                " OR EXISTS (SELECT 1 FROM native_touch nt WHERE nt.case_stage_id = per_case.cs_id)"
                if has_nt
                else ""
            )
            caps = {
                str(qtest): int(py_cap)
                for qtest, py_cap in self._conn.execute(
                    f"{_NON_PY_CTE_SQL}per_case AS ("
                    f"SELECT {_QUALIFIED_TEST_SQL} AS qtest, case_stage.id AS cs_id, "
                    "(SELECT COUNT(*) FROM (SELECT 1 FROM touch tc WHERE tc.case_stage_id = case_stage.id "
                    "AND tc.symbol_id NOT IN (SELECT id FROM non_py) LIMIT ?)) AS py_cap "
                    "FROM case_stage JOIN stage ON stage.id = case_stage.stage_id WHERE case_stage.test != '') "
                    "SELECT qtest, py_cap FROM per_case WHERE py_cap > 0 OR EXISTS ("
                    f"SELECT 1 FROM touch tc WHERE tc.case_stage_id = per_case.cs_id){nt_pred}",
                    (
                        NATIVE_PORTAL_SENTINEL,
                        NATIVE_TOUCH_QUALNAME,
                        NATIVE_REPORT_ONLY_QUALNAME,
                        req_cap,
                    ),
                )
            }
            self._cache["case_py_caps"] = caps
            self._cache["case_py_cap_limit"] = req_cap
            self._cache["known_tests"] = frozenset(caps)
        return self._cache["case_py_caps"]

    def _known_tests_frozen(self) -> frozenset[str]:
        if "known_tests" not in self._cache:
            self._ensure_case_py_caps(_MIN_FUNCS)
        return self._cache["known_tests"]

    def known_tests(self) -> set[str]:
        return set(self._known_tests_frozen())

    def per_test_footprint(self) -> dict[str, int]:
        if "per_test_footprint" not in self._cache:
            has_nt = _has_native_touch_table(self._conn)
            nt_union = " UNION SELECT case_stage_id FROM native_touch" if has_nt else ""
            fp = {
                str(r[0]): int(r[1])
                for r in self._conn.execute(
                    f"{_NON_PY_CTE_SQL}"
                    f"all_cs AS (SELECT DISTINCT case_stage_id FROM touch{nt_union}), "
                    "tot AS (SELECT case_stage_id, COUNT(*) AS n FROM touch GROUP BY case_stage_id), "
                    "nat AS (SELECT tc.case_stage_id, COUNT(*) AS n "
                    "FROM non_py CROSS JOIN touch tc ON tc.symbol_id = non_py.id GROUP BY tc.case_stage_id) "
                    f"SELECT {_QUALIFIED_TEST_SQL}, COALESCE(tot.n, 0) - COALESCE(nat.n, 0) "
                    "FROM all_cs JOIN case_stage ON case_stage.id = all_cs.case_stage_id "
                    "JOIN stage ON stage.id = case_stage.stage_id "
                    "LEFT JOIN tot ON tot.case_stage_id = all_cs.case_stage_id "
                    "LEFT JOIN nat ON nat.case_stage_id = all_cs.case_stage_id "
                    "WHERE case_stage.test != ''",
                    (NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME, NATIVE_REPORT_ONLY_QUALNAME),
                )
            }
            self._cache["per_test_footprint"] = fp
            self._cache["known_tests"] = frozenset(fp)
        return dict(self._cache["per_test_footprint"])

    def instrumented_stages(self) -> set[str]:
        if "instrumented_stages" not in self._cache:
            self._cache["instrumented_stages"] = frozenset(
                st for st, _ in map(split_stage, self._known_tests_frozen()) if st
            )
        return set(self._cache["instrumented_stages"])

    def _group_known(self, cache_key: str, key_fn: Callable[[str], str]) -> dict[str, set[str]]:
        if cache_key not in self._cache:
            tmp: dict[str, set[str]] = {}
            for test in self._known_tests_frozen():
                stage, nodeid = split_stage(test)
                if stage:
                    tmp.setdefault(key_fn(stage), set()).add(nodeid)
            self._cache[cache_key] = {k: frozenset(v) for k, v in tmp.items()}
        return {k: set(v) for k, v in self._cache[cache_key].items()}

    def known_by_stage(self) -> dict[str, set[str]]:
        return self._group_known("known_by_stage", lambda s: s)

    def known_by_family(self) -> dict[str, set[str]]:
        return self._group_known("known_by_family", stage_family)

    def files_touched_by(self, test: str) -> list[tuple[str, str]]:
        stage, nodeid = split_stage(test)
        where = "case_stage.test=?" + (" AND stage.name=?" if stage else "")
        params = (nodeid, stage) if stage else (nodeid,)
        sql = f"SELECT file.path, symbol.qualname {_TOUCH_JOIN_SQL} WHERE {where}"
        out = [(r[0], r[1]) for r in self._conn.execute(sql, params)]
        if _has_native_touch_table(self._conn):
            nt_sql = (
                "SELECT native_touch.target, CASE WHEN native_touch.kind='report_only' "
                "THEN '<native_report_only>' ELSE '<native>' END "
                "FROM native_touch JOIN case_stage ON case_stage.id=native_touch.case_stage_id "
                f"JOIN stage ON stage.id=case_stage.stage_id WHERE {where} "
                "AND native_touch.kind IN ('file', 'retention', 'report_only')"
            )
            out.extend((r[0], r[1]) for r in self._conn.execute(nt_sql, params))
        return out

    def incomplete_capture_tests(self) -> set[str]:
        if "incomplete_capture_tests" not in self._cache:
            ph = ",".join("?" for _ in _NATIVE_ONLY_DRAIN_TAINT_REASONS)
            flagged = self._query_tests(
                "FROM case_stage JOIN stage ON stage.id=case_stage.stage_id WHERE case_stage.test != '' AND ("
                f"EXISTS (SELECT 1 FROM taint WHERE taint.case_stage_id=case_stage.id AND taint.reason NOT IN ({ph})) "
                "OR EXISTS (SELECT 1 FROM taint JOIN case_stage AS empty_cs ON empty_cs.id=taint.case_stage_id "
                f"WHERE empty_cs.stage_id=case_stage.stage_id AND empty_cs.test='' AND taint.reason NOT IN ({ph})) "
                "OR case_stage.id NOT IN ("
                "SELECT case_stage_id FROM test_result GROUP BY case_stage_id "
                "HAVING MAX(CASE WHEN outcome='passed' THEN 1 ELSE 0 END)=1 "
                "AND MAX(CASE WHEN outcome NOT IN ('', 'passed', 'skipped') THEN 1 ELSE 0 END)=0))",
                (*_NATIVE_ONLY_DRAIN_TAINT_REASONS, *_NATIVE_ONLY_DRAIN_TAINT_REASONS),
            )
            out_inc = set(flagged & self._known_tests_frozen())
            cross_shard_rows = self._conn.execute(
                "SELECT stage.name, case_stage.test "
                "FROM taint JOIN case_stage ON case_stage.id = taint.case_stage_id "
                "JOIN stage ON stage.id = case_stage.stage_id "
                "WHERE taint.reason IN ("
                "'unreconciled_worker_roster', 'attempt_missing_coverage', 'missing_junit_case_coverage')"
            ).fetchall()
            if cross_shard_rows:
                by_stage = self.known_by_stage()
                for st_nm, t_nm in cross_shard_rows:
                    fam = stage_family(st_nm)
                    if t_nm:
                        for sib_st, sib_cases in by_stage.items():
                            if stage_family(sib_st) == fam and t_nm in sib_cases:
                                out_inc.add(f"{sib_st}/{t_nm}")
                    else:
                        for sib_st, sib_cases in by_stage.items():
                            if stage_family(sib_st) == fam:
                                out_inc.update(f"{sib_st}/{c_n}" for c_n in sib_cases)
            self._cache["incomplete_capture_tests"] = frozenset(out_inc)
        return set(self._cache["incomplete_capture_tests"])

    def untrusted_tests(
        self,
        worker_file: str,
        launch_markers: tuple[tuple[str, str], ...],
        min_funcs: int,
        untrusted_stage_markers: tuple[str, ...] = (),
    ) -> set[str]:
        drove = set().union(
            *(
                self._cached_tests(
                    ("launch_tests", f, q),
                    "file.path=? AND symbol.qualname LIKE ? AND case_stage.test!=''",
                    (f, f"%{q}%"),
                )
                for f, q in launch_markers
            )
        )
        tiny = (
            {t for t, c in self._ensure_case_py_caps(min_funcs).items() if c < min_funcs}
            if min_funcs > 0
            else set()
        )
        on_untrusted = (
            {
                t
                for t in self._known_tests_frozen()
                if any(m in split_stage(t)[0] for m in untrusted_stage_markers)
            }
            if untrusted_stage_markers
            else set()
        )
        return (
            (drove - self.tests_touching_file(worker_file))
            | tiny
            | on_untrusted
            | self.incomplete_capture_tests()
        )

    def has_native_file_v1(self) -> bool:
        if self.meta("native_schema") != NATIVE_SCHEMA_VERSION or self.meta("spool_only") == "1":
            return False
        raw_v = self.meta("native_verified_stages_json")
        raw_d = self.meta("native_dlopen_files_json")
        if raw_v is None or raw_d is None:
            return False
        try:
            return isinstance(json.loads(raw_v), list) and isinstance(json.loads(raw_d), list)
        except ValueError:
            return False

    def has_driver_wrapper_hook(self) -> bool:
        return self.meta("native_cuda_dlsym_hook") == "1"

    def native_host_archs(self) -> frozenset[str]:
        return self._meta_frozenset("native_host_archs_json")

    def native_covered_stages(self) -> frozenset[str]:
        if "native_covered_stages" not in self._cache:
            res: frozenset[str] = frozenset()
            if (
                self.meta("spool_only") != "1"
                and (raw_ver := self.meta("native_verified_stages_json")) is not None
            ):
                raw_elig = frozenset(s for _, s in query_untainted_native_stages(self._conn))
                with contextlib.suppress(ValueError):
                    if isinstance(parsed := json.loads(raw_ver), list):
                        res = frozenset(
                            s
                            for s in (
                                raw_elig & frozenset(str(x) for x in parsed if isinstance(x, str))
                            )
                            if is_native_cbts_stage(s)
                        )
            self._cache["native_covered_stages"] = res
        return self._cache["native_covered_stages"]

    def native_covered_stage_families(
        self, groovy_stages: Optional[Mapping[str, object]] = None
    ) -> frozenset[str]:
        cov = self.native_covered_stages()
        if "native_covered_families" not in self._cache:
            blind = {stage_family(st) for st in self.instrumented_stages() if st not in cov}
            self._cache["native_covered_families"] = frozenset(map(stage_family, cov)) - blind
        base: frozenset[str] = self._cache["native_covered_families"]
        if groovy_stages is None:
            return base
        rec_archs: Optional[dict[str, str]] = None
        if raw_sa := self.meta("native_stage_archs_json"):
            with contextlib.suppress(ValueError):
                if isinstance(psa := json.loads(raw_sa), dict):
                    rec_archs = {str(k): str(v) for k, v in psa.items() if isinstance(v, str) and v}
        if rec_archs is None and cov:
            return frozenset()
        rec_map = rec_archs or {}
        for st_v in cov:
            if (cur_a := infer_stage_host_arch(st_v, groovy_stages)) and (
                rec_a := rec_map.get(st_v) or rec_map.get(st_v.removesuffix("-cbts"))
            ):
                if rec_a != cur_a:
                    return frozenset()
        pairs = [
            (s, s.removesuffix("-cbts"))
            for raw in groovy_stages
            if (s := str(raw))
            and "_Nodes" not in s
            and not s.startswith(ALWAYS_RUN_STAGE_PREFIX)
            and not any(m in s for m in _UNTRUSTED_STAGE_MARKERS)
        ]
        missing = {
            stage_family(ns)
            for s, ns in pairs
            if (ns not in cov and s not in cov)
            or (
                (ra := rec_map.get(ns) or rec_map.get(s))
                and ra != infer_stage_host_arch(s, groovy_stages)
            )
        }
        return (base & {stage_family(ns) for _, ns in pairs}) - missing

    def native_unresolved_portal_cases(self) -> tuple[frozenset[str], frozenset[str]]:
        if "unresolved_portals" not in self._cache:
            facts = self.toolchain_facts()
            sids = [
                int(sid)
                for sid, qual in self._conn.execute(
                    "SELECT s.id, s.qualname FROM symbol s JOIN file f ON f.id=s.file_id WHERE f.path=?",
                    (NATIVE_PORTAL_SENTINEL,),
                )
                if _is_potentially_in_repo_portal(str(qual), facts)
            ]
            rows = list(
                self._conn.execute(
                    "SELECT DISTINCT stage.name, case_stage.test FROM touch "
                    "JOIN case_stage ON case_stage.id=touch.case_stage_id "
                    "JOIN stage ON stage.id=case_stage.stage_id "
                    "WHERE touch.symbol_id IN (SELECT value FROM json_each(?)) "
                    "UNION SELECT stage.name, case_stage.test FROM taint "
                    "JOIN case_stage ON case_stage.id=taint.case_stage_id "
                    "JOIN stage ON stage.id=case_stage.stage_id "
                    "WHERE taint.reason IN ("
                    "'native_cuda_graph_loss', 'unreconciled_worker_roster', "
                    "'missing_junit_case_coverage', 'attempt_missing_coverage')",
                    (json.dumps(sids),),
                ).fetchall()
            )
            if _has_native_touch_table(self._conn):
                for sn_u, tc_u, tgt_u in self._conn.execute(
                    "SELECT stage.name, case_stage.test, native_touch.target FROM native_touch "
                    "JOIN case_stage ON case_stage.id=native_touch.case_stage_id "
                    "JOIN stage ON stage.id=case_stage.stage_id "
                    "WHERE native_touch.kind IN ('portal', 'unresolved')"
                ):
                    if _is_potentially_in_repo_portal(str(tgt_u), facts):
                        rows.append((sn_u, tc_u))
            pairs = list(dict.fromkeys((str(sn), str(tc)) for sn, tc in rows))
            self._cache["unresolved_portals"] = (
                frozenset(f"{sn}/{tc}" if sn else tc for sn, tc in pairs if tc != ""),
                frozenset(sn for sn, tc in pairs if tc == "" and sn),
            )
        return self._cache["unresolved_portals"]

    def native_collection_time_stages(
        self, files: Optional[Iterable[str]] = None
    ) -> frozenset[str]:
        _, empty_unresolved = self.native_unresolved_portal_cases()
        if files is None:
            snames = (s for _, s in query_native_touch_stages(self._conn, only_empty_test=True))
            return frozenset(snames) | empty_unresolved
        if not (target_files := sorted({canon(f) for f in files if isinstance(f, str) and f})):
            return frozenset()
        tf_json = json.dumps(target_files)
        found_st = {
            str(r[0])
            for r in self._conn.execute(
                f"SELECT DISTINCT stage.name {_TOUCH_JOIN_SQL} "
                "WHERE case_stage.test='' AND stage.name!='' AND symbol.qualname=? "
                "AND file.path IN (SELECT value FROM json_each(?))",
                (NATIVE_TOUCH_QUALNAME, tf_json),
            )
        }
        if _has_native_touch_table(self._conn):
            found_st.update(
                str(r[0])
                for r in self._conn.execute(
                    "SELECT DISTINCT stage.name FROM native_touch "
                    "JOIN case_stage ON case_stage.id=native_touch.case_stage_id "
                    "JOIN stage ON stage.id=case_stage.stage_id "
                    "WHERE case_stage.test='' AND stage.name!='' "
                    "AND native_touch.kind IN ('file', 'retention') "
                    "AND native_touch.target IN (SELECT value FROM json_each(?))",
                    (tf_json,),
                )
            )
        return frozenset(found_st) | empty_unresolved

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
        return (
            drift_files is None
            or isinstance(drift_files, (str, bytes, Mapping))
            or any(
                not isinstance(g, str) or not is_harmless_native_drift_path(g) for g in drift_files
            )
        )

    def mv2_family_files(self, family: str) -> tuple[str, ...]:
        if "native_mv2_files" not in self._cache:
            raw = json.loads(self.meta("native_mv2_files_json") or "{}")
            self._cache["native_mv2_files"] = {k: tuple(v) for k, v in raw.items()}
        return self._cache["native_mv2_files"].get(family, ())

    def tests_touching_mv2_family(self, family: str) -> set[str]:
        return set().union(
            *(self.native_tests_touching_file(fp) for fp in self.mv2_family_files(family))
        )
