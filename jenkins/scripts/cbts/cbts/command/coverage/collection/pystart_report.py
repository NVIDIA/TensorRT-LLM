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
"""Merge compact CBTS coverage databases into a compact touch DB and reports."""

from __future__ import annotations

import ast
import contextlib
import functools
import gc
import glob
import gzip
import hashlib
import itertools
import json
import os
import re
import secrets
import sqlite3
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from html import escape
from pathlib import Path
from typing import Any, Optional, Union

import click

from cbts.blocks import Stage, infer_stage_host_arch, parse_stages_from_groovy
from cbts.coverage.collection.compact_db import (
    SCHEMA_VERSION,
    _bare_test_id,
    canonicalize_path,
    merge_databases,
    read_only_uri,
)
from cbts.coverage.collection.multi_node import junit_multi_node_cases, rank_completeness
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import (
    NATIVE_PORTAL_SENTINEL,
    NATIVE_REPORT_ONLY_QUALNAME,
    NATIVE_TOUCH_QUALNAME,
    is_native_cbts_stage,
)
from cbts.coverage.collection.pystart import read_source_config
from cbts.coverage.collection.toolchain_probe import ToolchainFacts
from cbts.coverage.selection.touch_db import (
    NATIVE_SCHEMA_VERSION,
    merge_toolchain_facts,
    query_native_touch_stages,
    query_untainted_native_stages,
)

_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_STREAM_BATCH_SIZE = 50_000
_PEEK_HOST_ARCHS_RE = re.compile(rb'"host_archs"\s*:\s*\[([^\]]*)\]')
_SPOOL_CONTROL_TOKENS: frozenset[str] = frozenset(
    "__CBTS_OVERFLOW__ __CBTS_LOSS__ __CBTS_REPLAY_LOSS__ __CBTS_FINAL__ __CBTS_NATIVE_OK__".split()
)
GraphSource = Union[NativeBuildGraph, str, os.PathLike[str]]


def _graph_toolchain_facts(graph: Optional[NativeBuildGraph]) -> Optional[ToolchainFacts]:
    raw = (
        (getattr(graph, "toolchain_facts", None) or getattr(graph, "facts", None))
        if graph
        else None
    )
    if isinstance(raw, ToolchainFacts):
        return raw
    return ToolchainFacts.from_dict(raw) if isinstance(raw, dict) and raw else None


def _merge_graphs_with_facts(items: Sequence[NativeBuildGraph]) -> NativeBuildGraph:
    merged = items[0] if len(items) == 1 else NativeBuildGraph.merge(items)
    if (
        tf := functools.reduce(merge_toolchain_facts, map(_graph_toolchain_facts, items), None)
    ) is not None:
        setattr(merged, "toolchain_facts", tf)
    return merged


def _merge_meta_summary_into(acc: NativeBuildGraph, src: NativeBuildGraph) -> None:
    acc.known_files.update(src.known_files)
    acc.host_archs.update(src.host_archs)
    acc.dlopen_initializer_files.update(src.dlopen_initializer_files)
    acc.weak_hook_symbols.update(src.weak_hook_symbols)
    for fam, fset in src.mv2_family_files.items():
        acc.mv2_family_files.setdefault(fam, set()).update(fset)
    for fpath, (d_ids, r_ids) in src.file_target_cones.items():
        prev = acc.file_target_cones.get(fpath)
        acc.file_target_cones[fpath] = (
            tuple(sorted(set(prev[0]) | set(d_ids))) if prev else tuple(sorted(set(d_ids))),
            tuple(sorted(set(prev[1]) | set(r_ids))) if prev else tuple(sorted(set(r_ids))),
        )
    if (
        tf := merge_toolchain_facts(_graph_toolchain_facts(acc), _graph_toolchain_facts(src))
    ) is not None:
        setattr(acc, "toolchain_facts", tf)


_ARCH_UNIT_PFXS = ("x86_64@", "aarch64@")


def _extract_host_subgraph(graph: NativeBuildGraph, host_arch: str) -> NativeBuildGraph:
    if graph.host_archs == {host_arch} and not graph._has_tagged_units():
        return graph
    pfx = f"{host_arch}@"

    def _keep(u: str) -> bool:
        return u.startswith(pfx) or not u.startswith(_ARCH_UNIT_PFXS)

    obj_files: dict[str, set[str]] = {}
    for uid, fset in graph.object_files.items():
        if _keep(uid):
            obj_files.setdefault(uid.removeprefix(pfx), set()).update(fset)
    fwd_deps: dict[str, set[str]] = {}
    for uid, deps in graph.object_forward_deps.items():
        if _keep(uid) and (kept := {d.removeprefix(pfx) for d in deps if _keep(d)}):
            fwd_deps.setdefault(uid.removeprefix(pfx), set()).update(kept)
    portals = {
        pkey: kept
        for pkey, oids in graph.portal_to_objects.items()
        if (kept := {o.removeprefix(pfx) for o in oids if _keep(o)})
    }
    sub = NativeBuildGraph(
        object_files=obj_files, object_forward_deps=fwd_deps, portal_to_objects=portals
    )
    if hm := graph.host_meta.get(host_arch):
        sub.known_files = set(hm.get("known_files", ()))
        sub.dlopen_initializer_files = set(hm.get("dlopen_initializer_files", ()))
        sub.weak_hook_symbols = set(hm.get("weak_hook_symbols", ()))
        sub.mv2_family_files = {
            str(k): set(v) for k, v in (hm.get("mv2_family_files") or {}).items() if v
        }
        sub.file_target_cones = {
            str(fp): (tuple(d), tuple(r))
            for fp, (d, r) in (hm.get("file_target_cones") or {}).items()
            if d or r
        }
        raw_tf = hm.get("toolchain_facts")
        sub.toolchain_facts = dict(raw_tf) if isinstance(raw_tf, dict) else None
        sub.build_commit = str(hm.get("build_commit") or graph.build_commit or "")
    else:
        _merge_meta_summary_into(sub, graph)
        sub.build_commit = graph.build_commit
    sub.host_archs = {host_arch}
    return sub


def _compute_single_graph_digest(g: NativeBuildGraph) -> str:
    """Incrementally hash canonical `NativeBuildGraph` contents with O(1) extra memory."""
    h = hashlib.sha256()
    for s in (g.host_archs, g.known_files, g.dlopen_initializer_files, g.weak_hook_symbols):
        h.update(f"{len(s)}:".encode() + "\0".join(sorted(s)).encode() + b"\n")
    for m in (g.object_files, g.object_forward_deps, g.portal_to_objects, g.mv2_family_files):
        non_empty = [(k, sorted(v)) for k, v in sorted(m.items()) if v]
        h.update(f"{len(non_empty)}:".encode())
        for k, sv in non_empty:
            h.update(f"{k}={','.join(sv)}\0".encode())
    non_empty_cones = [
        (k, sorted(set(d_ids)), sorted(set(r_ids)))
        for k, (d_ids, r_ids) in sorted(g.file_target_cones.items())
        if d_ids or r_ids
    ]
    h.update(f"{len(non_empty_cones)}:".encode())
    for k, sd, sr in non_empty_cones:
        h.update(f"{k}={','.join(sd)};{','.join(sr)}\0".encode())
    if (tf := _graph_toolchain_facts(g)) is not None:
        canon_tf = ToolchainFacts.from_dict(tf.to_dict()).to_dict()
        h.update(json.dumps(canon_tf, sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


def _peek_json_gz_host_archs(path: str | os.PathLike[str]) -> Optional[set[str]]:
    with contextlib.suppress(Exception):
        with gzip.open(path, "rb") as gz:
            head = gz.read(16384)
        if (m := _PEEK_HOST_ARCHS_RE.search(head)) is not None:
            parsed = json.loads(b"[" + m.group(1) + b"]")
            if isinstance(parsed, list) and all(isinstance(x, str) and x for x in parsed):
                return set(parsed)
    return None


_ARCH_GRAPH_ARG_RE = re.compile(r"^(x86_64|aarch64)=(.+)$")


def _parse_graph_arg(item: GraphSource) -> tuple[Optional[str], GraphSource]:
    if isinstance(item, str) and (m := _ARCH_GRAPH_ARG_RE.match(item)):
        return m.group(1), m.group(2)
    return None, item


def _try_load_graph(
    path: str | os.PathLike[str],
    expected_arch: Optional[str] = None,
    expected_commit: str = "",
) -> Optional[NativeBuildGraph]:
    try:
        g = NativeBuildGraph.load_json_gz(path)
    except Exception as exc:
        click.echo(f"[cbts] warning: ignoring unusable native build graph {path}: {exc}", err=True)
        return None
    if g.withheld_reason:
        click.echo(
            f"[cbts] warning: withholding native build graph {path} ({g.withheld_reason})",
            err=True,
        )
        return None
    if expected_arch is not None and g.host_archs != {expected_arch}:
        click.echo(
            f"[cbts] warning: rejecting native build graph {path} "
            f"(expected host_archs={[expected_arch]}, got {sorted(g.host_archs)})",
            err=True,
        )
        return None
    exp_c = expected_commit.strip().lower()
    if exp_c:
        g_c = (g.build_commit or "").strip().lower()
        if not g_c or g_c != exp_c:
            if expected_arch is not None:
                click.echo(
                    f"[cbts] warning: skipping stale/unstamped sidecar native build graph {path} "
                    f"(build_commit={g.build_commit!r}, expected={expected_commit!r})",
                    err=True,
                )
                return None
            raise ValueError(
                f"Build graph commit {g.build_commit!r} does not match expected commit {expected_commit!r}"
            )
    return g


def _iter_host_subgraphs(
    items: Sequence[GraphSource],
    *,
    expected_commit: str = "",
) -> Iterator[tuple[Optional[str], NativeBuildGraph, bool]]:
    """Yield `(host_arch, sub_graph, disposable)` one host at a time for paths or instances."""
    if not items:
        return
    exp_c = expected_commit.strip().lower()
    parsed_items = [_parse_graph_arg(it) for it in items]
    all_paths = all(isinstance(raw_it, (str, os.PathLike)) for _, raw_it in parsed_items)
    if all_paths:
        exp_archs = [ea for ea, _ in parsed_items]
        paths = [os.fspath(raw_it) for _, raw_it in parsed_items]  # type: ignore[arg-type]
        peeked = [{ea} if ea else _peek_json_gz_host_archs(p) for ea, p in zip(exp_archs, paths)]
        if all(a is not None and len(a) == 1 for a in peeked) and len(
            {next(iter(a)) for a in peeked if a}
        ) == len(paths):
            for arch, gpath, exp_a in sorted(
                ((next(iter(a)), p, ea) for a, p, ea in zip(peeked, paths, exp_archs) if a),
                key=lambda x: x[0],
            ):
                gc.collect()
                if (
                    raw_g := _try_load_graph(
                        gpath, expected_arch=exp_a, expected_commit=expected_commit
                    )
                ) is not None:
                    sub_g = _extract_host_subgraph(raw_g, arch)
                    del raw_g
                    yield arch, sub_g, True
            return
    caller_ids = {id(raw_it) for _, raw_it in parsed_items if isinstance(raw_it, NativeBuildGraph)}
    loaded: list[NativeBuildGraph] = []
    for exp_a, raw_it in parsed_items:
        if isinstance(raw_it, NativeBuildGraph):
            g = raw_it
            if exp_c:
                g_c = (g.build_commit or "").strip().lower()
                if not g_c or g_c != exp_c:
                    raise ValueError(
                        f"Build graph commit {g.build_commit!r} does not match expected commit {expected_commit!r}"
                    )
        else:
            g = _try_load_graph(raw_it, expected_arch=exp_a, expected_commit=expected_commit)
        if g is not None and not g.withheld_reason and (exp_a is None or g.host_archs == {exp_a}):
            loaded.append(g)
    if any(bool(rg.host_archs) for rg in loaded):
        loaded = [rg for rg in loaded if rg.host_archs]
    if not loaded:
        return
    if not (all_archs := sorted({a for rg in loaded for a in rg.host_archs})):
        merged = _merge_graphs_with_facts(loaded)
        yield None, merged, id(merged) not in caller_ids
        return
    for arch in all_archs:
        sub = _merge_graphs_with_facts(
            [_extract_host_subgraph(rg, arch) for rg in loaded if arch in rg.host_archs]
        )
        yield arch, sub, id(sub) not in caller_ids


def _probe_ok_for_stage(sname: str, u: str, d: Mapping[str, str]) -> bool:
    if d.get("cbts_torch_failed") == "1":
        return False
    if "/cbts_native_spool" in u:
        return True
    return (
        d.get("cbts_cuda_probe") in ("1", "0")
        and (sname.startswith("CPU-") or d.get("cbts_cuda_probe") == "1")
        and d.get("cbts_torch_failed") != "1"
        and (
            d.get("cbts_torch_loaded") == "0"
            or d.get("cbts_torch_imported") == "0"
            or d.get("cbts_torch_probe") in ("1", "na")
        )
    )


def _classify_dead_subscribers(
    con: sqlite3.Connection,
) -> tuple[dict[int, dict[str, str]], dict[int, str], set[int]]:
    diag_by_proc: dict[int, dict[str, str]] = defaultdict(dict)
    for pid, k, v in con.execute("SELECT process_id, key, value FROM process_diagnostic"):
        diag_by_proc[int(pid)][str(k)] = str(v)

    dead_pid_tests: dict[int, set[str]] = defaultdict(set)
    disq_dead_pids: set[int] = set()
    for pid, t_nm, reason in con.execute(
        "SELECT taint.process_id, case_stage.test, taint.reason FROM taint "
        "JOIN case_stage ON case_stage.id = taint.case_stage_id "
        "WHERE taint.process_id IS NOT NULL"
    ):
        p_i = int(pid)
        if str(t_nm) == "" or str(reason) != "subscriber_confirmed_dead":
            disq_dead_pids.add(p_i)
        else:
            dead_pid_tests[p_i].add(str(t_nm))
    single_dead_test_by_pid = {
        p_i: next(iter(ts))
        for p_i, ts in dead_pid_tests.items()
        if p_i not in disq_dead_pids and len(ts) == 1
    }
    verified_dead_pids: set[int] = set()
    for pid_r, puid_r, sname_r in con.execute(
        "SELECT process.id, process.uid, stage.name FROM process JOIN stage ON stage.id = process.stage_id"
    ):
        p_i = int(pid_r)
        if dead_t := single_dead_test_by_pid.get(p_i):
            sn = str(sname_r)
            d = diag_by_proc.get(p_i, {})
            born = _bare_test_id(d.get("cbts_born_test", ""), sn)
            flushed = _bare_test_id(d.get("cbts_flushed_test", ""), sn)
            if (born and born == dead_t) or (
                flushed and flushed == dead_t and _probe_ok_for_stage(sn, str(puid_r), d)
            ):
                verified_dead_pids.add(p_i)
    return diag_by_proc, single_dead_test_by_pid, verified_dead_pids


def _stage_aliases(sname: str) -> set[str]:
    base = sname.removesuffix("-cbts")
    return {sname, base, f"{base}-cbts"} if base else {sname}


def _compute_native_stage_readiness(
    con: sqlite3.Connection,
    *,
    allowed_host_archs: set[str],
    require_host_arch_match: bool,
    groovy_stages: Mapping[str, Stage] | None = None,
    spool_only: bool = False,
    unreconciled_stages: Optional[set[str]] = None,
) -> tuple[set[str], Optional[str]]:
    if spool_only or (require_host_arch_match and not allowed_host_archs):
        return set(), "0"
    if unreconciled_stages and "*" in unreconciled_stages:
        return set(), "0"
    unrec_expanded = (
        {a for u in unreconciled_stages for a in _stage_aliases(u)}
        if unreconciled_stages
        else set()
    )
    procs_by_stage: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for pid, puid, sid in con.execute("SELECT id, uid, stage_id FROM process"):
        procs_by_stage[int(sid)].append((int(pid), str(puid)))

    diag_by_proc, _single_dead, verified_dead_pids = _classify_dead_subscribers(con)

    verified: set[str] = set()
    for sid, sname in query_untainted_native_stages(con):
        if not is_native_cbts_stage(sname):
            continue
        if sname in unrec_expanded:
            continue
        if require_host_arch_match and (
            not (harch := infer_stage_host_arch(sname, groovy_stages))
            or harch not in allowed_host_archs
        ):
            continue
        stage_procs = [
            (p, u)
            for p, u in procs_by_stage.get(sid, [])
            if diag_by_proc.get(p, {}).get("cbts_aux_tracker") != "1"
            and (
                p not in verified_dead_pids
                or diag_by_proc.get(p, {}).get("cbts_native_final") == "1"
            )
        ]
        if not stage_procs:
            continue
        ok_final = all(
            diag_by_proc.get(p, {}).get("cbts_native_final") == "1"
            and _probe_ok_for_stage(sname, u, diag_by_proc.get(p, {}))
            for p, u in stage_procs
        )
        ok_cuda = sname.startswith("CPU-") or any(
            diag_by_proc.get(p, {}).get("cbts_cuda_probe") == "1" or "/cbts_native_spool" in u
            for p, u in stage_procs
        )
        if not (ok_final and ok_cuda):
            continue
        verified.add(sname)

    dlsym_flag: Optional[str] = None
    if gpu_py_procs := [
        pid
        for sid, sname in con.execute("SELECT id, name FROM stage")
        if not str(sname).startswith("CPU-") and is_native_cbts_stage(str(sname))
        for pid, puid in procs_by_stage.get(int(sid), [])
        if diag_by_proc.get(pid, {}).get("cbts_aux_tracker") != "1"
        and (
            pid not in verified_dead_pids
            or diag_by_proc.get(pid, {}).get("cbts_native_final") == "1"
        )
        and ("/cbts_native_spool" not in puid or "cbts_cuda_dlsym" in diag_by_proc.get(pid, {}))
    ]:
        ok_dlsym = all(
            ((d := diag_by_proc.get(p, {})).get("cbts_cuda_dlsym") or d.get("cbts_dlsym_hook"))
            == "1"
            for p in gpu_py_procs
        )
        dlsym_flag = "1" if ok_dlsym else "0"
    return verified, dlsym_flag


def _ensure_file_symbol_ids(
    con: sqlite3.Connection,
    pairs: Iterable[tuple[str, str]],
    sym_cache: dict[tuple[str, str], int],
) -> None:
    """Shared batch `file` + `symbol` insertion for portal expansion and spool ingestion."""
    if not (missing := sorted({p for p in pairs if p not in sym_cache})):
        return
    files = sorted({f for f, _ in missing})
    con.executemany("INSERT OR IGNORE INTO file(path) VALUES (?)", [(f,) for f in files])
    files_json = json.dumps(files)
    file_ids = {
        str(fp): int(fid)
        for fp, fid in con.execute(
            "SELECT path, id FROM file WHERE path IN (SELECT value FROM json_each(?))",
            (files_json,),
        )
    }
    con.executemany(
        "INSERT OR IGNORE INTO symbol(file_id, qualname) VALUES (?, ?)",
        [(file_ids[f], q) for f, q in missing if f in file_ids],
    )
    wanted = set(missing)
    for fp, qual, sym_id in con.execute(
        "SELECT f.path, s.qualname, s.id FROM symbol s JOIN file f ON s.file_id = f.id "
        "WHERE f.path IN (SELECT value FROM json_each(?))",
        (files_json,),
    ):
        if (pair := (str(fp), str(qual))) in wanted:
            sym_cache[pair] = int(sym_id)


_INS_TOUCH_SQL = "INSERT OR IGNORE INTO touch(case_stage_id, symbol_id) VALUES (?, ?)"


def _collect_python_defined_custom_ops(
    source_root: Optional[str | os.PathLike[str]],
) -> tuple[set[str], set[str]]:
    triton_kernels: set[str] = set()
    triton_re = re.compile(
        r"@triton\.(?:jit|autotune)\b[\s\S]{0,400}?\ndef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
    )
    scan_dirs: list[Path] = []
    if source_root:
        tllm_dir = Path(source_root) / "tensorrt_llm"
        if tllm_dir.is_dir():
            scan_dirs.append(tllm_dir)
    with contextlib.suppress(Exception):
        import importlib.util

        if (
            fi_spec := importlib.util.find_spec("flashinfer")
        ) and fi_spec.submodule_search_locations:
            scan_dirs.extend(
                Path(p) for p in fi_spec.submodule_search_locations if Path(p).is_dir()
            )
    for sdir in scan_dirs:
        for py_f in sdir.rglob("*.py"):
            with contextlib.suppress(OSError):
                txt = py_f.read_text(encoding="utf-8", errors="ignore")
                if "@triton." in txt:
                    triton_kernels.update(triton_re.findall(txt))
    return set(), triton_kernels


def _is_pure_python_portal_key(
    pkey: str,
    py_files_in_db: set[str],
    _py_custom_ops: set[str],
    py_triton_kernels: set[str],
    source_root: Optional[Path],
) -> bool:
    if pkey.startswith(("torch_op:", "torch_op_meta:")):
        return False
    if pkey.startswith("cuda_kernel:"):
        return pkey[12:] in py_triton_kernels
    if not pkey.startswith("portal:"):
        return False
    target, sep, _ = pkey[7:].partition(":")
    if (
        not sep
        or not target
        or target == "torch_classes"
        or target.endswith(".so")
        or ".so." in target
    ):
        return False
    rel = target.replace(".", "/")
    cands = (f"{rel}.py", f"{rel}/__init__.py")
    if any(c in py_files_in_db for c in cands):
        return True
    if source_root is not None and any((source_root / c).is_file() for c in cands):
        if not any(source_root.glob(f"{rel}.*.so")):
            return True
    return False


def _ensure_native_touch_table(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS native_touch (
            case_stage_id INTEGER NOT NULL REFERENCES case_stage(id),
            target TEXT NOT NULL,
            kind TEXT NOT NULL,
            PRIMARY KEY(case_stage_id, target, kind)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS ix_native_touch_target
            ON native_touch(target, kind, case_stage_id);
        """
    )


def _stream_expand_host_graph(
    con: sqlite3.Connection,
    target_graph: NativeBuildGraph,
    *,
    harch: Optional[str],
    cs_arch_map: Mapping[int, str],
    portal_keys: Sequence[str],
    py_files_in_db: Optional[set[str]] = None,
    py_custom_ops: Optional[set[str]] = None,
    py_triton_kernels: Optional[set[str]] = None,
    torch_probe_cs_ids: Optional[set[int]] = None,
    source_root: Optional[Path] = None,
    batch_size: int = _STREAM_BATCH_SIZE,
) -> int:
    """Stream-expand `native_touch(kind='portal')` rows matching `harch` into `native_touch`."""
    ins_batch: list[tuple[int, str, str]] = []
    del_batch: list[tuple[int, str]] = []
    unresolved_portals = 0
    ins_nt_sql = "INSERT OR IGNORE INTO native_touch(case_stage_id, target, kind) VALUES (?, ?, ?)"
    del_nt_sql = (
        "DELETE FROM native_touch WHERE case_stage_id = ? AND target = ? AND kind = 'portal'"
    )
    py_db_set = py_files_in_db or set()
    py_ops_set = py_custom_ops or set()
    py_tri_set = py_triton_kernels or set()
    tp_cs = torch_probe_cs_ids or set()
    torch_reg_units = {
        u.split("#", 1)[0].split("@", 1)[-1]
        for k, us in target_graph.portal_to_objects.items()
        if "TORCH_LIBRARY_" in k or "TorchLibraryInit" in k or "RegisterOperators" in k
        for u in us
    }
    non_pure_torch_units = {
        u.split("#", 1)[0].split("@", 1)[-1]
        for k, us in target_graph.portal_to_objects.items()
        if k.startswith("sym:PyInit_") or "PluginCreator" in k or "IPlugin" in k
        for u in us
    }
    pure_torch_op_sos = {
        k[3:]
        for k, us in target_graph.portal_to_objects.items()
        if k.startswith("so:")
        and (m_set := {u.split("#", 1)[0].split("@", 1)[-1] for u in us})
        and (m_set & torch_reg_units)
        and not (m_set & non_pure_torch_units)
    }

    for pkey in portal_keys:
        cs_ids = [
            int(r[0])
            for r in con.execute(
                "SELECT case_stage_id FROM native_touch WHERE target = ? AND kind = 'portal'",
                (pkey,),
            )
        ]
        if harch is not None:
            matching = [c for c in cs_ids if cs_arch_map.get(c, "") == harch]
            report_only_cs = [c for c in cs_ids if cs_arch_map.get(c, "") == ""]
        else:
            matching = [c for c in cs_ids if cs_arch_map.get(c, "") != "<excluded_non_native>"]
            report_only_cs = []
        if not matching and not report_only_cs:
            continue
        is_meta_op = pkey.startswith("torch_op_meta:")
        is_torch_load_lib = pkey.startswith("portal:") and pkey.endswith(":<torch_load_library>")
        lookup_key = (
            f"torch_op:{pkey[14:]}"
            if is_meta_op
            else (f"{pkey[:-21]}:<dlopen>" if is_torch_load_lib else pkey)
        )
        fpaths = target_graph.files_for_portal(lookup_key, host_arch=harch)
        if (
            fpaths
            and is_torch_load_lib
            and os.path.basename(lookup_key[7:-9]) in pure_torch_op_sos
            and all(c in tp_cs for c in matching)
        ):
            fpaths = fpaths & target_graph.dlopen_initializer_files
            if not fpaths:
                if matching:
                    del_batch.extend((cs_id, pkey) for cs_id in matching)
                    if len(del_batch) >= batch_size:
                        con.executemany(del_nt_sql, del_batch)
                        del_batch.clear()
                continue
        if not fpaths:
            if _is_pure_python_portal_key(pkey, py_db_set, py_ops_set, py_tri_set, source_root):
                if matching:
                    del_batch.extend((cs_id, pkey) for cs_id in matching)
                    if len(del_batch) >= batch_size:
                        con.executemany(del_nt_sql, del_batch)
                        del_batch.clear()
                continue
            if harch is not None:
                unresolved_portals += len(matching)
            else:
                unresolved_portals += sum(
                    1
                    for c in report_only_cs
                    if cs_arch_map.get(c, "") not in ("", "<excluded_non_native>")
                )
            continue
        hit_kind = "retention" if is_meta_op else "file"
        if matching:
            for cs_id in matching:
                ins_batch.extend((cs_id, fp, hit_kind) for fp in fpaths)
                del_batch.append((cs_id, pkey))
                if len(ins_batch) >= batch_size:
                    con.executemany(ins_nt_sql, ins_batch)
                    ins_batch.clear()
        if report_only_cs:
            for cs_id in report_only_cs:
                ins_batch.extend((cs_id, fp, "report_only") for fp in fpaths)
                if len(ins_batch) >= batch_size:
                    con.executemany(ins_nt_sql, ins_batch)
                    ins_batch.clear()
        if len(del_batch) >= batch_size:
            con.executemany(del_nt_sql, del_batch)
            del_batch.clear()

    if ins_batch:
        con.executemany(ins_nt_sql, ins_batch)
    if del_batch:
        con.executemany(del_nt_sql, del_batch)
    return unresolved_portals


def _format_native_meta_dict(
    summary: NativeBuildGraph,
    digests: Mapping[str, str],
    verified_stages: set[str],
    unresolved_portals: int,
    groovy_stages: Mapping[str, Stage] | None = None,
) -> dict[str, str]:
    cones = {
        k: [sorted(set(v[0])), sorted(set(v[1]))]
        for k, v in sorted(summary.file_target_cones.items())
    }
    mv2 = {k: sorted(v) for k, v in sorted(summary.mv2_family_files.items()) if v}
    stage_archs = {
        st: infer_stage_host_arch(st, groovy_stages)
        for st in sorted(verified_stages)
        if infer_stage_host_arch(st, groovy_stages)
    }
    out = {
        "native_host_archs_json": json.dumps(sorted(summary.host_archs)),
        "native_graph_digests_json": json.dumps(dict(digests), sort_keys=True),
        "native_known_files_json": json.dumps(sorted(summary.known_files)),
        "native_target_cones_json": json.dumps(cones, separators=(",", ":")),
        "native_dlopen_files_json": json.dumps(sorted(summary.dlopen_initializer_files)),
        "native_mv2_files_json": json.dumps(mv2, separators=(",", ":")),
        "native_weak_hooks_json": json.dumps(sorted(summary.weak_hook_symbols)),
        "native_verified_stages_json": json.dumps(sorted(verified_stages)),
        "native_stage_archs_json": json.dumps(stage_archs, sort_keys=True),
        "unresolved_portals": str(unresolved_portals),
    }
    if (tf := _graph_toolchain_facts(summary)) is not None:
        out["native_toolchain_facts_json"] = json.dumps(
            tf.to_dict(), separators=(",", ":"), sort_keys=True
        )
    return out


def _flatten_graph_paths_streaming(
    con: sqlite3.Connection,
    graphs: GraphSource | Sequence[GraphSource],
    *,
    groovy_stages: Mapping[str, Stage] | None = None,
    write_meta: bool = True,
    spool_only: bool = False,
    unreconciled_stages: Optional[set[str]] = None,
    source_root: Optional[str | os.PathLike[str]] = None,
    expected_commit: str = "",
    batch_size: int = _STREAM_BATCH_SIZE,
) -> tuple[int, int, dict[str, str], Optional[NativeBuildGraph]]:
    """Single unified engine flattening pre-loaded `NativeBuildGraph`(s) or `.json.gz` path(s)."""
    seq: Sequence[GraphSource] = (
        (graphs,) if isinstance(graphs, (NativeBuildGraph, str, os.PathLike)) else graphs
    )
    if not seq:
        return 0, 0, {}, None

    _ensure_native_touch_table(con)
    prow = con.execute("SELECT id FROM file WHERE path = ?", (NATIVE_PORTAL_SENTINEL,)).fetchone()
    if prow is not None:
        portal_fid = int(prow[0])
        con.execute(
            "INSERT OR IGNORE INTO native_touch(case_stage_id, target, kind) "
            "SELECT touch.case_stage_id, symbol.qualname, 'portal' FROM touch "
            "JOIN symbol ON symbol.id = touch.symbol_id WHERE symbol.file_id = ?",
            (portal_fid,),
        )
        con.execute(
            "DELETE FROM touch WHERE symbol_id IN (SELECT id FROM symbol WHERE file_id = ?)",
            (portal_fid,),
        )
        con.execute("DELETE FROM symbol WHERE file_id = ?", (portal_fid,))
        con.execute("DELETE FROM file WHERE id = ?", (portal_fid,))

    nat_cnt_sql = "SELECT COUNT(*) FROM native_touch WHERE kind IN ('file', 'retention')"
    before_pairs = int(con.execute(nat_cnt_sql).fetchone()[0])
    portal_keys = [
        str(r[0])
        for r in con.execute(
            "SELECT DISTINCT target FROM native_touch WHERE kind = 'portal' ORDER BY target"
        )
    ]
    cs_arch_map: dict[int, str] = {}
    if portal_keys:
        cs_arch_map = {
            int(cs_id): (
                infer_stage_host_arch(str(sname), groovy_stages)
                if is_native_cbts_stage(str(sname))
                else "<excluded_non_native>"
            )
            for cs_id, sname in con.execute(
                "SELECT case_stage.id, stage.name FROM case_stage JOIN stage ON stage.id = case_stage.stage_id"
            )
        }

    meta_summary = NativeBuildGraph()
    digests: dict[str, str] = {}
    unresolved_portals = loaded_count = 0
    src_root_path = Path(source_root) if source_root else None
    py_files_in_db = (
        {str(r[0]) for r in con.execute("SELECT path FROM file WHERE path LIKE '%.py'")}
        if portal_keys
        else set()
    )
    py_custom_ops, py_triton_kernels = (
        _collect_python_defined_custom_ops(source_root) if portal_keys else (set(), set())
    )
    torch_probe_cs_ids = (
        {
            int(r[0])
            for r in con.execute(
                "SELECT cs.id FROM case_stage cs "
                "WHERE EXISTS ("
                "  SELECT 1 FROM process p JOIN process_diagnostic pd ON pd.process_id = p.id "
                "  WHERE p.stage_id = cs.stage_id AND pd.key = 'cbts_torch_probe' AND pd.value = '1'"
                ") AND NOT EXISTS ("
                "  SELECT 1 FROM process p2 "
                "  LEFT JOIN process_diagnostic pd_p ON pd_p.process_id = p2.id AND pd_p.key = 'cbts_torch_probe' "
                "  LEFT JOIN process_diagnostic pd_l ON pd_l.process_id = p2.id AND pd_l.key = 'cbts_torch_loaded' "
                "  LEFT JOIN process_diagnostic pd_a ON pd_a.process_id = p2.id AND pd_a.key = 'cbts_aux_tracker' "
                "  WHERE p2.stage_id = cs.stage_id AND p2.uid NOT LIKE '%/cbts_native_spool%' "
                "  AND COALESCE(pd_a.value, '0') != '1' "
                "  AND COALESCE(pd_l.value, '1') != '0' AND COALESCE(pd_p.value, '0') NOT IN ('1', 'na')"
                ")"
            )
        }
        if portal_keys
        else set()
    )

    for arch, sub_g, disposable in _iter_host_subgraphs(seq, expected_commit=expected_commit):
        loaded_count += 1
        if arch is not None:
            digests[arch] = _compute_single_graph_digest(sub_g)
        if portal_keys:
            unresolved_portals += _stream_expand_host_graph(
                con,
                sub_g,
                harch=arch,
                cs_arch_map=cs_arch_map,
                portal_keys=portal_keys,
                py_files_in_db=py_files_in_db,
                py_custom_ops=py_custom_ops,
                py_triton_kernels=py_triton_kernels,
                torch_probe_cs_ids=torch_probe_cs_ids,
                source_root=src_root_path,
                batch_size=batch_size,
            )
        if disposable:
            sub_g.portal_to_objects.clear()
            sub_g.object_files.clear()
            sub_g.object_forward_deps.clear()
        _merge_meta_summary_into(meta_summary, sub_g)
        del sub_g
        gc.collect()

    if loaded_count == 0:
        return 0, 0, {}, None

    after_pairs = int(con.execute(nat_cnt_sql).fetchone()[0])
    expanded = max(0, after_pairs - before_pairs)
    if write_meta:
        verified_stages, dlsym_flag = _compute_native_stage_readiness(
            con,
            allowed_host_archs=set(meta_summary.host_archs),
            require_host_arch_match=bool(meta_summary.host_archs),
            groovy_stages=groovy_stages,
            spool_only=spool_only,
            unreconciled_stages=unreconciled_stages,
        )
        meta = _format_native_meta_dict(
            meta_summary, digests, verified_stages, unresolved_portals, groovy_stages
        )
        if spool_only:
            meta["spool_only"] = "1"
        else:
            meta["native_schema"] = NATIVE_SCHEMA_VERSION
        if dlsym_flag is not None:
            meta["native_cuda_dlsym_hook"] = dlsym_flag
        con.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", list(meta.items()))
    con.commit()
    return expanded, unresolved_portals, digests, meta_summary


def flatten_native_portals_into_sqlite(
    con: sqlite3.Connection,
    graph: GraphSource | Sequence[GraphSource],
    groovy_stages: Mapping[str, Stage] | None = None,
) -> int:
    return _flatten_graph_paths_streaming(con, graph, groovy_stages=groovy_stages, write_meta=True)[
        0
    ]


def _is_published_leaf_name(nm: str, *, is_spool: bool) -> bool:
    if nm.startswith(".tmp") or ".tmp." in nm:
        return False
    return (
        (nm.startswith(".cbtsnative.") and nm.endswith(".spool"))
        if is_spool
        else nm.endswith(".sqlite")
    )


def _collect_published(
    paths: Sequence[str], *, is_spool: bool, exclude_real: Optional[str] = None
) -> list[str]:
    return sorted(
        {
            rp
            for p in paths
            if os.path.isfile(p)
            and _is_published_leaf_name(os.path.basename(p), is_spool=is_spool)
            and (rp := os.path.realpath(p)) != exclude_real
        }
    )


def _resolve_reducer_inputs(
    pattern: str, *, exclude_output: Optional[str] = None
) -> tuple[list[str], list[str]]:
    if not pattern or not pattern.strip():
        raise click.UsageError("Empty --glob pattern")
    exclude_real = os.path.realpath(exclude_output) if exclude_output else None

    def _glob_pub(gpat: Optional[str], *, is_spool: bool) -> list[str]:
        return (
            _collect_published(
                glob.glob(gpat, recursive=True), is_spool=is_spool, exclude_real=exclude_real
            )
            if gpat
            else []
        )

    if not glob.has_magic(pattern):
        cand, bname = ([pattern] if os.path.exists(pattern) else []), os.path.basename(pattern)
        if _is_published_leaf_name(bname, is_spool=False):
            return _collect_published(cand, is_spool=False, exclude_real=exclude_real), []
        if _is_published_leaf_name(bname, is_spool=True):
            return [], _collect_published(cand, is_spool=True, exclude_real=exclude_real)
        raise click.UsageError(f"Unsupported exact --glob input path: {pattern!r}")
    if pattern.endswith(("/", os.sep)):
        raise click.UsageError(f"Ambiguous trailing-slash --glob pattern: {pattern!r}")

    dir_part, base_pat = os.path.split(pattern)
    sibling_spool = (
        os.path.join(dir_part, ".cbtsnative.*.spool") if dir_part else ".cbtsnative.*.spool"
    )
    sqlite_glob = spool_glob = None
    if base_pat == "**":
        sqlite_glob = os.path.join(pattern, ".cbtscov.*.sqlite")
        spool_glob = os.path.join(pattern, ".cbtsnative.*.spool")
    elif base_pat == ".cbtscov.*.sqlite":
        sqlite_glob, spool_glob = pattern, sibling_spool
    elif base_pat == "*.sqlite":
        hidden_sqlite = (
            os.path.join(dir_part, ".cbtscov.*.sqlite") if dir_part else ".cbtsnative_none"
        )
        pub_vis = _glob_pub(pattern, is_spool=False)
        pub_hid = _glob_pub(
            os.path.join(dir_part, ".cbtscov.*.sqlite") if dir_part else ".cbtscov.*.sqlite",
            is_spool=False,
        )
        merged_sq = list(dict.fromkeys((*pub_vis, *pub_hid)))
        _ = hidden_sqlite
        return merged_sq, _glob_pub(sibling_spool, is_spool=True)
    elif base_pat == ".cbtsnative.*.spool":
        spool_glob = pattern
    elif base_pat.endswith(".sqlite") and not base_pat.startswith(".cbts"):
        if _glob_pub(sibling_spool, is_spool=True):
            raise click.UsageError(
                f"Ambiguous mixed --glob basename filter alongside native spools: {pattern!r}"
            )
        sqlite_glob = pattern
    else:
        raise click.UsageError(f"Ambiguous mixed --glob basename filter: {pattern!r}")
    return _glob_pub(sqlite_glob, is_spool=False), _glob_pub(spool_glob, is_spool=True)


def _insert_persistent_taint(
    con: sqlite3.Connection, stage_name: str, bare_test: str, reason: str, proc_suffix: str
) -> None:
    if not stage_name or stage_name == "*":
        return
    con.execute("INSERT OR IGNORE INTO stage(name) VALUES (?)", (stage_name,))
    st_id = int(con.execute("SELECT id FROM stage WHERE name=?", (stage_name,)).fetchone()[0])
    puid = f"{stage_name}/cbts_native_spool/{proc_suffix}"
    con.execute("INSERT OR IGNORE INTO process(uid, stage_id) VALUES (?, ?)", (puid, st_id))
    proc_id = int(
        con.execute("SELECT id FROM process WHERE uid=? AND stage_id=?", (puid, st_id)).fetchone()[
            0
        ]
    )
    if bare_test != "":
        con.execute(
            "INSERT OR IGNORE INTO process_diagnostic(process_id, key, value) "
            "VALUES (?, 'cbts_native_final', '1')",
            (proc_id,),
        )
    con.execute(
        "INSERT OR IGNORE INTO case_stage(test, stage_id) VALUES (?, ?)", (bare_test, st_id)
    )
    cs_id = int(
        con.execute(
            "SELECT id FROM case_stage WHERE test=? AND stage_id=?", (bare_test, st_id)
        ).fetchone()[0]
    )
    con.execute(
        "INSERT OR IGNORE INTO taint(process_id, case_stage_id, kind, reason) "
        "VALUES (?, ?, 'incomplete', ?)",
        (proc_id, cs_id, reason),
    )


def _scan_unreconciled_roster_stages(
    con: sqlite3.Connection,
    glob_pattern: str,
    sqlite_files: Sequence[str],
    spool_files: Sequence[str],
) -> set[str]:
    dirs = {os.path.dirname(os.path.abspath(p)) for p in (*sqlite_files, *spool_files) if p}
    base_dir = glob_pattern.split("*", 1)[0].split("?", 1)[0]
    if base_dir and os.path.isdir(base_dir):
        dirs.add(os.path.abspath(base_dir))

    _diag_by_p, single_dead_by_pid, verified_dead_pids = _classify_dead_subscribers(con)
    sub_by_stage_uid: dict[tuple[str, str], int] = {}
    for proc_id, puid, sname in con.execute(
        "SELECT process.id, process.uid, stage.name FROM process JOIN stage ON stage.id = process.stage_id"
    ):
        u_str = str(puid)
        if "/cbts_native_spool/" not in u_str and u_str:
            sub_by_stage_uid[(str(sname), u_str)] = int(proc_id)

    unrec: set[str] = set()
    wrote_taint = False
    recursive_scan = "**" in glob_pattern
    for d in sorted(dirs):
        if recursive_scan:
            dir_iter = [
                (rdp, sorted(rfns))
                for rdp, _rdns, rfns in os.walk(d)
                if os.path.basename(rdp) != "junit"
            ]
        else:
            try:
                dir_iter = [(d, sorted(os.listdir(d)))]
            except OSError:
                dir_iter = []
        for rdp, rfns in dir_iter:
            for rfn in rfns:
                if rfn.startswith(".cbtsroster.") and rfn.endswith(".pending"):
                    st_nm, init_test, reason_tag, proc_uid = "", "", "", ""
                    try:
                        raw_rt = (
                            (Path(rdp) / rfn).read_text(encoding="utf-8", errors="ignore").strip()
                        )
                        if raw_rt.startswith("{"):
                            obj = json.loads(raw_rt)
                            st_nm = str(obj.get("stage") or "").strip()
                            init_test = str(obj.get("init_test") or "").strip()
                            proc_uid = str(obj.get("process_uid") or "").strip()
                        elif "\t" in raw_rt:
                            kv = dict(ln.split("\t", 1) for ln in raw_rt.splitlines() if "\t" in ln)
                            st_nm = kv.get("STAGE", "").strip()
                            init_test = kv.get("INIT_TEST", "").strip()
                            reason_tag = kv.get("REASON", "").strip()
                            proc_uid = kv.get("PROCESS_UID", "").strip()
                        else:
                            st_nm = raw_rt.splitlines()[0].strip() if raw_rt else ""
                    except (OSError, ValueError, AttributeError):
                        st_nm = ""

                    # Match subscriber records strictly by exact `(stage, process_uid)` identity
                    matched_sub_id = (
                        sub_by_stage_uid.get((st_nm, proc_uid))
                        if (st_nm and proc_uid and not reason_tag)
                        else None
                    )
                    if matched_sub_id is not None:
                        if matched_sub_id in verified_dead_pids and (
                            dead_t := single_dead_by_pid.get(matched_sub_id)
                        ):
                            _insert_persistent_taint(
                                con,
                                st_nm,
                                dead_t,
                                "unreconciled_worker_roster",
                                f"{rfn}.{matched_sub_id}",
                            )
                            wrote_taint = True
                            continue
                        _insert_persistent_taint(con, st_nm, "", "unreconciled_worker_roster", rfn)
                        wrote_taint = True
                        unrec.add(st_nm)
                        continue

                    if st_nm and init_test and not reason_tag:
                        bare_t = _bare_test_id(init_test, st_nm)
                        if bare_t:
                            _insert_persistent_taint(
                                con, st_nm, bare_t, "unreconciled_worker_roster", rfn
                            )
                            wrote_taint = True
                            continue
                    if st_nm:
                        _insert_persistent_taint(
                            con,
                            st_nm,
                            "",
                            reason_tag or "unreconciled_worker_roster",
                            rfn,
                        )
                        wrote_taint = True
                    unrec.add(st_nm or "*")
    if wrote_taint:
        con.commit()
    return unrec


def _collect_expected_junit_paths(
    expected_junit: str,
    glob_pattern: str,
    sqlite_files: Sequence[str],
    spool_files: Sequence[str],
) -> list[str]:
    found: set[str] = set()

    def _is_prior_path(p: str) -> bool:
        return any(seg == "prior" or seg.startswith("prior_") for seg in Path(p).parts[:-1])

    raw_matches = glob.glob(expected_junit, recursive=True)
    # Companion `superseded-results*.xml` glob when `--expected-junit` targets `results*.xml`
    if "results" in os.path.basename(expected_junit) and "superseded-" not in os.path.basename(
        expected_junit
    ):
        sup_pat = os.path.join(
            os.path.dirname(expected_junit),
            os.path.basename(expected_junit).replace("results", "superseded-results", 1),
        )
        raw_matches.extend(glob.glob(sup_pat, recursive=True))

    parent_dirs: set[Path] = set()
    for mp in raw_matches:
        if not _is_prior_path(mp) and os.path.isfile(mp):
            ap = os.path.abspath(mp)
            found.add(ap)
            parent_dirs.add(Path(ap).parent)

    for pdir in parent_dirs:
        for sup_f in pdir.glob("superseded-results*.xml"):
            if sup_f.is_file():
                found.add(str(sup_f.resolve()))

    # Also include archive-extracted `<cov_dir>/junit/*.xml` produced by `extract_inputs`
    cov_dirs = {Path(os.path.abspath(p)).parent for p in (*sqlite_files, *spool_files) if p}
    base_d = glob_pattern.split("*", 1)[0].split("?", 1)[0]
    if base_d and os.path.isdir(base_d):
        cov_dirs.add(Path(os.path.abspath(base_d)))
    for cd in cov_dirs:
        jdir = cd / "junit"
        if jdir.is_dir():
            for jf in jdir.glob("*.xml"):
                if jf.is_file():
                    found.add(str(jf.resolve()))
    return sorted(found)


def _verify_junit_stage_completeness(
    con: sqlite3.Connection, junit_paths: Iterable[str]
) -> set[str]:
    import xml.etree.ElementTree as ET

    expected_by_stage: dict[str, set[str]] = defaultdict(set)
    for jpath in sorted(junit_paths):
        if any(seg == "prior" or seg.startswith("prior_") for seg in Path(jpath).parts[:-1]):
            continue
        try:
            root = ET.parse(jpath).getroot()
        except Exception:
            continue
        for tc in root.iter("testcase"):
            if (
                tc.find("skipped") is not None
                or tc.find("failure") is not None
                or tc.find("error") is not None
            ):
                continue
            stage, sep, classname = tc.get("classname", "").partition(".")
            tname = tc.get("name", "").strip()
            if not sep or not stage or not tname or not is_native_cbts_stage(stage):
                continue
            if classname.startswith("unittest."):
                continue
            parts = classname.split(".")
            split = next((i for i, p in enumerate(parts) if p.startswith("Test")), len(parts))
            mod = "/".join(parts[:split]) + ".py"
            expected_by_stage[stage].add("::".join([mod, *parts[split:], tname]))

    if not expected_by_stage:
        return set()

    recorded_by_stage: dict[str, set[str]] = defaultdict(set)
    for st_nm, test_nm in con.execute(
        "SELECT stage.name, case_stage.test FROM test_result "
        "JOIN case_stage ON case_stage.id = test_result.case_stage_id "
        "JOIN stage ON stage.id = case_stage.stage_id WHERE case_stage.test != ''"
    ):
        recorded_by_stage[str(st_nm)].add(str(test_nm))

    known_stages = {str(r[0]) for r in con.execute("SELECT name FROM stage")}
    incomplete_stages: set[str] = set()
    for st_nm, exp_cases in sorted(expected_by_stage.items()):
        if st_nm not in known_stages and f"{st_nm}-cbts" not in known_stages:
            continue
        rec = recorded_by_stage.get(st_nm, set()) | recorded_by_stage.get(f"{st_nm}-cbts", set())
        missing = sorted(exp_cases - rec)
        if missing:
            incomplete_stages.add(st_nm)
            for idx_m, m_case in enumerate(missing):
                _insert_persistent_taint(
                    con, st_nm, m_case, "missing_junit_case_coverage", f"junit_miss_{idx_m}"
                )
            _insert_persistent_taint(con, st_nm, "", "missing_junit_case_coverage", "junit_stage")
    if incomplete_stages:
        con.commit()
    return incomplete_stages


def _ingest_spool_files(
    con: sqlite3.Connection, spool_files: Sequence[str | Path]
) -> tuple[int, int, set[str]]:
    if not spool_files:
        return 0, 0, set()
    ingested_files = 0
    spool_stages: set[str] = set()
    id_cache: dict[tuple[object, ...], int] = {}
    pending_portal_touches: list[tuple[int, str]] = []
    taint_sql = "INSERT OR IGNORE INTO taint(process_id, case_stage_id, kind, reason) VALUES (?, ?, 'incomplete', ?)"

    def _get_id(tag: str, ins: str, sel: str, params: tuple[object, ...]) -> int:
        ck = (tag, *params)
        if ck not in id_cache:
            con.execute(ins, params)
            id_cache[ck] = int(con.execute(sel, params).fetchone()[0])
        return id_cache[ck]

    for sp_raw in sorted(Path(p) for p in spool_files):
        try:
            lines = sp_raw.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        if len(lines) < 2:
            continue
        line0, line1 = lines[0], lines[1]
        tagged = line0.startswith("STAGE\t") and line1.startswith("TEST\t")
        stage = line0[6:].strip() if tagged else (line0.strip() or "stage")
        raw_test = line1[5:].strip() if tagged else line1.strip()
        if not stage:
            continue

        bare_test = _bare_test_id(raw_test, stage) if raw_test else ""
        raw_body = [ln.strip() for ln in lines[2:] if ln.strip()]
        had_overflow = "__CBTS_OVERFLOW__" in raw_body
        had_loss = "__CBTS_LOSS__" in raw_body or "__CBTS_REPLAY_LOSS__" in raw_body
        had_final = "__CBTS_FINAL__" in raw_body or "__CBTS_NATIVE_OK__" in raw_body
        portals = {
            ln
            for ln in raw_body
            if ln not in _SPOOL_CONTROL_TOKENS
            and not (ln.startswith("__CBTS_") and ln.endswith("__"))
        }
        if not tagged and not (portals or had_overflow or had_loss or had_final):
            continue

        ingested_files += 1
        spool_stages.add(stage)
        st_id = _get_id(
            "st",
            "INSERT OR IGNORE INTO stage(name) VALUES (?)",
            "SELECT id FROM stage WHERE name=?",
            (stage,),
        )
        puid = f"{stage}/cbts_native_spool/{sp_raw.name}"
        proc_id = _get_id(
            "pr",
            "INSERT OR IGNORE INTO process(uid, stage_id) VALUES (?, ?)",
            "SELECT id FROM process WHERE uid=? AND stage_id=?",
            (puid, st_id),
        )
        dlsym_ok = "__CBTS_DLSYM_1__" in raw_body
        diag_rows = [
            (proc_id, "cbts_cuda_dlsym", "1" if dlsym_ok else "0"),
        ]
        if tagged and had_final:
            diag_rows.append((proc_id, "cbts_native_final", "1"))
        else:
            diag_rows.append((proc_id, "cbts_native_final", "0"))
        con.executemany(
            "INSERT OR IGNORE INTO process_diagnostic(process_id, key, value) VALUES (?, ?, ?)",
            diag_rows,
        )
        cs_ins, cs_sel = (
            "INSERT OR IGNORE INTO case_stage(test, stage_id) VALUES (?, ?)",
            "SELECT id FROM case_stage WHERE test=? AND stage_id=?",
        )
        if had_overflow:
            con.execute(
                taint_sql,
                (proc_id, _get_id("cs", cs_ins, cs_sel, ("", st_id)), "native_cuda_hook_overflow"),
            )
        if had_loss or portals:
            cs_id = _get_id("cs", cs_ins, cs_sel, (bare_test, st_id))
            if had_loss:
                con.execute(taint_sql, (proc_id, cs_id, "native_cuda_graph_loss"))
            if portals:
                pending_portal_touches.extend((cs_id, pkey) for pkey in sorted(portals))

    if pending_portal_touches:
        _ensure_native_touch_table(con)
        rows = [(cs_id, pkey, "portal") for cs_id, pkey in pending_portal_touches]
        for i in range(0, len(rows), _STREAM_BATCH_SIZE):
            con.executemany(
                "INSERT OR IGNORE INTO native_touch(case_stage_id, target, kind) VALUES (?, ?, ?)",
                rows[i : i + _STREAM_BATCH_SIZE],
            )
    con.commit()
    return len(pending_portal_touches), ingested_files, spool_stages


def merge_to_sqlite(pattern: str, out_path: str) -> tuple[sqlite3.Connection, int]:
    norm_pat = pattern.rstrip("/")
    sql_pat = (
        os.path.join(norm_pat, ".cbtscov.*.sqlite")
        if os.path.basename(norm_pat) == "**"
        else pattern
    )
    exclude_real = os.path.realpath(out_path) if out_path else None
    files = _collect_published(
        glob.glob(sql_pat, recursive=True), is_spool=False, exclude_real=exclude_real
    )
    return merge_databases(files, out_path), len(files)


@dataclass
class _ContributorSummary:
    path: str
    meta: dict[str, str]
    is_aggregate: bool
    has_rows: bool
    all_stages: set[str] = field(default_factory=set)
    native_stages: set[str] = field(default_factory=set)
    raw_portal_stages: set[str] = field(default_factory=set)


def _inspect_contributor(sqlite_path: str) -> _ContributorSummary:
    con = sqlite3.connect(read_only_uri(sqlite_path), uri=True)
    try:
        meta = {
            str(k): str(v) for k, v in con.execute("SELECT key, value FROM meta") if v is not None
        }
        raw_p_stages = {
            str(r[0])
            for r in con.execute(
                "SELECT DISTINCT stage.name FROM file JOIN symbol ON symbol.file_id=file.id "
                "JOIN touch ON touch.symbol_id=symbol.id JOIN case_stage ON case_stage.id=touch.case_stage_id "
                "JOIN stage ON stage.id=case_stage.stage_id WHERE file.path=? AND stage.name!=''",
                (NATIVE_PORTAL_SENTINEL,),
            )
        }
        if (
            con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_touch'"
            ).fetchone()
            is not None
        ):
            raw_p_stages.update(
                str(r[0])
                for r in con.execute(
                    "SELECT DISTINCT stage.name FROM native_touch "
                    "JOIN case_stage ON case_stage.id=native_touch.case_stage_id "
                    "JOIN stage ON stage.id=case_stage.stage_id "
                    "WHERE native_touch.kind='portal' AND stage.name!=''"
                )
            )
        return _ContributorSummary(
            sqlite_path,
            meta,
            bool({"tests", "files", "functions", "native_schema", "spool_only"} & set(meta)),
            con.execute("SELECT 1 FROM case_stage LIMIT 1").fetchone() is not None,
            {str(r[0]) for r in con.execute("SELECT name FROM stage WHERE name != ''")},
            {s for _, s in query_native_touch_stages(con, require_named_test=False)},
            raw_p_stages,
        )
    finally:
        con.close()


def _load_json_obj(raw: Optional[str], expected_type: type) -> Any:
    if raw:
        with contextlib.suppress(ValueError):
            if isinstance(val := json.loads(raw), expected_type):
                return val
    return None


def _parse_json_set(raw: Optional[str]) -> Optional[set[str]]:
    val = [] if raw == "[]" else _load_json_obj(raw, list)
    return set(val) if isinstance(val, list) and all(isinstance(x, str) for x in val) else None


def _parse_contrib_meta_graph(
    meta: Mapping[str, str], in_archs: set[str]
) -> Optional[NativeBuildGraph]:
    in_known = _parse_json_set(meta.get("native_known_files_json"))
    in_dlopen = _parse_json_set(meta.get("native_dlopen_files_json"))
    in_weak = _parse_json_set(meta.get("native_weak_hooks_json"))
    if in_known is None or in_dlopen is None or in_weak is None:
        return None
    g = NativeBuildGraph(
        known_files=in_known,
        host_archs=in_archs,
        dlopen_initializer_files=in_dlopen,
        weak_hook_symbols=in_weak,
    )
    if raw_mv2 := meta.get("native_mv2_files_json"):
        if (pmv2 := _load_json_obj(raw_mv2, dict)) is None or any(
            not isinstance(v, list) or not all(isinstance(x, str) for x in v) for v in pmv2.values()
        ):
            return None
        g.mv2_family_files = {str(k): set(v) for k, v in pmv2.items()}
    if raw_cones := meta.get("native_target_cones_json"):
        if (pcones := _load_json_obj(raw_cones, dict)) is None:
            return None
        for fpath, pair in pcones.items():
            if not (
                isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, list) for x in pair)
            ):
                return None
            g.file_target_cones[str(fpath)] = (tuple(map(str, pair[0])), tuple(map(str, pair[1])))
    if raw_tf := meta.get("native_toolchain_facts_json"):
        if (ptf := _load_json_obj(raw_tf, dict)) is None:
            return None
        setattr(g, "toolchain_facts", ToolchainFacts.from_dict(ptf))
    return g


def _fuse_verified_aggregate_native_meta(
    con: sqlite3.Connection,
    contributors: Sequence[_ContributorSummary],
    *,
    cli_graph: Optional[NativeBuildGraph],
    cli_digests: Mapping[str, str],
    cli_unresolved_portals: int,
    spool_files_count: int,
    spool_stages: set[str],
    env_commit_sha: str,
    groovy_stages: Mapping[str, Stage] | None,
    unreconciled_stages: set[str] | frozenset[str] = frozenset(),
) -> Optional[dict[str, str]]:
    """Verify and fuse `file-v3` metadata across aggregate, leaf, spool, and graph inputs."""
    env_commit_sha = env_commit_sha.strip()
    if not contributors or (env_commit_sha and not _COMMIT_SHA_RE.fullmatch(env_commit_sha)):
        return None
    cli_archs = set(cli_graph.host_archs) if cli_graph is not None else set()
    commits = {env_commit_sha.lower()} if env_commit_sha else set()
    fused_summary = NativeBuildGraph()
    if cli_graph is not None:
        _merge_meta_summary_into(fused_summary, cli_graph)
    fused_digests = dict(cli_digests)
    prior_verified: set[str] = set()
    prior_unverified: set[str] = set()
    prior_stage_archs: dict[str, str] = {}
    raw_or_leaf = set(spool_stages)
    dlsym_flags: list[bool] = []
    has_any_rows = False

    def _archs_ok(st_set: set[str], allowed: set[str], *, allow_unknown: bool = False) -> bool:
        for st in st_set:
            a = infer_stage_host_arch(st, groovy_stages)
            if (a not in allowed) if a else (not allow_unknown):
                return False
        return True

    for info in contributors:
        if info.meta.get("spool_only") == "1":
            return None
        if not info.has_rows and not info.is_aggregate:
            continue
        has_any_rows = has_any_rows or info.has_rows
        if info.is_aggregate:
            if not info.has_rows and info.meta.get("native_schema") != NATIVE_SCHEMA_VERSION:
                continue
            c_sha = info.meta.get("commit", "").strip()
            in_archs = _parse_json_set(info.meta.get("native_host_archs_json"))
            in_digests = _load_json_obj(info.meta.get("native_graph_digests_json"), dict)
            if (
                info.meta.get("native_schema") != NATIVE_SCHEMA_VERSION
                or not _COMMIT_SHA_RE.fullmatch(c_sha)
                or not in_archs
                or in_digests is None
            ):
                return None
            commits.add(c_sha.lower())
            for arch in in_archs:
                dg = in_digests.get(arch)
                if not isinstance(dg, str) or not dg or fused_digests.get(arch, dg) != dg:
                    return None
                fused_digests[arch] = dg
            in_ver = _parse_json_set(info.meta.get("native_verified_stages_json"))
            if in_ver is None or "native_dlopen_files_json" not in info.meta:
                return None
            allowed_cli = in_archs | cli_archs
            if not (
                _archs_ok(info.native_stages | in_ver, in_archs)
                and _archs_ok(info.raw_portal_stages, allowed_cli)
                and _archs_ok(info.all_stages, allowed_cli, allow_unknown=True)
                and (contrib_g := _parse_contrib_meta_graph(info.meta, in_archs)) is not None
            ):
                return None
            prior_verified.update(in_ver)
            prior_unverified.update(
                al
                for st in info.all_stages
                if is_native_cbts_stage(st) and st not in in_ver
                for al in _stage_aliases(st)
            )
            if raw_sa := info.meta.get("native_stage_archs_json"):
                with contextlib.suppress(ValueError):
                    if isinstance(psa := json.loads(raw_sa), dict):
                        for sk, sv in psa.items():
                            if isinstance(sv, str) and sv:
                                if prior_stage_archs.get(str(sk), sv) != sv:
                                    return None
                                prior_stage_archs[str(sk)] = sv
            raw_or_leaf.update(info.raw_portal_stages)
            if (
                any(not s.startswith("CPU-") for s in info.all_stages)
                or "native_cuda_dlsym_hook" in info.meta
            ):
                dlsym_flags.append(info.meta.get("native_cuda_dlsym_hook") == "1")
            _merge_meta_summary_into(fused_summary, contrib_g)
        else:
            if not env_commit_sha or not cli_archs or not _archs_ok(info.all_stages, cli_archs):
                return None
            raw_or_leaf.update(info.all_stages)

    if (
        (cli_archs and any(c.is_aggregate for c in contributors) and not env_commit_sha)
        or (
            spool_files_count > 0
            and (not env_commit_sha or not cli_archs or not _archs_ok(spool_stages, cli_archs))
        )
        or not has_any_rows
        or len(commits) != 1
        or not fused_summary.host_archs
    ):
        return None

    cur_ver, cli_dlsym = _compute_native_stage_readiness(
        con,
        allowed_host_archs=set(fused_summary.host_archs),
        require_host_arch_match=True,
        groovy_stages=groovy_stages,
        unreconciled_stages=set(unreconciled_stages),
    )
    eligible_new = {
        st
        for st in cur_ver
        if st in raw_or_leaf and infer_stage_host_arch(st, groovy_stages) in cli_archs
    }
    if cli_dlsym is not None:
        dlsym_flags.append(cli_dlsym == "1")
    rem_rows = list(
        con.execute(
            "SELECT stage.name, COUNT(*) FROM touch "
            "JOIN symbol ON symbol.id=touch.symbol_id "
            "JOIN file ON file.id=symbol.file_id "
            "JOIN case_stage ON case_stage.id=touch.case_stage_id "
            "JOIN stage ON stage.id=case_stage.stage_id "
            "WHERE file.path=? GROUP BY stage.name",
            (NATIVE_PORTAL_SENTINEL,),
        ).fetchall()
    )
    if (
        con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_touch'"
        ).fetchone()
        is not None
    ):
        rem_rows.extend(
            con.execute(
                "SELECT stage.name, COUNT(*) FROM native_touch "
                "JOIN case_stage ON case_stage.id=native_touch.case_stage_id "
                "JOIN stage ON stage.id=case_stage.stage_id "
                "WHERE native_touch.kind='portal' GROUP BY stage.name"
            ).fetchall()
        )
    total_unres = sum(
        int(cnt)
        for st_nm, cnt in rem_rows
        if infer_stage_host_arch(str(st_nm), groovy_stages) in fused_summary.host_archs
    )
    final_ver = (cur_ver & (prior_verified | eligible_new)) - prior_unverified
    out_meta = {
        **_format_native_meta_dict(
            fused_summary,
            fused_digests,
            final_ver,
            total_unres,
            groovy_stages,
        ),
        "commit": next(iter(commits)),
        "native_schema": NATIVE_SCHEMA_VERSION,
        "native_cuda_dlsym_hook": "1" if (dlsym_flags and all(dlsym_flags)) else "0",
    }
    if prior_stage_archs:
        merged_sa = json.loads(out_meta["native_stage_archs_json"])
        for st_k in final_ver:
            if st_k in prior_stage_archs:
                merged_sa[st_k] = prior_stage_archs[st_k]
        out_meta["native_stage_archs_json"] = json.dumps(merged_sa, sort_keys=True)
    return out_meta


def _collect_defs(node: ast.AST, prefix: str, rel: str, funcs: set[tuple[str, str]]) -> None:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.add((rel, prefix + child.name))
            _collect_defs(child, f"{prefix}{child.name}.<locals>.", rel, funcs)
        elif isinstance(child, ast.ClassDef):
            _collect_defs(child, f"{prefix}{child.name}.", rel, funcs)
        else:
            _collect_defs(child, prefix, rel, funcs)


def enumerate_defs(source_root: str) -> tuple[set[str], set[tuple[str, str]]]:
    funcs: set[tuple[str, str]] = set()
    patterns = read_source_config().get("run", "include", fallback="").split()
    source_root = os.path.realpath(source_root)
    repo_root = (
        os.path.dirname(source_root)
        if os.path.basename(source_root) == "tensorrt_llm"
        else source_root
    )
    top_levels = {p.split("/", 1)[0] for p in patterns}
    prune_top = bool(patterns) and not any(c in top for top in top_levels for c in "*?[")
    for dirpath, dirs, names in os.walk(source_root):
        if dirpath == repo_root and prune_top:
            dirs[:] = [d for d in dirs if d in top_levels]
        for nm in names:
            if not nm.endswith(".py"):
                continue
            full = os.path.join(dirpath, nm)
            rel = canonicalize_path(os.path.abspath(full), repo_root)
            if patterns and not any(fnmatchcase(rel, p) for p in patterns):
                continue
            with contextlib.suppress(OSError, SyntaxError):
                with open(full, encoding="utf-8") as src_fh:
                    _collect_defs(ast.parse(src_fh.read()), "", rel, funcs)
    return {f for f, _ in funcs}, funcs


_CSS = (
    "<style>body{font-family:-apple-system,Segoe UI,sans-serif;margin:24px;font-size:13px}"
    "h1{font-size:20px}a{color:#1a5fb4;text-decoration:none}a:hover{text-decoration:underline}"
    "table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ddd;padding:3px 8px;text-align:right}"
    "td.l,th.l{text-align:left}th{background:#eee}.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px}"
    ".t{color:#557;font-size:11px}summary{cursor:pointer;font-weight:600}"
    "details{margin:5px 0;border:1px solid #ddd;border-radius:6px;padding:4px 10px}</style>"
)


def _page_name(file: str) -> str:
    return f"{re.sub(r'[^A-Za-z0-9]', '_', file)}-{hashlib.sha1(file.encode('utf-8')).hexdigest()[:10]}.html"


def _summary_header_lines(
    rate_line: str,
    n_tests: int,
    n_files: int,
    n_data_files: int,
    n_native_files: int = 0,
    *,
    with_css: bool = False,
) -> list[str]:
    return (
        [
            f"<!doctype html><meta charset='utf-8'><title>CBTS coverage</title>{_CSS if with_css else ''}",
            "<h1>CBTS function-level coverage (PY_START)</h1>",
            f"<p>{n_tests} tests · {n_files} product files touched · {n_data_files} data files merged.</p>",
        ]
        + (
            [f"<p class='t'>{n_native_files} native files touched.</p>"]
            if n_native_files > 0
            else []
        )
        + ([f"<p><b>{escape(rate_line)}</b></p>"] if rate_line else [])
    )


def write_html_tree(
    out_dir: str,
    con: sqlite3.Connection,
    rate_line: str,
    n_tests: int,
    n_data_files: int,
    n_native_files: int = 0,
) -> None:
    files_dir = os.path.join(out_dir, "files")
    os.makedirs(files_dir, exist_ok=True)
    rows = con.execute(
        "SELECT DISTINCT file, qualname, test FROM touch_rows "
        "WHERE test != '' AND file != ? AND qualname NOT IN (?, ?) ORDER BY file, qualname, test",
        (NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME, NATIVE_REPORT_ONLY_QUALNAME),
    )
    by_dir: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    n_py_files = 0
    for file, fgrp in itertools.groupby(rows, key=lambda r: r[0]):
        n_py_files += 1
        funcs: dict[str, list[str]] = defaultdict(list)
        file_tests: set[str] = set()
        for _, qual, test in fgrp:
            funcs[qual].append(test)
            file_tests.add(test)
        h = [
            f"<!doctype html><meta charset='utf-8'><title>{escape(file)}</title>{_CSS}",
            f"<p><a href='../index.html'>&larr; index</a></p><h1 class='mono'>{escape(file)}</h1>",
            f"<p class='t'>{len(funcs)} functions touched</p>",
        ]
        for qual, tests in funcs.items():
            h.append(
                f"<details><summary class='mono'>{escape(qual)} "
                f"<span class='t'>&larr; {len(tests)} tests</span></summary>"
            )
            h.extend(f"<div class='mono t'>{escape(t)}</div>" for t in tests)
            h.append("</details>")
        Path(files_dir, _page_name(file)).write_text("\n".join(h), encoding="utf-8")
        by_dir[os.path.dirname(file)].append((file, len(funcs), len(file_tests)))

    h = _summary_header_lines(
        rate_line, n_tests, n_py_files, n_data_files, n_native_files, with_css=True
    )
    if os.path.exists(os.path.join(out_dir, "multi_node_ranks.json")):
        h.append("<p><a href='multi_node_ranks.json'>Multi-node rank completeness</a></p>")
    for d in sorted(by_dir):
        flist = by_dir[d]
        h.append(
            f"<details><summary class='mono'>{escape(d or '.')} <span class='t'>({len(flist)} files)</span></summary>"
            "<table><tr><th class='l'>file</th><th>funcs</th><th>tests</th></tr>"
        )
        for f, nf, nt in flist:
            h.append(
                f"<tr><td class='l mono'><a href='files/{_page_name(f)}'>{escape(os.path.basename(f))}</a></td>"
                f"<td>{nf}</td><td>{nt}</td></tr>"
            )
        h.append("</table></details>")
    Path(out_dir, "index.html").write_text("\n".join(h), encoding="utf-8")


def write_summary_html(
    out_dir: str,
    rate_line: str,
    n_tests: int,
    n_files: int,
    n_data_files: int,
    n_native_files: int = 0,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    Path(out_dir, "index.html").write_text(
        "\n".join(_summary_header_lines(rate_line, n_tests, n_files, n_data_files, n_native_files)),
        encoding="utf-8",
    )


def write_json(con: sqlite3.Connection, out_path: str) -> None:
    has_nt = (
        con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_touch'"
        ).fetchone()
        is not None
    )
    if has_nt:
        sql = (
            "SELECT test, file, qualname FROM touch_rows WHERE test != '' "
            "UNION SELECT CASE WHEN s.name='' THEN cs.test ELSE s.name || '/' || cs.test END AS test, "
            "CASE WHEN nt.kind='portal' THEN '<native_portal>' ELSE nt.target END AS file, "
            "CASE WHEN nt.kind='portal' THEN nt.target "
            "WHEN nt.kind='report_only' THEN '<native_report_only>' ELSE '<native>' END AS qualname "
            "FROM native_touch nt JOIN case_stage cs ON cs.id=nt.case_stage_id "
            "JOIN stage s ON s.id=cs.stage_id WHERE cs.test != '' "
            "ORDER BY test, file, qualname"
        )
    else:
        sql = "SELECT DISTINCT test, file, qualname FROM touch_rows WHERE test != '' ORDER BY test, file, qualname"
    rows = con.execute(sql)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("{")
        for idx, (test, grp) in enumerate(itertools.groupby(rows, key=lambda r: r[0])):
            items = sorted(f"{fl}::{ql}" for _, fl, ql in grp)
            f.write(("," if idx else "") + f"{json.dumps(test)}:{json.dumps(items)}")
        f.write("}")


@click.command("pystart-report", context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--expected-junit", default=None, help="glob of JUnit XMLs to detect missing multi-node cases"
)
@click.option(
    "--glob",
    "glob_pattern",
    default=".cbtscov.*.sqlite",
    help="glob for compact leaf or aggregate SQLite inputs",
)
@click.option("--out-sqlite", default=None, help="indexed compact touch DB for the selector")
@click.option(
    "--out-dir",
    default=None,
    help="directory for the summary HTML; add --full-html for per-file pages",
)
@click.option("--full-html", is_flag=True, help="also generate the full per-file HTML report")
@click.option("--out-json", default=None, help="optional full per-test -> [file::qualname] map")
@click.option(
    "--source-root",
    default=None,
    help="source tree; when given, compute file/function coverage rate",
)
@click.option(
    "--native-build-graph",
    "native_build_graph_paths",
    multiple=True,
    help="native_build_graph*.json.gz files to fuse and flatten",
)
@click.option(
    "--expected-commit",
    default="",
    help="expected 40-hex commit SHA; rejects build graphs or contributors from other commits",
)
def main(
    glob_pattern: str,
    out_sqlite: str | None,
    out_dir: str | None,
    full_html: bool,
    out_json: str | None,
    source_root: str | None,
    expected_junit: str | None,
    native_build_graph_paths: tuple[str, ...],
    expected_commit: str,
) -> None:
    """Merge compact CBTS coverage databases into a compact touch DB and reports."""
    if full_html and not out_dir:
        raise click.UsageError("--full-html requires --out-dir")

    sqlite_files, spool_files = _resolve_reducer_inputs(glob_pattern, exclude_output=out_sqlite)
    if not sqlite_files and not spool_files and out_sqlite and os.path.exists(out_sqlite):
        raise click.UsageError(
            f"No published SQLite or spool inputs matched --glob {glob_pattern!r}; "
            f"refusing to overwrite existing {out_sqlite!r}"
        )
    existing_has_usable_selector = False
    if out_sqlite and os.path.exists(out_sqlite):
        with contextlib.suppress(sqlite3.Error):
            with sqlite3.connect(read_only_uri(out_sqlite), uri=True) as ex_con:
                ex_spool = ex_con.execute(
                    "SELECT value FROM meta WHERE key='spool_only'"
                ).fetchone()
                has_passed = ex_con.execute(
                    "SELECT 1 FROM test_result WHERE outcome='passed' LIMIT 1"
                ).fetchone()
                existing_has_usable_selector = bool(
                    has_passed is not None and (ex_spool is None or ex_spool[0] != "1")
                )
    if not sqlite_files and spool_files and existing_has_usable_selector:
        raise click.UsageError(
            f"Refusing to overwrite selector database {out_sqlite!r} with a spool-only report"
        )
    contributors = [_inspect_contributor(p) for p in sqlite_files]
    pat_base = os.path.basename(glob_pattern)
    has_raw_leaf_contrib = any(not c.is_aggregate for c in contributors)
    is_exact_raw_leaf = (
        not glob.has_magic(glob_pattern)
        and len(contributors) == 1
        and not contributors[0].is_aggregate
    )
    is_filtered_raw_glob = (
        glob.has_magic(glob_pattern)
        and has_raw_leaf_contrib
        and pat_base not in (".cbtscov.*.sqlite", "*", "**", "*.sqlite")
    )
    is_loose_raw_leaf = is_exact_raw_leaf or is_filtered_raw_glob
    if is_exact_raw_leaf and existing_has_usable_selector:
        raise click.UsageError(
            f"Refusing to overwrite selector database {out_sqlite!r} with a single raw worker leaf"
        )
    groovy_stages = (
        parse_stages_from_groovy(gf, include_post_merge=True)
        if source_root and (gf := Path(source_root) / "jenkins" / "L0_Test.groovy").is_file()
        else None
    )

    exp_commit_clean = expected_commit.strip().lower()
    if exp_commit_clean and not _COMMIT_SHA_RE.fullmatch(exp_commit_clean):
        raise click.UsageError(
            f"--expected-commit requires a 40-character hex SHA, got {expected_commit!r}"
        )
    contrib_commits = {
        (c.meta.get("commit") or c.meta.get("collection_commit") or "").strip().lower()
        for c in contributors
        if (c.meta.get("commit") or c.meta.get("collection_commit") or "").strip()
    }
    agreed_contrib_commit = (
        next(iter(contrib_commits))
        if len(contrib_commits) == 1 and _COMMIT_SHA_RE.fullmatch(next(iter(contrib_commits)))
        else ""
    )
    raw_env_c = (
        (os.environ.get("GIT_COMMIT") or os.environ.get("gitlabCommit") or "").strip().lower()
    )
    valid_env_c = raw_env_c if _COMMIT_SHA_RE.fullmatch(raw_env_c) else ""
    commit_sha = exp_commit_clean or agreed_contrib_commit or valid_env_c
    if not commit_sha and source_root:
        proc = subprocess.run(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and _COMMIT_SHA_RE.fullmatch(proc.stdout.strip()):
            commit_sha = proc.stdout.strip().lower()
    env_commit = commit_sha

    if out_sqlite is not None:
        out_target = Path(out_sqlite)
        out_target.parent.mkdir(parents=True, exist_ok=True)
        work_db_path = str(
            out_target.parent
            / f".tmp-cbts-report.{os.getpid()}.{secrets.token_hex(4)}.{out_target.name}"
        )
    else:
        fd, work_db_path = tempfile.mkstemp(prefix="cbts_merge_", suffix=".sqlite")
        os.close(fd)

    con: Optional[sqlite3.Connection] = None
    try:
        con = merge_databases(sqlite_files, work_db_path)
        has_digest_conflict = (
            con.execute(
                "SELECT 1 FROM meta WHERE key='native_graph_digest_conflict' AND value='1'"
            ).fetchone()
            is not None
        )
        con.execute(
            "DELETE FROM meta WHERE key LIKE 'native_%' OR key IN ('unresolved_portals', 'spool_only')"
        )
        _, n_spool_files, spool_stages = _ingest_spool_files(con, spool_files)
        n_sqlite_files = len(sqlite_files)
        n_data_files = n_sqlite_files + n_spool_files
        spool_only = (
            (n_sqlite_files == 0 and n_spool_files > 0)
            or all(c.meta.get("spool_only") == "1" for c in contributors if contributors)
            and bool(contributors)
        )
        if existing_has_usable_selector:
            new_passed = con.execute(
                "SELECT 1 FROM test_result WHERE outcome='passed' LIMIT 1"
            ).fetchone()
            if spool_only or new_passed is None:
                raise click.UsageError(
                    f"Refusing to overwrite usable selector database {out_sqlite!r} "
                    "with a spool-only or 0-passed report"
                )

        unrec_roster = _scan_unreconciled_roster_stages(
            con, glob_pattern, sqlite_files, spool_files
        )
        has_commit_mismatch = (
            con.execute("SELECT 1 FROM meta WHERE key='commit_conflict' AND value='1'").fetchone()
            is not None
            or len(contrib_commits) > 1
            or any(not _COMMIT_SHA_RE.fullmatch(cc) for cc in contrib_commits)
        )
        if exp_commit_clean:
            for c_info in contributors:
                c_com = (
                    c_info.meta.get("commit") or c_info.meta.get("collection_commit") or ""
                ).strip()
                if c_com:
                    if c_com.lower() != exp_commit_clean.lower():
                        has_commit_mismatch = True
                elif c_info.has_rows:
                    unrec_roster.update(c_info.all_stages or {"*"})
        if has_commit_mismatch:
            raise click.ClickException(
                "Refusing to publish coverage database with conflicting or mismatched commit metadata"
            )
        if is_loose_raw_leaf or has_digest_conflict:
            unrec_roster.add("*")
        if expected_junit:
            unrec_roster |= _verify_junit_stage_completeness(
                con,
                _collect_expected_junit_paths(
                    expected_junit, glob_pattern, sqlite_files, spool_files
                ),
            )
        fuse_mode = any(c.is_aggregate for c in contributors) and (
            any(c.meta.get("native_schema") == NATIVE_SCHEMA_VERSION for c in contributors)
            or bool(native_build_graph_paths)
        )
        try:
            n_native_pairs, unresolved_portals, cli_digests, cli_meta_graph = (
                _flatten_graph_paths_streaming(
                    con,
                    native_build_graph_paths,
                    groovy_stages=groovy_stages,
                    write_meta=not fuse_mode,
                    spool_only=spool_only,
                    unreconciled_stages=unrec_roster,
                    source_root=source_root,
                    expected_commit=exp_commit_clean,
                )
                if native_build_graph_paths
                else (0, 0, {}, None)
            )
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        if spool_only and exp_commit_clean and cli_meta_graph is None:
            raise click.ClickException(
                "Refusing to publish spool-only diagnostic report without a matching build graph"
            )
        extra_native_meta = (
            _fuse_verified_aggregate_native_meta(
                con,
                contributors,
                cli_graph=cli_meta_graph,
                cli_digests=cli_digests,
                cli_unresolved_portals=unresolved_portals,
                spool_files_count=n_spool_files,
                spool_stages=spool_stages,
                env_commit_sha=env_commit,
                groovy_stages=groovy_stages,
                unreconciled_stages=unrec_roster,
            )
            or {}
            if fuse_mode
            else {}
        )
        if not extra_native_meta and cli_meta_graph is None:
            _, bare_dlsym = _compute_native_stage_readiness(
                con,
                allowed_host_archs=set(),
                require_host_arch_match=False,
                groovy_stages=groovy_stages,
                unreconciled_stages=unrec_roster,
            )
            if bare_dlsym is not None:
                extra_native_meta["native_cuda_dlsym_hook"] = bare_dlsym

        py_filter = (NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME, NATIVE_REPORT_ONLY_QUALNAME)
        (_n_py_tests, n_leg_nat_files) = con.execute(
            "SELECT COUNT(DISTINCT test), COUNT(DISTINCT CASE WHEN file != ? AND qualname IN (?, ?) THEN file END) "
            "FROM touch_rows WHERE test != ''",
            py_filter,
        ).fetchone()
        nt_files = 0
        if (
            con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_touch'"
            ).fetchone()
            is not None
        ):
            (nt_files,) = con.execute(
                "SELECT COUNT(DISTINCT CASE WHEN cs.test != '' "
                "AND nt.kind IN ('file', 'retention', 'report_only') THEN nt.target END) "
                "FROM native_touch nt JOIN case_stage cs ON cs.id = nt.case_stage_id"
            ).fetchone()
            (n_tests,) = con.execute(
                "SELECT COUNT(*) FROM ("
                "SELECT DISTINCT test AS qt FROM touch_rows WHERE test != '' AND file != ? AND qualname NOT IN (?, ?) "
                "UNION "
                "SELECT DISTINCT CASE WHEN s.name='' THEN cs.test ELSE s.name || '/' || cs.test END AS qt "
                "FROM native_touch nt JOIN case_stage cs ON cs.id = nt.case_stage_id "
                "JOIN stage s ON s.id = cs.stage_id WHERE cs.test != '')",
                py_filter,
            ).fetchone()
        else:
            n_tests = int(_n_py_tests)
        n_native_files = int(n_leg_nat_files) + int(nt_files)
        touched_funcs = {
            (r[0], r[1])
            for r in con.execute(
                "SELECT DISTINCT file, qualname FROM touch_rows "
                "WHERE test != '' AND file != ? AND qualname NOT IN (?, ?)",
                py_filter,
            )
        }
        touched_py_files = {f for f, _ in touched_funcs}
        n_files, n_funcs = len(touched_py_files), len(touched_funcs)

        if cli_meta_graph is not None and (
            not fuse_mode or extra_native_meta.get("native_schema") == NATIVE_SCHEMA_VERSION
        ):
            print(
                f"CBTS native {NATIVE_SCHEMA_VERSION}: fused {len(cli_digests) or 1} graph(s) "
                f"(archs={sorted(cli_meta_graph.host_archs)}) -> flattened {n_native_pairs} "
                f"(case_stage, file) pairs across {n_native_files}/{len(cli_meta_graph.known_files)} "
                f"native files ({unresolved_portals} unresolved portal(s))"
            )
        elif extra_native_meta.get("native_schema") == NATIVE_SCHEMA_VERSION:
            archs_out = json.loads(extra_native_meta.get("native_host_archs_json", "[]"))
            print(
                f"CBTS native {NATIVE_SCHEMA_VERSION}: merged aggregate metadata (archs={archs_out}) -> "
                f"{n_native_files} native files touched"
            )

        print(
            f"CBTS PY_START: merged {n_data_files} data files -> "
            f"{n_tests} tests, {n_files} product files, {n_funcs} functions touched"
        )
        n_meta, n_unsafe = con.execute(
            "SELECT COUNT(*), COALESCE(SUM(CASE WHEN outcome IS NULL OR outcome != 'passed' "
            "OR tainted != 0 THEN 1 ELSE 0 END), 0) FROM test_case_meta WHERE test != ''"
        ).fetchone()
        print(
            f"CBTS completeness: {n_meta} (test, stage) rows, {n_unsafe} not safe to skip (non-passed or tainted)"
        )

        expected = (
            junit_multi_node_cases(glob.glob(expected_junit, recursive=True))
            if expected_junit
            else ()
        )
        rank_audit = rank_completeness(con, expected)
        if rank_audit:
            complete = sum(item["complete"] for item in rank_audit)
            print(
                f"CBTS multi-node ranks: {complete}/{len(rank_audit)} complete (test, stage) rows"
            )
            for item in rank_audit:
                print(f"CBTS ranks: {json.dumps(item, sort_keys=True)}")
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
                with open(
                    os.path.join(out_dir, "multi_node_ranks.json"), "w", encoding="utf-8"
                ) as report:
                    json.dump(rank_audit, report, indent=2)

        meta: dict[str, str] = {
            "schema_version": SCHEMA_VERSION,
            "tests": str(n_tests),
            "files": str(n_files),
            "functions": str(n_funcs),
            "native_files": str(n_native_files),
        }
        if env_commit:
            meta["commit"] = env_commit
        if spool_only:
            meta["spool_only"] = "1"
        meta.update(extra_native_meta)

        rate_line = ""
        if source_root:
            coverable_files, all_funcs = enumerate_defs(source_root)
            touched_files = touched_py_files & coverable_files
            touched_in_scope = touched_funcs & all_funcs
            fr = 100.0 * len(touched_files) / len(coverable_files) if coverable_files else 0.0
            qr = 100.0 * len(touched_in_scope) / len(all_funcs) if all_funcs else 0.0
            rate_line = (
                f"coverage rate: files {len(touched_files)}/{len(coverable_files)} ({fr:.1f}%), "
                f"functions {len(touched_in_scope)}/{len(all_funcs)} ({qr:.1f}%)"
            )
            print(rate_line)
            meta.update(
                {
                    "file_rate_pct": f"{fr:.2f}",
                    "func_rate_pct": f"{qr:.2f}",
                    "total_files": str(len(coverable_files)),
                    "total_functions": str(len(all_funcs)),
                }
            )

        con.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", list(meta.items()))
        con.commit()
        if out_json:
            write_json(con, out_json)
            print(f"wrote {out_json}")
        if out_dir:
            if full_html:
                write_html_tree(out_dir, con, rate_line, n_tests, n_data_files, n_native_files)
            else:
                write_summary_html(
                    out_dir, rate_line, n_tests, n_files, n_data_files, n_native_files
                )
            print(f"wrote {out_dir}/index.html")
        con.close()
        con = None
        if out_sqlite is not None:
            os.replace(work_db_path, out_sqlite)
            print(f"wrote {out_sqlite}")
    finally:
        if con is not None:
            con.close()
        with contextlib.suppress(OSError):
            if os.path.exists(work_db_path):
                os.unlink(work_db_path)


if __name__ == "__main__":
    main()
