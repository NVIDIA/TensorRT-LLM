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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from html import escape
from pathlib import Path
from typing import Any, Optional

import click

from cbts.blocks import ARM_STAGE_MARKERS, Stage, infer_stage_host_arch, parse_stages_from_groovy
from cbts.coverage.collection.compact_db import (
    SCHEMA_VERSION,
    _bare_test_id,
    canonicalize_path,
    merge_databases,
    read_only_uri,
)
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME
from cbts.coverage.collection.pystart import read_source_config
from cbts.coverage.collection.toolchain_probe import ToolchainFacts
from cbts.coverage.selection.touch_db import merge_toolchain_facts, query_untainted_native_stages

_ARM_STAGE_MARKERS: tuple[str, ...] = ARM_STAGE_MARKERS
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_STREAM_BATCH_SIZE = 50_000
_PEEK_HOST_ARCHS_RE = re.compile(rb'"host_archs"\s*:\s*\[([^\]]*)\]')
_SPOOL_CONTROL_TOKENS: frozenset[str] = frozenset(
    "__CBTS_OVERFLOW__ __CBTS_LOSS__ __CBTS_REPLAY_LOSS__ __CBTS_FINAL__ __CBTS_NATIVE_OK__".split()
)


def _graph_toolchain_facts(graph: Optional[NativeBuildGraph]) -> Optional[ToolchainFacts]:
    raw = (
        (getattr(graph, "toolchain_facts", None) or getattr(graph, "facts", None))
        if graph
        else None
    )
    return (
        raw
        if isinstance(raw, ToolchainFacts)
        else (ToolchainFacts.from_dict(raw) if isinstance(raw, dict) and raw else None)
    )


def _attach_toolchain_facts(graph: NativeBuildGraph, facts: Optional[ToolchainFacts]) -> None:
    if facts is not None:
        setattr(graph, "toolchain_facts", facts)


def _strip_arch_prefix(unit_id: str, host_arch: str) -> str:
    prefix = f"{host_arch}@"
    return unit_id[len(prefix) :] if unit_id.startswith(prefix) else unit_id


def _merge_graphs_with_facts(items: Sequence[NativeBuildGraph]) -> NativeBuildGraph:
    merged = items[0] if len(items) == 1 else NativeBuildGraph.merge(items)
    tf: Optional[ToolchainFacts] = None
    for it in items:
        tf = merge_toolchain_facts(tf, _graph_toolchain_facts(it))
    _attach_toolchain_facts(merged, tf)
    return merged


def _extract_host_subgraph(graph: NativeBuildGraph, host_arch: str) -> NativeBuildGraph:
    if graph.host_archs == {host_arch} and not any("@" in u for u in graph.object_files):
        return graph
    prefix = f"{host_arch}@"
    strip = lambda uid: _strip_arch_prefix(uid, host_arch)  # noqa: E731
    keep = lambda uid: uid.startswith(prefix) or "@" not in uid  # noqa: E731

    obj_files: dict[str, set[str]] = {}
    for uid, fset in graph.object_files.items():
        if keep(uid):
            obj_files.setdefault(strip(uid), set()).update(fset)
    fwd_deps: dict[str, set[str]] = {}
    for uid, deps in graph.object_forward_deps.items():
        if keep(uid) and (kept := {strip(d) for d in deps if keep(d)}):
            fwd_deps.setdefault(strip(uid), set()).update(kept)
    portals = {
        pkey: kept
        for pkey, oids in graph.portal_to_objects.items()
        if (kept := {strip(o) for o in oids if keep(o)})
    }
    sub = NativeBuildGraph(
        object_files=obj_files, object_forward_deps=fwd_deps, portal_to_objects=portals
    )
    _merge_meta_summary_into(sub, graph)
    sub.host_archs = {host_arch}
    return sub


def _build_arch_subgraphs(
    graph: NativeBuildGraph, raw_graphs: Sequence[NativeBuildGraph] | None = None
) -> dict[str, NativeBuildGraph]:
    if not graph.host_archs:
        return {}
    grouped_raw: dict[str, list[NativeBuildGraph]] = defaultdict(list)
    unsplit_archs: set[str] = set()
    for rg in raw_graphs or ():
        if rg.host_archs:
            for arch in rg.host_archs:
                grouped_raw[arch].append(_extract_host_subgraph(rg, arch))
        else:
            unsplit_archs.update(graph.host_archs)

    return {
        arch: _merge_graphs_with_facts(items)
        if (items := grouped_raw.get(arch)) and arch not in unsplit_archs
        else _extract_host_subgraph(graph, arch)
        for arch in sorted(graph.host_archs)
    }


def _compute_single_graph_digest(sub_graph: NativeBuildGraph) -> str:
    payload = json.dumps(sub_graph.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _compute_graph_digests(arch_graphs: Mapping[str, NativeBuildGraph]) -> dict[str, str]:
    return {arch: _compute_single_graph_digest(g) for arch, g in sorted(arch_graphs.items())}


def _peek_json_gz_host_archs(path: str | os.PathLike[str]) -> Optional[set[str]]:
    try:
        with gzip.open(path, "rb") as gz:
            head = gz.read(16384)
        if (m := _PEEK_HOST_ARCHS_RE.search(head)) is None:
            return None
        parsed = json.loads(b"[" + m.group(1) + b"]")
        return (
            set(parsed)
            if isinstance(parsed, list) and all(isinstance(x, str) and x for x in parsed)
            else None
        )
    except Exception:
        return None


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
    _attach_toolchain_facts(
        acc, merge_toolchain_facts(_graph_toolchain_facts(acc), _graph_toolchain_facts(src))
    )


def _compute_native_stage_readiness(
    con: sqlite3.Connection,
    *,
    allowed_host_archs: set[str],
    require_host_arch_match: bool,
    groovy_stages: Mapping[str, Stage] | None = None,
    spool_only: bool = False,
) -> tuple[set[str], Optional[str]]:
    if spool_only:
        return set(), "0"
    has_non_spool_diag = (
        con.execute(
            "SELECT 1 FROM process_diagnostic pd JOIN process p ON p.id = pd.process_id "
            "WHERE p.uid NOT LIKE '%/cbts_native_spool%' LIMIT 1"
        ).fetchone()
        is not None
    )
    procs_by_stage: dict[int, list[tuple[int, str]]] = defaultdict(list)
    diag_by_proc: dict[int, dict[str, str]] = defaultdict(dict)
    if has_non_spool_diag:
        for pid, puid, sid in con.execute("SELECT id, uid, stage_id FROM process"):
            procs_by_stage[int(sid)].append((int(pid), str(puid)))
        for pid, k, v in con.execute("SELECT process_id, key, value FROM process_diagnostic"):
            diag_by_proc[int(pid)][str(k)] = str(v)

    verified: set[str] = set()
    for sid, sname in query_untainted_native_stages(con):
        if require_host_arch_match and (
            not (harch := infer_stage_host_arch(sname, groovy_stages))
            or harch not in allowed_host_archs
        ):
            continue
        if has_non_spool_diag:
            stage_procs = procs_by_stage.get(sid, [])
            if not stage_procs:
                continue
            all_final = all(
                diag_by_proc.get(pid, {}).get("cbts_native_final") == "1"
                and diag_by_proc.get(pid, {}).get("cbts_cuda_probe") != "0"
                for pid, _ in stage_procs
            )
            has_cuda = sname.startswith("CPU-") or any(
                diag_by_proc.get(pid, {}).get("cbts_cuda_probe") == "1"
                or "/cbts_native_spool" in puid
                for pid, puid in stage_procs
            )
            if not (all_final and has_cuda):
                continue
        verified.add(sname)

    dlsym_flag: Optional[str] = None
    if has_non_spool_diag and (
        gpu_py_procs := [
            pid
            for sid, sname in con.execute("SELECT id, name FROM stage")
            if not str(sname).startswith("CPU-")
            for pid, puid in procs_by_stage.get(int(sid), [])
            if "/cbts_native_spool" not in puid
        ]
    ):
        dlsym_flag = (
            "1"
            if all(
                (
                    diag_by_proc.get(pid, {}).get("cbts_cuda_dlsym")
                    or diag_by_proc.get(pid, {}).get("cbts_dlsym_hook")
                )
                == "1"
                for pid in gpu_py_procs
            )
            else "0"
        )
    return verified, dlsym_flag


def _count_native_touches(con: sqlite3.Connection) -> int:
    row = con.execute(
        "SELECT COUNT(*) FROM touch JOIN symbol ON symbol.id = touch.symbol_id WHERE symbol.qualname = ?",
        (NATIVE_TOUCH_QUALNAME,),
    ).fetchone()
    return int(row[0]) if row else 0


def _ensure_native_sym_ids(
    con: sqlite3.Connection, missing_files: set[str], native_sym_id_by_file: dict[str, int]
) -> None:
    if not missing_files:
        return
    sorted_missing = sorted(missing_files)
    con.executemany("INSERT OR IGNORE INTO file(path) VALUES (?)", [(p,) for p in sorted_missing])
    for i in range(0, len(sorted_missing), 400):
        chunk = sorted_missing[i : i + 400]
        ph = ",".join("?" for _ in chunk)
        if fids := [
            int(r[0]) for r in con.execute(f"SELECT id FROM file WHERE path IN ({ph})", chunk)
        ]:
            con.executemany(
                "INSERT OR IGNORE INTO symbol(file_id, qualname) VALUES (?, ?)",
                [(fid, NATIVE_TOUCH_QUALNAME) for fid in fids],
            )
        for fpath, sym_id in con.execute(
            f"SELECT f.path, s.id FROM symbol s JOIN file f ON s.file_id = f.id "
            f"WHERE s.qualname = ? AND f.path IN ({ph})",
            [NATIVE_TOUCH_QUALNAME, *chunk],
        ):
            native_sym_id_by_file[str(fpath)] = int(sym_id)


def _stream_expand_host_graph(
    con: sqlite3.Connection,
    target_graph: NativeBuildGraph,
    *,
    harch: Optional[str],
    use_arch: bool,
    cs_arch_map: Mapping[int, str],
    sym_rows: Sequence[tuple[int, str]],
    native_sym_id_by_file: dict[str, int],
    batch_size: int = _STREAM_BATCH_SIZE,
) -> int:
    """Stream-expand `<native_portal>` rows matching `harch` in bounded SQLite batches."""
    resolved_cache: dict[str, set[str]] = {}
    touch_batch: list[tuple[int, int]] = []
    del_batch: list[tuple[int, int]] = []
    unresolved_portals = 0
    ins_sql = "INSERT OR IGNORE INTO touch(case_stage_id, symbol_id) VALUES (?, ?)"
    del_sql = "DELETE FROM touch WHERE case_stage_id = ? AND symbol_id = ?"

    for sym_id_raw, portal_key in sym_rows:
        sym_id, pkey = int(sym_id_raw), str(portal_key)
        cs_ids = [
            int(r[0])
            for r in con.execute("SELECT case_stage_id FROM touch WHERE symbol_id = ?", (sym_id,))
        ]
        matching_cs = (
            [cs_id for cs_id in cs_ids if cs_arch_map.get(cs_id, "") == harch]
            if use_arch
            else cs_ids
        )
        if not matching_cs:
            continue
        fpaths = resolved_cache.get(pkey)
        if fpaths is None:
            fpaths = target_graph.files_for_portal(pkey, host_arch=harch)
            resolved_cache[pkey] = fpaths
        if not fpaths:
            unresolved_portals += len(matching_cs)
            continue
        if missing_fp := {fp for fp in fpaths if fp not in native_sym_id_by_file}:
            _ensure_native_sym_ids(con, missing_fp, native_sym_id_by_file)
        nsids = [native_sym_id_by_file[fp] for fp in fpaths if fp in native_sym_id_by_file]
        for cs_id in matching_cs:
            touch_batch.extend((cs_id, nsid) for nsid in nsids)
            del_batch.append((cs_id, sym_id))
            if len(touch_batch) >= batch_size:
                con.executemany(ins_sql, touch_batch)
                touch_batch.clear()
        if len(del_batch) >= batch_size:
            con.executemany(del_sql, del_batch)
            del_batch.clear()

    if touch_batch:
        con.executemany(ins_sql, touch_batch)
    if del_batch:
        con.executemany(del_sql, del_batch)
    return unresolved_portals


def _format_native_meta_dict(
    summary: NativeBuildGraph,
    digests: Mapping[str, str],
    verified_stages: set[str],
    unresolved_portals: int,
) -> dict[str, str]:
    cones = {
        k: [sorted(set(v[0])), sorted(set(v[1]))]
        for k, v in sorted(summary.file_target_cones.items())
    }
    mv2 = {k: sorted(v) for k, v in sorted(summary.mv2_family_files.items()) if v}
    out = {
        "native_host_archs_json": json.dumps(sorted(summary.host_archs)),
        "native_graph_digests_json": json.dumps(dict(digests), sort_keys=True),
        "native_known_files_json": json.dumps(sorted(summary.known_files)),
        "native_target_cones_json": json.dumps(cones, separators=(",", ":")),
        "native_dlopen_files_json": json.dumps(sorted(summary.dlopen_initializer_files)),
        "native_mv2_files_json": json.dumps(mv2, separators=(",", ":")),
        "native_weak_hooks_json": json.dumps(sorted(summary.weak_hook_symbols)),
        "native_verified_stages_json": json.dumps(sorted(verified_stages)),
        "unresolved_portals": str(unresolved_portals),
    }
    if (tf := _graph_toolchain_facts(summary)) is not None:
        out["native_toolchain_facts_json"] = json.dumps(
            tf.to_dict(), separators=(",", ":"), sort_keys=True
        )
    return out


def _write_flattened_native_meta(
    con: sqlite3.Connection,
    meta_graph: NativeBuildGraph,
    digests: Mapping[str, str],
    unresolved_portals: int,
    *,
    use_arch: bool,
    groovy_stages: Mapping[str, Stage] | None,
    spool_only: bool,
) -> None:
    verified_stages, dlsym_flag = _compute_native_stage_readiness(
        con,
        allowed_host_archs=set(meta_graph.host_archs),
        require_host_arch_match=use_arch,
        groovy_stages=groovy_stages,
        spool_only=spool_only,
    )
    meta = _format_native_meta_dict(meta_graph, digests, verified_stages, unresolved_portals)
    meta["spool_only" if spool_only else "native_schema"] = "1" if spool_only else "file-v1"
    if dlsym_flag is not None:
        meta["native_cuda_dlsym_hook"] = dlsym_flag
    con.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", list(meta.items()))


def _prepare_portal_expansion_state(
    con: sqlite3.Connection, groovy_stages: Mapping[str, Stage] | None
) -> tuple[Optional[int], list[tuple[int, str]], dict[int, str], dict[str, int]]:
    row = con.execute("SELECT id FROM file WHERE path = ?", (NATIVE_PORTAL_SENTINEL,)).fetchone()
    if row is None:
        return None, [], {}, {}
    portal_file_id = int(row[0])
    sym_rows = [
        (int(r[0]), str(r[1]))
        for r in con.execute("SELECT id, qualname FROM symbol WHERE file_id = ?", (portal_file_id,))
    ]
    cs_arch_map = {
        int(cs_id): infer_stage_host_arch(str(sname), groovy_stages)
        for cs_id, sname in con.execute(
            "SELECT case_stage.id, stage.name FROM case_stage JOIN stage ON stage.id = case_stage.stage_id"
        )
    }
    native_sym_id_by_file = {
        str(fpath): int(sym_id)
        for fpath, sym_id in con.execute(
            "SELECT f.path, s.id FROM symbol s JOIN file f ON s.file_id = f.id WHERE s.qualname = ?",
            (NATIVE_TOUCH_QUALNAME,),
        )
    }
    return portal_file_id, sym_rows, cs_arch_map, native_sym_id_by_file


def _finalize_portal_expansion(
    con: sqlite3.Connection,
    portal_file_id: Optional[int],
    before_pairs: int,
    meta_graph: NativeBuildGraph,
    digests: Mapping[str, str],
    unresolved_portals: int,
    *,
    write_meta: bool,
    use_arch: bool,
    groovy_stages: Mapping[str, Stage] | None,
    spool_only: bool,
) -> int:
    if portal_file_id is not None:
        con.execute(
            "DELETE FROM symbol WHERE file_id = ? "
            "AND NOT EXISTS (SELECT 1 FROM touch WHERE touch.symbol_id = symbol.id)",
            (portal_file_id,),
        )
        con.execute(
            "DELETE FROM file WHERE id = ? "
            "AND NOT EXISTS (SELECT 1 FROM symbol WHERE symbol.file_id = file.id)",
            (portal_file_id,),
        )
    expanded_pairs = max(0, _count_native_touches(con) - before_pairs)
    if write_meta:
        _write_flattened_native_meta(
            con,
            meta_graph,
            digests,
            unresolved_portals,
            use_arch=use_arch,
            groovy_stages=groovy_stages,
            spool_only=spool_only,
        )
    con.commit()
    return expanded_pairs


def _flatten_portals_core(
    con: sqlite3.Connection,
    graph: NativeBuildGraph,
    groovy_stages: Mapping[str, Stage] | None = None,
    *,
    raw_graphs: Sequence[NativeBuildGraph] | None = None,
    write_meta: bool = True,
    spool_only: bool = False,
    batch_size: int = _STREAM_BATCH_SIZE,
) -> tuple[int, int, dict[str, str]]:
    arch_graphs = _build_arch_subgraphs(graph, raw_graphs)
    digests = _compute_graph_digests(arch_graphs)
    use_arch = len(arch_graphs) > 0
    before_pairs = _count_native_touches(con)
    unresolved_portals = 0
    portal_file_id, sym_rows, cs_arch_map, native_sym_id_by_file = _prepare_portal_expansion_state(
        con, groovy_stages
    )
    if portal_file_id is not None:
        targets = (
            [(arch, arch_graphs[arch], True) for arch in sorted(arch_graphs)]
            if use_arch
            else [(None, graph, False)]
        )
        for arch, sub_g, arch_mode in targets:
            unresolved_portals += _stream_expand_host_graph(
                con,
                sub_g,
                harch=arch,
                use_arch=arch_mode,
                cs_arch_map=cs_arch_map,
                sym_rows=sym_rows,
                native_sym_id_by_file=native_sym_id_by_file,
                batch_size=batch_size,
            )
    expanded = _finalize_portal_expansion(
        con,
        portal_file_id,
        before_pairs,
        graph,
        digests,
        unresolved_portals,
        write_meta=write_meta,
        use_arch=use_arch,
        groovy_stages=groovy_stages,
        spool_only=spool_only,
    )
    return expanded, unresolved_portals, digests


def _flatten_graph_paths_streaming(
    con: sqlite3.Connection,
    graph_paths: Sequence[str],
    *,
    groovy_stages: Mapping[str, Stage] | None = None,
    write_meta: bool = True,
    spool_only: bool = False,
    batch_size: int = _STREAM_BATCH_SIZE,
) -> tuple[int, int, dict[str, str], Optional[NativeBuildGraph]]:
    """Load and flatten `.json.gz` build graphs one host arch at a time to bound peak RSS."""
    if not graph_paths:
        return 0, 0, {}, None
    peeked = [_peek_json_gz_host_archs(p) for p in graph_paths]
    can_stream = all(a is not None and len(a) == 1 for a in peeked) and len(
        {next(iter(a)) for a in peeked if a}
    ) == len(graph_paths)
    if not can_stream:
        raw_graphs = [NativeBuildGraph.load_json_gz(p) for p in graph_paths]
        fused = _merge_graphs_with_facts(raw_graphs)
        expanded, unresolved, digests = _flatten_portals_core(
            con,
            fused,
            groovy_stages=groovy_stages,
            raw_graphs=raw_graphs,
            write_meta=write_meta,
            spool_only=spool_only,
            batch_size=batch_size,
        )
        meta_summary = NativeBuildGraph()
        _merge_meta_summary_into(meta_summary, fused)
        del raw_graphs, fused
        gc.collect()
        return expanded, unresolved, digests, meta_summary

    before_pairs = _count_native_touches(con)
    portal_file_id, sym_rows, cs_arch_map, native_sym_id_by_file = _prepare_portal_expansion_state(
        con, groovy_stages
    )
    meta_summary = NativeBuildGraph()
    digests: dict[str, str] = {}
    unresolved_portals = 0

    for arch, gpath in sorted(
        zip((next(iter(a)) for a in peeked if a), graph_paths), key=lambda x: x[0]
    ):
        raw_g = NativeBuildGraph.load_json_gz(gpath)
        sub_g = _extract_host_subgraph(raw_g, arch)
        del raw_g
        digests[arch] = _compute_single_graph_digest(sub_g)
        _merge_meta_summary_into(meta_summary, sub_g)
        if portal_file_id is not None:
            unresolved_portals += _stream_expand_host_graph(
                con,
                sub_g,
                harch=arch,
                use_arch=True,
                cs_arch_map=cs_arch_map,
                sym_rows=sym_rows,
                native_sym_id_by_file=native_sym_id_by_file,
                batch_size=batch_size,
            )
        del sub_g
        gc.collect()

    expanded = _finalize_portal_expansion(
        con,
        portal_file_id,
        before_pairs,
        meta_summary,
        digests,
        unresolved_portals,
        write_meta=write_meta,
        use_arch=bool(meta_summary.host_archs),
        groovy_stages=groovy_stages,
        spool_only=spool_only,
    )
    return expanded, unresolved_portals, digests, meta_summary


def flatten_native_portals_into_sqlite(
    con: sqlite3.Connection,
    graph: NativeBuildGraph,
    groovy_stages: Mapping[str, Stage] | None = None,
) -> int:
    expanded_pairs, _, _ = _flatten_portals_core(
        con, graph, groovy_stages=groovy_stages, write_meta=True
    )
    return expanded_pairs


def _is_published(path: str, *, is_spool: bool) -> bool:
    name = os.path.basename(path)
    if not os.path.isfile(path) or name.startswith(".tmp"):
        return False
    return (
        name.startswith(".cbtsnative.") and name.endswith(".spool")
        if is_spool
        else (name.endswith(".sqlite") and ".tmp." not in name)
    )


def _collect_published(
    paths: Sequence[str], *, is_spool: bool, exclude_real: Optional[str] = None
) -> list[str]:
    by_real: dict[str, str] = {}
    for p in sorted(paths):
        if _is_published(p, is_spool=is_spool) and (rp := os.path.realpath(p)) != exclude_real:
            by_real.setdefault(rp, rp)
    return sorted(by_real.values())


def _resolve_reducer_inputs(
    pattern: str, *, exclude_output: Optional[str] = None
) -> tuple[list[str], list[str]]:
    if not pattern or not pattern.strip():
        raise click.UsageError("Empty --glob pattern")
    exclude_real = os.path.realpath(exclude_output) if exclude_output else None

    if not glob.has_magic(pattern):
        cand = [pattern] if os.path.exists(pattern) else []
        if pattern.endswith(".sqlite") and not os.path.basename(pattern).startswith(".tmp"):
            return _collect_published(cand, is_spool=False, exclude_real=exclude_real), []
        if os.path.basename(pattern).startswith(".cbtsnative.") and pattern.endswith(".spool"):
            return [], _collect_published(cand, is_spool=True, exclude_real=exclude_real)
        raise click.UsageError(f"Unsupported exact --glob input path: {pattern!r}")
    if pattern.endswith(("/", os.sep)):
        raise click.UsageError(f"Ambiguous trailing-slash --glob pattern: {pattern!r}")

    dir_part, base_pat = os.path.split(pattern)
    sibling_spool = (
        os.path.join(dir_part, ".cbtsnative.*.spool") if dir_part else ".cbtsnative.*.spool"
    )
    sqlite_glob: Optional[str] = None
    spool_glob: Optional[str] = None

    if base_pat == "**":
        sqlite_glob, spool_glob = (
            os.path.join(pattern, ".cbtscov.*.sqlite"),
            os.path.join(pattern, ".cbtsnative.*.spool"),
        )
    elif base_pat in (".cbtscov.*.sqlite", "*.sqlite"):
        sqlite_glob, spool_glob = pattern, sibling_spool
    elif base_pat == ".cbtsnative.*.spool":
        spool_glob = pattern
    elif base_pat.endswith(".sqlite") and not base_pat.startswith(".cbts"):
        if _collect_published(
            glob.glob(sibling_spool, recursive=True), is_spool=True, exclude_real=exclude_real
        ):
            raise click.UsageError(
                f"Ambiguous mixed --glob basename filter alongside native spools: {pattern!r}"
            )
        sqlite_glob = pattern
    else:
        raise click.UsageError(f"Ambiguous mixed --glob basename filter: {pattern!r}")

    sqlites = (
        _collect_published(
            glob.glob(sqlite_glob, recursive=True), is_spool=False, exclude_real=exclude_real
        )
        if sqlite_glob
        else []
    )
    spools = (
        _collect_published(
            glob.glob(spool_glob, recursive=True), is_spool=True, exclude_real=exclude_real
        )
        if spool_glob
        else []
    )
    return sqlites, spools


def _upsert_id(
    con: sqlite3.Connection, ins_sql: str, sel_sql: str, params: tuple[object, ...]
) -> int:
    con.execute(ins_sql, params)
    return int(con.execute(sel_sql, params).fetchone()[0])


def _ingest_spool_files(
    con: sqlite3.Connection, spool_files: Sequence[str | Path]
) -> tuple[int, int, set[str]]:
    if not spool_files:
        return 0, 0, set()
    portal_file_id: Optional[int] = None
    ingested_touches = ingested_files = 0
    spool_stages: set[str] = set()
    taint_sql = "INSERT OR IGNORE INTO taint(process_id, case_stage_id, kind, reason) VALUES (?, ?, 'incomplete', ?)"

    for sp_raw in sorted(Path(p) for p in spool_files):
        try:
            lines = sp_raw.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        if len(lines) < 2:
            continue
        line0, line1 = lines[0], lines[1]
        tagged = line0.startswith("STAGE\t") and line1.startswith("TEST\t")
        stage = line0[len("STAGE\t") :].strip() if tagged else (line0.strip() or "stage")
        raw_test = line1[len("TEST\t") :].strip() if tagged else line1.strip()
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
        st_id = _upsert_id(
            con,
            "INSERT OR IGNORE INTO stage(name) VALUES (?)",
            "SELECT id FROM stage WHERE name = ?",
            (stage,),
        )
        puid = f"{stage}/cbts_native_spool/{sp_raw.name}"
        proc_id = _upsert_id(
            con,
            "INSERT OR IGNORE INTO process(uid, stage_id) VALUES (?, ?)",
            "SELECT id FROM process WHERE uid = ? AND stage_id = ?",
            (puid, st_id),
        )
        con.execute(
            "INSERT OR IGNORE INTO process_diagnostic(process_id, key, value) VALUES (?, 'cbts_native_final', '1')",
            (proc_id,),
        )
        if had_overflow:
            empty_cs_id = _upsert_id(
                con,
                "INSERT OR IGNORE INTO case_stage(test, stage_id) VALUES ('', ?)",
                "SELECT id FROM case_stage WHERE test = '' AND stage_id = ?",
                (st_id,),
            )
            con.execute(taint_sql, (proc_id, empty_cs_id, "native_cuda_hook_overflow"))
        if had_loss or portals:
            cs_id = _upsert_id(
                con,
                "INSERT OR IGNORE INTO case_stage(test, stage_id) VALUES (?, ?)",
                "SELECT id FROM case_stage WHERE test = ? AND stage_id = ?",
                (bare_test, st_id),
            )
            if had_loss:
                con.execute(taint_sql, (proc_id, cs_id, "native_cuda_graph_loss"))
            if portals:
                if portal_file_id is None:
                    portal_file_id = _upsert_id(
                        con,
                        "INSERT OR IGNORE INTO file(path) VALUES (?)",
                        "SELECT id FROM file WHERE path = ?",
                        (NATIVE_PORTAL_SENTINEL,),
                    )
                for pkey in sorted(portals):
                    sym_id = _upsert_id(
                        con,
                        "INSERT OR IGNORE INTO symbol(file_id, qualname) VALUES (?, ?)",
                        "SELECT id FROM symbol WHERE file_id = ? AND qualname = ?",
                        (portal_file_id, pkey),
                    )
                    con.execute(
                        "INSERT OR IGNORE INTO touch(case_stage_id, symbol_id) VALUES (?, ?)",
                        (cs_id, sym_id),
                    )
                    ingested_touches += 1
    con.commit()
    return ingested_touches, ingested_files, spool_stages


def ingest_native_spools(con: sqlite3.Connection, glob_pattern: str) -> int:
    _, spools = _resolve_reducer_inputs(glob_pattern)
    touches_added, _, _ = _ingest_spool_files(con, spools)
    return touches_added


def canon(path: str, repository_root: str | None = None) -> str:
    return canonicalize_path(path, repository_root)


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
        touch_stage_sql = (
            "SELECT DISTINCT stage.name FROM touch JOIN symbol ON symbol.id = touch.symbol_id "
            "JOIN file ON file.id = symbol.file_id JOIN case_stage ON case_stage.id = touch.case_stage_id "
            "JOIN stage ON stage.id = case_stage.stage_id WHERE stage.name != '' AND "
        )
        return _ContributorSummary(
            path=sqlite_path,
            meta=meta,
            is_aggregate=bool(
                {"tests", "files", "functions", "native_schema", "spool_only"} & set(meta)
            ),
            has_rows=con.execute("SELECT 1 FROM case_stage LIMIT 1").fetchone() is not None,
            all_stages={str(r[0]) for r in con.execute("SELECT name FROM stage WHERE name != ''")},
            native_stages={
                str(r[0])
                for r in con.execute(
                    touch_stage_sql + "symbol.qualname = ?", (NATIVE_TOUCH_QUALNAME,)
                )
            },
            raw_portal_stages={
                str(r[0])
                for r in con.execute(touch_stage_sql + "file.path = ?", (NATIVE_PORTAL_SENTINEL,))
            },
        )
    finally:
        con.close()


def _load_json_obj(raw: Optional[str], expected_type: type) -> Any:
    if not raw:
        return None
    try:
        val = json.loads(raw)
    except ValueError:
        return None
    return val if isinstance(val, expected_type) else None


def _parse_json_set(raw: Optional[str]) -> Optional[set[str]]:
    val = _load_json_obj(raw, list) if raw != "[]" else []
    return set(val) if isinstance(val, list) and all(isinstance(x, str) for x in val) else None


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
) -> Optional[dict[str, str]]:
    """Verify and fuse `file-v1` metadata across aggregate/leaf/spool/graph inputs (#43)."""
    if not contributors:
        return None
    cli_archs = set(cli_graph.host_archs) if cli_graph is not None else set()
    commits: set[str] = set()
    if env_commit_sha:
        if not _COMMIT_SHA_RE.fullmatch(env_commit_sha):
            return None
        commits.add(env_commit_sha.lower())

    fused_summary = NativeBuildGraph()
    if cli_graph is not None:
        _merge_meta_summary_into(fused_summary, cli_graph)
    fused_digests = dict(cli_digests)
    prior_verified_stages: set[str] = set()
    raw_or_leaf_stages = set(spool_stages)
    dlsym_flags: list[bool] = []
    has_any_rows = False

    def _archs_ok(st_set: set[str], allowed: set[str], *, allow_unknown: bool = False) -> bool:
        for st in st_set:
            a = infer_stage_host_arch(st, groovy_stages)
            if (not a and not allow_unknown) or (a and a not in allowed):
                return False
        return True

    for info in contributors:
        if info.meta.get("spool_only") == "1":
            return None
        if not info.has_rows and not info.is_aggregate:
            continue
        has_any_rows = has_any_rows or info.has_rows

        if info.is_aggregate:
            if not info.has_rows and info.meta.get("native_schema") != "file-v1":
                continue
            c_sha = info.meta.get("commit", "").strip()
            in_archs = _parse_json_set(info.meta.get("native_host_archs_json"))
            in_digests = _load_json_obj(info.meta.get("native_graph_digests_json"), dict)
            if (
                info.meta.get("native_schema") != "file-v1"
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

            in_verified = _parse_json_set(info.meta.get("native_verified_stages_json"))
            if in_verified is None:
                in_verified = set(info.native_stages)
            allowed_with_cli = in_archs | cli_archs
            if not (
                _archs_ok(info.native_stages | in_verified, in_archs)
                and _archs_ok(info.raw_portal_stages, allowed_with_cli)
                and _archs_ok(info.all_stages, allowed_with_cli, allow_unknown=True)
            ):
                return None

            prior_verified_stages.update(in_verified)
            raw_or_leaf_stages.update(info.raw_portal_stages)
            if (
                any(not st.startswith("CPU-") for st in info.all_stages)
                or "native_cuda_dlsym_hook" in info.meta
            ):
                dlsym_flags.append(info.meta.get("native_cuda_dlsym_hook") == "1")

            in_known = _parse_json_set(info.meta.get("native_known_files_json"))
            in_dlopen = _parse_json_set(info.meta.get("native_dlopen_files_json"))
            in_weak = _parse_json_set(info.meta.get("native_weak_hooks_json"))
            if in_known is None or in_dlopen is None or in_weak is None:
                return None
            contrib_g = NativeBuildGraph(
                known_files=in_known,
                host_archs=in_archs,
                dlopen_initializer_files=in_dlopen,
                weak_hook_symbols=in_weak,
            )
            if raw_mv2 := info.meta.get("native_mv2_files_json"):
                parsed_mv2 = _load_json_obj(raw_mv2, dict)
                if parsed_mv2 is None or any(
                    not isinstance(v, list) or not all(isinstance(x, str) for x in v)
                    for v in parsed_mv2.values()
                ):
                    return None
                contrib_g.mv2_family_files = {str(k): set(v) for k, v in parsed_mv2.items()}

            if raw_cones := info.meta.get("native_target_cones_json"):
                if (parsed_cones := _load_json_obj(raw_cones, dict)) is None:
                    return None
                for fpath, pair in parsed_cones.items():
                    if not (
                        isinstance(pair, list)
                        and len(pair) == 2
                        and isinstance(pair[0], list)
                        and isinstance(pair[1], list)
                    ):
                        return None
                    contrib_g.file_target_cones[str(fpath)] = (
                        tuple(str(x) for x in pair[0]),
                        tuple(str(x) for x in pair[1]),
                    )

            if raw_tf := info.meta.get("native_toolchain_facts_json"):
                if (parsed_tf := _load_json_obj(raw_tf, dict)) is None:
                    return None
                _attach_toolchain_facts(contrib_g, ToolchainFacts.from_dict(parsed_tf))
            _merge_meta_summary_into(fused_summary, contrib_g)
        else:
            if not env_commit_sha or not cli_archs or not _archs_ok(info.all_stages, cli_archs):
                return None
            raw_or_leaf_stages.update(info.all_stages)

    if spool_files_count > 0 and (
        not env_commit_sha or not cli_archs or not _archs_ok(spool_stages, cli_archs)
    ):
        return None
    if not has_any_rows or len(commits) != 1 or not fused_summary.host_archs:
        return None

    current_verified, cli_dlsym = _compute_native_stage_readiness(
        con,
        allowed_host_archs=set(fused_summary.host_archs),
        require_host_arch_match=True,
        groovy_stages=groovy_stages,
        spool_only=False,
    )
    eligible_new = {
        st
        for st in current_verified
        if st in raw_or_leaf_stages and infer_stage_host_arch(st, groovy_stages) in cli_archs
    }
    if cli_dlsym is not None:
        dlsym_flags.append(cli_dlsym == "1")

    total_unresolved = cli_unresolved_portals + sum(
        int(info.meta.get("unresolved_portals", "0"))
        for info in contributors
        if info.is_aggregate and info.meta.get("unresolved_portals", "").isdigit()
    )
    out = _format_native_meta_dict(
        fused_summary,
        fused_digests,
        current_verified & (prior_verified_stages | eligible_new),
        total_unresolved,
    )
    out.update(
        {
            "commit": next(iter(commits)),
            "native_schema": "file-v1",
            "native_cuda_dlsym_hook": "1" if (dlsym_flags and all(dlsym_flags)) else "0",
        }
    )
    return out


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
    repository_root = (
        os.path.dirname(source_root)
        if os.path.basename(source_root) == "tensorrt_llm"
        else source_root
    )
    top_levels = {pattern.split("/", 1)[0] for pattern in patterns}
    prune_top_level = bool(patterns) and not any(c in top for top in top_levels for c in "*?[")
    for dirpath, dirs, names in os.walk(source_root):
        if dirpath == repository_root and prune_top_level:
            dirs[:] = [name for name in dirs if name in top_levels]
        for nm in names:
            if not nm.endswith(".py"):
                continue
            full = os.path.join(dirpath, nm)
            rel = canon(os.path.abspath(full), repository_root)
            if patterns and not any(fnmatchcase(rel, pattern) for pattern in patterns):
                continue
            try:
                with open(full, encoding="utf-8") as src_fh:
                    tree = ast.parse(src_fh.read())
            except (OSError, SyntaxError):
                continue
            _collect_defs(tree, "", rel, funcs)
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
    parts = [
        f"<!doctype html><meta charset='utf-8'><title>CBTS coverage</title>{_CSS if with_css else ''}",
        "<h1>CBTS function-level coverage (PY_START)</h1>",
        f"<p>{n_tests} tests · {n_files} product files touched · {n_data_files} data files merged.</p>",
    ]
    if n_native_files > 0:
        parts.append(f"<p class='t'>{n_native_files} native files touched.</p>")
    if rate_line:
        parts.append(f"<p><b>{escape(rate_line)}</b></p>")
    return parts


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
    py_filter = (NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME)
    files = [
        r[0]
        for r in con.execute(
            "SELECT DISTINCT file FROM touch_rows WHERE test != '' AND file != ? AND qualname != ? ORDER BY file",
            py_filter,
        )
    ]
    for file in files:
        funcs: dict[str, list[str]] = defaultdict(list)
        for qual, test in con.execute(
            "SELECT DISTINCT qualname, test FROM touch_rows "
            "WHERE file = ? AND test != '' AND qualname != ? ORDER BY qualname, test",
            (file, NATIVE_TOUCH_QUALNAME),
        ):
            funcs[qual].append(test)
        h = [
            f"<!doctype html><meta charset='utf-8'><title>{escape(file)}</title>{_CSS}",
            f"<p><a href='../index.html'>&larr; index</a></p><h1 class='mono'>{escape(file)}</h1>",
            f"<p class='t'>{len(funcs)} functions touched</p>",
        ]
        for qual in sorted(funcs):
            tests = funcs[qual]
            h.append(
                f"<details><summary class='mono'>{escape(qual)} "
                f"<span class='t'>&larr; {len(tests)} tests</span></summary>"
            )
            h.extend(f"<div class='mono t'>{escape(t)}</div>" for t in tests)
            h.append("</details>")
        Path(files_dir, _page_name(file)).write_text("\n".join(h), encoding="utf-8")

    counts = {
        f: (nf, nt)
        for f, nf, nt in con.execute(
            "SELECT file, COUNT(DISTINCT qualname), COUNT(DISTINCT test) FROM touch_rows "
            "WHERE test != '' AND file != ? AND qualname != ? GROUP BY file",
            py_filter,
        )
    }
    by_dir: dict[str, list[str]] = defaultdict(list)
    for f in files:
        by_dir[os.path.dirname(f)].append(f)
    h = _summary_header_lines(
        rate_line, n_tests, len(files), n_data_files, n_native_files, with_css=True
    )
    for d in sorted(by_dir):
        flist = by_dir[d]
        h.append(
            f"<details><summary class='mono'>{escape(d or '.')} <span class='t'>({len(flist)} files)</span></summary>"
            "<table><tr><th class='l'>file</th><th>funcs</th><th>tests</th></tr>"
        )
        for f in flist:
            nf, nt = counts.get(f, (0, 0))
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
    rows = con.execute(
        "SELECT DISTINCT test, file, qualname FROM touch_rows WHERE test != '' ORDER BY test, file, qualname"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("{")
        for idx, (test, grp) in enumerate(itertools.groupby(rows, key=lambda r: r[0])):
            items = sorted(f"{fl}::{ql}" for _, fl, ql in grp)
            f.write(("," if idx else "") + f"{json.dumps(test)}:{json.dumps(items)}")
        f.write("}")


@click.command("pystart-report", context_settings={"help_option_names": ["-h", "--help"]})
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
def main(
    glob_pattern: str,
    out_sqlite: str | None,
    out_dir: str | None,
    full_html: bool,
    out_json: str | None,
    source_root: str | None,
    native_build_graph_paths: tuple[str, ...],
) -> None:
    """Merge compact CBTS coverage databases into a compact touch DB and reports."""
    if full_html and not out_dir:
        raise click.UsageError("--full-html requires --out-dir")

    sqlite_files, spool_files = _resolve_reducer_inputs(glob_pattern, exclude_output=out_sqlite)
    contributors = [_inspect_contributor(p) for p in sqlite_files]
    groovy_stages = (
        parse_stages_from_groovy(gf, include_post_merge=True)
        if source_root and (gf := Path(source_root) / "jenkins" / "L0_Test.groovy").is_file()
        else None
    )

    commit_sha = (os.environ.get("gitlabCommit") or os.environ.get("GIT_COMMIT") or "").strip()
    if source_root and not _COMMIT_SHA_RE.fullmatch(commit_sha):
        proc = subprocess.run(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and _COMMIT_SHA_RE.fullmatch(proc.stdout.strip()):
            commit_sha = proc.stdout.strip()
    env_commit = commit_sha.lower() if _COMMIT_SHA_RE.fullmatch(commit_sha) else ""

    keep = out_sqlite is not None
    if keep:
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
        _, n_spool_files, spool_stages = _ingest_spool_files(con, spool_files)
        n_sqlite_files = len(sqlite_files)
        n_data_files = n_sqlite_files + n_spool_files
        spool_only = n_sqlite_files == 0 and n_spool_files > 0

        any_aggregate = any(c.is_aggregate for c in contributors)
        any_input_file_v1 = any(c.meta.get("native_schema") == "file-v1" for c in contributors)

        cli_meta_graph: Optional[NativeBuildGraph] = None
        cli_digests: dict[str, str] = {}
        unresolved_portals = n_native_pairs = 0
        extra_native_meta: dict[str, str] = {}

        fuse_mode = any_aggregate and (any_input_file_v1 or bool(native_build_graph_paths))
        if native_build_graph_paths:
            n_native_pairs, unresolved_portals, cli_digests, cli_meta_graph = (
                _flatten_graph_paths_streaming(
                    con,
                    native_build_graph_paths,
                    groovy_stages=groovy_stages,
                    write_meta=not fuse_mode,
                    spool_only=spool_only,
                )
            )
        if (
            fuse_mode
            and (
                fused_meta := _fuse_verified_aggregate_native_meta(
                    con,
                    contributors,
                    cli_graph=cli_meta_graph,
                    cli_digests=cli_digests,
                    cli_unresolved_portals=unresolved_portals,
                    spool_files_count=n_spool_files,
                    spool_stages=spool_stages,
                    env_commit_sha=env_commit,
                    groovy_stages=groovy_stages,
                )
            )
            is not None
        ):
            extra_native_meta.update(fused_meta)

        py_filter = (NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME)
        n_tests = con.execute(
            "SELECT COUNT(DISTINCT test) FROM touch_rows WHERE test != ''"
        ).fetchone()[0]
        n_files = con.execute(
            "SELECT COUNT(DISTINCT file) FROM touch_rows WHERE test != '' AND file != ? AND qualname != ?",
            py_filter,
        ).fetchone()[0]
        n_funcs = con.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT file, qualname FROM touch_rows "
            "WHERE test != '' AND file != ? AND qualname != ?)",
            py_filter,
        ).fetchone()[0]
        n_native_files = con.execute(
            "SELECT COUNT(DISTINCT file) FROM touch_rows WHERE test != '' AND file != ? AND qualname = ?",
            py_filter,
        ).fetchone()[0]

        if cli_meta_graph is not None:
            print(
                f"CBTS native file-v1: fused {len(native_build_graph_paths)} graph(s) "
                f"(archs={sorted(cli_meta_graph.host_archs)}) -> flattened {n_native_pairs} "
                f"(case_stage, file) pairs across {n_native_files}/{len(cli_meta_graph.known_files)} "
                f"native files ({unresolved_portals} unresolved portal(s))"
            )
        elif extra_native_meta.get("native_schema") == "file-v1":
            archs_out = json.loads(extra_native_meta.get("native_host_archs_json", "[]"))
            print(
                f"CBTS native file-v1: merged aggregate metadata (archs={archs_out}) -> "
                f"{n_native_files} native files touched"
            )

        print(
            f"CBTS PY_START: merged {n_data_files} data files -> "
            f"{n_tests} tests, {n_files} product files, {n_funcs} functions touched"
        )
        n_meta = con.execute("SELECT COUNT(*) FROM test_case_meta WHERE test != ''").fetchone()[0]
        n_unsafe = con.execute(
            "SELECT COUNT(*) FROM test_case_meta WHERE test != '' AND "
            "(outcome IS NULL OR outcome != 'passed' OR tainted != 0)"
        ).fetchone()[0]
        print(
            f"CBTS completeness: {n_meta} (test, stage) rows, {n_unsafe} not safe to skip (non-passed or tainted)"
        )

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
            touched_funcs = {
                (r[0], r[1])
                for r in con.execute(
                    "SELECT DISTINCT file, qualname FROM touch_rows WHERE test != '' AND file != ? AND qualname != ?",
                    py_filter,
                )
            }
            touched_files = {f for f, _ in touched_funcs} & coverable_files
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
        if keep and out_sqlite is not None:
            os.replace(work_db_path, out_sqlite)
            print(f"wrote {out_sqlite}")
    finally:
        if con is not None:
            con.close()
        if os.path.exists(work_db_path):
            try:
                os.unlink(work_db_path)
            except OSError:
                pass


if __name__ == "__main__":
    main()
