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
import glob
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tempfile
from collections import defaultdict
from fnmatch import fnmatchcase
from html import escape
from pathlib import Path
from typing import Optional

import click

from cbts.blocks import Stage, parse_stages_from_groovy
from cbts.coverage.collection.compact_db import (
    SCHEMA_VERSION,
    _bare_test_id,
    canonicalize_path,
    merge_databases,
)
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL, NATIVE_TOUCH_QUALNAME
from cbts.coverage.collection.pystart import read_source_config

_ARM_STAGE_MARKERS: tuple[str, ...] = ("GH200", "GB200", "GB300", "SBSA", "-arm-", "aarch64")


def infer_stage_host_arch(stage_name: str, groovy_stages: dict[str, Stage] | None = None) -> str:
    """Return `'aarch64'` or `'x86_64'` for a stage using Groovy config or stage name."""
    if groovy_stages and stage_name in groovy_stages:
        return "aarch64" if groovy_stages[stage_name].cpu_arch == "sbsa" else "x86_64"
    if any(m in stage_name for m in _ARM_STAGE_MARKERS):
        return "aarch64"
    return "x86_64"


def flatten_native_portals_into_sqlite(
    con: sqlite3.Connection,
    graph: NativeBuildGraph,
    groovy_stages: dict[str, Stage] | None = None,
) -> int:
    """Expand `<native_portal>` staging hits via `graph` into `(file, '<native>')` rows."""
    portal_file_row = con.execute(
        "SELECT id FROM file WHERE path = ?", (NATIVE_PORTAL_SENTINEL,)
    ).fetchone()

    expanded_pairs = 0
    if portal_file_row is not None:
        portal_file_id = int(portal_file_row[0])
        sym_rows = con.execute(
            "SELECT id, qualname FROM symbol WHERE file_id = ?", (portal_file_id,)
        ).fetchall()
        cs_arch_map = {
            int(cs_id): infer_stage_host_arch(str(sname), groovy_stages)
            for cs_id, sname in con.execute(
                "SELECT case_stage.id, stage.name "
                "FROM case_stage JOIN stage ON stage.id = case_stage.stage_id"
            )
        }
        resolved_cache: dict[tuple[str, Optional[str]], set[str]] = {}

        def _resolve_for(pkey: str, harch: Optional[str]) -> set[str]:
            ck = (pkey, harch)
            res = resolved_cache.get(ck)
            if res is None:
                res = graph.files_for_portal(pkey, host_arch=harch)
                resolved_cache[ck] = res
            return res

        cs_files_pairs: list[tuple[int, set[str]]] = []
        needed_files: set[str] = set()
        use_arch = len(graph.host_archs) > 0
        for sym_id, portal_key in sym_rows:
            pkey = str(portal_key)
            cs_ids = [
                int(r[0])
                for r in con.execute(
                    "SELECT case_stage_id FROM touch WHERE symbol_id = ?", (int(sym_id),)
                )
            ]
            for cs_id in cs_ids:
                harch = cs_arch_map.get(cs_id) if use_arch else None
                fpaths = _resolve_for(pkey, harch)
                if fpaths:
                    cs_files_pairs.append((cs_id, fpaths))
                    needed_files.update(fpaths)

        if needed_files:
            sorted_needed = sorted(needed_files)
            con.executemany(
                "INSERT OR IGNORE INTO file(path) VALUES (?)",
                [(p,) for p in sorted_needed],
            )
            file_id_map = {
                str(row[0]): int(row[1])
                for row in con.execute("SELECT path, id FROM file")
                if row[0] in needed_files
            }
            con.executemany(
                "INSERT OR IGNORE INTO symbol(file_id, qualname) VALUES (?, ?)",
                [(fid, NATIVE_TOUCH_QUALNAME) for fid in file_id_map.values()],
            )
            native_sym_id_by_file: dict[str, int] = {
                str(fpath): int(sym_id)
                for fpath, sym_id in con.execute(
                    "SELECT f.path, s.id FROM symbol s JOIN file f ON s.file_id = f.id "
                    "WHERE s.qualname = ?",
                    (NATIVE_TOUCH_QUALNAME,),
                )
                if fpath in needed_files
            }

            unique_touches: set[tuple[int, int]] = set()
            for cs_id, fpaths in cs_files_pairs:
                for fp in fpaths:
                    nsid = native_sym_id_by_file.get(fp)
                    if nsid is not None:
                        unique_touches.add((cs_id, nsid))
            if unique_touches:
                con.executemany(
                    "INSERT OR IGNORE INTO touch(case_stage_id, symbol_id) VALUES (?, ?)",
                    sorted(unique_touches),
                )
                expanded_pairs = len(unique_touches)

        # Remove `<native_portal>` staging rows in child-to-parent foreign-key order.
        con.execute(
            "DELETE FROM touch WHERE symbol_id IN (SELECT id FROM symbol WHERE file_id = ?)",
            (portal_file_id,),
        )
        con.execute("DELETE FROM symbol WHERE file_id = ?", (portal_file_id,))
        con.execute("DELETE FROM file WHERE id = ?", (portal_file_id,))

    cones_payload = {
        k: [list(v[0]), list(v[1])] for k, v in sorted(graph.file_target_cones.items())
    }
    mv2_payload = {k: sorted(v) for k, v in sorted(graph.mv2_family_files.items()) if v}
    con.executemany(
        "INSERT OR REPLACE INTO meta VALUES (?, ?)",
        [
            ("native_schema", "file-v1"),
            ("native_host_archs_json", json.dumps(sorted(graph.host_archs))),
            ("native_known_files_json", json.dumps(sorted(graph.known_files))),
            ("native_target_cones_json", json.dumps(cones_payload, separators=(",", ":"))),
            ("native_dlopen_files_json", json.dumps(sorted(graph.dlopen_initializer_files))),
            ("native_mv2_files_json", json.dumps(mv2_payload, separators=(",", ":"))),
            ("native_weak_hooks_json", json.dumps(sorted(graph.weak_hook_symbols))),
        ],
    )
    con.commit()
    return expanded_pairs


def ingest_native_spools(con: sqlite3.Connection, glob_pattern: str) -> int:
    """Ingest `.cbtsnative.*.spool` files emitted by pure-C++ child processes."""
    matched_dbs = [p for p in glob.glob(glob_pattern, recursive=True) if p.endswith(".sqlite")]
    search_dirs: set[Path] = set()
    base_dir = os.path.dirname(glob_pattern.split("*")[0].rstrip("/") or ".") or "."
    if os.path.isdir(base_dir):
        search_dirs.add(Path(base_dir))
    for db_p in matched_dbs:
        search_dirs.add(Path(db_p).parent)

    spool_files: set[Path] = set()
    recursive = "**" in glob_pattern
    for sdir in search_dirs:
        it = sdir.rglob(".cbtsnative.*.spool") if recursive else sdir.glob(".cbtsnative.*.spool")
        spool_files.update(p for p in it if p.is_file())
    if not spool_files:
        return 0

    con.execute("INSERT OR IGNORE INTO file(path) VALUES (?)", (NATIVE_PORTAL_SENTINEL,))
    pf_row = con.execute("SELECT id FROM file WHERE path = ?", (NATIVE_PORTAL_SENTINEL,)).fetchone()
    if pf_row is None:
        return 0
    portal_file_id = int(pf_row[0])

    ingested = 0
    for sp in sorted(spool_files):
        try:
            lines = sp.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        if len(lines) < 3:
            continue
        stage = lines[0].strip() or "stage"
        raw_test = lines[1].strip()
        bare_test = _bare_test_id(raw_test, stage)
        raw_lines = [ln.strip() for ln in lines[2:] if ln.strip()]
        had_overflow = "__CBTS_OVERFLOW__" in raw_lines
        portals = {ln for ln in raw_lines if ln != "__CBTS_OVERFLOW__"}
        if not bare_test or (not portals and not had_overflow):
            continue
        con.execute("INSERT OR IGNORE INTO stage(name) VALUES (?)", (stage,))
        st_id = int(con.execute("SELECT id FROM stage WHERE name = ?", (stage,)).fetchone()[0])
        con.execute(
            "INSERT OR IGNORE INTO case_stage(test, stage_id) VALUES (?, ?)", (bare_test, st_id)
        )
        cs_id = int(
            con.execute(
                "SELECT id FROM case_stage WHERE test = ? AND stage_id = ?", (bare_test, st_id)
            ).fetchone()[0]
        )
        if had_overflow:
            puid = f"{stage}/cbts_native_spool"
            con.execute("INSERT OR IGNORE INTO process(uid, stage_id) VALUES (?, ?)", (puid, st_id))
            proc_id = int(
                con.execute(
                    "SELECT id FROM process WHERE uid = ? AND stage_id = ?", (puid, st_id)
                ).fetchone()[0]
            )
            con.execute(
                "INSERT OR IGNORE INTO taint(process_id, case_stage_id, kind, reason) VALUES (?, ?, ?, ?)",
                (proc_id, cs_id, "incomplete", "native_cuda_hook_overflow"),
            )
        for pkey in sorted(portals):
            con.execute(
                "INSERT OR IGNORE INTO symbol(file_id, qualname) VALUES (?, ?)",
                (portal_file_id, pkey),
            )
            sym_id = int(
                con.execute(
                    "SELECT id FROM symbol WHERE file_id = ? AND qualname = ?",
                    (portal_file_id, pkey),
                ).fetchone()[0]
            )
            con.execute(
                "INSERT OR IGNORE INTO touch(case_stage_id, symbol_id) VALUES (?, ?)",
                (cs_id, sym_id),
            )
            ingested += 1
    con.commit()
    return ingested


def canon(path: str, repository_root: str | None = None) -> str:
    """Collapse an absolute install/src path to the repository-relative form."""
    return canonicalize_path(path, repository_root)


def merge_to_sqlite(pattern: str, out_path: str) -> tuple[sqlite3.Connection, int]:
    """Union every matching compact DB. Returns ``(connection, input_count)``."""
    # A broad caller glob may observe an atomic writer's in-progress `.sqlite.tmp` file.
    # Only published SQLite paths are valid reducer inputs.
    files = sorted(path for path in glob.glob(pattern) if path.endswith(".sqlite"))
    return merge_databases(files, out_path), len(files)


def _collect_defs(node: ast.AST, prefix: str, rel: str, funcs: set[tuple[str, str]]) -> None:
    """Record functions/methods reachable through class, closure and control flow (matches PY_START co_qualname)."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.add((rel, prefix + child.name))
            _collect_defs(child, f"{prefix}{child.name}.<locals>.", rel, funcs)
        elif isinstance(child, ast.ClassDef):
            _collect_defs(child, f"{prefix}{child.name}.", rel, funcs)
        else:
            _collect_defs(child, prefix, rel, funcs)


def enumerate_defs(source_root: str) -> tuple[set[str], set[tuple[str, str]]]:
    """Return (coverable_files, funcs) for the coverage-rate denominator, matching what the tracker records."""
    funcs: set[tuple[str, str]] = set()
    patterns = read_source_config().get("run", "include", fallback="").split()
    source_root = os.path.realpath(source_root)
    repository_root = source_root
    if os.path.basename(repository_root) == "tensorrt_llm":
        repository_root = os.path.dirname(repository_root)
    top_levels = {pattern.split("/", 1)[0] for pattern in patterns}
    # A wildcard before the first slash can match files in any subtree.
    prune_top_level = bool(patterns) and not any(
        char in top for top in top_levels for char in "*?["
    )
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
                tree = ast.parse(open(full, encoding="utf-8").read())
            except (OSError, SyntaxError):
                continue
            _collect_defs(tree, "", rel, funcs)
    return {f for f, _q in funcs}, funcs


_CSS = (
    "<style>body{font-family:-apple-system,Segoe UI,sans-serif;margin:24px;font-size:13px}"
    "h1{font-size:20px}a{color:#1a5fb4;text-decoration:none}a:hover{text-decoration:underline}"
    "table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ddd;padding:3px 8px;text-align:right}"
    "td.l,th.l{text-align:left}th{background:#eee}.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px}"
    ".t{color:#557;font-size:11px}summary{cursor:pointer;font-weight:600}"
    "details{margin:5px 0;border:1px solid #ddd;border-radius:6px;padding:4px 10px}</style>"
)


def _page_name(file: str) -> str:
    # Readable slug plus a path digest so distinct files (a-b.py vs a_b.py) never share a page.
    slug = re.sub(r"[^A-Za-z0-9]", "_", file)
    return f"{slug}-{hashlib.sha1(file.encode('utf-8')).hexdigest()[:10]}.html"


def write_html_tree(
    out_dir: str,
    con: sqlite3.Connection,
    rate_line: str,
    n_tests: int,
    n_data_files: int,
) -> None:
    """Split HTML report, queried per file from the merged DB (bounded memory per page)."""
    files_dir = os.path.join(out_dir, "files")
    os.makedirs(files_dir, exist_ok=True)
    files = [
        r[0]
        for r in con.execute("SELECT DISTINCT file FROM touch_rows WHERE test != '' ORDER BY file")
    ]

    for file in files:
        # one file's (qualname -> tests) held at a time
        funcs = defaultdict(list)
        for qual, test in con.execute(
            "SELECT DISTINCT qualname, test FROM touch_rows WHERE file = ? AND test != '' "
            "ORDER BY qualname, test",
            (file,),
        ):
            funcs[qual].append(test)
        h = [f"<!doctype html><meta charset='utf-8'><title>{escape(file)}</title>{_CSS}"]
        h.append(
            f"<p><a href='../index.html'>&larr; index</a></p><h1 class='mono'>{escape(file)}</h1>"
        )
        h.append(f"<p class='t'>{len(funcs)} functions touched</p>")
        for qual in sorted(funcs):
            tests = funcs[qual]
            h.append(
                f"<details><summary class='mono'>{escape(qual)} "
                f"<span class='t'>&larr; {len(tests)} tests</span></summary>"
            )
            for t in tests:
                h.append(f"<div class='mono t'>{escape(t)}</div>")
            h.append("</details>")
        with open(os.path.join(files_dir, _page_name(file)), "w") as fh:
            fh.write("\n".join(h))

    # index: files grouped by directory, with per-file counts (SQL aggregate)
    counts = {
        f: (nf, nt)
        for f, nf, nt in con.execute(
            "SELECT file, COUNT(DISTINCT qualname), COUNT(DISTINCT test) "
            "FROM touch_rows WHERE test != '' GROUP BY file"
        )
    }
    by_dir = defaultdict(list)
    for f in files:
        by_dir[os.path.dirname(f)].append(f)
    h = [f"<!doctype html><meta charset='utf-8'><title>CBTS coverage</title>{_CSS}"]
    h.append("<h1>CBTS function-level coverage (PY_START)</h1>")
    h.append(
        f"<p>{n_tests} tests · {len(files)} product files touched · {n_data_files} data files merged.</p>"
    )
    if rate_line:
        h.append(f"<p><b>{escape(rate_line)}</b></p>")
    for d in sorted(by_dir):
        flist = by_dir[d]
        h.append(
            f"<details><summary class='mono'>{escape(d or '.')} <span class='t'>({len(flist)} files)</span></summary>"
        )
        h.append("<table><tr><th class='l'>file</th><th>funcs</th><th>tests</th></tr>")
        for f in flist:
            nf, nt = counts.get(f, (0, 0))
            h.append(
                f"<tr><td class='l mono'><a href='files/{_page_name(f)}'>{escape(os.path.basename(f))}</a></td>"
                f"<td>{nf}</td><td>{nt}</td></tr>"
            )
        h.append("</table></details>")
    with open(os.path.join(out_dir, "index.html"), "w") as fh:
        fh.write("\n".join(h))


def write_json(con: sqlite3.Connection, out_path: str) -> None:
    """Stream the per-test touch map to JSON without holding it all in memory."""
    with open(out_path, "w") as f:
        f.write("{")
        first = True
        cur_test = None
        touched = []
        rows = con.execute(
            "SELECT DISTINCT test, file, qualname FROM touch_rows WHERE test != '' "
            "ORDER BY test, file, qualname"
        )
        for test, file, qual in rows:
            if test != cur_test:
                if cur_test is not None:
                    f.write(
                        ("," if not first else "")
                        + json.dumps(cur_test)
                        + ":"
                        + json.dumps(sorted(touched))
                    )
                    first = False
                cur_test = test
                touched = []
            touched.append(f"{file}::{qual}")
        if cur_test is not None:
            f.write(
                ("," if not first else "")
                + json.dumps(cur_test)
                + ":"
                + json.dumps(sorted(touched))
            )
        f.write("}")


def write_summary_html(
    out_dir: str, rate_line: str, n_tests: int, n_files: int, n_data_files: int
) -> None:
    """Keep the summary member consumed by coverage publishing and history readers."""
    os.makedirs(out_dir, exist_ok=True)
    parts = [
        "<!doctype html><meta charset='utf-8'><title>CBTS coverage</title>",
        "<h1>CBTS function-level coverage (PY_START)</h1>",
        f"<p>{n_tests} tests · {n_files} product files touched · {n_data_files} data files merged.</p>",
    ]
    if rate_line:
        parts.append(f"<p><b>{escape(rate_line)}</b></p>")
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as output:
        output.write("\n".join(parts))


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
    help="one or more native_build_graph*.json.gz files (e.g. x86_64 + aarch64) to fuse and flatten",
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
    # Merge into a SQLite DB (bounded memory): --out-sqlite directly, else a unique per-invocation temp file.
    keep = out_sqlite is not None
    if keep:
        db_path = out_sqlite
    else:
        fd, db_path = tempfile.mkstemp(prefix="cbts_merge_", suffix=".sqlite")
        os.close(fd)
    con, n_data_files = merge_to_sqlite(glob_pattern, db_path)
    ingest_native_spools(con, glob_pattern)
    if native_build_graph_paths:
        graphs = [NativeBuildGraph.load_json_gz(p) for p in native_build_graph_paths]
        graph = NativeBuildGraph.merge(graphs)
        groovy_stages = None
        if source_root:
            groovy_file = Path(source_root) / "jenkins" / "L0_Test.groovy"
            if groovy_file.is_file():
                groovy_stages = parse_stages_from_groovy(groovy_file, include_post_merge=True)
        n_native = flatten_native_portals_into_sqlite(con, graph, groovy_stages=groovy_stages)
        print(
            f"CBTS native file-v1: fused {len(graphs)} graph(s) (archs={sorted(graph.host_archs)}) -> "
            f"flattened {n_native} (case_stage, file) pairs across {len(graph.known_files)} native files"
        )

    n_tests = con.execute(
        "SELECT COUNT(DISTINCT test) FROM touch_rows WHERE test != ''"
    ).fetchone()[0]
    n_files = con.execute(
        "SELECT COUNT(DISTINCT file) FROM touch_rows WHERE test != ''"
    ).fetchone()[0]
    n_funcs = con.execute(
        "SELECT COUNT(*) FROM (SELECT DISTINCT file, qualname FROM touch_rows WHERE test != '')"
    ).fetchone()[0]
    print(
        f"CBTS PY_START: merged {n_data_files} data files -> "
        f"{n_tests} tests, {n_files} product files, {n_funcs} functions touched"
    )

    # Completeness: a (test, stage) is safe to skip only if it passed and is untainted.
    n_meta = con.execute("SELECT COUNT(*) FROM test_case_meta WHERE test != ''").fetchone()[0]
    n_unsafe = con.execute(
        "SELECT COUNT(*) FROM test_case_meta WHERE test != '' AND "
        "(outcome IS NULL OR outcome != 'passed' OR tainted != 0)"
    ).fetchone()[0]
    print(
        f"CBTS completeness: {n_meta} (test, stage) rows, "
        f"{n_unsafe} not safe to skip (non-passed or tainted)"
    )

    meta = {
        "schema_version": SCHEMA_VERSION,
        "tests": str(n_tests),
        "files": str(n_files),
        "functions": str(n_funcs),
    }
    commit_sha = (os.environ.get("gitlabCommit") or os.environ.get("GIT_COMMIT") or "").strip()
    if source_root and not re.fullmatch(r"[0-9a-fA-F]{40}", commit_sha):
        proc = subprocess.run(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and re.fullmatch(r"[0-9a-fA-F]{40}", proc.stdout.strip()):
            commit_sha = proc.stdout.strip()
    if re.fullmatch(r"[0-9a-fA-F]{40}", commit_sha):
        meta["commit"] = commit_sha
    rate_line = ""
    if source_root:
        coverable_files, all_funcs = enumerate_defs(source_root)
        touched_files = {
            r[0] for r in con.execute("SELECT DISTINCT file FROM touch_rows WHERE test != ''")
        } & coverable_files
        touched_funcs = {
            t
            for t in con.execute("SELECT DISTINCT file, qualname FROM touch_rows WHERE test != ''")
        } & all_funcs
        fr = 100.0 * len(touched_files) / len(coverable_files) if coverable_files else 0.0
        qr = 100.0 * len(touched_funcs) / len(all_funcs) if all_funcs else 0.0
        rate_line = (
            f"coverage rate: files {len(touched_files)}/{len(coverable_files)} "
            f"({fr:.1f}%), functions {len(touched_funcs)}/{len(all_funcs)} ({qr:.1f}%)"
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
    if keep:
        print(f"wrote {out_sqlite}")
    if out_json:
        write_json(con, out_json)
        print(f"wrote {out_json}")
    if out_dir:
        if full_html:
            write_html_tree(out_dir, con, rate_line, n_tests, n_data_files)
        else:
            write_summary_html(out_dir, rate_line, n_tests, n_files, n_data_files)
        print(f"wrote {out_dir}/index.html")

    con.close()
    if not keep:
        try:
            os.remove(db_path)
        except OSError:
            pass


if __name__ == "__main__":
    main()
