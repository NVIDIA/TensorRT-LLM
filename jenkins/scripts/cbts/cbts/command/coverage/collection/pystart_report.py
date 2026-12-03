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
import tempfile
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from fnmatch import fnmatchcase
from html import escape
from pathlib import Path

import click

from cbts.coverage.collection.compact_db import (
    SCHEMA_VERSION,
    canonicalize_path,
    create_query_indexes,
    merge_databases_parallel,
    read_only_uri,
    validate_database,
)
from cbts.coverage.collection.pystart import read_source_config


def canon(path: str, repository_root: str | None = None) -> str:
    """Collapse an absolute install/src path to the repository-relative form."""
    return canonicalize_path(path, repository_root)


@contextmanager
def _timed_phase(phase: str) -> Iterator[None]:
    started = time.monotonic()
    try:
        yield
    finally:
        click.echo(
            f"CBTS coverage timing: phase={phase} seconds={time.monotonic() - started:.3f}",
            err=True,
        )


def merge_to_sqlite(
    pattern: str, out_path: str, *, workers: int = 1
) -> tuple[sqlite3.Connection, int]:
    """Union every matching compact DB. Returns ``(connection, input_count)``."""
    # A broad caller glob may observe an atomic writer's in-progress `.sqlite.tmp` file.
    # Only published SQLite paths are valid reducer inputs.
    files = sorted(path for path in glob.glob(pattern) if path.endswith(".sqlite"))
    with _timed_phase("merge"):
        connection = merge_databases_parallel(files, out_path, workers=workers, query_indexes=False)
    try:
        with _timed_phase("indexes"):
            create_query_indexes(connection)
        return connection, len(files)
    except sqlite3.Error:
        connection.close()
        raise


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


@click.command("pystart-report", context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--glob",
    "glob_pattern",
    default=".cbtscov.*.sqlite",
    help="glob for compact leaf or aggregate SQLite inputs",
)
@click.option("--out-sqlite", default=None, help="indexed compact touch DB for the selector")
@click.option(
    "--input-sqlite",
    type=click.Path(exists=True, dir_okay=False),
    help="render an existing compact DB read-only, without merging or rewriting it",
)
@click.option(
    "--merge-workers",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="experimental parallel merge shards; 1 keeps the serial reducer",
)
@click.option(
    "--out-dir",
    default=None,
    help="directory for the split HTML report (index + per-file pages)",
)
@click.option("--out-json", default=None, help="optional full per-test -> [file::qualname] map")
@click.option(
    "--source-root",
    default=None,
    help="source tree; when given, compute file/function coverage rate",
)
def main(
    glob_pattern: str,
    out_sqlite: str | None,
    input_sqlite: str | None,
    merge_workers: int,
    out_dir: str | None,
    out_json: str | None,
    source_root: str | None,
) -> None:
    """Merge compact CBTS coverage databases into a compact touch DB and reports."""
    if input_sqlite:
        if out_sqlite or glob_pattern != ".cbtscov.*.sqlite" or merge_workers != 1:
            raise click.UsageError("--input-sqlite cannot be combined with merge options")
        if not out_dir and not out_json:
            raise click.UsageError("--input-sqlite requires --out-dir or --out-json")
        if out_json and Path(out_json).exists() and os.path.samefile(input_sqlite, out_json):
            raise click.UsageError("--out-json must not overwrite --input-sqlite")
        validate_database(input_sqlite)
        con = sqlite3.connect(read_only_uri(input_sqlite), uri=True)
        try:
            n_data_files = int(
                dict(con.execute("SELECT key, value FROM meta")).get("data_files", 1)
            )
            _write_outputs(con, n_data_files, None, out_dir, out_json, source_root, read_only=True)
        finally:
            con.close()
        return

    # Merge into a SQLite DB (bounded memory): --out-sqlite directly, else a unique per-invocation temp file.
    keep = out_sqlite is not None
    if keep:
        db_path = out_sqlite
    else:
        fd, db_path = tempfile.mkstemp(prefix="cbts_merge_", suffix=".sqlite")
        os.close(fd)
    try:
        con, n_data_files = merge_to_sqlite(glob_pattern, db_path, workers=merge_workers)
        try:
            _write_outputs(con, n_data_files, out_sqlite, out_dir, out_json, source_root)
        finally:
            con.close()
    finally:
        if not keep:
            Path(db_path).unlink(missing_ok=True)


def _write_outputs(
    con: sqlite3.Connection,
    n_data_files: int,
    out_sqlite: str | None,
    out_dir: str | None,
    out_json: str | None,
    source_root: str | None,
    *,
    read_only: bool = False,
) -> None:
    """Summarize a compact DB and optionally persist metadata or render reports."""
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
        f"CBTS PY_START: {'loaded' if read_only else 'merged'} {n_data_files} data files -> "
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
        "data_files": str(n_data_files),
        "tests": str(n_tests),
        "files": str(n_files),
        "functions": str(n_funcs),
    }
    stored_meta = dict(con.execute("SELECT key, value FROM meta"))
    rate_line = stored_meta.get("coverage_rate", "")
    if source_root:
        with _timed_phase("source-definitions"):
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
                "coverage_rate": rate_line,
            }
        )

    if not read_only:
        con.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", list(meta.items()))
        con.commit()
    if out_sqlite:
        print(f"wrote {out_sqlite}")
    if out_json:
        with _timed_phase("json"):
            write_json(con, out_json)
        print(f"wrote {out_json}")
    if out_dir:
        with _timed_phase("html"):
            write_html_tree(out_dir, con, rate_line, n_tests, n_data_files)
        print(f"wrote {out_dir}/index.html")


if __name__ == "__main__":
    main()
