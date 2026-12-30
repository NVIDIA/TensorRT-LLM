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
from collections import Counter, defaultdict
from collections.abc import Iterator
from fnmatch import fnmatchcase
from html import escape

import click

from cbts.coverage.collection.compact_db import SCHEMA_VERSION, canonicalize_path, merge_databases
from cbts.coverage.collection.multi_node import junit_multi_node_cases, rank_completeness
from cbts.coverage.collection.pystart import read_source_config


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


def _cute_method_names(tree: ast.Module) -> Iterator[tuple[str, str]]:
    """CuTe can recompile a method as a top-level function, losing its class prefix."""
    imports = [
        alias
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
        if (alias.asname or alias.name) == "cute"
        and (
            (isinstance(node, ast.Import) and alias.name == "cutlass.cute")
            or (
                isinstance(node, ast.ImportFrom)
                and not node.level
                and node.module == "cutlass"
                and alias.name == "cute"
            )
        )
    ]
    if len(imports) != 1:
        return

    # PY_START stored only (file, co_qualname). A second definition anywhere in
    # the file, including a class body or a nested definition, is ambiguous.
    names: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names[node.name] += 1
        elif (
            isinstance(node, ast.Name) and node.id == "cute" and not isinstance(node.ctx, ast.Load)
        ):
            return
        elif isinstance(node, ast.alias) and node is not imports[0]:
            if (node.asname or node.name.partition(".")[0]) in {"cute", "*"}:
                return
    if names["cute"]:
        return
    for cls in tree.body:
        if (
            not isinstance(cls, ast.ClassDef)
            or names[cls.name] != 1
            or getattr(cls, "type_params", ())
        ):
            continue
        for method in cls.body:
            if not isinstance(method, ast.FunctionDef) or names[method.name] != 1:
                continue
            # CuTe can wrap methods that capture the class or a type parameter.
            # Only the first test enters the wrapper. Later traces enter a nested function.
            if getattr(method, "type_params", ()) or any(
                isinstance(node, ast.Name) and node.id in {"super", "__class__"}
                for node in ast.walk(method)
            ):
                continue
            for decorator in method.decorator_list:
                target = decorator.func if isinstance(decorator, ast.Call) else decorator
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr in {"jit", "kernel"}
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "cute"
                ):
                    yield method.name, f"{cls.name}.{method.name}"
                    break


def _qualify_cute_methods(con: sqlite3.Connection, methods: dict[tuple[str, str], str]) -> None:
    """Normalize the final DB against its own source revision, before reporting or selection."""
    for (path, bare), qualified in methods.items():
        ids = dict(
            con.execute(
                "SELECT qualname, symbol.id FROM symbol JOIN file ON file.id = symbol.file_id "
                "WHERE file.path = ? AND qualname IN (?, ?)",
                (path, bare, qualified),
            )
        )
        if bare not in ids:
            continue
        if qualified not in ids:
            con.execute("UPDATE symbol SET qualname = ? WHERE id = ?", (qualified, ids[bare]))
            continue
        # Different workers may have observed both spellings, even for the same test.
        con.execute(
            "UPDATE OR IGNORE touch SET symbol_id = ? WHERE symbol_id = ?",
            (ids[qualified], ids[bare]),
        )
        con.execute("DELETE FROM touch WHERE symbol_id = ?", (ids[bare],))
        con.execute("DELETE FROM symbol WHERE id = ?", (ids[bare],))


def enumerate_defs(
    source_root: str, *, cute_methods: dict[tuple[str, str], str] | None = None
) -> tuple[set[str], set[tuple[str, str]]]:
    """Find the files and functions that count toward coverage.

    Args:
        source_root: Path to the checkout at the collected revision.
        cute_methods: Optional dictionary to update in place. Each entry maps
            a (relative path, bare name) pair to an unambiguous CuTe ``Class.method``.

    Returns:
        The set of coverable files and the set of (relative path, qualified name) pairs.
    """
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
            if cute_methods is not None:
                for bare, qualified in _cute_method_names(tree):
                    cute_methods[rel, bare] = qualified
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
    if os.path.exists(os.path.join(out_dir, "multi_node_ranks.json")):
        h.append("<p><a href='multi_node_ranks.json'>Multi-node rank completeness</a></p>")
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
    help="checkout at the collected revision, used to qualify CuTe methods and compute coverage rates",
)
def main(
    glob_pattern: str,
    out_sqlite: str | None,
    out_dir: str | None,
    full_html: bool,
    out_json: str | None,
    source_root: str | None,
    expected_junit: str | None,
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

    if source_root:
        cute_methods: dict[tuple[str, str], str] = {}
        coverable_files, all_funcs = enumerate_defs(source_root, cute_methods=cute_methods)
        _qualify_cute_methods(con, cute_methods)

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

    expected = (
        junit_multi_node_cases(glob.glob(expected_junit, recursive=True)) if expected_junit else ()
    )
    rank_audit = rank_completeness(con, expected)
    if rank_audit:
        complete = sum(item["complete"] for item in rank_audit)
        print(f"CBTS multi-node ranks: {complete}/{len(rank_audit)} complete (test, stage) rows")
        for item in rank_audit:
            print(f"CBTS ranks: {json.dumps(item, sort_keys=True)}")
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "multi_node_ranks.json"), "w") as report:
                json.dump(rank_audit, report, indent=2)

    meta = {
        "schema_version": SCHEMA_VERSION,
        "tests": str(n_tests),
        "files": str(n_files),
        "functions": str(n_funcs),
    }
    rate_line = ""
    if source_root:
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
