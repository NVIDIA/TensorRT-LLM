#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""List places in Modeling V2 code that the code rules ask you to look at.

The rules are in tensorrt_llm/_torch/modeling_v2/CODE_RULES.md. This script reads the
source tree and nothing else: it imports and runs no code from it. Every line it prints
is a candidate, not a verdict. Read the code before you change it or write an exception.

Example:
    mv2_rules_check.py --repo . --family qwen4_exp --check ops --check copies

Output: one section per check with one finding per line, or a JSON list with --json.
Exit codes: 0 the checks ran (with or without findings), 2 wrong usage or not a
TensorRT-LLM checkout. The script runs once and returns; it does not poll.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import re
import sys
import tokenize
from collections import defaultdict
from pathlib import Path

SRC = "tensorrt_llm/_torch/modeling_v2"
UNIT = "tests/unittest/_torch/modeling_v2"
ACC = "tests/integration/defs/accuracy/modeling_v2"
LISTS = "tests/integration/test_lists"
STEP_ENTRIES = ("forward", "mtp_forward")
SAMPLED = re.compile(r"sample\w*\(\s*[\w.]*CELLS|CELLS\s*\)?\s*\[\s*-?\d*\s*:")
DRIVES = re.compile(r"\.CELLS\b|certified_cells\(")
ENTRY = re.compile(r"accuracy/modeling_v2/[^\s\"']+")
SKIPPED = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}


def _parse(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return None


def _families(repo: Path, wanted: list[str]) -> list[Path]:
    root = repo / SRC / "models"
    dirs = [d for d in sorted(root.iterdir()) if d.is_dir() and not d.name.startswith("_")]
    return [d for d in dirs if not wanted or d.name in wanted]


def _model_cores(family: Path) -> list[Path]:
    return [d for d in sorted(family.iterdir()) if d.is_dir() and (d / "modeling.py").is_file()]


def _is_op(cls: ast.ClassDef) -> bool:
    names = [b.id if isinstance(b, ast.Name) else getattr(b, "attr", "") for b in cls.bases]
    return "OpWrapper" in names


def _only_raises(fn: ast.FunctionDef) -> bool:
    body = fn.body
    first = body[0] if body else None
    if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Raise) or body[0].exc is None:
        return False
    exc = body[0].exc.func if isinstance(body[0].exc, ast.Call) else body[0].exc
    return isinstance(exc, ast.Name) and exc.id == "NotImplementedError"


def _assigns_cells(cls: ast.ClassDef) -> bool:
    for node in cls.body:
        targets = node.targets if isinstance(node, ast.Assign) else []
        if isinstance(node, ast.AnnAssign):
            targets = [node.target]
        if any(isinstance(t, ast.Name) and t.id == "CELLS" for t in targets):
            return True
    return False


def check_ops(repo: Path, families: list[Path], whole: bool) -> list[dict]:
    """Op rule: every op has a reference that runs, CELLS, and a test that drives them."""
    tests = [p.read_text(encoding="utf-8", errors="replace") for p in (repo / UNIT).rglob("*.py")]
    driving = [t for t in tests if DRIVES.search(t)]
    roots = list(families) + ([repo / SRC / "catalog"] if whole else [])
    found = []
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            tree = _parse(path) if "OpWrapper" in path.read_text(errors="replace") else None
            classes = [c for c in ast.walk(tree) if isinstance(c, ast.ClassDef)] if tree else []
            ops = [c for c in classes if _is_op(c)]
            if not ops:
                continue
            rel = str(path.relative_to(repo))
            if not any(path.stem in t for t in driving):
                found.append({"path": rel, "line": ops[0].lineno, "what": "no test drives CELLS"})
            for cls in ops:
                ref = next(
                    (
                        f
                        for f in cls.body
                        if isinstance(f, ast.FunctionDef) and f.name == "reference"
                    ),
                    None,
                )
                problems = []
                if not _assigns_cells(cls):
                    problems.append("no CELLS in the class")
                if ref is None:
                    problems.append("no reference in the class")
                elif _only_raises(ref):
                    problems.append("reference only raises (fine when the test builds it)")
                for what in problems:
                    found.append({"path": rel, "line": cls.lineno, "what": f"{cls.name}: {what}"})
    return found


def _code_only(path: Path) -> str:
    """The file's tokens without comments, blank lines and indentation."""
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        return " ".join(t.string for t in tokens if t.type not in SKIPPED)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return " ".join(line.strip() for line in text.splitlines() if line.strip())


def check_copies(repo: Path, families: list[Path], whole: bool) -> list[dict]:
    """Kernel rule: kernel and op files with identical code exist once in a family."""
    found = []
    for family in families:
        groups = defaultdict(list)
        for path in sorted(family.rglob("*.py")):
            parts = path.relative_to(family).parts
            if path.name == "__init__.py" or not ({"kernels", "ops"} & set(parts)):
                continue
            code = _code_only(path)
            if len(code) >= 200:
                groups[hashlib.sha256(code.encode()).hexdigest()].append(path)
        for paths in groups.values():
            if len(paths) > 1:
                rels = [str(p.relative_to(repo)) for p in paths]
                found.append(
                    {"path": rels[0], "line": 1, "what": "same code as " + ", ".join(rels[1:])}
                )
    return found


def check_test_copies(repo: Path, families: list[Path], whole: bool) -> list[dict]:
    """Unit-test rule: a test file is not copied into several directories."""
    found = []
    for family in families:
        groups = defaultdict(list)
        for path in sorted((repo / UNIT / "models" / family.name).rglob("test_*.py")):
            groups[hashlib.sha256(path.read_bytes()).hexdigest()].append(path)
        for paths in groups.values():
            if len(paths) > 1:
                rels = [str(p.relative_to(repo)) for p in paths]
                found.append(
                    {"path": rels[0], "line": 1, "what": "same file as " + ", ".join(rels[1:])}
                )
    return found


def check_sampled_cells(repo: Path, families: list[Path], whole: bool) -> list[dict]:
    """Unit-test rule: the reference test runs all of an op's CELLS, not a sample."""
    found = []
    for family in families:
        for path in sorted((repo / UNIT / "models" / family.name).rglob("test_*.py")):
            for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                if SAMPLED.search(line):
                    rel = str(path.relative_to(repo))
                    found.append({"path": rel, "line": number, "what": line.strip()[:90]})
                    break
    return found


def _target_classes(core: Path) -> list[tuple[Path, ast.ClassDef]]:
    classes = []
    for path in sorted(core.glob("*.py")):
        tree = _parse(path)
        for node in tree.body if tree else []:
            if isinstance(node, ast.ClassDef) and node.name.endswith("Target"):
                classes.append((path, node))
    return classes


def check_targets(repo: Path, families: list[Path], whole: bool) -> list[dict]:
    """Target rule: one Target per kind of step, and its forward spells out the step."""
    found = []
    for family in families:
        for core in _model_cores(family):
            classes = _target_classes(core)
            if not classes:
                rel = str((core / "modeling.py").relative_to(repo))
                found.append({"path": rel, "line": 1, "what": "no class named *Target"})
            for path, cls in classes:
                for fn in cls.body:
                    if not isinstance(fn, ast.FunctionDef) or fn.name not in STEP_ENTRIES:
                        continue
                    calls = {ast.unparse(c.func) for c in ast.walk(fn) if isinstance(c, ast.Call)}
                    handed = sorted(c for c in calls if c.endswith(".forward"))
                    # A forward that does little besides calling another forward.
                    if handed and len(calls) <= 3:
                        rel = str(path.relative_to(repo))
                        what = f"{cls.name}.{fn.name} hands the step to {handed[0]}"
                        found.append({"path": rel, "line": fn.lineno, "what": what})
    return found


def _reads_env(node: ast.AST) -> list[int]:
    lines = []
    for sub in ast.walk(node):
        text = ast.unparse(sub) if isinstance(sub, (ast.Attribute, ast.Call)) else ""
        if text.startswith(("os.environ", "os.getenv")):
            lines.append(sub.lineno)
    return sorted(set(lines))


def check_step_env(repo: Path, families: list[Path], whole: bool) -> list[dict]:
    """ModelCore rule: code that runs on every step does not read environment variables."""
    found = []
    for family in families:
        for core in _model_cores(family):
            for path in sorted(core.glob("*.py")):
                tree = _parse(path)
                for node in ast.walk(tree) if tree else []:
                    per_step = isinstance(node, ast.ClassDef) and node.name.endswith("Target")
                    per_step = per_step or (
                        isinstance(node, ast.FunctionDef) and node.name in STEP_ENTRIES
                    )
                    for line in _reads_env(node) if per_step else []:
                        rel = str(path.relative_to(repo))
                        what = f"environment read inside {node.name}"
                        found.append({"path": rel, "line": line, "what": what})
    unique = {(f["path"], f["line"]): f for f in found}
    return list(unique.values())


def _list_entries(repo: Path) -> list[tuple[str, str]]:
    """(list file, entry) for every accuracy/modeling_v2 entry in a CI list."""
    entries = []
    for path in sorted((repo / LISTS).rglob("*")):
        if not path.is_file() or path.name == "waives.txt":
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = None if line.lstrip().startswith("#") else ENTRY.search(line)
            if match:
                entries.append((str(path.relative_to(repo / LISTS)), match.group(0)))
    return entries


def _selects(entry: str, file: str, cls: str | None, fn: str) -> bool:
    parts = entry.split("::")
    if parts[0] != file and not file.startswith(parts[0].rstrip("/") + "/"):
        return False
    names = [p.split("[")[0] for p in parts[1:]]
    return not names or (names[-1] == fn and (len(names) == 1 or names[0] == cls))


def check_accuracy(repo: Path, families: list[Path], whole: bool) -> list[dict]:
    """Accuracy rule: a case is listed in one stage. Also: test functions that no list selects."""
    entries = _list_entries(repo)
    found = []
    for family in families:
        for path in sorted((repo / ACC / family.name).rglob("test_*.py")):
            file = str(path.relative_to(repo / "tests/integration/defs"))
            tree = _parse(path)
            for node in tree.body if tree else []:
                owner = node.name if isinstance(node, ast.ClassDef) else None
                body = node.body if isinstance(node, ast.ClassDef) else [node]
                for fn in body:
                    if not isinstance(fn, ast.FunctionDef) or not fn.name.startswith("test_"):
                        continue
                    if not any(_selects(e, file, owner, fn.name) for _, e in entries):
                        rel = str(path.relative_to(repo))
                        what = f"{fn.name}: no CI list selects it, so it never runs in CI"
                        found.append({"path": rel, "line": fn.lineno, "what": what})
    lists = defaultdict(set)
    names = {family.name for family in families}
    for list_file, entry in entries:
        if entry.split("/")[2] in names:
            lists[entry].add(list_file)
    for entry, files in sorted(lists.items()):
        if len(files) > 1:
            what = "listed in " + ", ".join(sorted(files))
            found.append({"path": entry, "line": 0, "what": what})
    return found


CHECKS = {
    "ops": check_ops,
    "copies": check_copies,
    "test-copies": check_test_copies,
    "sampled-cells": check_sampled_cells,
    "targets": check_targets,
    "step-env": check_step_env,
    "accuracy": check_accuracy,
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--repo", default=".", help="the TensorRT-LLM checkout (default: .)")
    parser.add_argument("--family", action="append", default=[], help="a family; repeatable")
    parser.add_argument("--check", action="append", default=[], choices=sorted(CHECKS))
    parser.add_argument("--json", action="store_true", help="print one JSON list")
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    if not (repo / SRC / "models").is_dir():
        print(f"{repo} holds no {SRC}/models", file=sys.stderr)
        return 2
    families = _families(repo, args.family)
    missing = sorted(set(args.family) - {f.name for f in families})
    if missing:
        print(f"no such family: {', '.join(missing)}", file=sys.stderr)
        return 2
    results = []
    for name in args.check or sorted(CHECKS):
        findings = CHECKS[name](repo, families, not args.family)
        results.extend({"check": name, **finding} for finding in findings)
        if not args.json:
            print(f"== {name}: {CHECKS[name].__doc__} ({len(findings)} to look at)")
            for finding in findings:
                where = (
                    f"{finding['path']}:{finding['line']}" if finding["line"] else finding["path"]
                )
                print(f"  {where}  {finding['what']}")
    if args.json:
        json.dump(results, sys.stdout, indent=1)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
