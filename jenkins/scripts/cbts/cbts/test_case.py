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
"""Narrow a stage's test list to the test cases named by `/bot run --test-case`.

A test-db entry is often coarser than the test a developer wants to run: a directory
(`unittest/_torch/attention`), a file, a class, or a path with pytest options. An entry
*covers* a requested test when the test lies in the entry's pytest subtree, no `--ignore`,
`--ignore-glob` or `--deselect` option of the entry excludes it, and the entry's `-k`
expression, if any, admits it. Narrowing replaces the covering entry with the requested test
itself, keeping the entry's pytest options and execution markers (`TIMEOUT (N)`,
`ISOLATION`).

A `unittest/` test must also survive the marker expression the stage adds: CPU- stages run
unit tests with `-m cpu_only` and the other test stages with `-m "not cpu_only"`. A test the
expression deselects makes the inner pytest collect nothing, which fails the stage.

This module is used in two places:

- `L0_Test.groovy::renderTestDB` runs `python3 -m cbts.test_case narrow` on a rendered stage
  list when the stage was named with `--stage-list` (the runtime sysinfo match stays exact).
- `cbts.command.test_case` resolves the tests to stages offline and writes the narrowed
  test-db for `--test-case` without `--stage-list`.

The module uses only the standard library: renderTestDB runs it next to `trt-test-db`, whose
pinned version does not install PyYAML.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import re
import sys
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Optional, Sequence

# `waives.txt` annotations, stripped by the same rules as `cbts.blocks.normalize_test_id`.
_WAIVE_SUFFIX_RE = re.compile(r"\s+(SKIP|TIMEOUT)\b.*$")
_ISOLATION_SUFFIX_RE = re.compile(r"\s+ISOLATION$")
_PLATFORM_PREFIX_RE = re.compile(r"^full:[^/]+/")

# Separators between test cases in the `test_case` bot parameter. Commas are not separators:
# parametrized test ids contain them (e.g. `...-input_output_len:128,128-...`).
_TEST_CASE_SEPARATOR_RE = re.compile(r"[;\n]")

# `unittest/` entries run through this wrapper; result files report the inner id inside it.
_UNITTEST_WRAPPER_RE = re.compile(
    r"^(?:.*/)?test_unittests\.py::test_unittests_v2\[(?P<case>unittest/.+)\]$"
)

# Repository-relative prefixes that test-db ids omit.
_REPO_PREFIXES = (
    ("tests/integration/defs/", ""),
    ("tests/unittest/", "unittest/"),
)

_K_OPTION_RE = re.compile(r'(?:^|\s)-k\s+(?:"(?P<dq>[^"]*)"|\'(?P<sq>[^\']*)\'|(?P<bare>\S+))')
_K_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")
_PATH_OPTION_RE = re.compile(
    r"(?:^|\s)--(?P<option>ignore|ignore-glob|deselect)(?:=|\s+)(?P<value>\S+)"
)

# Stages whose unit tests run without a marker expression (L0_Test.groovy, unittestMarkExpr).
_NO_MARKEXPR_STAGE_RE = re.compile(r"PackageSanityCheck|-Sanity-Test")
CPU_STAGE_PREFIX = "CPU-"


def parse_test_cases(text: str) -> list[str]:
    """Split the raw `test_case` value into normalized test ids, dropping duplicates.

    Raises:
        ValueError: If an item is not a bare pytest node id (see `normalize_requested_id`).
    """
    tests: list[str] = []
    for item in _TEST_CASE_SEPARATOR_RE.split(text or ""):
        item = item.strip()
        if not item or item.startswith("#"):
            continue
        test_id = normalize_requested_id(item)
        if test_id not in tests:
            tests.append(test_id)
    return tests


def normalize_requested_id(raw: str) -> str:
    """Return the test-db form of a requested test id.

    Accepts the forms a developer is likely to paste: a test-db id, a `waives.txt` line
    (`full:<GPU>/` prefix, `SKIP (...)` suffix), a repository-relative path under
    `tests/integration/defs/` or `tests/unittest/`, or the `test_unittests_v2[...]` wrapper id
    that result files report for `unittest/` entries.

    Raises:
        ValueError: If the id is empty or carries pytest options such as `-k`.
    """
    test_id = raw.strip()
    if len(test_id) >= 2 and test_id[0] == test_id[-1] and test_id[0] in "\"'":
        test_id = test_id[1:-1].strip()
    test_id = _WAIVE_SUFFIX_RE.sub("", test_id).strip()
    if "#" in test_id:
        test_id = test_id.split("#", 1)[0].strip()
    test_id = _PLATFORM_PREFIX_RE.sub("", _ISOLATION_SUFFIX_RE.sub("", test_id))
    wrapped = _UNITTEST_WRAPPER_RE.match(test_id)
    if wrapped:
        test_id = wrapped.group("case")
    for prefix, replacement in _REPO_PREFIXES:
        if test_id.startswith(prefix):
            test_id = replacement + test_id[len(prefix) :]
            break
    test_id = test_id.rstrip("/")
    if not test_id:
        raise ValueError(f"empty test case in {raw!r}")
    target, rest = split_entry(test_id)
    if rest.strip():
        raise ValueError(
            f"test case {raw!r} must be a bare pytest node id; pytest options such as -k are "
            "not supported"
        )
    return target


def split_entry(entry: str) -> tuple[str, str]:
    """Split a test-list entry into its pytest target and the rest of the line.

    The target ends at the first whitespace outside `[...]`, so parameter ids containing
    spaces stay intact. The rest keeps its leading whitespace, e.g.
    `dir -k "kw" TIMEOUT (90)` -> (`dir`, ` -k "kw" TIMEOUT (90)`).
    """
    entry = entry.strip()
    depth = 0
    for i, ch in enumerate(entry):
        if ch == "[":
            depth += 1
        elif ch == "]" and depth:
            depth -= 1
        elif ch.isspace() and depth == 0:
            return entry[:i], entry[i:]
    return entry, ""


def _in_subtree(test_id: str, target: str) -> bool:
    """True iff `test_id` is `target` or one of its `/`, `::` or `[` descendants."""
    return (
        test_id == target
        or test_id.startswith(target + "/")
        or test_id.startswith(target + "::")
        or test_id.startswith(target + "[")
    )


def _keyword_option(rest: str) -> Optional[str]:
    match = _K_OPTION_RE.search(rest)
    if not match:
        return None
    for group in ("dq", "sq", "bare"):
        if match.group(group) is not None:
            return match.group(group)
    return None


def keyword_expression_admits(expression: str, test_id: str) -> Optional[bool]:
    """Evaluate a pytest `-k` expression against a test id.

    Each name matches when it is a case-insensitive substring of the test id, which is how
    pytest matches names against a test's node and its parents. Names that only match a
    marker or an extra keyword cannot be seen here.

    Returns:
        The result, or None when the expression cannot be parsed.
    """
    tokens = _K_TOKEN_RE.findall(expression)
    haystack = test_id.lower()
    pos = 0

    def peek() -> Optional[str]:
        return tokens[pos] if pos < len(tokens) else None

    def take() -> str:
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def parse_or() -> bool:
        value = parse_and()
        while peek() == "or":
            take()
            rhs = parse_and()
            value = value or rhs
        return value

    def parse_and() -> bool:
        value = parse_not()
        while peek() == "and":
            take()
            rhs = parse_not()
            value = value and rhs
        return value

    def parse_not() -> bool:
        token = peek()
        if token is None:
            raise ValueError("unexpected end of -k expression")
        if token == "not":
            take()
            return not parse_not()
        if token == "(":
            take()
            value = parse_or()
            if peek() != ")":
                raise ValueError("unbalanced parentheses in -k expression")
            take()
            return value
        if token in (")", "and", "or"):
            raise ValueError(f"unexpected {token!r} in -k expression")
        return take().lower() in haystack

    try:
        if not tokens:
            return True
        result = parse_or()
        if pos != len(tokens):
            return None
        return result
    except ValueError:
        return None


def _excluded_by_path_option(rest: str, test_id: str) -> bool:
    test_path = test_id.split("::", 1)[0]
    for match in _PATH_OPTION_RE.finditer(rest):
        value = match.group("value").strip("\"'")
        if match.group("option") == "ignore-glob":
            if fnmatch(test_path, value):
                return True
        elif _in_subtree(test_id, value.rstrip("/")):
            return True
    return False


def _is_directory_id(test_id: str) -> bool:
    return "::" not in test_id and not test_id.endswith(".py")


def entry_covers(entry: str, test_id: str) -> bool:
    """True iff running `entry` would run the requested test `test_id`.

    - An entry with `[params]` covers only that exact parametrization.
    - Any other entry covers its pytest subtree: itself and every `/`, `::` or `[` descendant,
      except what its `--ignore`, `--ignore-glob` and `--deselect` options exclude.
    - A `-k` expression must admit the test (an unparsable expression rejects nothing). A
      directory request is not checked against it: the rewritten entry keeps the `-k`, so
      pytest runs whatever the expression selects under that directory.
    """
    target, rest = split_entry(entry)
    target = target.rstrip("/")
    if not target:
        return False
    if "[" in target:
        if test_id != target:
            return False
    elif not _in_subtree(test_id, target):
        return False
    if _excluded_by_path_option(rest, test_id):
        return False
    expression = _keyword_option(rest)
    if expression is None or _is_directory_id(test_id):
        return True
    return keyword_expression_admits(expression, test_id) is not False


def rewrite_entry(entry: str, test_id: str) -> str:
    """Replace `entry`'s target with `test_id`, keeping its options and markers verbatim."""
    _, rest = split_entry(entry)
    return test_id + rest


def best_covering_entry(entries: Sequence[str], test_id: str) -> Optional[str]:
    """Return the most specific entry covering `test_id`, or None.

    The most specific entry carries the markers chosen for that test (e.g. a longer TIMEOUT).
    """
    covering = [e for e in entries if e.strip() and entry_covers(e, test_id)]
    if not covering:
        return None
    return max(covering, key=lambda e: len(split_entry(e)[0]))


def suggest_entries(entries: Sequence[str], test_id: str, limit: int = 3) -> list[str]:
    """Return the entry targets closest to `test_id`, for error messages."""
    targets = list(dict.fromkeys(split_entry(e)[0] for e in entries if e.strip()))
    head = test_id.split("/", 1)[0]
    same_head = [t for t in targets if t.split("/", 1)[0] == head]
    return difflib.get_close_matches(test_id, same_head or targets, n=limit, cutoff=0.0)


def _mentions(node: ast.AST, name: str) -> bool:
    """Whether `node` names `name`, case-insensitively (`pytest.mark.cpu_only`, `_CPU_ONLY`).

    Reads `ast.dump`, which unlike `ast.unparse` exists before Python 3.9.
    """
    return name in ast.dump(node).lower()


def _pytestmark_value(statements: Sequence[ast.stmt]) -> Optional[ast.AST]:
    for statement in statements:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AnnAssign):
            targets = [statement.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets):
            return statement.value
    return None


def _constant_id(node: ast.AST) -> Optional[str]:
    """Pytest's id for a literal parameter value, or None for anything else."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float, bool)):
        return str(node.value)
    return None


def _param_marked_cpu_only(decorator: ast.AST, params: str) -> Optional[bool]:
    """Whether the requested parametrization `params` gets `cpu_only` from this parametrize.

    Reads `@pytest.mark.parametrize(names, [..., pytest.param(..., marks=cpu_only), ...])`.
    True when a `cpu_only` parameter's id is one of the `-`-joined parts of `params`; False
    when no `cpu_only` parameter's id is; None when an id cannot be read from the source.
    """
    if not isinstance(decorator, ast.Call) or any(k.arg == "ids" for k in decorator.keywords):
        return None
    values = decorator.args[1] if len(decorator.args) > 1 else None
    if values is None:
        values = next((k.value for k in decorator.keywords if k.arg == "argvalues"), None)
    if not isinstance(values, (ast.List, ast.Tuple)):
        return None
    parts = f"-{params}-"
    for value in values.elts:
        if not (isinstance(value, ast.Call) and _mentions(value.func, "param")):
            continue
        marks = next((k.value for k in value.keywords if k.arg == "marks"), None)
        if marks is None or not _mentions(marks, "cpu_only"):
            continue
        explicit = next((k.value for k in value.keywords if k.arg == "id"), None)
        if explicit is not None:
            param_id = _constant_id(explicit)
        else:
            ids = [_constant_id(arg) for arg in value.args]
            param_id = None if None in ids else "-".join(ids)
        if param_id is None:
            return None
        if f"-{param_id}-" in parts:
            return True
    return False


def unittest_cpu_only(repo_root: Path, test_id: str) -> Optional[bool]:
    """Whether the `unittest/` test `test_id` carries the `cpu_only` marker.

    Reads the test file the way `tests/unittest/conftest.py` does: a file that never mentions
    `cpu_only` holds no CPU test. Otherwise the module's `pytestmark`, and the decorators and
    `pytestmark` of the classes and function the id names, decide.

    Returns:
        True or False when the file shows it (a file or class that never mentions `cpu_only`
        holds no CPU test); None when it cannot tell: not a unit-test file id, an unreadable
        file, a whole file or class whose tests differ, a name not defined
        in the file, or a parametrization whose `cpu_only` mark cannot be read from the source.
    """
    if not test_id.startswith("unittest/"):
        return None
    file_part, _, node_part = test_id.partition("::")
    path = repo_root / "tests" / file_part
    if path.suffix != ".py":
        return None
    try:
        source = path.read_text()
        tree = ast.parse(source)
    except (OSError, SyntaxError, ValueError):
        return None
    if "cpu_only" not in source:
        return False
    module_mark = _pytestmark_value(tree.body)
    if module_mark is not None and _mentions(module_mark, "cpu_only"):
        return True
    names = [name.split("[", 1)[0] for name in node_part.split("::")] if node_part else []
    last = node_part.rsplit("::", 1)[-1]
    params = last.split("[", 1)[1][:-1] if "[" in last and last.endswith("]") else ""
    if not names:
        return None
    scope: Sequence[ast.stmt] = tree.body
    for name in names:
        node = next(
            (
                n
                for n in scope
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and n.name == name
            ),
            None,
        )
        if node is None:
            return None
        for decorator in node.decorator_list:
            if not _mentions(decorator, "cpu_only"):
                continue
            if not _mentions(decorator, "parametrize"):
                return True
            marked = _param_marked_cpu_only(decorator, params) if params else None
            if marked is not False:
                return marked
        if not isinstance(node, ast.ClassDef):
            return False
        class_mark = _pytestmark_value(node.body)
        if class_mark is not None and _mentions(class_mark, "cpu_only"):
            return True
        if not _mentions(node, "cpu_only"):
            return False
        scope = node.body
    return None


def stage_selects_unittest(stage_name: str, cpu_only: Optional[bool]) -> bool:
    """Whether a stage's unit-test marker expression keeps a test with this `cpu_only` value."""
    if cpu_only is None or _NO_MARKEXPR_STAGE_RE.search(stage_name):
        return True
    return stage_name.startswith(CPU_STAGE_PREFIX) == cpu_only


@dataclass
class NarrowResult:
    """Outcome of narrowing one rendered test list."""

    lines: list[str] = field(default_factory=list)
    covered: dict[str, str] = field(default_factory=dict)
    uncovered: dict[str, str] = field(default_factory=dict)


def narrow_test_list(
    entries: Sequence[str],
    test_ids: Sequence[str],
    stage_name: str = "",
    repo_root: Optional[Path] = None,
) -> NarrowResult:
    """Narrow rendered test-list `entries` to `test_ids`, one rewritten line per covered test.

    With `repo_root`, a `unittest/` test that the stage's marker expression would deselect is
    reported as uncovered.
    """
    result = NarrowResult()
    for test_id in test_ids:
        entry = best_covering_entry(entries, test_id)
        if entry is None:
            hints = "; ".join(suggest_entries(entries, test_id)) or "none"
            result.uncovered[test_id] = f"not in this stage's list (closest entries: {hints})"
            continue
        if repo_root is not None:
            cpu_only = unittest_cpu_only(repo_root, test_id)
            if not stage_selects_unittest(stage_name, cpu_only):
                kind = "a cpu_only" if cpu_only else "not a cpu_only"
                result.uncovered[test_id] = (
                    f"it is {kind} test, which this stage's unit-test marker expression deselects"
                )
                continue
        result.covered[test_id] = entry
        result.lines.append(rewrite_entry(entry, test_id))
    return result


def _narrow_command(args: argparse.Namespace) -> int:
    test_list = Path(args.test_list)
    entries = [line for line in test_list.read_text().splitlines() if line.strip()]
    try:
        test_ids = parse_test_cases(Path(args.test_cases_file).read_text())
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not test_ids:
        print("error: no test cases given", file=sys.stderr)
        return 2

    stage = args.stage or test_list.stem
    repo_root = Path(args.repo_root) if args.repo_root else None
    result = narrow_test_list(entries, test_ids, stage, repo_root)
    for test_id, entry in result.covered.items():
        print(f"test-case [{stage}]: running {test_id} (from test-db entry: {entry})")
    for test_id, reason in result.uncovered.items():
        print(f"WARNING: test-case [{stage}]: not running {test_id}: {reason}")
    if not result.lines:
        print(
            f"error: stage {stage} runs none of the requested test cases. "
            "scripts/test_to_stage_mapping.py --tests <test> lists the stages that run a test.",
            file=sys.stderr,
        )
        return 1

    output = Path(args.output) if args.output else test_list
    output.write_text("\n".join(result.lines))
    print(f"test-case [{stage}]: narrowed {len(entries)} test-db entries to {len(result.lines)}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point: `python3 -m cbts.test_case narrow ...`."""
    parser = argparse.ArgumentParser(prog="python3 -m cbts.test_case", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    narrow = subparsers.add_parser(
        "narrow", help="Narrow a rendered stage test list to the requested test cases."
    )
    narrow.add_argument("--test-list", required=True, help="Rendered test list (trt-test-db).")
    narrow.add_argument(
        "--test-cases-file",
        required=True,
        help="Requested test cases, separated by newlines or ';'.",
    )
    narrow.add_argument("--output", help="Output path (default: overwrite --test-list).")
    narrow.add_argument("--stage", help="Stage name, for messages and the unit-test marker check.")
    narrow.add_argument(
        "--repo-root",
        help="TRT-LLM source root; enables the cpu_only check of requested unit tests.",
    )
    args = parser.parse_args(argv)
    return _narrow_command(args)


if __name__ == "__main__":
    sys.exit(main())
