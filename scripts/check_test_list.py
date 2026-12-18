#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify test lists for L0, QA, and waives file; AST-based validation via --validate.

This script is used to verify test lists for L0, QA, and waives file.
Also provides AST-based static validation of test list entries (--validate flag).

Usage:
When in a development or container environment, run the following command:
    python $LLM_ROOT/scripts/check_test_list.py --l0 --qa --waive

For AST-based validation (no pytest or model weights needed):
    python $LLM_ROOT/scripts/check_test_list.py --validate

Options:
--l0:       Check only the L0 tests located in $LLM_ROOT/tests/integration/test_list/test_db/*.yml.
--qa:       Check QA lists under tests/integration/test_lists/qa/, including functional/ lists.
--waive:    Check only the tests in $LLM_ROOT/tests/integration/test_list/waives.txt.
--validate: Run AST-based validation of test list entries against source files.
--report-unverifiable [PATH]: With --validate, write the list of active entries
            whose parametrize IDs cannot be checked statically (runtime-computed
            argvalues/ids) to PATH (default: stdout). Use to sweep them.
--strict-param-ids: With --validate, fail if any active entry has an
            unverifiable parametrize ID. Off by default (sweep, then gate).
--parity:   With --validate (run alongside --l0/--qa so the runtime lists exist),
            fail if any statically-verified parametrize ID is not collectable by
            pytest -- i.e. assert validate-accepts is a subset of collectable.
            Catches resolver soundness bugs and stale entries.

Collection stub (``--l0`` / ``--qa`` / ``--waive``):
  These modes run ``pytest --co`` with ``tests/integration/defs/stubify_bindings.py``
  (loaded only via ``-p stubify_bindings``, not by default) so TensorRT-LLM need
  not be compiled and no ``tensorrt_llm`` wheel is downloaded. The stub fabricates
  the compiled modules on demand; its ``_EXPLICIT`` table is only for symbols
  whose real *value* is consumed at import time. Full local builds will not catch
  stub gaps — watch the Check Test List CI check. Pre-commit still runs only
  ``--validate`` / waive duplicate checks (no stubbed ``--co``).

Note:
All the perf tests will be excluded since they are generated dynamically.
"""
import argparse
import ast
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path

# The markers in our test lists, need to be preprocess before checking
MARKER_LIST_IN_TEST = [" TIMEOUT"]

# The only test-db file format version the Jenkins test-db scheduler accepts.
TEST_DB_VERSION = "0.0.1"

# AST validation defaults
_DEFAULT_TEST_LISTS_DIR = "tests/integration/test_lists"
_DEFAULT_TEST_BASE_DIR = "tests/integration/defs"
_UNITTEST_WRAPPER_FILE = "test_unittests.py"
_UNITTEST_WRAPPER_FUNC = "test_unittests_v2"
_COLLECTION_TRACEBACK_DELAY_SECONDS = 15 * 60
# Paths whose tests are generated dynamically — skip AST validation
_EXCLUDED_PATH_PREFIXES = ("perf/", )
# The module that test_unittests_v2 uses to find the xdist workers of an entry.
_UNITTEST_WORKERS_MODULE = (Path(__file__).resolve().parent.parent /
                            _DEFAULT_TEST_BASE_DIR / "unittest_workers.py")
# The GPU name that test_unittests_v2 reads from NVML on the stages of each
# test-db file ("CPU" on stages without a GPU). To add a file, copy the name from
# the "GPU name from NVML (index 0)" line in the log of one of its unittest entries.
_UNITTEST_GPU_NAMES = {
    "l0_a100.yml": "NVIDIA A100-SXM4-80GB",
    "l0_b200.yml": "NVIDIA B200",
    "l0_dgx_b200.yml": "NVIDIA B200",
    "l0_b300.yml": "NVIDIA B300 SXM6 AC",
    "l0_dgx_b300.yml": "NVIDIA B300 SXM6 AC",
    "l0_cpu.yml": "CPU",
    "l0_gb300.yml": "NVIDIA GB300",
    "l0_gb300_multi_gpus.yml": "NVIDIA GB300",
    "l0_gr100.yml": "NVIDIA Graphics Device",
    "l0_h100.yml": "NVIDIA H100 80GB HBM3",
    "l0_dgx_h100.yml": "NVIDIA H100 80GB HBM3",
    "l0_model_express.yml": "NVIDIA H100 80GB HBM3",
    "l0_rtx_pro_6000.yml": "NVIDIA RTX 6000D",
}
# A test-db block starts with "- condition:". Its system_gpu_count range gives the
# GPU counts of its stages.
_TEST_DB_BLOCK_START = re.compile(r"^-\s+condition:")
_TEST_DB_GPU_COUNT = re.compile(r"^(\s+)system_gpu_count:\s*$")
_TEST_DB_GPU_COUNT_BOUND = re.compile(r"^(\s+)(gte|lte):\s*(\d+)\s*$")
_TEST_DB_LIST_ITEM = re.compile(r"^\s*-\s+(\S.*?)\s*$")
_YAML_COMMENT = re.compile(r"\s+#.*$")
# Directives after a test-db entry that are not part of it. The pattern is the
# same as in jenkins/scripts/ci_test_runner/durations.py.
_TEST_DB_DIRECTIVES = re.compile(r"(?:\s+(?:TIMEOUT\s*\(\d+\)|ISOLATION))+\s*$")

# A parsed test-list entry: (rel_path, class_name|None, func_name, param_id|None).
_EntryTuple = tuple[str, str | None, str, str | None]
# Map of module-level constant name -> its bound value node.
_ModuleConsts = dict[str, ast.expr]

# =============================================================================
# AST-based test list validation
# =============================================================================


def parse_test_entry(line: str):
    """Return (rel_path, class_name_or_None, func_name, param_id_or_None) from a line.

    Handles .txt and .yml formats, and waives.txt's 'full:GPU/path' prefix.
    Returns None for non-test lines.
    Returns ("MALFORMED", original_token, None, None) for structurally broken entries.
    """
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    if line.startswith("- "):
        line = line[2:].strip()
        if len(line) >= 2 and line[0] in ("'", '"') and line[-1] == line[0]:
            line = line[1:-1].strip()
        if not line:
            return None
    if line.startswith("case:"):
        original_line = line
        line = line[len("case:"):].strip()
        if len(line) >= 2 and line[0] in ("'", '"') and line[-1] == line[0]:
            line = line[1:-1].strip()
        if not line:
            return "MALFORMED", original_line, None, None
    token = line.split()[0]
    if "::" not in token:
        return None
    parts = token.split("::")
    file_path = parts[0]
    # Strip 'full:GPU/' or similar hardware-qualifier prefix (e.g. 'full:GH200/...')
    if ":" in file_path and "/" in file_path:
        slash_idx = file_path.index("/")
        file_path = file_path[slash_idx + 1:]
    if not file_path.endswith(".py"):
        return None
    if len(parts) == 2:
        class_name, func_part = None, parts[1]
    elif len(parts) >= 3:
        class_name, func_part = parts[1], parts[2]
    else:
        return None
    param_id = None
    if "[" in func_part:
        bracket = func_part.index("[")
        param_id = (func_part[bracket + 1:func_part.rindex("]")]
                    if "]" in func_part else None)
        func_part = func_part[:bracket]
    if not func_part:
        return "MALFORMED", token, None, None
    return file_path, class_name, func_part, param_id


def _is_direct_unittest_wrapper_entry(line: str) -> bool:
    """Return True if a test-list or waive line targets test_unittests.py directly."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return False
    if stripped.startswith("- "):
        stripped = stripped[2:].strip()
    if stripped.startswith("case:"):
        stripped = stripped[len("case:"):].strip()
    if stripped and stripped[0] in ("'", '"'):
        quote = stripped[0]
        end_quote = stripped.find(quote, 1)
        if end_quote != -1:
            stripped = stripped[1:end_quote].strip()
    if not stripped:
        return False
    file_part = stripped.split()[0].split("::", 1)[0]
    if ":" in file_part and "/" in file_part:
        file_part = file_part[file_part.index("/") + 1:]
    return os.path.normpath(file_part) == _UNITTEST_WRAPPER_FILE


def _collect_unparsed_unittest_wrapper_errors(test_lists_dir: str) -> list[str]:
    """Flag wrapper entries that parse_test_entry ignores (e.g., bare or quoted scalars)."""
    refs = []
    for root, dirs, files in os.walk(test_lists_dir):
        dirs.sort()
        for fname in sorted(files):
            if not (fname.endswith(".txt") or fname.endswith(".yml")):
                continue
            fpath = os.path.join(root, fname)
            with open(fpath, encoding="utf-8") as f:
                for lineno, line in enumerate(f, 1):
                    if (parse_test_entry(line) is None
                            and _is_direct_unittest_wrapper_entry(line)):
                        refs.append(f"{fpath}:{lineno}")
    if not refs:
        return []
    return [
        "DIRECT UNITTEST WRAPPER ENTRY: {}\n"
        "  Register unit tests via 'unittest/...' entries instead "
        "of targeting {} directly.\n{}".format(
            _UNITTEST_WRAPPER_FILE,
            _UNITTEST_WRAPPER_FILE,
            "\n".join(f"  -> {r}" for r in refs[:3]),
        )
    ]


def _validate_unittest_wrapper_source(test_base_dir: str) -> list[str]:
    """Ensure test_unittests.py defines only the generic test_unittests_v2 runner."""
    wrapper_path = os.path.join(test_base_dir, _UNITTEST_WRAPPER_FILE)
    if not os.path.isfile(wrapper_path):
        return []
    classes, top_level, _, _, _ = build_ast_index(wrapper_path)
    if classes is None:
        return [f"PARSE ERROR: {_UNITTEST_WRAPPER_FILE}"]
    extra_funcs = sorted(
        name for name in top_level
        if name.startswith("test_") and name != _UNITTEST_WRAPPER_FUNC)
    extra_classes = sorted(name for name in classes if name.startswith("Test"))
    if not extra_funcs and not extra_classes:
        return []
    extras = ", ".join(extra_funcs + extra_classes)
    return [
        f"UNEXPECTED TEST IN {_UNITTEST_WRAPPER_FILE}: {extras}\n"
        f"  {_UNITTEST_WRAPPER_FILE} is the generic CI runner "
        f"({_UNITTEST_WRAPPER_FUNC}); put unit tests under tests/unittest/ "
        "and register them with 'unittest/...' entries instead."
    ]


def _load_unittest_workers_module():
    """Load unittest_workers.py by path: importing the defs package imports torch."""
    import importlib.util

    name = "_check_test_list_unittest_workers"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name,
                                                      _UNITTEST_WORKERS_MODULE)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


def _test_db_list_value(item: str) -> str | None:
    """Return the string value of a one-line YAML list item, or None.

    The item is a plain scalar with an optional comment, or a single-quoted or
    double-quoted scalar. None means that the item is not a one-line string.
    """
    if item.startswith("'"):
        value, i = [], 1
        while i < len(item):
            if item[i] == "'" and item[i + 1:i + 2] == "'":
                value.append("'")
                i += 2
            elif item[i] == "'":
                break
            else:
                value.append(item[i])
                i += 1
        else:
            return None
        rest = item[i + 1:].strip()
        return "".join(value) if not rest or rest.startswith("#") else None
    if item.startswith('"'):
        i = 1
        while i < len(item) and item[i] != '"':
            i += 2 if item[i] == "\\" else 1
        if i >= len(item):
            return None
        try:
            value = json.loads(item[:i + 1])
        except ValueError:
            return None
        rest = item[i + 1:].strip()
        return value if not rest or rest.startswith("#") else None
    return _YAML_COMMENT.sub("", item)


def _test_db_unittest_entries(
        test_db_dir: str) -> dict[str, list[tuple[str, tuple[bool, ...]]]]:
    """Return the unittest/ entries of each test-db file and the kinds of their stages.

    Each entry is the text that test_unittests_v2 gets. Its kinds are the values
    of the single_gpu_stage argument of unittest_workers.find_row on the stages
    of its block: True if the block allows one GPU or none, and False if it
    allows several. The lines are read without YAML, so the check runs without
    PyYAML.
    """
    entries = {}
    for path in sorted(glob.glob(os.path.join(test_db_dir, "*.yml"))):
        file_entries = []
        bounds, bounds_indent = {}, None
        with open(path, encoding="utf-8") as f:
            for line in f:
                if _TEST_DB_BLOCK_START.match(line):
                    bounds, bounds_indent = {}, None
                    continue
                gpu_count = _TEST_DB_GPU_COUNT.match(line)
                if gpu_count:
                    bounds_indent = len(gpu_count.group(1))
                    continue
                bound = _TEST_DB_GPU_COUNT_BOUND.match(line)
                if (bound and bounds_indent is not None
                        and len(bound.group(1)) > bounds_indent):
                    bounds[bound.group(2)] = int(bound.group(3))
                    continue
                match = _TEST_DB_LIST_ITEM.match(line)
                value = match and _test_db_list_value(match.group(1))
                if value and value.startswith("unittest/"):
                    stage_kinds = tuple(single_gpu_stage
                                        for single_gpu_stage, possible in (
                                            (True, bounds.get("gte", 0) <= 1),
                                            (False, bounds.get("lte", 2) >= 2))
                                        if possible)
                    file_entries.append(
                        (_TEST_DB_DIRECTIVES.sub("",
                                                 value).strip(), stage_kinds))
        entries[os.path.basename(path)] = file_entries
    return entries


def _validate_unittest_worker_rows(test_lists_dir: str,
                                   test_base_dir: str) -> list[str]:
    """Ensure that a unittest/ entry of its GPU selects each agg_unit_mem_df.csv row."""
    workers = _load_unittest_workers_module()
    csv_path = os.path.join(test_base_dir, workers.CSV_FILE_NAME)
    if not os.path.isfile(csv_path):
        return []
    try:
        rows = workers.read_rows(csv_path)
    except ValueError as e:
        return [f"INVALID UNITTEST WORKER FILE: {e}"]

    files_by_gpu = defaultdict(list)
    used_rows = set()
    for file_name, entries in _test_db_unittest_entries(
            os.path.join(test_lists_dir, "test-db")).items():
        gpu = _UNITTEST_GPU_NAMES.get(file_name)
        if gpu is None:
            continue
        files_by_gpu[gpu].append(file_name)
        for entry, stage_kinds in entries:
            for single_gpu_stage in stage_kinds:
                row = workers.find_row(rows, gpu, entry, single_gpu_stage)
                if row is not None:
                    used_rows.add(row.line)

    errors = []
    first_rows = {}
    entry_rows = {}
    subtree_rows = {}
    for row in rows:
        where = f"{csv_path}:{row.line}: {row.case!r} on {row.gpu!r}"
        directory = row.subtree
        if directory is None:
            key = (row.gpu, workers.config_key(row.case))
            entry_rows.setdefault((row.gpu, key[1].rstrip("/")), row)
        else:
            key = (row.gpu, row.case)
            subtree_rows.setdefault((row.gpu, directory), row)
        if key in first_rows:
            errors.append(f"DUPLICATE UNITTEST WORKER ROW: {where}\n"
                          f"  Line {first_rows[key].line} has the same case "
                          "and GPU. Delete one of the rows.")
            continue
        first_rows[key] = row
        if row.workers < 1:
            errors.append(f"INVALID UNITTEST WORKER ROW: {where}\n"
                          "  parallel_factor must be 1 or more.")
        if row.gpu not in files_by_gpu:
            errors.append(
                f"UNKNOWN UNITTEST WORKER GPU: {where}\n"
                "  No test-db file has this GPU name in _UNITTEST_GPU_NAMES "
                "(scripts/check_test_list.py). Add the test-db file of the "
                "stage, with the name from its 'GPU name from NVML' log line.")
        elif row.line not in used_rows:
            files = ", ".join(files_by_gpu[row.gpu])
            if directory is None:
                reason = ("has this text after its --ignore= arguments are "
                          "removed. Change the row to the entry text, or "
                          "delete the row.")
            else:
                reason = (f"takes its workers from this row. An entry below "
                          f"{directory} uses the row only on a single-GPU "
                          "stage and only without a row of its own. Delete "
                          "the row.")
            errors.append(f"UNUSED UNITTEST WORKER ROW: {where}\n"
                          f"  No unittest/ entry in {files} {reason}")
    for gpu_and_directory, row in subtree_rows.items():
        entry_row = entry_rows.get(gpu_and_directory)
        if entry_row is not None:
            errors.append(
                f"AMBIGUOUS UNITTEST WORKER ROWS: {csv_path}:{row.line}: "
                f"{row.case!r} on {row.gpu!r}\n"
                f"  Line {entry_row.line} has an entry row for the same "
                "directory. Keep only one of the rows.")
    return errors


def _is_parametrize_call(node) -> bool:
    """Return True if node is @pytest.mark.parametrize(...) or @parametrize_with_ids(...)."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == "parametrize":
        return True
    if isinstance(func, ast.Name) and func.id == "parametrize_with_ids":
        return True
    return False


def _ast_constant_str(node: ast.expr) -> str | None:
    """Return str() of an AST constant node, or None if not a simple literal."""
    if isinstance(node, ast.Constant) and isinstance(
            node.value, (str, int, float, bool, type(None))):
        return str(node.value)
    return None


def _argnames_list(node: ast.expr) -> list[str] | None:
    """Return the list of parametrize argnames, or None if not a static literal.

    Handles both the "a,b" comma-string form and the ["a", "b"] list/tuple form.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [n.strip() for n in node.value.split(",")]
    if isinstance(node, (ast.List, ast.Tuple)):
        names = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                names.append(elt.value.strip())
            else:
                return None
        return names
    return None


def _resolve_const_node(node: ast.expr,
                        module_consts: _ModuleConsts | None,
                        _depth: int = 0) -> ast.expr:
    """Follow a Name to the module-level literal it is bound to.

    Returns the resolved node (or the input node unchanged if it is not a Name
    or cannot be resolved). Only names bound exactly once at module scope are in
    ``module_consts`` (see build_ast_index), so this is sound. Bounded depth
    guards against reference cycles.
    """
    while (isinstance(node, ast.Name) and module_consts and _depth < 10
           and node.id in module_consts):
        node = module_consts[node.id]
        _depth += 1
    return node


def _argvalues_elts(
        node: ast.expr,
        module_consts: _ModuleConsts | None) -> list[ast.expr] | None:
    """Return the element nodes of an argvalues expression, or None.

    Resolves a List/Tuple literal directly, or a Name transitively bound to
    one. Anything else (a call result, comprehension, imported name, ...) is
    not statically resolvable and yields None.
    """
    node = _resolve_const_node(node, module_consts)
    if isinstance(node, (ast.List, ast.Tuple)):
        return list(node.elts)
    return None


def _get_parametrize_with_ids_ids(
        call: ast.Call,
        module_consts: _ModuleConsts | None = None) -> list[str] | None:
    """Extract IDs from a parametrize_with_ids(argnames, argvalues) call.

    parametrize_with_ids generates IDs like "argname=value" joined with "-".
    """
    if len(call.args) < 2:
        return None
    argnames_node, argvalues_node = call.args[0], call.args[1]

    argname_list = _argnames_list(argnames_node)
    if argname_list is None:
        return None

    elts = _argvalues_elts(argvalues_node, module_consts)
    if elts is None:
        return None

    ids = []
    for elt in elts:
        val_str = _ast_constant_str(elt)
        if val_str is not None:
            if len(argname_list) != 1:
                return None
            ids.append(f"{argname_list[0]}={val_str}")
        elif isinstance(elt, (ast.Tuple, ast.List)):
            if len(elt.elts) != len(argname_list):
                return None
            parts = []
            for name, val_node in zip(argname_list, elt.elts):
                v = _ast_constant_str(val_node)
                if v is None:
                    return None
                parts.append(f"{name}={v}")
            ids.append("-".join(parts))
        else:
            return None
    return ids


def _get_parametrize_ids(call: ast.Call,
                         module_consts=None) -> list[str] | None:
    """Extract the list of IDs from a parametrize call.

    Handles both pytest.mark.parametrize and parametrize_with_ids.
    Tries ids= kwarg first, then falls back to string/int literal argvalues
    (a module-level ``NAME = [...]`` reference is resolved via module_consts).
    Returns None if IDs cannot be determined statically.
    """
    func = call.func
    if isinstance(func, ast.Name) and func.id == "parametrize_with_ids":
        return _get_parametrize_with_ids_ids(call, module_consts)

    for kw in call.keywords:
        if kw.arg == "ids":
            if not isinstance(kw.value, ast.List):
                return None  # ids= is a lambda/variable — indeterminate
            ids = []
            for elt in kw.value.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    ids.append(elt.value)
                else:
                    return None
            return ids

    # No ids= — use string/int literal argvalues (or pytest.param(...))
    if len(call.args) < 2:
        return None
    argnames = _argnames_list(call.args[0])
    elts = _argvalues_elts(call.args[1], module_consts)
    if elts is None:
        return None
    ids = []
    for elt in elts:
        val = _ast_constant_str(elt)
        if val is not None:
            ids.append(val)
        elif isinstance(elt, ast.Call) and _is_pytest_param(elt):
            inner = _pytest_param_id(elt)
            if inner is None:
                return None
            ids.append(inner)
        elif isinstance(elt, (ast.Tuple, ast.List)):
            # A multi-argument row: pytest joins each argument's scalar ID with
            # "-". This is only sound when there are >1 argnames matching the
            # row length and every value is a by-value scalar; a tuple bound to
            # a single argname gets a positional "<argname><index>" ID instead,
            # which we cannot reproduce statically.
            if (argnames is None or len(argnames) < 2
                    or len(elt.elts) != len(argnames)):
                return None
            parts = [_ast_constant_str(v) for v in elt.elts]
            if any(p is None for p in parts):
                return None
            ids.append("-".join(parts))
        else:
            return None
    return ids


def _is_pytest_param(node) -> bool:
    """Return True if node is a pytest.param(...) call."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    return isinstance(func, ast.Attribute) and func.attr == "param"


def _pytest_param_id(call: ast.Call) -> str | None:
    """Return the ID string for a pytest.param(v1, v2, ...) call.

    Uses the explicit id= kwarg if present; otherwise pytest joins all
    positional arg values with '-' (matching pytest's own ID generation).
    Returns None if the ID cannot be determined statically.
    """
    for kw in call.keywords:
        if kw.arg == "id":
            return _ast_constant_str(kw.value)
    parts = []
    for arg in call.args:
        v = _ast_constant_str(arg)
        if v is None:
            return None
        parts.append(v)
    return "-".join(parts) if parts else None


def _compute_valid_param_ids(
        func_node: ast.FunctionDef | ast.AsyncFunctionDef,
        class_decorators: list[ast.expr] | None = None,
        module_consts: _ModuleConsts | None = None) -> set[str] | None:
    """Return the set of valid parametrize IDs for a function node.

    Iterates method-level parametrize decorators in reverse source order
    (innermost first) then appends class-level parametrize groups at the end.
    Returns None if any parametrize has indeterminate IDs.
    Returns empty set if there are no parametrize decorators.
    """
    groups = []
    for decorator in reversed(func_node.decorator_list):
        if not _is_parametrize_call(decorator):
            continue
        ids = _get_parametrize_ids(decorator, module_consts)
        if ids is None:
            return None
        groups.append(ids)
    for decorator in reversed(class_decorators or []):
        if not _is_parametrize_call(decorator):
            continue
        ids = _get_parametrize_ids(decorator, module_consts)
        if ids is None:
            return None
        groups.append(ids)
    if not groups:
        return set()
    # Build the cartesian product as a list so we can detect collisions: when
    # two combinations yield the same ID, pytest disambiguates by appending
    # "0"/"1"/... — an ID we cannot reproduce here — so treat the whole set as
    # indeterminate rather than silently accepting the collapsed value.
    combos = ["-".join(combo) for combo in product(*groups)]
    if len(set(combos)) != len(combos):
        return None
    return set(combos)


def _classify_unverifiable(func_node: ast.FunctionDef | ast.AsyncFunctionDef,
                           class_decorators: list[ast.expr] | None,
                           module_consts: _ModuleConsts | None) -> str:
    """Return a short reason code for why a param ID cannot be verified.

    Report-only; used to bucket unverifiable entries so they can be swept.
    """
    decs = [
        d for d in list(func_node.decorator_list) + list(class_decorators or [])
        if _is_parametrize_call(d)
    ]
    if not decs:
        return "no-static-parametrize-decorator"
    for d in decs:
        if _get_parametrize_ids(d, module_consts) is not None:
            continue
        for kw in d.keywords:
            if kw.arg == "ids" and not isinstance(kw.value, ast.List):
                return "ids=callable-or-nonliteral"
        argvalues = d.args[1] if len(d.args) >= 2 else None
        if argvalues is None:
            return "missing-argvalues"
        resolved = _resolve_const_node(argvalues, module_consts)
        if isinstance(resolved, ast.Name):
            return f"argvalues=Name-unresolved:{resolved.id}"
        if isinstance(resolved, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
            return "argvalues=comprehension"
        if isinstance(resolved, ast.Call):
            return "argvalues=call-result"
        if isinstance(resolved, (ast.List, ast.Tuple)):
            return "argvalues-elements-non-literal"
        return f"argvalues={type(resolved).__name__}"
    # Every decorator resolved individually — the product had an ID collision.
    return "param-id-collision"


def _iter_target_names(target: ast.expr) -> list[str]:
    """Return the Name ids bound by an assignment/for/with target.

    Recurses into tuple/list/starred targets so unpacking binds are all caught.
    """
    names: list[str] = []
    if isinstance(target, ast.Name):
        names.append(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.extend(_iter_target_names(elt))
    elif isinstance(target, ast.Starred):
        names.extend(_iter_target_names(target.value))
    return names


def _mutated_or_rebound_names(tree: ast.AST) -> set[str]:
    """Return names that are rebound or mutated anywhere in ``tree``.

    Conservative (over-approximating) soundness guard for module_consts: a name
    that is augmented-assigned, mutated in place (``NAME[i] = ...``,
    ``NAME.attr = ...``, ``NAME.method(...)``, ``del NAME[i]``), rebound by a
    non-Assign statement (for/with target, import alias, walrus, def/class), or
    unbound by ``del NAME`` cannot be trusted to still equal its initial literal,
    so it must not be resolved as a constant. The AST
    walk is scope-insensitive, so this may also drop a name that is only shadowed
    in a nested scope -- that costs resolver coverage, never soundness (an
    unresolved name becomes unverifiable, not a wrong INVALID error).
    """
    unsafe: set[str] = set()

    def _flag_inplace_target(target: ast.expr) -> None:
        # A Subscript/Attribute store (NAME[i] = / NAME.attr =) mutates the base
        # Name in place without rebinding it.
        if not isinstance(target, (ast.Subscript, ast.Attribute)):
            return
        base: ast.expr = target
        while isinstance(base, (ast.Subscript, ast.Attribute)):
            base = base.value
        if isinstance(base, ast.Name):
            unsafe.add(base.id)

    for node in ast.walk(tree):
        if isinstance(node, ast.AugAssign):
            _flag_inplace_target(node.target)
            if isinstance(node.target, ast.Name):
                unsafe.add(node.target.id)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                _flag_inplace_target(tgt)
        elif isinstance(node, ast.AnnAssign):
            _flag_inplace_target(node.target)
        elif isinstance(node, ast.NamedExpr) and isinstance(
                node.target, ast.Name):
            unsafe.add(node.target.id)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            unsafe.update(_iter_target_names(node.target))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    unsafe.update(_iter_target_names(item.optional_vars))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                unsafe.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node,
                        (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # A def/class binds its name, shadowing any same-named const.
            unsafe.add(node.name)
        elif isinstance(node, ast.Delete):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    unsafe.add(tgt.id)  # del NAME unbinds it entirely.
                else:
                    _flag_inplace_target(
                        tgt)  # del NAME[i] / NAME.attr mutates.
        elif (isinstance(node, ast.Call)
              and isinstance(node.func, ast.Attribute)
              and isinstance(node.func.value, ast.Name)):
            # NAME.method(...) may mutate NAME in place (append/extend/...).
            unsafe.add(node.func.value.id)
    return unsafe


def build_ast_index(filepath: str):
    """Return the AST index tuple for a single test source file.

    Tuple layout: (classes, top_level_funcs, top_level_nodes,
    class_method_nodes, module_consts).

    classes: {class_name: {'methods': set[str], 'bases': list[str],
                            'decorators': list[ast.Call]}}
    module_consts: {name: value_node} for module-level ``NAME = <expr>``
        bindings, kept only when NAME is assigned exactly once at top level and
        is never otherwise rebound or mutated anywhere in the module (see
        _mutated_or_rebound_names), so a statically resolved value cannot be
        wrong.
    Returns (None, None, None, None, None) on error.
    """
    try:
        source = Path(filepath).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=filepath)
    except (OSError, SyntaxError):
        return None, None, None, None, None

    classes = {}
    class_method_nodes = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            methods = {}
            for n in node.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods[n.name] = n
            bases = []
            for b in node.bases:
                if isinstance(b, ast.Name):
                    bases.append(b.id)
                elif isinstance(b, ast.Attribute):
                    bases.append(b.attr)
            class_decorators = [
                d for d in node.decorator_list if _is_parametrize_call(d)
            ]
            classes[node.name] = {
                "methods": set(methods),
                "bases": bases,
                "decorators": class_decorators,
            }
            class_method_nodes[node.name] = methods

    top_level_nodes = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    top_level_funcs = set(top_level_nodes)

    # Module-level literal bindings, kept only when a name is assigned exactly
    # once via a plain top-level ``NAME = <expr>`` AND is never otherwise rebound
    # or mutated (augmented assign, NAME[i]=/NAME.attr= store, NAME.method(...),
    # for/with target, import alias, walrus). Otherwise the value we resolve
    # parametrize argvalues against could be stale.
    assign_counts = defaultdict(int)
    module_consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    assign_counts[tgt.id] += 1
                    module_consts[tgt.id] = node.value
    unsafe_names = _mutated_or_rebound_names(tree)
    module_consts = {
        name: val
        for name, val in module_consts.items()
        if assign_counts[name] == 1 and name not in unsafe_names
    }
    return (classes, top_level_funcs, top_level_nodes, class_method_nodes,
            module_consts)


def _matches_parameterized(func_name: str, methods: set) -> bool:
    """Return True if func_name is a @parameterized.expand expansion of any method."""
    for method in methods:
        if func_name.startswith(method + "_"):
            suffix = func_name[len(method) + 1:]
            if re.match(r"^\d+(_|$)", suffix):
                return True
    return False


def _has_method(class_name: str, method_name: str, ast_cache: dict,
                visited: set) -> bool:
    """Check if class_name defines or inherits method_name."""
    if class_name in visited:
        return False
    visited.add(class_name)

    for classes, _, _, _, _ in ast_cache.values():
        if not classes or class_name not in classes:
            continue
        info = classes[class_name]
        if method_name in info["methods"]:
            return True
        if _matches_parameterized(method_name, info["methods"]):
            return True
        for base in info["bases"]:
            if _has_method(base, method_name, ast_cache, visited):
                return True

    return False


def collect_entries(test_lists_dir: str, include_waives: bool = False):
    """Walk test_lists_dir and return ({entry_tuple: [refs]}, [malformed_refs])."""
    entries = defaultdict(list)
    malformed = []
    for root, _, files in os.walk(test_lists_dir):
        for fname in sorted(files):
            if fname == "waives.txt" and not include_waives:
                continue
            if not (fname.endswith(".txt") or fname.endswith(".yml")):
                continue
            fpath = os.path.join(root, fname)
            with open(fpath, encoding="utf-8") as f:
                for lineno, line in enumerate(f, 1):
                    entry = parse_test_entry(line)
                    if entry is None:
                        continue
                    if entry[0] == "MALFORMED":
                        malformed.append(f"{fpath}:{lineno}: {entry[1]}")
                    else:
                        entries[entry].append(f"{fpath}:{lineno}")
    return entries, malformed


def _resolve_path(rel_path: str, test_base_dir: str) -> str | None:
    """Try to resolve rel_path to an existing absolute path."""
    candidate = os.path.join(test_base_dir, rel_path)
    if os.path.exists(candidate):
        return candidate
    tests_dir = os.path.dirname(os.path.dirname(test_base_dir))
    candidate2 = os.path.join(tests_dir, rel_path)
    if os.path.exists(candidate2):
        return candidate2
    return None


def _ensure_dir_indexed(abs_path: str, ast_cache: dict) -> None:
    """Index all .py files in the same directory as abs_path into ast_cache."""
    directory = os.path.dirname(abs_path)
    for fname in os.listdir(directory):
        if not fname.endswith(".py"):
            continue
        sibling = os.path.join(directory, fname)
        if sibling not in ast_cache:
            ast_cache[sibling] = build_ast_index(sibling)


def validate_test_lists(
    test_lists_dir: str, test_base_dir: str
) -> tuple[list[str], list[tuple], list[_EntryTuple], list[_EntryTuple]]:
    """Return (errors, unverifiable, accepted_param, rejected_param).

    errors: fatal validation problems (missing file/class/method, invalid or
        truncated parametrize ID, waive not in active lists).
    unverifiable: active entries whose parametrize ID cannot be checked
        statically -- (rel_path, class, func, param_id, reason, refs) tuples.
    accepted_param / rejected_param: active entries whose parametrize ID the
        static resolver positively verified / rejected, for the parity check.
    """
    active_entries, active_malformed = collect_entries(test_lists_dir,
                                                       include_waives=False)
    waive_entries, waive_malformed = collect_entries(test_lists_dir,
                                                     include_waives=True)
    all_entries = dict(active_entries)
    for key, refs in waive_entries.items():
        if key not in all_entries:
            all_entries[key] = refs

    active_base_index: dict = defaultdict(set)
    for rel_path, class_name, func_name, param_id in active_entries:
        active_base_index[(rel_path, class_name, func_name)].add(param_id)

    ast_cache = {}
    errors = _validate_unittest_wrapper_source(test_base_dir)
    errors.extend(_collect_unparsed_unittest_wrapper_errors(test_lists_dir))
    errors.extend(_validate_unittest_worker_rows(test_lists_dir, test_base_dir))
    # Active entries whose parametrize ID cannot be checked statically (runtime-
    # computed argvalues/ids). Collected for reporting/sweeping, not fatal by
    # default. Each item: (rel_path, class_name, func_name, param_id, reason,
    # refs).
    unverifiable = []
    # Active entries whose parametrize ID the static resolver positively verified
    # (param_id in valid_ids) or positively rejected (INVALID PARAMETRIZE ID).
    # Feed the validate<->collection parity check. Each item is an entry tuple
    # (rel_path, class_name, func_name, param_id).
    accepted_param = []
    rejected_param = []

    active_malformed_set = set(active_malformed)
    for ref in active_malformed + [
            r for r in waive_malformed if r not in active_malformed_set
    ]:
        errors.append(f"MALFORMED ENTRY: {ref}")

    # Flag waive IDs that are a strict prefix of an active ID (likely truncated).
    waive_only_keys = {k for k in waive_entries if k not in active_entries}
    for rel_path, class_name, func_name, param_id in sorted(
            waive_only_keys, key=lambda x:
        (x[0], x[1] or "", x[2], x[3] or "")):
        if param_id is None:
            continue
        base = (rel_path, class_name, func_name)
        active_ids = active_base_index.get(base, set())
        prefix = param_id + "-"
        matches = [i for i in active_ids if i and i.startswith(prefix)]
        if matches:
            refs = waive_entries[(rel_path, class_name, func_name, param_id)]
            errors.append(
                "TRUNCATED WAIVE ID: {}{}::{}\n"
                "  Waived ID '{}' looks truncated; matching active IDs: {}\n{}".
                format(
                    rel_path,
                    f"::{class_name}" if class_name else "",
                    func_name,
                    param_id,
                    sorted(matches)[:8],
                    "\n".join(f"  -> {r}" for r in refs[:3]),
                ))

    for (rel_path, class_name, func_name,
         param_id), refs in sorted(all_entries.items(),
                                   key=lambda x:
                                   (x[0][0], x[0][1] or "", x[0][2])):
        if any(rel_path.startswith(p) for p in _EXCLUDED_PATH_PREFIXES):
            continue

        if os.path.normpath(rel_path) == _UNITTEST_WRAPPER_FILE:
            errors.append(
                "DIRECT UNITTEST WRAPPER ENTRY: {}{}::{}\n"
                "  Register unit tests via 'unittest/...' entries instead "
                "of targeting {} directly.\n{}".format(
                    rel_path,
                    f"::{class_name}" if class_name else "",
                    func_name,
                    _UNITTEST_WRAPPER_FILE,
                    "\n".join(f"  -> {r}" for r in refs[:3]),
                ))
            continue

        is_waive_only = (rel_path, class_name, func_name,
                         param_id) not in active_entries
        abs_path = _resolve_path(rel_path, test_base_dir)

        if abs_path is None:
            # Always flag missing files — a waive for a deleted file is stale.
            errors.append("FILE NOT FOUND: {}{}\n{}".format(
                rel_path,
                " (waive-only — stale waive?)" if is_waive_only else "",
                "\n".join(f"  -> {r}" for r in refs[:3])))
            continue

        if abs_path not in ast_cache:
            ast_cache[abs_path] = build_ast_index(abs_path)

        classes, top_level, top_level_nodes, class_method_nodes, module_consts = (
            ast_cache[abs_path])
        if classes is None:
            errors.append(f"PARSE ERROR: {rel_path}")
            continue

        func_node = None

        if class_name:
            if class_name not in classes:
                # Always flag missing classes — a waive for a deleted class is stale.
                errors.append("CLASS NOT FOUND: {}::{}{}\n{}".format(
                    rel_path, class_name,
                    " (waive-only — stale waive?)" if is_waive_only else "",
                    "\n".join(f"  -> {r}" for r in refs[:3])))
                continue
            direct_methods = classes[class_name]["methods"]
            if func_name not in direct_methods and not _matches_parameterized(
                    func_name, direct_methods):
                _ensure_dir_indexed(abs_path, ast_cache)
                if not _has_method(class_name, func_name, ast_cache, set()):
                    errors.append("METHOD NOT FOUND: {}::{}::{}{}\n{}".format(
                        rel_path, class_name, func_name,
                        " (waive-only — stale waive?)" if is_waive_only else "",
                        "\n".join(f"  -> {r}" for r in refs[:3])))
                    continue
            func_node = class_method_nodes.get(class_name, {}).get(func_name)
        else:
            if func_name not in top_level and func_name not in classes:
                # Always flag missing functions — a waive for a deleted function is stale.
                errors.append("FUNCTION NOT FOUND: {}::{}{}\n{}".format(
                    rel_path, func_name,
                    " (waive-only — stale waive?)" if is_waive_only else "",
                    "\n".join(f"  -> {r}" for r in refs[:3])))
                continue
            if (func_name not in top_level and func_name in classes
                    and param_id is not None):
                errors.append(
                    "CLASS USED WITHOUT METHOD: {}::{}\n"
                    "  Entry has param_id '{}' but no method specified\n{}".
                    format(rel_path, func_name, param_id,
                           "\n".join(f"  -> {r}" for r in refs[:3])))
                continue
            func_node = top_level_nodes.get(func_name)

        if param_id and func_node:
            class_decs = (classes[class_name]["decorators"]
                          if class_name and class_name in classes else None)
            valid_ids = _compute_valid_param_ids(func_node, class_decs,
                                                 module_consts)
            if valid_ids is not None and len(valid_ids) > 0:
                if param_id not in valid_ids:
                    errors.append("INVALID PARAMETRIZE ID: {}{}::{}\n"
                                  "  ID '{}' not in valid IDs: {}\n{}".format(
                                      rel_path,
                                      f"::{class_name}" if class_name else "",
                                      func_name,
                                      param_id,
                                      sorted(valid_ids)[:8],
                                      "\n".join(f"  -> {r}" for r in refs[:3]),
                                  ))
                    if not is_waive_only:
                        rejected_param.append(
                            (rel_path, class_name, func_name, param_id))
                elif not is_waive_only:
                    accepted_param.append(
                        (rel_path, class_name, func_name, param_id))
            elif not is_waive_only:
                # Active entry whose ID we could not resolve statically. Record
                # it for the sweep/gate rather than silently passing it (which
                # is the coverage the runtime `pytest --co` stage uniquely had).
                reason = _classify_unverifiable(func_node, class_decs,
                                                module_consts)
                unverifiable.append(
                    (rel_path, class_name, func_name, param_id, reason, refs))

        if is_waive_only and not rel_path.startswith("unittest/"):
            param_suffix = f"[{param_id}]" if param_id else ""
            errors.append(
                "WAIVE NOT IN ACTIVE TEST LISTS: {}{}::{}{}\n{}".format(
                    rel_path,
                    f"::{class_name}" if class_name else "",
                    func_name,
                    param_suffix,
                    "\n".join(f"  -> {r}" for r in refs[:3]),
                ))

    return errors, unverifiable, accepted_param, rejected_param


def _format_unverifiable(unverifiable: list[tuple]) -> list[str]:
    """Render unverifiable entries as sorted, one-per-line report strings."""
    lines = []
    for rel_path, class_name, func_name, param_id, reason, refs in sorted(
            unverifiable, key=lambda x: (x[4], x[0], x[1] or "", x[2])):
        cls = f"::{class_name}" if class_name else ""
        ref = refs[0] if refs else "?"
        lines.append(
            f"{rel_path}{cls}::{func_name}[{param_id}]  # {reason}  ({ref})")
    return lines


def write_unverifiable_report(unverifiable: list[tuple], dest: str) -> None:
    """Write the unverifiable-param-id report to ``dest`` ('-' means stdout)."""
    lines = _format_unverifiable(unverifiable)
    # Group counts by reason for a quick triage summary at the top.
    by_reason = defaultdict(int)
    for *_, reason, _refs in unverifiable:
        by_reason[reason] += 1
    header = [f"# {len(unverifiable)} unverifiable param IDs by reason:"]
    header += [
        f"#   {count:5d}  {reason}"
        for reason, count in sorted(by_reason.items(), key=lambda x: -x[1])
    ]
    body = "\n".join(header + [""] + lines) + "\n"
    if dest == "-":
        print(body)
    else:
        with open(dest, "w", encoding="utf-8") as f:
            f.write(body)
        print(f"Wrote {len(unverifiable)} unverifiable entries to {dest}")


# =============================================================================
# validate <-> collection parity
# =============================================================================


def _format_entry_tuple(entry: _EntryTuple) -> str:
    """Render an (rel_path, class, func, param_id) tuple as a test node id."""
    rel_path, class_name, func_name, param_id = entry
    cls = f"::{class_name}" if class_name else ""
    param = f"[{param_id}]" if param_id else ""
    return f"{rel_path}{cls}::{func_name}{param}"


def _entry_sort_key(entry: _EntryTuple) -> tuple[str, str, str, str]:
    rel_path, class_name, func_name, param_id = entry
    return (rel_path, class_name or "", func_name, param_id or "")


def load_collectable_entries(llm_src: str) -> set[_EntryTuple] | None:
    """Return the entry tuples the runtime stage proved collectable, or None.

    Reads the l0_test.txt / qa_test.txt lists written by verify_l0_test_lists /
    verify_qa_test_lists. Those files are emitted only after `pytest --co`
    confirmed every listed id collects, so a tuple's presence here means pytest
    can collect it. Both these lines and the validator's entries are parsed by
    the same parse_test_entry, so the tuple forms are directly comparable.

    Returns None if neither list exists (parity cannot be computed without the
    runtime lists, e.g. --validate --parity run without --l0/--qa).
    """
    collectable = set()
    found_any = False
    for name in ("l0_test.txt", "qa_test.txt"):
        path = os.path.join(llm_src, name)
        if not os.path.isfile(path):
            continue
        found_any = True
        with open(path, encoding="utf-8") as f:
            for line in f:
                entry = parse_test_entry(line)
                if entry is None or entry[0] == "MALFORMED":
                    continue
                collectable.add(entry)
    return collectable if found_any else None


def compute_parity(
    accepted: list[_EntryTuple],
    rejected: list[_EntryTuple],
    collectable: set[_EntryTuple],
) -> tuple[list[_EntryTuple], list[_EntryTuple]]:
    """Pure set logic for the validate <-> collection parity check.

    Args:
        accepted: entry tuples whose parametrize ID the static resolver
            positively verified (param_id in valid_ids).
        rejected: entry tuples the static resolver rejected (INVALID PARAMETRIZE
            ID).
        collectable: set of entry tuples pytest proved collectable.

    Returns (false_confidence, false_alarm):
        false_confidence: accepted entries that are NOT collectable -- the fast
            check passed something the runtime stage would reject. This is the
            gate-worthy class (violates accepted subset-of collectable).
        false_alarm: rejected entries that ARE collectable -- the resolver was
            wrong to reject; report to tighten it, but not fatal.
    """
    false_confidence = sorted((t for t in accepted if t not in collectable),
                              key=_entry_sort_key)
    false_alarm = sorted((t for t in rejected if t in collectable),
                         key=_entry_sort_key)
    return false_confidence, false_alarm


# =============================================================================
# L0 / QA / Waive verification (runtime pytest --co with bindings collection stub)
# =============================================================================


def install_python_dependencies(llm_src: str) -> None:
    """Install collection dependencies without TRT-LLM binaries."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements-dev.txt"],
        cwd=llm_src,
        check=True,
    )


def _validate_test_db_condition(condition: dict, location: str) -> None:
    for field in ("terms", "ranges", "wildcards"):
        value = condition.get(field)
        # The scheduler normalizes empty filters away.
        if not value:
            continue
        if not isinstance(value, dict):
            raise ValueError(f"{location}.{field} must be a mapping")
        if field == "ranges":
            for term, limits in value.items():
                if not isinstance(limits, dict):
                    raise ValueError(
                        f"{location}.ranges.{term} must be a mapping")

    for field in ("match_any", "match_none"):
        if field not in condition:
            continue
        value = condition[field]
        if field == "match_none" and not value:
            continue
        if not isinstance(value, list):
            raise ValueError(f"{location}.{field} must be a list of mappings")
        for index, child in enumerate(value):
            child_location = f"{location}.{field}[{index}]"
            if not isinstance(child, dict):
                raise ValueError(f"{child_location} must be a mapping")
            _validate_test_db_condition(child, child_location)


def list_test_db_names(test_db_path: str) -> list[str]:
    """Return every test entry in test-db/*.yml, across all stages and conditions.

    Perf lists other than perf_sanity are skipped: their tests are generated
    dynamically.

    Raises ValueError on input the test-db scheduler rejects: duplicate mapping
    keys, a missing or unsupported version, a context defined in more than one
    file, a context or block of the wrong type, or a block without a
    'condition' mapping or a 'tests' list, including malformed nested filters.
    """
    # Imported here so --validate runs without PyYAML (pre-commit uses system python).
    import yaml

    class _UniqueKeyLoader(yaml.SafeLoader):

        def __init__(self, stream) -> None:
            super().__init__(stream)
            self._checked_mappings = set()

        def flatten_mapping(self, node: yaml.MappingNode) -> None:
            # Check explicit keys before merges introduce legal overrides.
            if node not in self._checked_mappings:
                seen = set()
                for key_node, _ in node.value:
                    key = ("<<" if key_node.tag == "tag:yaml.org,2002:merge"
                           else self.construct_object(key_node))
                    if key in seen:
                        raise ValueError(
                            f"duplicate key {key!r} at line {key_node.start_mark.line + 1}"
                        )
                    seen.add(key)
                self._checked_mappings.add(node)
            super().flatten_mapping(node)

    names = set()
    context_files = {}
    for path in sorted(glob.glob(os.path.join(test_db_path, "*.yml"))):
        base = os.path.basename(path)
        if "perf" in base and "perf_sanity" not in base:
            continue
        with open(path) as f:
            try:
                data = yaml.load(f, Loader=_UniqueKeyLoader)
            except ValueError as e:
                raise ValueError(f"{path}: {e}") from None
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a mapping at the top level")
        version = data.pop("version", None)
        if version != TEST_DB_VERSION:
            raise ValueError(
                f"{path}: version must be {TEST_DB_VERSION!r}, got {version!r}")
        for context, blocks in data.items():
            if context in context_files:
                raise ValueError(f"{path}: context {context!r} is already "
                                 f"defined in {context_files[context]}")
            context_files[context] = path
            if not isinstance(blocks, list):
                raise ValueError(
                    f"{path}: context {context!r} must be a list of blocks")
            for block in blocks:
                if not isinstance(block, dict):
                    raise ValueError(
                        f"{path}: context {context!r} has a non-mapping block")
                if "condition" not in block:
                    raise ValueError(
                        f"{path}: context {context!r} has a block without 'condition'"
                    )
                if not isinstance(block["condition"], dict):
                    raise ValueError(
                        f"{path}: context {context!r} has a block whose 'condition' is not a mapping"
                    )
                _validate_test_db_condition(
                    block["condition"],
                    f"{path}: context {context!r} condition")
                if not isinstance(block.get("tests"), list):
                    raise ValueError(
                        f"{path}: context {context!r} has a block whose 'tests' is not a list"
                    )
                for t in block["tests"]:
                    entry_str = str(t)
                    if _is_direct_unittest_wrapper_entry(entry_str):
                        raise ValueError(
                            f"{path}: context {context!r} must register unit "
                            f"tests via 'unittest/...' entries rather than "
                            f"{entry_str!r}")
                    names.add(entry_str)
    return sorted(names)


def _collection_pytest_env(llm_src: str, models_root: str) -> dict[str, str]:
    """Env for stubbed ``pytest --co``: PYTHONPATH + bindings stub flags."""
    existing = os.environ.get("PYTHONPATH", "")
    pythonpath = os.pathsep.join(p for p in (llm_src, existing) if p)
    return {
        **os.environ,
        "PYTHONPATH": pythonpath,
        "TRT_LLM_NO_LIB_INIT": "1",
        # Override any caller LLM_MODELS_ROOT. Collection only interpolates the
        # path into class-body constants; an empty directory keeps the models
        # NFS share off the collection host.
        "LLM_MODELS_ROOT": models_root,
    }


def _run_collection_pytest(llm_src: str, test_list: str) -> None:
    """Run stubbed pytest collection with a one-shot diagnostic traceback."""
    defs_dir = os.path.join(llm_src, "tests", "integration", "defs")
    with tempfile.TemporaryDirectory(
            prefix="trtllm-collection-models-root-") as models_root:
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-c",
                "import faulthandler, runpy; "
                "faulthandler.dump_traceback_later("
                f"{_COLLECTION_TRACEBACK_DELAY_SECONDS}, repeat=False, exit=False); "
                "runpy.run_module('pytest', run_name='__main__')",
                "-p",
                "stubify_bindings",
                f"--test-list={test_list}",
                f"--output-dir={llm_src}",
                "-s",
                "--co",
                "-q",
            ],
            check=True,
            cwd=defs_dir,
            env=_collection_pytest_env(llm_src, models_root),
        )


def verify_l0_test_lists(llm_src):
    test_db_path = f"{llm_src}/tests/integration/test_lists/test-db"
    test_list = f"{llm_src}/l0_test.txt"

    # Remove the duplicated test names
    cleaned_lines = set()
    for line in list_test_db_names(test_db_path):
        # Remove markers and rest of the line if present
        cleaned_line = line.strip()

        # Handle ISOLATION marker removal (including comma patterns)
        if 'ISOLATION,' in cleaned_line:
            # Case: "ISOLATION,OTHER_MARKER" -> remove "ISOLATION,"
            cleaned_line = cleaned_line.replace('ISOLATION,', '').strip()
        elif ',ISOLATION' in cleaned_line:
            # Case: "OTHER_MARKER,ISOLATION" -> remove ",ISOLATION"
            cleaned_line = cleaned_line.replace(',ISOLATION', '').strip()
        elif ' ISOLATION' in cleaned_line:
            # Case: standalone "ISOLATION" -> remove " ISOLATION"
            cleaned_line = cleaned_line.replace(' ISOLATION', '').strip()

        # Handle other markers (like TIMEOUT) - remove marker and everything after it
        for marker in MARKER_LIST_IN_TEST:
            if marker in cleaned_line and marker != " ISOLATION":
                cleaned_line = cleaned_line.split(marker, 1)[0].strip()
                break

        if cleaned_line:
            cleaned_lines.add(cleaned_line)

    with open(test_list, "w") as f:
        f.writelines(f"{line}\n" for line in sorted(cleaned_lines))

    _run_collection_pytest(llm_src, test_list)


def verify_qa_test_lists(llm_src):
    test_qa_path = f"{llm_src}/tests/integration/test_lists/qa"
    # Start from a clean qa_test.txt so a stale file left by an earlier run
    # (this opens it in append mode below) can't inject entries an older
    # checkout collected into the current parity comparison.
    try:
        os.remove(f"{llm_src}/qa_test.txt")
    except OSError:
        pass
    # Skip top-level performance lists, whose tests are generated dynamically.
    top_level_lists = glob.glob(f"{test_qa_path}/*.txt") + glob.glob(
        f"{test_qa_path}/*.yml")
    test_def_files = sorted(
        [
            path
            for path in top_level_lists if "perf" not in os.path.basename(path)
        ] + glob.glob(f"{test_qa_path}/functional/**/*.txt", recursive=True) +
        glob.glob(f"{test_qa_path}/functional/**/*.yml", recursive=True))
    with tempfile.TemporaryDirectory(
            prefix="trtllm-qa-lists-") as text_lists_dir:
        for test_def_file in test_def_files:
            with open(test_def_file, "r") as test_file:
                if test_def_file.endswith(".yml"):
                    import yaml

                    data = yaml.safe_load(test_file)
                    group_key = Path(test_def_file).stem
                    if isinstance(data, dict) and isinstance(
                            data.get("tests"), list):
                        entries = data["tests"]
                        valid = all(
                            isinstance(entry, dict)
                            and isinstance(entry.get("case"), str)
                            for entry in entries)
                        lines = [entry["case"]
                                 for entry in entries] if valid else None
                    elif isinstance(data, dict) and isinstance(
                            data.get(group_key), list):
                        groups = data[group_key]
                        valid = all(
                            isinstance(group, dict)
                            and isinstance(group.get("tests"), list) and all(
                                isinstance(case, str)
                                for case in group["tests"]) for group in groups)
                        lines = ([
                            case for group in groups for case in group["tests"]
                        ] if valid else None)
                    else:
                        lines = None
                    if lines is None:
                        raise ValueError(
                            f"Invalid QA test list {test_def_file}: "
                            "expected a mapping with a 'tests' list of case entries "
                            f"or a '{group_key}' list of test groups")
                    lines = [
                        line for line in lines
                        if not line.startswith(_EXCLUDED_PATH_PREFIXES)
                    ]
                    if not lines:
                        continue
                    collection_list = os.path.join(
                        text_lists_dir,
                        Path(test_def_file).stem + ".txt")
                    with open(collection_list, "w") as converted:
                        converted.write("\n".join(lines) + "\n")
                else:
                    lines = test_file.readlines()
                    collection_list = test_def_file
            for line in lines:
                if _is_direct_unittest_wrapper_entry(line):
                    raise ValueError(
                        f"Invalid QA test list {test_def_file}: register unit "
                        f"tests via 'unittest/...' entries rather than "
                        f"{line.strip()!r}")
            _run_collection_pytest(llm_src, collection_list)
            with open(f"{llm_src}/qa_test.txt", "a") as f:
                for line in lines:
                    # Remove 'TIMEOUT' marker and strip spaces.
                    cleaned_line = line.split(" TIMEOUT ", 1)[0].strip()
                    if cleaned_line and not cleaned_line.startswith("#"):
                        f.write(f"{cleaned_line}\n")


def check_waive_duplicates(llm_src):
    """Check for duplicate entries in waives.txt and write report."""
    waives_list_path = f"{llm_src}/tests/integration/test_lists/waives.txt"
    dup_cases_record = f"{llm_src}/dup_cases.txt"

    # Track all occurrences: processed_line -> [(line_no, original_line), ...]
    dedup_lines = {}

    with open(waives_list_path, "r") as f:
        lines = f.readlines()

    for line_no, line in enumerate(lines, 1):
        original_line = line.strip()
        line = line.strip()

        if not line:
            continue

        # Check for SKIP marker in waives.txt and split by the first occurrence
        line = line.split(" SKIP", 1)[0].strip()

        # Track all occurrences of each processed line
        if line in dedup_lines:
            dedup_lines[line].append((line_no, original_line))
        else:
            dedup_lines[line] = [(line_no, original_line)]

    # Write duplicate report after processing all lines
    for processed_line, occurrences in dedup_lines.items():
        if len(occurrences) > 1:
            with open(dup_cases_record, "a") as f:
                f.write(
                    f"Duplicate waive records found for '{processed_line}' ({len(occurrences)} occurrences):\n"
                )
                for i, (line_no, original_line) in enumerate(occurrences, 1):
                    f.write(
                        f"  Occurrence {i} at line {line_no}: '{original_line}'\n"
                    )
                f.write(f"\n")


def verify_waive_list(llm_src, args):
    waives_list_path = f"{llm_src}/tests/integration/test_lists/waives.txt"
    non_existent_cases_record = f"{llm_src}/nonexits_cases.json"

    processed_lines = set()
    with open(waives_list_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()

        if not line:
            continue

        # Skip Perf tests due to they are dynamically generated
        if "perf/test_perf.py" in line:
            continue

        # Check for SKIP marker in waives.txt and split by the first occurrence
        line = line.split(" SKIP", 1)[0].strip()

        # If the line starts with 'full:', process it
        if line.startswith("full:"):
            line = line.split("/", 1)[1].lstrip("/")

        if _is_direct_unittest_wrapper_entry(line):
            raise ValueError(
                f"{waives_list_path}: waive unit tests via 'unittest/...' "
                f"entries rather than {line!r}")

        # Skip unittests due to we don't need to have an entry in test-db yml
        if line.startswith("unittest/"):
            continue

        # Check waived cases also in l0_text.txt and qa_text.txt
        found_in_l0_qa = False
        if args.l0:
            with open(f"{llm_src}/l0_test.txt", "r") as f:
                l0_lines = f.readlines()
                for l0_line in l0_lines:
                    if line == l0_line.strip():
                        found_in_l0_qa = True
                        break
        if args.qa:
            with open(f"{llm_src}/qa_test.txt", "r") as f:
                qa_lines = f.readlines()
                for qa_line in qa_lines:
                    if line == qa_line.strip():
                        found_in_l0_qa = True
                        break
        if not found_in_l0_qa:
            with open(non_existent_cases_record, "a") as f:
                f.write(
                    f"Non-existent test name in l0 or qa list found in waives.txt: {line}\n"
                )

        processed_lines.add(line)

    # Write the processed lines to a tmp file
    tmp_waives_file = f"{llm_src}/processed_waive_list.txt"
    with open(tmp_waives_file, "w") as f:
        f.writelines(f"{line}\n" for line in sorted(processed_lines))

    _run_collection_pytest(llm_src, tmp_waives_file)


def main():
    parser = argparse.ArgumentParser(
        description="Check test lists for L0 and QA.")
    parser.add_argument("--l0",
                        action="store_true",
                        help="Enable L0 test list verification.")
    parser.add_argument("--qa",
                        action="store_true",
                        help="Enable QA test list verification.")
    parser.add_argument("--waive",
                        action="store_true",
                        help="Enable test list verification for waive file.")
    parser.add_argument(
        "--check-duplicate-waives",
        action="store_true",
        help="Enable duplicate check in waives.txt (fails if duplicates found)."
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help=
        "Run AST-based validation of test list entries against source files.")
    parser.add_argument(
        "--test-lists-dir",
        default=_DEFAULT_TEST_LISTS_DIR,
        help=
        f"Test lists directory for --validate (default: {_DEFAULT_TEST_LISTS_DIR})",
    )
    parser.add_argument(
        "--test-base-dir",
        default=_DEFAULT_TEST_BASE_DIR,
        help=
        f"Base directory for test source files for --validate (default: {_DEFAULT_TEST_BASE_DIR})",
    )
    parser.add_argument(
        "--report-unverifiable",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="With --validate: write active entries whose parametrize IDs "
        "cannot be checked statically to PATH (default: stdout). For sweeping.",
    )
    parser.add_argument(
        "--strict-param-ids",
        action="store_true",
        help="With --validate: fail if any active entry has an unverifiable "
        "parametrize ID. Off by default (sweep first, then gate).",
    )
    parser.add_argument(
        "--parity",
        action="store_true",
        help="With --validate (run alongside --l0/--qa): fail if any "
        "statically-verified parametrize ID is not collectable by pytest, i.e. "
        "assert validate-accepts is a subset of collectable. Catches resolver "
        "soundness bugs and stale entries.",
    )
    args = parser.parse_args()
    # Parity needs a fresh validation run (for the accepted/rejected buckets) and
    # a fresh collectable list. Reject invocations that would otherwise compare
    # against empty results or stale l0_test.txt / qa_test.txt artifacts.
    if args.parity and not args.validate:
        parser.error("--parity requires --validate")
    if args.parity and not (args.l0 or args.qa):
        parser.error("--parity requires --l0 or --qa in the same invocation")
    script_dir = os.path.dirname(os.path.realpath(__file__))
    llm_src = os.path.abspath(os.path.join(script_dir, "../"))

    if args.l0 or args.qa or args.waive:
        install_python_dependencies(llm_src)

    pass_flag = True
    # Verify L0 test lists
    if args.l0:
        print("-----------Starting L0 test list verification...-----------",
              flush=True)
        verify_l0_test_lists(llm_src)
    else:
        print("-----------Skipping L0 test list verification.-----------",
              flush=True)

    # Verify QA test lists
    if args.qa:
        print("-----------Starting QA test list verification...-----------",
              flush=True)
        verify_qa_test_lists(llm_src)
    else:
        print("-----------Skipping QA test list verification.-----------",
              flush=True)

    # Verify waive test lists
    if args.waive:
        print("-----------Starting waive list verification...-----------",
              flush=True)
        verify_waive_list(llm_src, args)
    else:
        print("-----------Skipping waive list verification.-----------",
              flush=True)

    # Check for duplicates in waives.txt if requested
    if args.check_duplicate_waives:
        print("-----------Checking for duplicates in waives.txt...-----------",
              flush=True)
        check_waive_duplicates(llm_src)

    if (args.l0 or args.qa or args.waive) and not args.validate:
        wrapper_errors = _validate_unittest_wrapper_source(
            os.path.join(llm_src, _DEFAULT_TEST_BASE_DIR))
        wrapper_errors.extend(
            _validate_unittest_worker_rows(
                os.path.join(llm_src, _DEFAULT_TEST_LISTS_DIR),
                os.path.join(llm_src, _DEFAULT_TEST_BASE_DIR)))
        if wrapper_errors:
            for err in wrapper_errors:
                print(err, file=sys.stderr)
            pass_flag = False

    # AST-based validation (no pytest or model weights needed)
    if args.validate:
        print("-----------Starting AST test list validation...-----------",
              flush=True)
        errors, unverifiable, accepted_param, rejected_param = (
            validate_test_lists(args.test_lists_dir, args.test_base_dir))
        if errors:
            print(f"Found {len(errors)} validation error(s):\n",
                  file=sys.stderr)
            for err in errors:
                print(err, file=sys.stderr)
                print(file=sys.stderr)
            pass_flag = False
        else:
            entries, _ = collect_entries(args.test_lists_dir)
            print(f"OK: {len(entries)} unique test entries validated.")

        # Instrumentation: active entries whose parametrize IDs cannot be
        # checked statically. Informational (non-fatal) unless --strict-param-ids.
        # Write the report whenever requested, even when empty, so automation
        # can tell an empty result from a missing report file.
        if args.report_unverifiable is not None:
            write_unverifiable_report(unverifiable, args.report_unverifiable)

        if unverifiable:
            print(
                f"UNVERIFIABLE: {len(unverifiable)} active entr"
                f"{'y has' if len(unverifiable) == 1 else 'ies have'} "
                f"parametrize IDs that cannot be checked statically "
                f"(runtime-computed argvalues/ids).",
                file=sys.stderr)
            if args.report_unverifiable is None:
                print("  Re-run with --report-unverifiable to list them.",
                      file=sys.stderr)
            if args.strict_param_ids:
                print(
                    "  --strict-param-ids is set: treating unverifiable "
                    "entries as errors.",
                    file=sys.stderr)
                pass_flag = False

        # Parity: cross-check the statically-verified param IDs against the ids
        # the runtime stage proved collectable (l0_test.txt / qa_test.txt). Only
        # meaningful when those lists were generated in this run (--l0/--qa).
        if args.parity:
            collectable = load_collectable_entries(llm_src)
            if collectable is None:
                print(
                    "PARITY: skipped -- no l0_test.txt/qa_test.txt found "
                    "(run --parity alongside --l0/--qa).",
                    file=sys.stderr)
            else:
                false_confidence, false_alarm = compute_parity(
                    accepted_param, rejected_param, collectable)
                if false_alarm:
                    n = len(false_alarm)
                    print(
                        f"PARITY false alarm: {n} "
                        f"{'entry' if n == 1 else 'entries'} rejected by "
                        f"--validate but collectable by pytest (resolver too "
                        f"strict -- please report to tighten it):",
                        file=sys.stderr)
                    for entry in false_alarm:
                        print(f"  {_format_entry_tuple(entry)}",
                              file=sys.stderr)
                if false_confidence:
                    n = len(false_confidence)
                    print(
                        f"PARITY VIOLATION: {n} "
                        f"{'entry' if n == 1 else 'entries'} passed --validate "
                        f"but pytest cannot collect (stale entry or resolver "
                        f"soundness bug):",
                        file=sys.stderr)
                    for entry in false_confidence:
                        print(f"  {_format_entry_tuple(entry)}",
                              file=sys.stderr)
                    pass_flag = False
                if not false_confidence and not false_alarm:
                    print(f"PARITY OK: {len(accepted_param)} "
                          f"statically-verified param IDs all collectable.")

    invalid_json_file = os.path.join(llm_src, "invalid_tests.json")
    if os.path.isfile(invalid_json_file) and os.path.getsize(
            invalid_json_file) > 0:
        print("Invalid cases:")
        with open(invalid_json_file, "r") as f:
            print(f.read())
        print("Invalid test names found, please correct them first!!!\n")
        pass_flag = False

    duplicate_cases_file = os.path.join(llm_src, "dup_cases.txt")
    if os.path.isfile(duplicate_cases_file) and os.path.getsize(
            duplicate_cases_file) > 0:
        print("Duplicate cases found:")
        with open(duplicate_cases_file, "r") as f:
            print(f.read())
        print(
            "Duplicate test names found in waives.txt, please delete one or combine them first!!!\n"
        )
        if args.check_duplicate_waives:
            pass_flag = False

    non_existent_cases_file = os.path.join(llm_src, "nonexits_cases.json")
    if os.path.isfile(non_existent_cases_file) and os.path.getsize(
            non_existent_cases_file) > 0:
        print("Non-existent cases found in waives.txt:")
        with open(non_existent_cases_file, "r") as f:
            print(f.read())
        print(
            "Non-unit test test name in waives.txt but not in l0 test list or qa list, please delete them first!!!\n"
        )
        pass_flag = False

    if not pass_flag:
        exit(1)


if __name__ == "__main__":
    main()
