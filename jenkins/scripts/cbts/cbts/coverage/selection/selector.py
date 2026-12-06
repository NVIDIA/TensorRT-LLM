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
"""Coverage-based selection: changed Python files -> per-stage impacted/skippable sets."""

from __future__ import annotations

import ast
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from cbts.blocks import ALWAYS_RUN_STAGE_PREFIX
from cbts.coverage.selection.native_change_analysis import is_native_path
from cbts.coverage.selection.native_selection import (
    DEFAULT_NATIVE_MODE,
    NATIVE_OFF,
    UNCHANGED_SINCE_DB,
    NativeCaps,
    NativeFileImpact,
    NativeSelectionMixin,
    default_no_data_policy,
)
from cbts.coverage.selection.pytest_change_analysis import PytestImpactIndex
from cbts.coverage.selection.python_change_analysis import (
    ImportTarget,
    PythonChangeFacts,
    analyze_python_changes,
    import_executed_qualnames,
    import_time_qualnames,
    local_call_graph,
    qualnames_for_lines,
)
from cbts.coverage.selection.touch_db import (
    _LAUNCH_MARKERS,
    _MIN_FUNCS,
    _UNTRUSTED_STAGE_MARKERS,
    _WORKER_SENTINEL,
    TouchDB,
    canon,
    split_stage,
    stage_family,
    unwrap_unittest,
)
from cbts.repository_reference import RepositoryReferenceIndex
from cbts.rules._helpers import (
    iter_diff_deleted_post_lines,
    iter_diff_post_line_numbers,
    reconstruct_diff_pre_image,
)


@dataclass
class CoverageResult:
    """Per-stage-family coverage decision over a set of residual Python files."""

    ok: bool
    reason: str
    # keyed by stage family (shard suffix stripped); see `touch_db.stage_family`
    impacted: dict[str, set[str]] = field(default_factory=dict)
    skippable: dict[str, set[str]] = field(default_factory=dict)
    n_untrusted: int = 0
    # functions with no DB rows (new/uninstrumented); bounded per `no_data_policy`
    no_data_funcs: list[str] = field(default_factory=list)
    # functions with no rows whose statically complete local callers provide the bound
    caller_bounded_funcs: list[str] = field(default_factory=list)
    # residual file the forge API returned no patch for (binary / rename / oversized); declines
    no_diff_files: list[str] = field(default_factory=list)
    native_files: dict[str, NativeFileImpact] = field(default_factory=dict)


# Fallback for a changed function with no DB rows: whole file / non-import functions / importers / nothing.
NO_DATA_POLICIES = ("file", "functions", "importers", "ignore")
DEFAULT_NO_DATA_POLICY = "file"


class CoverageSelector(NativeSelectionMixin):
    def __init__(
        self,
        db: TouchDB,
        repo_root: Path,
        *,
        worker_sentinel: str = _WORKER_SENTINEL,
        launch_markers: tuple[tuple[str, str], ...] = _LAUNCH_MARKERS,
        min_funcs: int = _MIN_FUNCS,
        untrusted_stage_markers: tuple[str, ...] = _UNTRUSTED_STAGE_MARKERS,
        no_data_policy: str | None = None,
        native_mode: str = DEFAULT_NATIVE_MODE,
        collection_commit: str | None = None,
        native_index=None,
        python_bridge=None,
        caps: NativeCaps | None = None,
        read_source: Callable[[str], str | None] | None = None,
        external_references: Callable[[str, set[str]], set[str]] | None = None,
        external_reference_paths: Callable[[str, set[str]], dict[str, set[str]]] | None = None,
    ) -> None:
        self.db = db
        self.repo_root = Path(repo_root)
        self._worker_sentinel = worker_sentinel
        self._launch_markers = launch_markers
        self._min_funcs = min_funcs
        self._untrusted_stage_markers = untrusted_stage_markers
        self._no_data_policy = no_data_policy or default_no_data_policy(native_mode)
        # Defaults to the checkout; callers explaining a past commit inject their own.
        self._read_source = read_source or self._read_head
        self._init_native(
            native_mode=native_mode,
            collection_commit=collection_commit,
            native_index=native_index,
            python_bridge=python_bridge,
            caps=caps,
        )
        if external_references is None and external_reference_paths is None:
            reference_index = RepositoryReferenceIndex(self.repo_root)
            self._external_references = reference_index.external_references
            self._external_reference_paths = reference_index.external_reference_paths
        else:
            self._external_references = external_references
            self._external_reference_paths = external_reference_paths
        self._pytest_impact = PytestImpactIndex(self.repo_root)
        self._untrusted: set[str] | None = None

    def untrusted_tests(self) -> set[str]:
        """Stage-prefixed tests with incomplete-looking capture (cached, DB-wide)."""
        if self._untrusted is None:
            self._untrusted = self.db.untrusted_tests(
                self._worker_sentinel,
                self._launch_markers,
                self._min_funcs,
                self._untrusted_stage_markers,
            )
        return self._untrusted

    def untrusted_families(self) -> set[str]:
        """`untrusted_tests()` re-keyed to `<stage family>/<nodeid>`; any shard taints the family."""
        out: set[str] = set()
        for test in self.untrusted_tests():
            stage, nodeid = split_stage(test)
            if stage:
                out.add(f"{stage_family(stage)}/{nodeid}")
        return out

    def _impacted_tests(
        self,
        residual_files: list[str],
        diffs: dict[str, str],
        selection_diffs: dict[str, str] | None = None,
    ) -> tuple[set[str], list[str], list[str], list[str], str | None]:
        """Return impacted tests, diagnostics, and an optional decline reason."""
        impacted: set[str] = set()
        no_data: set[str] = set()
        caller_bounded: set[str] = set()
        no_diff: list[str] = []
        for path in residual_files:
            cf = canon(path)
            diff = diffs.get(path) or ""
            source = self._read_source(path)
            if not diff.strip() or source is None:
                # Patch omitted (binary / renamed / oversized): the changed scope is unknown.
                no_diff.append(path)
                return (
                    impacted,
                    sorted(no_data),
                    sorted(caller_bounded),
                    no_diff,
                    f"no usable diff: {path}",
                )
            selection_diff = (
                selection_diffs.get(path, diff) if selection_diffs is not None else diff
            )
            lines = iter_diff_post_line_numbers(selection_diff)
            qualnames, ok = qualnames_for_lines(source, lines)
            if not ok:
                return (
                    impacted,
                    sorted(no_data),
                    sorted(caller_bounded),
                    no_diff,
                    f"unparsable source: {path}",
                )
            if not lines:
                continue  # selection diff has no remaining executable edits
            import_executed = import_executed_qualnames(source)
            dependencies = analyze_python_changes(
                source,
                lines,
                iter_diff_deleted_post_lines(selection_diff),
                pre_source=reconstruct_diff_pre_image(source, diff),
            )
            pytest_reason = self._pytest_impact.decline_reason(
                path,
                source,
                qualnames | dependencies.changed_bindings,
                pre_source=reconstruct_diff_pre_image(source, diff),
            )
            if pytest_reason:
                return (
                    impacted,
                    sorted(no_data),
                    sorted(caller_bounded),
                    no_diff,
                    pytest_reason,
                )
            if dependencies.new_class_bindings:
                # Every method of an added data class is reached through a
                # consumer of that new class binding. Its declaration has no
                # old rows; resolve the class and its methods through those
                # consumers together with the other module-level changes.
                qualnames = {
                    qualname
                    for qualname in qualnames
                    if not any(
                        qualname == name or qualname.startswith(name + ".")
                        for name in dependencies.new_class_bindings
                    )
                } | {"<module>"}
            import_resolved = False
            for qualname in sorted(qualnames):  # sorted -> deterministic no_data order
                if qualname in import_executed:
                    if dependencies.limitation:
                        why = (
                            f"import-executed change, no sound bound: {path}::{qualname} "
                            f"({dependencies.limitation})"
                        )
                        return (
                            impacted,
                            sorted(no_data),
                            sorted(caller_bounded),
                            no_diff,
                            why,
                        )
                    if not import_resolved:
                        target_tests, target_limitation = self._import_target_impact(
                            cf,
                            dependencies.old_import_targets,
                            dependencies.new_import_targets,
                        )
                        if target_limitation:
                            why = (
                                f"import-executed change, no sound bound: {path}::{qualname} "
                                f"({target_limitation})"
                            )
                            return (
                                impacted,
                                sorted(no_data),
                                sorted(caller_bounded),
                                no_diff,
                                why,
                            )
                        impacted |= target_tests
                        # Bound new imports and functions through their targets
                        # and consumers. New class names also retain the external
                        # reference check, including reflective module consumers.
                        checked_bindings = (
                            dependencies.changed_bindings
                            - dependencies.new_import_bindings
                            - (
                                dependencies.new_declaration_bindings
                                - dependencies.new_class_bindings
                            )
                        )
                        external_paths: dict[str, set[str]] = {}
                        if self._external_reference_paths is not None:
                            external_paths = self._external_reference_paths(cf, checked_bindings)
                            external = set(external_paths)
                        elif self._external_references is not None:
                            external = self._external_references(cf, checked_bindings)
                        else:
                            external = set()
                        if external:
                            external_tests, limitation = self._external_test_impact(external_paths)
                            if limitation:
                                why = (
                                    "import-executed change has external binding "
                                    f"reference(s): {path}::{', '.join(sorted(external))} "
                                    f"({limitation})"
                                )
                                return (
                                    impacted,
                                    sorted(no_data),
                                    sorted(caller_bounded),
                                    no_diff,
                                    why,
                                )
                            impacted |= external_tests
                        for consumer in sorted(dependencies.binding_consumers):
                            if (
                                not self.db.tests_touching_func(cf, consumer)
                                and "." not in consumer
                                and consumer not in dependencies.new_declaration_bindings
                            ):
                                consumer_paths: dict[str, set[str]] = {}
                                if self._external_reference_paths is not None:
                                    consumer_paths = self._external_reference_paths(cf, {consumer})
                                    consumer_external = set(consumer_paths)
                                else:
                                    consumer_external = self._external_reference_names(
                                        cf, {consumer}
                                    )
                                if consumer_external:
                                    external_tests, limitation = self._external_test_impact(
                                        consumer_paths
                                    )
                                    if limitation:
                                        why = (
                                            "import-derived consumer has external "
                                            f"reference(s): {path}::{consumer} "
                                            f"({limitation})"
                                        )
                                        return (
                                            impacted,
                                            sorted(no_data),
                                            sorted(caller_bounded),
                                            no_diff,
                                            why,
                                        )
                                    impacted |= external_tests
                            tests, bounded, limitation = self._qualname_impact(
                                cf,
                                consumer,
                                dependencies,
                                allow_caller_bound=True,
                                source=source,
                            )
                            if limitation:
                                return (
                                    impacted,
                                    sorted(no_data),
                                    sorted(caller_bounded),
                                    no_diff,
                                    limitation,
                                )
                            impacted |= tests
                            if not self.db.tests_touching_func(cf, consumer):
                                if self._skip_unchanged_no_row and self._unchanged_since_collection(
                                    cf, consumer, source
                                ):
                                    no_data.add(f"{cf}::{consumer}{UNCHANGED_SINCE_DB}")
                                else:
                                    no_data.add(f"{cf}::{consumer}")
                                    if bounded:
                                        caller_bounded.add(f"{cf}::{consumer}")
                        import_resolved = True
                    continue
                tests, bounded, limitation = self._qualname_impact(
                    cf,
                    qualname,
                    dependencies,
                    allow_caller_bound=(
                        qualname in dependencies.binding_consumers
                        or (
                            self.native_mode != NATIVE_OFF
                            and (not dependencies.limitation or import_resolved)
                        )
                    ),
                    source=source,
                )
                if limitation:
                    return (
                        impacted,
                        sorted(no_data),
                        sorted(caller_bounded),
                        no_diff,
                        limitation,
                    )
                impacted |= tests
                if not self.db.tests_touching_func(cf, qualname):
                    if self._skip_unchanged_no_row and self._unchanged_since_collection(
                        cf, qualname, source
                    ):
                        no_data.add(f"{cf}::{qualname}{UNCHANGED_SINCE_DB}")
                    else:
                        no_data.add(f"{cf}::{qualname}")
                        if bounded:
                            caller_bounded.add(f"{cf}::{qualname}")
        return impacted, sorted(no_data), sorted(caller_bounded), no_diff, None

    def _external_reference_names(self, path: str, names: set[str]) -> set[str]:
        """Return referenced names through either configured reference API."""
        if self._external_reference_paths is not None:
            return set(self._external_reference_paths(path, names))
        if self._external_references is not None:
            return self._external_references(path, names)
        return set()

    def _external_test_impact(self, references: dict[str, set[str]]) -> tuple[set[str], str | None]:
        """Bound external references when every path is a registered unit test."""
        paths = {path for binding_paths in references.values() for path in binding_paths}
        if not paths:
            return set(), "reference locations unavailable"

        impacted: set[str] = set()
        known = self.db.known_by_family()
        for path in sorted(paths):
            relative = path.removeprefix("tests/")
            if (
                relative == path
                or not relative.startswith("unittest/")
                or not Path(relative).name.startswith("test_")
                or not relative.endswith(".py")
            ):
                return set(), f"non-test external reference: {path}"

            matched = False
            for family, nodeids in known.items():
                for nodeid in nodeids:
                    entry = unwrap_unittest(nodeid)
                    if entry is None:
                        continue
                    if self._unittest_entry_covers(entry, relative):
                        impacted.add(f"{family}/{nodeid}")
                        matched = True
            if not matched:
                return set(), f"unregistered external test reference: {path}"
        return impacted, None

    @staticmethod
    def _unittest_entry_covers(entry: str, test_path: str) -> bool:
        """Return whether a unittest entry collects a path without excluding it."""
        try:
            tokens = shlex.split(entry)
        except ValueError:
            return False
        if not tokens or "-k" in tokens:
            return False
        entry_path = tokens[0].partition("::")[0]

        ignored: set[str] = set()
        for index, token in enumerate(tokens):
            if token.startswith("--ignore="):
                ignored.add(token.partition("=")[2])
            elif token == "--ignore" and index + 1 < len(tokens):
                ignored.add(tokens[index + 1])
        if any(test_path == path or test_path.startswith(f"{path}/") for path in ignored):
            return False

        if entry_path.endswith(".py"):
            return entry_path == test_path
        return test_path.startswith(f"{entry_path.rstrip('/')}/")

    def _import_target_impact(
        self,
        defining_path: str,
        old_targets: set[ImportTarget],
        new_targets: set[ImportTarget],
    ) -> tuple[set[str], str | None]:
        """Validate old bindings and return available tests for new functions."""
        impacted: set[str] = set()
        for target in sorted(old_targets):
            resolved, limitation = self._resolve_import_target(
                defining_path, target, require_function=False
            )
            if limitation:
                return set(), limitation
            assert resolved is not None

        for target in sorted(new_targets):
            resolved, limitation = self._resolve_import_target(
                defining_path, target, require_function=True
            )
            if limitation:
                return set(), limitation
            assert resolved is not None
            target_path, target_name = resolved
            impacted |= self.db.tests_touching_func(target_path, target_name)
        return impacted, None

    def _resolve_import_target(
        self,
        defining_path: str,
        target: ImportTarget,
        *,
        require_function: bool,
    ) -> tuple[tuple[str, str] | None, str | None]:
        """Resolve a relative import to one repository-level binding."""
        module_parts = list(Path(defining_path).with_suffix("").parts)
        is_package = bool(module_parts and module_parts[-1] == "__init__")
        if is_package:
            module_parts.pop()
        package_parts = module_parts if is_package else module_parts[:-1]
        if target.level:
            trim = target.level - 1
            if trim > len(package_parts):
                return None, f"import target escapes repository package: {target.name}"
            resolved_parts = package_parts[: len(package_parts) - trim]
        else:
            resolved_parts = []
        resolved_parts.extend(target.module.split("."))
        if not resolved_parts:
            return None, f"unresolved import target module: {target.name}"

        module_path = "/".join(resolved_parts)
        candidates = (f"{module_path}.py", f"{module_path}/__init__.py")
        available = [
            (candidate, source)
            for candidate in candidates
            if (source := self._read_source(candidate)) is not None
        ]
        if len(available) != 1:
            return None, f"unresolved import target module: {'.'.join(resolved_parts)}"
        target_path, source = available[0]
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return None, f"unparsable import target: {target_path}"
        functions = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        bindings = set(functions)
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                bindings.add(node.name)
            elif isinstance(node, ast.Assign) or (
                isinstance(node, ast.AnnAssign) and node.value is not None
            ):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                bindings.update(item.id for item in targets if isinstance(item, ast.Name))
            elif isinstance(node, ast.Import):
                bindings.update(
                    alias.asname or alias.name.partition(".")[0] for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom):
                bindings.update(
                    alias.asname or alias.name for alias in node.names if alias.name != "*"
                )
        if target.name not in bindings:
            kind = "static function" if require_function else "static binding"
            prefix = "import target" if require_function else "old import target"
            return None, f"{prefix} is not a {kind}: {target_path}::{target.name}"
        if require_function and target.name not in functions:
            return (
                None,
                f"import target is not a static function: {target_path}::{target.name}",
            )
        return (canon(target_path), target.name), None

    def _qualname_impact(
        self,
        cf: str,
        qualname: str,
        dependencies: PythonChangeFacts,
        *,
        allow_caller_bound: bool = False,
        source: str | None = None,
    ) -> tuple[set[str], bool, str | None]:
        """Return tests, whether local callers bounded them, and any decline reason."""
        tests = self.db.tests_touching_func(cf, qualname)
        if tests:
            return tests, False, None
        if (
            self.native_mode != NATIVE_OFF
            and "<locals>" in qualname
            and not self.db.records_closures
            and self.db.file_has_touch_rows(cf)
        ):
            return self.db.tests_touching_file(cf), False, None
        if self._skip_unchanged_no_row and self._unchanged_since_collection(cf, qualname, source):
            return set(), False, None
        if allow_caller_bound:
            strict = qualname in dependencies.binding_consumers
            callers = dependencies.callers
            escapes = dependencies.callable_escapes
            if not strict and self.native_mode != NATIVE_OFF and source is not None:
                lcg = local_call_graph(source)
                if lcg is not None:
                    callers, escapes = lcg
            ext_ref = bool(
                not strict
                and self.native_mode != NATIVE_OFF
                and "." not in qualname
                and callers.get(qualname)
                and self._external_reference_names(cf, {qualname})
            )
            caller_tests, limitation = (
                (None, None)
                if ext_ref
                else self._caller_bound(
                    cf,
                    qualname,
                    callers,
                    escapes,
                    set(),
                    strict=strict,
                )
            )
            if caller_tests is not None:
                if not strict and self.native_mode != NATIVE_OFF:
                    caller_tests = caller_tests | self._compile_compensation(cf)
                return caller_tests, True, None
            if self.native_mode != NATIVE_OFF and not self.db.file_has_touch_rows(cf):
                _, bridge = self._ensure_native_tools()
                candidate_quals = {qualname} | set(callers.get(qualname, ()))
                cross_tests, _ = self._cross_module_caller_impact(
                    cf, candidate_quals, getattr(self, "_all_changed", set()), bridge
                )
                if cross_tests is not None:
                    if self._external_reference_paths is not None:
                        ext_paths = self._external_reference_paths(cf, {qualname.partition(".")[0]})
                        test_ext = {
                            k: {p for p in v if p.startswith("tests/")}
                            for k, v in ext_paths.items()
                            if any(p.startswith("tests/") for p in v)
                        }
                        if test_ext:
                            ext_t, ext_lim = self._external_test_impact(test_ext)
                            if ext_lim:
                                return (
                                    set(),
                                    False,
                                    f"zero-touch residual file (new/uninstrumented): {cf}",
                                )
                            cross_tests |= ext_t
                    return cross_tests, True, None
                return set(), False, f"zero-touch residual file (new/uninstrumented): {cf}"
            if limitation:
                return set(), False, limitation
        if not self.db.file_has_touch_rows(cf):
            return set(), False, f"zero-touch residual file (new/uninstrumented): {cf}"
        return self._no_data_fallback(cf), False, None

    def _caller_bound(
        self,
        cf: str,
        qualname: str,
        callers: dict[str, set[str]],
        caller_escapes: set[str],
        visiting: set[str],
        *,
        strict: bool = True,
    ) -> tuple[set[str] | None, str | None]:
        """Resolve every local direct-caller branch to a qualname with DB rows."""
        if qualname in visiting or qualname in caller_escapes or not callers.get(qualname):
            return None, None
        visiting = visiting | {qualname}
        bound: set[str] = set()
        for caller in callers[qualname]:
            tests = self.db.tests_touching_func(cf, caller)
            if tests:
                bound |= tests
                continue
            if ("." not in caller or strict) and self._external_reference_names(cf, {caller}):
                if strict:
                    return (
                        None,
                        f"import-derived caller has external reference(s): {cf}::{caller}",
                    )
                return None, None
            transitive, limitation = self._caller_bound(
                cf, caller, callers, caller_escapes, visiting, strict=strict
            )
            if transitive is None:
                return None, limitation
            bound |= transitive
        return bound or None, None

    def _no_data_fallback(self, cf: str) -> set[str]:
        """Tests to force-run for a changed function the DB never captured."""
        if self._no_data_policy == "file":
            return self.db.tests_touching_file(cf)
        if self._no_data_policy == "functions":
            src = self._collection_source(cf) if self.collection_commit else self._read_source(cf)
            excl = import_time_qualnames(src) if src is not None else {"<module>"}
            return self.db.tests_touching_functions(cf, excl) | self._compile_compensation(cf)
        if self._no_data_policy == "importers":
            return self.db.tests_touching_func(cf, "<module>")
        return set()

    def _read_head(self, path: str) -> str | None:
        try:
            return (self.repo_root / path).read_text()
        except (OSError, UnicodeDecodeError):
            return None

    def decide(
        self,
        residual_files: list[str],
        diffs: dict[str, str],
        *,
        selection_diffs: dict[str, str] | None = None,
        changed_files: set[str] | None = None,
    ) -> CoverageResult:
        """Resolve impact from raw source images and optional executable selection diffs."""
        if self.native_mode != NATIVE_OFF:
            native_list = [p for p in residual_files if is_native_path(p)]
            py_list = [p for p in residual_files if not is_native_path(p)]
        else:
            native_list = []
            py_list = list(residual_files)

        all_changed = changed_files if changed_files is not None else set(residual_files)
        self._all_changed = all_changed
        native_out = self.native_impact(native_list, diffs, all_changed) if native_list else {}

        for path in py_list:
            if not path.endswith(".py"):
                return CoverageResult(
                    ok=False,
                    reason=f"non-Python residual file: {path}",
                    native_files=native_out,
                )
            cf = canon(path)
            if not self.db.file_has_touch_rows(cf) and self.native_mode == NATIVE_OFF:
                return CoverageResult(
                    ok=False,
                    reason=f"zero-touch residual file (new/uninstrumented): {path}",
                    native_files=native_out,
                )

        impacted_tests, no_data_funcs, caller_bounded_funcs, no_diff_files, decline = (
            self._impacted_tests(py_list, diffs, selection_diffs)
            if py_list
            else (set(), [], [], [], None)
        )
        if decline is not None:
            return CoverageResult(
                ok=False,
                reason=decline,
                no_diff_files=no_diff_files,
                native_files=native_out,
            )

        for path, n_imp in native_out.items():
            if n_imp.status == "declined":
                return CoverageResult(
                    ok=False,
                    reason=f"{n_imp.category}: native change not bounded: {n_imp.reason}",
                    no_diff_files=no_diff_files,
                    native_files=native_out,
                )
            impacted_tests |= n_imp.tests
            for nd in n_imp.no_data_consumers:
                if nd not in no_data_funcs:
                    no_data_funcs.append(nd)
            for cb in n_imp.caller_bounded_consumers:
                if cb not in caller_bounded_funcs:
                    caller_bounded_funcs.append(cb)

        impacted: dict[str, set[str]] = {}
        for test in impacted_tests:
            stage, nodeid = split_stage(test)
            if stage:
                impacted.setdefault(stage_family(stage), set()).add(nodeid)

        if any(n_imp.library_load_changed for n_imp in native_out.values()) and not any(
            not fam.startswith(ALWAYS_RUN_STAGE_PREFIX) for fam in impacted
        ):
            return CoverageResult(
                ok=False,
                reason="native_library_load: library-load change has no GPU stage test",
                no_diff_files=no_diff_files,
                native_files=native_out,
            )

        untrusted = self.untrusted_families()
        skippable: dict[str, set[str]] = {}
        n_untrusted = 0
        known_families = (
            self._known_by_family() if self.native_mode != NATIVE_OFF else self.db.known_by_family()
        )
        for family, known_nodeids in known_families.items():
            imp = impacted.get(family, set())
            keep_untrusted = {n for n in known_nodeids if f"{family}/{n}" in untrusted}
            n_untrusted += len(keep_untrusted - imp)
            skippable[family] = known_nodeids - imp - keep_untrusted

        return CoverageResult(
            ok=True,
            reason=(
                f"{len(residual_files)} file(s) -> {len(impacted_tests)} impacted test(s); "
                f"{n_untrusted} untrusted (incomplete-capture) test(s) forced to run"
            ),
            impacted=impacted,
            no_diff_files=no_diff_files,
            skippable=skippable,
            n_untrusted=n_untrusted,
            no_data_funcs=no_data_funcs,
            caller_bounded_funcs=caller_bounded_funcs,
            native_files=native_out,
        )
