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
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from cbts.coverage.selection.native_file_selector import (
    DEFAULT_NATIVE_MODE,
    NATIVE_MODES,
    select_native_files_with_meta,
)
from cbts.coverage.selection.pytest_change_analysis import PytestImpactIndex
from cbts.coverage.selection.python_change_analysis import (
    ImportTarget,
    PythonChangeFacts,
    analyze_python_changes,
    import_executed_qualnames,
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


# Fallback for a changed function with no DB rows: whole file / its importers / nothing.
NO_DATA_POLICIES = ("file", "importers", "ignore")
DEFAULT_NO_DATA_POLICY = "file"


class CoverageSelector:
    def __init__(
        self,
        db: TouchDB,
        repo_root: Path,
        *,
        worker_sentinel: str = _WORKER_SENTINEL,
        launch_markers: tuple[tuple[str, str], ...] = _LAUNCH_MARKERS,
        min_funcs: int = _MIN_FUNCS,
        untrusted_stage_markers: tuple[str, ...] = _UNTRUSTED_STAGE_MARKERS,
        no_data_policy: str = DEFAULT_NO_DATA_POLICY,
        native_mode: str = DEFAULT_NATIVE_MODE,
        drift_changed_files: Iterable[str] | None = None,
        read_source: Callable[[str], str | None] | None = None,
        external_references: Callable[[str, set[str]], set[str]] | None = None,
        external_reference_paths: Callable[[str, set[str]], dict[str, set[str]]] | None = None,
    ) -> None:
        if native_mode not in NATIVE_MODES:
            raise ValueError(f"Unsupported native_mode={native_mode!r}; expected {NATIVE_MODES}")
        self.db = db
        self.repo_root = Path(repo_root)
        self._worker_sentinel = worker_sentinel
        self._launch_markers = launch_markers
        self._min_funcs = min_funcs
        self._untrusted_stage_markers = untrusted_stage_markers
        self._no_data_policy = no_data_policy
        self._native_mode = native_mode
        self._drift_changed_files: list[str] | None = (
            None
            if drift_changed_files is None
            else (
                [drift_changed_files]
                if isinstance(drift_changed_files, (str, bytes))
                else list(drift_changed_files)
            )
        )
        # Defaults to the checkout; callers explaining a past commit inject their own.
        self._read_source = read_source or self._read_head
        self._needs_default_ref_index = (
            external_references is None and external_reference_paths is None
        )
        self._external_references = external_references
        self._external_reference_paths = external_reference_paths
        self._pytest_impact: PytestImpactIndex | None = None
        self._untrusted: set[str] | None = None

    def _ensure_python_indices(self) -> None:
        if self._needs_default_ref_index:
            reference_index = RepositoryReferenceIndex(self.repo_root)
            self._external_references = reference_index.external_references
            self._external_reference_paths = reference_index.external_reference_paths
            self._needs_default_ref_index = False
        if self._pytest_impact is None:
            self._pytest_impact = PytestImpactIndex(self.repo_root)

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
        self._ensure_python_indices()
        assert self._pytest_impact is not None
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
                return impacted, sorted(no_data), sorted(caller_bounded), no_diff, pytest_reason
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
                        return impacted, sorted(no_data), sorted(caller_bounded), no_diff, why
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
                                cf, consumer, dependencies, allow_caller_bound=True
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
                                no_data.add(f"{cf}::{consumer}")
                                if bounded:
                                    caller_bounded.add(f"{cf}::{consumer}")
                        import_resolved = True
                    continue
                tests, bounded, limitation = self._qualname_impact(
                    cf,
                    qualname,
                    dependencies,
                    allow_caller_bound=qualname in dependencies.binding_consumers,
                )
                if limitation:
                    return impacted, sorted(no_data), sorted(caller_bounded), no_diff, limitation
                impacted |= tests
                if not self.db.tests_touching_func(cf, qualname):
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
            return None, f"import target is not a static function: {target_path}::{target.name}"
        return (canon(target_path), target.name), None

    def _qualname_impact(
        self,
        cf: str,
        qualname: str,
        dependencies: PythonChangeFacts,
        *,
        allow_caller_bound: bool = False,
    ) -> tuple[set[str], bool, str | None]:
        """Return tests, whether local callers bounded them, and any decline reason."""
        tests = self.db.tests_touching_func(cf, qualname)
        if tests:
            return tests, False, None
        if allow_caller_bound:
            caller_tests, limitation = self._caller_bound(
                cf,
                qualname,
                dependencies.callers,
                dependencies.callable_escapes,
                set(),
            )
            if limitation:
                return set(), False, limitation
            if caller_tests is not None:
                return caller_tests, True, None
        return self._no_data_fallback(cf), False, None

    def _caller_bound(
        self,
        cf: str,
        qualname: str,
        callers: dict[str, set[str]],
        caller_escapes: set[str],
        visiting: set[str],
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
            if self._external_reference_names(cf, {caller}):
                return None, f"import-derived caller has external reference(s): {cf}::{caller}"
            transitive, limitation = self._caller_bound(
                cf, caller, callers, caller_escapes, visiting
            )
            if transitive is None:
                return None, limitation
            bound |= transitive
        return bound or None, None

    def _no_data_fallback(self, cf: str) -> set[str]:
        """Tests to force-run for a changed function the DB never captured."""
        if self._no_data_policy == "file":
            return self.db.tests_touching_file(cf)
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
    ) -> CoverageResult:
        """Resolve impact from raw source images and optional executable selection diffs."""
        python_files: list[str] = []
        native_files: list[str] = []
        for path in residual_files:
            if path.endswith(".py"):
                python_files.append(path)
            elif self._native_mode == "off":
                return CoverageResult(ok=False, reason=f"non-Python residual file: {path}")
            else:
                native_files.append(path)

        for path in python_files:
            cf = canon(path)
            if not self.db.file_has_touch_rows(cf):
                return CoverageResult(
                    ok=False, reason=f"zero-touch residual file (new/uninstrumented): {path}"
                )

        impacted_tests: set[str] = set()
        no_data_funcs: list[str] = []
        caller_bounded_funcs: list[str] = []
        no_diff_files: list[str] = []

        if python_files:
            (
                py_impacted,
                no_data_funcs,
                caller_bounded_funcs,
                no_diff_files,
                decline,
            ) = self._impacted_tests(python_files, diffs, selection_diffs)
            if decline is not None:
                return CoverageResult(ok=False, reason=decline, no_diff_files=no_diff_files)
            impacted_tests |= py_impacted

        excluded_skippable_families: set[str] = set()
        if native_files:
            native_impacted, matched_native_files, native_decline = select_native_files_with_meta(
                native_files,
                diffs,
                db=self.db,
                read_source=self._read_source,
                drift_files=self._drift_changed_files,
            )
            if native_decline is not None:
                nd_files = (
                    [p for p in native_files if not (diffs.get(p) or "").strip()]
                    if native_decline.startswith("native_no_diff:")
                    else []
                )
                return CoverageResult(ok=False, reason=native_decline, no_diff_files=nd_files)
            impacted_tests |= native_impacted

            named_portals, empty_portal_stages = _query_unresolved_portal_cases(self.db)
            impacted_tests |= set(named_portals)
            for st in empty_portal_stages:
                if st:
                    excluded_skippable_families.add(stage_family(st))

            for st in _query_collection_time_stages(self.db, matched_native_files):
                if st:
                    excluded_skippable_families.add(stage_family(st))

        impacted: dict[str, set[str]] = {}
        for test in impacted_tests:
            stage, nodeid = split_stage(test)
            if stage:
                impacted.setdefault(stage_family(stage), set()).add(nodeid)

        untrusted = self.untrusted_families()
        skippable: dict[str, set[str]] = {}
        n_untrusted = 0
        for family, known_nodeids in self.db.known_by_family().items():
            if family in excluded_skippable_families:
                continue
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
        )


def _query_collection_time_stages(db: TouchDB, files: set[str]) -> frozenset[str]:
    """Return stages that recorded collection-time (`test == ''`) native touches on `files`."""
    fn = getattr(db, "native_collection_time_stages", None)
    if callable(fn):
        return frozenset(fn(files))
    conn = getattr(db, "_conn", None)
    if conn is None or not files:
        return frozenset()
    placeholders = ",".join("?" for _ in files)
    rows = conn.execute(
        "SELECT DISTINCT stage.name "
        "FROM file "
        "JOIN symbol ON symbol.file_id=file.id "
        "JOIN touch ON touch.symbol_id=symbol.id "
        "JOIN case_stage ON case_stage.id=touch.case_stage_id "
        "JOIN stage ON stage.id=case_stage.stage_id "
        f"WHERE case_stage.test='' AND stage.name!='' "
        f"AND (file.path IN ({placeholders}) OR file.path='<native_portal>')",
        tuple(sorted(files)),
    ).fetchall()
    return frozenset(r[0] for r in rows if r[0])


def _query_unresolved_portal_cases(db: TouchDB) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(named_stage_tests, empty_id_stages)` for residual `<native_portal>` rows."""
    fn = getattr(db, "native_unresolved_portal_cases", None)
    if callable(fn):
        named, empty_stages = fn()
        return frozenset(named), frozenset(empty_stages)
    conn = getattr(db, "_conn", None)
    if conn is None:
        return frozenset(), frozenset()
    rows = conn.execute(
        "SELECT DISTINCT stage.name, case_stage.test "
        "FROM file "
        "JOIN symbol ON symbol.file_id=file.id "
        "JOIN touch ON touch.symbol_id=symbol.id "
        "JOIN case_stage ON case_stage.id=touch.case_stage_id "
        "JOIN stage ON stage.id=case_stage.stage_id "
        "WHERE file.path='<native_portal>' AND stage.name!=''"
    ).fetchall()
    named_out: set[str] = set()
    empty_out: set[str] = set()
    for st_name, test_id in rows:
        if test_id:
            named_out.add(f"{st_name}/{test_id}")
        else:
            empty_out.add(st_name)
    return frozenset(named_out), frozenset(empty_out)
