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
import configparser
import shlex
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import cache
from itertools import chain
from pathlib import Path

from cbts.blocks import _entry_matches_filter
from cbts.coverage.collection.pystart import read_source_config
from cbts.coverage.collection.toolchain_probe import read_confined_repo_text
from cbts.coverage.selection.native_file_selector import (
    CMD_NATIVE_MODE,
    NATIVE_MODES,
    select_native_files_with_meta,
)
from cbts.coverage.selection.pytest_change_analysis import (
    PytestDependencyError,
    PytestImpactIndex,
    is_pytest_module,
)
from cbts.coverage.selection.python_change_analysis import (
    ImportTarget,
    PythonChangeFacts,
    analyze_execution_phases,
    analyze_python_changes,
    expanded_import_files,
    has_static_class,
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
    stage_family,
    tests_by_family,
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
    # Collectable files without test-attributed rows contribute no local runtime cases.
    zero_touch_files: set[str] = field(default_factory=set)
    # functions with no rows whose statically complete local callers provide the bound
    caller_bounded_funcs: list[str] = field(default_factory=list)
    # residual file the forge API returned no patch for (binary / rename / oversized); declines
    no_diff_files: list[str] = field(default_factory=list)
    import_sanity_files: set[str] = field(default_factory=set)
    shared_state_sanity: dict[str, str] = field(default_factory=dict)
    expanded_import_files: dict[str, str] = field(default_factory=dict)
    # Direct runtime rows for changed production functions and binding consumers.
    changed_function_tests: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    consumer_function_tests: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    declaration_function_tests: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    # Declaration-only hits and protected bounds, including overlaps with runtime hits.
    dependency_impacted: dict[str, set[str]] = field(default_factory=dict)


@dataclass
class _ImpactEvidence:
    direct_functions: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    consumer_functions: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    declarations: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    dependency_tests: set[str] = field(default_factory=set)


# The default fallback includes every test that touched the file.
NO_DATA_POLICIES = ("file", "importers", "ignore")
DEFAULT_NO_DATA_POLICY = "file"


@cache
def _collection_patterns() -> tuple[str, ...]:
    """Use the collector's repository-relative include patterns for files without rows."""
    include = read_source_config().get("run", "include")
    return tuple(line.strip() for line in include.splitlines() if line.strip())


class _UnboundedTestReference(Exception):
    """A test reference cannot be mapped to a registered entry."""


class _UnboundImportTarget(Exception):
    """A repository module can load the name dynamically or import a submodule."""


class CoverageSelector:
    """Select runtime hits and independently identified test consumers.

    Enable `allow_import_sanity` to retain runtime hits and sanity for eligible package edits.
    Standalone callers can restrict this option to specific `import_sanity_files`.
    Enable `allow_shared_state_sanity` when the caller can request package sanity.
    """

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
        native_mode: str = CMD_NATIVE_MODE,
        drift_changed_files: Iterable[str] | None = None,
        read_source: Callable[[str], str | None] | None = None,
        external_references: Callable[[str, set[str]], set[str]] | None = None,
        external_reference_paths: Callable[[str, set[str]], dict[str, set[str]]] | None = None,
        import_sanity_files: set[str] | frozenset[str] = frozenset(),
        allow_shared_state_sanity: bool = False,
        allow_import_sanity: bool = False,
    ) -> None:
        if native_mode not in NATIVE_MODES:
            raise ValueError(f"Unsupported native_mode={native_mode!r}; expected {NATIVE_MODES}")
        self.db = db
        self.repo_root = Path(repo_root)
        self._import_sanity_files = import_sanity_files
        self._allow_import_sanity = allow_import_sanity
        self._allow_shared_state_sanity = allow_shared_state_sanity
        self._shared_state_sanity: dict[str, str] = {}
        self._sanity_fallbacks: set[str] = set()
        self._zero_touch_files: set[str] = set()
        self._helper_importers: set[str] = set()
        self._expanded_import_files: dict[str, str] = {}
        self._worker_sentinel = worker_sentinel
        self._launch_markers = launch_markers
        self._min_funcs = min_funcs
        self._untrusted_stage_markers = untrusted_stage_markers
        self._no_data_policy = no_data_policy
        self._native_mode = native_mode
        self._drift_changed_files: list[str] | None = (
            None
            if drift_changed_files is None
            else [drift_changed_files]
            if isinstance(drift_changed_files, (str, bytes))
            else list(drift_changed_files)
        )
        # Defaults to the checkout; callers explaining a past commit inject their own.
        self._read_source = read_source or self._read_head
        self._needs_default_ref_index = (
            external_references is None and external_reference_paths is None
        )
        self._external_references = external_references
        self._external_reference_paths = external_reference_paths
        self._pytest_impact = PytestImpactIndex(self.repo_root)
        self._untrusted: set[str] | None = None

    def _ensure_python_indices(self) -> None:
        if self._needs_default_ref_index:
            reference_index = RepositoryReferenceIndex(self.repo_root)
            self._external_references = reference_index.external_references
            self._external_reference_paths = reference_index.external_reference_paths
            self._needs_default_ref_index = False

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

    def untrusted_families(self, *, include_zero_python: bool = False) -> set[str]:
        """`untrusted_tests()` re-keyed to `<stage family>/<nodeid>`; any shard taints the family."""
        raw = set(self.untrusted_tests())
        if include_zero_python and callable(
            zp_fn := getattr(self.db, "zero_python_touch_tests", None)
        ):
            raw |= set(zp_fn())
        return {
            f"{family}/{node}" for family, nodes in tests_by_family(raw).items() for node in nodes
        }

    def _impacted_tests(
        self,
        residual_files: list[str],
        diffs: dict[str, str],
        selection_diffs: dict[str, str] | None = None,
        *,
        evidence: _ImpactEvidence,
    ) -> tuple[set[str], list[str], list[str], list[str], str | None]:
        """Keep independent hits even when one import reference has no bound."""
        self._ensure_python_indices()
        assert self._pytest_impact is not None
        impacted: set[str] = set()
        no_data: set[str] = set()
        caller_bounded: set[str] = set()
        no_diff: list[str] = []
        self._sanity_fallbacks.clear()
        self._shared_state_sanity.clear()
        self._zero_touch_files.clear()
        self._helper_importers.clear()
        self._expanded_import_files.clear()
        cache_files: set[str] = set()
        images: dict[str, tuple[str, str]] = {}
        reasons: dict[str, str] = {}
        for path in residual_files:
            cf = canon(path)
            if not self.db.file_has_touch_rows(cf):
                # An excluded file can never have rows, even when tests call it.
                # Check before selecting imports so sanity cannot mask this gap.
                try:
                    patterns = _collection_patterns()
                except (OSError, configparser.Error) as exc:
                    return set(), [], [], [], f"cannot read coverage collection config: {exc}"
                if patterns and not any(fnmatchcase(cf, pattern) for pattern in patterns):
                    return set(), [], [], [], f"outside coverage collection: {path}"
                self._zero_touch_files.add(path)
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
            previous = reconstruct_diff_pre_image(source, diff)
            phases = analyze_execution_phases(source, previous)
            use_phases = path in self._import_sanity_files or (
                self._allow_import_sanity
                and path.startswith("tensorrt_llm/")
                and not is_pytest_module(path, source)
                and not is_pytest_module(path, previous or "")
            )
            if use_phases:
                for target in sorted(phases.annotation_targets):
                    _, error = self._resolve_import_target(
                        path, target, require_function=False, require_class=True
                    )
                    if error:
                        return impacted, sorted(no_data), sorted(caller_bounded), no_diff, error
            if use_phases and phases.limitation:
                why = f"import phase unknown: {path}: {phases.limitation}"
                return impacted, sorted(no_data), sorted(caller_bounded), no_diff, why
            if use_phases and phases.import_qualnames:
                qualnames = phases.import_qualnames | phases.runtime_qualnames
            else:
                qualnames.update(phases.runtime_qualnames)
            dependencies = analyze_python_changes(
                source,
                lines,
                iter_diff_deleted_post_lines(selection_diff),
                pre_source=previous,
            )
            local_classes = phases.changed_local_classes | {
                name
                for name, loads in phases.local_class_loads.items()
                if loads & dependencies.changed_bindings
            }
            if local_classes:
                why = f"function-local class change: {path}::{min(local_classes)}"
                return impacted, sorted(no_data), sorted(caller_bounded), no_diff, why
            allow_sanity = (
                use_phases
                and bool(phases.import_qualnames)
                and (
                    not dependencies.limitation
                    or (bool(phases.runtime_qualnames) and not phases.changed_import_effects)
                )
            )
            if (
                self._allow_import_sanity
                and use_phases
                and phases.runtime_qualnames
                and previous is not None
            ):
                # A forwarding module can already have a bound under the normal rules.
                images[path] = (previous, source)
            if allow_sanity and phases.forwards_cache_methods:
                cache_files.add(path)
            if allow_sanity and (phases.changed_signature or path in self._zero_touch_files):
                self._sanity_fallbacks.add(path)
            pytest_reason = self._pytest_impact.shared_state_reason(
                path,
                source,
                qualnames | dependencies.changed_bindings,
                pre_source=previous,
            )
            if pytest_reason:
                if not self._allow_shared_state_sanity:
                    why = f"shared test infrastructure change: {pytest_reason}"
                    return impacted, sorted(no_data), sorted(caller_bounded), no_diff, why
                # Cached consumers can lack rows. Add sanity and still select direct hits.
                self._shared_state_sanity[path] = pytest_reason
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
            imports = qualnames & import_executed
            runtime = qualnames - imports
            # A class in the new image can replace a function with the same name.
            runtime.update(phases.runtime_qualnames & import_executed)
            changed_runtime = set(runtime)
            if imports:
                try:
                    tests, limitation = self._binding_impact(cf, dependencies)
                except _UnboundImportTarget as exc:
                    why = f"import-executed change, no sound bound: {path}::{min(imports)} ({exc})"
                    return impacted, sorted(no_data), sorted(caller_bounded), no_diff, why
                impacted.update(tests)
                evidence.dependency_tests.update(tests)
                if limitation:
                    if (
                        self._allow_shared_state_sanity
                        and path.startswith("tests/test_common/")
                        and Path(path).name not in {"conftest.py", "__init__.py"}
                        and not phases.limitation
                        and not is_pytest_module(path, source)
                        and not is_pytest_module(path, previous or "")
                    ):
                        # Ordinary test helpers can have import-time consumers without rows.
                        helper_hits = self.db.tests_touching_file(cf)
                        impacted.update(helper_hits)
                        evidence.dependency_tests.update(helper_hits)
                        self._helper_importers.update(
                            self._pytest_impact.helper_test_importers(path)
                        )
                    elif not allow_sanity:
                        why = f"import-executed change, no sound bound: {path}::{min(imports)} ({limitation})"
                        if limitation.startswith("import-"):
                            why = limitation
                        if path not in images:
                            return impacted, sorted(no_data), sorted(caller_bounded), no_diff, why
                        reasons[path] = why
                    self._sanity_fallbacks.add(path)
                runtime.update(dependencies.binding_consumers)
            if path in self._zero_touch_files:
                continue
            for qualname in sorted(runtime):
                direct = self.db.tests_touching_func(cf, qualname)
                if direct:
                    impacted.update(direct)
                    if not path.startswith("tensorrt_llm/"):
                        evidence.dependency_tests.update(direct)
                    elif qualname in import_executed:
                        evidence.declarations[(cf, qualname)] = direct
                    else:
                        if qualname in dependencies.binding_consumers:
                            evidence.consumer_functions[(cf, qualname)] = direct
                        if qualname in changed_runtime:
                            evidence.direct_functions[(cf, qualname)] = direct
                    continue
                tests, bounded, limitation = self._uncovered_impact(
                    cf,
                    qualname,
                    dependencies,
                    allow_caller_bound=qualname in dependencies.binding_consumers,
                )
                if limitation:
                    if not allow_sanity:
                        return (
                            impacted,
                            sorted(no_data),
                            sorted(caller_bounded),
                            no_diff,
                            limitation,
                        )
                    self._sanity_fallbacks.add(path)
                    tests = self._no_data_fallback(cf)
                impacted |= tests
                evidence.dependency_tests.update(tests)
                if not self.db.tests_touching_func(cf, qualname):
                    no_data.add(f"{cf}::{qualname}")
                    if bounded:
                        caller_bounded.add(f"{cf}::{qualname}")
        expanded = expanded_import_files(images)
        if expanded or reasons or cache_files:
            expanded.update(dict.fromkeys(cache_files, "cache method forwarding"))
            for path, why in reasons.items():
                if path not in expanded:
                    return impacted, sorted(no_data), sorted(caller_bounded), no_diff, why
            paths = set(expanded)
            cache_importers: set[str] = set()
            consumers: set[str] = set()
            refs = self._pytest_impact.references
            for path in expanded:
                sources = {path}
                for consumer in refs.static_importer_paths(path):
                    if consumer.startswith("tests/"):
                        consumers.add(consumer)
                    else:
                        sources.add(consumer)
                hits = set().union(*(self.db.tests_touching_file(p) for p in sources))
                if not hits:
                    why = reasons.get(path, f"no file or importer coverage: {path}")
                    return impacted, sorted(no_data), sorted(caller_bounded), no_diff, why
                impacted.update(hits)
                evidence.dependency_tests.update(hits)
                if path in cache_files:
                    # Cache controls preserve the wrapper API. Keep importer hits and
                    # their tests without treating their helpers as changed bindings.
                    cache_importers.update(sources)
                else:
                    paths.update(sources)
            consumers.update(refs.test_importers(paths, include_helpers=True))
            consumers.update(refs.test_importers(cache_importers - paths))
            self._helper_importers.update(
                self._pytest_impact.test_consumers(consumers, require_tests=True)
            )
            self._sanity_fallbacks.update(expanded)
            self._expanded_import_files.update(expanded)
        return impacted, sorted(no_data), sorted(caller_bounded), no_diff, None

    def _binding_impact(self, path: str, facts: PythonChangeFacts) -> tuple[set[str], str | None]:
        """Collect all known targets and references before reporting the first limitation."""
        tests, error = self._import_target_impact(
            path, facts.old_import_targets, facts.new_import_targets
        )
        limitation = facts.limitation or error
        checked = (
            facts.changed_bindings
            - facts.new_import_bindings
            - (facts.new_declaration_bindings - facts.new_class_bindings)
        )
        # An uncovered consumer can also have callers outside its module.
        consumers = {
            name
            for name in facts.binding_consumers
            if "." not in name
            and name not in facts.new_declaration_bindings
            and not self.db.tests_touching_func(path, name)
        }
        for names, context in (
            (checked, "import-executed change has external binding reference(s)"),
            (consumers, "import-derived consumer has external reference(s)"),
        ):
            if not names:
                continue
            locations = {}
            if self._external_reference_paths is not None:
                locations = self._external_reference_paths(path, names)
                external = set(locations)
            else:
                external = self._external_reference_names(path, names)
            if external:
                hits, error = self._external_test_impact(locations)
                tests.update(hits)
                if error and not limitation:
                    limitation = f"{context}: {path}::{', '.join(sorted(external))} ({error})"
        return tests, limitation

    def _external_reference_names(self, path: str, names: set[str]) -> set[str]:
        """Return referenced names through either configured reference API."""
        if self._external_reference_paths is not None:
            return set(self._external_reference_paths(path, names))
        if self._external_references is not None:
            return self._external_references(path, names)
        return set()

    def _external_test_impact(self, references: dict[str, set[str]]) -> tuple[set[str], str | None]:
        """Keep registered unit and integration tests. Decline unbounded test helpers."""
        paths = {path for binding_paths in references.values() for path in binding_paths}
        if not paths:
            return set(), "reference locations unavailable"

        impacted: set[str] = set()
        known = self.db.known_by_family()
        error = None
        for path in sorted(paths):
            if not path.startswith("tests/"):
                error = error or f"non-test external reference: {path}"
                continue
            relative = path.removeprefix("tests/")
            unit = relative.startswith("unittest/")
            if not (unit or relative.startswith("integration/defs/")) or not Path(
                path
            ).name.startswith(("test_", "_test_")):
                raise _UnboundedTestReference(path)
            anchor = relative.removeprefix("integration/defs/")
            matched = False
            for family, nodeids in known.items():
                for nodeid in nodeids:
                    if unit:
                        entry = unwrap_unittest(nodeid)
                        covers = entry is not None and self._unittest_entry_covers(entry, anchor)
                    else:
                        covers = _entry_matches_filter(nodeid, anchor)
                    if covers:
                        impacted.add(f"{family}/{nodeid}")
                        matched = True
            if not matched:
                raise _UnboundedTestReference(f"unregistered external test reference: {path}")
        return impacted, error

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
        error = None
        for target in sorted(old_targets | new_targets):
            resolved, limitation = self._resolve_import_target(
                defining_path, target, require_function=target in new_targets
            )
            if limitation:
                error = error or limitation
                continue
            assert resolved is not None
            if target in new_targets:
                impacted.update(self.db.tests_touching_func(*resolved))
        return impacted, error

    def _resolve_import_target(
        self,
        defining_path: str,
        target: ImportTarget,
        *,
        require_function: bool,
        require_class: bool = False,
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
        if require_class:
            if not has_static_class(tree, target.name):
                return None, f"no direct class definition: {target_path}::{target.name}"
            return (canon(target_path), target.name), None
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
            raise _UnboundImportTarget(f"{prefix} is not a {kind}: {target_path}::{target.name}")
        if require_function and target.name not in functions:
            return None, f"import target is not a static function: {target_path}::{target.name}"
        return (canon(target_path), target.name), None

    def _uncovered_impact(
        self,
        cf: str,
        qualname: str,
        dependencies: PythonChangeFacts,
        *,
        allow_caller_bound: bool = False,
    ) -> tuple[set[str], bool, str | None]:
        """Return tests for an uncovered symbol, the caller bound status and any decline reason."""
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
        incomplete = False
        error = None
        for caller in sorted(callers[qualname]):
            tests = self.db.tests_touching_func(cf, caller)
            if tests:
                bound |= tests
                continue
            if self._external_reference_paths is not None:
                locations = self._external_reference_paths(cf, {caller})
                if any(p.startswith("tests/") for paths in locations.values() for p in paths):
                    raise _UnboundedTestReference(f"import-derived caller: {cf}::{caller}")
                external = bool(locations)
            else:
                external = bool(self._external_reference_names(cf, {caller}))
            if external:
                error = error or f"import-derived caller has external reference(s): {cf}::{caller}"
            transitive, limitation = self._caller_bound(
                cf, caller, callers, caller_escapes, visiting
            )
            if transitive is None:
                incomplete = True
                error = error or limitation
            else:
                bound |= transitive
        if error or incomplete:
            return None, error
        return bound or None, None

    def _no_data_fallback(self, cf: str) -> set[str]:
        """Tests to force-run for a changed function the DB never captured."""
        if self._no_data_policy == "file":
            return self.db.tests_touching_file(cf)
        if self._no_data_policy == "importers":
            return self.db.tests_touching_func(cf, "<module>")
        return set()

    def _read_head(self, path: str) -> str | None:
        return read_confined_repo_text(self.repo_root, path)

    def decide(
        self,
        residual_files: list[str],
        diffs: dict[str, str],
        *,
        selection_diffs: dict[str, str] | None = None,
        whole_files: set[str] | None = None,
        test_importers: set[str] | None = None,
    ) -> CoverageResult:
        """Resolve impact from raw source images and optional executable selection diffs."""
        self._sanity_fallbacks.clear()
        self._shared_state_sanity.clear()
        self._zero_touch_files.clear()
        self._helper_importers.clear()
        self._expanded_import_files.clear()
        python_files: list[str] = []
        native_files: list[str] = []
        for path in residual_files:
            if path.endswith(".py"):
                python_files.append(path)
            elif self._native_mode == "off":
                return CoverageResult(ok=False, reason=f"non-Python residual file: {path}")
            else:
                native_files.append(path)

        evidence = _ImpactEvidence()
        impacted_tests: set[str] = set()
        no_data_funcs: list[str] = []
        caller_bounded_funcs: list[str] = []
        no_diff_files: list[str] = []
        if python_files:
            try:
                py_impacted, no_data_funcs, caller_bounded_funcs, no_diff_files, decline = (
                    self._impacted_tests(python_files, diffs, selection_diffs, evidence=evidence)
                )
            except _UnboundedTestReference as exc:
                return CoverageResult(
                    ok=False, reason=f"unbounded test reference for external binding: {exc}"
                )
            except PytestDependencyError as exc:
                return CoverageResult(ok=False, reason=f"shared test infrastructure change: {exc}")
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
            if callable(up_fn := getattr(self.db, "native_unresolved_portal_cases", None)):
                named_portals, empty_portal_stages = up_fn()
                impacted_tests |= set(named_portals)
                excluded_skippable_families.update(
                    stage_family(st) for st in empty_portal_stages if st
                )
            if callable(ct_fn := getattr(self.db, "native_collection_time_stages", None)):
                excluded_skippable_families.update(
                    stage_family(st) for st in ct_fn(matched_native_files) if st
                )
            if callable(cf_fn := getattr(self.db, "native_covered_stage_families", None)):
                cov_fams = cf_fn()
                excluded_skippable_families.update(
                    fam for fam in self.db.known_by_family() if fam not in cov_fams
                )

        for path in whole_files or ():
            hits = self.db.tests_touching_file(path)
            impacted_tests.update(hits)
            evidence.dependency_tests.update(hits)

        impacted = tests_by_family(impacted_tests)
        dependency_impacted = tests_by_family(evidence.dependency_tests)
        if evidence.declarations:
            # A class body may be observed on a different shard from the method.
            # Only declaration protection can be lifted by a runtime hit.
            functions = evidence.direct_functions | evidence.consumer_functions
            runtime = tests_by_family(chain.from_iterable(functions.values()))
            declarations = tests_by_family(chain.from_iterable(evidence.declarations.values()))
            for family, nodes in declarations.items():
                if declaration_only := nodes - runtime.get(family, set()):
                    dependency_impacted.setdefault(family, set()).update(declaration_only)

        untrusted = self.untrusted_families(include_zero_python=bool(python_files or whole_files))
        known_fams = (
            py_kbf()
            if self._native_mode == "off"
            and callable(py_kbf := getattr(self.db, "python_known_by_family", None))
            else self.db.known_by_family()
        )
        skippable: dict[str, set[str]] = {}
        n_untrusted = 0
        anchors = {
            path.removeprefix("tests/").removeprefix("integration/defs/")
            for path in self._helper_importers | (test_importers or set())
        }
        for family, known_nodeids in known_fams.items():
            if anchors:
                for nodeid in known_nodeids:
                    entry = unwrap_unittest(nodeid) or nodeid
                    if any(_entry_matches_filter(entry, path) for path in anchors):
                        impacted.setdefault(family, set()).add(nodeid)
                        dependency_impacted.setdefault(family, set()).add(nodeid)
            if family in excluded_skippable_families:
                continue
            imp = impacted.get(family, set())
            keep_untrusted = {n for n in known_nodeids if f"{family}/{n}" in untrusted}
            n_untrusted += len(keep_untrusted - imp)
            skippable[family] = known_nodeids - imp - keep_untrusted

        return CoverageResult(
            ok=True,
            reason=(
                f"{len(residual_files)} file(s) -> {sum(map(len, impacted.values()))} impacted test(s); "
                f"{n_untrusted} untrusted (incomplete-capture) test(s) forced to run"
            ),
            impacted=impacted,
            no_diff_files=no_diff_files,
            skippable=skippable,
            n_untrusted=n_untrusted,
            no_data_funcs=no_data_funcs,
            zero_touch_files=set(self._zero_touch_files),
            caller_bounded_funcs=caller_bounded_funcs,
            import_sanity_files=set(self._sanity_fallbacks),
            expanded_import_files=dict(self._expanded_import_files),
            shared_state_sanity=dict(self._shared_state_sanity),
            changed_function_tests=evidence.direct_functions,
            consumer_function_tests=evidence.consumer_functions,
            declaration_function_tests=evidence.declarations,
            dependency_impacted=dependency_impacted,
        )
