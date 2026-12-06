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
"""Step 5: map native reachability and Python bridge results to TouchDB test cases."""

from __future__ import annotations

import re
import shlex
import subprocess
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

from cbts.blocks import ALWAYS_RUN_STAGE_PREFIX
from cbts.coverage.collection.compiled_ops import (
    ANY_BACKEND,
    COMPILE_BACKEND,
    COMPILED_OPS_CASE_SUFFIX,
    UNREADABLE_GRAPH,
)
from cbts.coverage.selection.native_boxes import TEST_FALLBACK, Fallbacks, ToolFile
from cbts.coverage.selection.native_bridge import BridgeResult, PythonBridge, PythonRef
from cbts.coverage.selection.native_change_analysis import (
    CUBIN_ARCHIVE,
    JIT_SOURCE,
    PREBUILT_ARCHIVE,
    TEST_ONLY,
    TORCH_OP,
    classify_native_path,
)
from cbts.coverage.selection.native_checkout import NativeCheckout
from cbts.coverage.selection.native_modeling_v2 import Mv2Owner
from cbts.coverage.selection.native_prebuilt import GitError, GitTimeout, git_deadline, run_git
from cbts.coverage.selection.native_reference_index import (
    Deadline,
    NativeCaps,
    NativeReferenceIndex,
)
from cbts.coverage.selection.python_change_analysis import (
    deferred_lines,
    import_executed_qualnames,
    import_time_qualnames,
    local_call_graph,
    qualname_source,
    qualnames_for_lines,
)
from cbts.coverage.selection.touch_db import (
    TouchDB,
    canon,
    split_stage,
    stage_family,
    unwrap_unittest,
)

COMPILE_TRACED_ANCHOR = COMPILE_BACKEND
NATIVE_CASES_IN_REPORT = 100
NATIVE_DECLINES_TO_STOP = 3
NATIVE_NOT_ANALYSED = "native_not_analysed"

NATIVE_OFF = "off"
NATIVE_ENABLED = "enabled"
NATIVE_ENHANCED = "enhanced"
NATIVE_MODES = (NATIVE_OFF, NATIVE_ENABLED, NATIVE_ENHANCED)
DEFAULT_NATIVE_MODE = NATIVE_OFF
UNCHANGED_SINCE_DB = " (unchanged since the DB commit)"


def default_no_data_policy(native_mode: str = DEFAULT_NATIVE_MODE) -> str:
    return "file" if native_mode == NATIVE_OFF else "functions"


class BorrowedCaptureDB:
    """TouchDB wrapper for `enhanced` mode that lends trusted stage-family captures to incomplete ones."""

    def __init__(
        self,
        db: TouchDB,
        worker_sentinel: str,
        launch_markers: tuple[tuple[str, str], ...],
        min_funcs: int,
        untrusted_stage_markers: tuple[str, ...] = (),
    ) -> None:
        self._db = db
        self._worker_sentinel = worker_sentinel
        self._launch_markers = launch_markers
        self._min_funcs = min_funcs
        self._untrusted_stage_markers = untrusted_stage_markers

    @cached_property
    def _borrowing(
        self,
    ) -> tuple[set[str], set[str], dict[str, tuple[set[str], set[str]]]]:
        raw_untrusted = self._db.untrusted_tests(
            self._worker_sentinel,
            self._launch_markers,
            self._min_funcs,
            self._untrusted_stage_markers,
        )
        unpassed = self._db.unpassed_tests()
        known = self._db.known_tests()
        untrusted_fams: dict[str, set[str]] = {}
        for t in raw_untrusted:
            st, nid = split_stage(t)
            if st and not nid.endswith(COMPILED_OPS_CASE_SUFFIX):
                untrusted_fams.setdefault(nid, set()).add(stage_family(st))
        all_fams: dict[str, set[str]] = {}
        by_nid: dict[str, list[str]] = {}
        for t in known:
            st, nid = split_stage(t)
            if st and not nid.endswith(COMPILED_OPS_CASE_SUFFIX):
                all_fams.setdefault(nid, set()).add(stage_family(st))
                by_nid.setdefault(nid, []).append(t)

        borrowers: set[str] = set()
        lenders_map: dict[str, tuple[set[str], set[str]]] = {}
        for nid, fams in all_fams.items():
            bad_fams = untrusted_fams.get(nid, set())
            good_fams = {f for f in (fams - bad_fams) if not f.startswith(ALWAYS_RUN_STAGE_PREFIX)}
            if not good_fams or not bad_fams:
                continue
            nid_borrowers = {
                t for t in by_nid.get(nid, ()) if t in raw_untrusted and t not in unpassed
            }
            if nid_borrowers:
                borrowers |= nid_borrowers
                lenders_map[nid] = (good_fams, nid_borrowers)
        return raw_untrusted, borrowers, lenders_map

    def _with_borrowers(self, tests: set[str]) -> set[str]:
        _, _, lenders_map = self._borrowing
        if not lenders_map:
            return tests
        out = set(tests)
        for t in tests:
            st, nid = split_stage(t)
            if st and nid in lenders_map:
                good_fams, nid_borrowers = lenders_map[nid]
                if stage_family(st) in good_fams:
                    out |= nid_borrowers
        return out

    def untrusted_tests(
        self,
        worker_file: str,
        launch_markers: tuple[tuple[str, str], ...],
        min_funcs: int,
        untrusted_stage_markers: tuple[str, ...] = (),
    ) -> set[str]:
        raw, borrowers, _ = self._borrowing
        if (
            worker_file == self._worker_sentinel
            and launch_markers == self._launch_markers
            and min_funcs == self._min_funcs
            and untrusted_stage_markers == self._untrusted_stage_markers
        ):
            return raw - borrowers
        return (
            self._db.untrusted_tests(
                worker_file, launch_markers, min_funcs, untrusted_stage_markers
            )
            - borrowers
        )

    def tests_touching_file(self, file: str) -> set[str]:
        return self._with_borrowers(self._db.tests_touching_file(file))

    def tests_touching_func(self, file: str, qualname: str) -> set[str]:
        return self._with_borrowers(self._db.tests_touching_func(file, qualname))

    def tests_touching_functions(self, file: str, exclude: Iterable[str] = ()) -> set[str]:
        return self._with_borrowers(self._db.tests_touching_functions(file, exclude))

    def tests_touching_compiled_ops(self, qualnames: Iterable[str]) -> set[str]:
        return self._with_borrowers(self._db.tests_touching_compiled_ops(qualnames))

    def __getattr__(self, name: str):
        return getattr(self._db, name)


@dataclass
class NativeFileImpact:
    path: str
    status: str = "mapped"
    category: str = ""
    reason: str = ""
    library_load_changed: bool = False
    entries: set[str] = field(default_factory=set)
    consumers: list[PythonRef] = field(default_factory=list)
    excluded_consumers: list[tuple[PythonRef, str]] = field(default_factory=list)
    test_refs: set[str] = field(default_factory=set)
    unregistered_tests: set[str] = field(default_factory=set)
    no_data_consumers: list[str] = field(default_factory=list)
    caller_bounded_consumers: list[str] = field(default_factory=list)
    registration_reads: list[str] = field(default_factory=list)
    unreferenced: set[str] = field(default_factory=set)
    dead: set[str] = field(default_factory=set)
    boundary: str = ""
    fallbacks: Fallbacks = field(default_factory=Fallbacks)
    tests: set[str] = field(default_factory=set)
    has_db: bool = True
    case_count: int | None = None
    cases: dict[str, list[str]] | None = None
    cases_truncated: bool = False

    def decline(self, category: str, reason: str) -> None:
        self.status = "declined"
        self.category = category
        self.reason = reason
        self.tests = set()
        self.case_count = None
        self.cases = None

    def to_json(self) -> dict[str, object]:
        fb_lines = self.fallbacks.lines()
        return {
            "path": self.path,
            "status": self.status,
            "category": self.category,
            "reason": self.reason,
            "library_load_changed": self.library_load_changed,
            "entries": sorted(self.entries),
            "consumers": [str(c) for c in self.consumers[:50]],
            "consumer_count": len(self.consumers),
            "excluded_consumers": [f"{r}: {why}" for r, why in self.excluded_consumers[:50]],
            "excluded_count": len(self.excluded_consumers),
            "test_refs": sorted(self.test_refs)[:50],
            "unregistered_tests": sorted(self.unregistered_tests)[:50],
            "no_data_consumers": self.no_data_consumers[:50],
            "caller_bounded_consumers": self.caller_bounded_consumers[:50],
            "registration_reads": self.registration_reads[:50],
            "unreferenced": sorted(self.unreferenced)[:50],
            "dead": sorted(self.dead)[:50],
            "boundary": self.boundary,
            "box_fallbacks": fb_lines[:50],
            "box_fallback_count": len(fb_lines),
            "case_count": self.case_count if (self.has_db and self.status != "declined") else None,
            "cases": self.cases if (self.has_db and self.status != "declined") else None,
            "cases_truncated": self.cases_truncated,
        }


def shared_native_resources(
    repo_root: Path,
    native_mode: str,
    *,
    read_source: Callable[[str], str | None] | None = None,
    recorded_tests: Callable[[str, int], set[str] | None] | None = None,
) -> tuple[NativeReferenceIndex, PythonBridge]:
    enhanced = native_mode == NATIVE_ENHANCED
    checkout = NativeCheckout(repo_root, read_source=read_source, enhanced=enhanced)
    index = NativeReferenceIndex(checkout, enhanced=enhanced, std_includes_noop=enhanced)
    bridge = PythonBridge(
        repo_root,
        read_source=read_source,
        recorded_tests=recorded_tests,
        exclude_untyped=enhanced,
        members_by_class=enhanced,
    )
    return index, bridge


class NativeSelectionMixin:
    """Mixin for `CoverageSelector` adding `native_impact` and Python no-row enhancements."""

    def _init_native(
        self,
        native_mode: str = DEFAULT_NATIVE_MODE,
        collection_commit: str | None = None,
        native_index: NativeReferenceIndex | None = None,
        python_bridge: PythonBridge | None = None,
        caps: NativeCaps | None = None,
    ) -> None:
        self.native_mode = native_mode
        self.collection_commit = collection_commit or (
            self.db.collection_commit()
            if (self.db is not None and hasattr(self.db, "collection_commit"))
            else None
        )
        enhanced = native_mode == NATIVE_ENHANCED
        self._skip_unchanged_no_row = enhanced
        self._skip_compile_compensation = enhanced
        self._caps = caps or NativeCaps()
        self._native_index = native_index
        self._python_bridge = python_bridge
        self._collection_sources: dict[str, str | None] = {}
        self._git_stuck = False
        if enhanced and self.db is not None and not isinstance(self.db, BorrowedCaptureDB):
            self.db = BorrowedCaptureDB(
                self.db,
                self._worker_sentinel,
                self._launch_markers,
                self._min_funcs,
                self._untrusted_stage_markers,
            )

    def _ensure_native_tools(self) -> tuple[NativeReferenceIndex, PythonBridge]:
        if self._native_index is None or self._python_bridge is None:
            custom_read = (
                None
                if self._read_source == getattr(self, "_read_head", None)
                else self._read_source
            )
            self._native_index, self._python_bridge = shared_native_resources(
                self.repo_root,
                self.native_mode,
                read_source=custom_read,
                recorded_tests=self._recorded_tests,
            )
        else:
            self._python_bridge.recorded_tests = self._recorded_tests
        return self._native_index, self._python_bridge

    def _known_by_family(self) -> dict[str, set[str]]:
        """Known tests by stage family with companion `::<compiled graph ops>` cases removed."""
        if self.db is None:
            return {}
        out: dict[str, set[str]] = {}
        for fam, nodeids in self.db.known_by_family().items():
            cleaned = {n for n in nodeids if not n.endswith(COMPILED_OPS_CASE_SUFFIX)}
            if cleaned:
                out[fam] = cleaned
        return out

    def _recorded_tests(self, path: str, line: int) -> set[str] | None:
        """Return TouchDB function rows for a test-tree `path:line` when recorded in `TouchDB`."""
        if self.db is None:
            return None
        cf = canon(path)
        if not self.db.file_has_touch_rows(cf):
            return None
        source = self._read_source(path)
        if source is None:
            return None
        qualnames, ok = qualnames_for_lines(source, {line})
        if not ok or len(qualnames) != 1:
            return None
        qual = next(iter(qualnames))
        if qual in import_executed_qualnames(source):
            return None
        return set(self.db.tests_touching_func(cf, qual))

    def native_impact(
        self,
        native_files: Iterable[str],
        diffs: Mapping[str, str],
        changed_files: set[str] | None = None,
    ) -> dict[str, NativeFileImpact]:
        """Compute `NativeFileImpact` for each path in `native_files`."""
        files = sorted(set(native_files))
        if not files:
            return {}
        changed = changed_files if changed_files is not None else set(files)
        call_deadline = Deadline.start(self._caps.seconds)
        out: dict[str, NativeFileImpact] = {}
        declines = 0

        # Group cubin archives by directory so they are walked once per directory
        units: list[list[str]] = []
        cubin_groups: dict[str, list[str]] = {}
        for f in files:
            pclass = classify_native_path(f)
            if pclass.kind == TEST_ONLY:
                out[f] = NativeFileImpact(
                    path=f,
                    status="test_only",
                    reason="test-only native file",
                    has_db=self.db is not None,
                    case_count=0 if self.db is not None else None,
                    cases={} if self.db is not None else None,
                )
                continue
            if pclass.kind == CUBIN_ARCHIVE or (
                pclass.kind == JIT_SOURCE and f.startswith("cpp/kernels/fmha_v2/")
            ):
                cubin_groups.setdefault(f.rpartition("/")[0], []).append(f)
            else:
                units.append([f])
        for members in cubin_groups.values():
            units.append(members)

        for unit in units:
            if declines >= NATIVE_DECLINES_TO_STOP:
                for f in unit:
                    imp = NativeFileImpact(path=f, has_db=self.db is not None)
                    imp.decline(
                        NATIVE_NOT_ANALYSED,
                        f"not analysed: {NATIVE_DECLINES_TO_STOP} files already declined",
                    )
                    out[f] = imp
                continue
            file_dl = Deadline.start(self._caps.file_seconds)
            if call_deadline.at <= file_dl.at:
                file_dl = call_deadline
            imp = self._native_unit_impact(unit[0], diffs.get(unit[0], ""), changed, file_dl)
            if imp.status == "declined":
                declines += 1
            for f in unit:
                out[f] = replace(imp, path=f)
        return out

    def _native_unit_impact(
        self,
        path: str,
        raw_diff: str,
        changed_files: set[str],
        deadline: Deadline,
    ) -> NativeFileImpact:
        imp = NativeFileImpact(path=path, has_db=self.db is not None)
        if deadline.passed():
            imp.decline(
                "native_too_broad",
                f"native_too_broad:time:{int(deadline.seconds)}s before {path}",
            )
            return imp
        index, bridge = self._ensure_native_tools()
        try:
            with git_deadline(deadline.at), bridge.within(deadline):
                fc = index.file_change_facts(path, raw_diff, deadline=deadline)
                facts = fc.facts
                imp.library_load_changed = facts.library_load_changed
                imp.fallbacks.merge(facts.fallbacks)
                if facts.limitation:
                    imp.decline(facts.category, facts.limitation)
                    return imp
                if fc.no_op:
                    imp.status = "no_op"
                    imp.reason = "only comments or whitespace changed"
                    imp.case_count = 0 if self.db is not None else None
                    imp.cases = {} if self.db is not None else None
                    return imp

                reach = index.reach(facts, deadline=deadline)
                imp.library_load_changed = imp.library_load_changed or reach.library_load_changed
                imp.fallbacks.merge(reach.fallbacks)
                imp.entries = {e.key() for e in reach.entries}
                imp.dead = {s.name for s in reach.dead}
                if reach.boundary is not None:
                    imp.boundary = reach.boundary.key()
                if reach.limitation:
                    imp.decline(reach.category, reach.limitation)
                    return imp
                if (
                    not reach.entries
                    and not reach.fallbacks.ordered()
                    and not reach.dead
                    and any(s.must_reach and s.kind != "macro" for s in facts.seeds)
                ):
                    imp.decline(
                        "native_unreachable",
                        f"reached seeds in {path} produced no binding entry or box",
                    )
                    return imp

                if reach.entries:
                    br = bridge.resolve(
                        reach.entries,
                        reach.class_members,
                        deadline=deadline,
                    )
                    imp.fallbacks.merge(br.fallbacks)
                    imp.consumers = list(br.consumers)
                    imp.excluded_consumers = list(br.excluded)
                    imp.unreferenced = {e.key() for e in br.unreferenced}
                    if br.limitation:
                        imp.decline(br.category, br.limitation)
                        return imp
                else:
                    br = BridgeResult()

                if self.db is None:
                    imp.status = "mapped"
                    return imp

                # Map boxes (`TEST_FALLBACK`: `ToolFile`, `Mv2Owner`)
                for box in imp.fallbacks.ordered():
                    if box.form != TEST_FALLBACK:
                        continue
                    if isinstance(box, ToolFile):
                        tfiles = bridge.tool_tests(box, br)
                        if br.limitation:
                            imp.decline(br.category, br.limitation)
                            return imp
                        imp.test_refs |= tfiles
                    elif isinstance(box, Mv2Owner):
                        self._add_owner_tests(box, bridge, imp)
                        if imp.status == "declined":
                            return imp

                # Map consumers, compiled ops, and test references
                self._native_tests(reach, br, bridge, changed_files, imp)
                if imp.status == "declined":
                    return imp

                if imp.library_load_changed and (
                    imp.tests or imp.entries or facts.file_class != PREBUILT_ARCHIVE
                ):
                    if not any(
                        not stage_family(split_stage(t)[0]).startswith(ALWAYS_RUN_STAGE_PREFIX)
                        for t in imp.tests
                        if split_stage(t)[0]
                    ):
                        imp.decline(
                            "native_library_load",
                            "library-load change has no GPU stage test",
                        )
                        return imp

                imp.status = "mapped"
                imp.reason = f"mapped to {len(imp.entries)} binding entry(s)"
                self._populate_case_summary(imp)
                return imp
        except GitTimeout as exc:
            if exc.at_deadline:
                imp.decline(
                    "native_too_broad",
                    f"native_too_broad:time:{int(deadline.seconds)}s: {exc}",
                )
            else:
                imp.decline("native_error", str(exc))
            return imp
        except (
            GitError,
            IndexError,
            KeyError,
            ValueError,
            RecursionError,
            OSError,
            subprocess.SubprocessError,
        ) as exc:
            imp.decline("native_error", f"{type(exc).__name__}: {exc}")
            return imp

    def _add_owner_tests(
        self, owner: Mv2Owner, bridge: PythonBridge, imp: NativeFileImpact
    ) -> None:
        for p in sorted(bridge.owner_files(owner)):
            cf = canon(p)
            src = self._read_source(p)
            excl = import_time_qualnames(src) if src else {"<module>"}
            imp.tests |= self.db.tests_touching_functions(cf, excl)
        if owner.torch_namespace:
            self._add_compiled_op_tests({f"{owner.torch_namespace}::"}, imp)
            if imp.status == "declined":
                return
        for sub in owner.test_scopes:
            imp.test_refs.add(sub)

    def _native_tests(
        self,
        reach,
        br: BridgeResult,
        bridge: PythonBridge,
        changed_files: set[str],
        imp: NativeFileImpact,
    ) -> None:
        kernel_only = set() if imp.library_load_changed else reach.kernel_only()
        active_consumers: list[PythonRef] = []
        for ref in br.consumers:
            if ref.kind in ("registration", "listing") and ref.entry in kernel_only:
                imp.registration_reads.append(str(ref))
                continue
            active_consumers.append(ref)

        by_file: dict[str, list[PythonRef]] = {}
        for ref in active_consumers:
            by_file.setdefault(ref.path, []).append(ref)

        for path, refs in sorted(by_file.items()):
            self._consumer_file_tests(path, refs, bridge, changed_files, imp)
            if imp.status == "declined":
                return

        # Compiled graph ops for reached TORCH_OP entries
        torch_ops = {
            f"{e.namespace}::{e.name}"
            for e in reach.entries
            if e.kind == TORCH_OP and e not in br.unreferenced
        }
        if torch_ops:
            self._add_compiled_op_tests(torch_ops, imp)
            if imp.status == "declined":
                return

        # Test references (TouchDB rows + test files)
        imp.tests |= br.test_rows
        for entry, rows in br.listing_test_rows.items():
            if entry in kernel_only:
                imp.registration_reads.append(f"listing rows for {entry.key()}")
            else:
                imp.tests |= rows

        test_paths = set(br.test_paths)
        for entry, tpaths in br.listing_test_paths.items():
            if entry in kernel_only:
                for tp in sorted(tpaths):
                    imp.registration_reads.append(f"{tp} (listing for {entry.key()})")
            else:
                test_paths |= tpaths
        imp.test_refs |= test_paths
        if imp.test_refs:
            t_tests, unreg = self._native_test_impact(imp.test_refs)
            imp.tests |= t_tests
            imp.unregistered_tests.update(unreg)

    def _consumer_file_tests(
        self,
        path: str,
        refs: list[PythonRef],
        bridge: PythonBridge,
        changed_files: set[str],
        imp: NativeFileImpact,
    ) -> None:
        cf = canon(path)
        source = self._read_source(path)
        if source is None:
            imp.decline("native_python_unparsable", f"missing Python source: {path}")
            return
        lines = {r.line for r in refs}
        qualnames, ok = qualnames_for_lines(source, lines)
        if not ok:
            imp.decline("native_python_unparsable", f"unparsable Python source: {path}")
            return

        if not self.db.file_has_touch_rows(cf) and path not in changed_files:
            for qual in sorted(qualnames):
                imp.no_data_consumers.append(f"{cf}::{qual} (no rows in any instrumented test)")
            return

        deferred = deferred_lines(source)
        for ln in sorted(lines):
            if ln in deferred:
                kind, start = deferred[ln]
                imp.decline(
                    "native_python_lambda",
                    f"reference inside deferred {kind} at {path}:{start}",
                )
                return

        import_exec = import_executed_qualnames(source)
        for qual in sorted(qualnames):
            if qual in import_exec:
                if path.startswith("tensorrt_llm/"):
                    if self.db.file_has_touch_rows(cf):
                        imp.library_load_changed = True
                        imp.tests |= (
                            self._no_data_fallback(cf)
                            if self.native_mode == NATIVE_ENHANCED
                            else self.db.tests_touching_file(cf)
                        )
                        imp.no_data_consumers.append(f"{cf}::{qual}")
                        continue
                    imp.decline(
                        "native_python_module_reference",
                        f"import-time reference in product module {path}::{qual}",
                    )
                    return
                # Script in examples/ or scripts/
                excl = import_time_qualnames(source)
                imp.tests |= self.db.tests_touching_functions(cf, excl)
                br_tool = BridgeResult()
                imp.test_refs |= bridge.tool_tests(ToolFile(path), br_tool)
                if br_tool.limitation:
                    imp.decline(br_tool.category, br_tool.limitation)
                    return
                continue
            if "<locals>" in qual and not self.db.records_closures:
                imp.decline("native_python_closure", f"reference inside closure {path}::{qual}")
                return

            if not self.db.file_has_touch_rows(cf):
                if path in changed_files:
                    if self._skip_unchanged_no_row and self._unchanged_since_collection(
                        cf, qual, source
                    ):
                        imp.no_data_consumers.append(f"{cf}::{qual}{UNCHANGED_SINCE_DB}")
                        continue
                    # Try cross-module caller bounding before declining!
                    cross_tests, _ = self._cross_module_caller_impact(
                        path, {qual}, changed_files, bridge
                    )
                    if cross_tests is not None:
                        imp.tests |= cross_tests
                        imp.no_data_consumers.append(f"{cf}::{qual}")
                        imp.caller_bounded_consumers.append(f"{cf}::{qual}")
                        continue
                    imp.decline(
                        "native_zero_touch_consumer",
                        f"changed consumer file has 0 touch rows: {path}::{qual}",
                    )
                    return
                imp.no_data_consumers.append(f"{cf}::{qual} (no rows in any instrumented test)")
                continue

            rows = self.db.tests_touching_func(cf, qual)
            if rows:
                imp.tests |= rows
                continue

            if self._skip_unchanged_no_row and self._unchanged_since_collection(cf, qual, source):
                imp.no_data_consumers.append(f"{cf}::{qual}{UNCHANGED_SINCE_DB}")
                continue

            # 0-row function in a touched file: use local caller graph or cross-module callers (top-level only)
            graph = local_call_graph(source)
            bounded_tests: set[str] | None = None
            local_tests: set[str] | None = None
            has_local_callers = False
            if graph is not None:
                callers, escapes = graph
                has_local_callers = bool(callers.get(qual) or qual in escapes)
                if callers.get(qual) and not bridge.receivers.may_be_called_elsewhere(path, qual):
                    local_tests, _ = self._caller_bound(cf, qual, callers, escapes, set())
            if "." in qual:
                bounded_tests = local_tests
            elif local_tests is not None:
                cross_t, _ = self._cross_module_caller_impact(
                    path, {qual}, changed_files, bridge, allow_empty=True
                )
                if cross_t is not None:
                    bounded_tests = local_tests | cross_t
            elif not has_local_callers:
                bounded_tests, _ = self._cross_module_caller_impact(
                    path, {qual}, changed_files, bridge, allow_test_only=True
                )
            if bounded_tests is not None:
                imp.tests |= bounded_tests | self._compile_compensation(cf)
                imp.no_data_consumers.append(f"{cf}::{qual}")
                imp.caller_bounded_consumers.append(f"{cf}::{qual}")
            else:
                imp.tests |= self._no_data_fallback(cf)
                if "." not in qual:
                    t_imps = bridge.test_importers_of(path, {qual})
                    if t_imps is None:
                        imp.tests |= self.db.tests_touching_file(cf)
                    elif t_imps:
                        t_extra, unreg_extra = self._native_test_impact(t_imps)
                        imp.tests |= t_extra
                        imp.unregistered_tests.update(unreg_extra)
                imp.no_data_consumers.append(f"{cf}::{qual}")

    def _cross_module_caller_impact(
        self,
        path: str,
        qualnames: set[str],
        changed_files: set[str],
        bridge: PythonBridge,
        *,
        allow_test_only: bool = False,
        allow_empty: bool = False,
    ) -> tuple[set[str] | None, list[str]]:
        """Bound a 0-row consumer function or module via its cross-file callers (`ReceiverIndex`)."""
        callers = bridge._cross_file_callers(path, qualnames)
        if callers is None:
            return None, []
        impact: set[str] = set()
        notes: list[str] = []
        for caller_path, _, caller_quals in callers:
            if caller_path in changed_files:
                return None, []
            caller_cf = canon(caller_path)
            if not self.db.file_has_touch_rows(caller_cf):
                notes.append(caller_path)
                continue
            for cq in caller_quals:
                rows = self.db.tests_touching_func(caller_cf, cq)
                if not rows:
                    return None, []
                impact |= rows
            notes.append(caller_path)
        test_imps = bridge.test_importers_of(path, qualnames)
        if test_imps is None:
            return None, []
        if test_imps:
            t_tests, unreg = self._native_test_impact(test_imps)
            if unreg:
                return None, []
            impact |= t_tests
        if not notes and not allow_empty and not (allow_test_only and test_imps):
            return None, []
        return impact, notes

    def _collection_source(self, path: str) -> str | None:
        if path not in self._collection_sources:
            commit = self.collection_commit
            source = None
            if commit and re.fullmatch(r"[0-9a-fA-F]{7,40}", commit) and not self._git_stuck:
                try:
                    source = run_git(["show", f"{commit}:{path}"], self.repo_root)
                except GitTimeout:
                    self._git_stuck = True
                except GitError:
                    source = None
            self._collection_sources[path] = source
        return self._collection_sources[path]

    def _unchanged_since_collection(self, path: str, qualname: str, source: str | None) -> bool:
        if source is None:
            return False
        collected = self._collection_source(path)
        if collected is None:
            return False
        definition = qualname_source(source, qualname)
        return definition is not None and definition == qualname_source(collected, qualname)

    def _compile_anchor_tests(self) -> set[str]:
        if self.db is None:
            return set()
        return self.db.tests_touching_func(
            *COMPILE_TRACED_ANCHOR
        ) | self.db.tests_touching_compiled_ops({ANY_BACKEND})

    def _compile_compensation(self, cf: str) -> set[str]:
        if self._skip_compile_compensation or self.db is None:
            return set()
        return self._compile_anchor_tests() & self.db.tests_touching_file(cf)

    def _add_compiled_op_tests(self, ops: set[str], imp: NativeFileImpact) -> None:
        anchor = self._compile_anchor_tests()
        if not anchor:
            imp.decline(
                "native_compile_anchor",
                "no tests in DB entered the compilation backend",
            )
            return
        if self.db.records_compiled_ops:
            recorded = self.db.tests_touching_compiled_ops({ANY_BACKEND})
            imp.tests |= self.db.tests_touching_compiled_ops(ops | {UNREADABLE_GRAPH}) | (
                anchor - recorded
            )
        else:
            imp.tests |= anchor

    def _native_test_impact(self, test_paths: Iterable[str]) -> tuple[set[str], list[str]]:
        """Map `tests/...` file or directory references to `<family>/<nodeid>` DB entries."""
        known = self._known_by_family()
        impacted: set[str] = set()
        unregistered: list[str] = []
        for raw_path in sorted(set(test_paths)):
            matched = False
            if raw_path in ("tests", "tests/integration"):
                for fam, nodeids in known.items():
                    for nid in nodeids:
                        impacted.add(f"{fam}/{nid}")
                        matched = True
            elif raw_path == "tests/unittest" or raw_path.startswith("tests/unittest/"):
                rel = raw_path[len("tests/") :]
                is_dir = not rel.endswith(".py")
                dir_prefix = rel.rstrip("/") + "/"
                for fam, nodeids in known.items():
                    for nid in nodeids:
                        inner = unwrap_unittest(nid)
                        if inner is None:
                            continue
                        if self._unittest_entry_matches(inner, rel, is_dir, dir_prefix):
                            impacted.add(f"{fam}/{nid}")
                            matched = True
            elif raw_path == "tests/integration/defs" or raw_path.startswith(
                "tests/integration/defs/"
            ):
                rel = raw_path[len("tests/integration/defs") :].lstrip("/")
                if not rel:
                    # Root conftest under tests/integration/defs/ affects all known tests
                    for fam, nodeids in known.items():
                        for nid in nodeids:
                            impacted.add(f"{fam}/{nid}")
                    matched = True
                else:
                    is_dir = not rel.endswith(".py")
                    dir_prefix = rel.rstrip("/") + "/"
                    for fam, nodeids in known.items():
                        for nid in nodeids:
                            file_part = nid.partition("::")[0]
                            if (is_dir and file_part.startswith(dir_prefix)) or (
                                not is_dir and file_part == rel
                            ):
                                impacted.add(f"{fam}/{nid}")
                                matched = True
            if not matched:
                unregistered.append(raw_path)
        return impacted, unregistered

    @staticmethod
    def _unittest_entry_matches(entry: str, rel: str, is_dir: bool, dir_prefix: str) -> bool:
        try:
            tokens = shlex.split(entry)
        except ValueError:
            return True
        if not tokens:
            return False
        ignored: set[str] = set()
        paths: list[str] = []
        skip_next = False
        for idx, tok in enumerate(tokens):
            if skip_next:
                skip_next = False
                continue
            if tok.startswith("--ignore="):
                ignored.add(tok.partition("=")[2].rstrip("/"))
            elif tok == "--ignore" and idx + 1 < len(tokens):
                ignored.add(tokens[idx + 1].rstrip("/"))
                skip_next = True
            elif tok in ("-k", "-m", "-o", "-c", "--rootdir", "--basetemp"):
                skip_next = True
            elif not tok.startswith("-"):
                paths.append(tok.partition("::")[0].rstrip("/"))
        if not is_dir and any(rel == ig or rel.startswith(f"{ig}/") for ig in ignored):
            return False
        for p in paths:
            if is_dir:
                if (
                    p == rel.rstrip("/")
                    or p.startswith(dir_prefix)
                    or dir_prefix.startswith(f"{p}/")
                ):
                    return True
            else:
                if p.endswith(".py"):
                    if p == rel:
                        return True
                elif rel.startswith(f"{p}/"):
                    return True
        return False

    def _populate_case_summary(self, imp: NativeFileImpact) -> None:
        by_fam: dict[str, set[str]] = {}
        for t in imp.tests:
            st, nid = split_stage(t)
            if st and not stage_family(st).startswith(ALWAYS_RUN_STAGE_PREFIX):
                by_fam.setdefault(stage_family(st), set()).add(nid)
        imp.case_count = sum(len(v) for v in by_fam.values())
        cases_out: dict[str, list[str]] = {}
        remaining = NATIVE_CASES_IN_REPORT
        truncated = False
        for fam in sorted(by_fam):
            sorted_nids = sorted(by_fam[fam])
            if len(sorted_nids) > remaining:
                if remaining > 0:
                    cases_out[fam] = sorted_nids[:remaining]
                remaining = 0
                truncated = True
            else:
                cases_out[fam] = sorted_nids
                remaining -= len(sorted_nids)
        imp.cases = cases_out
        imp.cases_truncated = truncated
