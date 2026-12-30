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
"""Per-step timeout snapshots and final reconciliation for a test stage.

Saves raw unfinished test nodeids after each pytest step under
``timeout_snapshots/`` so reruns do not erase earlier timeout records.
At stage end, ``finalize`` snapshots any remaining unfinished tests under
``current_phase.txt`` (or ``final``), reconciles them against real JUnit
results, and writes unresolved records to ``results-timeout.xml`` with full
timeout evidence.
"""

import argparse
import glob
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from contextlib import suppress

from generate_timeout_xml import generate_timeout_xml, parse_xml_classname_name_file_from_testname
from pytest_timeout_evidence import timeout_evidence_from_lines
from test_rerun import update_junit_counts

SNAPSHOTS_DIR = "timeout_snapshots"
SUB_UNFINISHED_PREFIX = "unfinished-sub-unittests-"
SUB_RESULTS_PREFIX = "results-sub-unittests-"
CURRENT_PHASE_FILE = "current_phase.txt"
_SUB_MARK = "-sub-unittests-"
_RUN_RANK = 0
_RERUN_RANK = 1
_FINAL_RANK = 2


def step_phase(rerun_tag, rerun):
    """Return the phase name for a step (``regular`` or ``isolated_<i>``)."""
    if rerun_tag == "isolated" or rerun_tag.startswith("isolated_"):
        group = "isolated"
    else:
        group = rerun_tag.replace("_", "-")
    return f"{group}-rerun" if rerun else f"{group}-run"


def _atomic_write_text(path, content):
    parent = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        with suppress(FileNotFoundError):
            os.remove(tmp)
        raise


def begin_step(stage_dir, phase):
    """Record the active step phase so ``finalize`` attributes a killed step accurately."""
    path = os.path.join(stage_dir, CURRENT_PHASE_FILE)
    try:
        os.makedirs(stage_dir, exist_ok=True)
        _atomic_write_text(path, phase + "\n")
    except OSError as e:
        print(f"[timeout_snapshot] {phase}: failed to write {CURRENT_PHASE_FILE}: {e}")


def _read_lines(path):
    """Return deduplicated non-empty lines, or ``[]`` only when ``path`` is missing."""
    try:
        with open(path, encoding="utf-8") as f:
            return list(dict.fromkeys(line.strip() for line in f if line.strip()))
    except FileNotFoundError:
        return []


def _snapshot_paths(stage_dir):
    return sorted(glob.glob(os.path.join(stage_dir, SNAPSHOTS_DIR, "*.txt")))


def _merge_nodeids(path, tests):
    """Append deduplicated raw nodeids into ``path`` atomically."""
    existing = _read_lines(path)
    merged = list(dict.fromkeys(existing + tests))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _atomic_write_text(path, "".join(f"{test}\n" for test in merged))


def snapshot(stage_dir, phase, best_effort=False):
    """Save unfinished nodeids to ``timeout_snapshots/<phase>*.txt``.

    Existing nodeids in the same phase file are kept and merged with new ones.
    When ``best_effort`` is True, read or write errors log a warning and keep
    the unreadable files in place instead of raising.
    Return the written paths and whether all inputs were saved.
    """
    snap_dir = os.path.join(stage_dir, SNAPSHOTS_DIR)
    written = []
    complete = True
    sources = [(os.path.join(stage_dir, "unfinished_test.txt"), f"{phase}.txt")]
    for path in sorted(glob.glob(os.path.join(stage_dir, SUB_UNFINISHED_PREFIX + "*.txt"))):
        case_fn = os.path.basename(path)[len(SUB_UNFINISHED_PREFIX) : -len(".txt")]
        sources.append((path, f"{phase}{_SUB_MARK}{case_fn}.txt"))

    for src, dst_name in sources:
        try:
            tests = _read_lines(src)
            if tests:
                out = os.path.join(snap_dir, dst_name)
                _merge_nodeids(out, tests)
                written.append(out)
        except (OSError, UnicodeDecodeError) as e:
            if not best_effort:
                raise
            complete = False
            print(f"[timeout_snapshot] {phase}: cannot snapshot {src}, keeping file: {e}")
    return written, complete


def _remove_empty_sub_unfinished(stage_dir):
    for path in sorted(glob.glob(os.path.join(stage_dir, SUB_UNFINISHED_PREFIX + "*.txt"))):
        try:
            with open(path, encoding="utf-8") as f:
                is_empty = not f.read().strip()
        except (OSError, UnicodeDecodeError):
            continue
        if is_empty:
            with suppress(FileNotFoundError):
                os.remove(path)


def clear(stage_dir):
    outer = os.path.join(stage_dir, "unfinished_test.txt")
    if os.path.exists(outer):
        with open(outer, "w", encoding="utf-8"):
            pass
    for path in sorted(glob.glob(os.path.join(stage_dir, SUB_UNFINISHED_PREFIX + "*.txt"))):
        with suppress(FileNotFoundError):
            os.remove(path)


def end_step(stage_dir, phase):
    """Snapshot raw unfinished nodeids for ``phase``, then clear unfinished files.

    A failed snapshot keeps unfinished files for ``finalize`` and removes the
    phase marker so leftovers fall back to ``final``. Returns whether it cleared.
    """
    phase_marker = os.path.join(stage_dir, CURRENT_PHASE_FILE)
    try:
        snapshot(stage_dir, phase)
    except (OSError, UnicodeDecodeError) as e:
        print(f"[timeout_snapshot] {phase}: snapshot failed, unfinished files kept: {e}")
        with suppress(FileNotFoundError):
            os.remove(phase_marker)
        return False
    clear(stage_dir)
    with suppress(FileNotFoundError):
        os.remove(phase_marker)
    return True


def _testcases(path):
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as e:
        print(f"[timeout_snapshot] cannot read {path}: {e}")
        return None
    return list(root.iter("testcase"))


def _real_results(path):
    cases = _testcases(path)
    if cases is None:
        return set()
    return {
        (tc.get("classname", ""), tc.get("name", ""))
        for tc in cases
        if tc.get("unfinished_test") is None
    }


def unresolved_timeouts(stage_dir, stage_name):
    """Return unresolved nodeids and whether every snapshot was read successfully."""
    stage_name = stage_name or ""
    outer_results = []  # (rank, keys)
    for path in [os.path.join(stage_dir, "results.xml")] + sorted(
        glob.glob(os.path.join(stage_dir, "results_isolated_*.xml"))
    ):
        if os.path.exists(path):
            outer_results.append((_RUN_RANK, _real_results(path)))
    for path in sorted(glob.glob(os.path.join(stage_dir, "rerun", "*", "rerun_results_*.xml"))):
        outer_results.append((_RERUN_RANK, _real_results(path)))

    # The current file holds the latest version of a case: a rerun overwrites it.
    sub_results = {}
    for path in sorted(glob.glob(os.path.join(stage_dir, SUB_RESULTS_PREFIX + "*.xml"))):
        case_fn = os.path.basename(path)[len(SUB_RESULTS_PREFIX) : -len(".xml")]
        sub_results[case_fn] = _real_results(path)

    snap_paths = _snapshot_paths(stage_dir)
    readable_files = 0
    kept = {}
    for path in snap_paths:
        base = os.path.basename(path)[: -len(".txt")]
        phase, case_fn = base.split(_SUB_MARK, 1) if _SUB_MARK in base else (base, None)
        if phase == "final":
            rank = _FINAL_RANK
        elif phase.endswith("-rerun"):
            rank = _RERUN_RANK
        else:
            rank = _RUN_RANK
        try:
            nodeids = _read_lines(path)
        except (OSError, UnicodeDecodeError) as e:
            print(f"[timeout_snapshot] cannot read {path}: {e}")
            continue
        readable_files += 1
        for nodeid in nodeids:
            classname, name, _ = parse_xml_classname_name_file_from_testname(nodeid, stage_name)
            key = (classname, name)
            if case_fn is None:
                resolved = any(r >= rank and key in keys for r, keys in outer_results)
            else:
                resolved = rank < _FINAL_RANK and key in sub_results.get(case_fn, set())
            if not resolved:
                kept.setdefault(key, nodeid)

    return list(kept.values()), readable_files == len(snap_paths)


def _iter_step_log_lines(stage_dir):
    for log_path in sorted(glob.glob(os.path.join(stage_dir, "rerun", "*", "*.log"))):
        try:
            with open(log_path, encoding="utf-8", errors="replace") as f:
                yield from f
        except OSError:
            continue


def _load_evidence(stage_dir, evidence_file, nodeids):
    if evidence_file:
        try:
            with open(evidence_file, encoding="utf-8", errors="replace") as f:
                if f.read(1):
                    f.seek(0)
                    # Missing timeout entries can indicate a later attempt that crashed.
                    # Do not restore an earlier timeout from the step logs.
                    return timeout_evidence_from_lines(f, nodeids)
        except FileNotFoundError:
            pass
        except OSError as e:
            print(f"[timeout_snapshot] cannot read authoritative evidence {evidence_file}: {e}")
            return {}
    return timeout_evidence_from_lines(_iter_step_log_lines(stage_dir), nodeids)


def write_timeout_results(stage_name, nodeids, output, test_timeouts=None, preserve_existing=False):
    """Write ``output`` atomically from ``nodeids``, or remove it when empty."""
    if not nodeids:
        if not preserve_existing:
            with suppress(FileNotFoundError):
                os.remove(output)
        return
    parent = os.path.dirname(output) or "."
    fd, tmp = tempfile.mkstemp(suffix=".xml.tmp", dir=parent)
    os.close(fd)
    try:
        generate_timeout_xml(stage_name or "", nodeids, tmp, test_timeouts)
        if preserve_existing and os.path.exists(output):
            old_cases = _testcases(output)
            if old_cases is None:
                raise OSError(f"Cannot merge unreadable timeout report: {output}")
            tree = ET.parse(tmp)
            suite = tree.getroot().find("testsuite")
            if suite is None:
                raise ValueError("Generated timeout report has no testsuite")
            cases = {(tc.get("classname", ""), tc.get("name", "")): tc for tc in old_cases}
            for tc in suite.findall("testcase"):
                cases[(tc.get("classname", ""), tc.get("name", ""))] = tc
            suite[:] = list(cases.values())
            update_junit_counts(suite)
            for attr in ("unfinished_test", "timeout", "terminated_unexpectedly"):
                suite.set(attr, str(sum(int(tc.get(attr, "0")) for tc in cases.values())))
            suite.set("time", f"{sum(float(tc.get('time', '0')) for tc in cases.values()):.2f}")
            tree.write(tmp, encoding="utf-8", xml_declaration=True)
        os.chmod(tmp, 0o644)
        os.replace(tmp, output)
    except BaseException:
        with suppress(FileNotFoundError):
            os.remove(tmp)
        raise


def _finalize_timeouts(stage_dir, stage_name, evidence_file):
    """Snapshot leftover unfinished tests, then write ``results-timeout.xml``."""
    phase_path = os.path.join(stage_dir, CURRENT_PHASE_FILE)
    try:
        lines = _read_lines(phase_path)
        phase = lines[0] if lines else "final"
    except (OSError, UnicodeDecodeError) as e:
        print(f"[timeout_snapshot] cannot read {phase_path}, using phase 'final': {e}")
        phase = "final"
    _, live_complete = snapshot(stage_dir, phase, best_effort=True)
    _remove_empty_sub_unfinished(stage_dir)

    output = os.path.join(stage_dir, "results-timeout.xml")
    if not _snapshot_paths(stage_dir):
        if os.path.exists(output):
            print(
                f"[timeout_snapshot] no {SNAPSHOTS_DIR}/*.txt snapshots found; keeping existing {output}"
            )
        return []

    remaining, complete = unresolved_timeouts(stage_dir, stage_name)
    complete = complete and live_complete
    if not complete and os.path.exists(output):
        print(f"[timeout_snapshot] incomplete snapshots; preserving old records in {output}")

    print(f"[timeout_snapshot] {len(remaining)} timeout record(s) without a real result")
    test_timeouts = _load_evidence(stage_dir, evidence_file, remaining) if remaining else {}
    try:
        write_timeout_results(
            stage_name, remaining, output, test_timeouts, preserve_existing=not complete
        )
    except (OSError, ET.ParseError, ValueError) as e:
        print(
            f"[timeout_snapshot] WARNING: cannot update {output}; keeping existing report and snapshots: {e}"
        )
    return remaining


def prune_unfinished_results(stage_dir, stage_name):
    """Remove superseded attempt records from the stage's published ordinary reports.

    A confirmed unresolved timeout replaces earlier ordinary results, even without an unfinished marker.
    Keep other marked records unless a completed result or a synthetic timeout replaces them.
    Raw rerun XMLs and rerun history reports remain available for diagnosis.
    """
    timeout_xml = os.path.join(stage_dir, "results-timeout.xml")
    replacements = set()
    current_timeouts = set()
    if os.path.exists(timeout_xml):
        replacements.update(
            (tc.get("classname", ""), tc.get("name", "")) for tc in (_testcases(timeout_xml) or [])
        )
        remaining, _ = unresolved_timeouts(stage_dir, stage_name)
        current_timeouts = {
            parse_xml_classname_name_file_from_testname(nodeid, stage_name)[:2]
            for nodeid in remaining
        } & replacements
    trees = {}
    for path in sorted(glob.glob(os.path.join(stage_dir, "results*.xml"))):
        if os.path.basename(path).startswith("results-timeout"):
            continue
        try:
            tree = ET.parse(path)
        except (OSError, ET.ParseError) as e:
            print(f"[timeout_snapshot] cannot prune {path}: {e}")
            continue
        trees[path] = tree
        replacements.update(
            (tc.get("classname", ""), tc.get("name", ""))
            for tc in tree.getroot().iter("testcase")
            if tc.get("unfinished_test") is None
        )

    for path, tree in trees.items():
        removed = False
        for parent in tree.getroot().iter():
            for tc in list(parent):
                key = (tc.get("classname", ""), tc.get("name", ""))
                if tc.tag == "testcase" and (
                    key in current_timeouts
                    or (tc.get("unfinished_test") is not None and key in replacements)
                ):
                    parent.remove(tc)
                    removed = True
        if not removed:
            continue
        update_junit_counts(tree.getroot())
        fd, tmp = tempfile.mkstemp(suffix=".xml.tmp", dir=stage_dir)
        try:
            with os.fdopen(fd, "wb") as f:
                tree.write(f, encoding="utf-8", xml_declaration=True)
            os.chmod(tmp, 0o644)
            os.replace(tmp, path)
        finally:
            with suppress(FileNotFoundError):
                os.remove(tmp)


def finalize(stage_dir, stage_name, evidence_file=None, *, prune_results=True):
    """Reconcile timeout records and prepare the stage's final published reports."""
    remaining = _finalize_timeouts(stage_dir, stage_name, evidence_file)
    if prune_results:
        prune_unfinished_results(stage_dir, stage_name)
    return remaining


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser(
        "finalize",
        help="snapshot leftovers under current_phase.txt (or 'final'), then write results-timeout.xml",
    )
    p.add_argument("--stage-dir", required=True)
    p.add_argument("--stage-name", required=True)
    p.add_argument("--timeout-evidence-file", default=None)
    args = parser.parse_args()
    finalize(args.stage_dir, args.stage_name, args.timeout_evidence_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
