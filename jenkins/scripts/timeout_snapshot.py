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

Snapshots ``unfinished_test.txt`` and ``unfinished-sub-unittests-<case_fn>.txt``
into ``timeout_<phase>*.xml`` after each pytest step so reruns do not erase earlier
timeout records. At stage end, ``finalize`` snapshots any remaining unfinished tests
under ``current_phase.txt`` (or ``final``) and writes unresolved records to
``results-timeout.xml``.
"""

import argparse
import glob
import hashlib
import os
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from contextlib import suppress

from generate_timeout_xml import generate_timeout_xml
from pytest_timeout_evidence import load_timeout_evidence

SUB_UNFINISHED_PREFIX = "unfinished-sub-unittests-"
SUB_RESULTS_PREFIX = "results-sub-unittests-"
CURRENT_PHASE_FILE = "current_phase.txt"
SNAPSHOT_FAILED_FILE = "timeout_snapshot_failed.txt"
_SUB_MARK = "-sub-unittests-"
_LIST_DIRECTIVES_RE = re.compile(r"(?:\s+(?:TIMEOUT\s*\(\s*\d+\s*\)|ISOLATION))+\s*$")
_RUN_RANK = 0
_RERUN_RANK = 1
_FINAL_RANK = 2


def unittest_case_filename(case):
    """Keep in sync with _unittest_case_filename in tests/integration/defs/test_unittests.py."""
    prefix = re.sub(r"[/\s\"']+", "-", case)[:63]
    digest = hashlib.sha256(case.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


def step_phase(rerun_tag, rerun):
    """Return the phase name for a step (``regular`` or ``isolated_<i>``)."""
    if rerun_tag == "isolated" or rerun_tag.startswith("isolated_"):
        group = "isolated"
    else:
        group = rerun_tag.replace("_", "-")
    return f"{group}-rerun" if rerun else f"{group}-run"


def begin_step(stage_dir, phase):
    """Record the active step phase so ``finalize`` can attribute a killed step accurately."""
    path = os.path.join(stage_dir, CURRENT_PHASE_FILE)
    try:
        os.makedirs(stage_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(phase + "\n")
    except OSError as e:
        print(f"[timeout_snapshot] {phase}: failed to write {CURRENT_PHASE_FILE}: {e}")


def _read_lines(path):
    try:
        with open(path, encoding="utf-8") as f:
            return list(dict.fromkeys(line.strip() for line in f if line.strip()))
    except (OSError, UnicodeDecodeError):
        return []


def _testcases(path):
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as e:
        print(f"[timeout_snapshot] cannot read {path}: {e}")
        return None
    return list(root.iter("testcase"))


def _merge_testcase(merged, tc):
    """Insert tc into merged, preferring confirmed timeout="1" records on conflict."""
    key = (tc.get("classname", ""), tc.get("name", ""))
    if key not in merged or (tc.get("timeout") == "1" and merged[key].get("timeout") != "1"):
        merged[key] = tc


def _write_timeout_xml(stage_name, tests, out, evidence_file):
    """Write the timeout records of tests to out, merged with existing records."""
    existing = _testcases(out) if os.path.exists(out) else []
    if not existing:
        generate_timeout_xml(stage_name, tests, out, load_timeout_evidence(evidence_file, tests))
        return
    fd, tmp = tempfile.mkstemp(suffix=".xml", dir=os.path.dirname(out) or ".")
    os.close(fd)
    try:
        generate_timeout_xml(stage_name, tests, tmp, load_timeout_evidence(evidence_file, tests))
        merged = {}
        for tc in existing:
            _merge_testcase(merged, tc)
        for tc in _testcases(tmp) or []:
            _merge_testcase(merged, tc)
    finally:
        with suppress(FileNotFoundError):
            os.remove(tmp)
    write_timeout_results(stage_name, list(merged.values()), out)


def snapshot(stage_dir, stage_name, phase, evidence_file=None):
    """Write timeout_<phase>.xml and timeout_<phase>-sub-unittests-<case_fn>.xml.

    Existing records in the same phase file are kept and merged with new ones.
    """
    stage_name = stage_name or ""
    written = []
    outer = _read_lines(os.path.join(stage_dir, "unfinished_test.txt"))
    if outer:
        out = os.path.join(stage_dir, f"timeout_{phase}.xml")
        _write_timeout_xml(stage_name, outer, out, evidence_file)
        written.append(out)

    for path in sorted(glob.glob(os.path.join(stage_dir, SUB_UNFINISHED_PREFIX + "*.txt"))):
        case_fn = os.path.basename(path)[len(SUB_UNFINISHED_PREFIX) : -len(".txt")]
        tests = _read_lines(path)
        if tests:
            out = os.path.join(stage_dir, f"timeout_{phase}{_SUB_MARK}{case_fn}.xml")
            _write_timeout_xml(stage_name, tests, out, evidence_file)
            written.append(out)
    return written


def copy_subtests(stage_dir, phase, rerun_lists):
    """Copy results-sub-unittests-*.xml for non-MoE unittest cases scheduled to rerun."""
    cases = []
    for path in rerun_lists:
        for line in _read_lines(path):
            case = _LIST_DIRECTIVES_RE.sub("", line).strip()
            case_path = case.rstrip("/")
            if (
                case.startswith("unittest/")
                and case_path != "unittest/_torch/moe"
                and not case_path.startswith("unittest/_torch/moe/")
            ):
                cases.append(case)

    copied = []
    for case in dict.fromkeys(cases):
        case_fn = unittest_case_filename(case)
        src = os.path.join(stage_dir, f"{SUB_RESULTS_PREFIX}{case_fn}.xml")
        if not os.path.exists(src):
            continue
        dst = os.path.join(stage_dir, f"snapshot-{phase}-{SUB_RESULTS_PREFIX}{case_fn}.xml")
        shutil.copyfile(src, dst)
        copied.append(dst)
    return copied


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


def end_step(stage_dir, stage_name, phase, evidence_file=None, rerun_lists=()):
    """Snapshot, copy sub-test results to be rerun, then clear unfinished files.

    A failed snapshot keeps the unfinished files for ``finalize`` and removes the
    phase marker so leftovers fall back to ``final``. Returns whether it cleared.
    """
    phase_marker = os.path.join(stage_dir, CURRENT_PHASE_FILE)
    try:
        snapshot(stage_dir, stage_name, phase, evidence_file)
        copy_subtests(stage_dir, phase, rerun_lists)
    except (OSError, ET.ParseError, ValueError) as e:
        print(f"[timeout_snapshot] {phase}: snapshot failed, unfinished files kept: {e}")
        try:
            with open(os.path.join(stage_dir, SNAPSHOT_FAILED_FILE), "a", encoding="utf-8") as f:
                f.write(f"{phase}: {e}\n")
        except OSError as write_err:
            print(
                f"[timeout_snapshot] {phase}: failed to write {SNAPSHOT_FAILED_FILE}: {write_err}"
            )
        with suppress(FileNotFoundError):
            os.remove(phase_marker)
        return False
    clear(stage_dir)
    with suppress(FileNotFoundError):
        os.remove(phase_marker)
    return True


def _real_results(path):
    cases = _testcases(path)
    if cases is None:
        return set()
    return {
        (tc.get("classname", ""), tc.get("name", ""))
        for tc in cases
        if tc.get("unfinished_test") is None
    }


def unresolved_timeouts(stage_dir):
    """Return timeout testcases that have no real result in the same or a later step."""
    outer_results = []  # (rank, keys)
    for path in [os.path.join(stage_dir, "results.xml")] + sorted(
        glob.glob(os.path.join(stage_dir, "results_isolated_*.xml"))
    ):
        if os.path.exists(path):
            outer_results.append((_RUN_RANK, _real_results(path)))
    for path in sorted(glob.glob(os.path.join(stage_dir, "rerun", "*", "rerun_results_*.xml"))):
        outer_results.append((_RERUN_RANK, _real_results(path)))

    # The current file holds the latest version of a case: the rerun overwrites it.
    sub_results = {}
    for path in sorted(glob.glob(os.path.join(stage_dir, SUB_RESULTS_PREFIX + "*.xml"))):
        case_fn = os.path.basename(path)[len(SUB_RESULTS_PREFIX) : -len(".xml")]
        sub_results[case_fn] = _real_results(path)

    kept = {}
    for path in sorted(glob.glob(os.path.join(stage_dir, "timeout_*.xml"))):
        base = os.path.basename(path)[len("timeout_") : -len(".xml")]
        phase, case_fn = base.split(_SUB_MARK, 1) if _SUB_MARK in base else (base, None)
        if phase == "final":
            rank = _FINAL_RANK
        elif phase.endswith("-rerun"):
            rank = _RERUN_RANK
        else:
            rank = _RUN_RANK
        for tc in _testcases(path) or []:
            key = (tc.get("classname", ""), tc.get("name", ""))
            if case_fn is None:
                resolved = any(r >= rank and key in keys for r, keys in outer_results)
            else:
                resolved = rank < _FINAL_RANK and key in sub_results.get(case_fn, set())
            if not resolved:
                _merge_testcase(kept, tc)
    return list(kept.values())


def write_timeout_results(stage_name, testcases, output):
    if not testcases:
        with suppress(FileNotFoundError):
            os.remove(output)
        return
    timeout = sum(int(tc.get("timeout", "0")) for tc in testcases)
    total_time = sum(float(tc.get("time", "0")) for tc in testcases)
    suite = ET.Element(
        "testsuite",
        {
            "name": stage_name or "",
            "errors": str(len(testcases)),
            "failures": "0",
            "skipped": "0",
            "tests": str(len(testcases)),
            "unfinished_test": str(len(testcases)),
            "timeout": str(timeout),
            "terminated_unexpectedly": str(len(testcases) - timeout),
            "time": f"{total_time:.2f}",
        },
    )
    suite.extend(testcases)
    root = ET.Element("testsuites")
    root.append(suite)
    ET.indent(root)
    fd, tmp = tempfile.mkstemp(suffix=".xml", dir=os.path.dirname(output) or ".")
    os.close(fd)
    try:
        ET.ElementTree(root).write(tmp, encoding="utf-8", xml_declaration=True)
        os.chmod(tmp, 0o644)
        os.replace(tmp, output)
    except BaseException:
        with suppress(FileNotFoundError):
            os.remove(tmp)
        raise


def finalize(stage_dir, stage_name, evidence_file=None, snapshot_unfinished=True):
    """Snapshot leftover unfinished tests (unless disabled), then write results-timeout.xml."""
    if snapshot_unfinished:
        lines = _read_lines(os.path.join(stage_dir, CURRENT_PHASE_FILE))
        phase = lines[0] if lines else "final"
        snapshot(stage_dir, stage_name, phase, evidence_file)
        _remove_empty_sub_unfinished(stage_dir)
    output = os.path.join(stage_dir, "results-timeout.xml")
    if not glob.glob(os.path.join(stage_dir, "timeout_*.xml")):
        if os.path.exists(output):
            print(f"[timeout_snapshot] no timeout_*.xml snapshots found; keeping existing {output}")
            return _testcases(output) or []
        return []
    remaining = unresolved_timeouts(stage_dir)
    print(f"[timeout_snapshot] {len(remaining)} timeout record(s) without a real result")
    write_timeout_results(stage_name, remaining, output)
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
    p.add_argument(
        "--no-snapshot",
        action="store_true",
        help="skip snapshotting live unfinished files; only reconcile existing timeout_*.xml",
    )
    args = parser.parse_args()
    finalize(
        args.stage_dir,
        args.stage_name,
        args.timeout_evidence_file,
        snapshot_unfinished=not args.no_snapshot,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
