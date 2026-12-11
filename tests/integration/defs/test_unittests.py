# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import collections
import dataclasses
import hashlib
import json
import os
import re
import shlex
import time
import uuid
import warnings
from subprocess import CalledProcessError
from typing import NoReturn, Optional

from defs.conftest import tests_path

_MAX_CULPRITS = 20


def merge_report(base_file, extra_file, output_file, is_retry=False):
    import xml.etree.ElementTree as ElementTree

    base = ElementTree.parse(base_file)
    try:
        extra = ElementTree.parse(extra_file)
    except FileNotFoundError:
        return

    base_suite = base.getroot().find('testsuite')
    extra_suite = extra.getroot().find('testsuite')
    if base_suite is None or extra_suite is None:
        raise ValueError("Both JUnit reports must contain a testsuite")

    def merge_attr(name, type_=int):
        base_suite.attrib[name] = str(
            type_(base_suite.attrib[name]) + type_(extra_suite.attrib[name]))

    merge_attr("time", type_=float)

    properties = base_suite.find('properties')
    complete = base_suite.find(
        "properties/property[@name='pytest_session_complete']")
    extra_complete = extra_suite.find(
        "properties/property[@name='pytest_session_complete']")
    report_id = base_suite.find(
        "properties/property[@name='unittest_report_id']")
    extra_id = extra_suite.find(
        "properties/property[@name='unittest_report_id']")
    session_complete = (complete is not None and complete.get('value') == 'true'
                        and extra_complete is not None
                        and extra_complete.get('value') == 'true'
                        and report_id is not None
                        and bool(report_id.get('value'))
                        and extra_id is not None
                        and report_id.get('value') == extra_id.get('value'))
    for completion in (complete, extra_complete):
        if completion is not None:
            completion.set('value', str(session_complete).lower())

    if is_retry:
        base_suite.attrib['failures'] = extra_suite.attrib['failures']
        # pytest may generate testcase node without classname or name attribute when worker crashed catastrophically.
        # Simply ignore these nodes since they are not meaningful.
        extra_suite_nodes = [
            element for element in extra_suite if 'name' in element.attrib
        ]
        case_names = {(element.attrib['classname'], element.attrib['name'])
                      for element in extra_suite_nodes}
        base_suite[:] = [
            element for element in base_suite if 'name' in element.attrib
            if (element.attrib['classname'],
                element.attrib['name']) not in case_names
        ] + extra_suite_nodes
        if properties is not None:
            base_suite.insert(0, properties)
    else:
        merge_attr("errors")
        merge_attr("failures")
        merge_attr("skipped")
        merge_attr("tests")
        base_suite[:] = list(base_suite) + list(extra_suite)

    temp_file = f"{output_file}.tmp"
    base.write(temp_file, encoding="UTF-8", xml_declaration=True)
    os.replace(temp_file, output_file)
    os.remove(extra_file)


def _junit_all_tests_skipped(xml_path: str) -> bool:
    """Whether every named testcase in a JUnit report was skipped.

    The inner pytest exits 0 in that case, so ``test_unittests_v2`` would
    otherwise be recorded as PASSED. A missing, empty, malformed, or mixed
    report returns False.

    Counts ``skipped`` elements on the testcases. pytest's ``LogXML`` records
    a non-strict xfail as ``<skipped type="pytest.xfail">`` and includes it in
    the suite ``skipped`` attribute, but those tests ran. ``PeriodicJUnitXML``
    always writes the suite counts, so this does not read them.
    """
    import xml.etree.ElementTree as ElementTree
    try:
        root = ElementTree.parse(xml_path).getroot()
    except (OSError, ElementTree.ParseError):
        return False
    cases = [case for case in root.iter("testcase") if case.get("name")]
    skipped = 0
    for case in cases:
        if case.find("failure") is not None or case.find("error") is not None:
            return False
        skipped_node = case.find("skipped")
        if (skipped_node is not None
                and skipped_node.get("type") != "pytest.xfail"):
            skipped += 1
    return len(cases) > 0 and skipped == len(cases)


def _junit_culprits(xml_path: str) -> list[str]:
    """Names of failed/errored tests in a JUnit report.

    So a whole-case failure still names the specific culprit test(s) for
    CI/triage attribution.
    """
    import xml.etree.ElementTree as ElementTree
    try:
        root = ElementTree.parse(xml_path).getroot()
    except (OSError, ElementTree.ParseError):
        return []
    culprits = []
    for tc in root.iter('testcase'):
        if not tc.get('name'):
            continue
        kind = 'FAILED' if tc.find('failure') is not None else (
            'ERROR' if tc.find('error') is not None else None)
        if kind:
            culprits.append(
                f"{kind} {tc.get('classname', '')}::{tc.get('name')}")
    return culprits


def _nodeid_matches_case(nodeid: str, case_selector: str) -> bool:
    """Whether a possibly stage-prefixed node ID belongs to a case selector."""
    node_path, node_separator, node_selection = nodeid.partition("::")
    case_path, case_separator, case_selection = case_selector.partition("::")

    if case_separator:
        path_matches = (node_path == case_path
                        or node_path.endswith("/" + case_path))
    else:
        path_matches = f"/{case_path}/" in f"/{node_path}/"
    if not path_matches:
        return False

    if not case_separator:
        return True
    if not node_separator:
        return False
    if node_selection == case_selection:
        return True
    if "[" in case_selection:
        return False
    return (node_selection.startswith(case_selection + "::")
            or node_selection.startswith(case_selection + "["))


def _fail_unittests(reason: str,
                    output_xml: str,
                    output_dir: str,
                    case: str,
                    unfinished_test_path: Optional[str] = None) -> NoReturn:
    """Raise a unittest failure naming the specific culprit test(s).

    Culprits are failed/errored tests from the JUnit report, plus tests from
    this case that were still in flight when a fatal OOM/timeout killed the run
    (nodeids left by --periodic-save-unfinished-test).

    unfinished_test_path is where the run recorded its unfinished tests; it
    defaults to the shared unfinished_test.txt in output_dir. That default is
    shared per node and only cleared on teardown, so it may retain stale
    entries from other cases; it is filtered to this case's test path(s).
    Reading it is best-effort and never masks the original failure.
    """
    junit_culprits = _junit_culprits(output_xml)
    in_flight_culprits = []
    unfinished = unfinished_test_path or os.path.join(output_dir,
                                                      "unfinished_test.txt")
    case_selectors = []
    for arg in shlex.split(case):
        selector = arg.rstrip("/")
        path = selector.split("::", 1)[0]
        if "/" in path or path.endswith(".py"):
            case_selectors.append(selector)
    try:
        with open(unfinished, encoding="utf-8") as f:
            for line in f:
                nodeid = line.strip()
                if not nodeid:
                    continue
                if not case_selectors or any(
                        _nodeid_matches_case(nodeid, selector)
                        for selector in case_selectors):
                    in_flight_culprits.append("IN-FLIGHT " + nodeid)
    except (OSError, UnicodeDecodeError):
        pass
    # A fatal retry's in-flight node is the strongest signal. Put it ahead of
    # the earlier JUnit failures so the display cap cannot hide it, and remove
    # duplicate unfinished records left by an interrupted cleanup.
    culprits = list(dict.fromkeys(in_flight_culprits + junit_culprits))
    if culprits:
        displayed_culprits = ", ".join(culprits[:_MAX_CULPRITS])
        omitted_culprits = len(culprits) - _MAX_CULPRITS
        if omitted_culprits > 0:
            displayed_culprits += f" (+{omitted_culprits} more)"
        reason += "; culprit test(s): " + displayed_culprits
    raise AssertionError(reason)


def _parallel_config_key(case: str) -> str:
    """The agg_unit_mem_df.csv lookup key for a unittest case.

    ``--ignore=<path>`` arguments only drop tests from a case, so they do not
    change its parallel factor. Stripping them keeps a CSV row matching when a
    test list adds or removes ignored paths. Other arguments, such as quoted
    ``-k`` expressions, are kept as they are.
    """
    return re.sub(r'\s+--ignore=\S+', '', case).strip()


def _stage_unittest_markexpr(markexpr: Optional[str],
                             stage_name: Optional[str]) -> Optional[str]:
    """The unittest mark expression for a CI stage.

    Unit tests marked ``post_merge`` run only in Post-Merge stages, which
    ``getMakoArgsFromStageName`` in ``jenkins/L0_Test.groovy`` recognizes by
    "Post-Merge" in the stage name. Every other CI stage leaves them out. A run
    without a stage name (a local run) keeps the expression unchanged.
    """
    if not stage_name or "Post-Merge" in stage_name:
        return markexpr
    if markexpr:
        return f"({markexpr}) and not post_merge"
    return "not post_merge"


def _unittest_case_filename(case: str) -> str:
    """Keep artifacts readable and distinguish full entries with a shared prefix."""
    prefix = re.sub(r'[/\s"\']+', '-', case)[:63]
    digest = hashlib.sha256(case.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


# pytest.ExitCode.NO_TESTS_COLLECTED, without importing pytest at module scope.
_PYTEST_NO_TESTS_COLLECTED = 5


def _read_no_xdist_tests(path: str) -> Optional[list[str]]:
    """Read and remove the node IDs a parallel phase left for the serial phase.

    The parallel phase of a worker run deselects tests marked ``no_xdist`` and
    lists them in this file, which is empty when there are none. ``None`` means
    there is no file: the workers stopped before collection finished, so whether
    the bundle has such tests is unknown.
    """
    try:
        with open(path, encoding="utf-8") as f:
            nodeids = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        return None
    os.remove(path)
    return nodeids


@dataclasses.dataclass
class _S3Logs:
    """Where the test logs of an inner run wait for upload."""
    module: object
    secret_key: Optional[str]
    output_dir: str


def _inner_test_prefix(config) -> str:
    """The --test-prefix of the inner pytest; it prefixes the inner node IDs."""
    my_test_prefix = config.getoption("--test-prefix")
    if my_test_prefix:
        return f"{my_test_prefix}/unittest"
    return "unittest"


def _inner_pytest_options(request, test_root: str, output_dir: str, name: str,
                          dry_run: bool):
    """The inner pytest options shared by the run of one entry and of a batch.

    ``name`` keys the run's S3 log directories. Returns the options and the
    ``_S3Logs`` to drain after the run, or None when logs are not uploaded.
    """
    waives_file = request.config.getoption("--waives-file")
    run_ray = request.config.getoption("--run-ray")

    command = [
        '-m',
        'pytest',
        f"--ignore={test_root}/integration",
        "-vv",
        "--tb=short",
        "-rF",
        "--timeout=2400",
        "--timeout-method=thread",
        "--periodic-junit",
        "--periodic-batch-size=1",
        "--periodic-save-unfinished-test",
        "--periodic-hang-traceback",
        f"--test-prefix={_inner_test_prefix(request.config)}",
    ]

    if dry_run:
        command += ['--collect-only']

    if waives_file:
        waives_file = os.path.abspath(waives_file)
        command += [f"--waives-file={waives_file}"]

    if run_ray:
        command += ["--run-ray"]

    s3_logs = None
    s3_upload_path = request.config.getoption("--s3-upload-path", default=None)
    if s3_upload_path:
        from test_common import s3_output as s3_output_module

        inner_output_dir = os.path.join(output_dir, "inner-s3", name)
        inner_upload_path = os.path.join(s3_upload_path, "inner", name)
        command += [
            "--capture=fd",
            f"--output-dir={inner_output_dir}",
            f"--s3-upload-path={inner_upload_path}",
            "--s3-upload-mode=deferred",
        ]
        inline_output_max_bytes = request.config.getoption(
            "--s3-inline-output-max-bytes", default=256)
        command += [f"--s3-inline-output-max-bytes={inline_output_max_bytes}"]
        for option in ("--s3-endpoint", "--s3-username", "--s3-bucket"):
            value = request.config.getoption(option, default=None)
            if value:
                command += [f"{option}={value}"]
        if request.config.getoption("--s3-skip-upload", default=False):
            command += ["--s3-skip-upload"]
        s3_logs = _S3Logs(
            s3_output_module,
            request.config.getoption("--s3-secret-key", default=None),
            inner_output_dir)
    return command, s3_logs


def _inner_pythonpath(llm_root: str, output_dir: str, name: str) -> str:
    pythonpath = os.environ.get("PYTHONPATH", "")
    pythonpath_entries = [f"{llm_root}/tests/unittest"]

    # MPI worker processes start from the tests directory and otherwise
    # may resolve an older site-packages triton_kernels package.
    triton_kernels_src = os.path.join(llm_root, "triton_kernels")
    if os.path.isdir(triton_kernels_src):
        # The name can embed a pytest node id, which contains "::". This
        # directory goes into PYTHONPATH, and os.pathsep is ":" on Linux,
        # so leaving it in splits this single entry into three: the
        # directory truncated at ".py", an empty entry, and a bare relative
        # path named after the test function. The override below would then
        # never be found, and the relative fragment would resolve against
        # whatever the working directory happens to be.
        pythonpath_overrides_dir = os.path.join(
            output_dir, f"pythonpath-overrides-{name}".replace(":", "-"))
        os.makedirs(pythonpath_overrides_dir, exist_ok=True)
        triton_kernels_link = os.path.join(pythonpath_overrides_dir,
                                           "triton_kernels")
        if os.path.lexists(triton_kernels_link):
            is_expected_link = False
            if os.path.islink(triton_kernels_link):
                is_expected_link = (
                    os.readlink(triton_kernels_link) == triton_kernels_src)
            if not is_expected_link:
                raise RuntimeError(
                    f"Unexpected triton_kernels path: {triton_kernels_link}")
        else:
            os.symlink(triton_kernels_src, triton_kernels_link)
        pythonpath_entries.insert(0, pythonpath_overrides_dir)

    if pythonpath:
        pythonpath_entries.append(pythonpath)
    return os.pathsep.join(pythonpath_entries)


def _run_inner_pytest(llm_root: str,
                      llm_venv,
                      test_root: str,
                      output_dir: str,
                      cmd: list,
                      *,
                      entry: str,
                      report_id: str,
                      name: str,
                      s3_logs: Optional[_S3Logs],
                      num_workers: int = 1) -> int:
    """Run one inner pytest and return its exit code."""
    try:
        env = {'PYTHONPATH': _inner_pythonpath(llm_root, output_dir, name)}
        env['TRTLLM_UNITTEST_ENTRY'] = entry
        env['TRTLLM_UNITTEST_REPORT_ID'] = report_id
        # The inner pytest runs without -p cbts_plugin, so name the role for the CBTS
        # coverage bootstrap instead of leaving it to guess. Ignored when coverage is not
        # enabled; the bootstrap consumes the variable, so the pools the inner pytest
        # spawns do not inherit it.
        env['CBTS_PROCESS_ROLE'] = 'inner_pytest'
        if s3_logs is not None and s3_logs.secret_key:
            env["S3_SECRET_KEY"] = s3_logs.secret_key
        if num_workers > 1:
            env['TORCHINDUCTOR_COMPILE_THREADS'] = '1'
        llm_venv.run_cmd(
            cmd,
            cwd=test_root,
            env=env,
        )
        return 0
    except CalledProcessError as e:
        print(f"\n{'='*60}")
        print(f"UNITTEST FAILED with exit code: {e.returncode}")
        print(f"Command: {' '.join(cmd)}")
        if hasattr(e, 'stdout') and e.stdout:
            print(
                f"STDOUT:\n{e.stdout.decode() if isinstance(e.stdout, bytes) else e.stdout}"
            )
        if hasattr(e, 'stderr') and e.stderr:
            print(
                f"STDERR:\n{e.stderr.decode() if isinstance(e.stderr, bytes) else e.stderr}"
            )
        print(f"{'='*60}\n")
        return e.returncode
    finally:
        if s3_logs is not None:
            try:
                drained = s3_logs.module.drain_pending_uploads(
                    s3_logs.output_dir,
                    secret_key=s3_logs.secret_key,
                )
            except Exception as e:
                print(f"Failed to drain pending S3 test logs: {e}")
            else:
                if not drained:
                    print("Some pending S3 test logs could not be drained")


# With --unittest-batch-max-seconds set, short entries that each name one test
# file share one inner pytest process: for such an entry, starting a process
# (the interpreter, the plugins, the unittest conftest that imports torch and
# tensorrt_llm) and shutting it down take longer than its tests. The first one
# to run takes the ones the session runs after it into a batch. An entry that
# does not pass cleanly in its batch runs again in a process of its own, as
# every entry does without the option.
#
# Entries recorded in the durations file as longer than this run on their own.
_BATCH_MAX_ENTRY_SECONDS = 120.0
_BATCH_MAX_ENTRIES = 40
# A batch starts no further tests after this long, and a test in a batch is
# stopped after _BATCH_TEST_TIMEOUT_SECONDS. With the run of the first entry on
# its own after a stopped batch, that stays within the outer test timeout.
_BATCH_MAX_SESSION_SECONDS = 1800
_BATCH_TEST_TIMEOUT_SECONDS = 900
_UNITTEST_DURATION_KEY = "test_unittests.py::test_unittests_v2[{}]"
_BATCH_RESULTS_ATTR = "_unittest_batch_results"


@dataclasses.dataclass
class _BatchResult:
    """How one entry fared in its batch."""
    batch: str
    report_id: str
    # "passed", "skipped" (every test skipped) or "rerun" (run the entry again
    # on its own).
    verdict: str = "rerun"
    report: Optional[str] = None
    reason: str = ""
    # The entry's share of the batch time: its tests, plus an equal share of
    # the time the batch spent outside tests.
    seconds: float = 0.0


def _batchable_case(case: str) -> bool:
    """Whether a unittest entry is one test file and nothing else."""
    try:
        args = shlex.split(case)
    except ValueError:
        return False
    if len(args) != 1:
        return False
    path = args[0]
    return (path.startswith("unittest/") and path.endswith(".py")
            and "::" not in path
            and not path.startswith("unittest/_torch/moe/"))


def _recorded_case_seconds(config) -> dict:
    """Recorded durations of the unittest entries, from pytest-split's file."""
    cached = getattr(config, "_unittest_recorded_case_seconds", None)
    if cached is not None:
        return cached
    durations = {}
    for path in (config.getoption("durations_path", default=None),
                 os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              ".test_durations")):
        if path and os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as f:
                    durations = json.load(f)
            except (OSError, ValueError):
                durations = {}
            break
    prefix, suffix = _UNITTEST_DURATION_KEY.split("{}")
    seconds = {}
    for key, value in durations.items():
        if key.startswith(prefix) and key.endswith(suffix):
            try:
                seconds[key[len(prefix):len(key) - len(suffix)]] = float(value)
            except (TypeError, ValueError):
                continue
    config._unittest_recorded_case_seconds = seconds
    return seconds


def _conftest_dirs(test_root: str, case: str) -> tuple:
    """The directories with a conftest.py that a pytest run of ``case`` loads."""
    parts = os.path.dirname(case).split("/")
    dirs = ("/".join(parts[:i]) for i in range(1, len(parts) + 1))
    return tuple(d for d in dirs
                 if os.path.isfile(os.path.join(test_root, d, "conftest.py")))


def _short_batchable_item(item, case: str, gpu_name, parallel_dict,
                          recorded: dict) -> bool:
    """Whether an outer item may run in a batch.

    It must be a short single-file entry run without workers, with no timeout,
    skip or xfail of its own.
    """
    seconds = recorded.get(case)
    return (seconds is not None and seconds <= _BATCH_MAX_ENTRY_SECONDS
            and _batchable_case(case) and parallel_dict.get(
                (gpu_name, _parallel_config_key(case)), 1) <= 1 and not any(
                    item.get_closest_marker(name)
                    for name in ("timeout", "skip", "skipif", "xfail")))


def _plan_batch(request, case: str, budget: float, gpu_name, parallel_dict,
                test_root: str, taken: dict) -> list:
    """The entries to run with ``case`` in one process, ``case`` first.

    They are the short entries the session runs after ``case``, in order, while
    their recorded durations add up to at most ``budget`` seconds. Every one
    loads the same conftest.py files as ``case``, so each sees the conftest
    hooks and side effects it sees on its own.
    """
    recorded = _recorded_case_seconds(request.config)
    conftests = _conftest_dirs(test_root, case)
    members = [case]
    total = recorded[case]
    items = request.session.items
    try:
        start = items.index(request.node) + 1
    except ValueError:
        return members
    for item in items[start:]:
        if len(members) >= _BATCH_MAX_ENTRIES:
            break
        callspec = getattr(item, "callspec", None)
        if (getattr(item, "originalname", None) != "test_unittests_v2"
                or callspec is None):
            continue
        other = callspec.params.get("case")
        if (not isinstance(other, str) or other in taken
                or other in members or not _short_batchable_item(
                    item, other, gpu_name, parallel_dict, recorded)
                or total + recorded[other] > budget
                or _conftest_dirs(test_root, other) != conftests):
            continue
        members.append(other)
        total += recorded[other]
    return members


def _write_entry_report(suite, testcases: list, path: str, case: str,
                        report_id: str, batch: str) -> None:
    """Write the tests of one entry from a batch report as its own report."""
    import xml.etree.ElementTree as ElementTree
    entry_suite = ElementTree.Element(
        "testsuite", {
            "name": suite.get("name", "pytest"),
            "errors": "0",
            "failures": "0",
            "skipped": str(
                sum(tc.find("skipped") is not None for tc in testcases)),
            "tests": str(len(testcases)),
            "time":
            f"{sum(float(tc.get('time') or 0) for tc in testcases):.3f}",
            "timestamp": suite.get("timestamp", ""),
            "hostname": suite.get("hostname", ""),
        })
    properties = ElementTree.SubElement(entry_suite, "properties")
    entry_properties = {
        "unittest_entry": case,
        "unittest_report_id": report_id,
        "pytest_session_complete": "true",
        "unittest_batch": batch,
    }
    for name, value in entry_properties.items():
        ElementTree.SubElement(properties, "property", name=name, value=value)
    entry_suite.extend(testcases)
    testsuites = ElementTree.Element("testsuites")
    testsuites.append(entry_suite)
    temp_file = f"{path}.tmp"
    ElementTree.ElementTree(testsuites).write(temp_file,
                                              encoding="UTF-8",
                                              xml_declaration=True)
    os.replace(temp_file, path)


def _split_batch_report(batch_xml: str, unfinished_path: str, members: list,
                        test_prefix: str, report_ids: dict, output_dir: str,
                        batch: str, wall_seconds: float,
                        exit_code: int) -> dict:
    """Write the report of each entry that passed in a batch; say how each fared.

    An entry passes, or has every test skipped, when all its tests ran and
    none failed or errored. Every other entry runs again on its own, and so
    does every entry of a batch whose process ended with an exit code pytest
    does not give for a finished session, or whose report has a test of no
    entry.
    """
    import xml.etree.ElementTree as ElementTree

    results = {case: _BatchResult(batch, report_ids[case]) for case in members}

    def rerun_all(reason):
        for result in results.values():
            result.reason = reason
        return results

    if exit_code not in (0, 1):
        return rerun_all(f"the batch exited with code {exit_code}")
    try:
        root = ElementTree.parse(batch_xml).getroot()
    except (OSError, ElementTree.ParseError):
        return rerun_all("the batch wrote no report")
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    if suite is None:
        return rerun_all("the batch report has no testsuite")

    # An inner node ID starts with the test prefix and the file path under
    # tests/unittest; the JUnit classname is that path, dotted and without
    # ".py", followed by any class names.
    paths = {
        case: f"{test_prefix}/{case[len('unittest/'):]}"
        for case in members
    }
    modules = sorted(((path[:-len(".py")].replace("/", "."), case)
                      for case, path in paths.items()),
                     key=lambda module: -len(module[0]))
    index = {case: i for i, case in enumerate(members)}
    testcases = collections.defaultdict(list)
    report_order = []
    for tc in suite.iter("testcase"):
        if not tc.get("name"):
            continue
        classname = tc.get("classname", "")
        case = next(
            (case for module, case in modules
             if classname == module or classname.startswith(module + ".")),
            None)
        if case is None:
            return rerun_all("the batch report has a test of no entry: "
                             f"{classname}::{tc.get('name')}")
        testcases[case].append(tc)
        report_order.append(index[case])

    finished = len(members)
    complete = suite.find(
        "properties/property[@name='pytest_session_complete']")
    if complete is None or complete.get("value") != "true":
        # pytest runs the files in the order given: once a test of one entry
        # has started, every entry before it has finished.
        if report_order != sorted(report_order):
            return rerun_all("the batch stopped, and ran its entries out of "
                             "order")
        started = set(report_order)
        try:
            with open(unfinished_path, encoding="utf-8") as f:
                started.update(index[case] for line in f
                               for case, path in paths.items()
                               if line.strip().split("::", 1)[0] == path)
        except (OSError, UnicodeDecodeError):
            pass
        finished = max(started, default=0)

    tests_seconds = sum(
        float(tc.get("time") or 0) for tcs in testcases.values() for tc in tcs)
    other_seconds = max(0.0, wall_seconds - tests_seconds) / len(members)
    for i, case in enumerate(members):
        result = results[case]
        entry_cases = testcases.get(case, [])
        failed = [
            tc.get("name") for tc in entry_cases
            if tc.find("failure") is not None or tc.find("error") is not None
        ]
        if i >= finished:
            result.reason = "the batch stopped before the entry finished"
        elif not entry_cases:
            result.reason = "the batch report has no test of the entry"
        elif failed:
            result.reason = "failed in the batch: " + ", ".join(failed[:5])
        else:
            report = os.path.join(
                output_dir,
                f"results-sub-unittests-{_unittest_case_filename(case)}.xml")
            _write_entry_report(suite, entry_cases, report, case,
                                report_ids[case], batch)
            result.report = report
            result.verdict = ("skipped"
                              if _junit_all_tests_skipped(report) else "passed")
            result.seconds = other_seconds + sum(
                float(tc.get("time") or 0) for tc in entry_cases)
    return results


def _run_batch(request, members: list, budget: float, llm_root: str, llm_venv,
               test_root: str, output_dir: str,
               unittest_markexpr: Optional[str]) -> dict:
    """Run ``members`` in one inner pytest and return how each fared."""
    batch = f"batch-{uuid.uuid4().hex[:12]}"
    # These names keep the batch's files out of the reports CI reads
    # (results*.xml) and out of the stage's unfinished_test.txt: an entry
    # that does not pass in the batch runs again on its own, and that run
    # records its outcome there.
    batch_xml = os.path.join(output_dir,
                             f"{batch}-sub-results-unittests.xml.intermediate")
    unfinished_path = os.path.join(output_dir, f"{batch}-unfinished-tests.txt")
    report_ids = {case: str(uuid.uuid4()) for case in members}
    command, s3_logs = _inner_pytest_options(request,
                                             test_root,
                                             output_dir,
                                             batch,
                                             dry_run=False)
    session_seconds = min(2 * budget, _BATCH_MAX_SESSION_SECONDS)
    command += [
        f"--timeout={_BATCH_TEST_TIMEOUT_SECONDS}",
        f"--session-timeout={session_seconds:.0f}",
        f"--periodic-unfinished-test-path={unfinished_path}",
        # A file that fails to import does not stop the other entries; it
        # has no tests in the report, so it runs again on its own.
        "--continue-on-collection-errors",
        "-p",
        "no:xdist",
        f"--periodic-junit-xmlpath={batch_xml}",
    ]
    command += members
    if unittest_markexpr:
        command += ["-m", unittest_markexpr]
    print(f"Running {len(members)} unittest entries in one process ({batch}):")
    for case in members:
        print(f"  {case}")
    print(f"Running unit test batch:\"python {' '.join(command)}\"")
    start = time.monotonic()
    exit_code = _run_inner_pytest(llm_root,
                                  llm_venv,
                                  test_root,
                                  output_dir,
                                  command,
                                  entry=batch,
                                  report_id=batch,
                                  name=batch,
                                  s3_logs=s3_logs)
    wall_seconds = time.monotonic() - start
    results = _split_batch_report(batch_xml, unfinished_path, members,
                                  _inner_test_prefix(request.config),
                                  report_ids, output_dir, batch, wall_seconds,
                                  exit_code)
    reruns = [case for case in members if results[case].verdict == "rerun"]
    print(f"Batch {batch}: {len(members) - len(reruns)} of {len(members)} "
          f"entries done in {wall_seconds:.1f} s; {len(reruns)} run again on "
          "their own")
    for case in reruns:
        print(f"  {case}: {results[case].reason}")
    return results


def _batch_result(request, case: str, budget: float, gpu_name, parallel_dict,
                  llm_root: str, llm_venv, test_root: str, output_dir: str,
                  unittest_markexpr: Optional[str]) -> Optional[_BatchResult]:
    """How ``case`` fared in its batch, running the batch first if it leads one.

    None means ``case`` is not in a batch.
    """
    results = getattr(request.session, _BATCH_RESULTS_ATTR, None)
    if results is None:
        results = {}
        setattr(request.session, _BATCH_RESULTS_ATTR, results)
    if case in results:
        return results.pop(case)
    if not _short_batchable_item(request.node, case, gpu_name, parallel_dict,
                                 _recorded_case_seconds(request.config)):
        return None
    members = _plan_batch(request, case, budget, gpu_name, parallel_dict,
                          test_root, results)
    if len(members) < 2:
        return None
    results.update(
        _run_batch(request, members, budget, llm_root, llm_venv, test_root,
                   output_dir, unittest_markexpr))
    return results.pop(case)


def test_unittests_v2(llm_root, llm_venv, case: str, output_dir, request):
    import pandas as pd
    import pynvml
    try:
        pynvml.nvmlInit()
        gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        gpu_name = pynvml.nvmlDeviceGetName(gpu_handle)
    except pynvml.NVMLError:
        gpu_name = "CPU"

    test_root = tests_path()
    dry_run = False

    unittest_markexpr = _stage_unittest_markexpr(
        request.config.getoption("--unittest-markexpr"),
        request.config.getoption("--test-prefix"))

    num_workers = 1

    # This dataframe is not manually edited. Infra team will regularly generate this dataframe based on test execution results.
    # If you need to override this policy, please use postprocess code as below.
    agg_unit_mem_path = f'{test_root}/integration/defs/agg_unit_mem_df.csv'
    print(f'Loading unittest parallel config from: {agg_unit_mem_path}')
    agg_unit_mem_df = pd.read_csv(agg_unit_mem_path)
    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode()
    print(f'GPU name from NVML (index 0): {gpu_name!r}')
    print(f'GPU names available in parallel config: '
          f'{sorted(agg_unit_mem_df["gpu"].dropna().unique().tolist())}')
    agg_unit_mem_df = agg_unit_mem_df[agg_unit_mem_df['gpu'] == gpu_name]
    print(f'Matched parallel config rows for GPU {gpu_name!r}: '
          f'{len(agg_unit_mem_df)}')
    print(agg_unit_mem_df)

    parallel_dict = {}
    for _, row in agg_unit_mem_df.iterrows():
        key = (row['gpu'], _parallel_config_key(row['unittest_case_name']))
        parallel_dict[key] = row['parallel_factor']

    print(parallel_dict)

    cur_key = (gpu_name, _parallel_config_key(case))
    print(f'Parallel config lookup key: {cur_key!r}')
    if cur_key in parallel_dict:
        num_workers = parallel_dict[cur_key]
        num_workers = min(num_workers, 8)
    else:
        warnings.warn(
            f'Cannot find parallel config entry for unittest {case} on "{gpu_name}". Fallback to serial test. Please add config entry to agg_unit_mem_df.csv.'
        )

    num_workers = max(1, num_workers)

    parallel_override = os.environ.get("LLM_TEST_PARALLEL_OVERRIDE", None)
    if parallel_override:
        num_workers = int(parallel_override)

    print('Parallel workers: ', num_workers)

    batch_budget = request.config.getoption("--unittest-batch-max-seconds",
                                            default=0) or 0
    if (batch_budget > 0 and num_workers == 1 and not parallel_override
            and not dry_run):
        batch_result = _batch_result(request, case, batch_budget, gpu_name,
                                     parallel_dict, llm_root, llm_venv,
                                     test_root, output_dir, unittest_markexpr)
        if batch_result is not None and batch_result.verdict != "rerun":
            request.node.user_properties.extend([
                ("unittest_report", os.path.basename(batch_result.report)),
                ("unittest_report_id", batch_result.report_id),
                ("unittest_batch", batch_result.batch),
                # conftest.py reports this as the duration of the test, so the
                # recorded durations stay per entry.
                ("unittest_batch_seconds", f"{batch_result.seconds:.3f}"),
                ("unittest_exit_code", "0"),
            ])
            print(f"{case}: {batch_result.verdict} in {batch_result.batch}")
            if batch_result.verdict == "skipped":
                import pytest
                pytest.skip(f"{case}: all unittests skipped")
            return
        if batch_result is not None:
            print(f"Running {case} on its own: {batch_result.reason}")

    import shlex
    arg_list = shlex.split(case)
    if unittest_markexpr:
        if "-m" in arg_list:
            markexpr_index = arg_list.index("-m") + 1
            case_markexpr = arg_list[markexpr_index]
            arg_list[markexpr_index] = (
                f"({case_markexpr}) and ({unittest_markexpr})")
        else:
            arg_list += ["-m", unittest_markexpr]
    case_fn = _unittest_case_filename(case)
    # MoE entries expand to too many sub-tests, which introduces noise into
    # the overall TRT-LLM test quality metrics. Skip per-sub-test reporting
    # for MoE by prefixing with "moe-" (CI only collects files starting
    # with "results" for JUnit reporting). Their unfinished tests go to a
    # separate file too, so the stage does not report them as terminated
    # unexpectedly from the shared unfinished_test.txt. Otherwise, MoE sub-test
    # history can contain only terminated unexpectedly errors without corresponding
    # passing results, skewing the test quality metrics.
    case_path = case.rstrip("/")
    unfinished_test_path = None
    if case_path == "unittest/_torch/moe" or case_path.startswith(
            "unittest/_torch/moe/"):
        output_xml = os.path.join(output_dir,
                                  f'moe-results-sub-unittests-{case_fn}.xml')
        unfinished_test_path = os.path.join(
            output_dir, f'moe-unfinished-sub-unittests-{case_fn}.txt')
    else:
        output_xml = os.path.join(output_dir,
                                  f'results-sub-unittests-{case_fn}.xml')
    report_id = str(uuid.uuid4())
    request.node.user_properties.extend([
        ("unittest_report", os.path.basename(output_xml)),
        ("unittest_report_id", report_id),
    ])

    command, s3_logs = _inner_pytest_options(request, test_root, output_dir,
                                             case_fn, dry_run)
    if unfinished_test_path:
        command += [f"--periodic-unfinished-test-path={unfinished_test_path}"]

    command += arg_list

    print(f"Running unit test:\"python {' '.join(command)}\"")

    def run_command(cmd, num_workers=1):
        return _run_inner_pytest(llm_root,
                                 llm_venv,
                                 test_root,
                                 output_dir,
                                 cmd,
                                 entry=case,
                                 report_id=report_id,
                                 name=case_fn,
                                 s3_logs=s3_logs,
                                 num_workers=num_workers)

    # CI reruns a failed test in the same directory: a report left by the
    # earlier run of this case must not stand for this one.
    if os.path.exists(output_xml):
        os.remove(output_xml)

    if num_workers == 1:
        # Do not bother with pytest-xdist at all if we don't need parallel execution
        command += ["-p", "no:xdist", f"--periodic-junit-xmlpath={output_xml}"]
        exit_code = run_command(command)
        passed = exit_code == 0
    else:
        # Tests marked no_xdist need the GPU to themselves. The parallel phase
        # deselects them and lists them here; a serial phase runs them after it.
        no_xdist_tests_file = os.path.join(output_dir,
                                           f'no-xdist-tests-{case_fn}.txt')
        # Avoid .xml extension to prevent CI from reading failures from them
        parallel_output_xml = os.path.join(
            output_dir,
            f'parallel-sub-results-unittests-{case_fn}.xml.intermediate')
        retry_output_xml = os.path.join(
            output_dir,
            f'retry-sub-results-unittests-{case_fn}.xml.intermediate')
        serial_output_xml = os.path.join(
            output_dir,
            f'serial-sub-results-unittests-{case_fn}.xml.intermediate')
        # Files left by an earlier run of this case must not steer this one.
        for leftover in (no_xdist_tests_file, parallel_output_xml,
                         retry_output_xml, serial_output_xml):
            if os.path.exists(leftover):
                os.remove(leftover)
        parallel_command = command + [
            "-n", f"{num_workers}", "--xdist-phase=parallel",
            f"--xdist-serial-tests={no_xdist_tests_file}",
            f"--periodic-junit-xmlpath={parallel_output_xml}"
        ]
        exit_code = run_command(parallel_command, num_workers)
        passed = exit_code == 0
        no_xdist_tests = _read_no_xdist_tests(no_xdist_tests_file)

        workers_reported = os.path.exists(parallel_output_xml)
        if not workers_reported:
            if exit_code == _PYTEST_NO_TESTS_COLLECTED and no_xdist_tests:
                # Every selected test is marked no_xdist: the serial phase
                # below runs and reports all of them.
                passed = True
                exit_code = 0
            else:
                _fail_unittests(
                    "no report generated, fatal failure in unittests (parallel phase)",
                    parallel_output_xml, output_dir, case, unfinished_test_path)
        elif dry_run or passed:
            os.rename(parallel_output_xml, output_xml)
        else:
            # Run failed case sequentially.
            retry_command = command + [
                "-p", "no:xdist", "--xdist-phase=parallel", '--lf',
                f"--periodic-junit-xmlpath={retry_output_xml}"
            ]
            exit_code = run_command(retry_command)
            passed = exit_code == 0

            if os.path.exists(retry_output_xml):
                merge_report(parallel_output_xml, retry_output_xml, output_xml,
                             True)
            else:
                os.rename(parallel_output_xml, output_xml)
                _fail_unittests(
                    "no report generated, fatal failure in unittests (retry phase)",
                    output_xml, output_dir, case, unfinished_test_path)

        # Without a list, the serial phase itself finds out whether the bundle
        # has no_xdist tests.
        if no_xdist_tests is None or no_xdist_tests:
            if no_xdist_tests:
                print(f"Running {len(no_xdist_tests)} no_xdist test(s) "
                      "serially after the parallel phase")
            else:
                print("The parallel phase did not list no_xdist tests; "
                      "running any serially after it")
            serial_command = command + [
                "-p", "no:xdist", "--xdist-phase=serial",
                f"--periodic-junit-xmlpath={serial_output_xml}"
            ]
            serial_exit_code = run_command(serial_command)
            if os.path.exists(serial_output_xml):
                if workers_reported:
                    merge_report(output_xml, serial_output_xml, output_xml)
                else:
                    os.rename(serial_output_xml, output_xml)
                passed = passed and serial_exit_code == 0
                if serial_exit_code and exit_code in (0, 1):
                    exit_code = serial_exit_code
            elif not (no_xdist_tests is None
                      and serial_exit_code == _PYTEST_NO_TESTS_COLLECTED):
                _fail_unittests(
                    "no report generated, fatal failure in unittests (no_xdist phase)",
                    output_xml, output_dir, case, unfinished_test_path)

    request.node.user_properties.append(("unittest_exit_code", str(exit_code)))
    if not passed:
        _fail_unittests("failure reported in unittests", output_xml, output_dir,
                        case, unfinished_test_path)
    if _junit_all_tests_skipped(output_xml):
        import pytest
        pytest.skip(f"{case}: all unittests skipped")
