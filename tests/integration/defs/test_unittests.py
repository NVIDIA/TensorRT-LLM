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
import hashlib
import os
import re
import shlex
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
        # pytest may generate testcase node without classname or name attribute when worker crashed catastrophically.
        # Simply ignore these nodes since they are not meaningful.
        extra_suite_nodes = [
            element for element in extra_suite if 'name' in element.attrib
        ]
        case_names = {(element.attrib.get('classname',
                                          ''), element.attrib['name'])
                      for element in extra_suite_nodes}
        merged_cases = [
            element for element in base_suite if 'name' in element.attrib
            if (element.attrib.get('classname', ''),
                element.attrib['name']) not in case_names
        ] + extra_suite_nodes
        base_suite[:] = merged_cases
        if properties is not None:
            base_suite.insert(0, properties)
        counts = {'tests': 0, 'failures': 0, 'errors': 0, 'skipped': 0}
        for case in merged_cases:
            counts['tests'] += 1
            if case.find('failure') is not None:
                counts['failures'] += 1
            elif case.find('error') is not None:
                counts['errors'] += 1
            elif case.find('skipped') is not None:
                counts['skipped'] += 1
        for attr, value in counts.items():
            base_suite.attrib[attr] = str(value)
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


def _unfinished_testcase_keys(
        unfinished_test_path: str,
        test_prefix: Optional[str]) -> set[tuple[str, str]]:
    """Convert unfinished nodeids to JUnit ``(classname, name)`` keys."""
    try:
        with open(unfinished_test_path, encoding="utf-8") as f:
            nodeids = [line.strip() for line in f if line.strip()]
    except (OSError, UnicodeDecodeError):
        return set()
    keys = set()
    prefix = test_prefix or ""
    prefix_dot = prefix.replace("/", ".")
    for nodeid in nodeids:
        if prefix and nodeid.startswith(prefix + "/"):
            nodeid = nodeid[len(prefix) + 1:]
        node_path, bracket, parameters = nodeid.partition("[")
        parts = node_path.split("::")
        if len(parts) < 2:
            continue
        name = parts[-1] + bracket + parameters
        module = parts[0].replace(".py", "").replace("/", ".")
        cls_parts = [module, *parts[1:-1]]
        if prefix_dot:
            cls_parts.insert(0, prefix_dot)
        keys.add((".".join(cls_parts), name))
    return keys


def _drop_unfinished_testcases(xml_path: str, unfinished_test_path: str,
                               test_prefix: Optional[str]) -> None:
    """Remove stale results for tests still in flight after a killed retry.

    Prevents an earlier parallel failure from resolving the killed retry's
    timeout record in ``results-timeout.xml``.
    """
    import xml.etree.ElementTree as ElementTree

    keys = _unfinished_testcase_keys(unfinished_test_path, test_prefix)
    if not keys:
        return
    try:
        tree = ElementTree.parse(xml_path)
    except (OSError, ElementTree.ParseError):
        return
    suite = tree.getroot().find("testsuite")
    if suite is None:
        return

    kept = []
    removed = False
    for elem in list(suite):
        if elem.tag == "testcase" and (elem.attrib.get(
                "classname", ""), elem.attrib.get("name", "")) in keys:
            removed = True
            continue
        kept.append(elem)
    if not removed:
        return

    suite[:] = kept
    counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for elem in kept:
        if elem.tag != "testcase" or "name" not in elem.attrib:
            continue
        counts["tests"] += 1
        if elem.find("failure") is not None:
            counts["failures"] += 1
        elif elem.find("error") is not None:
            counts["errors"] += 1
        elif elem.find("skipped") is not None:
            counts["skipped"] += 1
    for attr, value in counts.items():
        suite.attrib[attr] = str(value)

    temp_file = f"{xml_path}.tmp"
    tree.write(temp_file, encoding="UTF-8", xml_declaration=True)
    os.replace(temp_file, xml_path)


def _junit_all_tests_skipped(
    xml_path: str,
    expected: Optional[tuple[str, str]] = None,
) -> bool:
    """Whether every named testcase in a JUnit report was skipped.

    The inner pytest exits 0 in that case, so ``test_unittests_v2`` would
    otherwise be recorded as PASSED. A missing, empty, malformed, or mixed
    report returns False unless the caller requires a specific completed run.

    Counts ``skipped`` elements on the testcases. pytest's ``LogXML`` records
    a non-strict xfail as ``<skipped type="pytest.xfail">`` and includes it in
    the suite ``skipped`` attribute, but those tests ran. ``PeriodicJUnitXML``
    always writes the suite counts, so this does not read them.
    """
    import xml.etree.ElementTree as ElementTree
    try:
        root = ElementTree.parse(xml_path).getroot()
    except (OSError, ElementTree.ParseError) as exc:
        if expected:
            raise AssertionError(
                f"Cannot read unittest report: {xml_path}") from exc
        return False
    if expected:
        props = {
            p.get("name"): p.get("value")
            for p in root.findall("testsuite/properties/property")
        }
        actual = (props.get("unittest_entry"), props.get("unittest_report_id"))
        assert actual == expected, f"Wrong unittest report for {expected[0]}: {xml_path}"
        assert props.get("pytest_session_complete") == "true", (
            f"Incomplete unittest report: {xml_path}")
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


_CPU_THREAD_BUDGET_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")


def _cpu_worker_thread_env(num_workers: int) -> dict:
    """Give each pytest-xdist worker an equal share of a CPU-only stage's threads.

    CPU-only stages export their whole-core budget in ``OMP_NUM_THREADS`` and
    ``MKL_NUM_THREADS``. The workers of one entry share that budget, so each
    gets ``budget // num_workers`` threads, and at least one.
    """
    budget = os.environ.get(_CPU_THREAD_BUDGET_VARS[0])
    if not budget:
        return {}
    per_worker = str(max(1, int(budget) // num_workers))
    return {name: per_worker for name in _CPU_THREAD_BUDGET_VARS}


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


def test_unittests_v2(llm_root, llm_venv, case: str, output_dir, request):
    import pandas as pd
    import pynvml
    try:
        pynvml.nvmlInit()
        gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        gpu_name = pynvml.nvmlDeviceGetName(gpu_handle)
    except pynvml.NVMLError:
        gpu_name = "CPU"

    output_dir = os.path.abspath(output_dir)
    test_root = tests_path()
    dry_run = False

    my_test_prefix = request.config.getoption("--test-prefix")
    if my_test_prefix:
        test_prefix = f"{my_test_prefix}/unittest"
    else:
        test_prefix = "unittest"

    waives_file = request.config.getoption("--waives-file")
    run_ray = request.config.getoption("--run-ray")
    unittest_markexpr = request.config.getoption("--unittest-markexpr")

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

    if parallel_override := os.environ.get("LLM_TEST_PARALLEL_OVERRIDE", None):
        num_workers = int(parallel_override)

    print('Parallel workers: ', num_workers)

    ignore_opt = f"--ignore={test_root}/integration"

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
    # unexpectedly. Otherwise, MoE sub-test history can contain only
    # terminated unexpectedly errors without corresponding passing results,
    # skewing the test quality metrics.
    case_path = case.rstrip("/")
    if case_path == "unittest/_torch/moe" or case_path.startswith(
            "unittest/_torch/moe/"):
        output_xml = os.path.join(output_dir,
                                  f'moe-results-sub-unittests-{case_fn}.xml')
        unfinished_test_path = os.path.join(
            output_dir, f'moe-unfinished-sub-unittests-{case_fn}.txt')
    else:
        output_xml = os.path.join(output_dir,
                                  f'results-sub-unittests-{case_fn}.xml')
        # Keep the inner pytest's unfinished tests separate from the outer
        # unfinished_test.txt so timeout_snapshot.py can snapshot and clear each.
        unfinished_test_path = os.path.join(
            output_dir, f'unfinished-sub-unittests-{case_fn}.txt')
    report_id = str(uuid.uuid4())
    request.node.user_properties.extend([
        ("unittest_report", os.path.basename(output_xml)),
        ("unittest_report_id", report_id),
    ])

    command = [
        '-m',
        'pytest',
        ignore_opt,
        "-vv",
        "--tb=short",
        "-rF",
        "--timeout=2400",
        "--timeout-method=thread",
        "--periodic-junit",
        "--periodic-batch-size=1",
        "--periodic-save-unfinished-test",
        f"--periodic-unfinished-test-path={unfinished_test_path}",
        "--periodic-hang-traceback",
    ]

    if test_prefix:
        command += [f"--test-prefix={test_prefix}"]

    if dry_run:
        command += ['--collect-only']

    if waives_file:
        waives_file = os.path.abspath(waives_file)
        command += [f"--waives-file={waives_file}"]

    if run_ray:
        command += ["--run-ray"]

    s3_secret_key = None
    s3_output_module = None
    s3_upload_path = request.config.getoption("--s3-upload-path", default=None)
    if s3_upload_path:
        from test_common import s3_output as s3_output_module

        inner_output_dir = os.path.join(output_dir, "inner-s3", case_fn)
        inner_upload_path = os.path.join(s3_upload_path, "inner", case_fn)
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
        s3_secret_key = request.config.getoption("--s3-secret-key",
                                                 default=None)

    command += arg_list

    print(f"Running unit test:\"python {' '.join(command)}\"")

    def build_pythonpath():
        pythonpath = os.environ.get("PYTHONPATH", "")
        pythonpath_entries = [f"{llm_root}/tests/unittest"]

        # MPI worker processes start from the tests directory and otherwise
        # may resolve an older site-packages triton_kernels package.
        triton_kernels_src = os.path.join(llm_root, "triton_kernels")
        if os.path.isdir(triton_kernels_src):
            # case_fn embeds a pytest node id, which contains "::". This
            # directory goes into PYTHONPATH, and os.pathsep is ":" on Linux,
            # so leaving it in splits this single entry into three: the
            # directory truncated at ".py", an empty entry, and a bare relative
            # path named after the test function. The override below would then
            # never be found, and the relative fragment would resolve against
            # whatever the working directory happens to be.
            pythonpath_overrides_dir = os.path.join(
                output_dir, f"pythonpath-overrides-{case_fn}".replace(":", "-"))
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
                        f"Unexpected triton_kernels path: {triton_kernels_link}"
                    )
            else:
                os.symlink(triton_kernels_src, triton_kernels_link)
            pythonpath_entries.insert(0, pythonpath_overrides_dir)

        if pythonpath:
            pythonpath_entries.append(pythonpath)
        return os.pathsep.join(pythonpath_entries)

    def run_command(cmd, num_workers=1):
        try:
            env = {'PYTHONPATH': build_pythonpath()}
            env['TRTLLM_UNITTEST_ENTRY'] = case
            env['TRTLLM_UNITTEST_REPORT_ID'] = report_id
            # This batch runs without -p cbts_plugin, so name the role for the CBTS coverage
            # bootstrap instead of leaving it to guess. Ignored when coverage is not enabled;
            # the bootstrap consumes the variable, so the pools this batch spawns do not
            # inherit it.
            env['CBTS_PROCESS_ROLE'] = 'inner_pytest'
            if s3_secret_key:
                env["S3_SECRET_KEY"] = s3_secret_key
            if num_workers > 1:
                env['TORCHINDUCTOR_COMPILE_THREADS'] = '1'
                if gpu_name == "CPU":
                    env.update(_cpu_worker_thread_env(num_workers))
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
            if s3_output_module is not None:
                try:
                    drained = s3_output_module.drain_pending_uploads(
                        inner_output_dir,
                        secret_key=s3_secret_key,
                    )
                except Exception as e:
                    print(f"Failed to drain pending S3 test logs: {e}")
                else:
                    if not drained:
                        print("Some pending S3 test logs could not be drained")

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
            if not _junit_culprits(parallel_output_xml):
                os.rename(parallel_output_xml, output_xml)
                _fail_unittests(
                    f"parallel phase exited with code {exit_code} without a "
                    "failed test in its report; nothing to retry", output_xml,
                    output_dir, case, unfinished_test_path)
            # Run failed case sequentially.
            retry_command = command + [
                "-p", "no:xdist", "--xdist-phase=parallel", "--lf",
                "--lfnf=none", f"--periodic-junit-xmlpath={retry_output_xml}"
            ]
            exit_code = run_command(retry_command)
            passed = exit_code == 0

            if os.path.exists(retry_output_xml):
                # Remove old results before the retry adds its completed results.
                _drop_unfinished_testcases(parallel_output_xml,
                                           unfinished_test_path, test_prefix)
                merge_report(parallel_output_xml, retry_output_xml, output_xml,
                             True)
            else:
                os.rename(parallel_output_xml, output_xml)
                _drop_unfinished_testcases(output_xml, unfinished_test_path,
                                           test_prefix)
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

    if passed and _junit_culprits(output_xml):
        passed = False
        exit_code = 1

    request.node.user_properties.append(("unittest_exit_code", str(exit_code)))
    if not passed:
        _fail_unittests("failure reported in unittests", output_xml, output_dir,
                        case, unfinished_test_path)
    expected = None
    if num_workers == 1 and case.startswith("unittest/_torch/visual_gen/"):
        expected = (case, report_id)
    if _junit_all_tests_skipped(output_xml, expected):
        import pytest
        pytest.skip(f"{case}: all unittests skipped")
