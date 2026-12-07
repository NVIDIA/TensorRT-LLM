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
# # Force resource release after test
import importlib.metadata
import os
import signal
import sys
import traceback
import warnings
from functools import partial
from pathlib import Path
from typing import Any, Generator

try:
    import ray
except ModuleNotFoundError:
    from tensorrt_llm.executor.ray import stub as ray

import _pytest.outcomes
import pytest
import torch
import tqdm
from mpi4py.futures import MPIPoolExecutor
from packaging.version import Version
from utils.cpp_paths import llm_root  # noqa: F401
from utils.util import get_current_process_gpu_memory

from tensorrt_llm._utils import print_all_stacks

# Bootstrap: makes common utilities under tests/ importable.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from integration.defs import test_list_parser
from integration.defs.utils import periodic_junit
# Dispatched explicitly (not via pytest_plugins, which pytest forbids in a
# non-top-level conftest: a repo-root invocation like `pytest tests` loads
# this file as a NESTED conftest and would fail collection; and not via "-p"
# in pytest.ini addopts, which imports at preparse, before the ini pythonpath
# entries are usable). The wrappers below forward to the plugin; hooks are
# idempotent, so a repo-root run that also dispatches from tests/conftest.py
# is harmless.
from test_common import s3_output
from test_common import session_prefetcher_hooks as _prefetch_hooks
from test_common import xdist_phase


def dump_threads(signum, frame):
    print_all_stacks()


def pytest_configure(config):
    _prefetch_hooks.pytest_configure(config)
    os.environ.setdefault("TRTLLM_NO_USAGE_STATS", "1")

    # avoid thread leak of tqdm's TMonitor
    tqdm.tqdm.monitor_interval = 0

    # Dump all threads' stacks when SIGALRM is received
    signal.signal(signal.SIGALRM, dump_threads)

    periodic = config.getoption("--periodic-junit", default=False)
    if periodic:
        periodic_junit.register_pytest_timeout_evidence(config)

    # xdist worker processes must not register PeriodicJUnitXML: all worker
    # reports are forwarded to the controller via xdist and processed there,
    # so registering on workers causes concurrent writers to the same
    # unfinished_test.txt and races out cleanup entries.
    if hasattr(config, "workerinput"):
        return

    # Register PeriodicJUnitXML when invoked from integration test_unittests.py
    periodic_junit_xmlpath = config.getoption("--periodic-junit-xmlpath",
                                              default=None)
    if periodic and periodic_junit_xmlpath:
        from integration.defs.trt_test_alternative import (print_info,
                                                           print_warning)
        from integration.defs.utils.periodic_junit import PeriodicJUnitXML
        periodic_interval = config.getoption("--periodic-interval")
        periodic_batch_size = config.getoption("--periodic-batch-size")
        periodic_save_unfinished_test = config.getoption(
            "--periodic-save-unfinished-test", default=False)
        periodic_unfinished_test_path = config.getoption(
            "--periodic-unfinished-test-path", default=None)
        periodic_hang_traceback = config.getoption("--periodic-hang-traceback",
                                                   default=False)
        xml_dir = os.path.dirname(periodic_junit_xmlpath)
        if xml_dir:
            os.makedirs(xml_dir, exist_ok=True)
        reporter = PeriodicJUnitXML(
            xmlpath=periodic_junit_xmlpath,
            interval=periodic_interval,
            batch_size=periodic_batch_size,
            logger={
                'info': print_info,
                'warning': print_warning
            },
            save_unfinished_test=periodic_save_unfinished_test,
            unfinished_test_path=periodic_unfinished_test_path,
            dump_hang_traceback=periodic_hang_traceback,
        )
        config.pluginmanager.register(reporter, 'periodic_junit')
        print_info("PeriodicJUnitXML reporter registered (unittest)")
        print_info(f"  XML path: {periodic_junit_xmlpath}")
        print_info(f"  Batch size: {periodic_batch_size}")


# pytest-rerunfailures >= 16.7 caches the ExceptionInfo of every failed phase on
# the item, but clears it only when reruns are configured for that item. The
# cached traceback pins the failed test's frame locals (e.g. multi-GiB CUDA
# tensors) for the rest of the session, beyond the reach of gc.collect().
_RERUNFAILURES_EXCINFOS_ATTR = "_rerun_condition_excinfos"
_RERUNFAILURES_FIRST_CACHING_VERSION = Version("16.7")
_RERUNFAILURES_CACHE_CHECKED = pytest.StashKey[bool]()


def _warn_rerunfailures_cache_moved(config: pytest.Config) -> None:
    if not config.pluginmanager.has_plugin("rerunfailures"):
        return
    version = Version(importlib.metadata.version("pytest-rerunfailures"))
    if version < _RERUNFAILURES_FIRST_CACHING_VERSION:
        return
    warnings.warn(
        f"pytest-rerunfailures {version} no longer keeps failed-phase "
        f"ExceptionInfo in item.{_RERUNFAILURES_EXCINFOS_ATTR}, so "
        "tests/unittest/conftest.py may no longer release failed tests' frame "
        "locals (including CUDA tensors). Point _RERUNFAILURES_EXCINFOS_ATTR at "
        "where this version caches them, or drop the cleanup if the plugin now "
        "releases them itself.")


# The attribute is private to the plugin, so a rename would silently disable the
# cleanup in pytest_runtest_protocol; warn once when a failed item lacks it.
# tryfirst makes this the outermost makereport wrapper, so the code after its
# yield runs after the plugin has recorded the ExceptionInfo of the phase.
@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if (report.failed and not hasattr(item, _RERUNFAILURES_EXCINFOS_ATTR)
            and not item.config.stash.get(_RERUNFAILURES_CACHE_CHECKED, False)):
        item.config.stash[_RERUNFAILURES_CACHE_CHECKED] = True
        _warn_rerunfailures_cache_moved(item.config)
    return report


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    yield

    rerunfailures_excinfos = getattr(item, _RERUNFAILURES_EXCINFOS_ATTR, None)
    if rerunfailures_excinfos is not None:
        rerunfailures_excinfos.clear()

    import sys
    for m in sys.modules:
        if m == 'torch' or m.startswith('torch.'):
            import gc
            import os

            import torch
            if torch.cuda.device_count() == 0:
                return

            worker_count = int(os.environ.get('PYTEST_XDIST_WORKER_COUNT', 1))

            if (torch.cuda.memory_reserved(0) + torch.cuda.memory_allocated(0)
                ) >= (torch.cuda.get_device_properties(0).total_memory //
                      worker_count) * 0.9:
                gc.collect()
                print("torch.cuda.memory_allocated: %fGB" %
                      (torch.cuda.memory_allocated(0) / 1024 / 1024 / 1024))
                print("torch.cuda.memory_reserved: %fGB" %
                      (torch.cuda.memory_reserved(0) / 1024 / 1024 / 1024))
                print("torch.cuda.max_memory_reserved: %fGB" %
                      (torch.cuda.max_memory_reserved(0) / 1024 / 1024 / 1024))

                torch.cuda.empty_cache()
            break


# Logging exceptions to stdout to prevent them from being masked by
# pytest-threadleak complaints.
@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem) -> Any:
    try:
        return (yield)
    # NB: _pytest.outcomes.OutcomeException subclasses BaseException
    except BaseException as e:
        if not isinstance(e, _pytest.outcomes.Skipped):
            print(f"TEST RAISED ERROR: {e}")
            traceback.print_exception(e)
        raise


def pytest_addoption(parser):
    parser.addoption(
        "--test-prefix",
        "-P",
        action="store",
        default=None,
        help=
        "Prepend a prefix to the test names. Useful for distinguishing different test runs in a test report."
    )
    parser.addoption(
        "--run-ray",
        action="store_true",
        default=False,
        help="Run Ray-marked tests (by default they are skipped).",
    )
    parser.addoption(
        "--waives-file",
        "-S",
        action="store",
        default=None,
        help=
        "Specify a file containing a list of waives, one per line. After filtering collected tests, Pytest will "
        "apply the waive state specified by this file to the set of tests to be run.",
    )
    # Periodic JUnit options: must be registered here so they are recognized when
    # pytest is run with unittest paths (integration test_unittests.py spawns such a run).
    parser.addoption(
        "--periodic-junit",
        action="store_true",
        default=False,
        help=
        "Enable periodic JUnit XML reporter. Only used when invoked from integration test_unittests.",
    )
    parser.addoption(
        "--periodic-interval",
        action="store",
        type=int,
        default=18000,
        help=
        "Time interval in seconds between periodic saves. Only used with --periodic-junit.",
    )
    parser.addoption(
        "--periodic-batch-size",
        action="store",
        type=int,
        default=10,
        help=
        "Number of completed tests before triggering a periodic save. Only used with --periodic-junit.",
    )
    parser.addoption(
        "--periodic-junit-xmlpath",
        action="store",
        default=None,
        help=
        "Path to the output XML file for periodic JUnit XML reporter. Only used with --periodic-junit.",
    )
    parser.addoption(
        "--periodic-save-unfinished-test",
        action="store_true",
        default=False,
        help=
        "Save unfinished test name to unfinished_test.txt. Only used with --periodic-junit.",
    )
    parser.addoption(
        "--periodic-unfinished-test-path",
        action="store",
        default=None,
        help="Override the unfinished_test.txt location (default: alongside "
        "--periodic-junit-xmlpath). Only used with --periodic-save-unfinished-test.",
    )
    parser.addoption(
        "--periodic-hang-traceback",
        action="store_true",
        default=False,
        help=
        "Dump every thread's stack to hang_traceback.txt shortly before a test timeout. "
        "Only used with --periodic-junit.",
    )
    # S3 upload options — must be registered here so they are recognized when
    # pytest is run with unittest paths (integration test_unittests.py spawns such a run).
    parser.addoption("--output-dir",
                     action="store",
                     default=None,
                     help="output directory for test logs")
    s3_output.add_options(parser)
    xdist_phase.add_options(parser)


def _is_cpu_only_markexpr(config) -> bool:
    markexpr = getattr(config.option, "markexpr", "") or ""
    return "cpu_only" in markexpr and "not cpu_only" not in markexpr


def pytest_ignore_collect(collection_path, config):
    if not _is_cpu_only_markexpr(config):
        return None

    path = Path(str(collection_path))
    if path.name == "conftest.py" or path.suffix != ".py":
        return None
    if not (path.name.startswith("test_") or path.name.endswith("_test.py")):
        return None

    try:
        return "pytest.mark.cpu_only" not in path.read_text()
    except OSError:
        return None


def apply_waives_ut(waives_file, items: list[pytest.Item], config):
    """Apply waives based on the waive state specified by the given waives_file."""

    # Corrections don't make sense for the waives file as it specifies global negative
    # filters that may or may not be applicable to the current platform (i.e., the test names
    # being waived may not be generated on the current platform).
    try:
        parse_test_list_lines_bak = test_list_parser.parse_test_list_lines
        test_list_parser.parse_test_list_lines = partial(
            test_list_parser.parse_test_list_lines, convert_unittest=False)
        ret = test_list_parser.parse_and_validate_test_list(
            waives_file,
            config,
            items,
            check_for_corrections=False,
        )
    finally:
        test_list_parser.parse_test_list_lines = parse_test_list_lines_bak
    if not ret:
        return
    _, test_name_to_marker_dict = ret

    filtered_dict = {}
    for waiver in test_name_to_marker_dict.keys():
        if "unittest/" not in waiver:
            continue
        elif "unittest/unittest/" in waiver:
            filtered_dict[waiver.replace(
                "unittest/unittest/",
                "unittest/")] = test_name_to_marker_dict[waiver]
        else:
            filtered_dict[waiver] = test_name_to_marker_dict[waiver]

    # Fuzzy match is supported in the following order:
    # 1. exact match
    # 2. remove parameterization part in square brackets and try again (function level)
    # 3. remove the last part after '::' and try again, until no '::' left (file level)
    # Note: directory level match is not supported.
    def match_waiver(id: str):
        if id in filtered_dict:
            return filtered_dict[id]
        if id.endswith("]"):
            id = id.split("[")[0]
            if id in filtered_dict:
                return filtered_dict[id]
        while "::" in id:
            id = id.rsplit("::", 1)[0]
            if id in filtered_dict:
                return filtered_dict[id]

        return None

    # For each item in the list, apply waives if a waive entry exists
    for item in items:
        waiver = match_waiver(item.nodeid)
        if waiver:
            marker, reason, _ = waiver
            if marker:
                mark_func = getattr(pytest.mark, marker.lower())
                mark = mark_func(reason=reason)
                item.add_marker(mark)


def _is_pre_merge_case(item: pytest.Item) -> bool:
    """Whether a parametrized case belongs to its module's pre-merge selection.

    A test module opts in with ``PRE_MERGE_CELLS``, a dict from a test function
    name to either a predicate over the case's parameter dict or a list of
    cells. A cell is a dict of parameter values; a case belongs to the
    selection when it has every value of some cell. Functions the dict does
    not name keep all their cases.
    """
    cells_by_function = getattr(getattr(item, "module", None),
                                "PRE_MERGE_CELLS", None)
    callspec = getattr(item, "callspec", None)
    if not cells_by_function or callspec is None:
        return True
    selection = cells_by_function.get(getattr(item, "originalname", None))
    if selection is None:
        return True
    params = callspec.params
    if callable(selection):
        return bool(selection(params))
    return any(
        all(params[name] == value for name, value in cell.items())
        for cell in selection)


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_collection_modifyitems(session, config, items):
    test_prefix = config.getoption("--test-prefix")
    waives_file = config.getoption("--waives-file")

    # Before -m deselection runs: cases outside their module's pre-merge
    # selection are post_merge, which pre-merge stages leave out (see
    # _stage_unittest_markexpr in tests/integration/defs/test_unittests.py).
    for item in items:
        if not _is_pre_merge_case(item):
            item.add_marker(pytest.mark.post_merge)

    yield

    if test_prefix:
        # Override the internal nodeid of each item to contain the correct test prefix.
        # This is needed for reporting to correctly process the test name in order to bucket
        # it into the appropriate test suite.
        for item in items:
            item._nodeid = f"{test_prefix}/{item._nodeid}"

    if waives_file:
        apply_waives_ut(waives_file, items, config)
    # Ray tests are disabled by default
    run_ray = config.getoption("--run-ray") or os.environ.get(
        "TLLM_RUN_RAY_TESTS") == "1"
    if not run_ray:
        skip_marker = pytest.mark.skip(
            reason=
            "Ray tests skipped; pass --run-ray or set TLLM_RUN_RAY_TESTS=1")
        for item in items:
            if "ray" in item.keywords:
                item.add_marker(skip_marker)

    # Last, so a waived no_xdist test is still reported as skipped by the serial phase.
    xdist_phase.split_items(config, items)


def pytest_sessionstart(session):
    if session.config.getoption("--run-ray"):
        os.environ["TLLM_DISABLE_MPI"] = "1"
        os.environ["TLLM_RAY_FORCE_LOCAL_CLUSTER"] = "1"
        os.environ["RAY_raylet_start_wait_time_s"] = "120"

    # To counter TransformerEngine v2.3's lazy_compile deferral,
    # which will cause Pytest thinks there's a thread leakage.
    import torch._inductor.async_compile  # noqa: F401


# Bound at import, before any test can monkeypatch torch.cuda.is_initialized.
_cuda_is_initialized = torch.cuda.is_initialized


@pytest.fixture(autouse=True)
def cuda_error_early_quit(capfd):
    """
    Fixture to handle CUDA error.

    CUDA error are usually persistent that requires restart process to recover.
    Immediately stop the current worker when CUDA error occurred.
    It will then be restarted by the master process.
    """
    if torch.cuda.is_available() and os.environ.get("PYTEST_XDIST_WORKER",
                                                    None):
        try:
            yield
            # The test's torch.cuda monkeypatches are still active here: a
            # mocked synchronize(), current_device(), device_count() or
            # is_initialized() must not decide whether this worker quits.
            # Synchronize the device CUDA really uses through the C binding,
            # and only if this process has initialized CUDA.
            if _cuda_is_initialized():
                torch._C._cuda_synchronize()
        except RuntimeError as e:
            msg = str(e)
            if 'CUDA error:' in msg:
                with capfd.disabled():
                    traceback.print_exception(e, file=sys.stderr)
                    print("CUDA Error occurred, worker must quit now",
                          file=sys.stderr)
                os._exit(1)
            raise
    else:
        yield


@pytest.fixture(autouse=True)
def torch_empty_cache() -> None:
    """
    Automatically empty the torch CUDA cache before each test, to reduce risk of OOM errors.
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture(autouse=True)
def verify_skipped_device_copies(monkeypatch) -> None:
    """Verify skipped and unchanged device copies in every test.

    The copy plan's check mode (device_copy.CHECK_MODE) is turned on when the test's modules imported
    device_copy at collection, so tests that never touch it do not import the PyTorch backend.
    """
    monkeypatch.setattr(
        "tensorrt_llm._device_copy._verify_skipped_device_copies", True)
    module = sys.modules.get("tensorrt_llm._torch.pyexecutor.device_copy")
    if module is not None:
        monkeypatch.setattr(module, "CHECK_MODE", True)


@pytest.fixture(scope="module")
def mpi_pool_executor(request):
    """
    Start an MPIPoolExecutor with `request.param` workers.

    Consumers must set the worker count via indirect parametrization, e.g.
    ``@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)``.
    """
    num_workers = request.param
    with MPIPoolExecutor(num_workers) as executor:
        # mpi4py exposes this as a read-only property in current releases.
        # Fall back to the requested value for older releases, but reject a
        # not-yet-populated or mismatched property before a test can submit
        # zero tasks and pass vacuously.
        actual_num_workers = getattr(executor, "num_workers", num_workers)
        if actual_num_workers != num_workers or actual_num_workers <= 0:
            raise RuntimeError(
                "MPIPoolExecutor worker count must be positive and match the "
                f"requested pool size: requested={num_workers}, "
                f"reported={actual_num_workers}")
        if not hasattr(executor, "num_workers"):
            setattr(executor, "num_workers", actual_num_workers)
        yield executor


def pytest_generate_tests(metafunc: pytest.Metafunc):
    if metafunc.definition.get_closest_marker('mpi_ray_parity'):
        run_ray = metafunc.config.getoption("--run-ray") or os.environ.get(
            "TLLM_RUN_RAY_TESTS") == "1"
        if run_ray:
            metafunc.parametrize(
                'ray_mode',
                [
                    pytest.param('ray', id='ray', marks=pytest.mark.ray),
                ],
                indirect=True,
            )


@pytest.fixture
def ray_mode(request):
    return getattr(request, 'param', 'mpi')


@pytest.fixture(autouse=True)
def _maybe_force_ray(request, monkeypatch, ray_mode):
    """
    Patch the LLM class (torch only) to use Ray executor.
    """
    if 'mpi_ray_parity' not in request.node.keywords or ray_mode != 'ray':
        return

    def wrap_llm(cls):

        class LLMProxy(cls):

            def __init__(self, *args, **kwargs):
                kwargs["orchestrator_type"] = "ray"
                super().__init__(*args, **kwargs)

        return LLMProxy

    test_mod = request.node.module

    # Only patch the torch LLM class
    if hasattr(test_mod, 'LLM'):
        monkeypatch.setattr(test_mod,
                            'LLM',
                            wrap_llm(test_mod.LLM),
                            raising=False)
    if hasattr(test_mod, 'LLM_torch'):
        monkeypatch.setattr(test_mod,
                            'LLM_torch',
                            wrap_llm(test_mod.LLM_torch),
                            raising=False)

    try:
        import tensorrt_llm.llmapi.llm as llm_mod
        monkeypatch.setattr(llm_mod,
                            'LLM',
                            wrap_llm(llm_mod.LLM),
                            raising=False)
    except Exception:
        pass


@pytest.fixture(scope="module")
def process_gpu_memory_info_available():
    """
    Checks if NVML can get per-process memory information.
    """

    # Allocate a small tensor to test memory tracking
    tensor = torch.zeros(4096, dtype=torch.int32, device='cuda')
    torch.cuda.synchronize()

    # Try to get memory usage
    usage = get_current_process_gpu_memory()

    # Clean up
    del tensor
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    if usage == 0:
        warnings.warn("Per process memory information unavailable.")
        return False

    return True


@pytest.fixture(scope="function")
def setup_ray_cluster() -> Generator[int, None, None]:
    import time

    os.environ.setdefault("RAY_raylet_start_wait_time_s", "120")
    runtime_env = {
        "env_vars": {
            "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"
        }
    }
    ray_init_args = {
        "include_dashboard": False,
        "namespace": "test",
        "ignore_reinit_error": True,
        "runtime_env": runtime_env
    }
    # Retry ray.init() to handle transient GCS/raylet startup timeouts on busy CI nodes.
    max_retries = 3
    for attempt in range(max_retries):
        try:
            ray.init(address="local", **ray_init_args)
            break
        except Exception:
            if ray.is_initialized():
                ray.shutdown()
            if attempt == max_retries - 1:
                raise
            time.sleep(5)
    try:
        gcs_addr = ray.get_runtime_context().gcs_address
        port = int(gcs_addr.split(":")[1])
        # Allow raylet to complete GCS registration before tests create actors.
        time.sleep(2)
        yield port
    finally:
        if ray.is_initialized():
            ray.shutdown()


def pytest_runtest_setup(item):
    _prefetch_hooks.pytest_runtest_setup(item)


def pytest_sessionfinish(session, exitstatus):
    _prefetch_hooks.pytest_sessionfinish(session, exitstatus)
