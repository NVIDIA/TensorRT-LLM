# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the CBTS coverage bootstrap.

Covers jenkins/scripts/cbts/cbts_injectors and jenkins/scripts/cbts/cbts/coverage/collection.
These pin the properties that fail silently when broken: a hookless plugin loses every
per-test context, and a leaked role makes a child answer to its parent's.
"""

import os
import shutil
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.coverage.collection import process_roles
from cbts.coverage.collection.pystart import PyStartTracker

pytestmark = pytest.mark.cpu_only

_CBTS_OUTER = Path(__file__).resolve().parents[4] / "jenkins" / "scripts" / "cbts"
_CBTS_INJECTORS = _CBTS_OUTER / "cbts_injectors"
# Both entries are needed: cbts_injectors/ for bare `sitecustomize`/`cbts_plugin`
# imports (what Python's site machinery and pytest -p actually load by name), the
# outer dir for the `cbts.*` package those two files import normally.
_BOOTSTRAP_PYTHONPATH = os.pathsep.join([str(_CBTS_INJECTORS), str(_CBTS_OUTER)])

_PROBE_PLUGIN = """
import os

import sitecustomize
from cbts.coverage.collection.channel import announced_address


def pytest_runtest_teardown(item):
    print(f"[probe] ctx={sitecustomize._tracker._ctx}")
    # pytest_configure bound the channel and published where it is.
    address = announced_address()
    print(f"[probe] channel={'yes' if address and os.path.exists(address) else 'no'}")
"""


@pytest.mark.parametrize(
    ("orig_argv", "expected"),
    [
        ([sys.executable, "-m", "mpi4py.futures.server"], True),
        # FlashInfer per-process workspace isolation overrides python_args to "-c <bootstrap>",
        # but mpi4py's client_spawn still appends the trailing "-m mpi4py.futures.server"
        # tokens (inert under -c, but still present in orig_argv).
        (
            [
                sys.executable,
                "-c",
                "<bootstrap script>",
                "/some/path",
                "-m",
                "mpi4py.futures.server",
            ],
            True,
        ),
        ([sys.executable, "-m", "pytest"], False),
        ([sys.executable, "trtllm-serve"], False),
        ([sys.executable, "-c", "print(1)"], False),
        ([], False),
    ],
)
def test_is_mpi_pool_worker_matches_the_spawn_signature(monkeypatch, orig_argv, expected):
    monkeypatch.setattr(sys, "orig_argv", orig_argv, raising=False)
    assert process_roles.is_mpi_pool_worker() is expected


@pytest.mark.parametrize(
    ("orig_argv", "expected"),
    [
        ([sys.executable, "-u", "/opt/site-packages/ray/_private/runtime_env/agent/main.py"], True),
        ([sys.executable, "-m", "ray._private.runtime_env.agent.main"], True),
        ([sys.executable, "/opt/site-packages/ray/_private/workers/default_worker.py"], True),
        ([sys.executable, "/opt/myapp/main.py"], False),
        ([sys.executable, "/opt/not-ray/_private/runtime_env/agent/main.py"], False),
        (
            [sys.executable, "-c", "print('x')", "/opt/ray/_private/runtime_env/agent/main.py"],
            False,
        ),
        (
            [sys.executable, "/opt/myapp/main.py", "/opt/ray/_private/runtime_env/agent/main.py"],
            False,
        ),
    ],
)
def test_ray_infra_launch_targets(monkeypatch, orig_argv, expected):
    monkeypatch.setattr(sys, "orig_argv", orig_argv, raising=False)
    assert process_roles.is_ray_infra_process() is expected


def test_note_taint_none_means_self_but_empty_string_is_preserved(tmp_path):
    """Regression: `process_uid or self.process_uid` conflated an unidentified subscriber.

    An empty-string uid used to be indistinguishable from "this tracker" -- only `None`
    may substitute `self.process_uid`.
    """
    tracker = PyStartTracker([], str(tmp_path))

    tracker.note_taint(None, "test_a", "incomplete", "did_not_finish_before_deadline")
    tracker.note_taint("", "test_b", "incomplete", "context_channel_unreachable")
    tracker.note_taint("some-other-pid", "test_c", "attribution", "context_not_acknowledged")

    by_test = {nodeid: process_uid for process_uid, nodeid, _kind, _reason in tracker._taints}
    assert by_test["test_a"] == tracker.process_uid
    assert by_test["test_b"] == ""
    assert by_test["test_c"] == "some-other-pid"


def test_note_process_diagnostic_round_trips_through_save(tmp_path):
    """Arbitrary {key: value} facts about another process reach the saved leaf database."""
    import sqlite3

    tracker = PyStartTracker([], str(tmp_path), stage="x86_64")
    tracker.note_taint("dead-worker", "test_a", "incomplete", "subscriber_confirmed_dead")
    tracker.note_process_diagnostic(
        "dead-worker",
        {"cmdline": "python3 worker.py", "pytest_current_test": "unittest/foo.py::test_bar (call)"},
    )
    # No-op: an empty facts mapping has nothing to record.
    tracker.note_process_diagnostic("other-worker", {})

    path = tracker.save()
    assert path is not None

    connection = sqlite3.connect(path)
    try:
        rows = connection.execute(
            "SELECT process.uid, process_diagnostic.key, process_diagnostic.value "
            "FROM process_diagnostic JOIN process ON process.id = process_diagnostic.process_id "
            "ORDER BY process_diagnostic.key"
        ).fetchall()
    finally:
        connection.close()
    assert rows == [
        ("dead-worker", "cmdline", "python3 worker.py"),
        ("dead-worker", "pytest_current_test", "unittest/foo.py::test_bar (call)"),
    ]


def test_save_only_if_dirty_skips_unchanged_and_tracks_every_mutation(tmp_path, monkeypatch):
    """Periodic saves skip rewriting when state is clean, and flush every mutation or fork."""
    import sqlite3

    from cbts.coverage.collection import pystart as pystart_mod

    repo = tmp_path / "repo"
    pkg = repo / "tensorrt_llm"
    pkg.mkdir(parents=True)
    source = pkg / "sample.py"
    source.write_text("def first():\n    return 1\n\ndef second():\n    return 2\n")
    namespace: dict[str, object] = {}
    exec(compile(source.read_text(), str(source), "exec"), namespace)

    # Capture tmp_path roots before os.path.realpath is patched so an instrumented
    # pytest worker's own periodic saves do not collide with this test's counters.
    own_dirs = (str(tmp_path), os.path.realpath(tmp_path))
    own_prefixes = tuple(root.rstrip(os.sep) + os.sep for root in own_dirs)
    test_thread = threading.get_ident()

    def _in_own_root(value: object) -> bool:
        if not isinstance(value, (str, bytes, os.PathLike)):
            return False
        path_str = os.fsdecode(os.fspath(value))
        return path_str in own_dirs or path_str.startswith(own_prefixes)

    writes = 0
    real_write = pystart_mod.write_leaf_database

    def counting_write(path, *args, **kwargs):
        nonlocal writes
        if _in_own_root(path):
            writes += 1
        return real_write(path, *args, **kwargs)

    monkeypatch.setattr(pystart_mod, "write_leaf_database", counting_write)

    tracker = PyStartTracker([str(pkg)], str(tmp_path), stage="unit", repository_root=str(repo))
    tracker.switch_test_context("unit/test_a.py::test_one")

    # Empty tracker has nothing to persist.
    assert tracker.save(only_if_dirty=True) is None
    assert writes == 0

    # New touch marks dirty and records a canonicalized repository-relative path.
    tracker._on_py_start(namespace["first"].__code__, 0)
    realpath_calls: list[str] = []
    real_realpath = os.path.realpath

    def counting_realpath(value, *args, **kwargs):
        if threading.get_ident() == test_thread and (
            not os.path.isabs(value) or _in_own_root(value)
        ):
            realpath_calls.append(os.fsdecode(os.fspath(value)))
        return real_realpath(value, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(os.path, "realpath", counting_realpath)
        first_path = tracker.save(only_if_dirty=True)
    assert first_path is not None
    assert tracker._source_files[str(source)] == "tensorrt_llm/sample.py"
    assert realpath_calls == []
    assert writes == 1

    # Repeat touch of the same function or clean periodic save does not rewrite the file.
    tracker._on_py_start(namespace["first"].__code__, 0)
    assert tracker.save(only_if_dirty=True) == first_path
    assert writes == 1

    # Explicit save (only_if_dirty=False) still writes a fresh atomic snapshot.
    assert tracker.save() == first_path
    assert writes == 2

    # Each mutating API marks dirty so the next only_if_dirty save persists it.
    mutations = [
        lambda: tracker._on_py_start(namespace["second"].__code__, 0),
        lambda: tracker.record_outcome("unit/test_a.py::test_one", "passed"),
        lambda: tracker.note_taint(None, "unit/test_a.py::test_one", "incomplete", "r"),
        lambda: tracker.note_process_diagnostic("worker-1", {"k": "v"}),
    ]
    expected_writes = 2
    for mutate in mutations:
        mutate()
        assert tracker.save(only_if_dirty=True) == first_path
        expected_writes += 1
        assert writes == expected_writes
        # Clean again immediately after save.
        assert tracker.save(only_if_dirty=True) == first_path
        assert writes == expected_writes
        # Repeating the identical record does not mark dirty or rewrite.
        mutate()
        assert tracker.save(only_if_dirty=True) == first_path
        assert writes == expected_writes

    # Replacing an existing outcome or diagnostic value marks dirty and persists the new value.
    replacements = [
        lambda: tracker.record_outcome("unit/test_a.py::test_one", "failed"),
        lambda: tracker.note_process_diagnostic("worker-1", {"k": "v2"}),
    ]
    for replace in replacements:
        replace()
        assert tracker.save(only_if_dirty=True) == first_path
        expected_writes += 1
        assert writes == expected_writes
        replace()
        assert tracker.save(only_if_dirty=True) == first_path
        assert writes == expected_writes

    with sqlite3.connect(first_path) as connection:
        parent_outcomes = connection.execute(
            "SELECT case_stage.test, test_result.outcome "
            "FROM test_result JOIN case_stage ON case_stage.id = test_result.case_stage_id"
        ).fetchall()
        parent_diagnostics = connection.execute(
            "SELECT process, key, value FROM process_diagnostic_rows"
        ).fetchall()
    assert parent_outcomes == [("test_a.py::test_one", "failed")]
    assert parent_diagnostics == [("worker-1", "k", "v2")]

    # Forked child (new PID) writes its own leaf file even when revision is unchanged.
    # Only this thread sees the fake PID so an instrumented worker's save threads keep
    # their real PID and do not publish a stray leaf file.
    child_pid = os.getpid() + 100_000
    real_getpid = os.getpid

    def child_getpid():
        return child_pid if threading.get_ident() == test_thread else real_getpid()

    with monkeypatch.context() as mp:
        mp.setattr(os, "getpid", child_getpid)
        child_path = tracker.save(only_if_dirty=True)
    assert child_path is not None and child_path != first_path
    assert f".pid{child_pid}.sqlite" in child_path
    assert writes == expected_writes + 1

    with sqlite3.connect(child_path) as connection:
        touches = sorted(
            connection.execute("SELECT test, file, qualname FROM touch_rows").fetchall()
        )
        outcomes = connection.execute(
            "SELECT case_stage.test, test_result.outcome "
            "FROM test_result JOIN case_stage ON case_stage.id = test_result.case_stage_id"
        ).fetchall()
        diagnostics = connection.execute(
            "SELECT process, key, value FROM process_diagnostic_rows"
        ).fetchall()
    assert touches == [
        ("unit/test_a.py::test_one", "tensorrt_llm/sample.py", "first"),
        ("unit/test_a.py::test_one", "tensorrt_llm/sample.py", "second"),
    ]
    assert outcomes == [("test_a.py::test_one", "failed")]
    assert diagnostics == [("worker-1", "k", "v2")]

    # Check leaf permissions under umask 0002 in an isolated subprocess so this test never
    # changes the process-wide umask while an instrumented worker's save thread may run.
    perm_dir = tmp_path / "perm_check"
    perm_dir.mkdir()
    perm_env = dict(os.environ)
    perm_env.pop("CBTS_COVERAGE_CONFIG", None)
    perm_env["PYTHONPATH"] = str(_CBTS_OUTER)
    perm_probe = textwrap.dedent(f"""
        import os
        from cbts.coverage.collection.pystart import PyStartTracker

        os.umask(0o002)
        tracker = PyStartTracker([], {str(perm_dir)!r}, stage="unit")
        tracker.note_process_diagnostic("worker-1", {{"k": "v"}})
        leaf = tracker.save(only_if_dirty=True)
        assert leaf is not None
        mode = os.stat(leaf).st_mode & 0o777
        assert mode == 0o644, f"expected 0644 under umask 0002, got {{oct(mode)}}"
    """)
    perm_result = subprocess.run(
        [sys.executable, "-c", perm_probe],
        env=perm_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert perm_result.returncode == 0, perm_result.stdout + perm_result.stderr


def test_periodic_save_does_not_rewrite_leaf_once_touches_stabilize(cbts_env):
    """The background periodic-save thread skips clean ticks and still flushes later touches."""
    env, workdir = cbts_env
    (workdir / "product" / "steady.py").write_text(
        "def step(x):\n    return x + 1\n\ndef after_idle(x):\n    return x + 2\n"
    )
    env["CBTS_PERIODIC_SAVE_SECONDS"] = "0.1"
    env["CBTS_TEST_ID"] = "unit/test_steady.py::test_loop"
    env["PYTHONPATH"] = os.pathsep.join([str(workdir / "product"), env["PYTHONPATH"]])
    probe = textwrap.dedent(f"""
        import glob, os, sitecustomize, sqlite3, threading, time
        import steady

        def read_qualnames(path):
            with sqlite3.connect(path) as db:
                return {{
                    row[0]
                    for row in db.execute(
                        "SELECT qualname FROM touch_rows WHERE test = ?",
                        ("unit/test_steady.py::test_loop",),
                    )
                }}

        cond = threading.Condition()
        completed_ticks = 0
        save_errors = []
        real_save = sitecustomize._tracker.save

        def counted_save(*args, **kwargs):
            global completed_ticks
            try:
                result = real_save(*args, **kwargs)
            except BaseException as exc:
                with cond:
                    save_errors.append(repr(exc))
                    cond.notify_all()
                raise
            with cond:
                completed_ticks += 1
                cond.notify_all()
            return result

        sitecustomize._tracker.save = counted_save

        def wait_for_ticks(target, timeout=5.0):
            deadline = time.monotonic() + timeout
            with cond:
                while completed_ticks < target and not save_errors:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    cond.wait(remaining)
                assert not save_errors, f"periodic save raised: {{save_errors}}"
                return True

        steady.step(1)
        pattern = {str(workdir / ".cbtscov.*.sqlite")!r}
        # Two completed ticks after step() guarantees at least one tick started after the touch.
        with cond:
            initial_target = completed_ticks + 2
        assert wait_for_ticks(initial_target), "periodic-save worker did not complete initial ticks"
        matches = glob.glob(pattern)
        assert matches, "initial periodic save did not land"
        leaf = matches[0]
        assert "step" in read_qualnames(leaf), "initial periodic save missed steady.step"
        stable_stat = os.stat(leaf)
        stable_sig = (stable_stat.st_ino, stable_stat.st_mtime_ns)
        # Call the already-recorded function and wait for multiple completed clean ticks;
        # the leaf file must not be rewritten.
        for i in range(5):
            steady.step(i)
        with cond:
            clean_target = completed_ticks + 3
        assert wait_for_ticks(clean_target), "periodic-save worker did not complete clean ticks"
        after_stat = os.stat(leaf)
        after_sig = (after_stat.st_ino, after_stat.st_mtime_ns)
        assert after_sig == stable_sig, f"leaf rewritten while clean: {{stable_sig}} -> {{after_sig}}"

        # A later new touch before shutdown must still be flushed by a subsequent periodic tick,
        # proving the background worker remained alive through the clean ticks.
        steady.after_idle(2)
        with cond:
            dirty_target = completed_ticks + 2
        assert wait_for_ticks(dirty_target), "periodic-save worker did not complete dirty ticks"
        assert "after_idle" in read_qualnames(leaf), (
            "periodic-save worker did not flush a later new touch before shutdown"
        )
        final_stat = os.stat(leaf)
        final_sig = (final_stat.st_ino, final_stat.st_mtime_ns)
        assert final_sig != stable_sig, "leaf stat did not advance after flushing a new touch"
        assert not save_errors, f"periodic save raised: {{save_errors}}"
        """)
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


_ROLE_REPORTER = """
def test_role(capsys):
    import os, subprocess, sys
    child = subprocess.run(
        [sys.executable, "-c", "import os; print(os.environ.get('CBTS_PROCESS_ROLE', '<unset>'))"],
        capture_output=True, text=True, check=True,
    )
    with capsys.disabled():
        print(f"[probe] self={os.environ.get('CBTS_PROCESS_ROLE', '<unset>')} "
              f"child={child.stdout.strip()}")
"""


@pytest.fixture
def cbts_env(tmp_path):
    """A minimal instrumented workspace: rcfile, dummy test, probe plugin, env."""
    source_root = tmp_path / "product"
    source_root.mkdir()
    rcfile = tmp_path / ".coveragerc"
    rcfile.write_text(
        textwrap.dedent(f"""
            [run]
            source =
                {source_root}/
            data_file = {tmp_path}/.coverage.unit
            """)
    )
    (tmp_path / "test_dummy.py").write_text(
        textwrap.dedent("""
            def test_a():
                pass
            """)
    )
    (tmp_path / "probe_plugin.py").write_text(_PROBE_PLUGIN)

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([_BOOTSTRAP_PYTHONPATH, str(tmp_path)])
    env["CBTS_COVERAGE_CONFIG"] = str(rcfile)
    env["CBTS_STAGE"] = "unit"
    env.pop("CBTS_TEST_ID", None)
    env.pop("CBTS_CONTEXT_SOCKET", None)
    return env, tmp_path


def _invocations():
    """Interpreter spellings that must all reach the same plugin registration."""
    yield pytest.param([sys.executable, "-m", "pytest"], id="python-m-pytest")
    # An interpreter option before -m pushes "pytest" further along argv; positional
    # argv scanning used to miss it and silently disable per-test attribution.
    yield pytest.param([sys.executable, "-X", "importtime", "-m", "pytest"], id="python-X-m-pytest")
    console_script = shutil.which("pytest")
    if console_script:
        yield pytest.param([console_script], id="pytest-console-script")


@pytest.mark.parametrize("launcher", list(_invocations()))
def test_plugin_registers_regardless_of_invocation(cbts_env, launcher):
    env, workdir = cbts_env
    env["CBTS_PROCESS_ROLE"] = "outer_pytest"
    result = subprocess.run(
        launcher
        + [
            "-q",
            "-s",
            "-p",
            "no:cacheprovider",
            "-p",
            "cbts_plugin",
            "-p",
            "probe_plugin",
            "test_dummy.py",
        ],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # The context only reaches the tracker through the plugin's runtest hook.
    assert "[probe] ctx=test_dummy.py::test_a" in result.stdout, (
        f"plugin hooks never ran\n{result.stdout}{result.stderr}"
    )
    # pytest_configure bound the channel and published its address for subprocesses.
    assert "[probe] channel=yes" in result.stdout, result.stdout


def test_process_role_is_consumed_not_inherited(cbts_env):
    """A child must not answer to its parent's role."""
    env, workdir = cbts_env
    env["CBTS_PROCESS_ROLE"] = "outer_pytest"
    (workdir / "test_role.py").write_text(_ROLE_REPORTER)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "test_role.py"],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[probe] self=<unset> child=<unset>" in result.stdout, result.stdout


def test_build_and_ray_processes_opt_out(cbts_env):
    """Launch targets that must disable instrumentation for themselves and their subtree."""
    env, workdir = cbts_env
    probe = "import os; print(os.environ.get('CBTS_COVERAGE_CONFIG', '<unset>'))"
    (workdir / "setup.py").write_text(probe)
    (workdir / "default_worker.py").write_text(probe)
    (workdir / "regular.py").write_text(probe)
    agent = workdir / "ray" / "_private" / "runtime_env" / "agent" / "main.py"
    agent.parent.mkdir(parents=True)
    agent.write_text(probe)
    (workdir / "main.py").write_text(probe)

    for script, expected in (
        ("setup.py", "<unset>"),
        ("default_worker.py", "<unset>"),
        (str(agent), "<unset>"),
        ("main.py", env["CBTS_COVERAGE_CONFIG"]),
        ("regular.py", env["CBTS_COVERAGE_CONFIG"]),
    ):
        result = subprocess.run(
            [sys.executable, script],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        assert result.stdout.strip() == expected, f"{script}: {result.stdout}"

    agent.write_text(
        "import os, subprocess, sys\n"
        "print(os.environ.get('CBTS_COVERAGE_CONFIG', '<unset>'))\n"
        "subprocess.run([sys.executable, '-c', "
        "\"import os; print(os.environ.get('CBTS_COVERAGE_CONFIG', '<unset>'))\"], check=True, timeout=45)\n"
    )
    result = subprocess.run(
        [sys.executable, str(agent)],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert result.stdout.splitlines() == ["<unset>", "<unset>"]


def _write_fakeprod(workdir):
    """A tiny product package: a class (import-time body) plus a function (call-time body)."""
    package = workdir / "product" / "fakeprod"
    package.mkdir()
    (package / "__init__.py").write_text(
        textwrap.dedent("""
            class AtImportTime:
                pass


            def work():
                return 1
            """)
    )
    # The source root is the package itself, so "fakeprod" is the top-level name watched for.
    (workdir / ".coveragerc").write_text(
        textwrap.dedent(f"""
            [run]
            source =
                {package}/
            data_file = {workdir}/.coverage.unit
            """)
    )


_RECORD_PROBE = textwrap.dedent("""
    print('before', sitecustomize._tracker._active)
    import fakeprod
    print('after', sitecustomize._tracker._active)
    fakeprod.work()
    print(
        'recorded',
        sorted(q for _f, q in sitecustomize._tracker._data.get('suite.py::test_x', ())),
    )
    """)


def test_a_generic_product_process_activates_immediately(cbts_env):
    """Any product process other than an MPI pool worker activates PY_START right away."""
    env, workdir = cbts_env
    _write_fakeprod(workdir)
    env["PYTHONPATH"] = os.pathsep.join([_BOOTSTRAP_PYTHONPATH, str(workdir / "product")])
    env["CBTS_TEST_ID"] = "suite.py::test_x"
    env.pop("CBTS_PROCESS_ROLE", None)

    result = subprocess.run(
        [sys.executable, "-c", "import sitecustomize\n" + _RECORD_PROBE],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "before True" in result.stdout, result.stdout
    assert "after True" in result.stdout, result.stdout
    # Nothing is deferred, so the class body's import-time execution is recorded too.
    assert "recorded ['<module>', 'AtImportTime', 'work']" in result.stdout, result.stdout


def test_py_start_unavailable_is_tainted(cbts_env):
    """Regression: PyStartTracker.start() returning False must not go unflagged.

    sys.monitoring's PY_START tool can fail to register (another tool already holds
    the id, or the callback registration itself raises); when it does, this process
    will record zero touches for its entire life, and nothing else can see that to
    flag it -- it must taint itself.
    """
    env, workdir = cbts_env
    env["CBTS_TEST_ID"] = "suite.py::test_x"
    env.pop("CBTS_PROCESS_ROLE", None)

    # `-S` skips automatic sitecustomize import at startup, so this script can patch
    # PyStartTracker.start *before* triggering site processing itself via site.main()
    # -- otherwise sitecustomize would already have run the real start() by the time
    # any -c code got control.
    script = textwrap.dedent("""
        from cbts.coverage.collection.pystart import PyStartTracker
        PyStartTracker.start = lambda self: False
        import site
        site.main()
        import sitecustomize
        print('active', sitecustomize._tracker._active)
        print('taints', sorted((k, r) for _p, _n, k, r in sitecustomize._tracker._taints))
        """)
    result = subprocess.run(
        [sys.executable, "-S", "-c", script],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "active False" in result.stdout, result.stdout
    assert "taints [('incomplete', 'py_start_unavailable')]" in result.stdout, result.stdout


def test_py_start_raising_does_not_abort_the_product_process(cbts_env):
    """Regression: an *exception* from start(), not just a False return, must not escape.

    Coverage must never decide whether the product can start -- an unanticipated
    failure inside PyStartTracker.start() (not just the documented False-return
    case) must still be swallowed and tainted, not propagated into whatever called
    activation.
    """
    env, workdir = cbts_env
    env["CBTS_TEST_ID"] = "suite.py::test_x"
    env.pop("CBTS_PROCESS_ROLE", None)

    script = textwrap.dedent("""
        from cbts.coverage.collection.pystart import PyStartTracker
        def _raise(self):
            raise RuntimeError('boom')
        PyStartTracker.start = _raise
        import site
        site.main()
        import sitecustomize
        print('active', sitecustomize._tracker._active)
        print('taints', sorted((k, r) for _p, _n, k, r in sitecustomize._tracker._taints))
        """)
    result = subprocess.run(
        [sys.executable, "-S", "-c", script],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "active False" in result.stdout, result.stdout
    assert "taints [('incomplete', 'py_start_unavailable')]" in result.stdout, result.stdout


def test_mpi_worker_activation_failure_does_not_abort_the_sync_handshake(cbts_env):
    """Regression: an activation failure inside the MPI sync-handshake hook must not escape.

    `_install_worker_sync_hook` wraps mpi4py's own `_sync_set_data`, called from deep
    inside a real MPI handshake. If `_activate_tracker()` raised there, it would
    propagate into mpi4py's own code and could abort or corrupt the worker's startup
    -- exactly the behavior-altering failure CBTS must never cause.
    """
    pytest.importorskip("mpi4py.futures")
    env, workdir = cbts_env
    address = str(workdir / "server.sock")
    env.pop("CBTS_CONTEXT_SOCKET", None)
    env["CBTS_TEST_ID"] = "suite.py::test_x"
    env.pop("CBTS_PROCESS_ROLE", None)

    from cbts.coverage.collection.channel import ContextServer

    server = ContextServer.start(address)
    server.announce("suite.py::test_x", ack_timeout=0)
    try:
        script = textwrap.dedent(f"""
            from cbts.coverage.collection.pystart import PyStartTracker
            def _raise(self):
                raise RuntimeError('boom')
            PyStartTracker.start = _raise
            import sys
            sys.orig_argv = [sys.executable, '-m', 'mpi4py.futures.server']
            import site
            site.main()
            import sitecustomize
            from mpi4py.futures import _lib
            result = _lib._sync_set_data({{'env': {{'CBTS_CONTEXT_SOCKET': {address!r}}}}})
            print('sync-returned', result is not None)
            print('active', sitecustomize._tracker._active)
            print('taints', sorted((k, r) for _p, _n, k, r in sitecustomize._tracker._taints))
            """)
        result = subprocess.run(
            [sys.executable, "-S", "-c", script],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        server.close(drain_timeout=0.5)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "sync-returned True" in result.stdout, result.stdout
    assert "active False" in result.stdout, result.stdout
    assert "taints [('incomplete', 'py_start_unavailable')]" in result.stdout, result.stdout


def test_a_process_that_exits_normally_does_not_taint_the_channel(cbts_env):
    """Regression: a normal process exit must send LEAVE, not a bare EOF.

    A process that early exit normally should send LEAVE so it won't be considered crashed.
    """
    from cbts.coverage.collection.channel import ContextServer

    env, workdir = cbts_env
    _write_fakeprod(workdir)
    address = str(workdir / "server.sock")
    server = ContextServer.start(address)
    try:
        env["PYTHONPATH"] = os.pathsep.join([_BOOTSTRAP_PYTHONPATH, str(workdir / "product")])
        env["CBTS_CONTEXT_SOCKET"] = address
        env["CBTS_TEST_ID"] = "suite.py::test_x"
        env.pop("CBTS_PROCESS_ROLE", None)

        result = subprocess.run(
            [sys.executable, "-c", "import sitecustomize\nimport fakeprod\nfakeprod.work()\n"],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr

        deadline = time.monotonic() + 5.0
        while server.subscriber_count and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.subscriber_count == 0, "subscriber never left"

        # Any test announced after this point would be wrongly tainted on the departed
        # subscriber's behalf if its exit had been mistaken for a crash.
        server.announce("suite.py::test_after", ack_timeout=0)
        assert server.taints == []
    finally:
        server.close(drain_timeout=0.5)


def test_an_mpi_pool_worker_defers_activation_to_the_sync_handshake(cbts_env):
    """An MPI pool worker is the one process type with deferred activation.

    Its channel address arrives only through mpi4py's own sync handshake
    (`_lib._sync_set_data`), not at exec like an ordinary child's, so activation
    (subscribe + PY_START together) is deferred to that hook instead of being
    attempted at interpreter startup, when it is guaranteed to find no address. The
    handshake still runs before any product import, so deferring to it loses nothing.
    """
    pytest.importorskip("mpi4py.futures")
    env, workdir = cbts_env
    _write_fakeprod(workdir)
    address = str(workdir / "server.sock")
    env["PYTHONPATH"] = os.pathsep.join([_BOOTSTRAP_PYTHONPATH, str(workdir / "product")])
    env.pop("CBTS_CONTEXT_SOCKET", None)  # not yet known at interpreter startup
    env["CBTS_TEST_ID"] = "suite.py::test_x"
    env.pop("CBTS_PROCESS_ROLE", None)

    from cbts.coverage.collection.channel import ContextServer

    server = ContextServer.start(address)
    # Announced before the subscriber joins, so it lands on this context immediately
    # (the first frame is read inline by subscribe()) instead of the server's default
    # "" -- matching the real producer, which always has a current test by the time any
    # subscriber connects.
    server.announce("suite.py::test_x", ack_timeout=0)
    try:
        # `-S` skips automatic sitecustomize import at startup (PYTHONPATH entries still
        # land on sys.path regardless), so this script can fake sys.orig_argv to the
        # mpi4py.futures pool worker spawn signature *before* triggering site processing
        # itself via site.main() -- otherwise sitecustomize would already have inspected
        # the real argv by the time any -c code got control.
        script = (
            textwrap.dedent(f"""
                import sys
                sys.orig_argv = [sys.executable, '-m', 'mpi4py.futures.server']
                import site
                site.main()
                import sitecustomize
                print('active-before-sync', sitecustomize._tracker._active)
                print('subscribed-before-sync', sitecustomize._subscriber is not None)
                from mpi4py.futures import _lib
                # Simulate mpi4py applying the coordinator's env payload during the
                # worker's sync handshake, before any product import.
                _lib._sync_set_data({{'env': {{'CBTS_CONTEXT_SOCKET': {address!r}}}}})
                print('subscribed-after-sync', sitecustomize._subscriber is not None)
                """)
            + _RECORD_PROBE
        )
        result = subprocess.run(
            [sys.executable, "-S", "-c", script],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        server.close(drain_timeout=0.5)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "active-before-sync False" in result.stdout, result.stdout
    assert "subscribed-before-sync False" in result.stdout, result.stdout
    assert "subscribed-after-sync True" in result.stdout, result.stdout
    # PY_START is already active by the time _RECORD_PROBE's own check runs (right
    # after the sync handshake), and nothing was lost: the class body's import-time
    # execution is recorded, same as if activation had never been deferred at all.
    assert "before True" in result.stdout, result.stdout
    assert "recorded ['<module>', 'AtImportTime', 'work']" in result.stdout, result.stdout


def test_a_worker_that_joins_after_stop_does_not_leave_py_start_enabled(cbts_env):
    """Regression: ContextSubscriber.subscribe() can run on_stop synchronously.

    It reads the first frame inline, and here the (fake) producer answers a new
    connection with the STOP frame it already sent to everyone else (real ContextServer
    behavior once self._stopped is set: cbts_channel.py's _accept()). _activate_tracker
    must not then re-enable PY_START for a session that already saved and will never save
    again.
    """
    env, workdir = cbts_env
    _write_fakeprod(workdir)

    address = str(workdir / "fake-producer.sock")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(address)
    listener.listen(1)
    subscribed = threading.Event()

    def _fake_already_stopped_producer():
        conn, _ = listener.accept()
        subscribed.set()
        conn.recv(4096)  # drain the subscriber's IDENTITY frame; unread data + close resets
        conn.sendall(b"X 1\n")  # a STOP frame, as if this join arrived after close()'s STOP
        conn.close()

    threading.Thread(target=_fake_already_stopped_producer, daemon=True).start()

    env["PYTHONPATH"] = os.pathsep.join([_BOOTSTRAP_PYTHONPATH, str(workdir / "product")])
    env["CBTS_CONTEXT_SOCKET"] = address
    env["CBTS_TEST_ID"] = "suite.py::test_x"
    env.pop("CBTS_PROCESS_ROLE", None)

    script = "import sitecustomize\nprint('active', sitecustomize._tracker._active)\n"
    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        listener.close()
    assert result.returncode == 0, result.stdout + result.stderr
    assert subscribed.wait(5.0), "subprocess never joined the fake producer"
    assert "active False" in result.stdout, result.stdout


def test_pool_patch_is_installed_as_mpi4py_futures_is_imported(cbts_env):
    """No window between the executor class existing and its constructor being counted."""
    pytest.importorskip("mpi4py.futures")
    env, workdir = cbts_env
    env.pop("CBTS_PROCESS_ROLE", None)
    script = textwrap.dedent("""
        import sitecustomize
        from mpi4py.futures import MPIPoolExecutor
        print('patched', getattr(MPIPoolExecutor.__init__, '_cbts_patched_pool_init', False))
        """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "patched True" in result.stdout, result.stdout


def test_pool_env_patch_failure_is_recorded_as_a_taint():
    """Regression: a pool-env-merge failure must be recorded, not just printed.

    `_report_pool_env_unavailable` is `pool.py`'s own escape hatch for the
    `_patched_init` try/except: a worker that never gets the channel address has no
    later retry to find it, unlike one whose address merely arrives late, so this
    must land in the report via `hooks.active`, not just stderr.
    """
    from cbts.coverage.collection import hooks, pool

    recorded = []

    class _FakeHooks(hooks.Hooks):
        def record_channel_taints(self, taints):
            recorded.extend(taints)

    original = hooks.active
    hooks.active = _FakeHooks()
    try:
        pool._report_pool_env_unavailable(RuntimeError("boom"))
    finally:
        hooks.active = original

    assert sorted((kind, reason) for _uid, _nodeid, kind, reason in recorded) == [
        ("attribution", "pool_env_unavailable"),
        ("incomplete", "pool_env_unavailable"),
    ]


def test_install_pool_env_patch_never_raises(monkeypatch):
    """Regression: install_pool_env_patch() must swallow and taint any internal failure.

    It stands in for the product's own pool construction setup; an unexpected
    failure inside it (not just the documented ImportError) must not propagate.
    """
    from cbts.coverage.collection import hooks, pool

    def _boom():
        raise RuntimeError("boom")

    monkeypatch.setattr(pool, "_install_pool_env_patch", _boom)

    recorded = []

    class _FakeHooks(hooks.Hooks):
        def record_channel_taints(self, taints):
            recorded.extend(taints)

    monkeypatch.setattr(hooks, "active", _FakeHooks())

    assert pool.install_pool_env_patch() is False
    assert recorded


def test_patched_pool_init_calls_the_real_init_despite_a_merge_failure(monkeypatch):
    """Regression: a merge failure inside the patched __init__ must not block pool construction.

    `_patched_init` stands in for the product's own `MPIPoolExecutor` construction --
    on the critical path of every dynamically-spawned pool, including every
    multi-GPU deployment that uses one. Even an unanticipated failure merging the
    channel address in must not prevent the real constructor from running.
    """
    pytest.importorskip("mpi4py.futures")
    from cbts.coverage.collection import hooks, pool
    from mpi4py.futures import MPIPoolExecutor

    calls = []

    def _stub_init(self, *args, **kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(MPIPoolExecutor, "__init__", _stub_init, raising=False)
    assert pool._install_pool_env_patch() is True

    recorded = []

    class _FakeHooks(hooks.Hooks):
        def record_channel_taints(self, taints):
            recorded.extend(taints)

    monkeypatch.setattr(hooks, "active", _FakeHooks())
    monkeypatch.setenv("CBTS_CONTEXT_SOCKET", "/some/address")

    # A truthy, non-mapping 'env' makes dict(kwargs.get('env') or {}) raise TypeError.
    instance = object.__new__(MPIPoolExecutor)
    MPIPoolExecutor.__init__(instance, max_workers=1, env=42)

    assert calls == [{"max_workers": 1, "env": 42}]
    assert sorted((kind, reason) for _uid, _nodeid, kind, reason in recorded) == [
        ("attribution", "pool_env_unavailable"),
        ("incomplete", "pool_env_unavailable"),
    ]


def test_program_arguments_are_not_read_as_interpreter_options(cbts_env):
    """A script's own ``-m`` must not be mistaken for the interpreter's."""
    env, workdir = cbts_env
    (workdir / "regular.py").write_text(
        "import os; print(os.environ.get('CBTS_COVERAGE_CONFIG', '<unset>'))"
    )
    result = subprocess.run(
        [sys.executable, "regular.py", "-m", "pip"],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert result.stdout.strip() == env["CBTS_COVERAGE_CONFIG"], result.stdout


def test_a_session_without_a_channel_taints_every_test(cbts_env):
    """No channel means no subprocess ever left its inherited context."""
    import sqlite3

    env, workdir = cbts_env
    env["CBTS_PROCESS_ROLE"] = "outer_pytest"
    # An address the producer cannot bind, so pytest_configure gets no channel.
    env["CBTS_CONTEXT_SOCKET"] = "/proc/cbts-cannot-bind-here/ctx.sock"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "cbts_plugin",
            "test_dummy.py",
        ],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # The reason reaches the operator, not just the fact.
    assert "could not bind the context channel" in result.stderr, result.stderr
    assert "cbts-cannot-bind-here" in result.stderr, result.stderr
    assert "Error" in result.stderr, "the underlying OSError was swallowed:\n" + result.stderr

    # The taint rides in the producer's own leaf database, beside its touches.
    rows = []
    for leaf in workdir.glob(".cbtscov.*.sqlite"):
        with sqlite3.connect(f"file://{leaf}?mode=ro", uri=True) as db:
            rows += db.execute("SELECT test, kind, reason FROM taint_rows").fetchall()
    # Stage-scoped (empty test) and both kinds: without a channel every test may hold
    # another's rows and be missing its own, and nothing narrower can be named.
    assert sorted(rows) == [
        ("", "attribution", "no_context_channel"),
        ("", "incomplete", "no_context_channel"),
    ], f"{rows}\n{result.stdout}{result.stderr}"


def test_runtest_protocol_failure_does_not_prevent_the_test_from_running(cbts_env):
    """Regression: a context-switch failure must not stop the real test from running.

    Everything cbts_plugin's pytest_runtest_protocol does runs before the actual test
    body (it's a hookwrapper around the whole protocol); coverage must never be able
    to prevent that test from executing at all, even when something in its own
    bookkeeping breaks unexpectedly -- but a stderr line alone does not make the
    report itself reflect that its coverage cannot be trusted.
    """
    import sqlite3

    env, workdir = cbts_env
    env["CBTS_PROCESS_ROLE"] = "outer_pytest"
    (workdir / "conftest.py").write_text(
        textwrap.dedent("""
            from cbts.coverage.collection.pystart import PyStartTracker

            def _raise(self, nodeid):
                raise RuntimeError('boom')

            PyStartTracker.switch_test_context = _raise
            """)
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "cbts_plugin",
            "test_dummy.py",
        ],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout, result.stdout
    # The reason reaches the operator, not just the fact.
    assert "context switch to" in result.stderr, result.stderr

    rows = []
    for leaf in workdir.glob(".cbtscov.*.sqlite"):
        with sqlite3.connect(f"file://{leaf}?mode=ro", uri=True) as db:
            rows += db.execute("SELECT test, kind, reason FROM taint_rows").fetchall()
    assert sorted(rows) == [
        ("", "incomplete", "context_switch_failed"),
        ("unit/test_dummy.py::test_a", "attribution", "context_switch_failed"),
    ], f"{rows}\n{result.stdout}{result.stderr}"


_HARD_EXIT_PLUGIN = """
import os


def pytest_unconfigure(config):
    # Skips atexit, as a killed or hard-exiting process would.
    os._exit(0)
"""


def test_session_record_is_on_disk_without_the_atexit_save(cbts_env):
    """Sessionfinish writes touches, outcomes and taints; atexit is only a backstop."""
    import sqlite3

    env, workdir = cbts_env
    env["CBTS_PROCESS_ROLE"] = "outer_pytest"
    # No channel, so the session is tainted and the taint must survive alongside the rest.
    env["CBTS_CONTEXT_SOCKET"] = "/proc/cbts-cannot-bind-here/ctx.sock"
    (workdir / "hard_exit.py").write_text(_HARD_EXIT_PLUGIN)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "cbts_plugin",
            "-p",
            "hard_exit",
            "test_dummy.py",
        ],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    outcomes, taints = [], []
    for leaf in workdir.glob(".cbtscov.*.sqlite"):
        with sqlite3.connect(f"file://{leaf}?mode=ro", uri=True) as db:
            outcomes += db.execute(
                "SELECT test, outcome FROM test_case_meta WHERE test != ''"
            ).fetchall()
            taints += db.execute("SELECT test, kind, reason FROM taint_rows").fetchall()
    assert outcomes == [("unit/test_dummy.py::test_a", "passed")], outcomes
    assert sorted(taints) == [
        ("", "attribution", "no_context_channel"),
        ("", "incomplete", "no_context_channel"),
    ], taints


def test_python_only_flush_coverage_failure_leaves_atexit_retry_armed(cbts_env):
    """When Python-only `flush_coverage()` fails to save, `_final_save()` retries on exit."""
    import sqlite3

    env, workdir = cbts_env
    (workdir / "product" / "dummy.py").write_text("def add(a, b):\n    return a + b\n")
    env["CBTS_NATIVE_COLLECTION_FLAG"] = "0"
    probe = textwrap.dedent("""
        import sitecustomize
        from cbts.coverage.collection import hooks
        import dummy

        hooks.active.switch_test_context("unit/test_dummy.py::test_a")
        dummy.add(1, 2)
        hooks.active.record_test_outcome("unit/test_dummy.py::test_a", "passed")

        real_save = sitecustomize._tracker.save
        calls = 0

        def flaky_save(*args, **kwargs):
            global calls
            calls += 1
            if calls == 1:
                raise OSError("transient disk error during flush_coverage")
            return real_save(*args, **kwargs)

        sitecustomize._tracker.save = flaky_save
        assert hooks.active.flush_coverage() is None
    """)
    env["PYTHONPATH"] = os.pathsep.join([str(workdir / "product"), env["PYTHONPATH"]])
    res = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    leaves = list(workdir.glob(".cbtscov.*.sqlite"))
    assert len(leaves) == 1, leaves
    with sqlite3.connect(f"file://{leaves[0]}?mode=ro", uri=True) as db:
        outcomes = db.execute(
            "SELECT test, outcome FROM test_case_meta WHERE test != ''"
        ).fetchall()
    assert outcomes == [("unit/test_dummy.py::test_a", "passed")], outcomes


def test_reentrant_sigterm_during_trtllm_serve_final_save_does_not_deadlock(cbts_env):
    """A second SIGTERM arriving while `trtllm-serve` holds `_final_save_lock` must not self-deadlock."""
    import signal

    env, workdir = cbts_env
    env["CBTS_STAGE"] = "GB200-Disagg-PerfSanity-FUNCTIONAL-ONLY-1"
    probe = textwrap.dedent("""
        import os, signal, sys
        sys.path[:0] = [p for p in os.environ["PYTHONPATH"].split(os.pathsep) if p]
        sys.orig_argv = [sys.executable, "/usr/local/bin/trtllm-serve"]
        sys.argv = ["/usr/local/bin/trtllm-serve"]
        import sitecustomize

        orig_set = sitecustomize._stop_event.set
        sent_second = False

        def set_with_second_sigterm():
            global sent_second
            if not sent_second:
                sent_second = True
                signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
                os.kill(os.getpid(), signal.SIGTERM)
            return orig_set()

        sitecustomize._stop_event.set = set_with_second_sigterm
        os.kill(os.getpid(), signal.SIGTERM)
    """)
    res = subprocess.run(
        [sys.executable, "-S", "-c", probe],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=3,
    )
    assert res.returncode == -signal.SIGTERM, (res.returncode, res.stdout, res.stderr)
