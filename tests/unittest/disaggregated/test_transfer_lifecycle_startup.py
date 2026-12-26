# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for GPU qualification clock margins and independent wait limits."""

import argparse
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import test_transfer_lifecycle_gpu as qualification
import test_transfer_lifecycle_tp1_gpu as tp1

pytestmark = pytest.mark.cpu_only

_EXPECTED_ENDPOINT_CLOCKS = {
    "baseline": (120.0, 120.0),
    "cancel_before_publication": (120.0, 120.0),
    "cancel_late_aux": (120.0, 120.0),
    "cancel_late_kv": (120.0, 120.0),
    "cancel_peer_first": (120.0, 120.0),
    "timeout_late_aux": (60.0, 60.0),
    "source_fatal": (60.0, 360.0),
    "destination_fatal": (360.0, 60.0),
}


def test_every_gpu_case_has_an_explicit_clock_expectation() -> None:
    """Require an expected CTX/GEN clock pair for every GPU scenario."""
    assert set(_EXPECTED_ENDPOINT_CLOCKS) == set(qualification._CASES)
    assert set(qualification._CONTEXT_FIRST_CASES) <= set(_EXPECTED_ENDPOINT_CLOCKS)


@pytest.mark.parametrize("case", _EXPECTED_ENDPOINT_CLOCKS)
def test_only_expiry_cases_use_short_clocks(case: str) -> None:
    """Short real clocks preserve cancellation margins and fatal-peer isolation.

    Args:
        case: Distinct lifecycle path selected by the GPU supervisor.
    """
    ctx_timeout, gen_timeout = _EXPECTED_ENDPOINT_CLOCKS[case]
    assert qualification._case_timeout_s(case) == min(ctx_timeout, gen_timeout)
    assert qualification._endpoint_timeout_s(case, "ctx") == ctx_timeout
    assert qualification._endpoint_timeout_s(case, "gen") == gen_timeout
    if ctx_timeout != gen_timeout:
        # Allow time for target launcher exit, the survivor marker, and target rank exit.
        assert max(ctx_timeout, gen_timeout) - min(ctx_timeout, gen_timeout) > 15.0 + 30.0 + 15.0


def test_phase_baseline_startup_and_pytest_timeout_values(request: pytest.FixtureRequest) -> None:
    """Pin the harness clocks and the outer timeout on each GPU entry point.

    Args:
        request: Active pytest session used to read the functions' own markers.
    """
    assert qualification._PHASE_TIMEOUT_S == 30.0
    assert qualification._TIMEOUT_S == 120.0
    assert qualification._WORKER_TIMEOUT_S == 600.0
    module = request.node.getparent(pytest.Module)
    assert module is not None
    for test in (
        qualification.test_transfer_lifecycle_gpu,
        qualification.test_context_first_bf16_lifecycle_gpu,
        tp1.test_cancel_late_kv_tp1,
    ):
        item = pytest.Function.from_parent(module, name=test.__name__, callobj=test)
        timeouts = [mark.args for mark in item.own_markers if mark.name == "timeout"]
        assert timeouts == [(1080.0,)], test.__name__


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Advance the fixture's monotonic clock without real sleeps."""
    now = [100.0]

    def advance(delay: float) -> None:
        now[0] += delay

    monkeypatch.setattr(qualification.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(qualification.time, "sleep", advance)
    return now


@pytest.mark.parametrize("case", ["cancel_late_kv", "source_fatal", "timeout_late_aux"])
@pytest.mark.parametrize("offset", [-0.001, 0.0, 0.001], ids=["below", "at", "above"])
def test_transition_requires_strict_preparation_margin(
    clock: list[float], case: str, offset: float
) -> None:
    """Reject preparation that consumes either case's strict pre-expiry reserve.

    Args:
        clock: Controlled supervisor monotonic clock.
        case: Lifecycle path selecting the real transfer clock.
        offset: Seconds above or below the strict preparation boundary.
    """
    timeouts = [qualification._endpoint_timeout_s(case, role) for role in ("ctx", "gen")]
    exposed_at = clock[0] - min(timeouts) / 2 + offset
    clocks = [
        {"request_deadline": exposed_at + timeout, "timeout": timeout} for timeout in timeouts
    ]
    if offset > 0:
        qualification._assert_transition_budget(case, clocks)
    else:
        with pytest.raises(AssertionError):
            qualification._assert_transition_budget(case, clocks)


@pytest.mark.parametrize(("timeout", "skew_limit"), [(60.0, 30.0), (120.0, 60.0)])
@pytest.mark.parametrize("offset", [-0.001, 0.0, 0.001], ids=["below", "at", "above"])
def test_both_request_timeouts_precede_earliest_fatal(
    clock: list[float],
    monkeypatch: pytest.MonkeyPatch,
    timeout: float,
    skew_limit: float,
    offset: float,
) -> None:
    """Keep timeout ordering strict for 60-second and 120-second clocks.

    Args:
        clock: Controlled supervisor monotonic clock.
        monkeypatch: Scope the fixture's expiry-clock calibration.
        timeout: Real request/grace duration in seconds.
        skew_limit: Exclusive upper bound on the difference between endpoint deadlines.
        offset: Seconds above or below the strict skew boundary.
    """
    monkeypatch.setattr(qualification, "_EXPIRY_TIMEOUT_S", timeout)
    clocks = [
        {"request_deadline": clock[0] + timeout, "timeout": timeout},
        {"request_deadline": clock[0] + timeout + skew_limit + offset, "timeout": timeout},
    ]
    if offset < 0:
        qualification._assert_transition_budget("timeout_late_aux", clocks)
    else:
        with pytest.raises(AssertionError):
            qualification._assert_transition_budget("timeout_late_aux", clocks)


def test_startup_gates_share_absolute_deadline(clock: list[float]) -> None:
    """Slow startup succeeds, but successive gates cannot renew its budget."""
    deadline = clock[0] + 120.0
    for ready_at in (145.0, 190.0):
        qualification._wait(
            lambda ready_at=ready_at: clock[0] >= ready_at, "startup gate", deadline=deadline
        )
        assert clock[0] == pytest.approx(ready_at, abs=0.01)

    with pytest.raises(AssertionError, match="Timed out: missing startup gate"):
        qualification._wait(lambda: False, "missing startup gate", deadline=deadline)
    assert clock[0] == pytest.approx(deadline, abs=0.01)


def test_post_start_wait_keeps_relative_timeout(clock: list[float]) -> None:
    """Ordinary phase waits retain their independent 30-second budget."""
    clock[0] = 250.0
    with pytest.raises(AssertionError, match="Timed out: transfer phase"):
        qualification._wait(lambda: False, "transfer phase")
    assert clock[0] == pytest.approx(280.0, abs=0.01)


@pytest.mark.parametrize("ready_at", [109.999, 110.0, 110.001], ids=["before", "at", "after"])
def test_readiness_must_be_observed_before_deadline(clock: list[float], ready_at: float) -> None:
    """A predicate that crosses the deadline cannot turn expiry into success."""
    deadline = 110.0

    def ready() -> bool:
        clock[0] = ready_at
        return True

    if ready_at < deadline:
        qualification._wait(ready, "startup readiness", deadline=deadline)
    else:
        with pytest.raises(AssertionError, match="Timed out: startup readiness"):
            qualification._wait(ready, "startup readiness", deadline=deadline)


def test_readiness_after_poll_sleep_cannot_bypass_deadline(clock: list[float]) -> None:
    """The next poll must reject readiness if sleeping consumed the budget."""
    deadline = clock[0] + 0.005
    with pytest.raises(AssertionError, match="Timed out: late startup readiness"):
        qualification._wait(
            lambda: clock[0] > deadline, "late startup readiness", deadline=deadline
        )


@pytest.fixture
def mpi_gpu_count(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> int:
    """Expose the supervisor's native platform prerequisites without launching ranks."""
    count = getattr(request, "param", 4)
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: count))
    )
    monkeypatch.setattr(qualification.sys, "platform", "linux")
    monkeypatch.setattr(qualification.shutil, "which", lambda name: "/test/mpirun")
    return count


@pytest.mark.usefixtures("mpi_gpu_count")
def test_tp1_rejects_four_visible_gpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A two-rank run on a four-device host cannot qualify the two-GPU measurement."""
    launcher = Mock(side_effect=AssertionError("unexpected MPI launch"))
    monkeypatch.setattr(qualification.subprocess, "Popen", launcher)
    with pytest.raises(AssertionError, match="exactly two visible GPUs"):
        qualification._run_transfer_lifecycle_gpu(
            "cancel_late_kv", tmp_path, context_first=False, endpoint_size=1
        )
    launcher.assert_not_called()


@pytest.mark.usefixtures("clock")
def test_context_first_waits_for_cancellation_on_exactly_the_active_gen_ranks(
    tmp_path: Path,
) -> None:
    """Rank 0 is sufficient for TP1, but TP2 must also observe rank 1."""
    args = argparse.Namespace(directory=tmp_path, context_first=True, endpoint_size=1)
    for rank in (0, 1):
        (tmp_path / str(rank)).mkdir()
    (tmp_path / "0" / "gen.cancelled.json").touch()
    qualification._wait_for_gen_cancellation(args)

    args.endpoint_size = 2
    with pytest.raises(AssertionError, match="every active GEN rank"):
        qualification._wait_for_gen_cancellation(args)
    (tmp_path / "1" / "gen.cancelled.json").touch()
    qualification._wait_for_gen_cancellation(args)


@pytest.mark.usefixtures("mpi_gpu_count")
@pytest.mark.parametrize("survivor_exits", [False, True], ids=["alive", "exits_during_observation"])
def test_survivor_must_remain_alive_until_target_exit_is_observed(
    clock: list[float],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    survivor_exits: bool,
) -> None:
    """Exercise the real supervisor across a mocked passive process-exit wait.

    Args:
        clock: Controlled supervisor monotonic clock and polling sleeps.
        tmp_path: Native-process evidence and supervisor gate directory.
        monkeypatch: Replace inaccessible runtime and process boundaries.
        survivor_exits: Whether the independent peer dies during target observation.
    """
    jobs = {role: Mock(returncode=None) for role in ("ctx", "gen")}
    for role, job in jobs.items():
        job.poll.side_effect = lambda job=job: job.returncode
        for rank in range(2):
            qualification._record(tmp_path, f"{role}.{rank}.ready")
        qualification._record(tmp_path, f"{role}.1.blocked")
        for phase in ("allocated", "retained", "in_doubt"):
            qualification._record(tmp_path, f"{role}.{phase}")
        timeout = qualification._endpoint_timeout_s("source_fatal", role)
        qualification._record(
            tmp_path, f"{role}.prepared", request_deadline=clock[0] + timeout, timeout=timeout
        )
    qualification._record(tmp_path, "ctx.fatal")
    qualification._record(tmp_path, "gen.survived", resources_retained=True)

    def launch(command: list[str], **kwargs: object) -> Mock:
        """Return the endpoint launcher selected by the real supervisor.

        Args:
            command: Actual MPI launcher command.
            **kwargs: Native subprocess options, unused by this process double.

        Returns:
            Endpoint process whose liveness remains observable.
        """
        return jobs[command[command.index("--role") + 1]]

    def target_exited(timeout: float) -> int:
        """Complete the target launcher wait without advancing the native ranks.

        Args:
            timeout: Supervisor's protective launcher wait limit.

        Returns:
            Nonzero fatal exit code.
        """
        assert timeout == 15
        jobs["ctx"].returncode = 1
        return 1

    cleanup = Mock()

    def observe_target_exit(directory: Path, role: str) -> None:
        """Let the independent peer exit while both target ranks are observed.

        Args:
            directory: Supervisor evidence directory.
            role: Fatal target, not the independent surviving endpoint.
        """
        assert directory == tmp_path and role == "ctx"
        cleanup.assert_not_called()
        assert jobs["gen"].returncode is None
        clock[0] += 15.0
        if survivor_exits:
            (directory / "gen.log").write_text("discarded prefix\n" + "x" * 9000 + "\ngen exited\n")
            jobs["gen"].returncode = 1

    observer = Mock(side_effect=observe_target_exit)
    jobs["ctx"].wait.side_effect = target_exited
    monkeypatch.setattr(qualification.subprocess, "Popen", launch)
    monkeypatch.setattr(qualification, "_wait_for_rank_exit", observer)
    monkeypatch.setattr(qualification, "_stop_owned_jobs", cleanup)
    try:
        if survivor_exits:
            with pytest.raises(
                AssertionError,
                match="independent peer exited before target exit observation completed",
            ) as failure:
                qualification._run_transfer_lifecycle_gpu("source_fatal", tmp_path, False)
            assert "gen exited" in str(failure.value)
            assert "discarded prefix" not in str(failure.value)
        else:
            qualification._run_transfer_lifecycle_gpu("source_fatal", tmp_path, False)
    finally:
        observer.assert_called_once_with(tmp_path, "ctx")
        cleanup.assert_called_once_with(jobs, tmp_path)


@pytest.mark.parametrize(
    ("mpi_gpu_count", "context_first"),
    [(2, False), (2, True), (4, False), (4, True)],
    ids=["fp4-tp1", "bf16-tp1", "fp4-tp2", "bf16-tp2"],
    indirect=["mpi_gpu_count"],
)
def test_supervisor_gates_each_expected_rank_with_one_startup_deadline(
    clock: list[float],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    mpi_gpu_count: int,
    context_first: bool,
) -> None:
    """Both worlds must launch disjoint ranks and report evidence before one deadline."""
    ranks = mpi_gpu_count // 2
    expected_deadline = clock[0] + qualification._WORKER_TIMEOUT_S
    monkeypatch.setenv("UCX_NET_DEVICES", "mlx5_0:1")

    def launch(command: list[str], **kwargs: object) -> Mock:
        assert float(command[command.index("--startup-deadline") + 1]) == expected_deadline
        role = command[command.index("--role") + 1]
        worker_env = kwargs["env"]
        assert isinstance(worker_env, Mapping)
        assert worker_env["UCX_NET_DEVICES"] == "lo"
        assert (
            command[command.index("-n") + 1]
            == command[command.index("--endpoint-size") + 1]
            == str(ranks)
        )
        assert command[command.index("--gpu-offset") + 1] == str({"ctx": 0, "gen": ranks}[role])
        assert ("--context-first" in command) == context_first
        (tmp_path / f"{role}.log").write_text(
            "discarded prefix\n" + "x" * 9000 + f"\n{role} startup stalled\n"
        )
        clock[0] += 7.0
        job = Mock()
        job.poll.return_value = None
        return job

    launcher = Mock(side_effect=launch)
    cleanup = Mock()
    monkeypatch.setattr(qualification.subprocess, "Popen", launcher)
    monkeypatch.setattr(qualification, "_stop_owned_jobs", cleanup)
    waits: list[str] = []

    class StartupObserved(RuntimeError):
        """Stop the supervisor before any transfer or native runtime activity."""

    def observe_wait(
        predicate: Callable[[], bool],
        description: str,
        timeout: float = 30.0,
        *,
        deadline: float | None = None,
    ) -> None:
        assert deadline == expected_deadline
        waits.append(description)
        if len(waits) == 1:
            markers = [
                tmp_path / f"{role}.{rank}.ready.json"
                for role in ("ctx", "gen")
                for rank in range(ranks)
            ]
        elif context_first:
            markers = [
                tmp_path / str(rank) / f"{role}.allocated.json"
                for role in ("ctx", "gen")
                for rank in range(ranks)
            ]
        else:
            markers = [tmp_path / f"{role}.allocated.json" for role in ("ctx", "gen")]
            if ranks == 2:
                markers.extend(tmp_path / f"{role}.1.blocked.json" for role in ("ctx", "gen"))
        for marker in markers:
            marker.touch()
        assert predicate()
        for marker in markers:
            marker.unlink()
            assert not predicate(), f"startup gate ignored missing {marker.name}"
            marker.touch()
        if len(waits) == 2:
            raise StartupObserved
        clock[0] += 40.0

    monkeypatch.setattr(qualification, "_wait", observe_wait)
    with pytest.raises(StartupObserved):
        qualification._run_transfer_lifecycle_gpu(
            "cancel_late_kv", tmp_path, context_first, endpoint_size=ranks
        )

    assert launcher.call_count == 2
    assert len(waits) == 2
    cleanup.assert_called_once()
    diagnostics = capfd.readouterr().out
    assert "ctx.0.spawned" in diagnostics and f"gen.{ranks - 1}.spawned" in diagnostics
    assert "ctx startup stalled" in diagnostics and "gen startup stalled" in diagnostics
    assert "discarded prefix" not in diagnostics
