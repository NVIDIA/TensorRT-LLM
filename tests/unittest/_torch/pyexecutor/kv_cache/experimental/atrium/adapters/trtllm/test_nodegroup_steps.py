# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Node groups of single-GPU servers that are one Slurm step (per-step directory, unchanged) or a step each
(srt-slurm's one-GPU DWDP workers: the job's directory, one epoch per launch)."""

import errno
import fcntl
import os
import threading

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import nodegroup as NG

pytestmark = pytest.mark.cpu_only

SLURM = ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_STEP_NUM_TASKS", "SLURM_NTASKS", "TRTLLM_ATRIUM_NODE_GROUP_DIR")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in SLURM:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("TRTLLM_ATRIUM_NODE_PROCS", "4")


def test_one_step_with_every_rank_keeps_the_step_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    monkeypatch.setenv("SLURM_STEP_ID", "3")
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "16")
    assert NG.node_group_dir("ctx") == "/dev/shm/atrium-node-7-3-ctx"
    monkeypatch.setattr(NG, "node_group_dir", lambda role: str(tmp_path / "step"))
    g = NG.group_for(None, 1, "ctx")
    assert type(g) is NG.FileGroup and g.path == str(tmp_path / "step")
    g.close()


def test_a_step_per_server_uses_the_job_directory(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    assert NG.node_group_dir("ctx") == "/dev/shm/atrium-node-7-ctx"  # no step
    monkeypatch.setenv("SLURM_STEP_ID", "12")
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "1")
    assert NG.node_group_dir("ctx") == "/dev/shm/atrium-node-7-ctx"
    monkeypatch.delenv("SLURM_STEP_NUM_TASKS")
    monkeypatch.setenv("SLURM_NTASKS", "1")
    assert NG.node_group_dir("gen") == "/dev/shm/atrium-node-7-gen"
    monkeypatch.delenv("SLURM_JOB_ID")
    assert NG.node_group_dir("ctx") is None


def _launch(base, members, out, monkeypatch):
    monkeypatch.setattr(NG, "node_group_dir", lambda role: str(base))
    errors = {}

    def one(m):
        try:
            g = NG.group_for(None, m, "ctx")
            out[m] = (type(g).__name__, g.path, g.allgather(("gpu", m)), g.allgather(m))
            g.close()
        except BaseException as e:  # noqa: BLE001 - re-raised below
            errors[m] = e

    ts = [threading.Thread(target=one, args=(m,)) for m in members]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert not any(t.is_alive() for t in ts), "a member hung"
    for m in sorted(errors):
        raise errors[m]


def _held_claim(path, pid=None):
    """A claim file locked as a live member holds it; returns the fd that holds the lock."""
    fd = os.open(path, os.O_CREAT | os.O_WRONLY, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    os.write(fd, f"{os.getpid() if pid is None else pid}\n".encode())
    return fd


def _dead_pid():
    return int(open("/proc/sys/kernel/pid_max").read()) + 1  # never a process


def test_each_launch_gathers_in_its_own_epoch(monkeypatch, tmp_path):
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    monkeypatch.setenv("SLURM_STEP_ID", "12")
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "1")
    monkeypatch.setenv("TRTLLM_ATRIUM_NODE_GROUP_TIMEOUT_S", "20")
    base = tmp_path / "job"
    out = {}
    _launch(base, (3, 1, 0, 2), out, monkeypatch)
    for m in range(4):
        kind, path, first, second = out[m]
        assert kind == "EpochFileGroup" and path == str(base / "e0")
        assert first == [["gpu", 0], ["gpu", 1], ["gpu", 2], ["gpu", 3]] and second == [0, 1, 2, 3]
    assert (base / "e0" / NG.FORMED).exists()
    # the whole node launched again in the same job: a fresh epoch, the same result
    out2 = {}
    _launch(base, (0, 1, 2, 3), out2, monkeypatch)
    assert {v[1] for v in out2.values()} == {str(base / "e1")} and out2[2][3] == [0, 1, 2, 3]


def test_a_restarted_server_never_reads_an_earlier_launch(monkeypatch, tmp_path):
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "1")
    monkeypatch.setenv("SLURM_STEP_ID", "12")
    monkeypatch.setenv("TRTLLM_ATRIUM_NODE_GROUP_TIMEOUT_S", "20")
    base = tmp_path / "job"
    _launch(base, (0, 1, 2, 3), {}, monkeypatch)
    # e0's last round files are still there; a restarted GPU 2 alone must not complete a round with them
    monkeypatch.setenv("TRTLLM_ATRIUM_NODE_GROUP_TIMEOUT_S", "0.5")
    g = NG.group_for(None, 2, "ctx")
    assert g.path == str(base / "e1")
    with pytest.raises(TimeoutError, match="1 of 4"):
        g.allgather(("gpu", 2))
    g.close()


def test_a_launch_that_died_while_forming_is_left(tmp_path):
    """A failed launch's member left its claim with nobody holding its lock: dead, whatever its pid names now (a
    reused pid, or a live process of another PID namespace)."""
    base = tmp_path / "job"
    (base / "e0").mkdir(parents=True)
    (base / "e0" / "m1.pid").write_text(f"{os.getpid()}\n")
    assert NG.join_epoch(str(base)) == str(base / "e1")


def test_late_members_of_the_forming_launch_join_it(tmp_path):
    """A live member's claim is held, even with a pid this process cannot see (another PID namespace)."""
    base = tmp_path / "job"
    (base / "e0").mkdir(parents=True)
    fd = _held_claim(base / "e0" / "m0.pid", pid=_dead_pid())
    try:
        assert NG.join_epoch(str(base)) == str(base / "e0")
        # a second live process for GPU 0 in that launch still fails at once
        with pytest.raises(RuntimeError, match="member 0"):
            NG.EpochFileGroup(NG.join_epoch(str(base)), 4, 0, timeout_s=1)
    finally:
        os.close(fd)
    assert NG.join_epoch(str(base)) == str(base / "e1")  # its member gone: the epoch is left


def test_a_member_holds_its_claim_until_close(tmp_path):
    g = NG.FileGroup(str(tmp_path), 4, 3, timeout_s=1)
    claim = str(tmp_path / "m3.pid")
    assert NG._claim_alive(claim) and open(claim).read() == f"{os.getpid()}\n"
    assert sorted(os.listdir(tmp_path)) == ["m3.pid"]  # no temporary file left
    g.close()
    assert not os.path.exists(claim)


def test_without_flock_the_pid_decides(tmp_path, monkeypatch):
    def no_flock(fd, op):
        raise OSError(errno.ENOLCK, "no locks")

    monkeypatch.setattr(NG.fcntl, "flock", no_flock)
    g = NG.FileGroup(str(tmp_path / "a"), 4, 0, timeout_s=1)
    assert NG._claim_alive(str(tmp_path / "a" / "m0.pid"))
    g.close()
    (tmp_path / "m1.pid").write_text(f"{_dead_pid()}\n")
    assert not NG._claim_alive(str(tmp_path / "m1.pid"))
    (tmp_path / "m2.pid").write_text("")  # a claim without its pid yet
    assert NG._claim_alive(str(tmp_path / "m2.pid"))


def test_repeated_launches_never_split(monkeypatch, tmp_path):
    """Ten launches of four servers in one job: each launch is one epoch with all four members (no member lands in
    another epoch while its launch forms)."""
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "1")
    monkeypatch.setenv("SLURM_STEP_ID", "12")
    monkeypatch.setenv("TRTLLM_ATRIUM_NODE_GROUP_TIMEOUT_S", "20")
    base = tmp_path / "job"
    for k in range(10):
        out = {}
        _launch(base, (k % 4, (k + 1) % 4, (k + 2) % 4, (k + 3) % 4), out, monkeypatch)
        assert sorted(out) == [0, 1, 2, 3] and {v[1] for v in out.values()} == {str(base / f"e{k}")}
        assert all(v[3] == [0, 1, 2, 3] for v in out.values())
