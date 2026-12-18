# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The executor-thread pin's process tree: under trtllm-llmapi-launch the launcher's (so the endpoint's server, a
sibling of the executor process, is covered), else the executor process's own (srun / MPI-world launches)."""

import pytest

from tensorrt_llm._torch.pyexecutor import executor_affinity as ea

pytestmark = pytest.mark.cpu_only


def _proc(tmp_path, procs):
    """A fake /proc: procs = {pid: (ppid, comm, {tid: [child pids]})}."""
    for pid, (ppid, comm, tasks) in procs.items():
        d = tmp_path / str(pid)
        d.mkdir(parents=True)
        (d / "stat").write_text(f"{pid} ({comm}) S {ppid} {pid} {pid} 0 -1\n")
        for tid, children in tasks.items():
            t = d / "task" / str(tid)
            t.mkdir(parents=True)
            (t / "children").write_text(" ".join(map(str, children)) + ("\n" if children else ""))
    return str(tmp_path)


# trtllm-llmapi-launch (100) -> subshell (200) -> trtllm-serve (210, threads 210/211, postprocess child 220);
# 100 -> mgmn_leader_node (300, the executor process: threads 300/301)
LAUNCH = {
    1: (0, "init", {1: [100]}),
    100: (1, "bash", {100: [200, 300]}),
    200: (100, "bash", {200: [210]}),
    210: (200, "trtllm-serve) x (y", {210: [220], 211: []}),
    220: (210, "python3", {220: []}),
    300: (100, "python3", {300: [], 301: []}),
}


def test_llmapi_launch_walks_from_the_launcher_and_covers_the_server(tmp_path):
    proc = _proc(tmp_path, LAUNCH)
    root = ea.remask_root(300, env={ea.LAUNCH_PID_ENV: "100"}, proc=proc)
    assert root == 100
    tids = {tid for _, tid in ea.tree_tids(root, proc=proc)}
    assert {
        210,
        211,
        220,
        300,
        301,
    } <= tids  # the server's threads and its child, and the executor process


def test_srun_or_mpi_world_keeps_the_executor_process_tree(tmp_path):
    # no launcher marker: an MPI rank under srun (its parent is slurmstepd, other ranks are its siblings)
    procs = {
        1: (0, "init", {1: [50]}),
        50: (1, "slurmstepd", {50: [300, 400]}),
        300: (50, "python3", {300: [310], 301: []}),
        310: (300, "trtllm-serve", {310: []}),
        400: (50, "python3", {400: []}),
    }
    proc = _proc(tmp_path, procs)
    assert ea.remask_root(300, env={}, proc=proc) == 300
    assert {tid for _, tid in ea.tree_tids(300, proc=proc)} == {
        300,
        301,
        310,
    }  # never the sibling rank 400


def test_a_marker_that_is_not_an_ancestor_or_a_missing_parent_keeps_the_process(tmp_path):
    proc = _proc(tmp_path, LAUNCH)
    assert (
        ea.remask_root(300, env={ea.LAUNCH_PID_ENV: "200"}, proc=proc) == 300
    )  # a sibling, not an ancestor
    assert ea.remask_root(300, env={ea.LAUNCH_PID_ENV: "x"}, proc=proc) == 300
    orphan = _proc(
        tmp_path / "o", {300: (999, "python3", {300: []})}
    )  # parent 999 has no /proc entry
    assert ea.remask_root(300, env={ea.LAUNCH_PID_ENV: "100"}, proc=orphan) == 300


def test_ppid_reads_a_comm_with_spaces_and_parentheses(tmp_path):
    proc = _proc(tmp_path, LAUNCH)
    assert ea._ppid(210, proc) == 200
    assert ea._ppid(12345, proc) is None
