# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The processes that size their host arenas together: the GPU worker processes of one node.

A DEP or TP server's processes reach each other through the engine's TP group (``dist.tp_allgather``), and the arena
sizing in ``connector._create_backend`` takes turns over it: per NUMA node one process after another, each from what
is free at its turn. Single-GPU servers that share a node (a DWDP context node: one TP1 server per GPU) have no TP
group; without one, every process would size its arena from the same free memory at the same time. ``FileGroup`` gives
them the same allgather over files in a directory every process of the node can see (/dev/shm by default), with the
physical GPU index as the member index.

``group_for(dist, gpu, role)`` picks: the TP group when the server has more than one rank; else a node group of
``TRTLLM_ATRIUM_NODE_PROCS`` members when that is set above 1; else this process alone.

Where the node's single-GPU servers are one Slurm step (one MPI world), the group's directory is the step's. Where each
is a step of its own (a launcher's one-GPU DWDP workers: one 1-task srun each), it is the job's, and since that outlives
one launch, each launch gathers in an epoch of it (``join_epoch``) so a late or restarted process never meets an
earlier launch's members or files. A member holds an exclusive ``flock`` on its claim file while it lives, which tells
a live member from a dead one across PID namespaces (the steps' containers need not share one) and without trusting
a pid that may have been reused; where the directory's filesystem has no flock, the claim's pid decides.
"""
import fcntl
import json
import os
import tempfile
import time
from typing import List, Optional


class TpGroup:
    """The engine's TP group (every rank of the server, on every node it spans)."""

    kind = "tp"

    def __init__(self, dist):
        self.dist = dist
        self.member = int(dist.rank)

    def allgather(self, obj) -> list:
        return [x for x in self.dist.tp_allgather(obj)]

    def close(self) -> None:
        pass


class SoloGroup:
    """This process alone."""

    kind = "solo"

    def __init__(self, member: int = 0):
        self.member = int(member)

    def allgather(self, obj) -> list:
        return [obj]

    def close(self) -> None:
        pass


class FileGroup:
    """An allgather among ``size`` processes of one node over files in ``path``.

    Round k: member m writes ``r<k>.m<m>`` (JSON, renamed into place whole), waits until the round has ``size`` files,
    reads them in member order. A member's file of round k - 1 is removed once round k is complete (every member has
    then read round k - 1). ``timeout_s`` bounds each round: a member that never arrives is an error, not a hang. A
    second process claiming a member index already taken (``m<m>.pid``, created exclusively) fails at once. The claim
    is written and flocked before it is linked into place, so it is never seen unlocked while its member lives."""

    kind = "node"

    def __init__(self, path: str, size: int, member: int, timeout_s: float = 900.0, poll_s: float = 0.01):
        if size < 1 or not 0 <= member:
            raise ValueError(f"node group: size {size}, member {member}")
        self.path, self.size, self.member = path, int(size), int(member)
        self.timeout_s, self.poll_s = float(timeout_s), float(poll_s)
        self.round = 0
        os.makedirs(path, exist_ok=True)
        self._claim = os.path.join(path, f"m{self.member}.pid")
        fd, tmp = tempfile.mkstemp(prefix=f".m{self.member}.", dir=path)
        try:
            os.fchmod(fd, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                pass  # no flock on this filesystem: _claim_alive falls back to the pid
            os.write(fd, f"{os.getpid()}\n".encode())
            try:
                os.link(tmp, self._claim)
            except FileExistsError:
                os.close(fd)
                raise RuntimeError(f"node group {path}: member {self.member} is taken already "
                                   f"({open(self._claim).read().strip() or '?'}); two processes on one GPU?") from None
        finally:
            os.unlink(tmp)
        self._claim_fd = fd  # held (and with it the lock) until close() or the process ends

    def _file(self, k: int, m: int) -> str:
        return os.path.join(self.path, f"r{k}.m{m}")

    def allgather(self, obj) -> List:
        k = self.round
        self.round += 1
        tmp = self._file(k, self.member) + f".tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(obj, f)
        os.replace(tmp, self._file(k, self.member))
        t0 = time.monotonic()
        prefix = f"r{k}.m"
        while True:
            have = sorted(int(n[len(prefix):]) for n in os.listdir(self.path)
                          if n.startswith(prefix) and n[len(prefix):].isdigit())
            if len(have) >= self.size:
                break
            if time.monotonic() - t0 > self.timeout_s:
                raise TimeoutError(f"node group {self.path}: round {k} has {len(have)} of {self.size} members "
                                   f"({have}) after {self.timeout_s:.0f} s")
            time.sleep(self.poll_s)
        out = []
        for m in have[:self.size]:
            with open(self._file(k, m)) as f:
                out.append(json.load(f))
        if k > 0:
            try:
                os.unlink(self._file(k - 1, self.member))
            except FileNotFoundError:
                pass
        return out

    def close(self) -> None:
        """Release the member index (the last round's file stays: another member may not have read it yet)."""
        try:
            os.unlink(self._claim)
        except FileNotFoundError:
            pass
        if self._claim_fd is not None:
            os.close(self._claim_fd)
            self._claim_fd = None


def _single_task_step() -> bool:
    """Whether this process's Slurm step has one task (one-GPU workers launched one step each), or there is no step."""
    if os.environ.get("SLURM_STEP_ID") is None:
        return True
    return os.environ.get("SLURM_STEP_NUM_TASKS", os.environ.get("SLURM_NTASKS", "")).strip() == "1"


def node_group_dir(role: str) -> Optional[str]:
    """The node group's directory: ``TRTLLM_ATRIUM_NODE_GROUP_DIR``, else one per Slurm job step and role under
    /dev/shm (every process of the step on this node sees it; another job's never), else None. When the step has a
    single task (each of the node's servers is a step of its own), the job's directory for the role instead, which
    ``group_for`` divides into epochs."""
    d = os.environ.get("TRTLLM_ATRIUM_NODE_GROUP_DIR", "").strip()
    if d:
        return d
    job, step = os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURM_STEP_ID")
    if job is None:
        return None
    if _single_task_step():
        return f"/dev/shm/atrium-node-{job}-{role}"  # nosec B108
    return f"/dev/shm/atrium-node-{job}-{step}-{role}"  # nosec B108


def _claim_alive(path: str) -> bool:
    """Whether the member that holds this claim still runs: its flock is held (a dead member's was released by the
    kernel). A claim gone since the listing counts as alive. Where flock is not supported, ``_pid_alive``."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return _pid_alive(path)
    finally:
        os.close(fd)  # (releases the lock this probe may have taken)
    return False


def _pid_alive(path: str) -> bool:
    """Whether the pid in this claim names a process (valid only where every member shares one PID namespace). A
    claim without a pid yet counts as alive."""
    try:
        pid = int(open(path).read().split()[0])
    except (OSError, ValueError, IndexError):
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


FORMED = "formed"


def join_epoch(base: str) -> str:
    """The epoch directory of ``base`` this process gathers in: the newest epoch e<N> while it is still forming (not
    marked formed, every member claim in it held by a live process), else a new e<N+1>. An epoch is marked formed once
    its first round is complete (every member present), so a process that comes later (restarted, or late) opens a new
    epoch instead of reading an earlier launch's rounds; an epoch with a dead member's claim (a launch that failed while
    forming) is left too. A second live process for a member index of the forming epoch still fails at its claim
    (``FileGroup``)."""
    os.makedirs(base, exist_ok=True)
    while True:
        eps = sorted(int(n[1:]) for n in os.listdir(base) if n[:1] == "e" and n[1:].isdigit())
        if eps:
            d = os.path.join(base, f"e{eps[-1]}")
            names = os.listdir(d)
            claims = [n for n in names if n[:1] == "m" and n.endswith(".pid")]
            if FORMED not in names and all(_claim_alive(os.path.join(d, c)) for c in claims):
                return d
        d = os.path.join(base, f"e{eps[-1] + 1 if eps else 0}")
        try:
            os.mkdir(d)
            return d
        except FileExistsError:
            continue  # another process opened it at the same moment: look again


class EpochFileGroup(FileGroup):
    """A ``FileGroup`` in one epoch of a job-scoped directory (``join_epoch``): marks the epoch formed once its first
    round is complete."""

    def allgather(self, obj) -> List:
        out = super().allgather(obj)
        if self.round == 1:
            open(os.path.join(self.path, FORMED), "a").close()
        return out


def group_for(dist, gpu: int, role: str):
    """The group this process sizes its host arena with (see the module docstring)."""
    if dist is not None and int(getattr(dist, "tp_size", 1) or 1) > 1:
        return TpGroup(dist)
    size = int(os.environ.get("TRTLLM_ATRIUM_NODE_PROCS", "0") or 0)
    if size > 1:
        path = node_group_dir(role)
        if path is None:
            raise RuntimeError("TRTLLM_ATRIUM_NODE_PROCS is set but there is no node group directory: set "
                               "TRTLLM_ATRIUM_NODE_GROUP_DIR (or run under Slurm)")
        timeout = float(os.environ.get("TRTLLM_ATRIUM_NODE_GROUP_TIMEOUT_S", "900") or 900)
        if not os.environ.get("TRTLLM_ATRIUM_NODE_GROUP_DIR", "").strip() and _single_task_step():
            return EpochFileGroup(join_epoch(path), size, gpu, timeout_s=timeout)
        return FileGroup(path, size, gpu, timeout_s=timeout)
    return SoloGroup(gpu)
