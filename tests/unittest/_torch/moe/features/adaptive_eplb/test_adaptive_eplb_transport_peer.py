# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU byte check of the adaptive EPLB peer transport over MNNVL memory.

pytest runs it on four local GPUs; ``torchrun`` runs it across nodes as well
(``python -m torch.distributed.run --nnodes N --nproc-per-node G ... <this file>``), where every
rank also copies from the rank at its place on the next node.
"""

import math
import os
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.transport import (
    LayerBlockLayout,
    PeerSlotTransport,
    SlotPlane,
    dedicated_copy_stream,
)

LAYERS = 2
SLOTS = 4
"""Slots per layer and rank: the first half hold the rank's pattern, the second half receive."""
HIDDEN, INTERMEDIATE = 7168, 3072
"""The expert shape of the MegaMoE layout the blocks take."""


def megamoe_planes() -> list[SlotPlane]:
    """The slot planes of the MegaMoE NVFP4 expert layout, as its backend declares them."""
    from tensorrt_llm._torch.moe.kernels.megamoe_scheduler.sami.geometry import BundleLayout

    bundle = BundleLayout.create(hidden=HIDDEN, intermediate=INTERMEDIATE)
    planes = []
    for plane in bundle.planes:
        shape, stride, dtype_name, _, storage_alignment = plane.storage_metadata(SLOTS)
        kernel_alignment = plane.kernel_metadata(SLOTS)[-1]
        alignment = math.lcm(int(plane.alignment), storage_alignment, kernel_alignment)
        dtype = getattr(torch, dtype_name)
        planes.append(SlotPlane(plane.name, tuple(shape), tuple(stride), dtype, alignment))
    return planes


def pattern(rank, layer, plane, rows, row_bytes, device) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(1 + (rank * LAYERS + layer) * 16 + plane)
    return torch.randint(
        0, 256, (rows, row_bytes), dtype=torch.uint8, device=device, generator=generator
    )


def peers(rank: int, world: int, per_node: int) -> list[int]:
    """The ranks this rank copies from: the next one on its node, and the one at its place on the
    next node when there are several nodes."""
    node, local = divmod(rank, per_node)
    found = []
    if per_node > 1:
        found.append(node * per_node + (local + 1) % per_node)
    if world > per_node:
        found.append((rank + per_node) % world)
    return found


@dataclass
class Rig:
    """One rank's transport, filled with the source halves of its slots."""

    transport: PeerSlotTransport
    copy_stream: torch.cuda.Stream
    peers: list[int]


def rank_mapping(rank: int, world: int, per_node: int):
    """A rank's mapping: one EP group of the whole world. Built under ``TLLM_DISABLE_MPI=1``
    (:func:`main`), it is the device-mesh mapping, whose ``moe_ep_group_pg`` the transport's
    MNNVL memory takes its communicator from."""
    from tensorrt_llm.mapping import Mapping

    return Mapping(
        world_size=world, rank=rank, gpus_per_node=per_node, tp_size=world, moe_ep_size=world
    )


def make_rig(rank, world, per_node, device) -> Rig:
    """The transport over ``LAYERS`` blocks of the MegaMoE expert layout.

    The source half of this rank's slots is filled with its pattern.
    """
    mapping = rank_mapping(rank, world, per_node)
    layout = LayerBlockLayout(megamoe_planes(), SLOTS)
    found = peers(rank, world, per_node)
    if not found:
        raise RuntimeError("the check needs at least two GPUs per node or two nodes")
    transport = PeerSlotTransport(mapping)
    for layer in range(LAYERS):
        transport.add_layer(layer, layout)
    half = SLOTS // 2
    for layer in range(LAYERS):
        for plane, rows in enumerate(transport.local_planes(layer).values()):
            rows[:half].copy_(pattern(rank, layer, plane, half, rows.shape[1], device))
    torch.cuda.synchronize()
    dist.barrier()
    stream = dedicated_copy_stream(device)
    assert stream.cuda_stream != torch.cuda.current_stream(device).cuda_stream
    return Rig(transport, stream, found)


def copy_on_a_thread(rig: Rig, copies: list, events: tuple) -> None:
    """Issue the copies as the adaptive runtime's worker thread does: from a thread that never sets
    the CUDA device, waiting on the end event and reading the copy time there."""
    failures = []

    def job() -> None:
        try:
            rig.transport.copy(copies, rig.copy_stream, *events)
            events[1].synchronize()
            events[0].elapsed_time(events[1])
        except BaseException as exc:
            failures.append(exc)

    worker = threading.Thread(target=job)
    worker.start()
    worker.join()
    if failures:
        raise failures[0]


def verify(rig: Rig, device, on_thread: bool = False) -> int:
    """Copy into every destination slot from the peers in one batch, then compare the rows.

    With ``on_thread`` the destinations are cleared first and a worker thread issues the copies.
    Returns the number of rows that differ from their source's pattern.
    """
    half = SLOTS // 2
    copies = [
        (layer, half + j, rig.peers[(layer + j) % len(rig.peers)], j)
        for layer in range(LAYERS)
        for j in range(half)
    ]
    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    if on_thread:
        for layer in range(LAYERS):
            for rows in rig.transport.local_planes(layer).values():
                rows[half:].zero_()
        torch.cuda.synchronize()
        copy_on_a_thread(rig, copies, events)
    else:
        rig.transport.copy(copies, rig.copy_stream, *events)
    rig.copy_stream.synchronize()
    bad = 0
    for layer, dst, src_rank, src in copies:
        for plane, rows in enumerate(rig.transport.local_planes(layer).values()):
            expected = pattern(src_rank, layer, plane, half, rows.shape[1], device)
            bad += int(not torch.equal(rows[dst], expected[src]))
    return bad


def main() -> int:
    """One rank of the check under torchrun: prints its verdict; 0 when every copied byte matches."""
    os.environ["TLLM_DISABLE_MPI"] = "1"
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank, per_node = int(os.environ["LOCAL_RANK"]), int(os.environ["LOCAL_WORLD_SIZE"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="cuda:nccl,cpu:gloo", device_id=device)
    try:
        rig = make_rig(rank, world, per_node, device)
        bad = verify(rig, device)
        dist.barrier()
        bad += verify(rig, device, on_thread=True)
        torch.cuda.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()
    print(f"{'VERIFY OK' if bad == 0 else 'VERIFY FAIL'} rank {rank}: {bad} rows differ")
    return int(bad != 0)


# How long a stopped launch has to end, and to close its output, before it is killed.
STOP_GRACE_S = 10


def _descendants(pid: int) -> list[int]:
    """The processes ``pid`` started, and theirs, from ``/proc``: torchrun starts each rank in a
    session of its own (``start_new_session``), so no process group holds them all."""
    children: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as stat:
                parent = int(stat.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):  # gone, also while it is read
            continue
        children.setdefault(parent, []).append(int(entry))
    found, todo = [], [pid]
    while todo:
        for child in children.get(todo.pop(), []):
            found.append(child)
            todo.append(child)
    return found


def _stop(process: subprocess.Popen) -> None:
    """Stop a launch and every process it started: SIGTERM to the launcher's group (torchrun
    forwards it to its ranks), then, after ``STOP_GRACE_S``, SIGKILL to the group of each process
    found before it (the launcher's and every rank's session)."""
    found = _descendants(process.pid)
    own = os.getpgrp()
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=STOP_GRACE_S)
    except subprocess.TimeoutExpired:
        pass
    for pid in (process.pid, *found):
        try:
            group = os.getpgid(pid)
            if group != own:  # never this test's own group
                os.killpg(group, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _drain(process: subprocess.Popen) -> tuple[str, str]:
    """The output of a stopped launch, read for at most ``STOP_GRACE_S``: a process that still holds
    a pipe after its kill (one of another user, say) does not hold the test."""
    try:
        return process.communicate(timeout=STOP_GRACE_S)
    except subprocess.TimeoutExpired as expired:
        for pipe in (process.stdout, process.stderr):
            pipe.close()
        return str(expired.stdout or ""), str(expired.stderr or "")


def run_group(command: list, env: dict, timeout_s: float) -> subprocess.CompletedProcess:
    """Run ``command`` in a session of its own; a timeout stops it with every process it started
    (torchrun's ranks, in sessions of their own, which a kill of torchrun's group would leave
    holding the GPUs and the output pipes), and fails with its output."""
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        out, err = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _stop(process)
        out, err = _drain(process)
        raise AssertionError(f"did not end in {timeout_s} s: {out[-4000:]} {err[-4000:]}")
    finally:
        if process.poll() is None:  # an error of the wait itself: nothing is left running
            _stop(process)
            _drain(process)
    return subprocess.CompletedProcess(command, process.returncode, out, err)


def run_ranks() -> subprocess.CompletedProcess:
    """Four ranks of :func:`main` under torchrun. Without MPI and without the variables of the MPI
    job pytest may run in: import tensorrt_llm initializes MPI (mpi4py), and a child holding those
    variables joins that job as its parent and breaks the job's next spawn."""
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    command += ["--nproc-per-node", "4", __file__]
    env = {k: v for k, v in os.environ.items() if not k.startswith(_LAUNCHER_PREFIXES)}
    env["TLLM_DISABLE_MPI"] = "1"
    return run_group(command, env, 600)


_LAUNCHER_PREFIXES = ("PMIX_", "PMI_", "OMPI_", "SLURM_")


@pytest.mark.cpu_only
@pytest.mark.parametrize("own_session", [False, True], ids=["launcher_group", "own_session"])
def test_a_launch_that_overruns_is_killed_with_the_processes_it_started(tmp_path, own_session):
    """As torchrun starts its ranks (each in a session of its own, holding the output pipes): a
    launcher whose rank outlives the timeout is stopped with it, and the test ends in bounded
    time."""
    import time

    pid_file = tmp_path / "rank.pid"
    launcher = (
        "import subprocess, sys, time\n"
        "rank = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'],"
        f" start_new_session={own_session})\n"
        f"open({str(pid_file)!r}, 'w').write(str(rank.pid))\n"
        "rank.wait()\n"
    )
    started = time.monotonic()
    with pytest.raises(AssertionError, match="did not end in"):
        run_group([sys.executable, "-c", launcher], dict(os.environ), 10)
    assert time.monotonic() - started < 10 + 3 * STOP_GRACE_S
    rank = int(pid_file.read_text())
    for _ in range(100):  # killed, then reaped by init
        if not _alive(rank):
            break
        threading.Event().wait(0.1)
    else:
        os.kill(rank, signal.SIGKILL)
        pytest.fail(f"the rank {rank} the launcher started outlived its timeout")


@pytest.mark.cpu_only
def test_a_rank_without_mpi_maps_its_ep_group_to_a_process_group(monkeypatch):
    """The ranks run without MPI, so their mapping is the device-mesh one: its ``moe_ep_group_pg``
    is the mesh's EP group, not the MPI mapping's, which has none (NotImplementedError)."""
    from tensorrt_llm._torch.device_mesh import DeviceMeshTopologyImpl
    from tensorrt_llm.mapping import MpiTopology

    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    mapping = rank_mapping(1, 4, 4)
    assert isinstance(mapping, DeviceMeshTopologyImpl) and not isinstance(mapping, MpiTopology)
    assert type(mapping).moe_ep_group_pg is DeviceMeshTopologyImpl.moe_ep_group_pg
    assert mapping.moe_ep_size == 4  # its ranks and groups come from the mesh, under torchrun


def _alive(pid: int) -> bool:
    """Whether process ``pid`` runs (a zombie does not)."""
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return not stat.read().rsplit(") ", 1)[1].startswith("Z")
    except (FileNotFoundError, ProcessLookupError):  # gone, also while it is read
        return False


@pytest.mark.gpu4
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
def test_peer_copies_between_four_local_ranks():
    done = run_ranks()
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    assert done.stdout.count("VERIFY OK") == 4, done.stdout[-4000:]


if __name__ == "__main__":
    sys.exit(main())
