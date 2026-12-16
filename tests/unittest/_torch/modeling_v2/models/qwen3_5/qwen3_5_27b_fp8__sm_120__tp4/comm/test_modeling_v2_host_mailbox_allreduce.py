# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""4-rank host-mailbox all-reduce op: its CELLS against NCCL and its own reference, CUDA-graph replay,
the fallbacks (above max_tokens, non-contiguous input), the guard, and the failure of a collective whose
peer misses the poll budget."""

import functools
import glob
import importlib
import os
import queue
import socket
import time
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_MOD = (
    "tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4."
    "ops.comm.host_mailbox_allreduce"
)
HIDDEN = 5120


def _init_dist(rank, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=4, device_id=torch.device("cuda", rank))
    mod = importlib.import_module(_MOD)
    mapping = SimpleNamespace(
        tp_size=4,
        tp_rank=rank,
        pp_size=1,
        cp_size=1,
        world_size=4,
        gpus_per_node=8,
        node_rank=0,
        enable_attention_dp=False,
    )

    return mod, mapping


def _init_group(rank, port):
    mod, mapping = _init_dist(rank, port)
    return mod, mapping, _new_box(mod, mapping, rank), _nccl_sum


def _nccl_sum(x):
    y = x.clone()
    dist.all_reduce(y)
    return y


def _new_box(mod, mapping, rank):
    def bcast(obj):
        lst = [obj]
        dist.broadcast_object_list(lst, src=0, device=torch.device("cuda", rank))
        return lst[0]

    return mod.HostMailbox.create(mapping, HIDDEN, 16, 8, bcast, dist.barrier, _nccl_sum)


def _worker(rank, port, q):
    try:
        mod, mapping, box, nccl_sum = _init_group(rank, port)
        op = mod.host_mailbox_allreduce
        g = torch.Generator(device="cuda").manual_seed(1234 + rank)
        max_err, results = 0.0, []
        sizes = [c.spec["rows"] for c in op.CELLS] + [2, 4, 8]
        for it in range(200):
            n = sizes[it % len(sizes)]
            x = torch.randn(n, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g)
            op.is_valid(x, box)
            y = op(x, box)
            ref = nccl_sum(x)
            max_err = max(max_err, (y.float() - ref.float()).abs().max().item())
            # the op's own reference: the rank-order fp32 sum of the group's inputs, exact for n <= max_tokens
            xs = [torch.empty_like(x) for _ in range(4)]
            dist.all_gather(xs, x)
            own = op.reference(xs, box)
            if n <= 16:
                assert torch.equal(y, own), (n, (y.float() - own.float()).abs().max().item())
            results.append(y.float().sum().item())
        # bit-identical across ranks
        gathered = [None] * 4
        dist.all_gather_object(gathered, results)
        assert all(r == gathered[0] for r in gathered)

        # CUDA-graph replay: the sequence counter lives on the device, so every replay is a new round
        static_x = torch.zeros(1, HIDDEN, device="cuda", dtype=torch.bfloat16)
        op(static_x, box)  # warm up outside capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_y = op(static_x, box)
        for step in range(6):
            static_x.copy_(torch.randn(1, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g))
            graph.replay()
            xs = [torch.empty_like(static_x) for _ in range(4)]
            dist.all_gather(xs, static_x)
            assert torch.equal(static_y, op.reference(xs, box)), f"graph replay {step}"

        # a strided view of a wider tensor takes the fallback, never the flat-storage kernel
        wide = torch.randn(2, HIDDEN + 1024, device="cuda", dtype=torch.bfloat16, generator=g)
        view = wide[:, :HIDDEN]
        assert not view.is_contiguous()
        real_mod = box.mod

        def _no_kernel(*a, **k):
            raise AssertionError("the mailbox kernel ran on a non-contiguous input")

        box.mod = SimpleNamespace(host_ar=_no_kernel)
        try:
            strided = op(view, box)
        finally:
            box.mod = real_mod
        assert torch.equal(strided, nccl_sum(view))

        # the guard refuses a dtype the kernel would misread
        with pytest.raises(AssertionError, match="BF16"):
            op.is_valid(torch.zeros(2, HIDDEN, device="cuda", dtype=torch.float16), box)
        box.close()

        # The 32-bit sequence counter wraps: a mailbox whose counter starts 8 rounds before 2**32 runs 20 rounds,
        # so the rounds before the wrap, the restart at 0 and the rounds after it all give the exact sum.
        wrapped = _new_box(mod, mapping, rank)
        wrapped.ctr.fill_(-8)  # 0xFFFFFFF8
        torch.cuda.synchronize()
        dist.barrier()
        for it in range(20):
            x = torch.randn(1 + it % 3, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g)
            xs = [torch.empty_like(x) for _ in range(4)]
            dist.all_gather(xs, x)
            assert torch.equal(op(x, wrapped), op.reference(xs, wrapped)), f"round {it} of the wrap"
        # 7 rounds reach 0xFFFFFFFF, the counter restarts at 0, 13 more rounds follow.
        assert int(wrapped.ctr.item()) == 13, wrapped.ctr.item()
        wrapped.close()
        # gating
        bad = SimpleNamespace(**{**mapping.__dict__, "tp_size": 2})
        assert mod.is_supported(bad) is not None
        assert mod.is_supported(mapping, enable_attention_dp=True) is not None
        q.put((rank, None, max_err))
    except BaseException:  # noqa: BLE001 - reported to parent
        import traceback

        q.put((rank, traceback.format_exc(), 0.0))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


_LATE_RANK = 3


def _timeout_worker(rank, port, q):
    """Rank 3 reaches the collective long after the poll budget the others run with. A rank reports "armed" once
    its setup is complete (group, mailbox, barrier), so the parent can tell a failed setup from a failed
    collective."""
    status = "unexpected"
    stage = "setup"
    try:
        mod, _, box, _ = _init_group(rank, port)
        mod._MAX_SPIN = 20_000  # a few tens of ms of polling instead of the production budget
        x = torch.full((1, HIDDEN), float(rank + 1), device="cuda", dtype=torch.bfloat16)
        dist.barrier()
        stage = "collective"
        q.put((rank, "armed", 0.0))
        if rank == _LATE_RANK:
            time.sleep(5)
        y = mod.host_mailbox_allreduce(x, box)
        torch.cuda.synchronize()
        status = f"completed sum={y.float().mean().item()}"
    except BaseException as exc:  # noqa: BLE001 - the CUDA error is the expected outcome
        status = f"{stage} raised {type(exc).__name__}: {exc}"
    q.put((rank, status, 0.0))
    q.close()
    q.join_thread()
    # The context of a trapped rank is dead and NCCL teardown would hang: leave without it.
    os._exit(0)


def _startup_failure_worker(fault, rank, port, q):
    """Inject one startup fault: every rank must raise, none may keep a mailbox. ``fault`` is "mmap" (rank 2
    cannot map the shared file) or "ftruncate" (rank 0 cannot size the shared file)."""
    try:
        mod, mapping = _init_dist(rank, port)

        def _fail(*args, **kwargs):
            raise OSError(f"injected {fault} failure")

        if fault == "mmap" and rank == 2:
            mod.mmap = SimpleNamespace(mmap=_fail)
        if fault == "ftruncate" and rank == 0:
            os.ftruncate = _fail  # this worker process only
        try:
            _new_box(mod, mapping, rank).close()
            status = "created"
        except Exception as exc:  # noqa: BLE001 - the outcome under test
            status = f"raised {type(exc).__name__}: {exc}"
        q.put((rank, status, 0.0))
    except BaseException:  # noqa: BLE001 - reported to parent
        import traceback

        q.put((rank, traceback.format_exc(), 0.0))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_group(target):
    """Run ``target`` on four spawned ranks; always terminate and join every worker, close the queue."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=target, args=(r, port, q)) for r in range(4)]
    results, armed, exitcodes, forced = [], set(), [], []
    try:
        for p in procs:
            p.start()
        deadline = time.monotonic() + 600
        while len(results) < len(procs) and time.monotonic() < deadline:
            try:
                message = q.get(timeout=2)
            except queue.Empty:
                # A rank whose CUDA context trapped may be killed before it reports: stop waiting for it.
                if not any(p.is_alive() for p in procs):
                    break
                continue
            if message[1] == "armed":
                armed.add(message[0])
            else:
                results.append(message)
        for p in procs:
            p.join(60)
        reported = {r[0] for r in results}
        for rank, p in enumerate(procs):
            if rank not in reported:
                results.append((rank, f"died without reporting (exit code {p.exitcode})", 0.0))
    finally:
        # A worker still alive here did not finish by itself: the cleanup below must stop it.
        forced = [rank for rank, p in enumerate(procs) if p.is_alive()]
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(30)
            if p.is_alive():
                p.kill()
                p.join()
        q.close()
        q.join_thread()
        exitcodes = [p.exitcode for p in procs]
    return sorted(results), exitcodes, armed, forced


@pytest.mark.no_xdist
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
def test_host_mailbox_allreduce_matches_nccl():
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 only")
    res, exitcodes, _, _ = _run_group(_worker)
    errs = [r for r in res if r[1]]
    assert not errs, errs[0][1]
    assert exitcodes == [0, 0, 0, 0], exitcodes
    # bf16 sum of 4 values: rank-order fp32 sum vs NCCL differ by at most a couple of bf16 ulps
    assert max(r[2] for r in res) < 0.25, res
    print("max abs err vs NCCL:", max(r[2] for r in res))


@pytest.mark.no_xdist
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
def test_host_mailbox_allreduce_timeout_fails_the_step():
    """A peer that misses the poll budget must fail the step on the waiting ranks, not feed a stale sum."""
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 only")
    res, exitcodes, armed, forced = _run_group(_timeout_worker)
    status = {r[0]: r[1] for r in res}
    # Every rank got through its setup: a broken setup must not pass for the fail-stop contract.
    assert armed == {0, 1, 2, 3}, (armed, status)
    # A collective that merely hangs is not the fail-stop: every worker must have left by itself.
    assert not forced, (forced, status)
    # Without the trap the waiting ranks would finish with a stale partial sum: none of them may complete, and the
    # failure comes from the collective (a raise in that stage, or the context dying under it).
    for rank in range(4):
        if rank != _LATE_RANK:
            assert not status[rank].startswith("completed"), status
            assert not status[rank].startswith("setup"), status
            assert status[rank].startswith(("collective raised", "died")), status
    # A rank whose context trapped may be aborted by NCCL's error watchdog on its way out (SIGABRT): the exit
    # codes are not part of the contract here, only that every worker was reaped (`_run_group` joins them all).
    assert all(code is not None for code in exitcodes), exitcodes


@pytest.mark.no_xdist
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
@pytest.mark.parametrize("fault", ["mmap", "ftruncate"])
def test_host_mailbox_startup_failure_on_one_rank_fails_every_rank(fault):
    """One rank fails to map (rank 2) or to create (rank 0) the mailbox file: all four raise, and the file is
    removed."""
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 only")
    before = set(glob.glob("/dev/shm/trtllm_v2_hostmail_ar_*"))
    res, exitcodes, _, _ = _run_group(functools.partial(_startup_failure_worker, fault))
    status = {r[0]: r[1] for r in res}
    assert exitcodes == [0, 0, 0, 0], (exitcodes, status)
    if fault == "mmap":
        assert "injected mmap failure" in status[2], status
        for rank in (0, 1, 3):
            assert status[rank].startswith("raised RuntimeError"), status
            assert "another rank" in status[rank], status
    else:
        for rank in range(4):
            assert status[rank].startswith("raised RuntimeError"), status
            assert "was not created" in status[rank], status
            assert "injected ftruncate failure" in status[rank], status
    assert set(glob.glob("/dev/shm/trtllm_v2_hostmail_ar_*")) == before
