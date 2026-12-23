# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""4-rank host-mailbox all-reduce op: its CELLS against NCCL and its own reference, CUDA-graph replay,
the fallback above max_tokens, mixed input layouts, stale words after the tag wraps, the guard, startup
failures, and the failure of a collective whose peer misses the poll budget."""

import functools
import gc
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
from cuda.bindings import runtime as cudart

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

    return mod.HostMailbox.create(mapping, HIDDEN, 16, 8, bcast, _nccl_sum)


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
        # A mailbox that is collected without close() releases its host registration: the pointer is unregistered.
        old = wrapped.addr
        del wrapped
        gc.collect()
        err, attrs = cudart.cudaPointerGetAttributes(old)
        assert err == cudart.cudaError_t.cudaSuccess, err
        assert attrs.type == cudart.cudaMemoryType.cudaMemoryTypeUnregistered, attrs.type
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


def _layout_worker(rank, port, q):
    """Inputs of one collective may differ in layout across ranks. Rank 1 passes a strided view, rank 2 a packed
    view that starts 2 bytes past a 4-byte boundary, the others packed tensors; all must choose the same
    collective and get the exact rank-order sum. Then the same for more rows than the mailbox holds."""
    try:
        mod, mapping, box, nccl_sum = _init_group(rank, port)
        op = mod.host_mailbox_allreduce
        g = torch.Generator(device="cuda").manual_seed(99 + rank)
        kernel_inputs, fallback_inputs = [], []
        real_ar, real_fb = box.mod.host_ar, box.fallback

        class _Spy:
            @staticmethod
            def host_ar(x, *args):
                kernel_inputs.append(x)
                assert x.is_contiguous() and x.data_ptr() % 4 == 0, "the kernel got a bad layout"
                return real_ar(x, *args)

        def _fb(x):
            fallback_inputs.append(x)
            assert x.is_contiguous(), "the fallback got a strided view (it would sum padding)"
            return real_fb(x)

        box.mod, box.fallback = _Spy, _fb
        for rows in (2, 17):
            data = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g)
            if rank == 1:
                wide = torch.zeros(rows, HIDDEN + 1024, device="cuda", dtype=torch.bfloat16)
                wide[:, :HIDDEN] = data
                x = wide[:, :HIDDEN]
                assert not x.is_contiguous()
            elif rank == 2:
                base = torch.zeros(rows * HIDDEN + 8, device="cuda", dtype=torch.bfloat16)
                x = base[1 : 1 + rows * HIDDEN].view(rows, HIDDEN)
                x.copy_(data)
                assert x.is_contiguous() and x.data_ptr() % 4 == 2
            else:
                x = data
            y = op(x, box)
            xs = [torch.empty_like(data) for _ in range(4)]
            dist.all_gather(xs, data)
            if rows <= 16:
                assert torch.equal(y, op.reference(xs, box)), f"{rows} rows, mixed layouts"
            else:
                assert torch.equal(y, nccl_sum(data)), f"{rows} rows, mixed layouts"
        assert len(kernel_inputs) == 1 and len(fallback_inputs) == 1, (
            kernel_inputs,
            fallback_inputs,
        )
        box.close()
        q.put((rank, None, 0.0))
    except BaseException:  # noqa: BLE001 - reported to parent
        import traceback

        q.put((rank, traceback.format_exc(), 0.0))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


_ROUNDS_TO_WRAP = (
    400  # more than 3 * ceil(5120 * 16 / 2 / 512) = 240 rounds of the scrub, with margin
)


def _stale_tag_worker(rank, port, q):
    """A word that no later round rewrites must not pass the tag check when the tag comes back. Round 1 writes two
    rows with tag 1. One-row rounds then carry the counter through the 32-bit wrap, and the next round (tag 1
    again) has two new rows while rank 3 publishes late: the others reach its second-row words first and must wait
    for the new values instead of taking the old ones."""
    try:
        mod, mapping, box, _ = _init_group(rank, port)
        op = mod.host_mailbox_allreduce
        g = torch.Generator(device="cuda").manual_seed(7 + rank)
        old = torch.randn(2, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g)
        op(old, box)  # tag 1, rows 0 and 1 in slot 1
        torch.cuda.synchronize()
        assert int(box.ctr.item()) == 1
        box.ctr.fill_(-_ROUNDS_TO_WRAP)  # 2**32 - 400: the next 399 rounds end with tag 0xFFFFFFFF
        torch.cuda.synchronize()
        dist.barrier()
        for _ in range(_ROUNDS_TO_WRAP - 1):
            op(torch.randn(1, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g), box)
        torch.cuda.synchronize()
        assert int(box.ctr.item()) == 0, box.ctr.item()  # restarted: the next round has tag 1 again
        new = torch.randn(2, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g)
        xs = [torch.empty_like(new) for _ in range(4)]
        dist.all_gather(xs, new)
        dist.barrier()
        if rank == _LATE_RANK:
            time.sleep(2)  # the others poll the second row first
        y = op(new, box)
        torch.cuda.synchronize()
        assert torch.equal(y, op.reference(xs, box)), (
            (y.float() - op.reference(xs, box).float()).abs().max()
        )
        box.close()
        q.put((rank, None, 0.0))
    except BaseException:  # noqa: BLE001 - reported to parent
        import traceback

        q.put((rank, traceback.format_exc(), 0.0))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


_LATE_RANK = 3


def _timeout_worker(rank, port, q):
    """Rank 3 never publishes: it skips the collective, so the others must exhaust the poll budget they run with.
    A rank reports "armed" once its setup is complete (group, mailbox, barrier), so the parent can tell a failed
    setup from a failed collective. The parent's deadline in ``_run_group`` is the protective timeout."""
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
            status = (
                "withheld"  # no launch: no timing assumption about when the others start polling
            )
            q.put((rank, status, 0.0))
            q.close()
            q.join_thread()
            os._exit(0)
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
    """Inject one startup fault. ``fault`` is "mmap" (rank 2 cannot map the shared file), "ftruncate" (rank 0
    cannot size it), "build" (rank 2 cannot build the extension), "unlink_create" (rank 0 cannot size the file and
    cannot remove it), "unlink_final" (rank 0 cannot remove the file after a successful startup) or "sms" (rank 2
    reports fewer SMs than ``num_blocks``)."""
    try:
        mod, mapping = _init_dist(rank, port)

        def _fail(*args, **kwargs):
            raise OSError(f"injected {fault} failure")

        if fault == "mmap" and rank == 2:
            mod.mmap = SimpleNamespace(mmap=_fail)
        if fault in ("ftruncate", "unlink_create") and rank == 0:
            os.ftruncate = _fail  # this worker process only
        if fault in ("unlink_create", "unlink_final") and rank == 0:
            real_unlink = os.unlink

            def _unlink(path, *args, **kwargs):
                if "trtllm_v2_hostmail_ar_" in str(path):
                    raise PermissionError("injected unlink failure")
                return real_unlink(path, *args, **kwargs)

            os.unlink = _unlink
        if fault == "sms" and rank == 2:
            mod._local_sm_count = lambda: 4  # fewer than the 8 blocks of `_new_box`
        if fault == "build" and rank == 2:
            import torch.utils.cpp_extension as cpp_extension

            cpp_extension.load_inline = _fail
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
    started = []  # only a worker that started can be joined
    try:
        for p in procs:
            p.start()
            started.append(p)
        deadline = time.monotonic() + 600
        while len(results) < len(procs) and time.monotonic() < deadline:
            try:
                message = q.get(timeout=2)
            except queue.Empty:
                # A rank whose CUDA context trapped may be killed before it reports: stop waiting for it.
                if not any(p.is_alive() for p in started):
                    break
                continue
            if message[1] == "armed":
                armed.add(message[0])
            else:
                results.append(message)
        for p in started:
            p.join(60)
        reported = {r[0] for r in results}
        for rank, p in enumerate(procs):
            if rank not in reported:
                results.append((rank, f"died without reporting (exit code {p.exitcode})", 0.0))
    finally:
        # A worker still alive here did not finish by itself: the cleanup below must stop it.
        try:
            forced = [rank for rank, p in enumerate(procs) if p in started and p.is_alive()]
            for p in started:
                if p.is_alive():
                    p.terminate()
            for p in started:
                p.join(30)
                if p.is_alive():
                    p.kill()
                    p.join()
            exitcodes = [p.exitcode for p in procs]
        finally:
            q.close()
            q.join_thread()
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
    assert status[_LATE_RANK] == "withheld", status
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
def test_host_mailbox_allreduce_mixed_input_layouts_choose_one_collective():
    """A strided view or a 2-byte-misaligned view on some ranks does not split the group between the kernel and
    NCCL, and a strided view above max_tokens does not sum row padding."""
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 only")
    res, exitcodes, _, _ = _run_group(_layout_worker)
    errs = [r for r in res if r[1]]
    assert not errs, errs[0][1]
    assert exitcodes == [0, 0, 0, 0], exitcodes


@pytest.mark.no_xdist
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
def test_host_mailbox_allreduce_stale_word_does_not_match_a_reused_tag():
    """An old two-row payload with tag 1, a counter that wraps through one-row rounds, then tag 1 again with
    new values and a late peer: the sum is the current one."""
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 only")
    res, exitcodes, _, _ = _run_group(_stale_tag_worker)
    errs = [r for r in res if r[1]]
    assert not errs, errs[0][1]
    assert exitcodes == [0, 0, 0, 0], exitcodes


def _noop_worker(rank, port, q):
    pass


def test_run_group_reaps_only_started_workers(monkeypatch):
    """A failing ``start`` of a later worker raises its own error; the cleanup must not join unstarted ones."""
    real_ctx = mp.get_context("spawn")

    class _Ctx:
        Queue = staticmethod(real_ctx.Queue)

        @staticmethod
        def Process(*args, **kwargs):
            p = real_ctx.Process(*args, **kwargs)
            if kwargs["args"][0] == 2:

                def _boom():
                    raise RuntimeError("cannot start worker 2")

                p.start = _boom
            return p

    monkeypatch.setattr(mp, "get_context", lambda _: _Ctx)
    with pytest.raises(RuntimeError, match="cannot start worker 2"):
        _run_group(_noop_worker)


@pytest.mark.no_xdist
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
@pytest.mark.parametrize(
    "fault", ["mmap", "ftruncate", "build", "unlink_create", "unlink_final", "sms"]
)
def test_host_mailbox_startup_failure_on_one_rank_fails_every_rank(fault):
    """One rank fails to build (rank 2), map (rank 2) or create (rank 0) the mailbox, has too few SMs (rank 2),
    or rank 0 fails to remove the shared file. The group agrees: all four raise (or all four succeed when only
    the final removal fails), and the file is removed unless its removal was the fault."""
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 only")
    before = set(glob.glob("/dev/shm/trtllm_v2_hostmail_ar_*"))
    started = time.monotonic()
    try:
        res, exitcodes, _, _ = _run_group(functools.partial(_startup_failure_worker, fault))
        elapsed = time.monotonic() - started
        status = {r[0]: r[1] for r in res}
        assert exitcodes == [0, 0, 0, 0], (exitcodes, status)
        # a rank that failed alone must not leave the others in a collective until its timeout
        assert elapsed < 300, (elapsed, status)
        if fault == "sms":
            for rank in range(4):
                assert status[rank].startswith("raised HostMailboxError"), status
                assert "exceeds the SM count of a GPU in the group" in status[rank], status
        elif fault in ("mmap", "build"):
            assert f"injected {fault} failure" in status[2], status
            for rank in (0, 1, 3):
                assert status[rank].startswith("raised HostMailboxError"), status
                assert "another rank" in status[rank], status
        elif fault == "unlink_final":
            assert all(status[rank] == "created" for rank in range(4)), status
        else:
            for rank in range(4):
                assert status[rank].startswith("raised HostMailboxError"), status
                assert "was not created" in status[rank], status
                assert f"injected {fault} failure" in status[rank], status
                assert "PermissionError" not in status[rank], status
    finally:
        leaked = set(glob.glob("/dev/shm/trtllm_v2_hostmail_ar_*")) - before
        for path in leaked:
            os.unlink(path)
    expected_leak = 1 if fault.startswith("unlink") else 0
    assert len(leaked) == expected_leak, leaked
