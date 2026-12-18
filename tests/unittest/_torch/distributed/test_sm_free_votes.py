# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM-free transport of TorchDist's object collectives: the round protocol.

The CUDA side needs GPUs. Here one thread per rank runs a vote group's ``SmFreeVoteStaging`` over
a fake fabric: every rank's symmetric buffer is host memory, puts go through the multicast mapping
or peer by peer, and sequence-word waits block on a condition. In the asynchronous mode every
rank's operations run in order on a worker thread of their own, a little late, and read their
source bytes only when they run -- like copies on a CUDA stream -- so a missing ``sync`` or fence
before the host rewrites a buffer shows up as a corrupted vote. That checks how payloads are cut
into rounds, where every rank's bytes land, what each rank reads back, the self-test's verdicts
(stale bytes, a rank failing mid-pass, a stream that cannot drain), and the TorchDist object
collectives built on top.
"""

import contextlib
import ctypes
import queue
import random
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.distributed import communicator as comm
from tensorrt_llm._torch.distributed import sm_free_votes as sfv

pytestmark = pytest.mark.cpu_only


class _Event:
    """Host stand-in for torch.cuda.Event."""

    def record(self, stream=None):
        pass

    def synchronize(self):
        pass


class _Aborted(RuntimeError):
    pass


class _SharedFabric:
    """Every rank's symmetric buffer in host memory, shared by the rank threads."""

    def __init__(self, world: int, nbytes: int, multicast: bool):
        self.world = world
        self.multicast = multicast
        self.bufs = [torch.zeros(nbytes, dtype=torch.uint8) for _ in range(world)]
        self.cond = threading.Condition()
        self.log = [[] for _ in range(world)]
        self.aborted = False

    def abort(self) -> None:
        """Fail every pending and later wait, so stuck workers and rank threads finish."""
        with self.cond:
            self.aborted = True
            self.cond.notify_all()


class _ThreadEvent:
    def __init__(self, event: threading.Event, shared: _SharedFabric):
        self._event = event
        self._shared = shared

    def synchronize(self):
        deadline = time.monotonic() + 60
        while not self._event.wait(timeout=0.05):
            if self._shared.aborted:
                raise _Aborted("fabric aborted")
            assert time.monotonic() < deadline, "fence never reached"

    def query(self) -> bool:
        return self._event.is_set()


class _RankFabric:
    """One rank's view: the operations SmFreeVoteStaging issues.

    Synchronous: every operation runs when it is issued. Asynchronous: operations queue for a
    worker thread (the rank's "stream"), which runs them in order after a random delay and reads
    each put's source bytes only then.

    Fault injection: ``fail_put_words`` makes the next that many ``put_word`` calls raise (as a
    failed cudaMemcpyAsync does, before anything is enqueued); ``drop_puts_after`` turns every
    payload put after that many into a no-op while the sequence words still go out, so the
    readers' waits finish on stale bytes.
    """

    def __init__(self, shared: _SharedFabric, rank: int, async_ops: bool = False):
        self.shared = shared
        self.rank = rank
        self.multicast = shared.multicast
        self.errors = []
        self.fail_put_words = 0
        self.drop_puts_after = None
        self._puts = 0
        self._queue = None
        self._thread = None
        if async_ops:
            self._queue = queue.Queue()
            self._rng = random.Random(rank)
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    @staticmethod
    def host_buffer(numel: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(numel, dtype=dtype)

    def _worker(self):
        while True:
            op = self._queue.get()
            try:
                if op is None:
                    return
                time.sleep(self._rng.random() * 0.0005)
                op()
            except BaseException as e:  # noqa: BLE001 -- surfaced by _run
                self.errors.append(e)
                with self.shared.cond:
                    self.shared.cond.notify_all()
            finally:
                self._queue.task_done()

    def _submit(self, op) -> None:
        if self._queue is None:
            op()
        else:
            self._queue.put(op)

    def stop(self) -> None:
        if self._queue is not None:
            self._queue.put(None)
            self._thread.join(timeout=30)
            assert not self._thread.is_alive(), f"rank {self.rank} worker did not stop"

    def connect(self) -> None:
        pass

    def _targets(self):
        if self.multicast:
            return range(self.shared.world)
        return [p for p in range(self.shared.world) if p != self.rank]

    def _put(self, offset: int, src: int, nbytes: int) -> None:
        def op():
            data = ctypes.string_at(src, nbytes)  # the source as of now, like a stream copy
            with self.shared.cond:
                for peer in self._targets():
                    ctypes.memmove(self.shared.bufs[peer].data_ptr() + offset, data, nbytes)
                self.shared.cond.notify_all()

        self._submit(op)

    def put(self, offset: int, src: int, nbytes: int) -> None:
        self.shared.log[self.rank].append(("put", nbytes))
        self._puts += 1
        if self.drop_puts_after is not None and self._puts > self.drop_puts_after:
            return
        self._put(offset, src, nbytes)

    def put_word(self, offset: int, src: int, nbytes: int) -> None:
        assert nbytes == 8
        if self.fail_put_words:
            self.fail_put_words -= 1
            raise RuntimeError("cudaMemcpyAsync(8 bytes) failed: injected")
        self._put(offset, src, nbytes)

    def wait_words(self, offset: int, value: int) -> None:
        self.shared.log[self.rank].append(("wait", value))
        words = self.shared.bufs[self.rank][offset : offset + 8 * self.shared.world].view(
            torch.int64
        )
        peers = [p for p in range(self.shared.world) if p != self.rank]

        def op():
            with self.shared.cond:
                ok = self.shared.cond.wait_for(
                    lambda: self.shared.aborted or all(int(words[p]) >= value for p in peers),
                    timeout=30,
                )
                if self.shared.aborted:
                    raise _Aborted(f"rank {self.rank} aborted waiting for sequence {value}")
            assert ok, f"rank {self.rank} timed out waiting for sequence {value}"

        self._submit(op)

    def read(self, dst: int, offset: int, nbytes: int) -> None:
        self.shared.log[self.rank].append(("read", nbytes))
        src = self.shared.bufs[self.rank].data_ptr() + offset
        self._submit(lambda: ctypes.memmove(dst, src, nbytes))

    def sync(self) -> None:
        if self._queue is not None:
            self._queue.join()
        assert not self.errors, self.errors

    def fence(self):
        if self._queue is None:
            return _Event()
        event = threading.Event()
        self._submit(event.set)
        return _ThreadEvent(event, self.shared)


class _Group:
    def __init__(self, world: int, rank: int):
        self._world, self._rank = world, rank

    def size(self) -> int:
        return self._world

    def rank(self) -> int:
        return self._rank


def _run(
    world,
    chunk,
    body,
    multicast=True,
    monkeypatch=None,
    async_ops=False,
    final_sync=True,
    fabric_errors_ok=False,
    setup=None,
    deadline_s=120.0,
):
    """Run ``body(rank, staging)`` on one thread per rank; returns the results and op log.

    Every rank thread must finish by one shared deadline. On any failure (or when the test
    leaves waits pending on purpose, ``final_sync=False``) the fabric is aborted so every
    pending wait fails, and every worker is stopped either way; the staging objects stay alive
    until then, as queued puts still read their buffers.
    """
    words = -(-8 * world // 128) * 128
    shared = _SharedFabric(world, words + 2 * world * chunk, multicast)
    # ``threads`` holds only threads whose start() returned: joining one that never started
    # raises, which would skip the worker cleanup below.
    fabrics, threads, results, errors, stagings = [], [], [None] * world, [], [None] * world
    stuck, stop_errors, finished = [], [], False
    local = threading.local()
    if monkeypatch is not None:
        monkeypatch.setattr(comm.torch.distributed, "get_rank", lambda *a, **k: local.rank)
        monkeypatch.setattr(comm.torch.distributed, "get_group_rank", lambda pg, r: r)

    def thread_body(rank):
        local.rank = rank
        try:
            stagings[rank] = sfv.SmFreeVoteStaging(
                _Group(world, rank), None, chunk_bytes=chunk, fabric=fabrics[rank]
            )
            results[rank] = body(rank, stagings[rank])
            if final_sync:
                if stagings[rank].issuer is not None:
                    stagings[rank].issuer.close()
                fabrics[rank].sync()  # a root's last rounds may still be queued
        except BaseException as e:  # noqa: BLE001 -- surface any rank's failure
            errors.append((rank, e))
            shared.abort()  # peers waiting on this rank fail instead of timing out

    # One cleanup scope from the first worker on: a failure in a fabric's construction, in
    # ``setup`` or in starting the rank threads still aborts and stops every worker started.
    try:
        for r in range(world):
            fabrics.append(_RankFabric(shared, r, async_ops))
        if setup is not None:
            setup(fabrics)
        for r in range(world):
            thread = threading.Thread(target=thread_body, args=(r,), daemon=True)
            thread.start()
            threads.append(thread)
        deadline = time.monotonic() + deadline_s
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        stuck = [r for r, thread in enumerate(threads) if thread.is_alive()]
        finished = len(threads) == world
    finally:
        if not finished or stuck or errors or not final_sync:
            shared.abort()
        for thread in threads:
            thread.join(timeout=10)
        for fabric in fabrics:
            try:
                fabric.stop()
            except BaseException as e:  # noqa: BLE001 -- stop every worker regardless
                stop_errors.append(e)
        stagings.clear()  # the staging objects lived until every worker stopped
    assert not stuck, f"rank thread(s) {stuck} did not finish within {deadline_s:.0f} s"
    assert not errors, errors
    assert not stop_errors, stop_errors
    if not fabric_errors_ok:
        assert not [e for fabric in fabrics for e in fabric.errors]
    return results, shared.log


def _payload(rank: int, nbytes: int) -> torch.Tensor:
    return ((torch.arange(nbytes, dtype=torch.int64) * 31 + rank * 7) % 251).to(torch.uint8)


def _waits(log, rank):
    return [value for op, value in log[rank] if op == "wait"]


@pytest.mark.parametrize("multicast", [True, False], ids=["multicast", "unicast"])
@pytest.mark.parametrize(
    "dtype,values", [(torch.int64, [0, 5, 2**40, -3]), (torch.float64, [0.5, -1.25, 3.0, 1e300])]
)
def test_one_word_per_rank(multicast, dtype, values):
    results, _ = _run(
        4, 16, lambda rank, st: st.allgather_words(values[rank], dtype), multicast=multicast
    )
    for got in results:
        assert got.dtype == dtype and got.tolist() == values


@pytest.mark.parametrize("async_ops", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("multicast", [True, False], ids=["multicast", "unicast"])
@pytest.mark.parametrize("max_size", [1, 15, 16, 17, 16 * 3 + 5])
def test_payloads_come_back_whole_in_rounds_of_one_chunk(multicast, max_size, async_ops):
    world, chunk = 3, 16
    sizes = [max_size, max(0, max_size - 4), max_size // 2]

    def body(rank, st):
        mine = _payload(rank, sizes[rank])
        return st.allgather_bytes(mine if sizes[rank] else None, sizes[rank], max_size)

    results, log = _run(world, chunk, body, multicast=multicast, async_ops=async_ops)
    for flat in results:
        assert flat.numel() == world * max_size
        for r in range(world):
            got = flat[r * max_size : r * max_size + sizes[r]]
            assert torch.equal(got, _payload(r, sizes[r]))
    for size, rank_log in zip(sizes, log):
        assert [nbytes for op, nbytes in rank_log if op == "put"] == [
            min(chunk, size - offset) for offset in range(0, size, chunk)
        ]


def test_without_read_back_the_rounds_are_the_same():
    world, chunk, max_size = 2, 8, 20

    def body(read_back):
        return lambda rank, st: st.allgather_bytes(
            _payload(rank, max_size), max_size, max_size, read_back=read_back
        )

    _, read = _run(world, chunk, body(True))
    results, skipped = _run(world, chunk, body(False))
    assert results == [None] * world
    assert [[e for e in log if e[0] == "put"] for log in skipped] == [
        [e for e in log if e[0] == "put"] for log in read
    ]
    assert all(op != "read" for log in skipped for op, _ in log)


@pytest.mark.parametrize("async_ops", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("multicast", [True, False], ids=["multicast", "unicast"])
@pytest.mark.parametrize("world,root", [(4, 0), (4, 3), (3, 1)])
@pytest.mark.parametrize("nbytes", [0, 1, 63, 64, 65, 64 * 3 + 2])
def test_broadcast_reaches_every_rank(multicast, world, root, nbytes, async_ops):
    chunk = 64 // world  # a round carries world * chunk bytes
    data = _payload(root, nbytes).numpy().tobytes()

    def body(rank, st):
        return st.broadcast_bytes(data if rank == root else None, root)

    results, log = _run(world, chunk, body, multicast=multicast, async_ops=async_ops)
    for rank, got in enumerate(results):
        assert got is None if rank == root else got == ([], data)
    per_round = world * chunk
    root_puts = [nbytes for op, nbytes in log[root] if op == "put"]
    assert root_puts == [8] + [min(per_round, nbytes - o) for o in range(0, nbytes, per_round)]
    assert all(op != "put" for r, rank_log in enumerate(log) if r != root for op, _ in rank_log)


@pytest.mark.parametrize("multicast", [True, False], ids=["multicast", "unicast"])
def test_the_header_uses_extra_rounds_only_when_needed(multicast):
    """A fitting header shares the size round, and wide headers precede any payload."""
    world, chunk, root = 3, 16, 1
    header = [7, -1]
    exact = [1, -2, 3, -4, 2**40]  # five words plus the size word fill one round
    overflow = [*exact, -(2**40)]
    root_returned = threading.Event()
    wide = list(range(50))  # nine header rounds, more than the initial sequence slots
    data = bytes(range(100))  # rounds of 48 bytes: 3 payload rounds
    cases = [(b"", header), (b"", []), (data, header), (b"", exact), (b"", overflow), (data, wide)]

    def body(rank, st):
        mine = rank == root
        st.issuer = sfv.VoteIssuer()
        st._fabric._queue.maxsize = 8
        got = []
        for payload, words in cases:
            if words is wide and not mine:
                assert root_returned.wait(timeout=15), (
                    "root blocked while receivers were outside the call"
                )
            before = len(_waits(st._fabric.shared.log, rank))
            out = st.broadcast_bytes(
                payload if mine else None, root, words if mine else [0] * len(words)
            )
            if words is wide and mine:
                root_returned.set()
            st.issuer.drain()
            got.append((out, len(_waits(st._fabric.shared.log, rank)) - before))
        return got

    results, log = _run(world, chunk, body, multicast=multicast, async_ops=True)
    for rank, got in enumerate(results):
        rounds = [n for _, n in got]
        assert rounds == [1, 1, 4, 1, 2, 12]
        if rank == root:
            assert all(out is None for out, _ in got)
        else:
            assert [out for out, _ in got] == [(words, payload) for payload, words in cases]
    assert [n for op, n in log[root] if op == "put"][:2] == [8 * 3, 8]


@pytest.mark.parametrize("async_ops", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("multicast", [True, False], ids=["multicast", "unicast"])
def test_a_mixed_stream_of_votes_stays_consistent(multicast, async_ops):
    world, chunk = 4, 8
    rng = random.Random(0)
    plan = [
        (
            rng.choice(["words", "bytes", "bcast"]),
            rng.randrange(world),
            rng.randrange(3 * world * chunk),
        )
        for _ in range(60)
    ]
    width = 2 * chunk + 3

    def body(rank, st):
        seen = []
        for i, (kind, root, n) in enumerate(plan):
            if kind == "words":
                seen.append(st.allgather_words(i * 10 + rank, torch.int64).tolist())
            elif kind == "bytes":
                size = (n + rank) % width
                flat = st.allgather_bytes(_payload(rank + i, size), size, width).view(world, width)
                seen.append([flat[r, : (n + r) % width].tolist() for r in range(world)])
            else:
                data = _payload(root + i, n).numpy().tobytes()
                got = st.broadcast_bytes(data if rank == root else None, root, [i] * (i % 3))
                seen.append(rank == root or got == ([i] * (i % 3), data))
        return seen

    results, _ = _run(world, chunk, body, multicast=multicast, async_ops=async_ops)
    for seen in results:
        for i, (kind, _, n) in enumerate(plan):
            if kind == "words":
                assert seen[i] == [i * 10 + r for r in range(world)]
            elif kind == "bytes":
                assert seen[i] == [_payload(r + i, (n + r) % width).tolist() for r in range(world)]
            else:
                assert seen[i] is True


@pytest.mark.parametrize("multicast", [True, False], ids=["multicast", "unicast"])
def test_the_broadcast_root_returns_before_its_peers_enter_the_call(multicast):
    """The root never waits on the call it issues, also across sequence number 256 -- where a
    ring of 256 sequence slots made the root drain its own size round before the payload."""
    world, chunk, root = 2, 16, 0
    data = bytes(range(100))  # one size round + 4 payload rounds of 32 bytes
    root_returned = threading.Event()

    def body(rank, st):
        st.issuer = sfv.VoteIssuer()
        st._fabric._queue.maxsize = 8
        for i in range(254):  # the broadcast's size round is round 255
            st.allgather_words(i, torch.int64)
        if rank == root:
            st.broadcast_bytes(data, root)
            root_returned.set()
            return None
        # The peer enters only once the root has returned.
        assert root_returned.wait(timeout=15), "the root waited for a peer outside the call"
        return st.broadcast_bytes(None, root)

    results, log = _run(world, chunk, body, multicast=multicast, async_ops=True)
    assert results == [None, ([], data)]
    assert _waits(log, root)[-5:] == [255, 256, 257, 258, 259]


def test_self_test_runs_every_kind_of_round():
    world, chunk = 2, 64

    def body(rank, st):
        st.self_test_begin()
        for issue in st.self_test_rounds():
            issue()
        st._fabric.sync()
        return st.self_test_problem()

    results, log = _run(world, chunk, body)
    assert results == [None, None]
    assert [nbytes for op, nbytes in log[0] if op == "put"] == [8, chunk, world * chunk]
    assert [nbytes for op, nbytes in log[1] if op == "put"] == [8, chunk]
    assert [nbytes for op, nbytes in log[1] if op == "read"] == [
        8 * world,
        world * chunk,
        world * chunk,
    ]


class _FailingQuery:
    """An event whose query raises, as torch.cuda.Event.query does on an asynchronous CUDA error."""

    def query(self):
        raise RuntimeError("CUDA error: an illegal memory access was encountered (injected)")


class _FakeStream:
    """``sm_free_votes.StreamOps`` over a fake rank fabric; ``fail_query_mark`` (an attribute of
    the fabric) makes the event of that mark (1-based) fail every query."""

    def __init__(self, fabric: _RankFabric):
        self._fabric = fabric
        self._marks = 0

    def issuing(self):
        return contextlib.nullcontext()

    def mark(self):
        self._marks += 1
        event = threading.Event()
        self._fabric._submit(event.set)
        if getattr(self._fabric, "fail_query_mark", None) == self._marks:
            return _FailingQuery()
        return _ThreadEvent(event, self._fabric.shared)


class _FakeSaturator:
    grid = 8

    def __init__(self):
        self.held = False

    def saturate(self) -> int:
        self.held = True
        return self.grid

    def release(self) -> None:
        self.held = False


class _Gather:
    """An all-gather between the rank threads (the gloo all_gather_object)."""

    def __init__(self, world: int):
        self._world = world
        self._cond = threading.Condition()
        self._calls = [0] * world
        self._slots = {}

    def for_rank(self, rank: int):
        def gather(value):
            with self._cond:
                index = self._calls[rank]
                self._calls[rank] += 1
                slot = self._slots.setdefault(index, [None] * self._world)
                slot[rank] = (value,)
                self._cond.notify_all()
                assert self._cond.wait_for(lambda: None not in slot, timeout=60), "gather timeout"
            return [entry[0] for entry in slot]

        return gather


@pytest.mark.parametrize("failure", ["stream", "mapping"])
def test_activation_stops_every_rank_before_the_next_rendezvous(monkeypatch, failure):
    monkeypatch.setattr(sfv, "local_topology", lambda: None)
    monkeypatch.setattr(sfv, "topology_problem", lambda records: None)
    gather = _Gather(2)
    attempts = [[], []]

    class Staging:
        @staticmethod
        def local_problem(device):
            return None

        def __init__(self, pg, device):
            self.dim, self.rank = pg

        def connect(self):
            attempts[self.rank].append(self.dim)
            if self.rank == 1 and self.dim == "world":
                raise RuntimeError("injected mapping failure")

    def fail_stream(device):
        raise RuntimeError("injected stream failure")

    monkeypatch.setattr(comm, "SmFreeVoteStaging", Staging)
    monkeypatch.setattr(
        comm,
        "SmSaturator",
        lambda device: SimpleNamespace(spin_stream=SimpleNamespace(cuda_stream=1)),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Stream", fail_stream)

    def activate(rank, _staging):
        td = comm.TorchDist.__new__(comm.TorchDist)
        td._cuda_obj_sm_free = {}
        td._cuda_obj_pgs = {dim: (dim, rank) for dim in ("world", "tp")}
        td._cuda_obj_stream = (
            None if rank == 1 and failure == "stream" else SimpleNamespace(cuda_stream=2)
        )
        td._world_gather = gather.for_rank(rank)
        assert td.use_sm_free_object_collectives() is False
        assert td._cuda_obj_sm_free == {}
        return td.sm_free_object_collectives_status

    reasons, _ = _run(2, 16, activate)
    assert "another rank" in reasons[0]
    assert f"injected {failure} failure" in reasons[1]
    assert attempts == ([[], []] if failure == "stream" else [["world"], ["world"]])


def test_native_rendezvous_failure_stops_before_another_agreement(monkeypatch):
    monkeypatch.setattr(sfv, "local_topology", lambda: ("host", "id", {}))
    fabric = sfv._CudaFabric.__new__(sfv._CudaFabric)
    fabric._symm_mem = Mock()
    fabric._symm_mem.rendezvous.side_effect = RuntimeError("injected import failure")
    fabric._buf, fabric._group_name, fabric.rank = object(), "tp", 1
    td = object.__new__(comm.TorchDist)
    td._cuda_obj_pgs, td._cuda_obj_sm_free = {"world": "world"}, {}
    td._cuda_obj_stream = SimpleNamespace(cuda_stream=2)
    td._world_gather = lambda value: [value]
    td._world_agrees = Mock(return_value=True)
    staging = Mock()
    staging.local_problem.return_value = None
    staging.return_value.connect = fabric.connect
    monkeypatch.setattr(comm, "SmFreeVoteStaging", staging)
    monkeypatch.setattr(
        comm,
        "SmSaturator",
        lambda device: SimpleNamespace(spin_stream=SimpleNamespace(cuda_stream=1)),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(sfv.SymmetricMemoryRendezvousError) as failure:
        td.use_sm_free_object_collectives()
    td._world_agrees.assert_called_once_with(True)  # no consensus inside failed rendezvous

    assert "injected import failure" in str(failure.value)


@pytest.mark.parametrize("fault", ["missing_peer", "put_error", "success"])
def test_live_vote_progress_is_visible_without_taking_the_collective_lock(fault):
    root_returned = threading.Event()
    release_receiver = threading.Event()

    def broadcast(rank, staging):
        if rank == 0:
            staging.broadcast_bytes(b"vote", 0)
            root_returned.set()
            assert staging.live_failure(300) is None
            if fault == "missing_peer":
                assert "stalled" in staging.live_failure(0)
            release_receiver.set()
            return
        assert root_returned.wait(5)
        assert release_receiver.wait(5)
        if fault == "put_error":
            staging._fabric.fail_put_words = 1
            with pytest.raises(RuntimeError):
                staging.broadcast_bytes(None, 0)
            assert "broadcast_bytes failed" in staging.live_failure(300)
        else:
            assert staging.broadcast_bytes(None, 0) == ([], b"vote")
            assert staging.live_failure(0) is None

    _run(
        2,
        16,
        broadcast,
        async_ops=True,
        final_sync=fault != "put_error",
        fabric_errors_ok=fault == "put_error",
        deadline_s=10,
    )


def test_live_vote_watchdog_ignores_a_fence_that_completed_during_observation():
    staging = sfv.SmFreeVoteStaging.__new__(sfv.SmFreeVoteStaging)
    staging._live_error = None
    event = Mock()
    staging._live_call = (0, event)
    event.query.return_value = True
    assert staging.live_failure(0) is None

    def finish():
        staging._live_call = None
        return False

    event.query.side_effect = finish
    assert staging.live_failure(0) is None


@pytest.mark.parametrize("stuck_stream", ["copy_stream", "spin_stream"])
def test_saturator_release_requires_both_streams_to_finish(monkeypatch, stuck_stream):
    saturator = sfv.SmSaturator.__new__(sfv.SmSaturator)
    saturator.flag, saturator.one_host, saturator.resident = Mock(), Mock(), Mock()
    saturator.spin_stream, saturator.copy_stream = Mock(), Mock()
    for stream in (saturator.spin_stream, saturator.copy_stream):
        stream.record_event.return_value.query.return_value = True
    getattr(saturator, stuck_stream).record_event.return_value.query.return_value = False
    monkeypatch.setattr(torch.cuda, "stream", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(sfv, "SELF_TEST_DRAIN_TIMEOUT_S", 0)
    with pytest.raises(RuntimeError, match="did not drain"):
        saturator.release()
    saturator.flag.copy_.assert_called_once_with(saturator.one_host, non_blocking=True)


def _self_test(
    world, chunk, setup=None, final_sync=True, fabric_errors_ok=False, check=None, prepare=None
):
    """Run ``run_self_test`` on every rank; returns each rank's verdict or the exception it raised.

    ``prepare(rank, staging)`` runs on each rank before the self-test, ``check`` after it."""
    gather = _Gather(world)
    saturators = [_FakeSaturator() for _ in range(world)]

    def body(rank, st):
        if prepare is not None:
            prepare(rank, st)
        try:
            verdict = sfv.run_self_test(
                [st], _FakeStream(st._fabric), gather.for_rank(rank), saturators[rank]
            )
        except RuntimeError as e:
            verdict = e
        assert not saturators[rank].held, "the saturating kernel was not released"
        if check is not None:
            check(rank, st)
        return verdict

    results, _ = _run(
        world,
        chunk,
        body,
        async_ops=True,
        setup=setup,
        final_sync=final_sync,
        fabric_errors_ok=fabric_errors_ok,
    )
    return results


def test_self_test_passes_on_a_healthy_fabric():
    def freed(rank, st):
        assert st._test is None  # the self-test buffers are released

    for ok, detail in _self_test(2, 64, check=freed):
        assert ok and detail.startswith("finished in")
        assert detail.endswith("ms while 8/8 spinning programs resident")


@pytest.mark.parametrize("stale_from", [0, 2], ids=["never_written", "previous_pass"])
def test_self_test_rejects_stale_bytes_behind_completed_waits(stale_from):
    """Sequence words arrive and every wait finishes, but rank 1's payloads never land: from the
    start, or only in the saturated pass, where the first pass's bytes are still in place."""

    def setup(fabrics):
        fabrics[1].drop_puts_after = stale_from

    results = _self_test(2, 64, setup=setup)
    assert results[0] == (False, results[0][1])
    assert results[0][1].startswith("wrong bytes read back: round")
    assert "rank 1's" in results[0][1]
    assert results[1] == (False, f"rank 0: {results[0][1]}")


def test_a_failure_before_the_sequence_word_still_lets_every_rank_fall_back(monkeypatch):
    """Rank 0's payload put goes out, then its sequence-word put fails: it puts the pass's last
    word instead, so rank 1's waits finish, every stream drains, and both ranks fall back."""
    monkeypatch.setattr(sfv, "SELF_TEST_DRAIN_TIMEOUT_S", 10.0)

    def setup(fabrics):
        fabrics[0].fail_put_words = 1

    results = _self_test(2, 64, setup=setup)
    assert results[0][0] is False and results[0][1].startswith("issuing a round failed")
    # Rank 1's waits finished on rank 0's last word; the payload rank 0 never put reads stale.
    assert results[1][0] is False
    assert results[1][1].startswith("wrong bytes read back: round 2: rank 0's payload")


def test_a_stream_that_cannot_drain_stops_every_rank(monkeypatch):
    """Rank 0 cannot put any sequence word, so rank 1's queued wait never finishes: no rank can
    fall back, and every rank raises instead of one rank leaving the others in a collective."""
    monkeypatch.setattr(sfv, "SELF_TEST_DRAIN_TIMEOUT_S", 1.0)

    def setup(fabrics):
        fabrics[0].fail_put_words = 10**6

    results = _self_test(2, 64, setup=setup, final_sync=False, fabric_errors_ok=True)
    for verdict in results:
        assert isinstance(verdict, RuntimeError)
        assert "vote stream of rank(s) [1] unable to drain" in str(verdict)
        assert "the vote stream did not drain within 1 s" in str(verdict)


@pytest.mark.parametrize("mark", [1, 2], ids=["drain_poll", "saturated_poll"])
def test_an_event_query_error_stops_every_rank(mark):
    """Rank 1's completion event raises on query (an asynchronous CUDA error): in the first pass at
    the drain poll, or in the saturated pass at the poll under saturation. It cannot establish
    completion, so it reports wedged instead of raising out of the pass, the saturator is still
    released, and every rank gets the coordinated error."""

    def setup(fabrics):
        fabrics[1].fail_query_mark = mark

    for verdict in _self_test(2, 64, setup=setup):
        assert isinstance(verdict, RuntimeError)
        assert "vote stream of rank(s) [1] unable to drain" in str(verdict)
        assert "cannot query the vote stream: RuntimeError('CUDA error" in str(verdict)
        # No wait timed out: the rank could not establish completion at all.
        assert "completion could not be established" in str(verdict)
        assert "did not drain within" not in str(verdict)


def test_a_failing_byte_check_after_the_drain_still_lets_every_rank_fall_back():
    """Both streams drained, then rank 1 cannot check what it read back (an allocation failure):
    it reports failed instead of raising out of the pass, so the verdict gather completes and both
    ranks fall back."""

    def prepare(rank, st):
        if rank == 1:

            def no_memory():
                raise MemoryError("injected: cannot allocate the expected bytes")

            st.self_test_problem = no_memory

    results = _self_test(2, 64, prepare=prepare)
    assert results[1] == (
        False,
        "cannot check the bytes read back: MemoryError('injected: cannot allocate the expected "
        "bytes')",
    )
    assert results[0] == (False, f"rank 1: {results[1][1]}")


def test_without_pinned_memory_the_transport_is_refused(monkeypatch):
    """A pageable copy can hold the root's host until its peers enter the call."""
    monkeypatch.setattr(sfv, "prefer_pinned", lambda: False)
    assert sfv.SmFreeVoteStaging.local_problem(torch.device("cuda", 0)) == (
        "no pinned host memory (confidential compute)"
    )


def test_the_cuda_fabric_pins_its_host_buffers(monkeypatch):
    """Where the pinning policy pins (the only configuration the transport accepts, see
    test_without_pinned_memory_the_transport_is_refused), every host buffer of the CUDA fabric is
    requested pinned, outside inference mode. Checked without a CUDA driver, so it runs in the
    CPU stage: the allocation request is what this module controls."""
    monkeypatch.setattr(sfv, "prefer_pinned", lambda: True)
    calls = []

    def zeros(*args, **kwargs):
        calls.append((kwargs.get("pin_memory"), torch.is_inference_mode_enabled()))
        return torch.empty(0)

    monkeypatch.setattr(sfv.torch, "zeros", zeros)
    with torch.inference_mode():
        sfv._CudaFabric.host_buffer(16, torch.int64)
    assert calls == [(True, False)]


@pytest.mark.parametrize(
    "values,op,expected",
    [
        ([2.5, -1.0, 5.0], "SUM", 6.5),
        ([2.5, -1.0, -3.0], "PRODUCT", 7.5),
        ([2.5, -1.0, 5.0], "MIN", -1.0),
        ([2.5, -1.0, 5.0], "MAX", 5.0),
    ],
)
def test_host_reduce(values, op, expected):
    assert sfv.host_reduce(values, op) == expected


def test_host_reduce_refuses_bitwise_ops():
    with pytest.raises(ValueError):
        sfv.host_reduce([1.0], "BAND")


def _torchdist(staging: sfv.SmFreeVoteStaging, pg) -> comm.TorchDist:
    # TorchDist's SM-free paths over one group's staging; __init__ needs Ray.
    td = comm.TorchDist.__new__(comm.TorchDist)
    td._cuda_obj_lock = threading.Lock()
    td._cuda_obj_sm_free = {pg: staging}
    td._cuda_obj_stream_ctx = contextlib.nullcontext
    return td


def _complex(rank: int) -> torch.Tensor:
    return torch.tensor([1 + 2j, -3 + 0.5j], dtype=torch.complex64) * (rank + 1)


@pytest.mark.parametrize("async_ops", [False, True], ids=["sync", "async"])
def test_torchdist_gathers_and_reductions_on_the_sm_free_transport(monkeypatch, async_ops):
    world, chunk = 3, 16  # pickles above 16 bytes take several rounds
    pg = _Group(world, 0)  # what the TorchDist paths read of a group: size()

    def body(rank, st):
        td = _torchdist(st, pg)
        # Conjugate (rank 0) and negative (the imaginary view of a conjugate) bits: the byte
        # view needs the logical values.
        z = _complex(rank)
        return [
            td._cuda_allgather_object(("a", rank), pg),
            td._cuda_allgather_object([], pg),
            td._cuda_allgather_object([] if rank == 1 else bytes(40 + rank), pg),
            td._cuda_gather_object(("g", rank), pg, 1),
            [t.tolist() for t in td._cuda_allgather_cpu_tensor(torch.tensor([rank, -rank]), pg)],
            [t.tolist() for t in td._cuda_allgather_cpu_tensor(torch.tensor([rank % 2 == 0]), pg)],
            td._cuda_allreduce_scalar(rank + 1, comm.ReduceOp.MAX, pg),
            td._cuda_allreduce_scalar(0.5, comm.ReduceOp.SUM, pg),
            [
                t.tolist()
                for t in td._cuda_allgather_cpu_tensor(torch.conj(z) if rank == 0 else z, pg)
            ],
            [t.tolist() for t in td._cuda_allgather_cpu_tensor(torch.conj(z).imag, pg)],
            [
                t.item()
                for t in td._cuda_allgather_cpu_tensor(
                    torch.arange(2, dtype=torch.int64)[::2] if rank == 0 else torch.tensor([rank]),
                    pg,
                )
            ],
        ]

    results, _ = _run(world, chunk, body, monkeypatch=monkeypatch, async_ops=async_ops)
    conj = [_complex(r).conj().resolve_conj() for r in range(world)]
    for rank, got in enumerate(results):
        assert got[0] == [("a", r) for r in range(world)]
        assert got[1] == [[] for _ in range(world)]
        assert got[2] == [[] if r == 1 else bytes(40 + r) for r in range(world)]
        assert got[3] == ([("g", r) for r in range(world)] if rank == 1 else None)
        assert got[4] == [[r, -r] for r in range(world)]
        assert got[5] == [[r % 2 == 0] for r in range(world)]
        assert got[6] == world and isinstance(got[6], int)
        assert got[7] == 1.5 and isinstance(got[7], float)
        assert got[8] == [conj[0].tolist()] + [_complex(r).tolist() for r in range(1, world)]
        assert got[10] == list(range(world))
        assert got[9] == [conj[r].imag.tolist() for r in range(world)]


def test_torchdist_refuses_a_foreign_reduce_op_on_the_sm_free_transport(monkeypatch):
    def body(rank, st):
        with pytest.raises(TypeError, match="expected tensorrt_llm ReduceOp"):
            pg = _Group(2, 0)
            _torchdist(st, pg)._cuda_allreduce_scalar(1, 3, pg)

    _run(2, 16, body, monkeypatch=monkeypatch)


@pytest.mark.parametrize("async_ops", [False, True], ids=["sync", "async"])
def test_torchdist_broadcasts_on_the_sm_free_transport(monkeypatch, async_ops):
    world, chunk = 3, 16  # a round carries 48 bytes
    pg = _Group(world, 0)  # what the TorchDist paths read of a group: size()
    payloads = [("small", 1), bytes(100), bytes(range(200))]

    def body(rank, st):
        td = _torchdist(st, pg)
        log = st._fabric.shared.log

        def rounds(call):
            before = len(_waits(log, rank))
            return call(), len(_waits(log, rank)) - before

        got = [
            td._cuda_broadcast_object(obj if rank == i % world else None, pg, i % world)
            for i, obj in enumerate(payloads)
        ]
        got.append(td._cuda_broadcast_object(None, pg, 2, allow_none=True))
        got.append(
            td._cuda_broadcast_object({"k": 1} if rank == 0 else None, pg, 0, allow_none=True)
        )
        # broadcast_or_none_with_header: the root's header comes back with the
        # object (or with None), and the other ranks' placeholders are ignored.
        # The header rides in the size round: nothing to send is one round.
        header = [7, -1] if rank == 1 else [0, 0]
        got.append(
            rounds(
                lambda: td._cuda_broadcast_object(
                    bytes(60) if rank == 1 else None, pg, 1, allow_none=True, header=header
                )
            )
        )
        got.append(
            rounds(lambda: td._cuda_broadcast_object(None, pg, 1, allow_none=True, header=header))
        )
        return got

    results, _ = _run(world, chunk, body, monkeypatch=monkeypatch, async_ops=async_ops)
    for got in results:
        assert got[:3] == payloads
        assert got[3] is None
        assert got[4] == {"k": 1}
        assert got[5] == (([7, -1], bytes(60)), 3)  # size round + two payload rounds
        assert got[6] == (([7, -1], None), 1)


@pytest.mark.parametrize("other", [251, 502])
def test_self_test_payload_encodes_writer_and_sequence(other):
    original = sfv._test_bytes(512, 1, 0, 2)
    assert not torch.equal(original, sfv._test_bytes(512, 1, other, 2))
    assert not torch.equal(original, sfv._test_bytes(512, 1 + other, 0, 2))


@pytest.mark.parametrize(
    "access", [(False, True, True), (True, False, True), (True, True, False), None]
)
def test_world_requires_all_directed_links(access):
    a = ("host", "a", {"b": (True, True, True)})
    b = ("host", "b", {"a": (True, True, True)})
    assert sfv.topology_problem([a, b]) is None
    assert sfv.topology_problem([a, ("other", *b[1:])])
    assert sfv.topology_problem([a, a])
    assert sfv.topology_problem([a, ("host", "b", {"a": access})])


@pytest.mark.parametrize("bases", [[1, 0], [1], [1, 2, 3]])
def test_invalid_mapping_is_rejected_before_offset(bases):
    fabric = sfv._CudaFabric.__new__(sfv._CudaFabric)
    fabric._symm_mem = Mock()
    fabric._symm_mem.rendezvous.return_value.buffer_ptrs = bases
    fabric._buf, fabric._group_name, fabric.rank, fabric.size = object(), "tp", 0, 2
    with pytest.raises(ValueError, match="non-null"):
        fabric.connect()


def test_synchronous_launch_refused_before_cuda(monkeypatch):
    monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", "1")
    assert "CUDA_LAUNCH_BLOCKING" in sfv.SmFreeVoteStaging.local_problem(None)


@pytest.mark.parametrize("multicast", [False, True])
@pytest.mark.parametrize("mine", [0, 7, 49])
def test_send_only_gather_returns_before_destination(multicast, mine):
    release = threading.Event()

    def body(rank, staging):
        staging.issuer = sfv.VoteIssuer()
        if rank:
            staging.allgather_bytes(_payload(rank, mine) if mine else None, mine, 65, False)
            release.set()
        else:
            assert release.wait(5)
            return staging.allgather_bytes(_payload(rank, 65), 65, 65)

    results, logs = _run(2, 8, body, multicast=multicast, async_ops=True)
    assert torch.equal(results[0][65 : 65 + mine], _payload(1, mine))
    assert sum(n for name, n in logs[1] if name == "put") == mine
    assert len(_waits(logs, 1)) == 9


def test_issuer_latches_first_error_and_rejects_later_calls():
    fabric = _RankFabric(_SharedFabric(2, 192, False), 0)
    staging = sfv.SmFreeVoteStaging(_Group(2, 0), None, chunk_bytes=16, fabric=fabric)
    staging.issuer = sfv.VoteIssuer()
    fabric.fail_put_words = 1
    staging.broadcast_bytes(b"x", 0)
    with pytest.raises(RuntimeError):
        staging.issuer.drain()
    with pytest.raises(RuntimeError, match="broadcast_bytes failed"):
        staging.allgather_words(0, torch.int64)
    assert staging._seq == 1


def test_pp_header_stays_on_cpu_and_payload_uses_global_subgroup_source(monkeypatch):
    td = object.__new__(comm.TorchDist)
    pg = Mock()
    td.mapping = SimpleNamespace(tp_size=2, cp_size=1, tp_group_pg=pg)
    td._cuda_obj_sm_free = {pg: Mock()}
    td._cuda_obj_pg = Mock(return_value=pg)
    td._cuda_broadcast_object = Mock(return_value=["payload"])
    header = Mock()
    monkeypatch.setattr(comm.dist, "broadcast_object_list", header)
    monkeypatch.setattr(comm.dist, "get_global_rank", lambda group, rank: rank + 4)
    assert td.tp_cp_broadcast_int64([1]).tolist() == [1]
    header.assert_called_once_with([[1]], group_src=0, group=pg, device=torch.device("cpu"))
    td._cuda_obj_pg.assert_not_called()
    assert td.tp_cp_broadcast([], root=0) == ["payload"]
    td._cuda_broadcast_object.assert_called_once_with([], pg, 4)


def test_parked_header_timeout_begins_at_root_handoff(monkeypatch):
    td = object.__new__(comm.TorchDist)
    td._header_started = None
    td._cuda_obj_sm_free = {}
    td.drain_votes = Mock()
    td._cpu_vote_group = Mock()
    monkeypatch.setattr(comm.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(comm.dist, "barrier", Mock())
    clock = Mock(return_value=1510.0)
    monkeypatch.setattr(comm, "time", SimpleNamespace(monotonic=clock))
    assert td.sm_free_vote_failure(300) is None
    with td.request_header():
        assert td.sm_free_vote_failure(300) is None
        clock.return_value += 301
        assert "handoff stalled" in td.sm_free_vote_failure(300)
    assert td.sm_free_vote_failure(300) is None


def test_only_confirmed_round_progress_renews_deadline(monkeypatch):
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(sfv, "time", SimpleNamespace(monotonic=clock))
    staging = sfv.SmFreeVoteStaging(
        _Group(2, 0), None, chunk_bytes=16, fabric=_RankFabric(_SharedFabric(2, 192, False), 0)
    )
    staging._live_call = (0, None)
    staging.issuer = Mock()
    pending = Mock()
    pending.query.return_value = False
    staging._fabric.fence = Mock(return_value=pending)
    clock.return_value = 290
    staging._fence()
    clock.return_value = 301
    assert "stalled" in staging.live_failure(300)
    staging._host_buffers_free()
    pending.synchronize.assert_called_once()
    clock.return_value = 510
    staging._fence()
    assert staging.live_failure(300) is None
    clock.return_value = 602
    assert "stalled" in staging.live_failure(300)
