# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for remote followers: the ones that read their own socket (remote_wake), and the ones on
NIQL's endpoints (remote_wake.Channel over niql_remote), RDMA or TCP."""

import errno
import os
import queue
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

# _socket_paths_allowed and _own_retained_lists are autouse fixtures: importing them applies them here.
from _torch.pyexecutor.idle_notification_test_utils import (  # noqa: F401
    _RANK,
    _attached_group,
    _card,
    _check_queue_options,
    _described,
    _fake_mpi_world,
    _fake_zmq_queue,
    _FakeChannel,
    _FakeNiql,
    _FakeNodeGroup,
    _held_notice_group,
    _log_levels,
    _node_wake_or_skip,
    _own_retained_lists,
    _remote_executor,
    _remote_library_or_skip,
    _run_ranks,
    _socket_paths_allowed,
    _ThreadWorld,
    _topology,
    _use_fake_niql,
)

from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import IdleNotificationRuntime

pytestmark = pytest.mark.cpu_only


def _followers_line(info) -> str:
    """The last remote-followers summary that ``info`` (a patched ``logger.info``) logged.

    The leader logs its send after the summary, and that line depends on whether the
    helper has NIQL's wake group, so tests find the summary by its prefix.
    """
    lines = [
        call.args[0]
        for call in info.call_args_list
        if str(call.args[0]).startswith("MPI idle notification remote followers:")
    ]
    return lines[-1]


@pytest.mark.parametrize("epoch", [0, 1, 2**32 - 1, 2**32, 2**32 + 7])
@pytest.mark.parametrize("ready", [False, True])
def test_remote_notices_round_trip(epoch, ready) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    key = remote_wake.new_key()
    for count in (None, 0, 1, runtime.NODE_NOTICE_MAX_COUNT):
        data = remote_wake.seal(key, remote_wake.notice_record(epoch, ready, count))
        assert len(data) == remote_wake.NOTICE_BYTES
        assert remote_wake.open_notice(key, data, epoch) == (epoch, ready, count)
    # Epochs 2**32 apart share the field; only one notice is outstanding at a time.
    data = remote_wake.seal(key, remote_wake.notice_record(epoch, ready, 7))
    assert remote_wake.open_notice(key, data, epoch + 2**32) == (epoch + 2**32, ready, 7)
    with pytest.raises(ValueError, match="does not fit"):
        remote_wake.notice_record(epoch, ready, 2**32 - 1)


def test_a_deadline_converts_to_niqls_clock_by_itself(monkeypatch) -> None:
    """``_deadline_ns`` reads no clock: a delay between two reads cannot move the deadline, and a
    passed deadline stays in the past, never NIQL's no-wait 0. Fail-before: the clock read after
    a stall pushed the deadline out by the stall."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    # A thread stalled for a quarter second between the two reads the old conversion made.
    stalled = SimpleNamespace(monotonic=lambda: 100.0, monotonic_ns=lambda: 100_250_000_000)
    monkeypatch.setattr(remote_wake, "time", stalled)
    assert remote_wake._deadline_ns(100.5) == 100_500_000_000
    assert remote_wake._deadline_ns(-1.0) == 1


@pytest.mark.parametrize(
    "case", ["mac", "record", "key", "short", "long", "magic", "pad", "ready", "epoch"]
)
def test_remote_notices_are_authenticated_before_they_are_read(case) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    key = remote_wake.new_key()
    record = remote_wake.notice_record(3, True, 2)
    data = remote_wake.seal(key, record)
    epoch = 3
    error, match = ValueError, "Invalid idle-request notification"
    if case == "mac":
        data = data[:-1] + bytes([data[-1] ^ 1])
        error, match = RuntimeError, "HMAC verification failed"
    elif case == "record":
        data = bytes([data[0] ^ 1]) + data[1:]
        error, match = RuntimeError, "HMAC verification failed"
    elif case == "key":
        key = remote_wake.new_key()
        error, match = RuntimeError, "HMAC verification failed"
    elif case == "short":
        data = data[:-1]
    elif case == "long":
        data += b"\0"
    elif case == "magic":
        data = remote_wake.seal(key, b"XXXX" + record[4:])
    elif case == "pad":
        data = remote_wake.seal(key, record[:9] + b"\0\0\1" + record[12:])
    elif case == "ready":
        data = remote_wake.seal(key, record[:8] + b"\2" + record[9:])
    elif case == "epoch":
        epoch = 4
        match = "Out-of-order"
    with pytest.raises(error, match=match):
        remote_wake.open_notice(key, data, epoch)


@pytest.mark.parametrize("size", [2, 4])
def test_remote_followers_read_their_own_tcp_channel(monkeypatch, size) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    # Every follower is on another node; no ZeroMqQueue may be created.
    _fake_zmq_queue(monkeypatch, Mock(side_effect=AssertionError("ZeroMqQueue used")))
    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    world = _ThreadWorld(size)
    tiers = [runtime.WakeTier.REMOTE] * size
    requests = [["first"], ["second", "third"]]

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "127.0.0.1" if rank else None, tiers, None, remote=("tcp",)
        )
        executor = _remote_executor(rank)
        seen = []
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            for batch in requests:
                seen.append(
                    notification.count(
                        rank,
                        [],
                        lambda count: comm.bcast(count),
                        (lambda b=batch: b) if rank == 0 else None,
                    )
                )
        return worker.remote_transport, seen

    results = _run_ranks(size, run)
    assert all(transport == "tcp" for transport, _ in results)
    assert results[0][1] == [(["first"], 1), (["second", "third"], 2)]
    for _, seen in results[1:]:
        assert seen == [([], 1), ([], 2)]
    # Setup: offers, whom the leader connects to, the followers' blobs, the leader's, the connect
    # and hello outcomes; then the two count broadcasts.
    setup = ["gather", "bcast", "gather", "scatter", "allgather", "allgather"]
    assert all(kinds == setup + ["bcast", "bcast"] for kinds in world.kinds)
    # Each follower listens on its address; without a card, the leader's source is the main table's.
    tcp = fabric.tcp_domains
    assert sorted(domain.address for domain in tcp if domain.rank) == ["127.0.0.1"] * (size - 1)
    assert [domain.address for domain in tcp if domain.rank == 0] == [None]
    assert all(channel.closed for channel in fabric.channels)


@pytest.mark.parametrize("completed", [True, False])
def test_last_notice_reaches_a_remote_follower_after_the_leader_closes(
    monkeypatch, completed
) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    world = _ThreadWorld(2)
    tiers = [runtime.WakeTier.REMOTE] * 2
    leader_closed = threading.Event()
    receive = _FakeChannel.receive

    def receive_after_close(self, deadline=None):
        # Past the setup's hello, the follower reads only after the leader's worker closed.
        if leader_closed.wait(0) or deadline is None:
            assert leader_closed.wait(5)
        return receive(self, deadline)

    monkeypatch.setattr(_FakeChannel, "receive", receive_after_close)

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "127.0.0.1" if rank else None, tiers, None, remote=("tcp",)
        )
        executor = _remote_executor(rank, completed)
        result = None
        try:
            with worker.worker(executor):
                notification = executor.request_broadcaster.idle_notification
                result = notification.count(
                    rank,
                    [],
                    lambda count: comm.bcast(count),
                    (lambda: ["shutdown"]) if rank == 0 else None,
                )
                if rank == 1:
                    # The leader has closed: the next wait ends instead of blocking.
                    with pytest.raises(ConnectionResetError):
                        notification.count(1, [], lambda count: -1, None)
        finally:
            if rank == 0:
                leader_closed.set()
        return result

    leader, follower = _run_ranks(2, run)
    # The notice is never dropped: a TCP channel's close hands it to the kernel,
    # which delivers it after the close, whether or not the loop completed.
    assert leader == (["shutdown"], 1)
    assert follower == ([], 1)


@pytest.mark.parametrize("completed", [True, False])
@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("impl", ["python", "native"])
def test_last_notice_reaches_a_same_node_follower_after_the_leader_closes(
    monkeypatch, impl, remote, completed
) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    _node_wake_or_skip(impl)
    # Rank 1 shares the leader's node; with ``remote``, rank 2 is on another node.
    tiers = [runtime.WakeTier.REMOTE, runtime.WakeTier.NODE]
    if remote:
        tiers.append(runtime.WakeTier.REMOTE)
    world = _ThreadWorld(len(tiers))
    leader_closed = threading.Event()
    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    receive = _FakeChannel.receive

    def receive_after_close(self, deadline=None):
        # Past the setup's hello, rank 2 reads only after the leader's worker closed.
        if leader_closed.wait(0) or deadline is None:
            assert leader_closed.wait(5)
        return receive(self, deadline)

    monkeypatch.setattr(_FakeChannel, "receive", receive_after_close)
    group, attached = _attached_group(impl)

    class ReadAfterClose:
        """Rank 1's node wake group; it reads only after the leader's worker has closed it."""

        def wait(self, last: int) -> int:
            assert leader_closed.wait(5)
            return attached.wait(last, timeout=5)

        def close(self) -> None:
            attached.close()

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        node_group = {0: group, 1: ReadAfterClose()}.get(rank)
        worker = IdleNotificationRuntime(
            comm, "127.0.0.1" if rank == 2 else None, tiers, node_group, remote=("tcp",)
        )
        executor = _remote_executor(rank, completed)
        result = None
        try:
            with worker.worker(executor):
                notification = executor.request_broadcaster.idle_notification
                result = notification.count(
                    rank,
                    [],
                    lambda count: comm.bcast(count),
                    (lambda: ["shutdown"]) if rank == 0 else None,
                )
                if rank != 0:
                    # Nothing is left to read: the next wait ends instead of blocking.
                    with pytest.raises(ConnectionError):
                        notification.count(rank, [], lambda count: -1, None)
        finally:
            if rank == 0:
                leader_closed.set()
        return result

    try:
        results = _run_ranks(len(tiers), run)
    finally:
        group.close()
        attached.close()
    # The leader's worker closed the group right after its last notice and
    # before rank 1 read it; the notice, which carries the count, still arrives.
    assert results == [(["shutdown"], 1)] + [([], 1)] * (len(tiers) - 1)
    setup = (
        ["gather", "bcast", "gather", "scatter", "allgather", "allgather"] if remote else ["gather"]
    )
    assert world.kinds == [setup + ["bcast"]] * len(tiers)


def test_zeromq_queue_screens_the_leaders_route_before_any_queue_opens(monkeypatch) -> None:
    """ZeroMqQueue's leader dials each remote follower by the main table, so the fallback
    screens that route as the TCP path does. A refused route leaves every rank on the
    existing wait before any queue opens. Fail-before: the leader dialled it unscreened."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    _fake_zmq_queue(monkeypatch, Mock(side_effect=AssertionError("ZeroMqQueue used")))
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    screened = []

    def egress(peer, local=None, allow_frontend=False, *args, **kwargs):
        screened.append((peer, local, allow_frontend))
        return "default-route on front0" if peer == "127.0.0.3" else None

    monkeypatch.setattr(runtime.remote_wake, "refused_egress", egress)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    addresses = [None, "127.0.0.2", "127.0.0.3"]

    def run(rank):
        _RANK.value = rank
        executor = _remote_executor(rank)
        # ZeroMqQueue alone (TLLM_MPI_IDLE_NOTIFICATION_REMOTE=zmq): no TCP setup screens first.
        worker = IdleNotificationRuntime(world.comm(rank), addresses[rank], tiers, None, remote=())
        with worker.worker(executor):
            installed = executor.request_broadcaster.idle_notification
        return worker.remote_transport, installed, executor._idle_notification_runtime

    assert _run_ranks(3, run) == [(None, None, None)] * 3
    assert screened == [("127.0.0.2", None, False), ("127.0.0.3", None, False)]
    line = (
        "MPI idle notification inactive (auto): remote follower 2 has no socket path for "
        "ZeroMqQueue (the leader's path to it is a never path: default-route on front0); "
        "keeping existing wait"
    )
    assert [call.args[0] for call in info.call_args_list].count(line) == 3


def test_zeromq_queue_screens_the_leaders_dial_by_the_port_the_queue_took(monkeypatch) -> None:
    """The early screen runs before a follower binds its queue, so its route lookup carries no
    port, and a policy rule by destination port could still send the leader's dial out a never
    device. So the leader screens each queue again by the port it took, before it opens its own
    queue to it. Fail-before: the leader opened a queue to follower 2 and dialed it."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    boxes, made = {}, []
    _fake_zmq_queue(
        monkeypatch,
        lambda address, is_server, name, socket_options: _ThreadQueue(
            address, is_server, name, socket_options, boxes=boxes, made=made
        ),
    )
    monkeypatch.setattr(runtime, "_REMOTE_HELLO_S", 0.2)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    screened = []

    def egress(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        screened.append((peer, port))
        # Follower 2's queue took port 2 (_ThreadQueue's), which a rule sends out a storage port.
        return "storage on stor0" if port == 2 else None

    monkeypatch.setattr(runtime.remote_wake, "refused_egress", egress)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    addresses = [None, "127.0.0.2", "127.0.0.3"]

    def run(rank):
        _RANK.value = rank
        executor = _remote_executor(rank)
        worker = IdleNotificationRuntime(world.comm(rank), addresses[rank], tiers, None, remote=())
        with worker.worker(executor):
            installed = executor.request_broadcaster.idle_notification
        return worker.remote_transport, installed, executor._idle_notification_runtime

    assert _run_ranks(3, run) == [(None, None, None)] * 3
    assert screened == [("127.0.0.2", 0), ("127.0.0.3", 0), ("fake", 1), ("fake", 2)]
    # Both followers' queues and the leader's one to follower 1: none to follower 2, all closed.
    assert [queue.address[0] for queue in made].count("tcp://fake:2") == 1
    assert len(made) == 3 and all(queue.closed == 1 for queue in made)
    line = (
        "MPI idle notification inactive (auto): remote follower 2 has no socket path for "
        "ZeroMqQueue (the leader's path to it is a never path by the port it listens on "
        "(storage on stor0)); keeping existing wait"
    )
    assert [call.args[0] for call in info.call_args_list].count(line) == 3


class _ThreadQueue:
    """ZeroMqQueue between thread ranks: a server's address names its box (by its rank), and a
    client puts into that box unless ``lost`` names it. A server on a rank in ``refuse_bind``, or
    a client to an address in ``refuse_dial``, cannot open; a queue whose address is in
    ``fail_close`` raises from its close. ``made`` lists every queue that opened."""

    def __init__(
        self,
        address,
        is_server,
        name,
        socket_options,
        *,
        boxes,
        made,
        lost=(),
        refuse_bind=(),
        refuse_dial=(),
        fail_close=(),
    ):
        import zmq

        _check_queue_options(socket_options)
        if is_server and _RANK.value in refuse_bind:
            raise zmq.ZMQError(errno.EADDRNOTAVAIL)
        if not is_server and address[0] in refuse_dial:
            raise zmq.ZMQError(errno.EMFILE)
        self.address = (f"tcp://fake:{_RANK.value}", b"key") if is_server else address
        self._box = boxes.setdefault(self.address[0], queue.Queue())
        self._lost = not is_server and self.address[0] in lost
        self._fail_close = is_server and self.address[0] in fail_close
        self.socket = Mock()
        self.closed = 0
        made.append(self)

    def put(self, item) -> None:
        if not self._lost:
            self._box.put(item)

    def get(self, timeout=None):
        return self._box.get(timeout=5 if timeout is None else timeout)

    def close(self) -> None:
        import zmq

        self.closed += 1
        if self._fail_close:
            raise zmq.ZMQError(errno.ENOTSOCK)


@pytest.mark.parametrize("case", ["bind", "hello", "dial", "close"])
def test_a_zeromq_queue_that_is_not_proven_keeps_every_rank_on_the_existing_wait(
    monkeypatch, case
) -> None:
    """The leader's TCP connection to follower 1 is refused, so the group falls back to
    ZeroMqQueue. Then follower 2 cannot bind its queue ("bind"); the route that refused the TCP
    connection also loses the leader's hello to follower 1 ("hello"); or the leader cannot open its
    queue to follower 2 after its hello to follower 1 went out ("dial"). Every rank learns it
    before the group commits and keeps the existing wait, with the reason logged, and every queue
    that opened is closed. A queue that fails to close on the way ("close": follower 1's, after a
    lost hello) is logged, and the others still close and every rank's loop still starts.
    Fail-before: "bind" ended rank 2's worker before the endpoint gather, where the other ranks
    waited; "hello" installed a queue that no notice could reach; "dial" ended the leader's worker
    before the vote, where the followers waited; "close" ended follower 1's worker before its
    loop."""
    import zmq

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    boxes, made = {}, []
    _fake_zmq_queue(
        monkeypatch,
        lambda address, is_server, name, socket_options: _ThreadQueue(
            address,
            is_server,
            name,
            socket_options,
            boxes=boxes,
            made=made,
            lost=("tcp://fake:1",) if case in ("hello", "close") else (),
            refuse_bind=(2,) if case == "bind" else (),
            refuse_dial=("tcp://fake:2",) if case == "dial" else (),
            fail_close=("tcp://fake:1",) if case == "close" else (),
        ),
    )
    monkeypatch.setattr(runtime, "_REMOTE_SETUP_S", 1.0)
    # A hello that never comes ends a follower's wait at this bound. Where every hello is sent,
    # the follower's get returns at the leader's put, and the default bound only protects.
    if case != "bind":
        monkeypatch.setattr(runtime, "_REMOTE_HELLO_S", 0.2)
    info, warning = Mock(), Mock()
    monkeypatch.setattr(logger, "info", info)
    monkeypatch.setattr(logger, "warning", warning)
    _use_fake_niql(monkeypatch, _FakeNiql(tcp_unreached=(1,)))
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    addresses = [None, "127.0.0.1", "127.0.0.1"]

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank), addresses[rank], tiers, None, remote=("tcp",)
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            installed = executor.request_broadcaster.idle_notification
        return worker.remote_transport, installed, executor._idle_notification_runtime

    assert _run_ranks(3, run) == [(None, None, None)] * 3
    # Each follower's queue that bound and the leader's dials that opened, all closed once.
    assert len(made) == {"bind": 2, "hello": 4, "dial": 3, "close": 4}[case]
    assert all(queue.closed == 1 for queue in made)
    reason = {
        "bind": (
            f"remote follower 2 cannot bind its ZeroMqQueue ({zmq.ZMQError(errno.EADDRNOTAVAIL)})"
        ),
        "hello": "remote follower 1 got no ZeroMqQueue hello within 0.2 s",
        "dial": (
            f"the leader cannot open a queue to remote follower 2 ({zmq.ZMQError(errno.EMFILE)})"
        ),
        "close": "remote follower 1 got no ZeroMqQueue hello within 0.2 s",
    }[case]
    line = f"MPI idle notification inactive (auto): {reason}; keeping existing wait"
    assert [call.args[0] for call in info.call_args_list].count(line) == 3
    assert [call.args[0] for call in warning.call_args_list] == (
        [f"MPI idle notification: a queue's close ({zmq.ZMQError(errno.ENOTSOCK)})"]
        if case == "close"
        else []
    )


def test_a_failed_key_draw_in_a_followers_zeromq_queue_keeps_every_rank_on_the_existing_wait(
    monkeypatch,
) -> None:
    """The leader's TCP connection to follower 1 is refused, so the group falls back to
    ZeroMqQueue, here the real class. A follower's queue draws its HMAC key (os.urandom) once it
    is bound, and the draw fails in follower 2's queue alone: the fallback votes on it as on a
    failed bind, so every rank makes the same collectives and keeps the existing wait, with the
    reason logged. Every other draw, the followers' TCP keys among them, reads as usual.
    Fail-before: the draw's OSError left follower 2's worker before the endpoint gather, where
    the other ranks waited for it."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.executor import ipc
    from tensorrt_llm.logger import logger

    construct, read, failed = ipc.ZeroMqQueue.__init__.__code__, os.urandom, []

    def urandom(size: int) -> bytes:
        # Only the draw that follower 2's ZeroMqQueue makes in its constructor fails.
        if getattr(_RANK, "value", None) == 2 and sys._getframe(1).f_code is construct:
            failed.append(size)
            raise OSError(errno.EMFILE, "Too many open files")
        return read(size)

    monkeypatch.setattr(os, "urandom", urandom)
    monkeypatch.setattr(runtime, "_REMOTE_SETUP_S", 1.0)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    _use_fake_niql(monkeypatch, _FakeNiql(tcp_unreached=(1,)))
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    addresses = [None, "127.0.0.1", "127.0.0.1"]

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank), addresses[rank], tiers, None, remote=("tcp",)
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            installed = executor.request_broadcaster.idle_notification
        return worker.remote_transport, installed, executor._idle_notification_runtime

    assert _run_ranks(3, run) == [(None, None, None)] * 3
    assert len(failed) == 1
    assert world.kinds[0] == world.kinds[1] == world.kinds[2]
    line = (
        "MPI idle notification inactive (auto): remote follower 2 cannot open its ZeroMqQueue "
        "(key: EMFILE); keeping existing wait"
    )
    assert [call.args[0] for call in info.call_args_list].count(line) == 3


@pytest.mark.parametrize("failure", ["listen", "connect"])
def test_one_remote_setup_failure_keeps_zeromq_queue_on_every_rank(monkeypatch, failure) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    boxes = {}
    made = []

    class Queue:
        """ZeroMqQueue between threads: a server's address names its box, by its rank."""

        def __init__(self, address, is_server, name, socket_options):
            _check_queue_options(socket_options)
            if is_server:
                self.address = (f"tcp://fake:{_RANK.value}", b"key")
                boxes[self.address[0]] = queue.Queue()
                self._box = boxes[self.address[0]]
            else:
                self._box = boxes[address[0]]
            self.socket = Mock()
            made.append(is_server)

        def put(self, notice) -> None:
            self._box.put(notice)

        def get(self, timeout=None):
            return self._box.get(timeout=5 if timeout is None else timeout)

        def close(self) -> None:
            pass

    _fake_zmq_queue(monkeypatch, Queue)
    monkeypatch.setattr(runtime, "_REMOTE_SETUP_S", 1.0)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    addresses = ["", "127.0.0.1", "127.0.0.1"]
    if failure == "listen":
        # NIQL's own listen fails (its pin's device is gone) on an address that ZeroMQ, which
        # binds by address alone, can still bind: 127.0.0.2 is this host's, as all of 127/8 is.
        addresses[2] = "127.0.0.2"
        fabric = _FakeNiql(tcp_refused={"127.0.0.2": OSError(errno.ENODEV, "no such device")})
    else:
        fabric = _FakeNiql(tcp_unreached=(1,))  # the leader's connection to rank 1 is refused
    _use_fake_niql(monkeypatch, fabric)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, addresses[rank] or None, tiers, None, remote=("tcp",)
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            result = notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, result

    results = _run_ranks(3, run)
    assert [transport for transport, _ in results] == ["zmq"] * 3
    assert [result for _, result in results] == [(["request"], 1), ([], 1), ([], 1)]
    assert made.count(True) == 2 and made.count(False) == 2
    message = info.call_args_list[-1].args[0]
    # Every follower's transport and why; the leader's reason where both sides failed.
    expected = (
        "zmq 2 (rank 2 has no tcp path); rank 1: zmq (the group's fallback); "
        "rank 2: zmq (tcp: listen: ENODEV)"
        if failure == "listen"
        else "zmq 2 (rank 1 has no tcp path); rank 1: zmq (tcp: connect: ECONNREFUSED); "
        "rank 2: zmq (the group's fallback)"
    )
    assert message == f"MPI idle notification remote followers: {expected}"


def test_a_failed_close_of_a_discarded_link_still_reaches_the_zeromq_fallback(monkeypatch) -> None:
    """Followers 1 and 2 have TCP and follower 3 has none, so every rank discards its links and the
    group falls back to ZeroMqQueue. The leader's first close fails: it is logged, the other link
    still closes, and every rank reaches the fallback together. Fail-before: the close's OSError
    left the leader's setup, its other link open, while the followers waited in the fallback's
    first collective."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    boxes = {}

    class Queue:
        """ZeroMqQueue between threads: a server's address names its box, by its rank."""

        def __init__(self, address, is_server, name, socket_options):
            _check_queue_options(socket_options)
            if is_server:
                self.address = (f"tcp://fake:{_RANK.value}", b"key")
                boxes[self.address[0]] = queue.Queue()
            self._box = boxes[self.address[0] if is_server else address[0]]
            self.socket = Mock()

        def put(self, notice) -> None:
            self._box.put(notice)

        def get(self, timeout=None):
            return self._box.get(timeout=5 if timeout is None else timeout)

        def close(self) -> None:
            pass

    _fake_zmq_queue(monkeypatch, Queue)
    monkeypatch.setattr(runtime, "_REMOTE_SETUP_S", 1.0)
    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    fabric = _FakeNiql(
        # NIQL's own listen fails on an address that ZeroMQ can still bind.
        tcp_refused={"127.0.0.2": OSError(errno.ENODEV, "no such device")},
        close_fails={0: OSError(errno.EIO, "the socket's close failed")},
    )
    _use_fake_niql(monkeypatch, fabric)
    addresses = [None, "127.0.0.1", "127.0.0.1", "127.0.0.2"]
    world = _ThreadWorld(4)
    tiers = [runtime.WakeTier.REMOTE] * 4

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(comm, addresses[rank], tiers, None, remote=("tcp",))
        executor = _remote_executor(rank)
        with worker.worker(executor):
            result = executor.request_broadcaster.idle_notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, result

    results = _run_ranks(4, run)
    assert [transport for transport, _ in results] == ["zmq"] * 4
    assert [result for _, result in results] == [(["request"], 1)] + [([], 1)] * 3
    assert len(fabric.channels) == 4 and all(channel.closed for channel in fabric.channels)
    assert [
        call.args[0] for call in warning.call_args_list if "a link's close" in call.args[0]
    ] == ["MPI idle notification: a link's close ([Errno 5] the socket's close failed)"]


@pytest.mark.parametrize(
    "values,expected",
    [
        (["auto", "auto"], ("rdma", "tcp")),
        (["auto", "rdma"], ("rdma",)),
        (["auto", "tcp"], ("tcp",)),
        (["rdma", "tcp"], ()),
        (["tcp", "zmq"], ()),
        (["zmq", "zmq"], ()),
    ],
)
def test_each_rank_can_only_narrow_the_remote_transports(values, expected) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    assert runtime._remote_candidates(values) == expected


@pytest.mark.parametrize("value", ["", "rdma0", "socket", "0"])
def test_invalid_remote_transport_is_rejected_on_every_rank(monkeypatch, value) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm, _ = _fake_mpi_world(monkeypatch, 0, [["auto", "auto"], ["auto", value]])

    with pytest.raises(ValueError, match="remote transport must be"):
        runtime.prepare_idle_notification(executor)
    comm.Dup.assert_not_called()


def test_remote_zmq_selection_keeps_zeromq_queue(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    monkeypatch.setattr(
        remote_wake, "TcpDomain", Mock(side_effect=AssertionError("a TCP channel used"))
    )
    endpoint = ("tcp://192.0.2.2:1234", b"key")
    puts = []

    class Queue:
        def __init__(self, address, is_server, name, socket_options):
            assert not is_server and address == endpoint
            _check_queue_options(socket_options)
            self.socket = Mock()

        def put(self, notice) -> None:
            puts.append(notice)

        def close(self) -> None:
            pass

    _fake_zmq_queue(monkeypatch, Queue)
    comm = SimpleNamespace(
        allgather=Mock(return_value=[None, None]),
        gather=Mock(side_effect=[[None, "192.0.2.2"], [None, endpoint]]),
        bcast=lambda value, root=0: value,
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(return_value=True))),
        Free=Mock(),
    )
    worker = IdleNotificationRuntime(comm, None, [runtime.WakeTier.REMOTE] * 2, None, remote=())
    executor = _remote_executor(0)
    with worker.worker(executor):
        notification = executor.request_broadcaster.idle_notification
        notification.count(0, [], Mock(side_effect=[-1]), lambda: ["request"])
    assert worker.remote_transport == "zmq"
    assert puts == [runtime._ZMQ_HELLO, (0, True, 1)]


@pytest.mark.parametrize("size", [2, 4])
def test_remote_followers_prefer_rdma(monkeypatch, size) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(
        remote_wake, "TcpDomain", Mock(side_effect=AssertionError("a TCP channel used"))
    )
    world = _ThreadWorld(size)
    tiers = [runtime.WakeTier.REMOTE] * size

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "192.0.2.1" if rank else None, tiers, None, remote=("rdma", "tcp")
        )
        executor = _remote_executor(rank)
        seen = []
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            for batch in (["first"], ["second", "third"]):
                seen.append(
                    notification.count(
                        rank,
                        [],
                        lambda count: comm.bcast(count),
                        (lambda b=batch: b) if rank == 0 else None,
                    )
                )
        return worker.remote_transport, worker.remote_info, seen

    results = _run_ranks(size, run)
    assert {transport for transport, _, _ in results} == {"rdma"}
    assert results[0][1] is None
    assert all(info["park_cpu"] == 3 for _, info, _ in results[1:])
    assert results[0][2] == [(["first"], 1), (["second", "third"], 2)]
    assert all(seen == [([], 1), ([], 2)] for _, _, seen in results[1:])
    # Setup: offers, peer blobs, connect outcomes, hello outcomes; then the
    # counts, and the completed loop's meeting before any rank closes.
    expected = ["gather", "scatter", "allgather", "allgather", "bcast", "bcast", "ibarrier"]
    assert all(kinds == expected for kinds in world.kinds)
    assert all(channel.closed for channel in fabric.channels)
    # No rank frees the group's communicator at teardown.
    assert fabric.peer_dead == 0 and world.freed == [False] * size


def test_each_ranks_card_line_is_at_debug_and_rank_zeros_group_line_at_info(monkeypatch) -> None:
    """Every rank's card line, its descriptor, is at DEBUG; rank zero's line about its remote
    followers, the group's summary, stays at INFO."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    found = remote_wake.Topology(
        numa=0,
        gpu=None,
        cards=(_card("mlx5_0", tier=2),),
        choice=_card("mlx5_0", tier=2),
        why="ok",
        line="choice mlx5_0 (tier 2)",
    )
    monkeypatch.setattr(remote_wake, "topology", Mock(return_value=found))
    monkeypatch.setattr(
        remote_wake, "TcpDomain", Mock(side_effect=AssertionError("a TCP channel used"))
    )
    log = _log_levels(monkeypatch)
    world = _ThreadWorld(2)
    tiers = [runtime.WakeTier.REMOTE] * 2

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "192.0.2.1" if rank else None, tiers, None, remote=("rdma", "tcp")
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            executor.request_broadcaster.idle_notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport

    assert _run_ranks(2, run) == ["rdma", "rdma"]
    host = runtime.socket.gethostname().split(".")[0]
    assert sorted(
        (name, args[0]) for name, args, _ in log.mock_calls if "RDMA cards, rank" in str(args[0])
    ) == [
        (
            "debug",
            f"MPI idle notification RDMA cards, rank {rank} on {host}: choice mlx5_0 (tier 2)",
        )
        for rank in (0, 1)
    ]
    assert [
        name
        for name, args, _ in log.mock_calls
        if str(args[0]).startswith("MPI idle notification remote followers: rdma 1")
    ] == ["info"]


@pytest.mark.parametrize("failure", ["not-fabric", "hello"])
def test_a_follower_without_rdma_reads_its_own_socket_alone(monkeypatch, failure) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    fabric = _FakeNiql(
        reasons={2: "not-fabric"} if failure == "not-fabric" else None,
        undelivered=failure == "hello",
        hold=failure == "hello",
    )
    _use_fake_niql(monkeypatch, fabric)
    if failure == "hello":
        # Only this case waits out the hello's bound, since its RDMA hellos never come: keep the
        # bound short here alone, so that elsewhere a slow leader is not taken for a lost hello.
        monkeypatch.setattr(runtime, "_REMOTE_HELLO_S", 0.1)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "127.0.0.1" if rank else None, tiers, None, remote=("rdma", "tcp")
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            result = notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, result

    results = _run_ranks(3, run)
    assert [result for _, result in results] == [(["request"], 1), ([], 1), ([], 1)]
    assert all(channel.closed for channel in fabric.channels)
    if failure == "not-fabric":
        # Follower 1 keeps RDMA; only follower 2, with no fabric card, reads its socket.
        assert [transport for transport, _ in results] == ["rdma+tcp", "rdma", "tcp"]
        assert _followers_line(info) == (
            "MPI idle notification remote followers: rdma 1 (the leader sends from mlx5_0 (1)), "
            "tcp 1; rank 1: rdma on mlx5_0; rank 2: tcp (rdma: not-fabric: no fabric evidence "
            "found)"
        )
    else:
        # Neither hello arrives, so neither follower keeps RDMA.
        assert [transport for transport, _ in results] == ["tcp"] * 3
        assert _followers_line(info) == (
            "MPI idle notification remote followers: tcp 2; "
            "rank 1: tcp (rdma: hello not delivered); rank 2: tcp (rdma: hello not delivered)"
        )


def test_a_group_without_a_transport_for_a_follower_keeps_the_existing_wait(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    # Follower 1 has RDMA but no socket address; follower 2 has neither, so
    # ZeroMqQueue cannot carry the group either.
    fabric = _FakeNiql(reasons={2: "not-fabric"})
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(
        runtime.remote_wake, "TcpDomain", Mock(side_effect=AssertionError("a TCP channel used"))
    )
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    note = "peer-reachable local interface unavailable (no route)"

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank),
            None,
            tiers,
            None,
            remote=("rdma", "tcp"),
            address_note=note if rank else None,
            addressless=(1, 2),
        )
        executor = _remote_executor(rank)
        executor._idle_notification_runtime = worker
        with worker.worker(executor):
            seen = (
                executor.request_broadcaster.idle_notification,
                executor._idle_notification_runtime,
                worker.remote_transport,
            )
        return seen

    assert _run_ranks(3, run) == [(None, None, None)] * 3
    assert all(channel.closed for channel in fabric.channels)
    inactive = [call.args[0] for call in info.call_args_list if "inactive" in call.args[0]]
    assert (
        inactive
        == [
            "MPI idle notification inactive (auto): remote follower 2 has neither RDMA nor a socket "
            "(rdma: not-fabric: no fabric evidence found; "
            f"tcp: {note}), and follower 1 has no socket address for ZeroMqQueue; "
            "keeping existing wait"
        ]
        * 3
    )


@pytest.mark.parametrize("completed", [True, False])
def test_last_rdma_notice_is_flushed_before_its_queue_pair_closes(monkeypatch, completed) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    # The NIC finishes a send only when the leader flushes, and closing the
    # queue pair drops what it has not finished.
    fabric = _FakeNiql(hold=True)
    _use_fake_niql(monkeypatch, fabric)
    follower = fabric.channel(fabric.domain(None, receiver=True), receive=True)
    key = remote_wake.new_key()
    comm = SimpleNamespace(
        gather=Mock(return_value=[None, (follower.blob(), key, "mlx5_0", 1, "ib", "", 1)]),
        scatter=Mock(return_value=None),
        allgather=Mock(return_value=[(None, {}), (None, {})]),
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(return_value=True))),
        Free=Mock(),
    )
    executor = _remote_executor(0, completed=False)
    tiers = [runtime.WakeTier.REMOTE] * 2

    with IdleNotificationRuntime(comm, None, tiers, None, remote=("rdma",)).worker(executor):
        notification = executor.request_broadcaster.idle_notification
        notification.count(0, [], Mock(side_effect=[-1]), lambda: ["shutdown"])
        executor._event_loop_completed = completed

    delivered = []
    while not follower.box.empty():
        delivered.append(follower.box.get())
    remote_wake.open_hello(key, delivered.pop(0))
    # Only a failed loop may drop the last notice; a completed one delivers it.
    assert [remote_wake.open_notice(key, data, 0) for data in delivered] == (
        [(0, True, 1)] if completed else []
    )
    leader = fabric.channels[1]
    assert leader.closed and leader.flushes == (2 if completed else 1)
    assert comm.Ibarrier.call_count == int(completed)
    comm.Free.assert_not_called()


@pytest.mark.parametrize("size", [2, 4])
def test_a_completed_rdma_group_closes_only_after_the_leaders_flush(monkeypatch, size) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    # A follower that closes its queue pair while the leader's last flush is
    # under way fails that flush. Here the leader's flush waits until each
    # follower has either closed or reached the ranks' meeting.
    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    world = _ThreadWorld(size)
    tiers = [runtime.WakeTier.REMOTE] * size
    ended = threading.Event()
    flush = _FakeChannel.flush

    def flush_when_followers_leave(self, deadline):
        if ended.is_set():
            followers = [channel.peer for channel in fabric.channels if not channel.domain.receiver]
            until = time.monotonic() + 10
            while not (
                all(follower.closed for follower in followers)
                or (world.arrived and world.arrived[0] == size - 1)
            ):
                assert time.monotonic() < until
                time.sleep(0.001)
        return flush(self, deadline)

    monkeypatch.setattr(_FakeChannel, "flush", flush_when_followers_leave)

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "192.0.2.1" if rank else None, tiers, None, remote=("rdma",)
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            result = executor.request_broadcaster.idle_notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["shutdown"]) if rank == 0 else None,
            )
            if rank == 0:
                ended.set()
        return result

    assert _run_ranks(size, run) == [(["shutdown"], 1)] + [([], 1)] * (size - 1)
    assert fabric.peer_dead == 0
    assert all(channel.closed for channel in fabric.channels)
    # No rank frees the group's communicator at teardown.
    assert world.freed == [False] * size


def test_ranks_stop_waiting_for_a_rank_whose_loop_failed(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(runtime, "_REMOTE_MEET_S", 0.2)
    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    # Rank 2 closes its queue pair only once the leader's last flush of its link has returned. A
    # flush that meets a closed peer fails even for a delivered notice, as NIQL's flush marker
    # does, and the leader then rightly fails its loop: that is another test's case.
    leader_done, flushed = threading.Event(), threading.Event()
    flush, close = _FakeChannel.flush, _FakeChannel.close

    def flush_then_release_rank_2(self, deadline):
        confirmed = flush(self, deadline)
        if leader_done.is_set() and self.peer is not None and self.peer.rank == 2:
            flushed.set()
        return confirmed

    def close_after_the_leaders_flush(self):
        if self.rank == 2:
            assert flushed.wait(10), "the leader's last flush of rank 2's link never returned"
        close(self)

    monkeypatch.setattr(_FakeChannel, "flush", flush_then_release_rank_2)
    monkeypatch.setattr(_FakeChannel, "close", close_after_the_leaders_flush)
    # Each meeting's time left at its start, by rank.
    meet, left = runtime._meet, {}

    def timed_meet(comm, until):
        left[_RANK.value] = until - time.monotonic()
        return meet(comm, until)

    monkeypatch.setattr(runtime, "_meet", timed_meet)

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "192.0.2.1" if rank else None, tiers, None, remote=("rdma",)
        )
        # Follower 2's loop fails after the last notice; the others complete.
        executor = _remote_executor(rank, completed=rank != 2)
        with worker.worker(executor):
            executor.request_broadcaster.idle_notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["shutdown"]) if rank == 0 else None,
            )
            if rank == 0:
                leader_done.set()
            ended = time.monotonic()
        return time.monotonic() - ended

    waits = _run_ranks(3, run)
    # The failed rank closes without the meeting: its last collective is the notice's bcast.
    # The others close once the bound passes and log it; no rank frees the communicator.
    assert [kinds[-1] for kinds in world.kinds] == ["ibarrier", "ibarrier", "bcast"]
    assert world.freed == [False, False, False]
    assert all(channel.closed for channel in fabric.channels)
    assert fabric.peer_dead == 0
    assert waits[0] >= 0.2 and waits[1] >= 0.2
    # Only the two ranks that meet call the meeting, each with no more than the bound left.
    assert sorted(left) == [0, 1] and all(bound <= 0.2 for bound in left.values())
    assert len(runtime._UNMET_MEETINGS) == 2
    assert [call.args[0] for call in warning.call_args_list] == [
        "MPI idle notification: not every rank reached teardown within 0.2 s; "
        "closing without waiting further"
    ] * 2


def test_a_meeting_returns_at_the_first_reading_at_or_past_its_deadline(monkeypatch) -> None:
    """_meet tests its barrier between sleeps and, on a test clock, returns the barrier's request at
    the first reading at or past its deadline: no sleep after it. A meeting that waited past its
    deadline, or doubled it, would read the clock later."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    now, sleeps = [100.0], []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    monkeypatch.setattr(runtime, "_REMOTE_MEET_POLL_S", 0.25)  # exact in binary: no rounding
    request = Mock()
    request.Test.return_value = False
    comm = Mock()
    comm.Ibarrier.return_value = request
    assert runtime._meet(comm, 101.25) is request
    assert now[0] == 101.25 and sleeps == [0.25] * 5 and request.Test.call_count == 6


@pytest.mark.parametrize("confirmed, met", [(False, False), (False, True), (True, False)])
def test_a_leader_that_cannot_confirm_its_last_notices_fails_only_if_a_rank_is_missing(
    monkeypatch, confirmed, met
) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake
    from tensorrt_llm.logger import logger

    # The NIC finishes a send only when the leader flushes. At shutdown the
    # leader's last flush is confirmed or not, and the ranks' meeting completes
    # or a rank never arrives.
    fabric = _FakeNiql(hold=True)
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(runtime, "_REMOTE_MEET_S", 0.05)
    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    follower = fabric.channel(fabric.domain(None, receiver=True), receive=True)
    key = remote_wake.new_key()
    comm = SimpleNamespace(
        gather=Mock(return_value=[None, (follower.blob(), key, "mlx5_0", 1, "ib", "", 1)]),
        scatter=Mock(return_value=None),
        allgather=Mock(return_value=[(None, {}), (None, {})]),
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(return_value=met))),
        Free=Mock(),
    )
    executor = _remote_executor(0, completed=False)
    tiers = [runtime.WakeTier.REMOTE] * 2

    def serve() -> None:
        with IdleNotificationRuntime(comm, None, tiers, None, remote=("rdma",)).worker(executor):
            notification = executor.request_broadcaster.idle_notification
            notification.count(0, [], Mock(side_effect=[-1]), lambda: ["shutdown"])
            fabric.undelivered = not confirmed
            executor._event_loop_completed = True

    if confirmed or met:
        serve()
    else:
        # Follower 1 may still be waiting for the shutdown notice.
        with pytest.raises(runtime.IdleNotificationUndelivered, match=r"followers \[1\]"):
            serve()
    assert fabric.channels[1].closed
    # No teardown frees the group's communicator, met or not.
    comm.Free.assert_not_called()
    assert len(runtime._UNMET_MEETINGS) == int(not met)
    assert [call.args[0] for call in warning.call_args_list if "teardown" in call.args[0]] == (
        []
        if met
        else [
            "MPI idle notification: not every rank reached teardown within 0.05 s; "
            "closing without waiting further"
        ]
    )


@pytest.mark.parametrize("notice", ["noticed", "fenced", "no_notice"])
def test_an_rdma_follower_that_closed_first_ends_the_world_only_after_an_unfenced_notice(
    monkeypatch, notice
) -> None:
    """A follower whose teardown meeting timed out closes its queue pair before the leader's last
    flush, and the leader's meeting misses it too. NIQL's flush puts a marker behind the last send,
    which fails once the peer has closed, so it cannot confirm even a delivered notice. That ends
    the world only where the follower may still wait for a notice: one went out after the last idle
    vote ("noticed": the one that carries the shutdown request). After a notice that a later vote
    fenced ("fenced": the follower took it before it entered the vote, and the shutdown request came
    in an ordinary count), or with no notice at all, the leader makes no flush and logs the missed
    meeting. Fail-before: the leader flushed every link, so in all three cases the failed flush and
    the missed meeting ended the world."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake
    from tensorrt_llm.logger import logger

    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(runtime, "_REMOTE_MEET_S", 0.05)
    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    follower = fabric.channel(fabric.domain(None, receiver=True), receive=True)
    key = remote_wake.new_key()
    comm = SimpleNamespace(
        gather=Mock(return_value=[None, (follower.blob(), key, "mlx5_0", 1, "ib", "", 1)]),
        scatter=Mock(return_value=None),
        allgather=Mock(return_value=[(None, {}), (None, {})]),
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(return_value=False))),
        Free=Mock(),
    )
    executor = _remote_executor(0, completed=False)
    tiers = [runtime.WakeTier.REMOTE] * 2
    notifier = IdleNotificationRuntime(comm, None, tiers, None, remote=("rdma",))

    def serve() -> None:
        with notifier.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            if notice == "noticed":
                notification.count(0, [], Mock(side_effect=[-1]), lambda: ["shutdown"])
            elif notice == "fenced":
                notification.count(0, [], Mock(side_effect=[-1]), lambda: ["request"])
                # The follower took that notice, then entered the next vote, which a busy rank
                # ended; the shutdown request comes in an ordinary count.
                notifier.vote_completed()
                taken = notification.count(
                    0,
                    ["shutdown"],
                    Mock(side_effect=[1]),
                    lambda: pytest.fail("an ordinary count's leader waited for a request"),
                )
                assert taken == (["shutdown"], 1)
            # The follower's meeting timed out first, and it closed its queue pair.
            follower.close()
            executor._event_loop_completed = True

    if notice == "noticed":
        with pytest.raises(runtime.IdleNotificationUndelivered, match=r"followers \[1\]"):
            serve()
    else:
        serve()
    # The hello's flush at setup; after an unfenced notice also the last flush and the look after
    # the meeting, both against the closed peer.
    leader = fabric.channels[1]
    assert leader.closed and leader.flushes == (3 if notice == "noticed" else 1)
    assert fabric.peer_dead == (2 if notice == "noticed" else 0)
    comm.Free.assert_not_called()
    assert len(runtime._UNMET_MEETINGS) == 1
    assert [call.args[0] for call in warning.call_args_list if "teardown" in call.args[0]] == [
        "MPI idle notification: not every rank reached teardown within 0.05 s; "
        "closing without waiting further"
    ]


def test_a_last_notice_that_lands_during_the_meeting_does_not_fail_the_leader(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake
    from tensorrt_llm.logger import logger

    # The leader's last flush times out, the NIC finishes that send while the
    # ranks meet, and a rank still misses the meeting. The notice arrived, so
    # the leader warns and closes without failing.
    fabric = _FakeNiql(hold=True)
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(runtime, "_REMOTE_MEET_S", 0.05)
    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    follower = fabric.channel(fabric.domain(None, receiver=True), receive=True)
    key = remote_wake.new_key()

    def lands() -> bool:
        fabric.undelivered = False  # the send completes; the missing rank stays missing
        return False

    comm = SimpleNamespace(
        gather=Mock(return_value=[None, (follower.blob(), key, "mlx5_0", 1, "ib", "", 1)]),
        scatter=Mock(return_value=None),
        allgather=Mock(return_value=[(None, {}), (None, {})]),
        Ibarrier=Mock(return_value=SimpleNamespace(Test=lands)),
        Free=Mock(),
    )
    executor = _remote_executor(0, completed=False)
    tiers = [runtime.WakeTier.REMOTE] * 2

    with IdleNotificationRuntime(comm, None, tiers, None, remote=("rdma",)).worker(executor):
        notification = executor.request_broadcaster.idle_notification
        notification.count(0, [], Mock(side_effect=[-1]), lambda: ["shutdown"])
        fabric.undelivered = True
        executor._event_loop_completed = True

    # The hello's flush at setup, the last flush, and the look after the meeting.
    leader = fabric.channels[1]
    assert leader.closed and leader.flushes == 3
    delivered = []
    while not follower.box.empty():
        delivered.append(follower.box.get())
    remote_wake.open_hello(key, delivered.pop(0))
    assert [remote_wake.open_notice(key, data, 0) for data in delivered] == [(0, True, 1)]
    assert comm.Free.call_count == 0 and len(runtime._UNMET_MEETINGS) == 1
    assert [call.args[0] for call in warning.call_args_list if "teardown" in call.args[0]] == [
        "MPI idle notification: not every rank reached teardown within 0.05 s; "
        "closing without waiting further"
    ]


@pytest.mark.parametrize("case", ["unconfirmed", "unsent", "teardown", "crash"])
def test_the_executor_contains_the_job_only_for_undelivered_notices(monkeypatch, case) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import py_executor as pe

    # unconfirmed: idle notification's teardown raises after the loop completed,
    # for unconfirmed last notices. unsent: the loop raises before it completes,
    # for a notice it could not send. teardown: another teardown error after the
    # loop completed, which the wrapper logs without escalating. crash: the loop
    # raises before it completes.
    error = {
        "unconfirmed": runtime.IdleNotificationUndelivered("not confirmed"),
        "unsent": runtime.IdleNotificationUndelivered("not sent"),
        "teardown": OSError(errno.EIO, "close failed"),
        "crash": ValueError("the loop failed"),
    }[case]
    events = []
    gates = []

    class Notification:
        @contextmanager
        def worker(self, executor):
            yield
            raise error

    def watchdog(world_size, *, error_delivered):
        events.append("watchdog")
        gates.append(error_delivered)

    def kill(world_size, deadline=None, *, error_delivered):
        events.append("kill")
        gates.append(error_delivered)

    monkeypatch.setattr(pe, "host_profiler_context", lambda enable: nullcontext())
    monkeypatch.setattr(pe, "customized_gc_thresholds", lambda threshold: nullcontext())
    monkeypatch.setattr(
        pe,
        "start_rank_crash_kill_watchdog",
        watchdog,
    )
    monkeypatch.setattr(
        pe,
        "hard_kill_on_rank_crash",
        kill,
    )
    executor = pe.PyExecutor.__new__(pe.PyExecutor)
    executor.dist = SimpleNamespace(world_size=2)
    executor.garbage_collection_gen0_threshold = None
    executor.is_warmup = False
    executor.enable_batch_waiting = False
    executor._event_loop_error_delivered = threading.Event()
    executor._idle_notification_runtime = Notification()
    executor._release_memory_monitor = lambda: events.append("release")

    def cleanup() -> None:
        # A client takes the stashed error while cleanup wakes it (the
        # worker's broadcast, or a waiter on one request), marking it delivered.
        events.append("cleanup")
        executor._event_loop_error_delivered.set()

    def event_loop() -> None:
        if case in ("unsent", "crash"):
            raise error
        executor._event_loop_completed = True

    executor._executor_loop_cleanup = cleanup
    executor.event_loop = event_loop
    with pytest.raises(type(error)):
        executor._event_loop_wrapper()
    assert executor._event_loop_error is error
    if case == "teardown":
        assert events == ["cleanup", "release"] and gates == []
    else:
        assert events == ["watchdog", "cleanup", "kill"]
        # A crash's kill paths stand down once the error is delivered. For an
        # undelivered notice they get no gate: the parked follower never sees
        # that error.
        gate = None if case in ("unconfirmed", "unsent") else executor._event_loop_error_delivered
        assert gates == [gate, gate]


@pytest.mark.parametrize("path", ["fanout", "channel", "node", "queue", "queue-close"])
def test_a_notice_the_leader_cannot_send_fails_its_loop_as_undelivered(monkeypatch, path) -> None:
    """A remote follower parks until the leader's notice reaches it: its receive has no bound, and
    its hang detector is paused. When the leader's send of that notice fails (the wake group's
    send, a channel's send or a ZeroMqQueue's put), the error that ends the leader's loop never
    reaches the follower, so the leader raises IdleNotificationUndelivered from it, which keeps
    the executor's rank-crash kill armed once a client has the error. Fail-before: the send's own
    error ended the loop, and the kill stood down once a client had it. A same-node wake that
    fails after the channel took the notice ("node") counts as a failed send. Fail-before
    ("node"): the wake's own error ended the loop. Teardown logs a close that fails after the put
    ("queue-close") and still closes the other queue. Fail-before ("queue-close"): the close's
    error replaced the loop's."""
    import zmq

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake
    from tensorrt_llm.logger import logger

    error = {
        "fanout": OSError(errno.EIO, "the wake group's send failed"),
        "channel": OSError(errno.ECONNRESET, "the peer reset the connection"),
        "node": OSError(errno.EFAULT, "the same-node wake failed"),
        "queue": zmq.ZMQError(errno.ENOTSOCK),
        "queue-close": zmq.ZMQError(errno.ENOTSOCK),
    }[path]
    # Rank 0's node wake group, whose wake fails ("node").
    group = SimpleNamespace(publish=Mock(side_effect=error), close=Mock())
    # "queue-close": the first queue's close fails after its put; the second queue closes.
    closing = zmq.ZMQError(errno.ENOTSOCK)
    failed_close, other_close, warning = Mock(side_effect=closing), Mock(), Mock()
    monkeypatch.setattr(logger, "warning", warning)
    if path in ("queue", "queue-close"):
        _, _, queues, comm, executor = _held_notice_group(monkeypatch, met=False)
        if path == "queue-close":  # a second follower's queue
            comm.gather.return_value.append(("tcp://192.0.2.3:1234", b"key"))
        worker = IdleNotificationRuntime(comm, None).worker(executor)

        def fail_the_send() -> None:
            queues[0].put = Mock(side_effect=error)
            if path == "queue-close":
                queues[0].close, queues[1].close = failed_close, other_close

    else:
        fabric = _FakeNiql()
        _use_fake_niql(monkeypatch, fabric)
        if path == "fanout":

            class FailingGroup:
                def __init__(self, library, followers, word) -> None:
                    pass

                def prepare(self, records) -> None:
                    pass

                def send(self, record, value=0) -> None:
                    raise error

                def close(self) -> None:
                    pass

            monkeypatch.setattr(remote_wake, "NoticeFanout", FailingGroup)
            monkeypatch.setattr(remote_wake, "group_library", lambda: SimpleNamespace())
        follower = fabric.channel(fabric.domain(None, receiver=True), receive=True)
        key = remote_wake.new_key()
        comm = SimpleNamespace(
            gather=Mock(return_value=[None, (follower.blob(), key, "mlx5_0", 1, "ib", "", 1)]),
            scatter=Mock(return_value=None),
            allgather=Mock(return_value=[(None, {}), (None, {})]),
            Ibarrier=Mock(),
            Free=Mock(),
        )
        executor = _remote_executor(0, completed=False)
        tiers = [runtime.WakeTier.REMOTE] * 2
        worker = IdleNotificationRuntime(
            comm, None, tiers, group if path == "node" else None, remote=("rdma",)
        ).worker(executor)

        def fail_the_send() -> None:
            if path == "channel":  # the leader's channel to the follower, with no wake group
                fabric.channels[1].send = Mock(side_effect=error)

    match = (
        "could not wake the same-node followers after a notice went to remote followers"
        if path == "node"
        else "could not send a notice to remote followers"
    )
    with pytest.raises(runtime.IdleNotificationUndelivered, match=match) as raised:
        with worker:
            fail_the_send()
            notification = executor.request_broadcaster.idle_notification
            notification.count(0, [], Mock(side_effect=[-1]), lambda: ["request"])
    assert raised.value.__cause__ is error
    if path == "node":  # teardown still closes the group
        group.close.assert_called_once_with()
    if path == "queue-close":
        failed_close.assert_called_once_with()
        other_close.assert_called_once_with()
        assert [call.args[0] for call in warning.call_args_list] == [
            f"MPI idle notification: a teardown close failed ({closing}); "
            "keeping the undelivered notice's error"
        ]
    # The loop failed: its ranks do not meet, and no teardown frees the communicator.
    comm.Ibarrier.assert_not_called()
    comm.Free.assert_not_called()


def test_a_failed_same_node_wake_without_remote_followers_keeps_its_error(monkeypatch) -> None:
    """With same-node followers alone, a failed wake ends the loop with its own error. No notice
    went to a remote follower, and the group's close at teardown wakes the same-node ones."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    error = OSError(errno.EFAULT, "the same-node wake failed")
    group = SimpleNamespace(publish=Mock(side_effect=error), close=Mock())
    comm = SimpleNamespace(gather=Mock(return_value=[None, None]), Ibarrier=Mock(), Free=Mock())
    executor = _remote_executor(0, completed=False)
    tiers = [runtime.WakeTier.NODE] * 2
    worker = IdleNotificationRuntime(comm, None, tiers, group).worker(executor)
    with pytest.raises(OSError) as raised:
        with worker:
            notification = executor.request_broadcaster.idle_notification
            notification.count(0, [], Mock(side_effect=[-1]), lambda: ["request"])
    assert raised.value is error
    group.close.assert_called_once_with()


@pytest.mark.parametrize(
    "failing", ["checkpoint", "thread", None], ids=["checkpoint", "thread", "started"]
)
def test_a_start_that_fails_after_setup_releases_the_prepared_runtime(monkeypatch, failing) -> None:
    """Setup leaves the runtime holding this rank's node wake group, which only the worker's
    teardown closes. A start that fails after setup, from its first step (the checkpoint's start)
    to the worker thread's own start, closes the group with no collective and drops the runtime
    before the error goes on; a worker thread that started owns both. The communicator is never
    freed: MPI defines its free as a collective. Fail-before: the failed start left the group open
    and the runtime on the executor."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import py_executor as pe

    operations = []
    tiers = [runtime.WakeTier.REMOTE, runtime.WakeTier.NODE]
    # A communicator without collectives: any collective would fail the test.
    comm = SimpleNamespace(Free=Mock())
    prepared = IdleNotificationRuntime(comm, None, tiers, _FakeNodeGroup(operations))
    monkeypatch.setattr(pe, "prepare_idle_notification", lambda executor: prepared)
    monkeypatch.setenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", "0")
    started = []

    class Thread:
        def __init__(self, target, daemon):
            self.target = target

        def start(self) -> None:
            if failing == "thread":
                raise RuntimeError("can't start new thread")
            started.append(self.target)

    monkeypatch.setattr(pe, "threading", SimpleNamespace(Thread=Thread))

    def checkpoint_start() -> None:
        if failing == "checkpoint":
            raise RuntimeError("checkpoint failed")

    executor = pe.PyExecutor.__new__(pe.PyExecutor)
    executor.worker_lock = threading.Lock()
    executor.worker_started = False
    executor.checkpoint = SimpleNamespace(start=checkpoint_start)
    executor.dist = SimpleNamespace(rank=1, world_size=2, pp_size=1)
    executor._disable_mpi = False
    executor.llm_args = SimpleNamespace(sleep_config=None)
    executor._start_rank_reporter = Mock()
    executor._event_loop_wrapper = Mock()
    executor.sampler = object()
    executor._idle_notification_runtime = None
    if failing is None:
        executor.start_worker()
        assert started == [executor._event_loop_wrapper] and executor.worker_started
        assert executor._idle_notification_runtime is prepared
        assert operations == []
        comm.Free.assert_not_called()
        return
    error = {"checkpoint": "checkpoint failed", "thread": "can't start new thread"}[failing]
    with pytest.raises(RuntimeError, match=error):
        executor.start_worker()
    assert started == [] and not executor.worker_started
    assert executor._idle_notification_runtime is None
    assert operations == ["close"] and prepared._node_group is None
    comm.Free.assert_not_called()


def test_the_worker_thread_enters_the_runtime_before_anything_that_can_raise(monkeypatch) -> None:
    """Once start_worker's thread runs, its loop wrapper enters the runtime's worker before the
    Dynamo recompile limit it applies on that thread, so a raise there still runs the worker's
    teardown, which closes the node wake group. Fail-before: the limit came first, and its raise
    left the runtime and its group unreleased."""
    from tensorrt_llm._torch.pyexecutor import py_executor as pe

    events = []

    class Notification:
        @contextmanager
        def worker(self, executor):
            events.append("enter")
            try:
                yield
            finally:
                events.append("teardown")

    def limit() -> None:
        events.append("limit")
        raise RuntimeError("the limit failed")

    monkeypatch.setattr(pe, "host_profiler_context", lambda enable: nullcontext())
    monkeypatch.setattr(pe, "customized_gc_thresholds", lambda threshold: nullcontext())
    monkeypatch.setattr(
        pe, "start_rank_crash_kill_watchdog", lambda world_size, *, error_delivered: None
    )
    monkeypatch.setattr(
        pe, "hard_kill_on_rank_crash", lambda world_size, deadline=None, *, error_delivered: None
    )
    executor = pe.PyExecutor.__new__(pe.PyExecutor)
    executor.dist = SimpleNamespace(world_size=2)
    executor.garbage_collection_gen0_threshold = None
    executor.is_warmup = False
    executor.enable_batch_waiting = False
    executor._event_loop_error_delivered = threading.Event()
    executor._idle_notification_runtime = Notification()
    executor._release_memory_monitor = lambda: None
    executor._executor_loop_cleanup = lambda: events.append("cleanup")
    executor._apply_dynamo_recompile_limit = limit
    executor.event_loop = lambda: events.append("loop")
    with pytest.raises(RuntimeError, match="the limit failed"):
        executor._event_loop_wrapper()
    assert events == ["enter", "limit", "teardown", "cleanup"]


def _run_rdma_world(monkeypatch, fabric: _FakeNiql, size: int):
    """Run one idle notice through ``size`` ranks on ``fabric``; return each rank's
    transport, remote info and count, and rank zero's last log line. Every follower that is
    sent a hello gets it, so the hellos keep the runtime's bound."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    _use_fake_niql(monkeypatch, fabric)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    world = _ThreadWorld(size)
    tiers = [runtime.WakeTier.REMOTE] * size

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(comm, "127.0.0.1", tiers, None, remote=("rdma", "tcp"))
        executor = _remote_executor(rank)
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            result = notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, worker.remote_info, result

    results = _run_ranks(size, run)
    assert [result for _, _, result in results] == [(["request"], 1)] + [([], 1)] * (size - 1)
    assert all(channel.closed for channel in fabric.channels)
    return results, _followers_line(info)


def test_rdma_leader_sends_to_each_follower_from_its_rail(monkeypatch) -> None:
    # Followers 1 and 3 receive on mlx5_0 and follower 2 on mlx5_11, as on the
    # two sockets of a multi-rail host; only a device of the same name reaches
    # each. The leader's mlx5_11 has no GID for its address (a RoCE port), so
    # it opens that device without one.
    fabric = _FakeNiql(devices={1: "mlx5_0", 2: "mlx5_11", 3: "mlx5_0"}, no_gid=("mlx5_11",))
    results, message = _run_rdma_world(monkeypatch, fabric, 4)
    assert [transport for transport, _, _ in results] == ["rdma"] * 4
    assert [info["device"] for _, info, _ in results[1:]] == ["mlx5_0", "mlx5_11", "mlx5_0"]
    # One sending domain per device, opened once each.
    assert [(d.device, d.address) for d in fabric.domains if not d.receiver] == [
        ("mlx5_0", "127.0.0.1"),
        ("mlx5_11", None),
    ]
    assert message == (
        "MPI idle notification remote followers: rdma 3 (the leader sends from mlx5_0 (2), "
        "mlx5_11 (1)); rank 1: rdma on mlx5_0; rank 2: rdma on mlx5_11; rank 3: rdma on mlx5_0"
    )


@pytest.mark.parametrize(
    "first_port, second_port",
    [
        ({"fabric": False, "tier": 0, "why": "lnet"}, {}),
        (
            {
                "fabric": False,
                "tier": 0,
                "link": "roce",
                "vrf": "vrf_s",
                "why": "storage",
                "address": "10.1.0.5",
            },
            {},
        ),
        ({"link": "roce", "vrf": "vrf_r1"}, {"link": "roce", "vrf": "vrf_r2"}),
        ({}, {}),
    ],
    ids=["same_link_layer", "other_link_layer", "other_vrf", "two_fabric_ports"],
)
def test_rdma_ends_open_the_port_their_card_names(monkeypatch, first_port, second_port) -> None:
    # mlx5_0's first port serves LNet or a file system's server, and its second is the fabric
    # card; or both are fabric cards on two rails, each in its own VRF, or both InfiniBand ports
    # with no VRF. The follower receives on port 2 (NIQL's fabric pick), and its offer describes
    # that port's card, not the first one of its device's name, and names the port. The leader
    # checks port 2, the port of that name in the follower's VRF and of its port, and opens port
    # 2: by device name alone, NIQL would open the first active port, the excluded one or the one
    # on the other rail. Fail-before ("other_vrf"): the leader took the first port of the name,
    # in the other VRF; ("two_fabric_ports"): with no VRF to tell the ports apart, it took port 1.
    cards = (
        _card("mlx5_0", port=1, **first_port),
        _card("mlx5_0", port=2, **second_port),
    )
    fabric = _FakeNiql(devices={1: "mlx5_0"}, ports={1: 2}, cards=cards)
    results, _ = _run_rdma_world(monkeypatch, fabric, 2)
    assert [transport for transport, _, _ in results] == ["rdma"] * 2
    assert results[1][1]["port"] == 2
    assert [(d.device, d.options.get("port")) for d in fabric.domains if not d.receiver] == [
        ("mlx5_0", 2)
    ]


def test_rdma_domain_opens_the_port_it_names(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    opened = []
    results = iter([0, 0, -errno.ENOTSUP, 0])

    def domain_open(options, handle):
        opened.append((options._obj.device, options._obj.port))
        return next(results)

    helper = SimpleNamespace(
        domain_open=domain_open,
        domain_info=lambda handle, info: 0,
        reason_name=lambda reason: b"ok",
        domain_close=lambda handle: None,
    )
    monkeypatch.setattr(remote_wake, "remote_library", lambda: helper)
    remote_wake.RdmaDomain(None, receiver=False, device="mlx5_0", port=2)
    # No port: NIQL's 0, the device's first active port.
    remote_wake.RdmaDomain(None, receiver=False, device="mlx5_0")
    # The open that only reads why VERBS is unavailable names the same port.
    with pytest.raises(remote_wake.RdmaUnavailable):
        remote_wake.RdmaDomain(None, receiver=False, device="mlx5_0", port=2)
    assert opened == [(b"mlx5_0", 2), (b"mlx5_0", 0), (b"mlx5_0", 2), (b"mlx5_0", 2)]
    # A port means nothing without its device, and ports count from 1: refused before NIQL.
    for options in ({"port": 2}, {"device": "mlx5_0", "port": 0}):
        with pytest.raises(ValueError, match="needs its device and a number from 1"):
            remote_wake.RdmaDomain(None, receiver=False, **options)
    assert len(opened) == 4


@pytest.mark.parametrize(
    "probe, reason",
    [(b"not-numa", "not-numa"), (b"ok", "unavailable"), (None, "unavailable")],
    ids=["named", "not_again", "probe_failed"],
)
def test_rdma_domain_says_why_its_verbs_open_failed(monkeypatch, probe, reason) -> None:
    """A VERBS-only open that NIQL refuses for want of a transport (ENOTSUP) is opened once more,
    with TCP allowed, only to read NIQL's reason for VERBS, and that domain is closed. The reason
    is NIQL's; where the reopen finds VERBS ok (the first open's failure did not recur), or the
    reopen fails, NIQL names none: "unavailable". Fail-before ("not_again"): the reason read
    "ok"."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    opened, closed = [], []

    def domain_open(options, handle):
        opened.append(options._obj.transports)
        if len(opened) == 1:
            return -errno.ENOTSUP
        if probe is None:
            return -errno.ENOMEM
        handle._obj.value = 0x5EED
        return 0

    helper = SimpleNamespace(
        domain_open=domain_open,
        domain_info=lambda handle, info: 0,
        reason_name=lambda code: probe,
        domain_close=lambda handle: closed.append(handle.value),
    )
    monkeypatch.setattr(remote_wake, "remote_library", lambda: helper)
    with pytest.raises(remote_wake.RdmaUnavailable) as raised:
        remote_wake.RdmaDomain("10.0.0.5", receiver=True, device="mlx5_0")
    assert raised.value.reason == reason
    assert opened == [remote_wake._VERBS, remote_wake._VERBS | remote_wake._TCP]
    assert closed == ([] if probe is None else [0x5EED])


def test_rdma_leader_that_cannot_read_its_cards_sends_from_none(monkeypatch) -> None:
    # The leader cannot read its cards, so it cannot tell a fabric card from a storage or
    # front-end card of the same name. It opens none for RDMA, not even mlx5_0, which
    # follower 1 receives on and NIQL would open by name: each follower reads its own socket.
    fabric = _FakeNiql(devices={1: "mlx5_0", 2: "mlx5_11"}, no_leader_topology=True)
    results, message = _run_rdma_world(monkeypatch, fabric, 3)
    assert [domain for domain in fabric.domains if not domain.receiver] == []
    assert [transport for transport, _, _ in results] == ["tcp"] * 3
    assert message == (
        "MPI idle notification remote followers: tcp 2; "
        "rank 1: tcp (rdma: the leader cannot read its cards); "
        "rank 2: tcp (rdma: the leader cannot read its cards)"
    )
    assert all(domain.closed for domain in fabric.domains)


def test_rdma_leader_failure_on_one_card_moves_only_its_followers(monkeypatch) -> None:
    fabric = _FakeNiql(devices={1: "mlx5_0", 2: "mlx5_11"}, fail_devices={"mlx5_11": "memlock"})
    results, message = _run_rdma_world(monkeypatch, fabric, 3)
    assert [transport for transport, _, _ in results] == ["rdma+tcp", "rdma", "tcp"]
    assert message.endswith("; rank 2: tcp (rdma: the leader's mlx5_11 port 1: memlock)")
    # Follower 2's receiving domain closed with its failed path; the rest at the end.
    assert len(fabric.domains) == 3 and all(domain.closed for domain in fabric.domains)


@pytest.mark.parametrize("end", [2, 0], ids=["follower", "leader"])
def test_a_failed_rdma_blob_read_moves_only_its_follower_to_tcp(monkeypatch, end) -> None:
    """A channel's blob read can fail after the channel opened. The rank that read it reports the
    failure in the setup's vote, as for a channel that failed to open: follower 2 its own read, or
    the leader its read of the blob it sends follower 2 from mlx5_11. Every rank takes the same
    outcome: follower 2 moves to TCP, follower 1 keeps RDMA, and every channel closes.
    Fail-before: the read's OSError left that rank's setup while the other ranks waited in its
    next collective."""
    fabric = _FakeNiql(
        devices={1: "mlx5_0", 2: "mlx5_11"},
        blob_fails={(end, "mlx5_11"): OSError(errno.EIO, "the local info failed")},
    )
    results, message = _run_rdma_world(monkeypatch, fabric, 3)
    assert [transport for transport, _, _ in results] == ["rdma+tcp", "rdma", "tcp"]
    why = "blob: EIO" if end else "the leader's blob on mlx5_11 port 1: EIO"
    assert message.endswith(f"; rank 2: tcp (rdma: {why})")


def test_a_failed_tcp_blob_read_on_the_leader_fails_only_that_pair(monkeypatch) -> None:
    """The TCP leader's blob read can fail after its channel opened. As the follower's own read
    does, it goes into the setup's vote, for that follower only: every rank makes the same
    collectives and agrees that follower 2's pair failed, whose channels close at both ends, while
    follower 1's pair connects and stays open. Fail-before: the leader's OSError left its setup
    while the followers waited in the scatter."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    # The leader's second TCP channel: follower 2's, since it dials in rank order.
    fabric = _FakeNiql(blob_fails={(0, "tcp", 2): OSError(errno.EIO, "the local info failed")})
    _use_fake_niql(monkeypatch, fabric)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank), "127.0.0.1" if rank else None, tiers, None, remote=("tcp",)
        )
        _, failed, connected, _ = worker._setup_tcp(rank, [1, 2])
        return failed, connected

    assert _run_ranks(3, run) == [({2: "the leader's blob: EIO"}, {1})] * 3
    assert world.kinds[0] == world.kinds[1] == world.kinds[2]
    # Each end's channel, the leader's in the order it dials: follower 1's pair is open.
    ends = {(channel.rank, channel.tcp_count): channel.closed for channel in fabric.channels}
    assert ends == {(0, 1): False, (0, 2): True, (1, 1): False, (2, 1): True}


def _tcp_setup_on_the_loopback(monkeypatch, failure=None, target=None):
    """Every rank's ``_setup_tcp`` on NIQL's real TCP over the loopback: a leader and three
    followers, the setup's bound 3 s and each dial's 0.4 s. With ``failure``, the leader's dial to
    follower ``target`` (its ``target``-th, in rank order) never reaches it: ``"refused"`` fails
    at once, ``"unreachable"`` runs into the dial's bound. Returns each rank's ``(failed,
    connected)``, every channel connect as ``(rank, start, end, budget)`` (the leader's dials and
    the followers' takes), and each rank's collectives. The tests check timing by those budgets,
    not by each rank's wall time, which also counts the hello and the final allgather. A stuck
    rank fails the others at the world's barrier, which waits at most 30 s."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _remote_library_or_skip()
    monkeypatch.setattr(runtime, "_REMOTE_SETUP_S", 3.0)
    monkeypatch.setattr(runtime, "_REMOTE_DIAL_S", 0.4)
    connect, lock, calls = remote_wake.Channel.connect, threading.Lock(), []

    def traced(channel, peer, deadline):
        rank, start = _RANK.value, time.monotonic()
        with lock:  # the leader dials one follower at a time: this is its n-th dial
            dial = 1 + sum(1 for call in calls if call[0] == 0) if rank == 0 else None
        try:
            if dial == target and failure == "refused":
                raise ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")
            if dial == target and failure == "unreachable":
                time.sleep(max(deadline - time.monotonic(), 0))
                raise TimeoutError(errno.ETIMEDOUT, "Connection timed out")
            return connect(channel, peer, deadline)
        finally:
            with lock:
                calls.append((rank, start, time.monotonic(), deadline - start))

    monkeypatch.setattr(remote_wake.Channel, "connect", traced)
    world = _ThreadWorld(4)
    tiers = [runtime.WakeTier.REMOTE] * 4

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank), "127.0.0.1" if rank else None, tiers, None, remote=("tcp",)
        )
        state, failed, connected, _ = worker._setup_tcp(rank, [1, 2, 3])
        # The links this rank kept: the leader's (follower, channel, key) each, a follower's
        # (channel, key).
        if rank == 0:
            channels = [channel for _, channel, _ in state or []]
        else:
            channels = [state[0]] if state else []
        for channel in channels:
            channel.close()
        return failed, connected

    return _run_ranks(4, run), calls, world.kinds


@pytest.mark.parametrize("target", [1, 2, 3])
@pytest.mark.parametrize("failure", ["refused", "unreachable"])
def test_a_failed_tcp_dial_ends_every_ranks_setup_within_that_dials_time(
    monkeypatch, failure, target
) -> None:
    """The leader's dial to one of three followers is refused, or runs into its 0.4 s bound,
    wherever it falls in the leader's rank order. The setup's outcome allgather tells every rank,
    so each ends its setup with the one outcome: that follower failed, the others connected. The
    follower the leader did not reach never takes a connection, and each of the others takes its
    connection with at most a dial's bound as its budget, so no rank waits for the setup's bound.
    Fail-before: that follower waited for its connection until the setup's 3 s bound, and every
    rank with it in the allgather."""
    results, calls, kinds = _tcp_setup_on_the_loopback(monkeypatch, failure, target)
    reason = {"refused": "connect: ECONNREFUSED", "unreachable": "connect: ETIMEDOUT"}[failure]
    assert results == [({target: reason}, {1, 2, 3} - {target})] * 4
    # The contract, from the recorded budgets: the leader dials with at most a dial's bound, and
    # no follower waits longer than a dial.
    assert all(0 < budget <= 0.4 for rank, _, _, budget in calls if rank == 0), calls
    assert all(budget <= 0.4 for rank, _, _, budget in calls if rank != 0), calls
    assert not [call for call in calls if call[0] == target]
    assert kinds[1] == kinds[2] == kinds[3] == kinds[0]


def test_every_tcp_follower_takes_its_connection_after_the_leaders_last_dial(monkeypatch) -> None:
    """With every dial answered the setup is as before: each follower connected, the leader's
    three dials each with at most the dial's bound (0.4 s here) as its budget, and the same
    collectives on every rank. Each follower takes its connection after the leader's last dial,
    from its listener, where NIQL's dial left it with its admission token, with at most a dial's
    bound as its budget too, so no follower waits on a dial in flight. Fail-before: each follower
    waited for its connection while the leader dialed, with the setup's whole bound."""
    results, calls, kinds = _tcp_setup_on_the_loopback(monkeypatch)
    assert results == [({}, {1, 2, 3})] * 4
    dials = [call for call in calls if call[0] == 0]
    assert len(dials) == 3 and all(0 < budget <= 0.4 for *_, budget in dials), dials
    takes = [call for call in calls if call[0] != 0]
    assert sorted(call[0] for call in takes) == [1, 2, 3]
    assert all(budget <= 0.4 for *_, budget in takes), takes
    last_dial = max(end for _, _, end, _ in dials)
    assert all(start >= last_dial for _, start, _, _ in takes), calls
    assert kinds[1] == kinds[2] == kinds[3] == kinds[0]


def _fail_the_first_entropy_read(monkeypatch, rank: int) -> None:
    """Make ``rank``'s first ``os.urandom`` call raise, as where the entropy read fails (EMFILE: no
    file descriptor left for /dev/urandom); every later call reads as usual."""
    read, failed = os.urandom, []

    def urandom(size: int) -> bytes:
        if getattr(_RANK, "value", None) == rank and not failed:
            failed.append(size)
            raise OSError(errno.EMFILE, "Too many open files")
        return read(size)

    monkeypatch.setattr(os, "urandom", urandom)


def test_a_failed_key_draw_moves_only_its_rdma_follower_to_tcp(monkeypatch) -> None:
    """A follower draws its MAC key (os.urandom) before it opens anything. A draw that raises fails
    that follower in the setup's vote, as a channel that failed to open does: every rank takes the
    same outcome, follower 2 moves to TCP with no RDMA domain or channel of its own opened, and
    follower 1 keeps RDMA. Fail-before: follower 2 drew its key after its channel opened, outside
    the guard, so its OSError left the setup with that channel and its domain open, while the
    other ranks waited for it in the offers' gather."""
    fabric = _FakeNiql(devices={1: "mlx5_0", 2: "mlx5_11"})
    _fail_the_first_entropy_read(monkeypatch, 2)
    results, message = _run_rdma_world(monkeypatch, fabric, 3)
    assert [transport for transport, _, _ in results] == ["rdma+tcp", "rdma", "tcp"]
    assert message.endswith("; rank 2: tcp (rdma: key: EMFILE)")
    # Follower 1's receiving domain and the leader's on its rail: none for follower 2, all closed.
    assert [(domain.device, domain.receiver) for domain in fabric.domains] == [
        ("mlx5_0", True),
        ("mlx5_0", False),
    ]
    assert all(domain.closed for domain in fabric.domains)


def test_a_failed_key_draw_fails_only_its_tcp_pair_with_nothing_open(monkeypatch) -> None:
    """A TCP follower draws its MAC key before it opens anything too. A draw that raises goes into
    the setup's vote for that follower only: every rank makes the same collectives and agrees that
    follower 2's pair failed, for which no rank opened a domain or a channel, while follower 1's
    pair connects and stays open. Fail-before: follower 2's OSError left the setup with its
    listener and its domain open, while the other ranks waited for it in the listeners' gather."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    _fail_the_first_entropy_read(monkeypatch, 2)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank), "127.0.0.1" if rank else None, tiers, None, remote=("tcp",)
        )
        _, failed, connected, _ = worker._setup_tcp(rank, [1, 2])
        return failed, connected

    assert _run_ranks(3, run) == [({2: "key: EMFILE"}, {1})] * 3
    assert world.kinds[0] == world.kinds[1] == world.kinds[2]
    # Follower 1's listener, then the leader's channel to it, each in a domain of its own.
    assert [(channel.rank, channel.closed) for channel in fabric.channels] == [
        (1, False),
        (0, False),
    ]
    assert [domain.rank for domain in fabric.tcp_domains] == [1, 0]


def test_rdma_followers_receive_on_their_fabric_card_and_the_summary_counts_tiers(
    monkeypatch,
) -> None:
    # Each remote follower opens its receiver with NIQL's fabric pick for its GPU
    # (never a storage or front-end card), and the summary counts their tiers.
    fabric = _FakeNiql(devices={1: "mlx5_0", 2: "mlx5_0"}, tiers={1: 1, 2: 2})
    results, message = _run_rdma_world(monkeypatch, fabric, 3)
    assert [transport for transport, _, _ in results] == ["rdma"] * 3
    receivers = [domain for domain in fabric.domains if domain.receiver]
    assert [domain.options for domain in receivers] == [
        {"fabric": True, "gpu_pci": None, "devices": None}
    ] * 2
    assert message == (
        "MPI idle notification remote followers: rdma 2 (tier 1: 1; tier 2: 1; the leader sends "
        "from mlx5_0 (2)); rank 1: rdma on mlx5_0 (tier 1); rank 2: rdma on mlx5_0 (tier 2)"
    )


def test_rank_zeros_line_names_every_followers_transport_and_why() -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    line = runtime._remote_followers_line
    prefix = "MPI idle notification remote followers: "
    # RDMA on two tiers and a follower with no tier, and TCP with its reason.
    assert line(
        [1, 2, 3, 4],
        ("rdma", "tcp"),
        {1: "rdma", 2: "rdma", 3: "tcp", 4: "rdma"},
        {3: ["rdma: not-fabric"]},
        {1: "mlx5_0", 2: "mlx5_6", 4: "mlx5_1"},
        {1: 1, 2: 2},
        {1: "mlx5_0", 2: "mlx5_6", 4: "mlx5_1"},
    ) == prefix + (
        "rdma 3 (tier 1: 1; tier 2: 1; the leader sends from mlx5_0 (1), mlx5_1 (1), "
        "mlx5_6 (1)), tcp 1; rank 1: rdma on mlx5_0 (tier 1); rank 2: rdma on mlx5_6 (tier 2); "
        "rank 3: tcp (rdma: not-fabric); rank 4: rdma on mlx5_1"
    )
    # TCP only by the setting.
    assert line([1], ("tcp",), {1: "tcp"}, {}, {}, {}, {}) == prefix + (
        "tcp 1; rank 1: tcp (rdma not selected)"
    )
    # ZeroMQ by the setting, and because two followers have no other path.
    assert line([1, 2], (), {}, {}, {}, {}, {}) == prefix + (
        "zmq 2 (TLLM_MPI_IDLE_NOTIFICATION_REMOTE=zmq); rank 1: zmq; rank 2: zmq"
    )
    reasons = {2: ["rdma: down", "tcp: listen: EADDRNOTAVAIL"], 3: ["rdma: x", "tcp: y"]}
    assert line([1, 2, 3], ("rdma", "tcp"), {}, reasons, {}, {}, {}) == prefix + (
        "zmq 3 (ranks 2, 3 have no rdma or tcp path); rank 1: zmq (the group's fallback); "
        "rank 2: zmq (rdma: down; tcp: listen: EADDRNOTAVAIL); rank 3: zmq (rdma: x; tcp: y)"
    )


def test_the_leader_sends_from_its_card_on_the_followers_rail() -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    def topology(*cards):
        return remote_wake.Topology(numa=0, gpu=None, cards=cards, choice=None, why="ok", line="")

    rails = topology(
        _card("mlx5_0"),
        _card("mlx5_11", tier=0, why="other-socket"),
        _card("mlx5_4", link="roce", fabric=False, tier=0, why="not-fabric"),
        _card("roce_vf0_r3", link="roce", vrf="vrf_p0", tier=0, why="other-socket"),
        _card("roce_vf1_r3", link="roce", vrf="vrf_p1", tier=0, why="other-socket"),
        _card("mlx5_9", tier=0, why="down", address=None),
        # Never rules and a job's list (NIQL rc8.7): the front end, storage, and a card the
        # job's NCCL_IB_HCA leaves out.
        _card("mlx5_3", link="roce", fabric=False, tier=0, why="default-route", address="10.0.0.5"),
        _card("mlx5_10", link="roce", fabric=False, tier=0, why="storage", address="10.1.0.5"),
        _card("mlx5_8", link="roce", fabric=False, tier=0, why="lnet", address="10.2.0.5"),
        _card("mlx5_6", tier=0, why="not-job-listed"),
        # More network device names than NIQL can check against the never rules.
        _card("mlx5_12", tier=0, why="names-full"),
        # Each port of a device is its own card: mlx5_2's first port serves LNet.
        _card("mlx5_2", port=1, fabric=False, tier=0, why="lnet"),
        _card("mlx5_2", port=2),
    )
    # The card of the same name and link layer, wherever it is on the leader's host.
    assert runtime._leader_card(rails, "mlx5_11", "ib", "") == ("mlx5_11", 1)
    # Never a storage or front-end card, even of the same name.
    assert runtime._leader_card(rails, "mlx5_4", "roce", "") is None
    # A follower's card the leader lacks: a fabric card of its link layer in its VRF.
    assert runtime._leader_card(rails, "roce_vf1_r2", "roce", "vrf_p1") == ("roce_vf1_r3", 1)
    assert runtime._leader_card(rails, "eth_x", "roce", "vrf_p9") is None
    # Never a card that is down or has no address: the leader's mlx5_9 is down, so a
    # fabric card of its link layer in its VRF (the hello then proves the path).
    assert runtime._leader_card(rails, "mlx5_9", "ib", "") == ("mlx5_0", 1)
    # Never a card a never rule excludes (a default route, a file system's server, LNet),
    # even of the follower's card's name, and no other card of its link layer and VRF is one.
    assert runtime._leader_card(rails, "mlx5_3", "roce", "") is None
    assert runtime._leader_card(rails, "mlx5_10", "roce", "") is None
    assert runtime._leader_card(rails, "mlx5_8", "roce", "") is None
    # Not a card the job's list leaves out, though it is a fabric card: the rail's other one.
    assert runtime._leader_card(rails, "mlx5_6", "ib", "") == ("mlx5_0", 1)
    # Nor one whose device names NIQL could not all check, even of the follower's card's name.
    assert runtime._leader_card(rails, "mlx5_12", "ib", "") == ("mlx5_0", 1)
    # A device whose first port a never rule excludes: its other port, by number, since the
    # device's first active port is the excluded one.
    assert runtime._leader_card(rails, "mlx5_2", "ib", "") == ("mlx5_2", 2)
    # Without the leader's topology (it could not be read): no card, since none is checked.
    assert runtime._leader_card(None, "mlx5_7", "ib", "") is None


def test_a_follower_without_a_fabric_card_names_the_nearest_miss() -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    def topology(why):
        return remote_wake.Topology(numa=0, gpu=None, cards=(), choice=None, why=why, line="")

    failure = runtime._setup_failure
    unavailable = remote_wake.RdmaUnavailable
    # The card that came closest carries the default route, or the job's list left every card
    # out: rank 0's line says which.
    assert failure(unavailable("not-fabric"), topology("default-route")) == (
        "not-fabric (default-route)"
    )
    assert failure(unavailable("not-fabric"), topology("not-job-listed")) == (
        "not-fabric (not-job-listed)"
    )
    # Without a topology (it could not be read), or with nothing nearer: in an operator's words.
    assert failure(unavailable("not-fabric"), None) == "not-fabric: no fabric evidence found"
    assert failure(unavailable("not-fabric"), topology("not-fabric")) == (
        "not-fabric: no fabric evidence found"
    )
    # Another reason: as before.
    assert failure(unavailable("not-affine"), topology("default-route")) == "not-affine"


@pytest.mark.parametrize("fabric", [True, False])
def test_only_a_follower_without_rdma_needs_a_socket_address(monkeypatch, fabric) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"], ["auto", "auto"]],
        lambda failure: [(None, False), failure],
    )
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    monkeypatch.setattr(runtime.socket, "gethostname", Mock(return_value="worker.example"))
    # A loopback entry is no address it may use, and the InfiniBand card has no IPoIB address.
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", '{"worker": "127.0.0.1"}')
    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value="0002:81:00.0"))
    _described(monkeypatch, {})
    card = _card("mlx5_0", tier=2 if fabric else 0, why="ok" if fabric else "other-socket")
    host = _topology(card, choice="mlx5_0" if fabric else None, why="other-socket")
    topology = Mock(return_value=host)
    monkeypatch.setattr(runtime.remote_wake, "topology", topology)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    note = (
        "its address-map entry 127.0.0.1 is refused (not a card's GID or its IPoIB interface's "
        "first address); "
        + (
            "its card mlx5_0 has no IPv4 address"
            if fabric
            else "no fabric card for its GPU (other-socket)"
        )
        + "; TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1 allows the front end"
    )
    result = runtime.prepare_idle_notification(executor)
    topology.assert_called_once_with("0002:81:00.0", local_ip="127.0.0.1", devices=None)
    lines = [call.args[0] for call in info.call_args_list]
    if fabric:
        # On its fabric card it keeps notification, without a socket.
        assert isinstance(result, IdleNotificationRuntime)
        assert (result._address, result._address_note) == (None, note)
        assert (
            f"MPI idle notification: rank 1 has no socket address ({note}); it needs RDMA on its "
            "fabric card" in lines
        )
    else:
        assert result is None
        assert comm.allgather.call_args_list[-1].args[0] == (note, False)
        # A follower logs the group's reason too, not only the leader.
        assert lines[-1] == (
            f"MPI idle notification inactive (auto): rank 1: {note}; keeping existing wait"
        )
        comm.Dup.assert_not_called()


@pytest.mark.parametrize("value", ["mlx5_0, mlx5_1", "mlx5_0,,mlx5_1"])
def test_a_malformed_rdma_device_list_keeps_the_existing_wait(monkeypatch, value) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"], ["auto", "auto"]],
        lambda failure: [(None, False), failure],
    )
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_RDMA_DEVICES", value)
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    assert runtime.prepare_idle_notification(executor) is None
    failure, _ = comm.allgather.call_args_list[-1].args[0]
    assert failure.startswith("TLLM_MPI_IDLE_NOTIFICATION_RDMA_DEVICES must name devices")
    comm.Dup.assert_not_called()


def test_a_setup_failure_with_an_empty_message_keeps_every_rank_on_the_existing_wait(
    monkeypatch,
) -> None:
    """A rank's setup failure goes into the vote apart from its socket answer, so it counts
    whatever its text: an error with an empty message keeps every rank on the existing wait. The
    peer answers in this rank's own shape. Fail-before: the vote read the empty failure as the
    no-socket answer, and the group went on."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"], ["auto", "auto"]],
        lambda mine: [(None, False) if isinstance(mine, tuple) else None, mine],
    )
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    monkeypatch.setattr(runtime, "_rdma_devices", Mock(side_effect=ValueError()))
    assert runtime.prepare_idle_notification(executor) is None
    comm.Dup.assert_not_called()
    assert comm.allgather.call_args_list[-1].args[0] == ("", False)


def test_the_leader_takes_its_own_map_entry_for_rdma_and_tcp(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))

    def leader(host: str, remote: str):
        executor, _, _ = _fake_mpi_world(monkeypatch, 0, [["auto", "auto"], [remote, remote]])
        monkeypatch.setattr(runtime.socket, "gethostname", lambda: host)
        monkeypatch.setenv(
            "TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", '{"leader": "192.0.2.10", "other": 3221225994}'
        )
        monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_REMOTE", remote)
        result = runtime.prepare_idle_notification(executor)
        return result._address, result._remote

    # RDMA takes its device by it; TCP the VRF it dials from, if only a VRF
    # holds it. ZeroMqQueue's leader only connects, by the main table.
    assert leader("leader.example", "auto") == ("192.0.2.10", ("rdma", "tcp"))
    assert leader("leader.example", "tcp") == ("192.0.2.10", ("tcp",))
    assert leader("leader.example", "zmq") == (None, ())
    # An entry that is not a string is no address: the leader then takes the first RoCE v2 GID.
    assert leader("other.example", "auto")[0] is None
