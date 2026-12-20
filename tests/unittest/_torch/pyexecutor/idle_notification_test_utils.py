# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the idle-notification test files: fake worlds, fake NIQL hosts and the autouse isolation."""

import errno
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor import remote_wake as _remote_wake


@pytest.fixture(autouse=True)
def _socket_paths_allowed(monkeypatch):
    """Most tests use addresses that no interface of the test host holds, which the never rules refuse."""
    monkeypatch.setattr(_remote_wake, "refused_path", lambda *args, **kwargs: None)
    monkeypatch.setattr(_remote_wake, "refused_egress", lambda *args, **kwargs: None)


@pytest.fixture(autouse=True)
def _own_retained_lists(monkeypatch):
    """Each test gets its own retained communicators and unmet meetings, and leaves the process's
    lists as they were: every runtime keeps its communicator, and a teardown meeting that timed
    out its barrier, for the process's life."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    monkeypatch.setattr(runtime, "_RETAINED_COMMS", [])
    monkeypatch.setattr(runtime, "_UNMET_MEETINGS", [])


def _ordinary_executor() -> SimpleNamespace:
    return SimpleNamespace(
        dist=SimpleNamespace(world_size=2, tp_size=2, pp_size=1, cp_size=1),
        enable_attention_dp=False,
        _disable_mpi=False,
        _resource_governor_enabled=False,
        enable_kv_pool_rebalance=False,
        is_benchmark_disagg=False,
        kv_cache_transceiver=None,
        kv_connector_manager=None,
        async_transfer_manager=SimpleNamespace(has_any_inflight_requests=lambda: False),
        _pending_response_terminations=[],
        control_requests=[],
        request_accumulated=[],
        is_shutdown=False,
        _has_pending_connector_transfers=lambda: False,
        disagg=SimpleNamespace(
            has_retiring_gen_receives=False,
            has_local_retiring_gen_receives=False,
            requires_gen_cancellation_consensus=False,
        ),
        drafter=None,
        draft_model_engine=None,
        model_engine=SimpleNamespace(
            spec_config=None, _mm_item_scheduler=None, mm_encoder_item_scheduling_enabled=False
        ),
        llm_args=SimpleNamespace(sleep_config=None),
        executor_request_queue=SimpleNamespace(batch_wait_timeout_ms=0),
        _gen_admission=SimpleNamespace(enabled=False),
        request_broadcaster=SimpleNamespace(sync_clock=False),
        _first_token_timer=None,
        _mm_encoder_item_scheduling_enabled=False,
        # Main's fetch: no waiting-queue clock, nothing staged to flush before an idle fetch,
        # no tracked KV transfer to poll.
        _waiting_queue_needs_clock=False,
        _flush_staged_responses=lambda: None,
        _idle_kv_transfer_poll_timeout=lambda: None,
        # Main's newer fetch: no context-side retirement pending and no cancellation held
        # for the loop-head vote.
        _has_pending_context_retirement=lambda: False,
        canceled_req_ids=[],
        # Main's newest fetch: no iteration stats (so no idle heartbeat tick) and no benchmark
        # stage schedule.
        enable_iter_perf_stats=False,
        _benchmark_sweep=False,
        # Main's resident checkpoint mode (#21598), off.
        checkpoint=None,
    )


def _check_queue_options(socket_options) -> None:
    """A notification queue sets the runtime's ZeroMQ options (its limits and TCP keepalive) before
    it binds or connects."""
    from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import _zmq_queue_options

    assert socket_options == _zmq_queue_options()


class _FakeQueueWatch:
    """The runtime's leader watch (_LeaderWatch) for a fake ZeroMqQueue, which has no socket to
    monitor: the leader's connection is the only one at the hello, and a receive is the queue's own
    get. The real watch runs over real sockets (test_idle_notification.py's real-ZeroMQ tests)."""

    def __init__(self, queue) -> None:
        self._queue = queue

    def pin(self) -> None:
        return None

    def receive(self):
        return self._queue.get()

    def close(self) -> None:
        pass


def _fake_zmq_queue(monkeypatch, fake) -> None:
    """Put ``fake`` in ZeroMqQueue's place for this test's transport, with _FakeQueueWatch in the
    leader watch's.

    The queues' limits (_zmq_queue_limits) come from ZeroMqQueue's own encoding, which a fake does
    not have, so they are taken from the real class first and kept.
    """
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.executor import ipc

    limits = runtime._zmq_queue_limits()
    monkeypatch.setattr(runtime, "_zmq_queue_limits", lambda: dict(limits))
    monkeypatch.setattr(runtime, "_LeaderWatch", _FakeQueueWatch)
    monkeypatch.setattr(ipc, "ZeroMqQueue", fake)


class _HeldNoticeQueue:
    """A leader's ZeroMqQueue to one remote follower: the setup's hello reaches it at once, and a
    later notice waits (``pending``) until the follower takes it. close() records itself in
    ``trace`` and sends what still waits only within a linger above zero, as ZeroMqQueue's does."""

    def __init__(self, delivered, trace, address, is_server, name, socket_options):
        import zmq

        from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import _ZMQ_HELLO

        assert not is_server
        _check_queue_options(socket_options)

        class Socket:
            def __init__(self) -> None:
                self.linger = -1

            def getsockopt(self, option) -> int:
                assert option == zmq.LINGER
                return self.linger

            def setsockopt(self, option, value) -> None:
                assert option == zmq.LINGER
                self.linger = value

        self.socket = Socket()
        self._hello = _ZMQ_HELLO
        self._delivered = delivered
        self._trace = trace
        self.pending = []

    def put(self, notice) -> None:
        (self._delivered if notice == self._hello else self.pending).append(notice)

    def close(self) -> None:
        from tensorrt_llm.executor import ipc

        self._trace.append("close")
        # ZeroMqQueue.close(): an unset linger becomes CLOSE_LINGER_MS, and
        # the context sends what is queued before that linger expires.
        if self.socket.linger < 0:
            self.socket.linger = ipc.CLOSE_LINGER_MS
        if self.socket.linger > 0:
            self._delivered.extend(self.pending)
        self.pending.clear()


def _held_notice_group(monkeypatch, met: bool):
    """The leader of a ZeroMqQueue group with one remote follower, whose setup passed.

    If ``met``, the follower takes the notices still waiting on the leader's queues, then arrives
    at the teardown meeting, which completes ("met" in the trace); otherwise it never arrives.
    Returns ``(delivered, trace, queues, comm, executor)``: what reached the follower, the
    meeting's and the queues' closes in order, the leader's queues, its communicator and executor.
    """

    delivered, trace, queues = [], [], []

    def open_queue(address, is_server, name, socket_options):
        queues.append(_HeldNoticeQueue(delivered, trace, address, is_server, name, socket_options))
        return queues[-1]

    def arrived() -> bool:
        if not met:
            return False
        for held in queues:
            delivered.extend(held.pending)
            held.pending.clear()
        trace.append("met")
        return True

    _fake_zmq_queue(monkeypatch, open_queue)
    comm = SimpleNamespace(
        allgather=Mock(return_value=[None, None]),
        gather=Mock(return_value=[None, ("tcp://192.0.2.2:1234", b"key")]),
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(side_effect=arrived))),
        Free=Mock(),
    )
    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=0),
        request_broadcaster=SimpleNamespace(idle_notification=None),
        _event_loop_completed=False,
    )
    return delivered, trace, queues, comm, executor


class _FakeMPIDist(SimpleNamespace):
    """Passes ``prepare_idle_notification``'s ``isinstance(executor.dist, MPIDist)`` check."""


# Every rank's wake switches when unset: front-end sockets.
_WAKE_DEFAULTS = ("0",)


def _fake_mpi_world(monkeypatch, rank: int, answers, rest=None):
    """Patch a two-rank MPI world in which this process is ``rank``, with every switch unset.

    Args:
        monkeypatch: The test's ``monkeypatch``.
        rank: This process's rank.
        answers: The first allgathers' results, in order: the selection, the
            remote transport, and the leader's switches (each rank's front-end
            socket notices). Without the last, every rank has the defaults.
        rest: The result of each later allgather (each rank's setup failure and
            whether it has no socket address) from the value passed; ``None``
            answers ``[(None, False), (None, False)]``.

    Returns:
        ``(executor, comm, mpi)``: an ordinary executor on ``rank``, the
        communicator, and the ``mpi4py.MPI`` that the world imports.
    """
    from tensorrt_llm import _utils
    from tensorrt_llm._torch import distributed

    answers = list(answers)
    if len(answers) == 2:
        answers.append([_WAKE_DEFAULTS, _WAKE_DEFAULTS])
    answers = iter(answers)

    def allgather(value):
        answer = next(answers, None)
        if answer is not None:
            return answer
        return [(None, False)] * 2 if rest is None else rest(value)

    comm = SimpleNamespace(
        Get_size=Mock(return_value=2),
        Get_rank=Mock(return_value=rank),
        Dup=Mock(return_value="duplicate"),
        allgather=Mock(side_effect=allgather),
    )
    mpi = SimpleNamespace(THREAD_MULTIPLE=3, Query_thread=Mock(return_value=3))
    monkeypatch.setattr(distributed, "MPIDist", _FakeMPIDist, raising=False)
    monkeypatch.setattr(_utils, "mpi_comm", lambda: comm, raising=False)
    monkeypatch.setitem(sys.modules, "mpi4py", SimpleNamespace(MPI=mpi))
    for name in ("", "_REMOTE", "_ADDRESSES", "_RDMA_DEVICES", "_FRONTEND_TCP"):
        monkeypatch.delenv(f"TLLM_MPI_IDLE_NOTIFICATION{name}", raising=False)
    executor = _ordinary_executor()
    executor.dist = _FakeMPIDist(rank=rank, world_size=2, tp_size=2, cp_size=1, pp_size=1)
    return executor, comm, mpi


class _FakeNodeGroup:
    """Stands in for NodeWakeGroup; records every call in ``operations``."""

    impl: str  # NodeWakeGroup's implementation, which a case sets

    def __init__(self, operations: list, name: str = "trtllm-wake-" + "0" * 32, nonce: int = 7):
        self.name = name
        self.nonce = nonce
        self.operations = operations
        self.values: list[int] = []

    def publish(self, value: int) -> None:
        self.operations.append(("publish", value))

    def wake_word(self) -> tuple[int, int | None]:
        return (0x7000, None)

    @staticmethod
    def check_value(value: int) -> int:
        return value

    def wait(self, last: int) -> int:
        self.operations.append(("wait", last))
        return self.values.pop(0)

    def unlink(self) -> None:
        self.operations.append("unlink")

    def close(self) -> None:
        self.operations.append("close")


def _attached_group(impl: str):
    """A node wake group and one attachment to it, its name already unlinked: ``(group, attached)``.

    If a step fails, what it acquired is closed before the error propagates, so a caller's own
    cleanup starts only once both exist.
    """
    from tensorrt_llm._torch.pyexecutor import cpu_wake

    group = cpu_wake.NodeWakeGroup.create(impl=impl)
    attached = None
    acquired = False
    try:
        attached = cpu_wake.NodeWakeGroup.attach(group.name, group.nonce, impl=impl)
        group.unlink()
        acquired = True
    finally:
        if not acquired:
            if attached is not None:
                attached.close()
            group.close()
    return group, attached


# ---------------------------------------------------------------------------
# Remote followers that read their own socket (remote_wake).


class _ThreadWorld:
    """Collectives for ranks that run as threads of one process."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.barrier = threading.Barrier(size, timeout=30)
        self.slots = [None] * size
        self.kinds = [[] for _ in range(size)]
        self.lock = threading.Lock()
        # The ranks that have reached each nonblocking barrier, and which ranks
        # retired their communicator.
        self.arrived: list[int] = []
        self.freed = [False] * size

    def comm(self, rank: int) -> "_ThreadComm":
        return _ThreadComm(self, rank)


class _ThreadComm:
    def __init__(self, world: _ThreadWorld, rank: int) -> None:
        self._world = world
        self._rank = rank
        self._meetings = 0

    def _exchange(self, kind: str, value):
        world = self._world
        world.kinds[self._rank].append(kind)
        world.slots[self._rank] = (kind, value)
        world.barrier.wait()
        pairs = list(world.slots)
        world.barrier.wait()
        assert len({k for k, _ in pairs}) == 1, f"collective mismatch: {pairs}"
        return [v for _, v in pairs]

    def gather(self, value, root=0):
        values = self._exchange("gather", value)
        return values if self._rank == root else None

    def allgather(self, value):
        return self._exchange("allgather", value)

    def bcast(self, value, root=0):
        return self._exchange("bcast", value)[root]

    def scatter(self, values, root=0):
        return self._exchange("scatter", values)[root][self._rank]

    def Ibarrier(self) -> SimpleNamespace:
        world = self._world
        world.kinds[self._rank].append("ibarrier")
        with world.lock:
            if self._meetings == len(world.arrived):
                world.arrived.append(0)
            world.arrived[self._meetings] += 1
            meeting = self._meetings
        self._meetings += 1
        return SimpleNamespace(Test=lambda: world.arrived[meeting] == world.size)

    def Free(self) -> None:
        self._world.freed[self._rank] = True


def _run_ranks(size: int, body):
    with ThreadPoolExecutor(max_workers=size) as workers:
        return list(workers.map(body, range(size)))


def _remote_executor(rank: int, completed: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        dist=SimpleNamespace(rank=rank),
        request_broadcaster=SimpleNamespace(idle_notification=None),
        _event_loop_completed=completed,
    )


# ---------------------------------------------------------------------------
# Remote followers on NIQL's endpoints (remote_wake.Channel over niql_remote), RDMA or TCP.

_RANK = threading.local()


class _FakeNiql:
    """Stands in for NIQL's RdmaDomain, TcpDomain and Channel between threads.

    A blob names a channel; a send lands in the peer's box at once, or is held
    until a flush when ``hold`` is set (a NIC that has not finished it yet).
    RDMA: a follower receives on ``devices[rank]`` (``mlx5_0`` by default),
    at port ``ports[rank]`` (1 by default);
    the leader opens the device it names unless the device has no GID for its
    address (``no_gid``) or it fails (``fail_devices``), and ``mlx5_0`` when
    it names none, at the port it names, else the first (1), as NIQL takes a
    device's first active port. Every rank's topology lists each of these
    devices as a fabric card on port 1, or is ``cards`` when given, but the
    leader's cannot be read with ``no_leader_topology``.
    Each device name is a rail: a send reaches only a peer on the same one,
    unless ``one_fabric``. TCP: a domain opens on any address but those in
    ``tcp_refused`` (mapped to the error), a follower in ``tcp_unreached``
    is never connected, and ``pins`` gives a rank's TCP channels their pin
    outcome (``tcp_pin`` and its reason; by default as asked). A receiving TCP channel reports
    listener ports from its rank, none for a rank in ``no_ports``. A dialing TCP
    channel whose pin outcome is -1 took the plain path (``plain_dials``),
    unless it is strict: its connect then fails, as NIQL's does. A channel's
    blob read raises ``blob_fails[(rank, device)]``, by the rank that opened
    it and its RDMA device, or ``"tcp"``; ``(rank, "tcp", n)`` fails that
    rank's n-th TCP channel alone (the leader opens one per follower, in rank
    order). The first channel close of a rank in ``close_fails`` closes it,
    then raises that rank's error.
    """

    def __init__(
        self,
        unavailable_rank=None,
        undelivered=False,
        hold=False,
        devices=None,
        no_leader_topology=False,
        no_gid=(),
        fail_devices=None,
        one_fabric=False,
        reasons=None,
        tiers=None,
        tcp_refused=None,
        tcp_unreached=(),
        pins=None,
        no_ports=(),
        ports=None,
        cards=None,
        blob_fails=None,
        close_fails=None,
    ) -> None:
        self.ports = ports or {}
        self.cards = cards
        self.blob_fails = blob_fails or {}
        self.close_fails = dict(close_fails or {})
        self.tcp_refused = tcp_refused or {}
        self.tcp_unreached = tcp_unreached
        self.pins = pins or {}
        self.no_ports = no_ports
        self.plain_dials: list[int] = []
        self.unavailable_rank = unavailable_rank
        self.reasons = reasons or {}
        self.tiers = tiers or {}
        self.undelivered = undelivered
        self.hold = hold
        self.devices = devices or {}
        self.no_leader_topology = no_leader_topology
        self.no_gid = no_gid
        self.fail_devices = fail_devices or {}
        self.one_fabric = one_fabric
        self.channels: list = []
        self.domains: list = []  # RDMA's
        self.tcp_domains: list = []
        self.lock = threading.Lock()
        # Flushes that met a closed peer: the marker's retries run out.
        self.peer_dead = 0

    def domain(self, address, *, receiver, device=None, **options):
        from tensorrt_llm._torch.pyexecutor import remote_wake

        rank = getattr(_RANK, "value", None)
        if self.unavailable_rank is not None and rank == self.unavailable_rank:
            raise remote_wake.RdmaUnavailable("not-numa")
        if receiver and rank in self.reasons:
            raise remote_wake.RdmaUnavailable(self.reasons[rank])
        if receiver:
            name = self.devices.get(rank, "mlx5_0")
        elif device is None:
            name = "mlx5_0"
        elif device in self.fail_devices:
            raise remote_wake.RdmaUnavailable(self.fail_devices[device])
        elif device in self.no_gid and address is not None:
            raise remote_wake.RdmaUnavailable("no-gid")
        else:
            name = device
        domain = SimpleNamespace(
            address=address,
            receiver=receiver,
            device=name,
            port=self.ports.get(rank, 1) if receiver else options.get("port") or 1,
            closed=False,
            options=options,
            tier=self.tiers.get(rank, 0) if receiver else 0,
            channels=0,
        )
        domain.close = lambda: setattr(domain, "closed", True)
        domain.release = lambda: domain.channels == 0 and domain.close()
        with self.lock:
            self.domains.append(domain)
        return domain

    def topology(self, *args, **options):
        """A rank's cards: every device of this fabric, as an up fabric card with an address."""
        from tensorrt_llm._torch.pyexecutor import remote_wake

        if self.no_leader_topology and getattr(_RANK, "value", None) == 0:
            raise OSError("the leader's cards cannot be read")
        names = sorted({"mlx5_0", *self.devices.values(), *self.fail_devices, *self.no_gid})
        cards = self.cards if self.cards is not None else tuple(_card(name) for name in names)
        return remote_wake.Topology(numa=0, gpu=None, cards=cards, choice=None, why="ok", line="")

    def tcp_domain(self, address, device=None, port=None):
        if address in self.tcp_refused:
            raise self.tcp_refused[address]
        domain = SimpleNamespace(
            address=address,
            card=None if device is None else (device, port),
            device="",
            tcp=True,
            rank=getattr(_RANK, "value", None),
            closed=False,
            channels=0,
        )
        domain.close = lambda: setattr(domain, "closed", True)
        domain.release = lambda: domain.channels == 0 and domain.close()
        with self.lock:
            self.tcp_domains.append(domain)
        return domain

    def channel(self, domain, *, receive, bind_device=None, pinned=False, strict=False):
        return _FakeChannel(self, domain, receive, bind_device, pinned, strict)


class _FakeChannel:
    def __init__(
        self, fabric: _FakeNiql, domain, receive: bool, bind_device=None, pinned=False, strict=False
    ) -> None:
        self.fabric = fabric
        self.domain = domain
        self.receive_end = receive
        self.bind_device = bind_device
        self.pinned = pinned
        self.strict = strict
        self.rank = getattr(_RANK, "value", None)
        self.tcp = getattr(domain, "tcp", False)
        self.box: queue.Queue = queue.Queue()
        self.held: list = []
        self.peer = None
        self.closed = False
        self.flushes = 0
        with fabric.lock:
            self.index = len(fabric.channels)
            # This rank's TCP channels so far, this one included.
            self.tcp_count = self.tcp + sum(
                channel.tcp and channel.rank == self.rank for channel in fabric.channels
            )
            fabric.channels.append(self)
            domain.channels += 1

    def blob(self) -> bytes:
        key = (self.rank, "tcp" if self.tcp else self.domain.device)
        failure = self.fabric.blob_fails.get(key)
        if failure is None and self.tcp:
            failure = self.fabric.blob_fails.get((*key, self.tcp_count))
        if failure is not None:
            raise failure
        return f"{'tc' if self.tcp else 'qp'}{self.index}".encode()

    def connect(self, peer: bytes, deadline: float) -> None:
        peer_channel = self.fabric.channels[int(peer[2:])]
        if self.tcp and getattr(_RANK, "value", None) in self.fabric.tcp_unreached:
            raise TimeoutError(errno.ETIMEDOUT, "no connection")
        if self.tcp and peer_channel.domain.rank in self.fabric.tcp_unreached:
            raise ConnectionRefusedError(errno.ECONNREFUSED, "refused")
        if self.tcp and not self.receive_end and self._pin()[0] == -1:
            # The pinned dial failed: NIQL dials the plain listener, unless the end is strict.
            if self.strict:
                raise ConnectionRefusedError(errno.ECONNREFUSED, "pinned connect failed")
            with self.fabric.lock:
                self.fabric.plain_dials.append(self.domain.rank)
        self.peer = peer_channel

    def _pin(self) -> tuple[int, str]:
        # NIQL pins an end that asks with a device or, in a VRF, with the flag alone.
        asked = bool(self.bind_device) or self.pinned
        return self.fabric.pins.get(self.domain.rank, (1 if asked else 0, "ok" if asked else "off"))

    def _reaches(self) -> bool:
        if self.tcp:
            return True
        return self.fabric.one_fabric or self.domain.device == self.peer.domain.device

    def send(self, data: bytes) -> None:
        # A NIC that has not finished (``hold``) or a rail that does not reach holds an RDMA send;
        # a TCP send is the kernel's at once.
        if not self.tcp and (self.fabric.hold or not self._reaches()):
            self.held.append(data)
        else:
            self.peer.box.put(data)

    def flush(self, deadline: float) -> bool:
        self.flushes += 1
        if self.tcp:
            return True  # NIQL's TCP flush only finishes a torn frame; the close delivers the rest
        if self.peer is not None and self.peer.closed:
            with self.fabric.lock:
                self.fabric.peer_dead += 1
            return False
        if self.fabric.undelivered or not self._reaches():
            return False
        for data in self.held:
            self.peer.box.put(data)
        self.held.clear()
        return True

    def receive(self, deadline=None) -> bytes:
        import time

        until = time.monotonic() + (5 if deadline is None else max(deadline - time.monotonic(), 0))
        while True:
            try:
                return self.box.get(timeout=0.01)
            except queue.Empty:
                # TCP: what the peer wrote before it closed still arrives, then the end of the
                # stream (NIQL's -ECONNRESET). RDMA sees no close: the receive waits on.
                if self.tcp and self.peer is not None and self.peer.closed:
                    raise ConnectionResetError(errno.ECONNRESET, "the peer closed") from None
                if time.monotonic() >= until:
                    raise TimeoutError(errno.ETIMEDOUT, "no message") from None

    def info(self) -> dict:
        if self.tcp:
            pin, why = self._pin()
            # A receiving end's listeners: the plain one, and the pinned one where it asked for the
            # pin (NIQL's tcp_port and tcp_pin_port), at ports this fake derives from the rank.
            asked = bool(self.bind_device) or self.pinned
            listening = self.receive_end and self.domain.rank not in self.fabric.no_ports
            return {
                "tcp_port": 40000 + self.domain.rank if listening else 0,
                "tcp_pin_port": 50000 + self.domain.rank if listening and asked else 0,
                "transport": "tcp",
                "device": "",
                "park_cpu": -1,
                "irq_cpu": -1,
                "affine": False,
                "fabric_tier": 0,
                "tcp_pin": pin,
                "tcp_pin_why": why,
                "tcp_dev": self.bind_device or "",
            }
        return {
            "transport": "verbs",
            "device": self.domain.device,
            "port": self.domain.port,
            "park_cpu": 3,
            "irq_cpu": 3,
            "affine": True,
            "fabric_tier": self.domain.tier,
            "tcp_pin": 0,
            "tcp_pin_why": "off",
            "tcp_dev": "",
        }

    def close(self) -> None:
        # Closing a queue pair drops what the NIC has not finished; as Channel,
        # the domain closes with its last channel.
        self.held.clear()
        if not self.closed:
            self.closed = True
            with self.fabric.lock:
                self.domain.channels -= 1
                last = self.domain.channels == 0
                failure = self.fabric.close_fails.pop(self.rank, None)
            if last:
                self.domain.close()
            if failure is not None:
                raise failure


def _use_fake_niql(monkeypatch, fabric: _FakeNiql) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    monkeypatch.setattr(remote_wake, "RdmaDomain", fabric.domain)
    monkeypatch.setattr(remote_wake, "TcpDomain", fabric.tcp_domain)
    monkeypatch.setattr(remote_wake, "Channel", fabric.channel)
    # The fake fabric's own cards, never this host's, which a loadable helper would otherwise
    # read from sysfs: each rank's rail is its card of the same name.
    monkeypatch.setattr(remote_wake, "topology", fabric.topology, raising=False)
    # NIQL's wake group sends on NIQL's own endpoints, which the fake fabric has none of: the
    # leader sends in a loop, as with a helper that has no group.
    monkeypatch.setattr(
        remote_wake, "group_library", Mock(side_effect=OSError("the fake fabric has no wake group"))
    )


def _card(
    device,
    *,
    port=1,
    link="ib",
    vrf="",
    fabric=True,
    tier=1,
    why="ok",
    address="fe80::1",
    numa=0,
    netdevs=(),
):
    from tensorrt_llm._torch.pyexecutor import remote_wake

    return remote_wake.Card(
        device=device,
        port=port,
        pci="",
        link=link,
        rate_gbps=400,
        numa=numa,
        fabric=fabric,
        dist="PIX",
        tier=tier,
        why=why,
        address=address,
        netdev="",
        vrf=vrf,
        netdevs=tuple(netdevs),
    )


def _topology(*cards, choice=None, why="no-card"):
    """NIQL's view of a host's cards for one GPU (``remote_wake.topology``), choosing ``choice``."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    chosen = next(card for card in cards if card.device == choice) if choice else None
    return remote_wake.Topology(
        numa=0, gpu=None, cards=tuple(cards), choice=chosen, why="ok" if chosen else why, line=""
    )


def _described(monkeypatch, addresses: dict, vrfs: dict | None = None) -> list:
    """NIQL's description of each card's port as ``remote_wake.card_socket`` asks for it, with no
    ``local_ip``: ``addresses`` maps ``(device, port)`` to the address NIQL describes that port
    with, none where absent, and ``vrfs`` an address to the VRF of the network device that holds
    it, none where absent. A channel's own descriptor, asked with its ``local_ip``, is left to the
    ``remote_wake.describe`` in place before. Returns the ``(device, port)`` asked, in order."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    before, asked = remote_wake.describe, []

    def describe(gpu_pci, device, *, port=None, local_ip=None, **kwargs):
        if local_ip is not None:
            return before(gpu_pci, device, port=port, local_ip=local_ip, **kwargs)
        asked.append((device, port))
        address = addresses.get((device, port), "")
        vrf = (vrfs or {}).get(address, "")
        return _endpoint("host", device, "", address, port=port or 1, vrf=vrf)

    monkeypatch.setattr(remote_wake, "describe", describe)
    return asked


def _log_levels(monkeypatch) -> Mock:
    """Record idle notification's INFO and DEBUG lines in their order: one Mock whose ``info`` and
    ``debug`` stand in for the logger's (a pair's line is at DEBUG, unless something fell back)."""
    from tensorrt_llm.logger import logger

    log = Mock()
    monkeypatch.setattr(logger, "info", log.info)
    monkeypatch.setattr(logger, "debug", log.debug)
    return log


def _helper_or_skip(load, needs: str):
    """``load()`` from NIQL's helper, skipping only where there is no helper to load.

    The helper is ``TLLM_REMOTE_WAKE_LIBRARY`` or TensorRT-LLM's ``libth_common.so``, which
    the Linux build always links NIQL's objects into. A helper that is there but cannot be
    loaded, lacks an export or lays a struct out otherwise fails the test: a skip would hide
    the broken binding that these tests check.
    """
    if not os.environ.get(_remote_wake._LIBRARY_ENV) and not os.path.exists(
        _remote_wake._TH_COMMON_LIBRARY
    ):
        pytest.skip(f"needs {needs} (libth_common.so or TLLM_REMOTE_WAKE_LIBRARY)")
    return load()


def _remote_library_or_skip():
    return _helper_or_skip(_remote_wake.remote_library, "NIQL's helper")


class _SendLib:
    """NIQL's send for one channel: ``send_nowait`` returns ``result``, ``send_by`` returns
    ``finish`` (an RDMA queue that is still full returns -EAGAIN again), and ``send_complete``
    returns ``complete`` (by default ``finish``)."""

    def __init__(self, result: int, finish: int = 0, complete: int | None = None) -> None:
        self.result, self.finish = result, finish
        self.complete = finish if complete is None else complete
        self.calls: list = []

    def send_nowait(self, ep, data, length):
        self.calls.append(("send_nowait", bytes(data)))
        return self.result

    def send_complete(self, ep, deadline):
        self.calls.append(("send_complete", deadline))
        return self.complete

    def send_by(self, ep, data, length, deadline):
        self.calls.append(("send_by", bytes(data), deadline))
        return self.finish


def _measured(choice="rdma", why="faster", status=0, rdma_ns=905_000, tcp_ns=812_000):
    from tensorrt_llm._torch.pyexecutor import remote_wake

    return remote_wake.Measured(
        choice=choice, why=why, status=status, rdma_ns=rdma_ns, tcp_ns=tcp_ns, line="niql's line"
    )


def _node_wake_or_skip(impl: str) -> None:
    """Skip where this host cannot run the ``impl`` node wake; a native helper that is there but
    broken fails, as in test_cpu_wake.

    Both implementations need Linux futexes and ``/dev/shm``. ``native`` also needs its helper
    (``TLLM_NODE_WAKE_LIBRARY`` or TensorRT-LLM's ``libth_common.so``), and is skipped only where
    neither is there: a helper that cannot be loaded or lacks an export fails the test, since a
    skip would hide the broken helper.
    """
    from tensorrt_llm._torch.pyexecutor import cpu_wake

    if not cpu_wake.node_wake_supported("python"):
        pytest.skip("needs Linux futexes and /dev/shm")
    if impl != "native":
        return
    if not os.environ.get(cpu_wake._LIBRARY_ENV) and not os.path.exists(cpu_wake._DEFAULT_LIBRARY):
        pytest.skip("needs the node wake helper (libth_common.so or TLLM_NODE_WAKE_LIBRARY)")
    cpu_wake._native_library()


def _parked_on_word(thread: threading.Thread, address: int) -> bool:
    """Wait up to 5 s for ``thread`` to sleep in its futex wait on ``address``.

    A sleeping state alone does not tell (the thread may wait for the GIL), so its system call is
    read; where it cannot be for a live thread, the test is skipped. A thread that has exited
    never parked: that fails the test.
    """
    import os
    import platform
    import time

    from tensorrt_llm._torch.pyexecutor import cpu_wake

    path = f"/proc/{os.getpid()}/task/{thread.native_id}/syscall"
    expected = [str(cpu_wake._SYS_FUTEX[platform.machine()]), hex(address)]
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            with open(path) as syscall_file:
                fields = syscall_file.read().split()
        except OSError:
            if not thread.is_alive():
                pytest.fail("The waiter exited before it parked")
            pytest.skip("cannot see the waiter park: its system call is unreadable")
        if fields[:2] == expected:
            return True
        time.sleep(0.001)
    return False


def _niql_tcp_pairs(
    count: int, bind_device: str | None = None, plain_follower=False, strict=False
) -> list:
    """``count`` connected NIQL TCP channel pairs on loopback: (the leader's, the follower's).

    With ``bind_device`` both ends pin to it, telling NIQL the pair pins, as a pinned pair's
    ends do; with ``plain_follower`` only the leader does, and the follower offers only its
    plain listener. With ``strict`` the leader's end is strict, and the connects get 1 s, not 5:
    a strict end may refuse to dial at all, and the follower's admit then waits out its deadline.
    If a channel fails to open or connect, every channel opened so far closes.
    """
    from tensorrt_llm._torch.pyexecutor import remote_wake

    pin = {} if bind_device is None else {"bind_device": bind_device, "pinned": True}
    pairs = []
    opened = []  # each channel as it opens, the ends of a pair not yet complete among them
    busy = None  # a pair whose admit thread is still in NIQL: never closed under it

    def open_channel(receive, **options):
        domain = remote_wake.TcpDomain("127.0.0.1")
        try:
            channel = remote_wake.Channel(domain, receive=receive, **options)
        except BaseException:
            domain.release()
            raise
        opened.append(channel)
        return channel

    try:
        for _ in range(count):
            follower = open_channel(True, **({} if plain_follower else pin))
            leader = open_channel(False, **pin, **({"strict": True} if strict else {}))
            pairs.append((leader, follower))
            deadline = time.monotonic() + (1 if strict else 5)
            admitted = []

            def admit_one(leader=leader, follower=follower, deadline=deadline):
                try:
                    admitted.append(follower.connect(leader.blob(), deadline))
                except OSError as error:
                    admitted.append(error)

            # A daemon: a connect stuck past its join fails the test but cannot hold the
            # process's exit.
            admit = threading.Thread(target=admit_one, daemon=True)
            admit.start()
            try:
                leader.connect(follower.blob(), deadline)
            finally:
                # The admit thread's connect runs on ``follower`` with the GIL released, until
                # its deadline: nothing closes before it returns.
                admit.join(10)
                if admit.is_alive():
                    busy = pairs[-1]
            assert admitted == [None]
    except BaseException:
        for channel in opened:
            if busy is None or all(channel is not end for end in busy):
                channel.close()
        raise
    return pairs


# --------------------------------------------------------------------------- the TCP pin
# Each end describes the card that holds its socket address, both take NIQL's verdict for the pair
# from the two descriptors, and a pinned pair's TCP channels bind to their cards' network devices
# (NIQL's endpoints, which fall back to the plain path if the pinned one fails at setup, never half
# pinned).


def _endpoint(host, device, netdev, address, *, port=1, vrf="", wanted=True, idle_us=0, **pin):
    """A descriptor's bytes as NIQL lays them out, read back as ``remote_wake.Endpoint``.

    ``idle_us`` is the deepest idle state's target residency (0 unknown). ``pin`` sets the card's
    socket facts (``niql_pair_pin``): bind_ok, holders, prefix_len, route_first, rp_filter, arp_ok
    and route_dev.
    """
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    desc = remote_wake._EndpointDesc(size=ctypes.sizeof(remote_wake._EndpointDesc))
    desc.host = host.encode()
    desc.idle_residency_us = idle_us
    desc.card.device = device.encode()
    desc.card.netdev = netdev.encode()
    desc.card.ipv4 = address.encode()
    desc.card.vrf = vrf.encode()
    desc.card.port = port
    desc.card.tier = 1
    desc.card.link_layer = 1
    desc.card.nvectors = -errno.ENOENT
    desc.pin.wanted = int(wanted)
    facts = dict(
        bind_ok=1, holders=1, prefix_len=20, route_first=1, rp_filter=2, arp_ok=1, route_dev=""
    )
    facts.update(pin)
    for name, value in facts.items():
        setattr(desc.pin, name, value.encode() if isinstance(value, str) else value)
    return remote_wake.Endpoint.from_bytes(
        ctypes.string_at(ctypes.addressof(desc), ctypes.sizeof(desc))
    )
