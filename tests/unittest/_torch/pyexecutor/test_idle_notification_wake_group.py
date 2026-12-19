# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for the leader's notices sealed ahead and sent in one wake group call."""

import errno
import os
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

# _socket_paths_allowed and _own_retained_lists are autouse fixtures: importing them applies them here.
from _torch.pyexecutor.idle_notification_test_utils import (  # noqa: F401
    _RANK,
    _WAKE_DEFAULTS,
    _card,
    _fake_mpi_world,
    _FakeNiql,
    _helper_or_skip,
    _measured,
    _niql_tcp_pairs,
    _node_wake_or_skip,
    _own_retained_lists,
    _parked_on_word,
    _remote_executor,
    _run_ranks,
    _SendLib,
    _socket_paths_allowed,
    _ThreadWorld,
    _topology,
    _use_fake_niql,
)

from tensorrt_llm._torch.pyexecutor import remote_wake as _remote_wake
from tensorrt_llm._torch.pyexecutor.idle_notification import IdleRequestNotification
from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import IdleNotificationRuntime

pytestmark = pytest.mark.cpu_only


# ---------------------------------------------------------------------------
# The leader's notices sealed ahead and sent in one wake group call.


def test_open_epoch_runs_on_the_leader_right_before_its_fetch() -> None:
    calls = []
    notification = IdleRequestNotification(
        lambda notice: calls.append(("send", notice)),
        None,
        4,
        open_epoch=lambda epoch: calls.append(("open", epoch)),
    )

    def fetch():
        calls.append(("fetch",))
        return ["request"]

    for _ in range(2):
        assert notification.count(0, [], lambda count: count, fetch) == (["request"], 1)
    assert calls == [
        ("open", 0),
        ("fetch",),
        ("send", (0, True, 1)),
        ("open", 1),
        ("fetch",),
        ("send", (1, True, 1)),
    ]


def test_open_epoch_does_not_run_on_a_follower_or_a_busy_leader() -> None:
    opened = []
    follower = IdleRequestNotification(
        None, lambda: (0, True, 2), 4, open_epoch=lambda epoch: opened.append(epoch)
    )
    assert follower.count(1, [], lambda count: -1, None) == ([], 2)
    leader = IdleRequestNotification(Mock(), None, 4, open_epoch=lambda epoch: opened.append(epoch))
    assert leader.count(0, ["queued"], lambda count: count, Mock()) == (["queued"], 1)
    assert opened == []


def test_a_failed_open_epoch_fails_the_fetch_and_tells_the_followers() -> None:
    sent = []
    fetch = Mock()

    def open_epoch(epoch):
        raise OSError(errno.EIO, "sealing failed")

    notification = IdleRequestNotification(sent.append, None, 4, open_epoch=open_epoch)
    with pytest.raises(OSError, match="sealing failed"):
        notification.count(0, [], lambda count: count, fetch)
    fetch.assert_not_called()
    assert sent == [(0, False, None)]


class _GroupLibrary:
    """Stands in for NIQL's wake group (``niql_wake_group_*``).

    ``create`` records the members; ``send`` reads each frame through its
    pointer, as the native call does, and records each endpoint's post, its
    result (``results``: endpoint index to the native result, 0 by default)
    and the word's value. It returns what the native call does: how many
    members did not take their frame whole, or failed their wake.
    """

    def __init__(self, results=None, woken=0) -> None:
        self.results = results or {}
        self.woken = woken
        self.calls = []
        self.members = None
        self.freed = 0

    def create(self, options, out):
        o = options._obj
        self.members = SimpleNamespace(
            eps=[o.eps[i] for i in range(o.n_eps)],
            fds=o.n_fds,
            words=[
                (o.words[i].word, o.words[i].waiters, o.words[i].flags) for i in range(o.n_words)
            ],
        )
        out._obj.value = 0x5000
        return 0

    def _word(self, value, results):
        if self.members.words:
            results[len(self.members.eps)] = self.woken
            return value
        return None

    def send(self, group, bufs, lens, value, results):
        import ctypes

        posted = []
        for i, endpoint in enumerate(self.members.eps):
            posted.append((endpoint, ctypes.string_at(bufs[i], lens[i])))
            results[i] = self.results.get(i, 0)
        self.calls.append(
            SimpleNamespace(kind="send", posted=posted, value=self._word(value, results))
        )
        failed_wake = bool(self.members.words) and self.woken < 0
        return sum(results[i] != 0 for i in range(len(self.members.eps))) + failed_wake

    def free(self, group):
        self.freed += 1


def _channel(endpoint: int, lib=None):
    """A follower's channel as the group sees it: its endpoint, and the calls that finish a send."""
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    channel = object.__new__(remote_wake.Channel)
    channel._ep = ctypes.c_void_p(endpoint)
    channel._lib = lib if lib is not None else _SendLib(0)
    return channel


@pytest.mark.parametrize("waiters", [0x64, None])
def test_group_sends_every_notice_and_the_node_value_in_one_call(monkeypatch, waiters) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    keys = [remote_wake.new_key() for _ in range(3)]
    followers = [(rank, _channel(0x1000 + rank), keys[rank - 1]) for rank in (1, 2, 3)]
    library = _GroupLibrary(woken=1)
    # A native node group's word has a waiter count; a Python group's has none.
    fanout = remote_wake.NoticeFanout(library, followers, (0x20, waiters))
    assert library.members.words == [(0x20, waiters, remote_wake._WAKE_STORE)]
    assert library.members.fds == 0
    prepared = remote_wake.notice_record(2, True, 0)
    fanout.prepare([prepared, remote_wake.notice_record(2, True, None)])
    # Every record sealed from here on: the prepared one goes out as it was sealed ahead.
    seal, sealed = remote_wake.seal, []

    def counted(key: bytes, record: bytes) -> bytes:
        sealed.append(record)
        return seal(key, record)

    monkeypatch.setattr(remote_wake, "seal", counted)
    fanout.send(prepared, 5)
    assert sealed == [], sealed
    # A record that was not prepared is sealed when it is sent, once for each follower.
    unprepared = remote_wake.notice_record(2, True, 7)
    fanout.send(unprepared, 6)
    assert sealed == [unprepared] * 3, sealed
    for call, record in zip(library.calls, (prepared, unprepared)):
        assert call.posted == [(0x1000 + rank, seal(keys[rank - 1], record)) for rank in (1, 2, 3)]
    assert [call.value for call in library.calls] == [5, 6]
    assert (fanout.publishes, fanout.wakes) == (2, 2)


def test_group_members_are_every_follower_in_rank_order() -> None:
    """RDMA and TCP followers alike are the group's endpoints, in rank order, and each endpoint
    gets its own follower's record. The order NIQL sends in within its one call (RDMA posts before
    TCP sends) is NIQL's own and is not checked here: this stand-in visits members in order."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    keys = [remote_wake.new_key() for _ in range(4)]
    followers = [(rank, _channel(0x1000 + rank), keys[rank - 1]) for rank in (1, 2, 3, 4)]
    library = _GroupLibrary()
    fanout = remote_wake.NoticeFanout(library, followers, None)
    assert library.members.eps == [0x1001, 0x1002, 0x1003, 0x1004]
    record = remote_wake.notice_record(4, True, 2)
    fanout.prepare([record])
    fanout.send(record)
    (call,) = library.calls
    assert [
        remote_wake.open_notice(keys[k], data, 4) for k, (_, data) in enumerate(call.posted)
    ] == [(4, True, 2)] * 4


@pytest.mark.parametrize(
    "result, finish",
    [(10, ["send_complete"]), (-errno.EAGAIN, ["send_by"])],
    ids=["torn", "refused"],
)
def test_group_finishes_a_torn_or_refused_tcp_frame(result, finish) -> None:
    """A TCP follower's frame the kernel took in part is finished by niql_remote_send_complete; one
    it took none of goes by niql_remote_send_by, the whole sealed notice. The others are
    untouched."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    libs = [_SendLib(0), _SendLib(0)]
    keys = [remote_wake.new_key() for _ in libs]
    followers = [
        (rank, _channel(0x1000 + rank, lib), key)
        for rank, (lib, key) in enumerate(zip(libs, keys), start=1)
    ]
    fanout = remote_wake.NoticeFanout(_GroupLibrary(results={1: result}), followers, None)
    record = remote_wake.notice_record(0, True, 1)
    fanout.send(record)
    assert libs[0].calls == []
    assert [call[0] for call in libs[1].calls] == finish
    if finish == ["send_by"]:
        assert libs[1].calls[0][1] == remote_wake.seal(keys[1], record)


def test_group_finishes_every_follower_by_one_deadline(monkeypatch) -> None:
    """The finishes of one fanout share one deadline, _FINISH_S from when they start: the call
    waits at most that long, however many followers need one. Fail-before: each waited with no
    deadline."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    clock = iter([100.0, 107.0])
    monkeypatch.setattr(remote_wake, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    libs = [_SendLib(0), _SendLib(0)]
    followers = [
        (rank, _channel(0x1000 + rank, lib), remote_wake.new_key())
        for rank, lib in enumerate(libs, start=1)
    ]
    library = _GroupLibrary(results={0: 10, 1: -errno.EAGAIN})
    remote_wake.NoticeFanout(library, followers, None).send(remote_wake.notice_record(0, True, 1))
    deadline = int((100.0 + remote_wake._FINISH_S) * 1e9)
    assert libs[0].calls == [("send_complete", deadline)]
    assert [call[0::2] for call in libs[1].calls] == [("send_by", deadline)]


def test_group_raises_a_failed_send_or_publish() -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    followers = [(rank, _channel(0x1000 + rank), remote_wake.new_key()) for rank in (1, 2)]
    record = remote_wake.notice_record(0, True, 1)
    library = _GroupLibrary(results={1: -errno.ECONNRESET})
    with pytest.raises(ConnectionResetError, match="niql_remote_send_nowait"):
        remote_wake.NoticeFanout(library, followers, None).send(record)
    # Every follower was still tried in the one call.
    assert len(library.calls[0].posted) == 2
    library = _GroupLibrary(woken=-errno.EFAULT)
    with pytest.raises(OSError) as raised:
        remote_wake.NoticeFanout(library, followers, (1, 2)).send(record, 3)
    assert raised.value.errno == errno.EFAULT


def test_group_finishes_every_follower_before_it_raises() -> None:
    """A follower whose send failed stops neither a later follower's torn frame nor the publish's
    count: the first failure is raised after them."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    libs = [_SendLib(0), _SendLib(0), _SendLib(0)]
    followers = [
        (rank, _channel(0x1000 + rank, lib), remote_wake.new_key())
        for rank, lib in enumerate(libs, start=1)
    ]
    library = _GroupLibrary(results={0: -errno.ECONNRESET, 1: 10}, woken=1)
    fanout = remote_wake.NoticeFanout(library, followers, (1, 2))
    with pytest.raises(ConnectionResetError, match="niql_remote_send_nowait"):
        fanout.send(remote_wake.notice_record(0, True, 1), 3)
    assert [call[0] for call in libs[1].calls] == ["send_complete"]
    assert libs[0].calls == libs[2].calls == []
    assert (fanout.publishes, fanout.wakes) == (1, 1)


def test_group_runs_no_python_per_follower_when_every_frame_went_whole(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    finished = []
    monkeypatch.setattr(remote_wake, "_finish_send", lambda *args: finished.append(args[2]))
    followers = [(rank, _channel(0x1000 + rank), remote_wake.new_key()) for rank in (1, 2, 3)]
    record = remote_wake.notice_record(0, True, 1)
    remote_wake.NoticeFanout(_GroupLibrary(), followers, None).send(record)
    assert finished == []
    # One torn frame: each follower's result is then looked at, the whole ones' doing nothing.
    remote_wake.NoticeFanout(_GroupLibrary(results={2: 10}), followers, None).send(record)
    assert finished == [0, 0, 10]


def test_group_closes_once() -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    library = _GroupLibrary()
    fanout = remote_wake.NoticeFanout(library, [(1, _channel(0x1001), b"k" * 32)], None)
    fanout.close()
    fanout.close()
    assert library.freed == 1


def test_group_binding_keeps_the_gil(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    bound = []

    def bind(path, signatures, prefix):
        bound.append((path, signatures, prefix))
        return SimpleNamespace()

    monkeypatch.setattr(remote_wake, "bind_native", bind)
    monkeypatch.setenv("TLLM_REMOTE_WAKE_LIBRARY", "/opt/helper/libwake.so")
    remote_wake._load_group.cache_clear()
    try:
        remote_wake.group_library()
    finally:
        remote_wake._load_group.cache_clear()
    assert {path for path, _, _ in bound} == {"/opt/helper/libwake.so"}
    (group,) = bound
    # The third field is "releases the GIL".
    assert group[2] == "niql_wake_group_"
    assert all(spec[2] is False for spec in group[1].values())


def test_a_helper_that_lacks_a_bound_function_does_not_load(monkeypatch) -> None:
    """The remote tier binds every NIQL function it calls when it loads the helper, the TCP route
    query by source address (NIQL ABI 2.7, 1.0.0-rc8.32) among them: a helper that lacks one, as
    an older one does, is refused whole, and the error names the function."""
    from tensorrt_llm._torch.pyexecutor import cpu_wake, remote_wake

    missing = "niql_remote_egress_route_from"
    bound = {
        **remote_wake._SIGNATURES,
        **remote_wake._PATH_SIGNATURES,
        **remote_wake._TOPOLOGY_SIGNATURES,
    }
    assert missing in bound

    class Helper:
        """A library that exports every function the remote tier binds but ``missing``."""

        def __init__(self, path):
            for name in bound:
                if name != missing:
                    setattr(self, name, SimpleNamespace())

    # As bind_native reaches them: its own CDLL and PyDLL loads.
    monkeypatch.setattr(cpu_wake.ctypes, "CDLL", Helper)
    monkeypatch.setattr(cpu_wake.ctypes, "PyDLL", Helper)
    remote_wake._load.cache_clear()
    try:
        with pytest.raises(OSError, match=f"/x/libniql.so does not export {missing}"):
            remote_wake._load("/x/libniql.so")
    finally:
        remote_wake._load.cache_clear()


def _group_send_world(monkeypatch, send, library):
    """A three-rank RDMA world on the fake fabric whose leader's send is ``send``.

    Returns:
        The ranks' results and the groups the leader made, each with its log
        of ``prepare``, ``send`` and ``close`` calls.
    """
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    made = []

    class RecordingGroup:
        def __init__(self, library, followers, word):
            self.followers = followers
            self.word = word
            self.log = []
            made.append(self)

        def prepare(self, records):
            self.log.append(("prepare", list(records)))

        def send(self, record, value=0):
            self.log.append(("send", record))
            for _, channel, key in self.followers:
                channel.send(remote_wake.seal(key, record))

        def close(self):
            self.log.append(("close",))

    monkeypatch.setattr(remote_wake, "NoticeFanout", RecordingGroup)
    monkeypatch.setattr(remote_wake, "group_library", library)
    size = 3
    world = _ThreadWorld(size)
    tiers = [runtime.WakeTier.REMOTE] * size

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm,
            "192.0.2.1" if rank else None,
            tiers,
            None,
            remote=("rdma",),
            send=send,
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
        return seen

    return _run_ranks(size, run), made


def test_auto_send_seals_ahead_and_sends_once_per_notice(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    results, made = _group_send_world(monkeypatch, "auto", lambda: SimpleNamespace())
    assert results[0] == [(["first"], 1), (["second", "third"], 2)]
    assert all(seen == [([], 1), ([], 2)] for seen in results[1:])
    (group,) = made
    assert group.word is None
    assert [rank for rank, _, _ in group.followers] == [1, 2]

    def presealed(epoch):
        return [remote_wake.notice_record(epoch, True, c) for c in runtime._PRESEALED_COUNTS]

    assert group.log == [
        ("prepare", presealed(0)),
        ("send", remote_wake.notice_record(0, True, 1)),
        ("prepare", presealed(1)),
        ("send", remote_wake.notice_record(1, True, 2)),
        ("close",),
    ]


def test_auto_send_without_the_group_keeps_the_loop(monkeypatch) -> None:
    from tensorrt_llm.logger import logger

    def missing():
        raise OSError(errno.ENOENT, "libth_common.so does not export niql_wake_group_create")

    with patch.object(logger, "info") as info:
        results, made = _group_send_world(monkeypatch, "auto", missing)
    assert made == []
    assert results[0] == [(["first"], 1), (["second", "third"], 2)]
    assert all(seen == [([], 1), ([], 2)] for seen in results[1:])
    assert any(
        "leader's send: loop (wake group unavailable" in str(call.args[0])
        for call in info.call_args_list
    )


def test_loop_send_makes_no_group(monkeypatch) -> None:
    """The loop sends each follower's notice in turn, with no wake group, and every follower takes
    the leader's counts from its notices."""
    results, made = _group_send_world(
        monkeypatch, "loop", Mock(side_effect=AssertionError("group loaded"))
    )
    assert made == []
    assert results[0] == [(["first"], 1), (["second", "third"], 2)]
    assert all(seen == [([], 1), ([], 2)] for seen in results[1:])


def test_every_rank_takes_the_leaders_wake_switches(monkeypatch) -> None:
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"], ["auto", "auto"], [("1",), _WAKE_DEFAULTS]],
        lambda value: [(None, False), value],
    )
    monkeypatch.setattr(runtime.socket, "gethostname", Mock(return_value="worker.example"))
    monkeypatch.setattr(runtime.socket, "socket", MagicMock())
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    # The follower's fabric card holds its socket address.
    card = _card("mlx5_0", link="roce", tier=2, address="192.0.2.1", netdevs=("eth0",))
    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value="0002:81:00.0"))
    monkeypatch.setattr(
        runtime.remote_wake, "topology", Mock(return_value=_topology(card, choice="mlx5_0"))
    )
    result = runtime.prepare_idle_notification(executor)
    assert isinstance(result, IdleNotificationRuntime)
    assert result._address == "192.0.2.1"
    # This follower offers its own (unset) value, with its short host name, and takes the
    # leader's: the front end allowed. The send and the measure take no switch.
    assert comm.allgather.call_args_list[2].args[0] == (*_WAKE_DEFAULTS, "worker")
    assert result._allow_frontend is True
    assert (result._send, result._measure) == ("auto", True)


def test_removed_switches_are_not_read(monkeypatch) -> None:
    """The release dropped the fan-out, send and measure switches: whatever the environment holds,
    no rank gathers or checks them, the tiers come from the node, and the group takes the wake
    group's send and the measure."""
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm, _ = _fake_mpi_world(
        monkeypatch, 1, [["auto", "auto"], ["auto", "auto"]], lambda value: [(None, False), value]
    )
    for name, value in (("_FANOUT", "socket"), ("_SEND", "loop"), ("_MEASURE", "on")):
        monkeypatch.setenv(f"TLLM_MPI_IDLE_NOTIFICATION{name}", value)
    monkeypatch.setattr(runtime.socket, "gethostname", Mock(return_value="worker.example"))
    monkeypatch.setattr(runtime.socket, "socket", MagicMock())
    select = Mock(return_value=([runtime.WakeTier.REMOTE] * 2, None))
    monkeypatch.setattr(runtime, "_select_wake_tiers", select)
    card = _card("mlx5_0", link="roce", tier=2, address="192.0.2.1", netdevs=("eth0",))
    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value="0002:81:00.0"))
    monkeypatch.setattr(
        runtime.remote_wake, "topology", Mock(return_value=_topology(card, choice="mlx5_0"))
    )
    result = runtime.prepare_idle_notification(executor)
    assert isinstance(result, IdleNotificationRuntime)
    assert (result._send, result._measure) == ("auto", True)
    select.assert_called_once_with(comm, 1, eligible=True)
    # The wake allgather sends this rank's wake switches and its short host name, and nothing more.
    wake = comm.allgather.call_args_list[2].args[0]
    assert wake == (*_WAKE_DEFAULTS, "worker"), wake
    assert all(
        not str(call.args[0]).startswith(("socket", "loop", "on"))
        for call in comm.allgather.call_args_list
    )


def test_a_measured_pairs_line_has_both_medians_the_choice_and_why() -> None:
    """The verdict at DEBUG with both medians; no verdict at INFO, with why, as the pair is then set
    up again on RDMA alone."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    assert runtime._measure_state(_measured(choice="tcp")) == (
        False,
        "measured rdma 905 µs vs tcp 812 µs, chose tcp",
    )
    tie = _measured(choice="rdma", why="tie", rdma_ns=520_400, tcp_ns=514_000)
    assert runtime._measure_state(tie) == (
        False,
        "measured rdma 520 µs vs tcp 514 µs, chose rdma (within the tie band, which rdma keeps)",
    )
    failed = _measured(choice=None, why="failed", status=-errno.ETIMEDOUT, rdma_ns=0, tcp_ns=0)
    assert runtime._measure_state(failed) == (
        True,
        f"no measure verdict ({os.strerror(errno.ETIMEDOUT)}); set up again on rdma alone",
    )


def test_each_pair_keeps_a_verdict_only_when_both_its_ends_hold_it() -> None:
    """One allgather of the leader's verdicts and each measured follower's answer: a pair whose
    ends agree keeps its verdict; one whose ends disagree (an answer failed where the leader has a
    verdict) has none, with the failing end's status. Every rank ends with the same view."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    world = _ThreadWorld(5)
    failed = _measured(choice=None, why="failed", status=-errno.ETIMEDOUT, rdma_ns=0, tcp_ns=0)
    leader = {
        1: _measured(choice="tcp"),
        2: _measured(choice="rdma"),
        3: _measured(choice="rdma"),
        4: failed,
    }
    answers = {1: _measured(choice="tcp"), 2: _measured(choice="rdma"), 3: failed, 4: failed}

    def run(rank):
        mine = leader if rank == 0 else answers[rank]
        return runtime._agree_measures(world.comm(rank), rank, [1, 2, 3, 4], mine)

    results = _run_ranks(5, run)
    assert all(result == results[0] for result in results)
    agreed = results[0]
    assert [agreed[rank].choice for rank in (1, 2, 3, 4)] == ["tcp", "rdma", None, None]
    assert agreed[3].status == agreed[4].status == -errno.ETIMEDOUT
    assert world.kinds == [["allgather"]] * 5


@pytest.mark.parametrize(
    "index, value, message",
    [
        (0, "2", "front-end socket notices must be 0 or 1"),
        (0, "on", "front-end socket notices must be 0 or 1"),
    ],
)
def test_wake_switches_are_checked_on_every_rank(monkeypatch, index, value, message) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    wake = list(_WAKE_DEFAULTS)
    wake[index] = value
    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        0,
        [["auto", "auto"], ["auto", "auto"], [_WAKE_DEFAULTS, tuple(wake)]],
    )
    with pytest.raises(ValueError, match=f"{message} on every rank"):
        runtime.prepare_idle_notification(executor)
    comm.Dup.assert_not_called()


def _group_library_or_skip():
    return _helper_or_skip(_remote_wake.group_library, "the helper's NIQL wake group")


def test_a_broken_node_wake_helper_fails_rather_than_skips(monkeypatch, tmp_path) -> None:
    """A native node wake helper that is there but cannot be loaded fails the native cases; only
    a host without futexes or /dev/shm, or without any helper, skips them. Fail-before: the native
    cases asked node_wake_supported, which answers False for a broken helper, and skipped."""
    from tensorrt_llm._torch.pyexecutor import cpu_wake

    if not cpu_wake.node_wake_supported("python"):
        pytest.skip("needs Linux futexes and /dev/shm")
    broken = tmp_path / "libth_common.so"
    broken.write_text("not a library\n")
    monkeypatch.setenv(cpu_wake._LIBRARY_ENV, str(broken))
    assert not cpu_wake.node_wake_supported("native")
    with pytest.raises(OSError):
        _node_wake_or_skip("native")
    _node_wake_or_skip("python")


@pytest.mark.skipif(sys.platform != "linux", reason="reads the waiter's system call in /proc")
def test_a_waiter_that_exits_before_it_parks_on_its_word_fails() -> None:
    # A wait that returns at once (a regression) leaves no system call to read: a failure, not
    # an unreadable park. Fail-before: it skipped.
    thread = threading.Thread(target=lambda: None)
    thread.start()
    thread.join()
    with pytest.raises(pytest.fail.Exception, match="exited before it parked"):
        try:
            _parked_on_word(thread, 0)
        except pytest.skip.Exception as skipped:
            pytest.fail(f"skipped, not failed: {skipped}")


def _parked(thread: threading.Thread) -> bool:
    """Wait up to 5 s for ``thread`` to sleep in a system call."""
    import os
    import time

    stat_path = f"/proc/{os.getpid()}/task/{thread.native_id}/stat"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with open(stat_path) as stat_file:
            if stat_file.read().rsplit(")", 1)[1].split()[0] == "S":
                return True
        time.sleep(0.001)
    return False


@pytest.mark.parametrize(
    "bind_device, pinned, strict, options",
    [
        (None, False, False, None),
        ("ib_p1r1", True, False, (1, b"ib_p1r1")),
        ("", True, False, (1, None)),
        ("ib_p1r1", True, True, (3, b"ib_p1r1")),
    ],
    ids=["unpinned", "pinned", "vrf_end", "strict"],
)
def test_a_channel_passes_niql_the_pairs_pin(bind_device, pinned, strict, options) -> None:
    """An end of a pinned pair passes NIQL_REMOTE_EP_PIN with its device, or, in a VRF, with no
    device to bind; a strict dialing end adds NIQL_REMOTE_EP_PIN_STRICT; an unpinned end passes
    no options. Fail-before: there was no flag, an end in a VRF passed nothing, and there was no
    strict end."""
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    opened = []

    def open_ep(handle, role, opts, out):
        opened.append(None if opts is None else (opts._obj.flags, opts._obj.bind_device))
        return 0

    domain = SimpleNamespace(
        _lib=SimpleNamespace(open_ep=open_ep), _handle=ctypes.c_void_p(1), _channels=0
    )
    remote_wake.Channel(
        domain, receive=not strict, bind_device=bind_device, pinned=pinned, strict=strict
    )
    assert opened == [options]
    assert domain._channels == 1


def test_a_channel_allocates_its_buffers_before_niql_opens_its_endpoint(monkeypatch) -> None:
    """A channel's receive buffers are allocated before NIQL opens its endpoint: an allocation
    that fails leaves no open endpoint, which nothing would close, and its domain counts no
    channel, so the domain still closes when released. Fail-before: NIQL had opened the
    endpoint, and the domain had counted it, when the allocation failed."""
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    open_ep = Mock(return_value=0)
    domain = SimpleNamespace(
        _lib=SimpleNamespace(open_ep=open_ep), _handle=ctypes.c_void_p(1), _channels=0
    )
    monkeypatch.setattr(ctypes, "create_string_buffer", Mock(side_effect=MemoryError))
    with pytest.raises(MemoryError):
        remote_wake.Channel(domain, receive=True)
    open_ep.assert_not_called()
    assert domain._channels == 0


@pytest.mark.parametrize("impl", ["native", "python"])
def test_the_wake_group_notifies_every_tcp_follower_and_wakes_the_node(impl) -> None:
    """NIQL for real: each follower's sealed notice on its TCP channel, then the node value, which
    wakes the same-node waiter parked on its word. The waiter's own bound is far past the join's,
    so only the group's wake ends it in time, and the group reports the wake. Fail-before: the
    waiter's bound ran out within the join, so a fanout that stored the value without the wake
    passed too."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake
    from tensorrt_llm._torch.pyexecutor.cpu_wake import NodeWakeGroup

    library = _group_library_or_skip()
    _node_wake_or_skip(impl)
    pairs = _niql_tcp_pairs(3)
    keys = [remote_wake.new_key() for _ in pairs]
    followers = [
        (rank, leader, key) for rank, ((leader, _), key) in enumerate(zip(pairs, keys), start=1)
    ]
    group = fanout = waiter = None
    try:
        group = NodeWakeGroup.create(impl=impl)
        # The native group's word carries its waiter count; the Python group's does not.
        fanout = remote_wake.NoticeFanout(library, followers, group.wake_word())
        notice = remote_wake.notice_record(6, True, 2)
        fanout.prepare([notice])
        seen = []
        # A daemon: a waiter still parked when the test fails cannot hold the process's exit.
        waiter = threading.Thread(target=lambda: seen.append(group.wait(0, 60.0)), daemon=True)
        waiter.start()
        assert _parked_on_word(waiter, group._address)
        fanout.send(notice, runtime._node_notice(6, True, 2))
        waiter.join(5)
        assert not waiter.is_alive() and seen == [runtime._node_notice(6, True, 2)]
        for (_, follower), key in zip(pairs, keys):
            data = follower.receive(time.monotonic() + 5)
            assert remote_wake.open_notice(key, data, 6) == (6, True, 2)
        assert (fanout.publishes, fanout.wakes) == (1, 1)
    finally:
        if fanout is not None:
            fanout.close()
        # The waiter's wait is on this group's mapping: release it if it still waits, and close
        # after it.
        if waiter is not None and waiter.ident is not None:
            if waiter.is_alive() and group is not None:
                group.publish(runtime._node_notice(7, True, 0))
            waiter.join(10)
        if group is not None and (waiter is None or not waiter.is_alive()):
            group.close()
        for leader, follower in pairs:
            leader.close()
            follower.close()
