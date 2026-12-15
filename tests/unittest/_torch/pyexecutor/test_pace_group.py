# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests of the group pace (pace_group.PaceGroup) on its real transports.

On one host: the pace's own node word and the leader's eventfd, handed to the
follower as setup hands it. Across hosts: wake-only NIQL TCP pairs on loopback,
a go pair and a relay pair, as idle notification's setup opens them. Each rank
gets its own doorbell (TransferProgress), as each process has its own.
"""

import contextlib
import ctypes
import errno
import multiprocessing
import os
import select
import signal
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.disaggregation.progress import TransferProgress
from tensorrt_llm._torch.pyexecutor import pace_group, remote_wake
from tensorrt_llm._torch.pyexecutor.cpu_wake import NodeWakeGroup, WakeTier, node_wake_supported
from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import _SocketAddress
from tensorrt_llm._torch.pyexecutor.pace_group import PaceGroup

pytestmark = pytest.mark.cpu_only


def _doorbell() -> TransferProgress:
    """A started doorbell, skipped only where the platform has no eventfd or poll: a start that
    fails where it has them fails the test."""
    if not TransferProgress.supported():
        pytest.skip("needs eventfd and poll")
    progress = TransferProgress()
    assert progress.start(), "the doorbell did not start where eventfd and poll exist"
    return progress


def _close_doorbells(*doorbells: TransferProgress) -> None:
    """Stop test doorbells and close their eventfds. A pace group's close releases its own word,
    channels and hand-off, not the doorbell it paces on."""
    for progress in doorbells:
        progress.stop(5)
        os.close(progress.fileno())


def _node_ranks():
    """A leader and a same-node follower: the pace word, and the leader's eventfd handed over. A
    setup that fails closes what it opened, the word's segment too."""
    if not node_wake_supported():
        pytest.skip("needs the node wake tier")
    with contextlib.ExitStack() as opened:
        lead = _doorbell()
        opened.callback(_close_doorbells, lead)
        follow = _doorbell()
        opened.callback(_close_doorbells, follow)
        word = NodeWakeGroup.create()
        opened.callback(word.close)
        peer = NodeWakeGroup.attach(word.name, word.nonce)
        opened.callback(peer.close)
        leader_fd = os.dup(lead.fileno())
        opened.callback(os.close, leader_fd)
        leader = PaceGroup(lead, leader=True, word=word)
        follower = PaceGroup(follow, leader=False, word=peer, leader_fd=leader_fd)
        opened.pop_all()  # the groups and the fixture close them from here on
    return lead, follow, leader, follower


def _helper_or_skip(load, needs: str):
    """``load()`` from NIQL's helper, skipping only where there is no helper to load.

    The helper is ``TLLM_REMOTE_WAKE_LIBRARY`` or TensorRT-LLM's ``libth_common.so``. One that is
    there but cannot be loaded or lacks an export fails the test, as in the idle-notification
    tests: a skip would hide the broken helper that these tests drive.
    """
    if not os.environ.get(remote_wake._LIBRARY_ENV) and not os.path.exists(
        remote_wake._TH_COMMON_LIBRARY
    ):
        pytest.skip(f"needs {needs} (libth_common.so or TLLM_REMOTE_WAKE_LIBRARY)")
    return load()


def _needs_niql():
    _helper_or_skip(remote_wake.remote_library, "NIQL's helper")


def _wake_channel(receive: bool) -> remote_wake.Channel:
    """A wake-only NIQL TCP channel on loopback, in a domain of its own that closes with it. A
    domain whose channel fails to open is released."""
    domain = remote_wake.TcpDomain("127.0.0.1")
    try:
        return remote_wake.Channel(domain, receive=receive, wake=True)
    except BaseException:
        domain.release()
        raise


def _wake_pair():
    """A connected wake-only NIQL TCP pair on loopback: (writer, reader). A setup that fails
    closes what it opened, except a reader whose admit thread may still be in NIQL's connect on
    it, which stays open for the process's exit. The admit thread uses the reader and the
    writer's blob alone, so the writer can close whatever that thread is doing."""
    _needs_niql()
    reader = _wake_channel(receive=True)
    writer = admit = None
    try:
        writer = _wake_channel(receive=False)
        deadline = time.monotonic() + 5
        admitted = []
        blob = writer.blob()
        admit = threading.Thread(target=lambda: admitted.append(reader.connect(blob, deadline)))
        admit.start()
        writer.connect(reader.blob(), deadline)
        admit.join(5)
        assert admitted == [None]
    except BaseException:
        # The admit thread's connect runs on the reader with the GIL released, until its deadline:
        # the reader is not freed under it.
        admitting = False
        if admit is not None and admit.ident is not None:
            admit.join(10)
            admitting = admit.is_alive()
        if writer is not None:
            writer.close()
        if not admitting:
            reader.close()
        raise
    return writer, reader


def _wake_pairs(count: int, opened: contextlib.ExitStack) -> list:
    """``count`` wake pairs (_wake_pair), each one's close registered on ``opened`` as it opens."""
    pairs = []
    for _ in range(count):
        writer, reader = _wake_pair()
        opened.callback(reader.close)
        opened.callback(writer.close)
        pairs.append((writer, reader))
    return pairs


def _group_library():
    """NIQL's wake group, from the helper that opens the channels."""
    _needs_niql()
    return _helper_or_skip(remote_wake.group_library, "NIQL's wake group")


def _remote_ranks():
    """A leader and a remote follower: a go pair and a relay pair, each with its own key. The
    leader's go goes through its wake group, as setup builds it. A setup that fails closes what it
    opened."""
    library = _group_library()
    with contextlib.ExitStack() as opened:
        lead = _doorbell()
        opened.callback(_close_doorbells, lead)
        follow = _doorbell()
        opened.callback(_close_doorbells, follow)
        (go_writer, go_reader), (relay_writer, relay_reader) = _wake_pairs(2, opened)
        go_key, relay_key = remote_wake.new_key(), remote_wake.new_key()
        go = [(1, go_writer, go_key)]
        fanout = remote_wake.NoticeFanout(library, go, None)
        opened.callback(fanout.close)
        leader = PaceGroup(
            lead, leader=True, go=go, relays=[(1, relay_reader, relay_key)], fanout=fanout
        )
        follower = PaceGroup(
            follow,
            leader=False,
            go=[(1, go_reader, go_key)],
            relays=[(1, relay_writer, relay_key)],
        )
        opened.pop_all()  # the groups and the fixture close them from here on
    return lead, follow, leader, follower


_pacers: list = []
"""The threads that _pacing started, which the ranks fixture joins before it closes a follower."""


def _pacing(group: PaceGroup, progress: TransferProgress, epoch: int, timeout=None, since=None):
    """Run ``group.pace`` in a thread; returns (thread, list that gets its end time).

    The pass's snapshot of the ring count is taken here, before the thread starts, so a ring the
    test makes after this call is always after the snapshot; ``since`` gives an earlier one. The
    end time is recorded only when the pace returns."""
    ended = []
    if since is None:
        since = progress.rings()

    def run():
        group.pace(epoch, since, timeout)
        ended.append(time.monotonic())

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    _pacers.append(thread)
    return thread, ended


@pytest.fixture(params=["node", "tcp"])
def ranks(request):
    lead, follow, leader, follower = _node_ranks() if request.param == "node" else _remote_ranks()
    _pacers.clear()
    yield lead, follow, leader, follower
    # The leader closes first: its word's or go end's close wakes a follower still pacing. The
    # follower's word or endpoint closes only once no pace of it runs; one still running keeps
    # them for the process's exit, and fails the test. A close that raises still leaves the rest
    # of this order to run, and its error is raised after it.
    try:
        leader.close()
    finally:
        pacing = list(_pacers)
        _pacers.clear()
        for thread in pacing:
            thread.join(5)
        stuck = any(thread.is_alive() for thread in pacing)
        try:
            if not stuck:
                try:
                    follower.close()
                finally:
                    _close_doorbells(follow)
        finally:
            _close_doorbells(lead)
    assert not stuck, "a follower's pace outlived the leader's close"


def test_go_ends_the_followers_pace(ranks):
    """Go releases a follower that waits for it. Fail-before (a timer): a follower that started late
    read a go already sent, and one that left before go passed with a negative wait."""
    lead, follow, leader, follower = ranks
    waiting = _wait_for_go(follower, 1)
    thread, ended = _pacing(follower, follow, 1)
    assert waiting.wait(5), "the follower did not wait for go"
    assert not ended, "the follower left before go"
    start = time.monotonic()
    leader.pace(1, lead.rings(), 0.01)  # its deadline ends its wait, then go
    thread.join(5)
    assert ended and start <= ended[0] < start + 0.5


def test_a_followers_ring_ends_the_groups_pace(ranks):
    """The follower's progress (its transfer finishing) is relayed, and the leader's go ends both
    paces. The ring comes once the follower waits for go, so it is relayed from the ring itself,
    not by the pace's start for a ring since its snapshot. Fail-before (a timer): a follower that
    started late took the snapshot path, and the test passed with no relay from a ring."""
    lead, follow, leader, follower = ranks
    waiting = _wait_for_go(follower, 1)
    thread, ended = _pacing(follower, follow, 1)
    assert waiting.wait(5), "the follower did not wait for go"
    follow.ring()
    start = time.monotonic()
    leader.pace(1, lead.rings(), 5.0)
    took = time.monotonic() - start
    thread.join(5)
    assert took < 0.5, f"the leader waited {took:.3f} s"
    assert ended


def test_a_ring_since_the_snapshot_is_relayed_at_once(ranks):
    """A follower that rang after its pass's snapshot relays before it waits."""
    lead, follow, leader, follower = ranks
    since = follow.rings()
    follow.ring()
    thread, ended = _pacing(follower, follow, 1, since=since)
    start = time.monotonic()
    leader.pace(1, lead.rings(), 5.0)
    assert time.monotonic() - start < 0.5
    thread.join(5)
    assert ended


def test_the_leaders_own_ring_ends_its_wait_and_the_followers(ranks):
    """A request put on the leader's queue (a shutdown, too) rings it: go follows at once. The ring
    comes once the leader polls, so it ends a wait that has parked. Fail-before (a timer): a ring
    before the leader's wait ended its pace at the count's re-check, with no parked wait to end."""
    lead, follow, leader, follower = ranks
    thread, ended = _pacing(follower, follow, 1)
    since = lead.rings()  # before the ring can come
    polling = _poll_signal(leader)
    ringer = _once_polling(polling, lead.ring)
    try:
        start = time.monotonic()
        leader.pace(1, since, None)
        took = time.monotonic() - start
    finally:
        ringer.join(10)  # it rings within its 5 s wait for the poll, or not at all
    thread.join(5)
    assert polling.is_set(), "the leader never polled"
    assert took < 0.5 and ended


def test_the_leader_ends_every_pace_within_its_bound(ranks):
    lead, follow, leader, follower = ranks
    thread, ended = _pacing(follower, follow, 1)
    start = time.monotonic()
    leader.pace(1, lead.rings(), None)
    took = time.monotonic() - start
    thread.join(5)
    assert pace_group.LEADER_BOUND_S - 0.05 <= took < pace_group.LEADER_BOUND_S + 0.5
    assert ended


def _waits_again(follower: PaceGroup) -> threading.Event:
    """Set when the follower starts its second wait for go in a pace: it has read the first go
    (its word's value, or its go channel's record) and waits on."""
    started = threading.Event()
    calls = []
    if follower._word is not None:
        owner, name = follower._word, "wait"
    else:
        owner, name = follower._go[0][1], "receive"
    real = getattr(owner, name)

    def counted(*args, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            started.set()
        return real(*args, **kwargs)

    setattr(owner, name, counted)
    return started


def test_a_stale_go_costs_a_wake_not_a_pace(ranks, monkeypatch):
    """A go for an earlier pace (one the follower left at its bound) does not end a later one. The
    later pace's go comes only once the follower has read the stale one and waits again, and that
    go ends the pace: the follower's own bound, 30 s here, is past the test's wait for it.
    Fail-before (a fixed sleep): a follower that started late and took any go passed; then, with
    the 2 s bound, one that dropped the matching go too."""
    monkeypatch.setattr(pace_group, "FOLLOWER_BOUND_S", 30.0)
    lead, follow, leader, follower = ranks
    leader.pace(1, lead.rings(), 0.0)  # go(1); the follower was not pacing
    waits_again = _waits_again(follower)
    thread, ended = _pacing(follower, follow, 2)
    assert waits_again.wait(5), "the follower did not read the stale go and wait again"
    assert not ended, "a stale go ended the pace"
    leader.pace(2, lead.rings(), 0.0)
    thread.join(5)
    assert ended, "the matching go did not end the follower's pace"


def _relay_landed(leader: PaceGroup) -> bool:
    """Whether a relay waits for ``leader``, within 5 s: a record that one of its relay ends
    reports when armed, or a source of its poll set that turns ready (its eventfd, which a
    follower on its node writes, or a relay end)."""
    if any(channel.arm() for _, channel, _ in leader._relays):
        return True
    return bool(leader._poller.poll(5000))


def test_a_late_relay_ends_only_the_next_pace(ranks):
    """A relay that lands after the leader drained ends its next pace at once, and no more. The
    next pace starts once the relay has landed, and ends on it without a wait: a remote follower's
    relay end reports the record as the pace arms, so the pace does not poll, and the write of a
    follower on the leader's node is ready when the pace's poll starts. Fail-before (a fixed
    sleep, and the pace's elapsed time): a relay that took longer to land, or a stalled test
    thread, failed the test though the code was right."""
    lead, follow, leader, follower = ranks
    follower._relayed, follower._epoch = False, 1
    follower.relay()  # as if it arrived just after pace 1's drain
    assert _relay_landed(leader), "the relay did not reach the leader"
    polled = leader._poller = _PollSignal(leader._poller)
    leader.pace(2, lead.rings(), 0.3)
    at_once = [] if leader._relays else [[(lead.fileno(), select.POLLIN)]]
    assert polled.returned == at_once, f"pace 2's polls returned {polled.returned}"
    start = time.monotonic()
    leader.pace(3, lead.rings(), 0.3)
    second = time.monotonic() - start
    assert second >= 0.25, f"pace 3 ended early ({second:.3f} s)"


def _wait_for_go(follower: PaceGroup, nth: int) -> threading.Event:
    """Set when ``follower`` starts its ``nth`` wait for go: its first, or the one after its
    deadline's relay, when it waits for the leader's go again rather than returning."""
    waiting = threading.Event()
    calls = []
    await_go = follower._await_go

    def counted(epoch, until):
        calls.append(epoch)
        if len(calls) == nth:
            waiting.set()
        return await_go(epoch, until)

    follower._await_go = counted
    return waiting


def test_a_followers_own_deadline_relays_and_waits_for_go(ranks):
    """A follower's deadline wakes the group through the leader, not the follower alone: it
    relays, then waits for go, which the leader holds here until the follower waits."""
    lead, follow, leader, follower = ranks
    waiting = _wait_for_go(follower, 2)
    thread, ended = _pacing(follower, follow, 1, timeout=0.05)
    assert waiting.wait(5), "the follower did not wait for go after its relay"
    assert thread.is_alive() and not ended
    start = time.monotonic()
    leader.pace(1, lead.rings(), 5.0)
    took = time.monotonic() - start
    thread.join(5)
    assert took < 0.5 and ended


class _Backpressured:
    """A relay channel under TCP backpressure: its waiting send holds until ``release``, as NIQL's
    completion of a frame does, and a send that does not wait takes nothing."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.release = threading.Event()

    def send(self, data: bytes) -> None:
        self.calls.append("send")
        self.release.wait(10)

    def send_nowait(self, data: bytes) -> bool:
        self.calls.append("send_nowait")
        return False

    def close(self) -> None:
        self.calls.append("close")


def test_a_relay_under_backpressure_does_not_keep_the_follower_from_go():
    """A remote follower relays at its own deadline on its executor thread. With its relay channel
    under backpressure, the relay sends what the channel takes at once and does not wait: the
    follower waits for go and leaves right after it, as the group's next collective needs.
    Fail-before: the follower stayed in the channel's waiting send, up to its 10 s deadline, and
    missed go."""
    library = _group_library()
    with contextlib.ExitStack() as opened:
        lead = _doorbell()
        opened.callback(_close_doorbells, lead)
        follow = _doorbell()
        opened.callback(_close_doorbells, follow)
        [(go_writer, go_reader)] = _wake_pairs(1, opened)
        key = remote_wake.new_key()
        go = [(1, go_writer, key)]
        fanout = remote_wake.NoticeFanout(library, go, None)
        opened.callback(fanout.close)
        leader = PaceGroup(lead, leader=True, go=go, fanout=fanout)
        relay = _Backpressured()
        follower = PaceGroup(
            follow,
            leader=False,
            go=[(1, go_reader, key)],
            relays=[(1, relay, remote_wake.new_key())],
        )
        opened.pop_all()  # the test closes them from here on
    waiting = _wait_for_go(follower, 2)
    thread = None
    try:
        thread, ended = _pacing(follower, follow, 1, timeout=0.05)
        assert waiting.wait(5), "the follower did not wait for go after its relay"
        start = time.monotonic()
        leader.pace(1, lead.rings(), 0.0)
        thread.join(5)
        assert ended and ended[0] - start < 0.5
        assert relay.calls == ["send_nowait"]
    finally:
        relay.release.set()
        try:
            leader.close()  # its go end's close wakes a follower still waiting
        finally:
            if thread is not None:
                thread.join(5)
            if thread is None or not thread.is_alive():
                follower.close()
                _close_doorbells(follow)
            _close_doorbells(lead)


def test_a_deadline_the_leader_registered_ends_the_groups_pace_by_then(ranks):
    """A quiet group, and the leader's control drain registered a deadline with its doorbell
    (wake_by). The pace ends at it, not at the leader's bound, and go ends the follower's; the next
    pace no longer ends there. A deadline of another executor of the leader's process ends
    neither."""
    lead, follow, leader, follower = ranks
    thread, ended = _pacing(follower, follow, 1)
    start = time.monotonic()
    lead.wake_by(start + 0.05, object(), "drain")  # another executor's
    lead.wake_by(start + 0.2, leader._owner, "drain")
    leader.pace(1, lead.rings(), None)
    took = time.monotonic() - start
    thread.join(5)
    assert 0.15 <= took < 0.6, f"the leader's pace took {took:.3f} s"
    assert ended
    assert lead.next_deadline(leader._owner) is None
    start = time.monotonic()
    leader.pace(2, lead.rings(), 0.3)
    assert time.monotonic() - start >= 0.25


def test_a_deadline_a_follower_registered_ends_the_groups_pace_by_then(ranks):
    """A quiet group, and a follower registered a deadline with its doorbell. It relays at the
    deadline and waits for go, which the leader holds here until the follower waits; the
    leader's pace then ends on the relay, not at its bound, and go ends the follower's."""
    lead, follow, leader, follower = ranks
    waiting = _wait_for_go(follower, 2)
    start = time.monotonic()
    follow.wake_by(start + 0.2, follower._owner, "drain")
    thread, ended = _pacing(follower, follow, 1)
    assert waiting.wait(5), "the follower did not wait for go after its relay"
    assert thread.is_alive() and not ended
    assert time.monotonic() - start >= 0.15, "the follower relayed before its deadline"
    leader.pace(1, lead.rings(), None)
    took = time.monotonic() - start
    thread.join(5)
    assert took < 0.6, f"the leader's pace took {took:.3f} s"
    assert ended and ended[0] - start < 0.6
    assert follow.next_deadline(follower._owner) is None


def _hold_word(conn):
    word = NodeWakeGroup.create()
    conn.send((word.name, word.nonce))
    time.sleep(60)


def test_a_follower_leaves_within_its_bound_when_the_leader_is_killed_on_the_node():
    """A killed leader never closes its node word: a follower already parked on it leaves at its
    bound, counted from its wait. Fail-before (a timer): a follower that started after the kill
    passed without a wait that outlived the leader."""
    if not node_wake_supported():
        pytest.skip("needs the node wake tier")
    context = multiprocessing.get_context("fork")
    parent, child = context.Pipe()
    holder = context.Process(target=_hold_word, args=(child,), daemon=True)
    holder.start()
    # The holder has its own end, so a holder that fails before it sends ends the receive.
    child.close()
    progress = follower = thread = None
    try:
        if not parent.poll(10):
            raise TimeoutError("no word from the holder process")
        name, nonce = parent.recv()
        progress = _doorbell()
        follower = PaceGroup(progress, leader=False, word=NodeWakeGroup.attach(name, nonce))
        waits = []
        await_go = follower._await_go

        def timed(epoch, until):
            waits.append(time.monotonic())
            return await_go(epoch, until)

        follower._await_go = timed
        thread, ended = _pacing(follower, progress, 1)
        _parked_on_word(thread, follower._word._address)
        os.kill(holder.pid, signal.SIGKILL)
        thread.join(5)
        assert not thread.is_alive()
        assert ended, "the follower's pace did not return normally"
        took = ended[0] - waits[0]
        assert pace_group.FOLLOWER_BOUND_S - 0.05 <= took < pace_group.FOLLOWER_BOUND_S + 1.0
    finally:
        # The follower's word and doorbell close only once its pace has left them; a pace still
        # waiting keeps them for the process's exit.
        if thread is not None:
            thread.join(5)
        if thread is None or not thread.is_alive():
            if follower is not None:
                follower.close()
            if progress is not None:
                _close_doorbells(progress)
        parent.close()
        holder.join(5)
        if holder.is_alive():
            holder.terminate()
            holder.join(5)
        try:
            os.unlink(f"/dev/shm/{name}")
        except (OSError, UnboundLocalError):
            pass


def test_a_peer_that_sends_no_token_does_not_hold_the_leaders_eventfd_hand_off(monkeypatch):
    """A peer that connects to the leader's hand-off socket and sends nothing times out on its
    token read. The leader goes on to the next follower, which still gets the eventfd."""
    if not (hasattr(socket, "send_fds") and hasattr(os, "eventfd") and sys.platform == "linux"):
        pytest.skip("needs Linux SCM_RIGHTS and eventfd")
    monkeypatch.setattr(pace_group, "_HANDOFF_S", 0.3)
    fd = os.eventfd(0, os.EFD_CLOEXEC)
    held, got, clients = [], [], []

    def follow(offer):
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as conn:
            conn.settimeout(5)
            conn.connect(offer[0])
            conn.send(offer[1])
            got.extend(socket.recv_fds(conn, 16, 1)[1])

    def bcast(offer, root):
        # First in the leader's accept queue: a peer that connects and never sends its token.
        stalled = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        stalled.connect(offer[0])
        held.append(stalled)
        clients.append(threading.Thread(target=follow, args=(offer,), daemon=True))
        clients[0].start()
        return offer

    node = SimpleNamespace(bcast=bcast, Barrier=lambda: None)
    problems = []
    leader = threading.Thread(
        target=pace_group._pass_eventfd, args=(node, 0, fd, 2, problems), daemon=True
    )
    try:
        leader.start()
        leader.join(3)
        stuck = leader.is_alive()
    finally:
        for conn in held:
            conn.close()
        leader.join(5)
        for client in clients:
            client.join(5)
        for copy in got:
            os.close(copy)
        os.close(fd)
    assert not stuck, "the leader waited on the silent peer's token"
    assert problems == [] and len(got) == 1


class _ReceiveSignal:
    """A follower's go channel that sets ``waiting`` each time the follower starts to wait on it."""

    def __init__(self, channel) -> None:
        self._channel = channel
        self.waiting = threading.Event()

    def receive(self, until):
        self.waiting.set()
        return self._channel.receive(until)

    def __getattr__(self, name):
        return getattr(self._channel, name)


def test_a_follower_leaves_at_once_when_the_leaders_tcp_end_closes():
    """Across hosts the leader's end closing (as a killed process's does) ends the follower's wait.
    The leader closes once the follower waits on its go channel, and the follower must leave well
    before its own bound, which would end the wait without the close."""
    lead, follow, leader, follower = _remote_ranks()
    rank, channel, key = follower._go[0]
    signal_ = _ReceiveSignal(channel)
    follower._go[0] = (rank, signal_, key)
    thread = None
    try:
        thread, ended = _pacing(follower, follow, 1)
        assert signal_.waiting.wait(5), "the follower never waited on its go channel"
        start = time.monotonic()
        leader.close()
        thread.join(5)
        assert ended and ended[0] - start < pace_group.FOLLOWER_BOUND_S / 4
    finally:
        try:
            leader.close()
        finally:
            if thread is not None:
                thread.join(5)
            # The follower's endpoint closes only once its pace has left it.
            if thread is None or not thread.is_alive():
                follower.close()
                _close_doorbells(follow)
            _close_doorbells(lead)


def test_a_relay_from_a_closed_follower_does_not_raise():
    lead, follow, leader, follower = _remote_ranks()
    try:
        leader.close()
        follower._relayed, follower._epoch = False, 1
        follower.relay()
    finally:
        follower.close()
        _close_doorbells(lead, follow)


def test_the_records_are_kind_and_key_bound():
    key, other = remote_wake.new_key(), remote_wake.new_key()
    go = remote_wake.seal(key, remote_wake.pace_record(True, 7))
    assert remote_wake.open_pace(key, go, go=True) == 7
    with pytest.raises(ValueError):
        remote_wake.open_pace(key, go, go=False)
    with pytest.raises(RuntimeError):
        remote_wake.open_pace(other, go, go=True)
    with pytest.raises(ValueError):
        remote_wake.open_notice(key, go, 7)  # never read as an idle notice


class _WakeGroupCalls:
    """NIQL's wake group (``niql_wake_group_*``) for the leader's go: a call posts each endpoint's
    frame and then sets the word, NIQL's member order, into ``events``. ``results`` gives an
    endpoint's native result (0 by default), and the call returns how many were not 0, as NIQL's."""

    def __init__(self, events: list, results=None) -> None:
        self.events, self.results = events, results or {}
        self.eps, self.words = [], 0

    def create(self, options, out):
        o = options._obj
        self.eps, self.words = [o.eps[i] for i in range(o.n_eps)], o.n_words
        out._obj.value = 0x5000
        return 0

    def send(self, group, bufs, lens, value, results):
        for i, endpoint in enumerate(self.eps):
            self.events.append(("post", endpoint, ctypes.string_at(bufs[i], lens[i])))
            results[i] = self.results.get(i, 0)
        if self.words:
            self.events.append(("word", value))
            results[len(self.eps)] = 0
        return sum(results[i] != 0 for i in range(len(self.eps)))

    def free(self, group):
        self.events.append(("free",))


class _FinishCalls:
    """A go endpoint's NIQL calls that finish a torn or refused frame, and its close."""

    def __init__(self) -> None:
        self.calls: list = []

    def send_complete(self, ep, deadline):
        self.calls.append("send_complete")
        return 0

    def send_by(self, ep, data, length, deadline):
        self.calls.append("send_by")
        return 0

    def send(self, ep, data, length):
        self.calls.append("send")
        return 0

    def close(self, ep):
        pass


def _endpoint(ep: int) -> remote_wake.Channel:
    channel = object.__new__(remote_wake.Channel)
    channel._ep = ctypes.c_void_p(ep)
    channel._lib = _FinishCalls()
    channel._domain = SimpleNamespace(_channels=1, close=lambda: None)
    return channel


class _Word:
    """The pace's node word as the leader holds it: its address for the wake group, and the
    leader's own publish, which must not run beside the group."""

    def __init__(self, events: list) -> None:
        self.events = events

    def wake_word(self):
        return 0x20, 0x24

    def publish(self, value: int) -> None:
        self.events.append(("publish", value))

    def close(self) -> None:
        pass


@contextlib.contextmanager
def _three_remote_followers(results=None):
    """A leader with three remote followers' go endpoints and a node word, on a recording wake
    group; yields (its doorbell, the leader, its go, the events)."""
    events: list = []
    progress = _doorbell()
    go = [(rank, _endpoint(0x1000 + rank), remote_wake.new_key()) for rank in (1, 2, 3)]
    word = _Word(events)
    fanout = remote_wake.NoticeFanout(_WakeGroupCalls(events, results), go, word.wake_word())
    leader = PaceGroup(progress, leader=True, word=word, go=go, fanout=fanout)
    try:
        yield progress, leader, go, events
    finally:
        leader.close()
        os.close(progress.fileno())


def _go_posts(go, epoch: int) -> list:
    record = remote_wake.pace_record(True, epoch)
    return [("post", 0x1000 + rank, remote_wake.seal(key, record)) for rank, _, key in go]


def test_go_is_one_wake_group_call_remote_followers_first_then_the_word():
    """Each pace's go: every remote follower's record, in rank order, then the node word's value, in
    one call. The leader never publishes the word on its own, before the followers or after."""
    with _three_remote_followers() as (progress, leader, go, events):
        for epoch in (5, 6):
            events.clear()
            leader.pace(epoch, progress.rings(), 0.0)
            assert events == _go_posts(go, epoch) + [("word", pace_group._word_value(epoch))]
        assert not leader.link_failed


def test_the_leader_seals_go_as_the_pace_arms_and_nothing_on_the_wake_path(monkeypatch):
    with _three_remote_followers() as (progress, leader, go, events):
        expected = _go_posts(go, 7)
        real_seal, real_wait = remote_wake.seal, progress.wait

        def seal(key, record):
            events.append(("seal",))
            return real_seal(key, record)

        def wait(*args, **kwargs):
            events.append(("wait",))
            return real_wait(*args, **kwargs)

        def ring():
            events.append(("ring",))
            progress.ring()

        monkeypatch.setattr(remote_wake, "seal", seal)
        progress.wait = wait
        since = progress.rings()  # before anything rings
        ringer = _once_polling(_poll_signal(leader), ring)
        start = time.monotonic()
        leader.pace(7, since, 5.0)
        took = time.monotonic() - start
        ringer.join(5)
        assert [event[0] for event in events] == (
            ["seal"] * 3 + ["wait", "ring"] + ["post"] * 3 + ["word"]
        )
        assert events[5:8] == expected
        assert took < 0.5, f"the ring did not end the wait ({took:.3f} s)"


@pytest.mark.parametrize(
    "results",
    [{0: -errno.ECONNRESET, 1: 10}, {2: -errno.EAGAIN}],
    ids=["failed_and_torn", "refused"],
)
def test_a_go_that_does_not_go_out_whole_holds_up_neither_the_others_nor_the_leader(results):
    """A follower's send fails, its frame is torn, or its link takes none of it: the same call still
    posts every other go and sets the word, and nothing finishes a frame afterwards (a torn one's
    rest goes first with that endpoint's next go). Those followers leave at their own bounds, so
    the leader keeps the group on the fixed sleep from then on. Fail-before: the torn or refused
    frame was finished by a send that could wait 10 s past the pace's bound."""
    with _three_remote_followers(results) as (progress, leader, go, events):
        leader.pace(8, progress.rings(), 0.0)
        assert events == _go_posts(go, 8) + [("word", pace_group._word_value(8))]
        assert [channel._lib.calls for _, channel, _ in go] == [[], [], []]
        assert leader.link_failed
        events.clear()
        leader.pace(9, progress.rings(), 0.0)
        assert events == _go_posts(go, 9) + [("word", pace_group._word_value(9))]


def test_a_node_word_that_cannot_publish_go_keeps_the_group_on_the_fixed_sleep():
    """A leader whose followers all share its node sends go on the pace's word alone. A publish that
    fails (its futex wake) ends neither the pace nor the loop: as after a go that does not go out
    whole, the node's followers leave at their own bound, and from then on the leader votes the
    group onto the fixed sleep. A publish that succeeds leaves the link as it was. Fail-before: the
    publish's OSError left the leader's pace."""
    published = []

    class Word:
        fails = False

        def publish(self, value: int) -> None:
            if self.fails:
                raise OSError(errno.EFAULT, "Bad address")
            published.append(value)

        def close(self) -> None:
            pass

    progress = _doorbell()
    word = Word()
    leader = PaceGroup(progress, leader=True, word=word)
    try:
        c = _coordinator(leader=True)
        c._pace_group = leader
        leader.pace(1, progress.rings(), 0.0)
        assert published == [pace_group._word_value(1)] and not leader.link_failed
        assert c.pace_vote()[0] == 2 | 1  # the gate is open, and a transfer waits
        word.fails = True
        leader.pace(2, progress.rings(), 0.0)
        assert leader.link_failed
        assert c.pace_vote()[0] == 0, "the leader still let the group park"
    finally:
        leader.close()
        _close_doorbells(progress)


def _parked_on_word(thread: threading.Thread, address: int) -> None:
    """Return once ``thread`` sleeps in its futex wait on ``address`` (up to 5 s).

    A sleeping state alone does not tell (the thread may wait for the GIL), so its system call is
    read; where it cannot be for a live thread, the test is skipped. A thread that has exited
    never parked: that fails the test.
    """
    from tensorrt_llm._torch.pyexecutor import cpu_wake

    path = f"/proc/{os.getpid()}/task/{thread.native_id}/syscall"
    expected = [str(cpu_wake._SYS_FUTEX[os.uname().machine]), hex(address)]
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
            return
        time.sleep(0.001)
    pytest.fail("The waiter did not park on its word")


def test_go_reaches_every_remote_follower_and_the_node_in_one_call():
    """NIQL for real: one pace's go on two TCP go pairs and on the pace's word, which wakes the
    same-node follower. The go comes once that follower is seen parked on its word, and its own
    bound is far past the second the test gives it, so only the wake ends its wait in time. On
    any failure the leader's close wakes it, and its mapping closes only after it leaves.
    Fail-before: a fanout that stored the value without the futex wake passed, and a failure
    could unmap the word under a parked waiter."""
    library = _group_library()
    if not node_wake_supported():
        pytest.skip("needs the node wake tier")
    with contextlib.ExitStack() as opened:
        lead = _doorbell()
        opened.callback(os.close, lead.fileno())
        word = NodeWakeGroup.create()
        opened.callback(word.close)
        peer = NodeWakeGroup.attach(word.name, word.nonce)
        opened.callback(peer.close)
        pairs = _wake_pairs(2, opened)
        go = [
            (rank, writer, remote_wake.new_key()) for rank, (writer, _) in enumerate(pairs, start=1)
        ]
        fanout = remote_wake.NoticeFanout(library, go, word.wake_word())
        opened.callback(fanout.close)
        leader = PaceGroup(lead, leader=True, word=word, go=go, fanout=fanout)
        opened.pop_all()  # the test closes them from here on
    waiter = None
    try:
        seen = []
        waiter = threading.Thread(target=lambda: seen.append(peer.wait(0, 30.0)))
        waiter.start()
        _parked_on_word(waiter, peer._address)
        leader.pace(3, lead.rings(), 0.0)
        waiter.join(1)
        assert not waiter.is_alive(), "the go did not wake the parked waiter"
        assert seen == [pace_group._word_value(3)]
        for (_, reader), (_, _, key) in zip(pairs, go):
            assert remote_wake.open_pace(key, reader.receive(time.monotonic() + 5), go=True) == 3
    finally:
        try:
            leader.close()  # its word's close wakes a waiter still parked
        finally:
            if waiter is not None and waiter.ident is not None:
                waiter.join(35)
            if waiter is None or not waiter.is_alive():
                peer.close()
            for _, reader in pairs:
                reader.close()
            os.close(lead.fileno())


def test_a_gone_tcp_follower_does_not_hold_up_another_ones_go():
    """NIQL for real: one follower's end is closed, as a killed process's is. Every pace still ends
    at once, never raises, and the other follower gets each go. The leader paces until a go to the
    closed end fails (the end's reset can reach the leader's socket only after a go to it), then
    once more. Fail-before: a 50 ms sleep after each pace stood in for the reset's arrival."""
    library = _group_library()
    with contextlib.ExitStack() as opened:
        lead = _doorbell()
        opened.callback(os.close, lead.fileno())
        pairs = _wake_pairs(2, opened)
        go = [
            (rank, writer, remote_wake.new_key()) for rank, (writer, _) in enumerate(pairs, start=1)
        ]
        fanout = remote_wake.NoticeFanout(library, go, None)
        opened.callback(fanout.close)
        leader = PaceGroup(lead, leader=True, go=go, fanout=fanout)
        opened.pop_all()  # the test closes them from here on
    try:
        pairs[0][1].close()
        until = time.monotonic() + 5
        epoch, failed = 0, False
        while not failed:
            failed = leader.link_failed  # the pace after the failed go is the last
            epoch += 1
            start = time.monotonic()
            leader.pace(epoch, lead.rings(), 0.0)
            assert time.monotonic() - start < 0.5
            data = pairs[1][1].receive(time.monotonic() + 5)
            assert remote_wake.open_pace(go[1][2], data, go=True) == epoch
            assert failed or time.monotonic() < until, "no go to the closed end failed within 5 s"
        assert leader.link_failed
    finally:
        leader.close()
        pairs[1][1].close()
        os.close(lead.fileno())


def test_a_go_link_under_backpressure_holds_neither_the_leader_nor_another_followers_go():
    """NIQL for real: one follower reads nothing of its go link, whose socket buffers are full. The
    leader's go never waits: the pace ends at once, where finishing that follower's frame held the
    leader up to 10 s past its 1 s bound while the followers that had their go waited for it in
    the next collective. The other follower gets its go. The stuck one leaves at its own bound, and
    its link would hold every later pace as long, so the leader keeps the group on the fixed sleep
    from then on. Fail-before: the pace took the 10 s of the finishing send's deadline."""
    library = _group_library()
    with contextlib.ExitStack() as opened:
        lead = _doorbell()
        opened.callback(_close_doorbells, lead)
        pairs = _wake_pairs(2, opened)
        go = [
            (rank, writer, remote_wake.new_key()) for rank, (writer, _) in enumerate(pairs, start=1)
        ]
        fanout = remote_wake.NoticeFanout(library, go, None)
        opened.callback(fanout.close)
        leader = PaceGroup(lead, leader=True, go=go, fanout=fanout)
        # Stale go records the stuck follower never read fill its link until it takes no more.
        stuck, stale = pairs[1][0], remote_wake.seal(go[1][2], remote_wake.pace_record(True, 0))
        until = time.monotonic() + 30
        while stuck.send_nowait(stale):
            assert time.monotonic() < until, "the link still took records after 30 s"
        start = time.monotonic()
        leader.pace(1, lead.rings(), 0.0)
        took = time.monotonic() - start
        assert took < 0.5, f"the leader's pace took {took:.3f} s"
        data = pairs[0][1].receive(time.monotonic() + 5)
        assert remote_wake.open_pace(go[0][2], data, go=True) == 1
        assert leader.link_failed


def test_a_torn_relay_then_a_refused_one_leave_the_pace_to_the_leaders_bound():
    """NIQL for real, on a remote follower's relay pair: relays that the leader does not read fill
    the link until the kernel takes one in part (torn), and the next finds no room (refused).
    Neither relay waits, where finishing a frame waits up to its 10 s deadline: the torn frame's
    rest stays in the follower's end, and the refused record does not go. The leader's pace takes
    the relays that came whole as it arms. Once it has read them all, the torn frame's first part
    is no relay, so the next pace runs to the leader's bound. The follower's next relay sends the
    rest first, then its own record, which ends the leader's next pace at once."""
    lead, follow, leader, follower = _remote_ranks()
    try:
        (_, end, _), (_, leader_end, _) = follower._relays[0], leader._relays[0]
        counters = ("sends", "send_full", "sends_torn", "tails_completed")

        def sends() -> dict:
            """The follower's relay end's send counters: whole frames (a torn one once its rest
            went), frames refused, frames torn and rests sent."""
            stats = end.stats()
            return {name: stats[name] for name in counters}

        def relay() -> dict:
            """One relay, as a new pace's, which must not wait; the send counters after it."""
            follower._relayed = False  # a pace's claim, open
            start = time.monotonic()
            follower.relay()
            took = time.monotonic() - start
            assert took < 5.0, f"a relay waited {took:.3f} s"
            return sends()

        sent, read = sends()["sends"], leader_end.stats()["recvs"]
        # Relays fill the link until one tears. A relay refused whole (the link was full where its
        # frame would start) has the leader take what came, which moves the frames against the
        # kernel's buffers, and the relays go on.
        before = sends()
        until = time.monotonic() + 30
        while True:
            assert time.monotonic() < until, "no relay tore within 30 s"
            torn = relay()
            if torn["sends_torn"] > before["sends_torn"]:
                break
            if torn["send_full"] > before["send_full"]:
                leader._drain_relays(leader._relays)
            before = torn
        assert torn["tails_completed"] == before["tails_completed"], "the torn relay finished it"
        refused = relay()
        assert (refused["send_full"], refused["sends"], refused["tails_completed"]) == (
            torn["send_full"] + 1,
            torn["sends"],
            torn["tails_completed"],
        ), f"the relay after the torn one was not refused at once: {torn} then {refused}"
        polled = leader._poller = _PollSignal(leader._poller)
        leader.pace(1, lead.rings(), None)
        assert polled.polls == 0, "pace 1 waited: it did not take the relays as it armed"
        # The leader takes every relay that came whole; the torn frame's first part stays unread.
        until = time.monotonic() + 10
        while leader_end.stats()["recvs"] - read < refused["sends"] - sent:
            left = until - time.monotonic()
            assert left > 0, "the relays that came whole did not all reach the leader within 10 s"
            if not leader_end.arm():
                select.select([leader_end.wait_fd()], [], [], left)
            leader._drain_relays(leader._relays)
        start = time.monotonic()
        leader.pace(2, lead.rings(), None)
        took = time.monotonic() - start
        assert pace_group.LEADER_BOUND_S - 0.05 <= took < 5.0, (
            f"pace 2 took {took:.3f} s: the torn frame ended it, or its bound did not"
        )
        after = relay()
        assert (after["tails_completed"], after["sends"]) == (
            refused["tails_completed"] + 1,
            refused["sends"] + 2,
        ), f"the next relay did not send the rest, then its own record: {refused} then {after}"
        assert _relay_landed(leader), "the next relay did not reach the leader"
        polls = polled.polls
        leader.pace(3, lead.rings(), None)
        assert polled.polls == polls, "pace 3 waited: the next relay did not end it at once"
    finally:
        try:
            leader.close()
        finally:
            try:
                follower.close()
            finally:
                _close_doorbells(lead, follow)


def test_only_a_leader_with_remote_followers_has_a_wake_group():
    progress = SimpleNamespace(fileno=lambda: 0)
    go = [(1, _endpoint(0x1001), remote_wake.new_key())]
    with pytest.raises(ValueError, match="wake group"):
        PaceGroup(progress, leader=True, go=go)
    with pytest.raises(ValueError, match="wake group"):
        PaceGroup(progress, leader=False, go=go, fanout=object())  # a follower's own go pair
    with pytest.raises(ValueError, match="wake group"):
        PaceGroup(progress, leader=True, fanout=object())  # no remote follower


class _ThreadComm:
    """The collectives of the pair setup and the group's agreement, for ranks run as threads."""

    def __init__(self, slots: list, barrier: threading.Barrier, rank: int) -> None:
        self._slots, self._barrier, self._rank = slots, barrier, rank

    def _all(self, value):
        self._slots[self._rank] = value
        self._barrier.wait()
        values = list(self._slots)
        self._barrier.wait()
        return values

    def allgather(self, value):
        return self._all(value)

    def gather(self, value, root=0):
        values = self._all(value)
        return values if self._rank == root else None

    def bcast(self, value, root=0):
        return self._all(value)[root]

    def scatter(self, values, root=0):
        return self._all(values)[root][self._rank]

    def Get_rank(self):
        return self._rank

    def Get_group(self):
        return SimpleNamespace(Free=lambda: None)


def _run_ranks(size: int, body):
    """``body(rank, comm)`` on ``size`` ranks run as threads; their results in rank order."""
    slots, barrier = [None] * size, threading.Barrier(size, timeout=30)
    with ThreadPoolExecutor(max_workers=size) as workers:
        return list(
            workers.map(lambda rank: body(rank, _ThreadComm(slots, barrier, rank)), range(size))
        )


def _settings(**overrides) -> SimpleNamespace:
    """An idle notification runtime's settings, as the pace's setup reads them: no map, no card."""
    settings = dict(
        _address=None,
        _address_note=None,
        _card=None,
        _remote=("tcp",),
        _send="auto",
        _gpu_pci=None,
        _rdma_devices=None,
        _allow_frontend=True,
    )
    settings.update(overrides)
    return SimpleNamespace(**settings)


@pytest.mark.parametrize("frontend", [True, False], ids=["frontend-opt-in", "no-opt-in"])
def test_the_leader_needs_no_map_entry_to_receive_a_tcp_followers_relays(monkeypatch, frontend):
    """No address map and no fabric card. Under TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1 the leader
    receives on a TCP follower's relay pair at its route to that follower's host, which it finds by
    the follower's host name and never by its own, as idle notification's TCP followers do; the
    pair carries a relay. Without the opt-in the leader has no socket address, and the pair's
    reason says why, as a TCP follower's would."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    if frontend:
        _needs_niql()
    monkeypatch.delenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", raising=False)
    monkeypatch.setattr(remote_wake, "topology", Mock(side_effect=OSError("no fabric")))
    resolved = []

    def resolve(name):
        resolved.append(name)
        return "198.51.100.1"

    monkeypatch.setattr(runtime.socket, "gethostbyname", resolve)
    # Loopback stands in for the leader's route to the follower's host; the screens pass it.
    monkeypatch.setattr(runtime, "_route_source", Mock(return_value="127.0.0.1"))
    monkeypatch.setattr(runtime, "_checked_address", Mock(return_value=None))
    monkeypatch.setattr(remote_wake, "refused_egress", Mock(return_value=None))
    leader = _settings(_allow_frontend=frontend)
    follower = _settings(_address="127.0.0.1", _allow_frontend=frontend)
    found = pace_group._relay_address(leader, "worker", "leader")
    assert resolved == (["worker"] if frontend else [])
    assert found.address == ("127.0.0.1" if frontend else None)
    # A follower whose host name is the leader's gets no route: that would resolve its own name.
    resolved.clear()
    assert pace_group._relay_address(leader, "leader", "leader").address is None
    assert resolved == []

    def set_up(rank, comm):
        # The pair's rank 0 is the follower, which sends; its rank 1 is the leader, which receives.
        own, receives_at = (follower, None) if rank == 0 else (leader, found)
        return pace_group._runtime_like(
            own, comm, [WakeTier.REMOTE] * 2, receives_at
        )._connect_followers(rank, [1])

    (uses, _, sent), (_, reasons, received) = _run_ranks(2, set_up)
    if not frontend:
        assert uses == {} and found.note in reasons[1][0]
        return
    assert uses == {1: "tcp"}, reasons
    _, writer, key = sent["tcp"][1]
    _, reader, _ = received["tcp"][1]
    try:
        writer.send(remote_wake.seal(key, remote_wake.pace_record(False, 3)))
        assert remote_wake.open_pace(key, reader.receive(time.monotonic() + 5), go=False) == 3
    finally:
        writer.close()
        reader.close()


def test_a_leader_receiving_on_a_card_describes_that_cards_port(monkeypatch):
    """The leader's relay address is on a card, port 2 of its device. The leader's end of the relay
    pair's real TCP setup describes that card by its device and port, as idle notification's own
    setup describes a remote follower's card, and the pair carries a relay. Fail-before: the card
    reached the setup without its port, and the leader's end raised before the pair's first
    gather, leaving its follower waiting there."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    _needs_niql()
    monkeypatch.delenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", raising=False)
    monkeypatch.setattr(remote_wake, "topology", Mock(side_effect=OSError("no fabric")))
    monkeypatch.setattr(remote_wake, "refused_egress", Mock(return_value=None))
    described = []

    def own_endpoint(gpu_pci, device, port, address):
        # NIQL would read the card's descriptor from the host; the stand-in records what it was
        # asked for and offers none, so the pair connects unpinned on loopback.
        described.append((device, port, address))
        return None, "a stand-in card"

    monkeypatch.setattr(runtime, "_own_endpoint", own_endpoint)
    card = SimpleNamespace(device="mlx5_1", link="Ethernet", vrf="", port=2)
    found = _SocketAddress("127.0.0.1", None, card, None, None)
    leader, follower = _settings(), _settings(_address="127.0.0.1")

    def set_up(rank, comm):
        # The pair's rank 0 is the follower, which sends; its rank 1 is the leader, which receives.
        own, receives_at = (follower, None) if rank == 0 else (leader, found)
        return pace_group._runtime_like(
            own, comm, [WakeTier.REMOTE] * 2, receives_at
        )._connect_followers(rank, [1])

    (uses, _, sent), (_, reasons, received) = _run_ranks(2, set_up)
    assert described == [("mlx5_1", 2, "127.0.0.1")]
    assert uses == {1: "tcp"}, reasons
    _, writer, key = sent["tcp"][1]
    _, reader, _ = received["tcp"][1]
    try:
        writer.send(remote_wake.seal(key, remote_wake.pace_record(False, 3)))
        assert remote_wake.open_pace(key, reader.receive(time.monotonic() + 5), go=False) == 3
    finally:
        writer.close()
        reader.close()


def test_every_rank_logs_why_the_group_keeps_the_fixed_pacing(monkeypatch):
    """One rank that cannot take part keeps every rank on the fixed pacing, and each logs why."""
    from tensorrt_llm.logger import logger

    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    whys = [None, "relay pair with rank 5: tcp: no peer-reachable address", None]
    assert _run_ranks(3, lambda rank, comm: pace_group._inactive(comm, whys[rank])) == [True] * 3
    line = (
        "Group pace inactive: rank 1: relay pair with rank 5: tcp: no peer-reachable address; "
        "idle paces keep the fixed 1 ms sleep"
    )
    assert [call.args[0] for call in info.call_args_list] == [line] * 3
    info.reset_mock()
    assert _run_ranks(2, lambda rank, comm: pace_group._inactive(comm, None)) == [False] * 2
    info.assert_not_called()


@pytest.mark.parametrize(
    "notification_tiers",
    [
        [WakeTier.REMOTE, WakeTier.NODE, WakeTier.REMOTE, WakeTier.REMOTE],
        [WakeTier.REMOTE] * 4,
    ],
    ids=["followers-on-the-leaders-node", "none-on-it"],
)
def test_every_rank_selects_the_paces_tiers_alike_across_hosts(monkeypatch, notification_tiers):
    """Idle notification's node group is per rank: only the ranks on the leader's node that attached
    hold one. The pace's tier selection is collective, so every rank enters it alike, whatever it
    holds. A rank off the leader's node that chose by its own node group would skip the selection's
    collectives, and two hosts would deadlock at setup."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime
    from tensorrt_llm.logger import logger

    size = len(notification_tiers)
    calls = [None] * size

    def select(comm, rank, eligible):
        calls[rank] = eligible
        return [WakeTier.REMOTE] + [WakeTier.NODE] * (size - 1), None

    monkeypatch.setattr(idle_notification_runtime, "_select_wake_tiers", select)
    monkeypatch.setattr(
        pace_group, "_hand_off_eventfd", lambda comm, rank, fd, problems: (None, [0])
    )
    monkeypatch.setattr(
        pace_group, "TRANSFER_PROGRESS", SimpleNamespace(start=lambda: True, fileno=lambda: -1)
    )
    monkeypatch.setattr(
        pace_group,
        "_runtime_like",
        lambda runtime, comm, tiers, receives_at=None: SimpleNamespace(
            _connect_followers=lambda rank, followers: ({}, {}, {"rdma": {}, "tcp": {}})
        ),
    )
    monkeypatch.setattr(logger, "info", Mock())
    # The setup imports mpi4py for its relay pairs (none here): a stand-in, as for the thread
    # ranks' communicator, so the test neither needs nor starts MPI.
    monkeypatch.setitem(
        sys.modules, "mpi4py", SimpleNamespace(MPI=SimpleNamespace(Exception=_MpiError))
    )

    def set_up(rank, comm):
        attached = notification_tiers[rank] is WakeTier.NODE
        held = WakeTier.NODE in notification_tiers and (rank == 0 or attached)
        runtime = SimpleNamespace(
            _comm=comm, _tiers=notification_tiers, _node_group=object() if held else None
        )
        return pace_group.prepare_pace_group(SimpleNamespace(_pace_group_eligible=True), runtime)

    # The stand-in selection gives no pace word, so the group stays inactive; only the calls count.
    assert _run_ranks(size, set_up) == [None] * size
    assert calls == [True] * size


class _QueuedRelay:
    """A leader's relay end whose records the test queues: ``arm`` reports one waiting, and also
    takes an event an earlier arm left on its descriptor, as NIQL's does. ``arms`` and ``reads``
    count the leader's calls."""

    def __init__(self) -> None:
        self.records: list = []
        self.arms = 0
        self.reads = 0
        self._read, self._write = os.pipe()
        os.set_blocking(self._read, False)

    def arm(self) -> bool:
        self.arms += 1
        with contextlib.suppress(BlockingIOError):
            os.read(self._read, 64)
        return bool(self.records)

    def receive_nowait(self):
        self.reads += 1
        return self.records.pop(0) if self.records else None

    def wait_fd(self) -> int:
        return self._read

    def event(self) -> None:
        os.write(self._write, b"x")

    def close(self) -> None:
        for fd in (self._read, self._write):
            with contextlib.suppress(OSError):
                os.close(fd)


def test_a_wake_without_a_ring_or_relay_costs_the_leader_a_wake_not_a_pace(monkeypatch):
    """The leader's pace ends on a ring, a relay or its bound. A record that is not a relay (a
    stale go here) waiting when it arms, or its relay end turning readable with no record, only
    wakes it: it arms and waits on to its bound. The end turns readable once the wait polls, so
    that pace reads it once, finds nothing and polls again for the rest of its bound. That pace
    runs on a clock that moves only when its second poll ends, so no thread's timing decides it.
    A relay then ends the next pace at once. Fail-before (a timer, then a writer thread): an end
    that turned readable before the arm only cost the arm's read, and the test passed without the
    wake it claims; a writer that ran after the pace's bound failed it though the code was
    right."""
    progress = TransferProgress()
    assert progress.start()
    key = remote_wake.new_key()
    relay = _QueuedRelay()
    leader = PaceGroup(progress, leader=True, relays=[(2, relay, key)])
    try:
        relay.records.append(remote_wake.seal(key, remote_wake.pace_record(True, 1)))
        start = time.monotonic()
        leader.pace(2, progress.rings(), 0.2)
        assert time.monotonic() - start >= 0.19
        # Pace 3's poller, with no thread: the end turns readable as the first poll starts, and
        # the second poll waits out the rest of the bound on the pace's clock.
        clock, real, asked = {"now": 100.0}, leader._poller, []

        def poll(timeout_ms):
            asked.append(timeout_ms)
            if len(asked) == 1:
                relay.event()  # readable, with no record
                return real.poll(timeout_ms)
            clock["now"] += 0.2
            return []

        reads = relay.reads
        with monkeypatch.context() as scripted:
            scripted.setattr(pace_group, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
            scripted.setattr(leader, "_poller", SimpleNamespace(poll=poll))
            leader.pace(3, progress.rings(), 0.2)
        assert relay.reads == reads + 1, "the pace did not read the end that woke it"
        assert asked == [pytest.approx(200), pytest.approx(200)], (
            f"the pace polled for {asked} ms: it did not wait again after the empty wake"
        )
        relay.records.append(remote_wake.seal(key, remote_wake.pace_record(False, 3)))
        start = time.monotonic()
        leader.pace(4, progress.rings(), 5.0)
        assert time.monotonic() - start < 1.0
    finally:
        leader.close()
        os.close(progress.fileno())


def _relay_record(key: bytes, epoch: int) -> bytes:
    return remote_wake.seal(key, remote_wake.pace_record(False, epoch))


class _PollSignal:
    """A leader's poll set that sets ``polling`` each time the leader's wait polls it, counts the
    polls, and keeps what each returned."""

    def __init__(self, poller) -> None:
        self._poller = poller
        self.polling = threading.Event()
        self.polls = 0
        self.returned: list = []

    def poll(self, *args):
        self.polls += 1
        self.polling.set()
        events = self._poller.poll(*args)
        self.returned.append(events)
        return events

    def __getattr__(self, name):
        return getattr(self._poller, name)


def _poll_signal(leader: PaceGroup) -> threading.Event:
    """The event set when ``leader`` polls its doorbell and relay ends, that is, after its arms."""
    leader._poller = _PollSignal(leader._poller)
    return leader._poller.polling


def _once_polling(polling: threading.Event, action) -> threading.Thread:
    """Run ``action`` in a thread once ``polling`` is set (within 5 s)."""
    thread = threading.Thread(target=lambda: polling.wait(5) and action(), daemon=True)
    thread.start()
    return thread


@contextlib.contextmanager
def _leader_with_relays(relays: list, key: bytes):
    """A leader whose relay ends are ``relays``, all on ``key``; yields its doorbell and itself."""
    progress = TransferProgress()
    assert progress.start()
    ends = [(rank, relay, key) for rank, relay in enumerate(relays, start=1)]
    leader = PaceGroup(progress, leader=True, relays=ends)
    try:
        yield progress, leader
    finally:
        leader.close()
        os.close(progress.fileno())


def test_the_leader_reads_only_the_relay_ends_that_report_a_record():
    """Twelve relay ends, as at point01. A relay on one of them ends the leader's wait, and the leader
    reads that end alone, as its poll reported it, without arming every end again; a record waiting
    when the next pace arms is read the same way, without a wait. Fail-before (a timer): a relay
    that came before the leader armed was read through its arm, and a leader that dropped its
    poll's ready list passed too, since its next arms found the record."""
    key = remote_wake.new_key()
    relays = [_QueuedRelay() for _ in range(12)]
    with _leader_with_relays(relays, key) as (progress, leader):

        def relay_on_five():
            relays[5].records.append(_relay_record(key, 1))
            relays[5].event()

        # The relay comes once the leader polls, so its arms found nothing and the poll reports it.
        polling = _poll_signal(leader)
        since = progress.rings()
        relayer = _once_polling(polling, relay_on_five)
        try:
            start = time.monotonic()
            leader.pace(1, since, 5.0)
        finally:
            # The relayer writes end 5: it ends, within its 5 s wait for the poll, before the
            # leader's close closes that end.
            relayer.join(10)
        assert polling.is_set(), "the leader never polled"
        assert time.monotonic() - start < 0.5
        assert [relay.reads for relay in relays] == [0] * 5 + [2] + [0] * 6
        assert [relay.arms for relay in relays] == [1] * 12, "the leader armed every end again"
        relays[8].records.append(_relay_record(key, 2))
        start = time.monotonic()
        leader.pace(2, progress.rings(), 5.0)
        assert time.monotonic() - start < 0.5
        assert [relay.reads for relay in relays] == [0] * 5 + [2] + [0] * 2 + [2] + [0] * 3


def test_a_relay_landing_between_the_poll_and_the_reads_ends_the_next_pace():
    """A relay lands on a second end after the wait's poll, while the leader reads the end that woke
    it. The leader does not read the second end in that pace; its next arm reports the relay, which
    ends the next pace at once, and no more."""
    key = remote_wake.new_key()
    late = _QueuedRelay()

    class _LandsOnLate(_QueuedRelay):
        def receive_nowait(self):
            if not late.reads and not late.records:
                late.records.append(_relay_record(key, 1))
                late.event()
            return super().receive_nowait()

    first = _LandsOnLate()
    with _leader_with_relays([first, late], key) as (progress, leader):

        def relay_on_first():
            first.records.append(_relay_record(key, 1))
            first.event()

        # The first relay comes once the leader polls, so its arms found nothing and the poll
        # reports it; the late one lands during the read that follows.
        polling = _poll_signal(leader)
        since = progress.rings()
        relayer = _once_polling(polling, relay_on_first)
        try:
            start = time.monotonic()
            leader.pace(1, since, 5.0)
        finally:
            # The relayer writes the first end: it ends, within its 5 s wait for the poll, before
            # the leader's close closes that end.
            relayer.join(10)
        assert polling.is_set(), "the leader never polled"
        assert time.monotonic() - start < 0.5
        assert (first.reads, late.reads, len(late.records)) == (2, 0, 1)
        start = time.monotonic()
        leader.pace(2, progress.rings(), 5.0)
        assert time.monotonic() - start < 0.5
        assert (late.reads, late.records) == (2, [])
        start = time.monotonic()
        leader.pace(3, progress.rings(), 0.3)
        assert time.monotonic() - start >= 0.25


def test_a_tcp_relay_landing_while_the_leader_reads_another_end_ends_the_next_pace():
    """NIQL for real: a relay lands on the second TCP end while the leader reads the first, after
    the wait's poll. That pace does not read the second end; its next arm reads the socket and
    reports the relay, which ends the next pace at once."""
    with contextlib.ExitStack() as opened:
        lead = _doorbell()
        opened.callback(os.close, lead.fileno())
        pairs = _wake_pairs(2, opened)
        keys = [remote_wake.new_key() for _ in pairs]
        ends = [
            (rank, reader, key) for rank, ((_, reader), key) in enumerate(zip(pairs, keys), start=1)
        ]
        leader = PaceGroup(lead, leader=True, relays=ends)
        opened.pop_all()  # the test closes them from here on
    first = pairs[0][1]
    read_first, landed = first.receive_nowait, []

    def read_first_and_land_on_second():
        if not landed:
            pairs[1][0].send(_relay_record(keys[1], 1))
            landed.append(True)
        return read_first()

    first.receive_nowait = read_first_and_land_on_second
    relayer = None
    try:
        # The first relay comes once the leader polls (after its arms found nothing); the second
        # lands while the leader reads the first.
        polling = _poll_signal(leader)
        since = lead.rings()
        relayer = _once_polling(polling, lambda: pairs[0][0].send(_relay_record(keys[0], 1)))
        start = time.monotonic()
        leader.pace(1, since, 5.0)
        relayer.join(5)
        assert polling.is_set(), "the leader never polled"
        assert time.monotonic() - start < 0.5 and landed
        start = time.monotonic()
        leader.pace(2, lead.rings(), 5.0)
        assert time.monotonic() - start < 0.5, "the relay on the second end was lost"
        start = time.monotonic()
        leader.pace(3, lead.rings(), 0.3)
        assert time.monotonic() - start >= 0.25
    finally:
        try:
            leader.close()
        finally:
            # The relayer sends on the first writer, which closes only once the relayer has
            # ended; otherwise it stays open for the process's exit.
            if relayer is not None:
                relayer.join(5)
            for k, (writer, _) in enumerate(pairs):
                if k or relayer is None or not relayer.is_alive():
                    writer.close()
            os.close(lead.fileno())


def test_a_failed_relay_end_ends_the_leaders_pace_at_once():
    """An end whose arm fails, or whose read fails after the wait's poll reported it, ends the pace:
    the next collective finds the follower gone. If that follower lives on, every later pace would
    end at once too, so from then on the leader votes the group onto the fixed sleep. Fail-before:
    the leader's vote still let the group park, and its idle passes got no sleep at all."""
    key = remote_wake.new_key()

    class _FailsAtArm(_QueuedRelay):
        def arm(self):
            raise ConnectionResetError("its follower is gone")

    class _FailsAtRead(_QueuedRelay):
        def receive_nowait(self):
            raise ConnectionResetError("its follower is gone")

    for broken in (_FailsAtArm(), _FailsAtRead()):
        with _leader_with_relays([_QueuedRelay(), broken], key) as (progress, leader):
            c = _coordinator(leader=True)
            c._pace_group = leader
            assert c.pace_vote()[0] == 2 | 1  # the gate is open, and a transfer waits
            since = progress.rings()
            writer = None
            if isinstance(broken, _FailsAtRead):
                # The end turns readable once the leader polls: its arm found nothing, so only the
                # poll reports it, and the read that follows fails.
                writer = _once_polling(_poll_signal(leader), broken.event)
            start = time.monotonic()
            try:
                leader.pace(1, since, 5.0)
            finally:
                # The writer writes the broken end: it ends, within its 5 s wait for the poll,
                # before the leader's close closes that end.
                if writer is not None:
                    writer.join(10)
            assert time.monotonic() - start < 0.5
            assert c.pace_vote()[0] == 0, "the leader still let the group park"
            assert leader.link_failed


class _World:
    """Ranks run as threads on named hosts, with the communicators the pace's setup creates.

    Each collective checks that every member made the same call, so a mismatch fails at once,
    and a member that waits for one that never comes fails at the barrier's timeout: no hang.
    """

    def __init__(self, hosts: list, timeout: float = 10.0) -> None:
        self.hosts = hosts
        self._timeout = timeout
        self._lock = threading.Lock()
        self._states: dict = {}
        self._arrived: dict = {}
        # Every member group that Incl made, which the setup must free.
        self.groups: list = []

    def state(self, key: tuple, size: int):
        with self._lock:
            if key not in self._states:
                self._states[key] = ([None] * size, threading.Barrier(size, timeout=self._timeout))
            return self._states[key]

    def arrive(self, key: tuple, rank: int) -> set:
        """Record ``rank`` at the nonblocking barrier ``key``: the members arrived so far."""
        with self._lock:
            arrived = self._arrived.setdefault(key, set())
            arrived.add(rank)
            return arrived

    def comm(self, rank: int) -> "_WorldComm":
        return _WorldComm(self, ("world",), list(range(len(self.hosts))), rank)


class _WorldComm:
    def __init__(self, world: _World, key: tuple, members: list, world_rank: int) -> None:
        self._world, self._key, self._members = world, key, members
        self._host = world.hosts[world_rank]
        self._rank = members.index(world_rank)
        self._world_rank = world_rank
        self._made = 0

    def _all(self, call: str, value):
        slots, barrier = self._world.state(self._key, len(self._members))
        slots[self._rank] = (call, value)
        barrier.wait()
        seen = list(slots)
        barrier.wait()
        calls = {name for name, _ in seen}
        assert len(calls) == 1, f"mismatched collectives on {self._key}: {sorted(calls)}"
        return [value for _, value in seen]

    def Get_rank(self) -> int:
        return self._rank

    def Get_size(self) -> int:
        return len(self._members)

    def allgather(self, value):
        return self._all("allgather", value)

    def gather(self, value, root=0):
        values = self._all("gather", value)
        return values if self._rank == root else None

    def bcast(self, value, root=0):
        return self._all("bcast", value)[root]

    def scatter(self, values, root=0):
        return self._all("scatter", values)[root][self._rank]

    def Barrier(self) -> None:
        self._all("barrier", None)

    def Ibarrier(self):
        """A barrier that does not wait: its request's ``Test`` says whether every member came."""
        arrived = self._world.arrive(self._key + ("ibarrier",), self._rank)
        return SimpleNamespace(Test=lambda: len(arrived) == len(self._members))

    def Split_type(self, split_type, key=0) -> "_WorldComm":
        hosts = self._all("split", self._host)
        self._made += 1
        members = [m for m, host in zip(self._members, hosts) if host == self._host]
        key = self._key + (self._made, self._host)
        return _WorldComm(self._world, key, members, self._world_rank)

    def Get_group(self):
        def incl(ranks):
            group = _Group(self._members[r] for r in ranks)
            self._world.groups.append(group)
            return group

        return SimpleNamespace(Incl=incl, Free=lambda: None)

    def Create(self, group) -> "_WorldComm | None":
        """``group``'s communicator, which every member of this one makes with the same group, as
        the setup does; None off the group."""
        members = tuple(group)
        groups = self._all("create", members)
        # Raised, not asserted: pytest appends its own explanation to a failed assert's message,
        # and the relay-pair test compares this message whole.
        if not all(other == members for other in groups):
            raise AssertionError(f"mismatched groups on {self._key}: {groups}")
        self._made += 1
        if self._world_rank not in members:
            return None
        key = self._key + (self._made, "group", members)
        return _WorldComm(self._world, key, list(members), self._world_rank)

    def Free(self) -> None:
        pass


class _Group(list):
    """A group of world ranks, as MPI's Incl makes one: it counts its frees."""

    def __init__(self, ranks) -> None:
        super().__init__(ranks)
        self.frees = 0

    def Free(self) -> None:
        self.frees += 1


class _StandInChannel:
    """A pair's end as the pace holds it: a descriptor to poll, closed once."""

    def __init__(self) -> None:
        self._fds = list(os.pipe())

    def wait_fd(self) -> int:
        return self._fds[0]

    def close(self) -> None:
        while self._fds:
            os.close(self._fds.pop())


class _StandInWakeGroup:
    """The leader's go wake group as the setup builds it: its members, closed once."""

    def __init__(self, library, followers, word) -> None:
        self.library, self.followers, self.word = library, list(followers), word
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


class _StandInPairs:
    """Idle notification's pair setup as the pace calls it: its collectives in its order
    (``_setup_rdma``'s gather, then ``_link``'s scatter and two allgathers), every pair set up."""

    def __init__(self, comm) -> None:
        self._comm = comm

    def _connect_followers(self, rank, followers):
        comm = self._comm
        comm.gather(None, root=0)
        comm.scatter([None] * comm.Get_size() if rank == 0 else None, root=0)
        comm.allgather(None)
        comm.allgather(None)
        if rank == 0:
            held = {f: (f, _StandInChannel(), b"key") for f in followers}
        elif rank in followers:
            held = {rank: (rank, _StandInChannel(), b"key")}
        else:
            held = {}
        return {f: "rdma" for f in followers}, {}, {"rdma": held, "tcp": {}}


_here = threading.local()
_HOSTS = ["a", "a", "b", "b"]  # the leader and a follower on one host, two followers on another
_TIERS = [WakeTier.REMOTE, WakeTier.NODE, WakeTier.REMOTE, WakeTier.REMOTE]  # idle notification's


def _open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


def _raising_on(victim: int, real):
    """``real``, except that it raises on the thread of rank ``victim``."""

    def call(*args, **kwargs):
        if getattr(_here, "rank", None) == victim:
            raise RuntimeError("injected")
        return real(*args, **kwargs)

    return call


class _Ineligible:
    @property
    def _pace_group_eligible(self):
        raise RuntimeError("injected")


class _MpiError(Exception):
    """mpi4py's ``MPI.Exception``, as the stand-in MPI raises it."""


def _refusing_splits(monkeypatch, refused) -> None:
    """MPI refuses ``Split_type`` on a world rank's ``n``-th split where ``refused(rank, n)``."""
    real, made = _WorldComm.Split_type, {}

    def split(self, split_type, key=0):
        made[self._world_rank] = made.get(self._world_rank, 0) + 1
        if refused(self._world_rank, made[self._world_rank]):
            raise _MpiError("out of communicator ids")
        return real(self, split_type, key)

    monkeypatch.setattr(_WorldComm, "Split_type", split)


@pytest.fixture
def two_hosts(monkeypatch):
    """The pace's setup on four thread ranks, two per host, with its real tier selection and eventfd
    hand-off and a stand-in for idle notification's pair setup.

    ``run(executor_for)`` returns each rank's result, or with ``caught`` what it raised, and a
    member that waits for another fails after ``timeout``; ``close(groups)`` closes them and checks
    that every descriptor the setup opened is closed again.
    """
    if (
        not hasattr(os, "eventfd")
        or not os.path.isdir("/proc/self/fd")
        or not node_wake_supported()
    ):
        pytest.skip("needs Linux: eventfd, abstract Unix sockets and a node wake group")
    from tensorrt_llm.logger import logger

    mpi = SimpleNamespace(COMM_TYPE_SHARED=1, Exception=_MpiError)
    monkeypatch.setitem(sys.modules, "mpi4py", SimpleNamespace(MPI=mpi))
    doorbell = TransferProgress()
    assert doorbell.start()
    monkeypatch.setattr(pace_group, "TRANSFER_PROGRESS", doorbell)
    monkeypatch.setattr(
        pace_group,
        "_runtime_like",
        lambda runtime, comm, tiers, receives_at=None: _StandInPairs(comm),
    )
    address = _SocketAddress("192.0.2.1", "a stand-in", None, None, None)
    monkeypatch.setattr(pace_group, "_relay_address", lambda runtime, peer, own: address)
    wake_groups: list = []

    def wake_group(library, followers, word):
        wake_groups.append(_StandInWakeGroup(library, followers, word))
        return wake_groups[-1]

    monkeypatch.setattr(remote_wake, "group_library", lambda: "the helper's wake group")
    monkeypatch.setattr(remote_wake, "NoticeFanout", wake_group)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    opened = {}

    def run(
        executor_for=lambda rank: SimpleNamespace(_pace_group_eligible=True),
        timeout=10.0,
        caught=False,
    ):
        opened["before"] = _open_fds()
        wake_groups.clear()
        world = opened["world"] = _World(_HOSTS, timeout)

        def body(rank):
            _here.rank = rank
            runtime = SimpleNamespace(_comm=world.comm(rank), _tiers=_TIERS)
            try:
                return pace_group.prepare_pace_group(executor_for(rank), runtime)
            except Exception as error:
                if not caught:
                    raise
                return error

        with ThreadPoolExecutor(max_workers=len(_HOSTS)) as workers:
            return list(workers.map(body, range(len(_HOSTS))))

    def close(groups):
        for group in groups:
            if isinstance(group, PaceGroup):
                group.close()
        assert _open_fds() == opened["before"], "the setup left descriptors open"
        assert [group.closed for group in wake_groups] == [1] * len(wake_groups)
        made = cast(_World, opened["world"]).groups
        assert [group.frees for group in made] == [1] * len(made), "a member group was not freed"

    yield SimpleNamespace(
        run=run, close=close, info=info, wake_groups=wake_groups, world=lambda: opened["world"]
    )
    os.close(doorbell.fileno())


def test_the_setup_on_two_hosts_leaves_every_rank_active(two_hosts):
    """The follower beside the leader gets the pace word and the leader's eventfd; each follower on
    the other host a go pair and a relay pair; every rank makes the same collectives, each relay
    pair's communicator among them, and frees the member group it made for each."""
    groups = two_hosts.run()
    try:
        assert all(group is not None for group in groups)
        assert len(two_hosts.world().groups) == len(_HOSTS) * 2  # two relay pairs, on every rank
        leader, beside, *elsewhere = groups
        assert (len(leader._go), len(leader._relays), leader._word is not None) == (2, 2, True)
        # The leader's go: one wake group over its go endpoints and the pace's word.
        (wake_group,) = two_hosts.wake_groups
        assert leader._fanout is wake_group
        assert (wake_group.followers, wake_group.word) == (leader._go, leader._word.wake_word())
        assert beside._word is not None and beside._leader_fd is not None and not beside._go
        # The handed-off descriptor is the leader's eventfd: a relay through it rings the leader's
        # doorbell (here every rank's), whose nonblocking read raises when nothing was written.
        beside._relayed = False  # a pace's claim, open
        beside.relay()
        try:
            written = os.eventfd_read(pace_group.TRANSFER_PROGRESS.fileno())
        except BlockingIOError:
            written = 0
        assert written == 1, f"a relay through the handed-off descriptor wrote {written}"
        for follower in elsewhere:
            assert (len(follower._go), len(follower._relays), follower._word) == (1, 1, None)
        assert all(group._fanout is None for group in (beside, *elsewhere))
        assert [call.args[0].split(":")[0] for call in two_hosts.info.call_args_list] == [
            "Group pace active"
        ]
    finally:
        two_hosts.close(groups)


@pytest.mark.parametrize(
    "step, victim, reason",
    [
        ("eligibility", 2, "its eligibility: RuntimeError: injected"),
        ("doorbell", 1, "its transfer-progress doorbell: RuntimeError: injected"),
        ("host name", 3, "its host name: RuntimeError: injected"),
        ("the doorbell's eventfd", 0, "its doorbell's eventfd: RuntimeError: injected"),
        ("the leader's hand-off", 0, "the leader's eventfd hand-off: RuntimeError: injected"),
        ("the follower's hand-off", 1, "its eventfd from the leader: RuntimeError: injected"),
        ("relay address", 0, "its relay address for rank 2: RuntimeError: injected"),
        ("go wake group", 0, "its go wake group: RuntimeError: injected"),
        ("pace group", 0, "its pace group: RuntimeError: injected"),
        ("pace group", 3, "its pace group: RuntimeError: injected"),
    ],
)
def test_a_rank_that_fails_a_setup_step_leaves_every_rank_inactive(
    two_hosts, monkeypatch, step, victim, reason
):
    """One rank's error in its own step between two of the setup's collectives: every rank returns,
    inactive, and logs that rank's reason. Nothing hangs, and nothing the setup opened stays open."""

    def executor_for(rank):
        if step == "eligibility" and rank == victim:
            return _Ineligible()
        return SimpleNamespace(_pace_group_eligible=True)

    doorbell = pace_group.TRANSFER_PROGRESS
    if step == "doorbell":
        monkeypatch.setattr(doorbell, "start", _raising_on(victim, doorbell.start))
    elif step == "host name":
        monkeypatch.setattr(socket, "gethostname", _raising_on(victim, socket.gethostname))
    elif step == "the doorbell's eventfd":
        monkeypatch.setattr(doorbell, "fileno", _raising_on(victim, doorbell.fileno))
    elif step == "the leader's hand-off":
        monkeypatch.setattr(socket, "socket", _raising_on(victim, socket.socket))
    elif step == "the follower's hand-off":
        monkeypatch.setattr(socket, "recv_fds", _raising_on(victim, socket.recv_fds))
    elif step == "relay address":
        monkeypatch.setattr(
            pace_group, "_relay_address", _raising_on(victim, pace_group._relay_address)
        )
    elif step == "go wake group":
        monkeypatch.setattr(
            remote_wake, "NoticeFanout", _raising_on(victim, remote_wake.NoticeFanout)
        )
    elif step == "pace group":
        monkeypatch.setattr(pace_group, "PaceGroup", _raising_on(victim, PaceGroup))
    groups = two_hosts.run(executor_for)
    two_hosts.close(groups)
    assert groups == [None] * len(_HOSTS)
    lines = [call.args[0] for call in two_hosts.info.call_args_list]
    assert len(lines) == len(_HOSTS), lines
    assert all(line.startswith(f"Group pace inactive: rank {victim}: {reason}") for line in lines)


@pytest.mark.parametrize("split", [1, 2], ids=["tier_selection", "eventfd_hand_off"])
def test_a_split_by_node_refused_on_every_rank_leaves_every_rank_inactive(
    two_hosts, monkeypatch, split
):
    """Idle notification is active, so its own split by node went through, but MPI refuses one of
    the pace's on every rank (it may run out of communicator ids): the first, in the tier
    selection, or the second, in the eventfd hand-off. The ranks meet, as idle notification's
    setup does on a refusal, and every rank returns inactive with the refusal as its reason;
    nothing the setup opened stays open. Fail-before: the refusal escaped the setup on every rank,
    which ends each executor loop before it starts."""
    _refusing_splits(monkeypatch, lambda rank, n: n == split)
    groups = two_hosts.run()
    two_hosts.close(groups)
    assert groups == [None] * len(_HOSTS)
    lines = [call.args[0] for call in two_hosts.info.call_args_list]
    assert len(lines) == len(_HOSTS), lines
    assert all(
        line.startswith("Group pace inactive: rank 0: MPI cannot split by node") for line in lines
    )


def test_a_split_by_node_refused_on_some_ranks_only_is_raised_after_the_meeting(
    two_hosts, monkeypatch
):
    """MPI in error may refuse a split on some ranks only, while the others wait in it (the stand-in
    gives up their wait after its timeout; MPI's would not). The refused ranks meet for at most
    _SPLIT_MEET_S, and since not every rank comes, they raise the refusal and keep the meeting's
    request for the process's life: no rank falls back to an inactive group that the others
    cannot reach."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime
    from tensorrt_llm.logger import logger

    monkeypatch.setattr(idle_notification_runtime, "_SPLIT_MEET_S", 0.2)
    unmet: list = []
    monkeypatch.setattr(idle_notification_runtime, "_UNMET_MEETINGS", unmet)
    error = Mock()
    monkeypatch.setattr(logger, "error", error)
    # The second host's ranks are refused the eventfd hand-off's split.
    _refusing_splits(monkeypatch, lambda rank, n: n == 2 and _HOSTS[rank] == "b")
    outcomes = two_hosts.run(timeout=2.0, caught=True)
    two_hosts.close(outcomes)
    refused = [rank for rank, host in enumerate(_HOSTS) if host == "b"]
    for rank, outcome in enumerate(outcomes):
        if rank in refused:
            assert isinstance(outcome, idle_notification_runtime._NodeSplitUnavailable), outcome
        else:
            assert isinstance(outcome, threading.BrokenBarrierError), outcome  # still in the split
    assert len(unmet) == len(refused) and error.call_count == len(refused)


def _refusing_relay_pairs(monkeypatch, refused) -> None:
    """MPI refuses a relay pair's communicator on a world rank where ``refused(rank, members)``."""
    real = _WorldComm.Create

    def create(self, group):
        if refused(self._world_rank, list(group)):
            raise _MpiError("out of communicator ids")
        return real(self, group)

    monkeypatch.setattr(_WorldComm, "Create", create)


def test_a_relay_pair_refused_on_every_rank_leaves_every_rank_inactive(two_hosts, monkeypatch):
    """MPI refuses the first relay pair's communicator (it may run out of communicator ids). Every
    rank makes that call, so the refusal reaches every rank at it; the ranks meet, as on a refused
    split, and every rank returns inactive with the refusal as its reason. Nothing the setup
    opened stays open, and every member group it made is freed. Fail-before: only the pair's
    members made the call, and the refusal escaped their setup while the other ranks waited in
    their next collective."""
    _refusing_relay_pairs(monkeypatch, lambda rank, members: members[0] == 2)
    groups = two_hosts.run(timeout=2.0, caught=True)
    two_hosts.close(groups)
    assert groups == [None] * len(_HOSTS), groups
    lines = [call.args[0] for call in two_hosts.info.call_args_list]
    assert len(lines) == len(_HOSTS), lines
    reason = (
        "Group pace inactive: rank 0: MPI cannot create the communicator of the relay pair with "
        "rank 2 (out of communicator ids)"
    )
    assert all(line.startswith(reason) for line in lines), lines


def test_a_relay_pair_refused_on_one_rank_only_is_raised_after_the_meeting(two_hosts, monkeypatch):
    """MPI in error may refuse a relay pair's communicator on one rank only, while the others wait
    in the call (the stand-in gives up their wait after its timeout; MPI's would not). The refused
    rank meets the others for at most _SPLIT_MEET_S, and since they do not come, it raises the
    refusal and keeps the meeting's request for the process's life: no rank falls back to an
    inactive group that the others cannot reach. The member groups are freed on every rank."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime
    from tensorrt_llm.logger import logger

    monkeypatch.setattr(idle_notification_runtime, "_SPLIT_MEET_S", 0.2)
    unmet: list = []
    monkeypatch.setattr(idle_notification_runtime, "_UNMET_MEETINGS", unmet)
    error = Mock()
    monkeypatch.setattr(logger, "error", error)
    _refusing_relay_pairs(monkeypatch, lambda rank, members: rank == 0 and members[0] == 2)
    outcomes = two_hosts.run(timeout=2.0, caught=True)
    two_hosts.close(outcomes)
    assert isinstance(outcomes[0], _MpiError), outcomes[0]
    for outcome in outcomes[1:]:
        assert isinstance(outcome, threading.BrokenBarrierError), outcome  # still in the call
    assert len(unmet) == 1 and error.call_count == 1
    assert "the communicator of the relay pair with rank 2" in error.call_args.args[0]


def test_a_relay_pair_named_differently_on_one_rank_fails_every_rank_at_once(
    two_hosts, monkeypatch
):
    """Every rank makes each relay pair's communicator with that pair's member group, as the setup
    does; MPI requires every process in a group to pass that same group. Should one rank name
    another group (here rank 1, in neither pair, names the second follower's pair at the first
    pair's Create), the stand-in's Create fails on every rank at that call, not at a later
    collective's timeout, and nothing the setup opened stays open: every member group is freed.
    Fail-before: the stand-in took each rank's group as given, and the setup passed with rank 1's
    other group."""
    real = _WorldComm.Get_group

    def get_group(self):
        group = real(self)
        if self._world_rank != 1:
            return group
        named = []

        def incl(ranks):
            if not named:
                ranks = [3, 0]  # the second relay pair's group, where the others name rank 2's
            named.append(list(ranks))
            return group.Incl(ranks)

        return SimpleNamespace(Incl=incl, Free=group.Free)

    monkeypatch.setattr(_WorldComm, "Get_group", get_group)
    outcomes = two_hosts.run(timeout=2.0, caught=True)
    two_hosts.close(outcomes)
    at_the_first_create = "mismatched groups on ('world',): [(2, 0), (3, 0), (2, 0), (2, 0)]"
    assert all(isinstance(outcome, AssertionError) for outcome in outcomes), outcomes
    assert [str(outcome) for outcome in outcomes] == [at_the_first_create] * len(_HOSTS)


def test_a_log_line_that_raises_changes_no_outcome(two_hosts, monkeypatch):
    """The leader's "active" line, or a follower's "inactive" one, raising leaves the outcome as it
    was on every rank."""
    two_hosts.info.side_effect = _raising_on(0, lambda line: None)
    groups = two_hosts.run()
    try:
        assert all(group is not None for group in groups)
    finally:
        two_hosts.close(groups)
    two_hosts.info.side_effect = _raising_on(3, lambda line: None)
    monkeypatch.setattr(pace_group, "PaceGroup", _raising_on(1, PaceGroup))
    groups = two_hosts.run()
    two_hosts.close(groups)
    assert groups == [None] * len(_HOSTS)


def _coordinator(
    leader: bool, waiting: bool = True, polled_only: bool = False, quiet=None, queued: bool = False
):
    """The tree's transfer coordinator with a group installed and its pending-work checks stubbed."""
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator

    c = object.__new__(coordinator.DisaggTransferCoordinator)
    c._pace_group = SimpleNamespace(leader=leader, pace=Mock(), link_failed=False)
    c._pace_leader = leader
    c._pause_hang_detector = contextlib.nullcontext
    c._registry = SimpleNamespace(has_queued_requests=Mock(return_value=queued))
    c._waiting_on_transfer = Mock(return_value=waiting)
    c._polled_only = Mock(return_value=polled_only)
    c._idle_wait_timeout = Mock(return_value=(polled_only, None if polled_only else 0.5))
    c._progress_counted = c._progress_seen = coordinator.TRANSFER_PROGRESS.rings()
    c._progress_quiet_paces = coordinator._QUIET_PARK_PACES if quiet is None else quiet
    c._progress_gap = 0.0
    c._progress_decays = 0
    c._pace_verdict = False
    c._pace_epoch = 0
    c._pace_world_rings = None
    c._pending_ctx_transfer_failures = set()
    return c


def test_a_tracked_send_keeps_the_vote_busy_while_a_pace_group_is_up() -> None:
    """With a pace group up, a context send that only the transceiver tracks keeps idle
    notification's vote busy: the busy loop paces on transfer progress (pace_idle), which reaps the
    send as it completes, where the idle fetch would wait up to the transfer poll interval. The
    coordinator reports the group only while set_pace_group has one installed, which the null
    coordinator never does. Fail-before (on #21362 round 6, whose vote no longer counts such a
    send as busy): the vote let the group park."""
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator
    from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import can_park_idle_requests

    assert _coordinator(leader=True).has_pace_group is True
    assert object.__new__(coordinator.DisaggTransferCoordinator).has_pace_group is False
    noop = object.__new__(coordinator.NoopDisaggCoordinator)
    noop.set_pace_group(SimpleNamespace(leader=True))
    assert noop.has_pace_group is False
    gathered = Mock(side_effect=lambda pending: [pending, False])
    executor = SimpleNamespace(
        is_shutdown=False,
        _has_pending_connector_transfers=lambda: False,
        async_transfer_manager=SimpleNamespace(has_any_inflight_requests=lambda: True),
        kv_cache_transceiver=SimpleNamespace(check_gen_transfer_complete=lambda: True),
        disagg=SimpleNamespace(
            has_pace_group=True,
            has_local_retiring_gen_receives=False,
            requires_gen_cancellation_consensus=False,
        ),
        _has_pending_context_retirement=lambda: False,
        canceled_req_ids=[],
        _pending_response_terminations=[],
        control_requests=[],
        request_accumulated=[],
        dist=SimpleNamespace(allgather=gathered),
    )
    assert can_park_idle_requests(executor) is False
    gathered.assert_called_once_with(True)


def test_the_leaders_closed_gate_votes_no_park_and_checks_nothing_else():
    """At high ring rates the vote runs on every pass: a closed gate on the leader decides alone."""
    closed = _coordinator(leader=True, quiet=0)  # its last pace saw a ring
    assert closed.pace_vote()[0] == 0
    closed._waiting_on_transfer.assert_not_called()
    closed._polled_only.assert_not_called()
    assert _coordinator(leader=True).pace_vote()[0] == 2 | 1  # quiet paces: open, and waiting
    # A follower's gate never counts; it votes what it waits on and what only polling advances.
    assert _coordinator(leader=False, polled_only=True).pace_vote()[0] == 1 | 4


@pytest.mark.parametrize(
    "votes, park",
    [
        ([3], True),
        ([1], False),
        ([2], False),
        ([7], False),
        ([2, 1], True),
        ([1, 3], True),  # the leader's gate counts wherever the allgather puts its vote
        ([2, 0], False),
        ([0, 1], False),
        ([3, 4], False),
    ],
)
def test_the_group_parks_on_the_leaders_gate_a_waiting_rank_and_no_veto(votes, park):
    c = _coordinator(leader=False)
    c.take_pace_votes([(bits, 0) for bits in votes])
    assert c._pace_verdict is park


def test_a_recovering_nixl_agent_vetoes_the_groups_park():
    """A rebuilt NIXL agent rings nothing: admission reopens at a poll, so a pending
    recovery is work that only polling advances, on every rank's vote too."""
    c = _polled_only_coordinator()
    for recovering in (False, True):
        c._transceiver = SimpleNamespace(
            has_pending_agent_recovery=recovering,
            kv_transfer_timeout_ms=None,
            next_progress_deadline=lambda: None,
        )
        assert c._polled_only() is recovering
        assert c._idle_wait_timeout()[0] is recovering


@pytest.mark.parametrize("pending", ["handoff", "peer_failure"])
def test_a_retried_gen_cancellation_vetoes_the_groups_park(pending):
    """A GEN cancellation that is handed off, or that follows a peer's failure, is
    retried at each poll until its fence and the transceiver take it; nothing rings
    for that, so it is work that only polling advances, on every rank's vote too."""
    c = _polled_only_coordinator()
    c._transceiver = SimpleNamespace(
        has_pending_agent_recovery=False,
        kv_transfer_timeout_ms=None,
        next_progress_deadline=lambda: None,
    )
    assert not c._polled_only() and c._idle_wait_timeout() == (False, None)
    if pending == "handoff":
        c._pending_gen_cancellation_intents[7] = False
    else:
        c._peer_failed_gen_cancellations.add(7)
    assert c._polled_only()
    assert c._idle_wait_timeout() == (True, None)


def test_a_receive_whose_fence_cannot_ring_vetoes_the_groups_park_until_published():
    """A receive whose readiness fence could not ring the doorbell (its helper thread could not
    start) is published only by a poll. While it waits for that, it is work that only polling
    advances, on every rank's vote too; once published it no longer is. Fail-before: the vote let
    the group park, though nothing would ring when the fence completed."""
    c = _polled_only_coordinator()
    c._transceiver = SimpleNamespace(
        has_pending_agent_recovery=False,
        kv_transfer_timeout_ms=None,
        next_progress_deadline=lambda: None,
    )
    c._unrung_gen_receives.add(7)
    c._unpublished_gen_receives[7] = (SimpleNamespace(py_request_id=7), Mock())
    assert c._polled_only()
    assert c._idle_wait_timeout() == (True, None)
    del c._unpublished_gen_receives[7]  # the poll that found its fence done published it
    assert not c._polled_only() and c._idle_wait_timeout() == (False, None)


def _polled_only_coordinator():
    """A coordinator with only the state its polled-only checks read, all empty."""
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator

    c = object.__new__(coordinator.DisaggTransferCoordinator)
    c._legacy_retire_retry = {}
    c._deferred_gen_receives = []
    c._unpublished_gen_receives = {}
    c._unrung_gen_receives = set()
    c._pending_gen_cancellation_intents = {}
    c._peer_failed_gen_cancellations = set()
    c._transfers = SimpleNamespace(requests_in_transfer=dict)
    c._registry = SimpleNamespace(active_requests=list)
    return c


def test_work_that_turned_polled_only_after_the_vote_ends_the_groups_pace_at_once():
    for polled_only, timeout in ((True, 0.0), (False, 0.5)):
        c = _coordinator(leader=False, polled_only=polled_only)
        c._pace_verdict = True
        c.pace_idle()
        assert c._pace_group.pace.call_args.args[2] == timeout
        assert c._pace_verdict is False


def test_requests_the_next_fetch_takes_end_the_groups_pace_at_once():
    """A control request can fire after the vote and leave the requests behind it buffered on the
    leader. The next fetch takes them, and no put rings for them, so the pace ends at once, as a
    single rank's does not start."""
    for leader in (True, False):
        for queued, timeout in ((True, 0.0), (False, 0.5)):
            c = _coordinator(leader=leader, queued=queued)
            c._pace_verdict = True
            c.pace_idle()
            assert c._pace_group.pace.call_args.args[2] == timeout


def test_a_transfer_released_in_the_pass_ends_the_groups_pace_at_once():
    """The scheduler runs before the idle reap, so KV that the reap frees may fit a request it
    could not. A rank whose pass ended a transfer's last claim ends the group's pace at once, as a
    single rank's does not start. The next loop head clears it, so that pass parks again."""
    for leader in (True, False):
        for last_claim, timeout in ((True, 0.0), (False, 0.5)):
            c = _coordinator(leader=leader)
            c._paces_on_progress = True  # as set_pace_group leaves it
            c._transfers = SimpleNamespace(end_transfer=Mock(return_value=last_claim))
            assert c._end_transfer(object()) is last_claim
            c._pace_verdict = True
            c.pace_idle()
            assert c._pace_group.pace.call_args.args[2] == timeout
            c._start_loop_head()
            c._pace_verdict = True
            c.pace_idle()
            assert c._pace_group.pace.call_args.args[2] == 0.5


def test_a_context_send_failure_held_for_the_next_loop_head_ends_the_groups_pace_at_once():
    """A context send can fail after it left the transfer manager. Its sender rang as the session
    settled, often before the pass's snapshot, and the pass's reap keeps the failure for the next
    loop head, which fails the request and frees its KV: nothing rings for that. A rank holding
    such a failure ends the group's pace at once, as a single rank's does not start.
    Fail-before: the group parked until the leader's bound or a deadline, and the request's error
    response and its KV waited with it."""
    for leader in (True, False):
        for pending, timeout in (({7}, 0.0), (set(), 0.5)):
            c = _coordinator(leader=leader)
            c._pending_ctx_transfer_failures = set(pending)
            c._pace_verdict = True
            c.pace_idle()
            assert c._pace_group.pace.call_args.args[2] == timeout


def test_only_the_leader_keeps_its_gates_count():
    """Without a verdict each rank keeps the fixed sleep; only the leader's gate counts the pace."""
    for leader in (True, False):
        c = _coordinator(leader=leader)
        quiet = c._progress_quiet_paces
        c.pace_idle()
        c._pace_group.pace.assert_not_called()
        assert c._progress_quiet_paces == (quiet + 1 if leader else quiet)


def test_the_leaders_vote_rides_the_request_count_and_every_rank_takes_it():
    from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster

    for rank in (0, 1):
        dist = SimpleNamespace(
            rank=rank,
            world_size=2,
            tp_size=2,
            cp_size=1,
            pp_size=1,
            has_pp=False,
            supports_single_round_broadcast=False,
        )
        broadcaster = RequestBroadcaster(dist, SimpleNamespace(pause=contextlib.nullcontext))
        sent = []

        def header(values, prefer_cpu=False, sent=sent):
            sent.append(list(values))
            return [4, 3, 17][: len(values)]  # rank 0's header

        broadcaster._broadcast_header = header
        assert broadcaster._broadcast_request_count(4 if rank == 0 else 0) == 4
        assert sent == [[4 if rank == 0 else 0]]  # no group: the count alone
        pace = SimpleNamespace(pace_vote=Mock(return_value=(3, 17)), take_pace_votes=Mock())
        broadcaster.pace = pace
        sent.clear()
        assert broadcaster._broadcast_request_count(4 if rank == 0 else 0) == 4
        assert sent == [[4, 3, 17] if rank == 0 else [0, 0, 0]]
        assert pace.pace_vote.call_count == (1 if rank == 0 else 0)
        pace.take_pace_votes.assert_called_once_with([(3, 17)])


def _request_queue_statements():
    """The executor's exact statements from the pacing gates to the request queue."""
    import ast
    from pathlib import Path

    source = Path(__file__).resolve().parents[4] / "tensorrt_llm/_torch/pyexecutor/py_executor.py"
    tree = ast.parse(source.read_text())
    (cls,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PyExecutor"]
    (init,) = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and any(
            isinstance(a, ast.Assign)
            and any(ast.unparse(t) == "self._pace_group_eligible" for t in a.targets)
            for a in ast.walk(n)
        )
    ]
    wanted = (
        "self._paces_on_transfer_progress",
        "self._pace_group_eligible",
        "self.executor_request_queue",
    )
    # Top-level statements only: an assignment under a guard would be dropped here, and fails.
    body = [
        n
        for n in init.body
        if isinstance(n, ast.Assign) and any(ast.unparse(t) in wanted for t in n.targets)
    ]
    body.sort(key=lambda n: n.lineno)
    assert [ast.unparse(n.targets[0]) for n in body] == list(wanted)
    return ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))


@pytest.mark.parametrize("selected", ["auto", "1", "0"])
def test_a_rank_that_opts_out_of_idle_notification_keeps_the_stock_request_queue(
    monkeypatch, selected
):
    """TLLM_MPI_IDLE_NOTIFICATION=0 gives back the stock executor: such a rank is not eligible for
    the group pace, so the executor's exact statements build the stock queue.Queue. Otherwise an
    eligible multi-rank world builds a ringable queue, whose puts ring nothing until the group
    pace sets its ring."""
    import queue

    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import (
        paces_on_transfer_progress,
    )
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
    from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import idle_notification_opted_out

    for name in ("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", "TRTLLM_DISAGG_BENCHMARK_GEN_ONLY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION", selected)
    doorbell = TransferProgress()
    rings = []
    # Before the statements run, so a queue that takes the ring at construction takes this one.
    monkeypatch.setattr(doorbell, "ring", lambda: rings.append(1))
    owner = SimpleNamespace(
        dist=SimpleNamespace(rank=0, world_size=4),
        kv_cache_transceiver=SimpleNamespace(rings_transfer_progress=True),
        kv_connector_manager=None,
        enable_attention_dp=False,
        _gen_admission=SimpleNamespace(enabled=False),
        _waiting_queue_needs_clock=False,
        enable_iter_perf_stats=False,
        batch_wait_timeout_ms=0,
    )
    namespace = dict(
        self=owner,
        max_batch_size=8,
        resource_governor_queue=None,
        paces_on_transfer_progress=paces_on_transfer_progress,
        idle_notification_opted_out=idle_notification_opted_out,
        TRANSFER_PROGRESS=doorbell,
        ExecutorRequestQueue=ExecutorRequestQueue,
    )
    exec(compile(_request_queue_statements(), "PyExecutor", "exec"), namespace)
    assert owner._paces_on_transfer_progress is False  # the one-rank pace needs one rank
    assert owner._pace_group_eligible is (selected != "0" and TransferProgress.supported())
    ringing = type(owner.executor_request_queue.request_queue) is not queue.Queue
    assert ringing is owner._pace_group_eligible
    owner.executor_request_queue.request_queue.put(object())
    assert rings == [] and not doorbell.started


@pytest.mark.parametrize(
    "gen_admission, wait_cap",
    [(True, False), (False, True), (True, True)],
    ids=["timed_admission", "wait_cap", "both"],
)
def test_one_rank_paces_on_progress_with_timed_admission_and_the_wait_cap(
    monkeypatch, gen_admission, wait_cap
):
    """Timed generation admission and the waiting queue's wait cap reorder the queue as time
    passes, which rings nothing. Each pass registers the next reordering as a deadline of the
    pace's wait, so these features no longer keep the 1 ms sleep: the executor's exact statements
    pace a single rank on transfer progress whatever its waiting queue. Fail-before: the statements
    gated the pace on these features (`announced`), so the rank kept the sleep."""
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import (
        paces_on_transfer_progress,
    )
    from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import idle_notification_opted_out

    for name in (
        "TLLM_MPI_IDLE_NOTIFICATION",
        "TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP",
        "TRTLLM_DISAGG_BENCHMARK_GEN_ONLY",
    ):
        monkeypatch.delenv(name, raising=False)
    doorbell = TransferProgress()
    owner = SimpleNamespace(
        dist=SimpleNamespace(rank=0, world_size=1),
        kv_cache_transceiver=SimpleNamespace(rings_transfer_progress=True),
        kv_connector_manager=None,
        enable_attention_dp=False,
        _gen_admission=SimpleNamespace(enabled=gen_admission, needs_clock=gen_admission),
        _waiting_queue_needs_clock=wait_cap,
        enable_iter_perf_stats=False,
        batch_wait_timeout_ms=0,
    )
    namespace = dict(
        self=owner,
        max_batch_size=8,
        resource_governor_queue=None,
        paces_on_transfer_progress=paces_on_transfer_progress,
        idle_notification_opted_out=idle_notification_opted_out,
        TRANSFER_PROGRESS=doorbell,
        # The pace is the subject: the request queue's own construction is not.
        ExecutorRequestQueue=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    try:
        exec(compile(_request_queue_statements(), "PyExecutor", "exec"), namespace)
        assert owner._paces_on_transfer_progress is TransferProgress.supported()
        assert owner._pace_group_eligible is False  # the group pace needs more ranks
    finally:
        if doorbell.started:
            _close_doorbells(doorbell)


@pytest.mark.parametrize("formed", [True, False], ids=["group_up", "group_inactive"])
def test_the_group_pace_rings_on_request_queue_puts_only_while_its_group_is_up(monkeypatch, formed):
    """A rank whose group stays inactive (a rank opted out, or a setup step failed) keeps a queue
    that rings nothing. A formed group's puts ring the doorbell until the group ends."""
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
        ExecutorRequestQueue,
        _RingingQueue,
    )

    group = SimpleNamespace(close=Mock())
    monkeypatch.setattr(
        pace_group, "prepare_pace_group", lambda executor, runtime: group if formed else None
    )
    rings = []
    monkeypatch.setattr(pace_group.TRANSFER_PROGRESS, "ring", lambda: rings.append(1))
    requests = ExecutorRequestQueue(
        dist=SimpleNamespace(rank=0, world_size=2),
        max_batch_size=8,
        enable_iter_perf_stats=False,
        batch_wait_timeout_ms=0,
        ringable=True,
    )
    executor = SimpleNamespace(
        _idle_notification_runtime=object(),
        disagg=SimpleNamespace(set_pace_group=Mock()),
        enable_attention_dp=True,
        request_broadcaster=None,
        executor_request_queue=requests,
    )
    with pace_group.group_pace(executor):
        requests.enqueue_cancel_request(1)
    requests.enqueue_cancel_request(2)
    assert rings == ([1] if formed else [])
    assert group.close.call_count == (1 if formed else 0)
    assert cast(_RingingQueue, requests.request_queue).ring is None


@pytest.mark.parametrize(
    "world_size, tp_size, cp_size, attention_dp, governor, paces, group",
    [
        (1, 1, 1, False, False, True, False),
        (1, 1, 1, False, True, True, False),
        (4, 4, 1, True, False, False, True),
        (4, 4, 1, True, True, False, True),
        (4, 2, 2, True, False, False, True),
        (4, 2, 1, True, False, False, False),
        (4, 2, 2, False, False, False, True),
    ],
    ids=[
        "one_rank",
        "one_rank_resource_governor",
        "attention_dp_tp4",
        "attention_dp_tp4_resource_governor",
        "attention_dp_tp2_cp2",
        "attention_dp_tp2_of_4",
        "tp2_cp2",
    ],
)
def test_the_paces_keep_the_sleep_where_a_change_rings_nothing_or_the_vote_misses_ranks(
    monkeypatch, world_size, tp_size, cp_size, attention_dp, governor, paces, group
):
    """The executor's exact statements. The resource governor's requests end a pace's wait too
    (test_transfer_progress.py), so the governor no longer rules a pace out; a group pace also
    needs MPI idle notification, which does not run with it. With attention DP every rank's vote
    must reach every rank: the loop head's TP allgather does when TP is the whole world, and the batch-size
    allgather over TP and CP does with CP. With TP2 of a world of 4 and no CP (pipeline stages)
    neither does, so every rank keeps the fixed sleep. Without attention DP the vote rides the
    request count broadcast, which reaches every rank."""
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import (
        paces_on_transfer_progress,
    )
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
    from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import idle_notification_opted_out

    for name in (
        "TLLM_MPI_IDLE_NOTIFICATION",
        "TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP",
        "TRTLLM_DISAGG_BENCHMARK_GEN_ONLY",
    ):
        monkeypatch.delenv(name, raising=False)
    owner = SimpleNamespace(
        dist=SimpleNamespace(rank=0, world_size=world_size, tp_size=tp_size, cp_size=cp_size),
        kv_cache_transceiver=SimpleNamespace(rings_transfer_progress=True),
        kv_connector_manager=None,
        enable_attention_dp=attention_dp,
        _gen_admission=SimpleNamespace(enabled=False),
        _waiting_queue_needs_clock=False,
        enable_iter_perf_stats=False,
        batch_wait_timeout_ms=0,
    )
    doorbell = TransferProgress()
    namespace = dict(
        self=owner,
        max_batch_size=8,
        resource_governor_queue=object() if governor else None,
        paces_on_transfer_progress=paces_on_transfer_progress,
        idle_notification_opted_out=idle_notification_opted_out,
        TRANSFER_PROGRESS=doorbell,
        ExecutorRequestQueue=ExecutorRequestQueue,
    )
    try:
        exec(compile(_request_queue_statements(), "PyExecutor", "exec"), namespace)
        supported = TransferProgress.supported()
        assert owner._paces_on_transfer_progress is (paces and supported)
        assert owner._pace_group_eligible is (group and supported)
    finally:
        if doorbell.started:
            _close_doorbells(doorbell)


@pytest.mark.parametrize("veto", [False, True], ids=["no_veto", "veto_on_the_last_rank"])
@pytest.mark.parametrize(
    "tp_size, cp_size, packed, waiting_slice",
    [(4, 1, False, None), (2, 2, False, None), (2, 2, False, 1), (4, 1, True, None)],
    ids=["tp4", "tp2_cp2", "tp2_cp2_one_slice_waits", "tp4_packed"],
)
def test_attention_dp_takes_one_pace_verdict_on_every_rank(
    monkeypatch, tp_size, cp_size, packed, waiting_slice, veto
):
    """Attention DP on four ranks run as threads (PP1): TP4, or TP2 with CP2. With TP4 every
    rank's pace vote rides the loop head's TP allgather. With CP that allgather reaches only a
    rank's own CP slice, so it carries no pace vote; every rank's vote rides
    ``PyExecutor._can_queue``'s batch-size allgather over TP and CP instead. With
    ``enable_packed_sync`` (TP4: the packing needs CP 1) the loop head is the executor's packed
    exchange, as both executor loops dispatch it (``_adp_loop_head_exchange``, then
    ``_adp_apply_loop_head_actions``), and every rank's vote rides its all-gather. Each pass runs
    the loop head, the executor's ``_can_queue`` and ``pace_idle``. Every rank then paces together
    or none does, and every rank keeps the same epoch: with a transfer waiting everywhere they all
    pace, and work that only polling advances, on the last rank alone (with CP, in the other CP
    slice), keeps every rank on the fixed sleep. With CP, a transfer may wait on the ranks of one
    CP slice only (``waiting_slice``): here the slice without the leader, whose waiting bits
    alone let the group pace. Without a transfer, a rank has nothing to pace: it neither paces nor
    sleeps."""
    import numpy as np

    from tensorrt_llm._torch.disaggregation.orchestration import coordinator
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import (
        paces_on_transfer_progress,
    )
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
    from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import idle_notification_opted_out
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    if not TransferProgress.supported():
        pytest.skip("no eventfd: no layout sets up a group pace here")
    for name in (
        "TLLM_MPI_IDLE_NOTIFICATION",
        "TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP",
        "TRTLLM_DISAGG_BENCHMARK_GEN_ONLY",
    ):
        monkeypatch.delenv(name, raising=False)
    # Each rank's sleeps, by the rank its thread runs.
    slept: dict = {}
    this_rank = threading.local()

    def sleep(seconds):
        rank = getattr(this_rank, "rank", None)
        if rank is not None:
            slept.setdefault(rank, []).append(seconds)

    monkeypatch.setattr(coordinator.time, "sleep", sleep)
    world_size = tp_size * cp_size

    def body(rank, comm):
        this_rank.rank = rank
        # TP varies fastest: with CP2 the TP groups are {0, 1} and {2, 3}, one per CP slice.
        tp_rank, cp_rank = rank % tp_size, rank // tp_size

        def tp_allgather(value):  # the loop head's TP group: this rank's CP slice
            return comm.allgather(value)[cp_rank * tp_size : (cp_rank + 1) * tp_size]

        def tp_cp_allgather_int64(values):  # TP-major, then CP, as the executor reads its rows
            rows = comm.allgather(list(values))
            return np.array(
                [rows[cp * tp_size + tp] for tp in range(tp_size) for cp in range(cp_size)],
                dtype=np.int64,
            )

        dist = SimpleNamespace(
            rank=rank,
            world_size=world_size,
            tp_size=tp_size,
            cp_size=cp_size,
            pp_size=1,
            tp_rank=tp_rank,
            cp_rank=cp_rank,
            tp_allgather=tp_allgather,
            tp_cp_allgather_int64=tp_cp_allgather_int64,
            allgather_ints=lambda values: comm.allgather(list(values)),  # the packed exchange's
        )
        owner = SimpleNamespace(
            dist=dist,
            kv_cache_transceiver=SimpleNamespace(rings_transfer_progress=True),
            kv_connector_manager=None,
            enable_attention_dp=True,
            _gen_admission=SimpleNamespace(enabled=False),
            _waiting_queue_needs_clock=False,
            enable_iter_perf_stats=False,
            batch_wait_timeout_ms=0,
        )
        exec(
            compile(_request_queue_statements(), "PyExecutor", "exec"),
            dict(
                self=owner,
                max_batch_size=8,
                resource_governor_queue=None,
                paces_on_transfer_progress=paces_on_transfer_progress,
                idle_notification_opted_out=idle_notification_opted_out,
                TRANSFER_PROGRESS=TransferProgress(),
                ExecutorRequestQueue=ExecutorRequestQueue,
            ),
        )
        # A transfer waits on every rank, or on waiting_slice's; with the veto, polled-only work
        # only on the last rank.
        c = _coordinator(
            leader=rank == 0,
            waiting=waiting_slice is None or cp_rank == waiting_slice,
            polled_only=veto and rank == world_size - 1,
        )
        c._enable_attention_dp, c._dist = True, dist
        if not owner._pace_group_eligible:  # group_pace installs a group only where eligible
            c._pace_group, c._pace_leader = None, False
        c._paces_on_progress = c._pace_group is not None  # as set_pace_group leaves it
        # The loop head's error vote finds no failed or retiring transfer.
        c.take_pending_context_failures = Mock(return_value=set())
        c.inflight_cancel_active = Mock(return_value=False)
        c._registry.active_requests = Mock(return_value=[])
        c._retiring_gen_receives = {}
        executor = object.__new__(PyExecutor)
        executor.dist, executor.enable_attention_dp = dist, True
        executor._disagg_coordinator = c  # what the executor's disagg property returns
        executor.model_engine = SimpleNamespace(cuda_graph_runner=None)
        if packed:
            # The packed exchange's other inputs, as _resolve_packed_sync_enabled leaves them: no
            # fetch hint and no iteration stats. The router carries the extras as the real one
            # does, after a one-int stand-in for the serialized RankState.
            def gather_all_rank_states_with_extras(active_requests, extra_ints, **_kwargs):
                rows = dist.allgather_ints([rank, *extra_ints])
                return [row[0] for row in rows], [list(row[1:]) for row in rows]

            executor.adp_router = SimpleNamespace(
                gather_all_rank_states_with_extras=gather_all_rank_states_with_extras
            )
            executor.active_requests = []
            executor.enable_iter_perf_stats = False
            executor._fetch_hint_enabled = False
            c._pending_timed_out_requests = []
        paths, epochs, sleeps = [], [], []
        for _ in range(2):
            if packed:  # both executor loops' packed dispatch
                loop_head = executor._adp_loop_head_exchange()
                assert executor._adp_apply_loop_head_actions(loop_head) is False
            else:
                assert c.handle_errors_synced() is False  # the loop head, with its TP allgather
            can_queue, _ = executor._can_queue(SimpleNamespace(batch_size=0))
            assert can_queue is False
            paced = 0 if c._pace_group is None else c._pace_group.pace.call_count
            before = len(slept.get(rank, []))
            c.pace_idle()
            paced_now = c._pace_group is not None and c._pace_group.pace.call_count > paced
            paths.append("pace" if paced_now else "sleep")
            epochs.append(c._pace_epoch)
            sleeps.append(slept.get(rank, [])[before:])
        return paths, epochs, sleeps

    results = _run_ranks(world_size, body)
    want = "sleep" if veto else "pace"
    assert [paths for paths, _, _ in results] == [[want, want]] * world_size
    assert len({tuple(epochs) for _, epochs, _ in results}) == 1
    assert results[0][1] == ([0, 0] if veto else [1, 2])
    # A vetoed pass takes the fixed sleep once where a transfer waits; a parked pass sleeps not at
    # all.
    nap = [coordinator._PACE_IDLE_SECONDS] if veto else []
    assert [sleeps for _, _, sleeps in results] == [
        [nap, nap] if waiting_slice is None or rank // tp_size == waiting_slice else [[], []]
        for rank in range(world_size)
    ]


def test_the_packed_loop_head_starts_its_pass_as_handle_errors_synced_does() -> None:
    """The packed attention-DP exchange starts its pass in ``local_error_vote``, as
    ``handle_errors_synced`` starts its own: an earlier pass's verdict is cleared, so only this
    pass's vote can let the group park, and the rings so far count as seen, so ``pace_idle`` does
    not wait through a ring that this pass's polls may have missed."""
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator

    c = _coordinator(leader=True)
    c._paces_on_progress = True
    c.take_pending_context_failures = Mock(return_value=set())
    c._registry.active_requests = Mock(return_value=[])
    c._pace_verdict = True  # an earlier pass's
    c._progress_seen = -1
    assert c.local_error_vote() == {"error_ids": [], "blocked_ids": []}
    assert c._pace_verdict is False
    assert c._progress_seen == coordinator.TRANSFER_PROGRESS.rings()


class _HeldRelay:
    """A follower's relay channel whose first send, waiting or not, holds until ``release``: a
    relay still in its send on another thread. ``most`` is the most sends inside it at once."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.sending, self.release = threading.Event(), threading.Event()
        self._lock = threading.Lock()
        self._inside = self.most = 0

    def send(self, data: bytes) -> bool:
        with self._lock:
            self._inside += 1
            self.most = max(self.most, self._inside)
            first = not self.events
            self.events.append("send")
        if first:
            self.sending.set()
            self.release.wait(10)
        with self._lock:
            self._inside -= 1
            self.events.append("sent")
        return True

    send_nowait = send

    def close(self) -> None:
        self.events.append("close")


def _relaying_follower(relay: _HeldRelay):
    """A remote follower in a pace (its claim open, as _follow opens it) and a thread whose ring
    relays to the leader through ``relay``."""
    follow = _doorbell()
    follower = PaceGroup(follow, leader=False, relays=[(0, relay, remote_wake.new_key())])
    follower._relayed = False
    sender = threading.Thread(target=follower.relay)
    sender.start()
    if not relay.sending.wait(5):
        # Release the sender; its channel and doorbell close only once it has left.
        relay.release.set()
        sender.join(5)
        if not sender.is_alive():
            follower.close()
            _close_doorbells(follow)
        pytest.fail("the relay did not start sending")
    return follow, follower, sender


def test_close_waits_for_a_relay_still_sending():
    """A ring thread's relay can still be finishing its frame when the follower leaves the pace
    and the group closes: close takes no new relay, waits for that one, and only then frees its
    channel. The send is released only once close waits for it. Fail-before: close freed the
    channel under the send."""
    relay = _HeldRelay()
    follow, follower, sender = _relaying_follower(relay)
    waiting = threading.Event()
    releaser = threading.Thread(target=lambda: waiting.wait(5) and relay.release.set())
    try:
        real_wait = follower._relays_done.wait

        def wait(timeout=None):
            waiting.set()
            return real_wait(timeout)

        follower._relays_done.wait = wait
        releaser.start()
        follower.close()
        assert relay.events == ["send", "sent", "close"]
        follower.relay()  # after the close: no new relay
        assert relay.events == ["send", "sent", "close"]
    finally:
        relay.release.set()
        if releaser.ident is not None:
            releaser.join(5)
        sender.join(5)
        _close_doorbells(follow)


def test_close_leaves_a_relay_past_its_deadline_open(monkeypatch):
    """A relay whose send outlives its own deadline (remote_wake's _FINISH_S) keeps its channel:
    close returns within that bound, warns, and never frees the channel under the send."""
    from tensorrt_llm.logger import logger

    monkeypatch.setattr(remote_wake, "_FINISH_S", 0.2)
    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    relay = _HeldRelay()
    follow, follower, sender = _relaying_follower(relay)
    try:
        start = time.monotonic()
        follower.close()
        assert 0.15 <= time.monotonic() - start < 2.0
        assert relay.events == ["send"]
        assert "still sending past its deadline" in warning.call_args.args[0]
    finally:
        relay.release.set()
        sender.join(5)
        _close_doorbells(follow)
    assert relay.events == ["send", "sent"]


def test_relays_on_one_channel_never_overlap_and_never_wait():
    """A ring thread's relay can still be in its send when the follower opens its next pace, whose
    relay then comes from another thread. The two never send on the channel at once (NIQL's caller
    serializes an endpoint), and the second does not wait for the first: it leaves the leader to
    the relay still sending. Once that one is done, the next pace's relay sends again.
    Fail-before: the second relay entered the channel's send while the first was held, so two
    threads could advance one endpoint's partly sent frame."""
    relay = _HeldRelay()
    follow, follower, sender = _relaying_follower(relay)
    second = None
    try:
        try:
            with follower._lock:  # the next pace opens its claim, as _follow does
                follower._epoch, follower._relayed = 2, False
            second = threading.Thread(target=follower.relay)
            second.start()
            second.join(1)
            assert not second.is_alive(), "the second relay waited for the first"
            assert relay.most == 1, "two relays were in the channel's send at once"
            assert relay.events == ["send"]
        finally:
            relay.release.set()
            sender.join(5)
            if second is not None and second.ident is not None:
                second.join(5)
        with follower._lock:
            follower._epoch, follower._relayed = 3, False
        follower.relay()
        assert relay.events == ["send", "sent", "send", "sent"] and relay.most == 1
    finally:
        # The channel and doorbell close only once no relay is still in them.
        if not sender.is_alive() and (second is None or not second.is_alive()):
            follower.close()
            _close_doorbells(follow)
