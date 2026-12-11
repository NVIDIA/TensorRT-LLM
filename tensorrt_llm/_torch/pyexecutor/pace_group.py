# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The group pace: every rank of a multi-rank world leaves an idle pace together.

While a KV transfer is pending and no rank has work, ``pace_idle`` would sleep
1 ms on each rank. On a single rank, the executor instead waits for
``TRANSFER_PROGRESS``. On more ranks a ring wakes only its own rank, and every
pass starts with a collective, so the ranks must leave the pace together.

With MPI idle notification active, each pass's existing collective carries a
verdict that is the same on every rank. When it says park, every rank waits:
- **The leader** (rank 0) waits on its ``TRANSFER_PROGRESS`` eventfd and on a
  relay endpoint from each follower off its node, for at most
  ``LEADER_BOUND_S``. It reads only the relay endpoints that report a record,
  by their arm or by the wait's poll; a record on any other one makes its next
  arm report it. When the wait ends it sends go in one call of NIQL's wake
  group (``remote_wake.NoticeFanout``, as idle notification's notices, by its
  ``send_nowait``): a wake-only record on each remote follower's go endpoint,
  RDMA ones first, then TCP ones, then one value on the pace's own node word.
  The records are sealed as the pace arms, so the wake path seals nothing,
  and a follower that is gone does not hold up the others. Go never waits, as
  a relay does not: a record an endpoint takes in part goes first with the
  next go, and a follower whose go does not go out whole leaves at its own
  bound. Its link has stopped draining, so the leader then keeps the group on
  the fixed sleep.
- **A follower** waits for go on the word or its go endpoint, for at most
  ``FOLLOWER_BOUND_S``. Its first ring during the pace, or since the pass's
  snapshot, is relayed to the leader. A follower on the leader's node relays
  by writing the leader's eventfd, which it received at setup; one on another
  node relays with a record on its relay endpoint. A relay never waits: a
  record the endpoint takes in part goes first with the next relay, and one
  it cannot take now does not go, so the leader's bound ends that pace.
- **A deadline** a rank's executor registered with its doorbell (``wake_by``,
  as its control drain does) ends the pace by then, as it ends a single
  rank's wait: the leader's wait ends there, and a follower relays when it
  comes. The pace then drops the deadlines it ended by. It sees only its own
  executor's: another executor of the same process paces on its own.

Idle notification's own setup (``IdleNotificationRuntime._connect_followers``:
RDMA on the follower's fabric card, else TCP) opens the go and relay pairs,
separate from its notice channels, as wake-only endpoints. A relay pair runs
that setup with the roles reversed, on a communicator of the follower (as
rank 0) and the leader, which receives at the socket address a remote
follower would take (``_relay_address``): it needs nothing that idle
notification's own TCP followers do not. Idle notification's own park never
reads them.
"""

from __future__ import annotations

import os
import secrets
import select
import socket
import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator, Optional, Sequence, cast

from ..disaggregation.progress import TRANSFER_PROGRESS, TransferProgress
from . import remote_wake
from .cpu_wake import NodeWakeGroup, WakeTier

if TYPE_CHECKING:
    from mpi4py import MPI

    from .idle_notification_runtime import IdleNotificationRuntime
    from .py_executor import PyExecutor

LEADER_BOUND_S = 1.0
"""The leader ends every group pace within this long, as if a deadline passed."""

FOLLOWER_BOUND_S = 2.0
"""A follower that has had no go for this long leaves the pace on its own. The next
collective then meets the existing failure paths if the leader is gone."""

_WORD_SPAN = 0x7FFFFFFE  # node word values run 1..0x7FFFFFFE, one per pace epoch
_HANDOFF_S = 10.0  # the same-node eventfd hand-off, per follower
_LEADER_REWAITS = 8  # wakes with neither a ring nor a relay before a pace ends anyway


def _word_value(epoch: int) -> int:
    return 1 + epoch % _WORD_SPAN


class PaceGroup:
    """One rank's part of the group pace; see the module docstring."""

    def __init__(
        self,
        progress: TransferProgress,
        *,
        leader: bool,
        word: Optional[NodeWakeGroup] = None,
        go: Sequence[tuple[int, remote_wake.Channel, bytes]] = (),
        relays: Sequence[tuple[int, remote_wake.Channel, bytes]] = (),
        leader_fd: Optional[int] = None,
        fanout: Optional[remote_wake.NoticeFanout] = None,
        owner: object = None,
    ) -> None:
        self.leader = leader
        self._progress = progress
        # The executor's token for the deadlines it registers with ``progress`` (wake_by).
        self._owner = owner
        self._word = word
        self._word_seen = 0
        # The leader: (follower, channel, key) per remote follower. A follower: its own, or none.
        self._go = list(go)
        # The leader's wake group over those go endpoints and its word; it sends every go.
        if (fanout is not None) != (leader and bool(self._go)):
            raise ValueError(
                "A wake group sends go for a leader with remote followers, and only then"
            )
        self._fanout = fanout
        self._relays = list(relays)
        self._leader_fd = leader_fd
        self._lock = threading.Lock()
        self._relayed = True  # no relay outside a pace
        # Relays still sending (from any ringing thread), which close() waits for.
        self._relaying = 0
        self._relays_done = threading.Condition(self._lock)
        # Held by the relay sending on the relay endpoint: NIQL's caller serializes an endpoint.
        self._send_lock = threading.Lock()
        self._epoch = 0
        self._poller = None
        # The leader: each relay pair by the descriptor its wait polls, and whether a follower's
        # relay end or go failed (link_failed).
        self._relay_at: dict[int, tuple[int, remote_wake.Channel, bytes]] = {}
        self._link_failed = False
        if leader:
            self._poller = select.poll()
            self._poller.register(progress.fileno(), select.POLLIN)
            for relay in self._relays:
                fd = relay[1].wait_fd()
                self._poller.register(fd, select.POLLIN)
                self._relay_at[fd] = relay

    @property
    def link_failed(self) -> bool:
        """Whether a follower's link failed: its relay end, or a go that did not go out whole.

        The leader then votes the group onto the fixed sleep for good
        (``DisaggTransferCoordinator.pace_vote``): with that follower still
        alive, every later pace would end at once on its failed relay end,
        leaving idle passes no sleep at all, or would wait out the follower's
        bound without its go.
        """
        return self._link_failed

    def pace(self, epoch: int, since: int, timeout: Optional[float]) -> None:
        """This rank's part of the group's pace ``epoch``; ``since`` is its pass's ring snapshot.

        Args:
            epoch: The pace's number, the same on every rank.
            since: The ring count this rank's polls have seen.
            timeout: Seconds until this rank's next deadline, or None.
        """
        if self.leader:
            self._lead(epoch, since, timeout)
        else:
            self._follow(epoch, since, timeout)

    def _lead(self, epoch: int, since: int, timeout: Optional[float]) -> None:
        until = time.monotonic() + (
            LEADER_BOUND_S if timeout is None else min(timeout, LEADER_BOUND_S)
        )
        # A deadline this rank registered with its doorbell (wake_by) ends the pace by then, as it
        # ends a single rank's wait; the pace drops the ones it ended by.
        deadline = self._progress.next_deadline(self._owner)
        if deadline is not None and deadline < until:
            until = deadline
        record = remote_wake.pace_record(True, epoch)
        if self._fanout is not None:
            # Sealed for each remote follower now, so that the wake path seals nothing.
            self._fanout.prepare([record])
        # A wake that brings neither a ring nor a relay (a source setup left ready, or a record
        # that is not a relay) costs a wake, not the pace: arm and wait again.
        for _ in range(_LEADER_REWAITS + 1):
            # Only the relay pairs that report a record are read: by their arm, or by the wait's
            # poll. A record on any other pair makes its next arm report it, so none is lost.
            ready = []
            failed = False
            for relay in self._relays:
                try:
                    if relay[1].arm():
                        ready.append(relay)
                except OSError:
                    failed = True  # a failed follower: wake, and let the next collective find it
            woke = False
            left = until - time.monotonic()
            if not (ready or failed) and left > 0:
                fds: list[int] = []
                woke = self._progress.wait(since, left, poller=self._poller, ready=fds)
                ready = [self._relay_at[fd] for fd in fds if fd in self._relay_at]
            relayed, lost = self._drain_relays(ready)
            if failed or lost:
                self._link_failed = True
            if (
                failed
                or lost
                or relayed
                or woke
                or self._progress.rings() != since
                or time.monotonic() >= until
            ):
                break
        self._progress.drop_deadlines(time.monotonic(), self._owner)
        if self._fanout is None:
            if self._word is not None:
                try:
                    self._word.publish(_word_value(epoch))
                except OSError:
                    # As for a go that does not go out whole (below): the node's followers leave
                    # at their own bound, and the leader keeps the group on the fixed sleep.
                    self._link_failed = True
            return
        try:
            # One call that never waits: each remote follower's go (RDMA ones, then TCP ones), then
            # the word's value.
            whole = self._fanout.send_nowait(record, _word_value(epoch))
        except OSError:
            whole = False
        if not whole:
            # A follower whose go did not go out whole (its link refused it, took part of it, or
            # failed) leaves at its own bound, or once its own end fails. A live follower reads its
            # go every pace, so a link that does not take one record has stopped draining, and
            # every later pace would wait out that bound: the leader keeps the group on the fixed
            # sleep from here on.
            self._link_failed = True

    def _drain_relays(
        self, relays: Sequence[tuple[int, remote_wake.Channel, bytes]]
    ) -> tuple[bool, bool]:
        """Take every record waiting on ``relays``: whether one was a relay, and whether a pair failed.

        A relay of any pace counts: one that came after its own pace ended still
        ends the next. Any other record only woke the leader.
        """
        relayed = failed = False
        for _, channel, key in relays:
            while True:
                try:
                    data = channel.receive_nowait()
                except OSError:
                    failed = True
                    break
                if data is None:
                    break
                try:
                    remote_wake.open_pace(key, data, go=False)
                except (RuntimeError, ValueError):
                    continue
                relayed = True
        return relayed, failed

    def _follow(self, epoch: int, since: int, timeout: Optional[float]) -> None:
        with self._lock:
            self._epoch = epoch
            self._relayed = False
        self._progress.set_relay(self.relay)
        try:
            # The pace's bounds count from its start, before any relay.
            now = time.monotonic()
            bound = now + FOLLOWER_BOUND_S
            own = None if timeout is None else now + timeout
            # A deadline this rank registered with its doorbell (wake_by) is its own too.
            deadline = self._progress.next_deadline(self._owner)
            if deadline is not None and (own is None or deadline < own):
                own = deadline
            if self._progress.rings() != since:
                self.relay()
            while True:
                until = bound if own is None else min(own, bound)
                if self._await_go(epoch, until):
                    return
                now = time.monotonic()
                if own is not None and now >= own:
                    self.relay()  # this rank's deadline: the group must wake for it
                    own = None
                elif now >= bound:
                    return  # no go: the next collective meets the leader, or its failure
        finally:
            self._progress.set_relay(None)
            self._progress.drop_deadlines(time.monotonic(), self._owner)
            with self._lock:
                self._relayed = True

    def _await_go(self, epoch: int, until: float) -> bool:
        """Whether go for ``epoch`` came by ``until``; also True when the leader's end closed."""
        if self._word is not None:
            want = _word_value(epoch)
            while True:
                left = until - time.monotonic()
                if left <= 0:
                    return False
                try:
                    self._word_seen = self._word.wait(self._word_seen, left)
                except TimeoutError:
                    return False
                except ConnectionAbortedError:
                    return True  # the leader closed the group: it is shutting down
                if self._word_seen == want:
                    return True
        channel, key = self._go[0][1:]
        while True:
            try:
                data = channel.receive(until)
            except TimeoutError:
                return False
            except OSError:
                return True  # the leader's end failed: leave, and let the next collective say why
            try:
                if remote_wake.open_pace(key, data, go=True) == epoch % (1 << 32):
                    return True
            except (RuntimeError, ValueError):
                pass  # a stale or foreign record: wait on

    def relay(self) -> None:
        """Tell the leader this rank progressed, once per pace; called from any ringing thread.

        A relay never waits. On the relay endpoint it sends only while no other
        relay does, since the endpoint's calls must not overlap, and only what
        the transport takes at once: a record taken in part goes first with the
        next relay. A record that does not go leaves the pace to the leader's
        bound, and a relay that found another still sending leaves it to that
        one, since a relay of any pace ends the leader's next.
        """
        with self._lock:
            if self._relayed:
                return
            self._relayed = True
            epoch = self._epoch
            self._relaying += 1
        try:
            if self._leader_fd is not None:
                os.eventfd_write(self._leader_fd, 1)
            elif self._relays and self._send_lock.acquire(blocking=False):
                try:
                    _, channel, key = self._relays[0]
                    channel.send_nowait(
                        remote_wake.seal(key, remote_wake.pace_record(False, epoch))
                    )
                finally:
                    self._send_lock.release()
        except OSError:
            pass  # the leader is gone: this rank leaves at its bound
        finally:
            with self._lock:
                self._relaying -= 1
                if not self._relaying:
                    self._relays_done.notify_all()

    def close(self) -> None:
        """Close the pace's own channels, word and eventfd; any end, in any order.

        The leader's wake group closes first: it publishes on the word. A relay
        still sending (on any ringing thread) is waited for first, and no other
        starts: its channel or eventfd must not close under it. One still
        sending after remote_wake's send deadline leaves the relay channels and
        the eventfd open, for the process's exit to free.
        """
        with self._lock:
            self._relayed = True
            # A relay never waits in its send; remote_wake's send deadline bounds the wait for one
            # all the same.
            ends = time.monotonic() + remote_wake._FINISH_S
            while self._relaying and (left := ends - time.monotonic()) > 0:
                self._relays_done.wait(left)
            stuck = self._relaying > 0
        if stuck:
            from tensorrt_llm.logger import logger

            logger.warning(
                "MPI idle notification: a relay to the pace's leader is still sending past its "
                "deadline; its channel stays open until the process exits"
            )
        if self._fanout is not None:
            self._fanout.close()
            self._fanout = None
        for _, channel, _ in self._go + ([] if stuck else self._relays):
            channel.close()
        self._go, self._relays, self._relay_at = [], [], {}
        if self._word is not None:
            self._word.close()
            self._word = None
        if self._leader_fd is not None and not stuck:
            os.close(self._leader_fd)
        self._leader_fd = None


@contextmanager
def _local_step(problems: list[str], what: str) -> Iterator[None]:
    """One of this rank's own setup steps: any error in it becomes a reason in ``problems``.

    The rank then still reaches the setup's next collective, where the group
    agrees to stay inactive (``_inactive``), instead of leaving the other ranks
    waiting in it. The group pace is optional, so its setup must not end the
    worker either.
    """
    try:
        yield
    except Exception as error:  # noqa: BLE001 - every failure of this optional setup is a reason
        problems.append(f"{what}: {type(error).__name__}: {error}")


def _reason(problems: Sequence[str]) -> Optional[str]:
    """The first of ``problems``, and how many more; None without any."""
    if not problems:
        return None
    return problems[0] + (f" (and {len(problems) - 1} more)" if len(problems) > 1 else "")


def _hand_off_eventfd(
    comm, rank: int, fd: Optional[int], problems: list[str]
) -> tuple[Optional[int], list[int]]:
    """Give each follower on the leader's node a duplicate of the leader's eventfd; all ranks call it.

    A follower beside the leader relays by writing it, whatever its wake tier,
    so it needs no relay pair. The leader listens on an abstract Unix socket
    whose name and token reach its node's ranks only through MPI. Each of them
    connects and sends the token, and the leader passes the eventfd
    (SCM_RIGHTS) only on a match from a peer of the same user. Without ``fd``
    the leader offers none. An error on this rank's side adds to ``problems``;
    every rank still reaches each collective.

    Returns:
        This rank's duplicate (None but on a follower on the leader's node,
        and there too when the hand-off failed), and the world ranks on the
        leader's node, the same on every rank.

    Raises:
        _NodeSplitUnavailable: MPI refused the split by node, before any
            other collective of this call.
    """
    from mpi4py import MPI

    from .idle_notification_runtime import _NodeSplitUnavailable

    try:
        node = comm.Split_type(MPI.COMM_TYPE_SHARED, key=rank)
    except MPI.Exception as error:
        raise _NodeSplitUnavailable(f"MPI cannot split by node ({error})") from error
    try:
        members = node.allgather(rank)
        mine = None
        if 0 in members and len(members) > 1:
            mine = _pass_eventfd(node, rank, fd, len(members) - 1, problems)
    finally:
        node.Free()
    return mine, comm.bcast(members if rank == 0 else None, root=0)


def _pass_eventfd(
    node, rank: int, fd: Optional[int], followers: int, problems: list[str]
) -> Optional[int]:
    """On the leader's node: the leader passes ``fd`` to its ``followers``; returns a follower's copy."""
    server = offer = None
    if rank == 0 and fd is not None:
        with _local_step(problems, "the leader's eventfd hand-off"):
            name, token = f"\0trtllm-pace-{secrets.token_hex(16)}", secrets.token_bytes(32)
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_CLOEXEC)
            try:
                listener.bind(name)
                listener.listen(followers)
            except BaseException:
                listener.close()
                raise
            server, offer = listener, (name, token)
    offer = node.bcast(offer, root=0)
    mine = None
    if server is not None:
        with _local_step(problems, "the leader's eventfd hand-off"), server:
            server.settimeout(_HANDOFF_S)
            for _ in range(followers):
                try:
                    conn, _ = server.accept()
                except OSError:
                    break
                with conn:
                    try:
                        # An accepted socket starts blocking: bound its token read, so a peer
                        # that connects and sends nothing cannot hold the leader.
                        conn.settimeout(_HANDOFF_S)
                        creds = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
                        uid = int.from_bytes(creds[4:8], "little")
                        if uid != os.geteuid() or conn.recv(64) != offer[1]:
                            continue
                        socket.send_fds(conn, [b"go"], [fd])
                    except OSError:
                        continue
    elif offer is not None and rank != 0:
        with _local_step(problems, "its eventfd from the leader"):
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_CLOEXEC) as conn:
                conn.settimeout(_HANDOFF_S)
                conn.connect(offer[0])
                conn.send(offer[1])
                _, fds, _, _ = socket.recv_fds(conn, 16, 1)
                mine = fds[0] if fds else None
    node.Barrier()
    return mine


def _runtime_like(
    runtime: IdleNotificationRuntime, comm, tiers, receives_at=None
) -> IdleNotificationRuntime:
    """An idle notification runtime for the pace's own pairs: this rank's same settings, wake-only.

    ``receives_at`` (a ``_follower_address`` result) gives this rank's socket
    address where it receives on a pair that idle notification never gives
    it one for: the leader, on a relay pair.
    """
    from .idle_notification_runtime import IdleNotificationRuntime

    address, note, card = runtime._address, runtime._address_note, runtime._card
    if receives_at is not None:
        address, note, card = receives_at.address, receives_at.note, None
        if receives_at.card is not None:
            card = (
                receives_at.card.device,
                receives_at.card.link,
                receives_at.card.vrf,
                receives_at.card.port,
            )
    return IdleNotificationRuntime(
        comm,
        address,
        tiers,
        None,
        remote=runtime._remote,
        send=runtime._send,
        gpu_pci=runtime._gpu_pci,
        rdma_devices=runtime._rdma_devices,
        address_note=note,
        allow_frontend=runtime._allow_frontend,
        card=card,
        measure=False,
        wake=True,
    )


def _relay_address(runtime: IdleNotificationRuntime, peer_host: str, own_host: str):
    """The leader's socket address on a relay pair, where it receives from a follower off its node.

    The same source as a remote follower's own (``_follower_address``), with
    the roles reversed: the leader's entry in the address map on a card
    admitted for its GPU, else its card's IPv4 address, else, under
    ``TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1``, its route to the follower's
    host, which it finds by that host's name. A host never resolves its own
    name: a follower whose host name is the leader's gets no route.
    """
    from .idle_notification_runtime import _follower_address

    elsewhere = peer_host != own_host
    return _follower_address(
        0,
        peer_host if elsewhere else None,
        runtime._gpu_pci,
        runtime._rdma_devices,
        runtime._allow_frontend and elsewhere,
        peer="its follower",
    )


def _inactive(comm, why: Optional[str]) -> bool:
    """Whether any rank cannot take part (``why``); then every rank logs the first reason.

    All ranks call it together.
    """
    failure = next((f"rank {r}: {w}" for r, w in enumerate(comm.allgather(why)) if w), None)
    if failure is not None:
        with _local_step([], "its log"):
            from tensorrt_llm.logger import logger

            logger.info(f"Group pace inactive: {failure}; idle paces keep the fixed 1 ms sleep")
    return failure is not None


def _met_after_refusal(comm, rank: int, what: str) -> bool:
    """After MPI refused ``what`` on this rank: whether every rank arrived at a meeting.

    MPI in error may refuse a call on some ranks only: the others then still wait in it, or have
    completed it and gone on to their next collective on ``comm``, which a refused rank's barrier
    does not match. So the ranks it refused meet for at most ``_SPLIT_MEET_S`` (``_meet``), as idle
    notification's setup does, and all arrive only where every rank refused. Where not every rank
    arrives, the meeting's request is kept (``_UNMET_MEETINGS``), this rank logs why, and the
    caller raises the refusal.
    """
    from .idle_notification_runtime import _SPLIT_MEET_S, _UNMET_MEETINGS, _meet

    unmet = _meet(comm, time.monotonic() + _SPLIT_MEET_S)
    if unmet is None:
        return True
    _UNMET_MEETINGS.append(unmet)
    with _local_step([], "its log"):
        from tensorrt_llm.logger import logger

        logger.error(
            f"Group pace: MPI refused {what} on rank {rank}, but not every rank arrived within "
            f"{_SPLIT_MEET_S:g} s; raising the refusal"
        )
    return False


def prepare_pace_group(
    executor: PyExecutor, runtime: IdleNotificationRuntime
) -> Optional[PaceGroup]:
    """Set up this rank's part of the group pace; all ranks call it together, after idle notification's.

    Each remote follower's go pair runs idle notification's own setup
    (``_connect_followers``); its relay pair runs the same setup with the
    roles reversed, where the leader receives at ``_relay_address``.

    An error in one of this rank's own steps (``_local_step``) becomes a
    reason, and the rank goes on to the next collective: every rank then ends
    inactive with that reason, instead of waiting in a collective or ending
    the worker. The pairs' setup is idle notification's, with its own error
    handling. MPI can refuse the setup's split by node, or a relay pair's
    communicator, even where idle notification's own went through (it may run
    out of communicator ids). Every rank makes both calls, in the same order,
    so a refusal reaches every rank at one call: the ranks it refused meet, as
    idle notification's setup does (``_meet``), and where every rank arrives,
    every rank ends inactive with the refusal.

    Returns:
        The rank's ``PaceGroup``, or None on every rank: silently when no rank
        paces on transfer progress, else when any rank cannot take part, which
        every rank logs.

    Raises:
        _NodeSplitUnavailable: MPI refused the split by node on this rank, and
            not every rank arrived at the meeting within ``_SPLIT_MEET_S``:
            the others may still wait in the split, or in their next
            collective.
        MPI.Exception: MPI refused a relay pair's communicator on this rank,
            likewise.
    """
    from .idle_notification_runtime import _NodeSplitUnavailable, _select_wake_tiers, _SocketAddress

    comm = runtime._comm
    rank = comm.Get_rank()
    problems: list[str] = []
    paces = False
    with _local_step(problems, "its eligibility"):
        paces = bool(getattr(executor, "_pace_group_eligible", False))
    if not any(comm.allgather(paces or bool(problems))):
        return None
    if paces:
        with _local_step(problems, "its transfer-progress doorbell"):
            if not TRANSFER_PROGRESS.start():
                problems.append("its transfer-progress doorbell did not start")
    elif not problems:
        problems.append("its loop does not pace on transfer progress")
    if _inactive(comm, _reason(problems)):
        return None
    host = None
    with _local_step(problems, "its host name"):
        host = socket.gethostname().split(".")[0]
    hosts = comm.allgather(host)
    held: list = []
    word = None
    leader_fd = None
    go_fanout = None
    kept = False
    go: list = []
    relays: list = []
    try:
        try:
            # The selection is collective, so every rank enters it alike, whatever idle
            # notification's node group it holds: only the ranks on the leader's node that
            # attached hold one.
            tiers, word = _select_wake_tiers(comm, rank, eligible=True)
            fd = None
            if rank == 0:
                with _local_step(problems, "its doorbell's eventfd"):
                    fd = TRANSFER_PROGRESS.fileno()
            leader_fd, beside = _hand_off_eventfd(comm, rank, fd, problems)
        except _NodeSplitUnavailable as error:
            # Only where every rank arrives does the group stay inactive.
            if not _met_after_refusal(comm, rank, "the split by node"):
                raise
            _inactive(comm, str(error))
            return None
        if rank != 0 and rank in beside and leader_fd is None:
            problems.append("no eventfd from the leader")
        if rank != 0 and tiers[rank] is WakeTier.NODE and word is None:
            problems.append("no pace word on its node")
        remote = [r for r in range(1, len(tiers)) if tiers[r] is WakeTier.REMOTE]
        # Go pairs: idle notification's own direction, the leader to each remote follower.
        uses, reasons, links = _runtime_like(runtime, comm, tiers)._connect_followers(rank, remote)
        held.extend(link for by_rank in links.values() for link in by_rank.values())
        if rank == 0:
            go = [links[uses[r]][r] for r in remote if r in uses]
            problems.extend(
                f"go pair with rank {r}: {'; '.join(reasons.get(r, ['not set up']))}"
                for r in remote
                if r not in uses
            )
        elif rank in uses:
            go = [links[uses[rank]][rank]]
        # Relay pairs, for the remote followers off the leader's node: the same setup with
        # the roles reversed, on a communicator of the follower (its rank 0, which sends) and
        # the leader (which receives).
        relayed = [r for r in remote if r not in beside]
        addresses: dict = {}
        from mpi4py import MPI

        world = comm.Get_group()
        try:
            for follower in relayed:
                receives_at = None
                if rank == 0:
                    if hosts[follower] not in addresses:
                        found = None
                        with _local_step(problems, f"its relay address for rank {follower}"):
                            found = _relay_address(runtime, hosts[follower], hosts[0])
                        # Without one, the pair is still set up, so its follower leaves the
                        # setup with the leader; the problem keeps the group inactive.
                        addresses[hosts[follower]] = found or _SocketAddress(
                            None, "no relay address", None, None, None
                        )
                    receives_at = addresses[hosts[follower]]
                # Every rank makes the pair's communicator, in the same order, so that MPI's
                # refusal comes on every rank at this call. Idle notification's communicator is
                # the executor's world, an intracommunicator: the kind Create belongs to.
                members = world.Incl([follower, 0])
                try:
                    pair = cast("MPI.Intracomm", comm).Create(members)
                except MPI.Exception as error:
                    what = f"the communicator of the relay pair with rank {follower}"
                    if not _met_after_refusal(comm, rank, what):
                        raise
                    _inactive(comm, f"MPI cannot create {what} ({error})")
                    return None
                finally:
                    members.Free()
                if rank not in (0, follower):
                    continue  # MPI.COMM_NULL: not a member
                try:
                    p_uses, p_reasons, p_links = _runtime_like(
                        runtime, pair, [WakeTier.REMOTE, WakeTier.REMOTE], receives_at
                    )._connect_followers(pair.Get_rank(), [1])
                finally:
                    pair.Free()
                held.extend(link for by_rank in p_links.values() for link in by_rank.values())
                if 1 in p_uses:
                    link = p_links[p_uses[1]][1]
                    relays.append((follower, link[1], link[2]))
                elif rank == 0:
                    problems.append(
                        f"relay pair with rank {follower}: "
                        + "; ".join(p_reasons.get(1, ["not set up"]))
                    )
        finally:
            world.Free()
        # Built before the group agrees, so nothing on one rank can fail after it. The leader's
        # go is one call of NIQL's wake group over the go endpoints and the pace's word.
        if rank == 0 and go and not problems:
            with _local_step(problems, "its go wake group"):
                go_fanout = remote_wake.NoticeFanout(
                    remote_wake.group_library(), go, None if word is None else word.wake_word()
                )
        group = None
        if not problems:
            with _local_step(problems, "its pace group"):
                group = PaceGroup(
                    TRANSFER_PROGRESS,
                    leader=rank == 0,
                    word=word,
                    go=go,
                    relays=relays,
                    leader_fd=leader_fd,
                    fanout=go_fanout,
                    owner=getattr(executor, "_pacing_owner", None),
                )
        if _inactive(comm, _reason(problems)):
            return None
        if rank == 0:
            with _local_step([], "its log"):
                from tensorrt_llm.logger import logger

                logger.info(
                    f"Group pace active: {len(beside) - 1} followers on the leader's node relay "
                    f"through its eventfd, {len(relayed)} others through their relay pairs"
                )
        kept = True
        return group
    finally:
        if not kept:
            # The group holds nothing yet (PaceGroup only polls), so each piece closes once; the
            # wake group first, since it publishes on the word.
            closing: list[str] = []
            if go_fanout is not None:
                with _local_step(closing, "its go wake group"):
                    go_fanout.close()
            for _, channel, _ in held:
                with _local_step(closing, "a pair"):
                    channel.close()
            if word is not None:
                with _local_step(closing, "its pace word"):
                    word.close()
            if leader_fd is not None:
                with _local_step(closing, "the leader's eventfd"):
                    os.close(leader_fd)


@contextmanager
def group_pace(executor: PyExecutor) -> Iterator[None]:
    """Install the group pace for the executor loop, if idle notification is active; all ranks enter it."""
    runtime = getattr(executor, "_idle_notification_runtime", None)
    group = None if runtime is None else prepare_pace_group(executor, runtime)
    if group is None:
        yield
        return
    executor.disagg.set_pace_group(group)
    requests = executor.executor_request_queue
    # Without attention DP the leader's vote rides the request count; with it,
    # every rank's rides the loop head's TP allgather, or with CP the executor's
    # batch-size allgather over TP and CP (DisaggTransferCoordinator).
    broadcaster = executor.request_broadcaster
    if not executor.enable_attention_dp and broadcaster is not None:
        broadcaster.pace = executor.disagg
    try:
        # A request-queue put rings the doorbell only while the group is up: on a
        # rank whose group stays inactive, or before it forms, a put only queues.
        requests.set_ring(TRANSFER_PROGRESS.ring)
        yield
    finally:
        requests.set_ring(None)
        if broadcaster is not None:
            broadcaster.pace = None
        executor.disagg.set_pace_group(None)
        group.close()
