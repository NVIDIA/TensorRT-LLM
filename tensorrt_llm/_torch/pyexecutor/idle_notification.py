# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordered idle-request notification before the existing request collective."""

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .executor_request_queue import RequestQueueItem

# A notice: (epoch, ready, the leader's request count or None).
Notice = tuple[int, bool, int | None]


class IdleRequestNotification:
    """Coordinate a leader's blocking fetch with lossless follower wakeups.

    The caller owns notification transport, socket lifetime and rank-wide
    failure containment. All ranks must enter this protocol in the same order.

    When the leader's request count fits ``max_inline_count``, its notice
    carries the count, and every rank skips the resumed count collective.
    Otherwise the notice carries ``None`` and every rank runs that collective.
    Only the leader decides, and every follower receives the same notice, so
    all ranks make the same collectives. Where the ranks' own readings of
    whether they are idle can differ, the leader's proposal to wait also opens
    the group's idle vote (``count``'s ``vote``), so each rank follows the
    leader's proposal, not its own reading.
    """

    _WAIT_FOR_REQUEST = -1

    def __init__(
        self,
        send_notice: Callable[[Notice], None],
        receive_notice: Callable[[], Notice],
        max_inline_count: int | None = None,
        open_epoch: Callable[[int], None] | None = None,
    ) -> None:
        """Set the notice transport.

        Args:
            send_notice: Delivers a notice to every follower (leader only).
            receive_notice: Waits for the leader's notice (followers only).
            max_inline_count: The largest count the notice transport carries;
                ``None`` never carries a count.
            open_epoch: Called with the epoch on the leader right before it
                blocks in its fetch, to seal the notice ahead. A failure there
                fails the fetch.
        """
        self._send_notice = send_notice
        self._receive_notice = receive_notice
        self._max_inline_count = max_inline_count
        self._open_epoch = open_epoch
        self._epoch = 0

    @property
    def epoch(self) -> int:
        """The epoch that the next notice carries."""
        return self._epoch

    def count(
        self,
        rank: int,
        requests: list["RequestQueueItem"],
        broadcast: Callable[[int], int],
        fetch: Callable[[], list["RequestQueueItem"]] | None,
        *,
        inline: bool = True,
        ready: Callable[[], bool] | None = None,
        vote: Callable[[], bool] | None = None,
        take: Callable[[], list["RequestQueueItem"]] | None = None,
    ) -> tuple[list["RequestQueueItem"], int]:
        """Publish idle state, fetch on the leader, then resume the count.

        Args:
            inline: Whether ``broadcast`` carries the count alone, so that the
                notice may replace it. Only the leader reads it.
            ready: Whether the leader's deferred fetch would return at once
                with what is queued, read without taking it. Only the leader
                calls it, as the last step before its proposal: when it is
                true, the fetch runs here and the count goes out as usual, so
                no rank waits for a notice.
            vote: The group's idle vote, a collective that returns on every
                rank whether every rank is idle. With it, the leader's
                proposal to wait opens the vote: every rank passes it, or none
                does. When every rank is idle, the group waits for the notice;
                otherwise no rank waits, the leader takes what it has with
                ``take``, and the count goes out as usual.
            take: The leader's fetch that does not wait for a request, for a
                vote that is not idle everywhere.
        """
        proposed = 0
        if rank == 0:
            if fetch is not None and not requests and ready is not None:
                # A failed check fails as a failed fetch does: the followers still
                # take the wait, and its vote, then learn that the fetch failed.
                try:
                    early = ready()
                    if early:
                        requests = fetch()
                        if not isinstance(requests, list):
                            raise TypeError(
                                "The request queue must return its original request list"
                            )
                except Exception:
                    broadcast(self._WAIT_FOR_REQUEST)
                    if vote is None or vote():
                        self._send_notice((self._epoch, False, None))
                    else:
                        broadcast(self._WAIT_FOR_REQUEST)
                    raise
                if early:
                    fetch = None
            proposed = (
                self._WAIT_FOR_REQUEST if fetch is not None and not requests else len(requests)
            )
        count = broadcast(proposed)
        if type(count) is not int or count < self._WAIT_FOR_REQUEST:
            raise ValueError("Invalid shared idle-request count")
        if count == self._WAIT_FOR_REQUEST and vote is not None and not vote():
            # A rank is not idle, so no rank waits: the leader takes what it has
            # without waiting, and its count follows. The wait's value in that
            # count says that the leader's fetch failed.
            if rank == 0:
                try:
                    if take is None:
                        raise ValueError(
                            "The idle leader must provide its fetch that does not wait"
                        )
                    requests = take()
                    if not isinstance(requests, list):
                        raise TypeError("The request queue must return its original request list")
                except Exception:
                    broadcast(self._WAIT_FOR_REQUEST)
                    raise
            count = broadcast(len(requests) if rank == 0 else 0)
            if count == self._WAIT_FOR_REQUEST:
                raise RuntimeError("Leader request fetch failed")
            if type(count) is not int or count < 0:
                raise ValueError("Invalid request count after the idle vote")
            return requests, count
        if count == self._WAIT_FOR_REQUEST:
            if rank == 0:
                if fetch is None:
                    raise ValueError("The idle leader must provide its queue fetch")
                try:
                    if self._open_epoch is not None:
                        self._open_epoch(self._epoch)
                    requests = fetch()
                    if not isinstance(requests, list):
                        raise TypeError("The request queue must return its original request list")
                except Exception:
                    self._send_notice((self._epoch, False, None))
                    raise
                notice_count = None
                if (
                    inline
                    and self._max_inline_count is not None
                    and len(requests) <= self._max_inline_count
                ):
                    notice_count = len(requests)
                self._send_notice((self._epoch, True, notice_count))
            else:
                notice = self._receive_notice()
                if type(notice) is not tuple or len(notice) != 3:
                    raise ValueError("Invalid idle-request notification")
                epoch, ready, notice_count = notice
                if type(epoch) is not int or type(ready) is not bool or epoch != self._epoch:
                    raise ValueError("Out-of-order idle-request notification")
                if not ready:
                    raise RuntimeError("Leader request fetch failed")
                if notice_count is not None and (type(notice_count) is not int or notice_count < 0):
                    raise ValueError("Invalid idle-request notification count")
            if notice_count is None:
                count = broadcast(len(requests) if rank == 0 else 0)
                if type(count) is not int or count < 0:
                    raise ValueError("Invalid post-notification request count")
            else:
                count = notice_count
            # One epoch per notice: every rank takes this branch together, so
            # consecutive notices carry consecutive epochs on every rank.
            self._epoch += 1
        return requests, count
