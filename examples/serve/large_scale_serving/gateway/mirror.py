# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Asynchronous best-effort request mirroring to shadow endpoints."""

import asyncio

from .health import save_router_state
from .protocol import LOG, STRIP_REQUEST_HEADERS, close, parse_response_head, read_head


def mirror_table(mirrors):
    """The mirror map as it is reported: job id -> ["host:port", ...].

    A list even when there is one entry. The value used to be a bare string,
    and a shape that changes with the count makes every reader carry both
    branches forever; the count is visible from the length.
    """
    return {job: ["%s:%d" % t for t in targets] for job, targets in sorted(mirrors.items())}


def _mirror_count(fleet, target, key):
    """One event, counted twice: in the totals and against its target.

    The totals answer "is mirroring working"; the per-target split answers
    "which one" -- a question that does not exist with one target and decides
    everything with two, because a comparison where one side silently received
    half the copies is not a comparison.
    """
    fleet.mirror_stats[key] += 1
    fleet.mirror_target_stats["%s:%d" % target][key] += 1


def _mirror_missed(fleet, target, why):
    """Count a failed copy, and stop mirroring to a target that has gone.

    A mirror is set up to answer a question and then left alone, so "keeps
    trying forever" is the default nobody chooses and everybody gets. The
    failures are already counted, but a counter is only a signal to whoever is
    looking at it, and the reason for adding a mirror is usually that nobody is
    looking yet.

    So a target that has missed this many copies in a row is dropped, loudly.
    Consecutive rather than cumulative: a target that answers at all is working,
    and a handful of failures in an hour of copies says nothing. Re-enable it
    with another POST once the target is back -- deliberately manual, since a
    mirror silently resuming is how it came to be pointed at something that no
    longer exists.
    """
    misses = fleet.mirror_misses[target] = fleet.mirror_misses[target] + 1
    if misses < fleet.args.mirror_max_misses:
        return False
    host, port = target
    # Only the dead target is removed. A backend mirrored to two places where
    # one has gone must keep copying to the other -- the healthy half of an
    # experiment is precisely the half still worth having.
    stopped = []
    for job, targets in list(fleet.mirrors.items()):
        if target in targets:
            targets.remove(target)
            stopped.append(job)
            if not targets:
                fleet.mirrors.pop(job, None)
    fleet.mirror_misses.pop(target, None)
    _mirror_count(fleet, target, "disabled")
    # Or a successor would pick the dead target back up from the state file.
    fleet.router.dirty = True
    LOG.error(
        "mirror to %s:%d failed %d times in a row (%s); it is no longer being copied to. "
        "Backends affected: %s. POST /_gateway/mirror again once the target is back.",
        host,
        port,
        misses,
        why,
        ", ".join(sorted(stopped)) or "none",
    )
    return True


async def mirror_request(fleet, target, method, path, headers, body, user):
    """Send a copy of one request to a server the fleet does not own.

    Shadow traffic: the copy exists to make another server do the same work,
    so that its behaviour under a real load can be compared against the
    instance actually serving. Its answer is read to completion and dropped.
    Reading rather than hanging up is deliberate -- an early close invites the
    server to cancel the generation, and a generation it did not finish is not
    the measurement anybody wanted.

    Nothing here may reach the caller. Every failure is counted and swallowed:
    the request being mirrored is the one that matters, and a mirror that can
    turn a served request into an error is worse than no mirror.
    """
    if fleet.mirror_slots.locked():
        # Already at the ceiling. Dropping is the right answer rather than
        # queueing: a target that has stopped draining would otherwise build a
        # backlog of copies that are stale by the time they are sent.
        _mirror_count(fleet, target, "dropped")
        return
    host, port = target
    need_save = False
    async with fleet.mirror_slots:
        up_reader = up_writer = None
        try:
            async with asyncio.timeout(fleet.args.mirror_timeout):
                # Connecting gets its own, much shorter deadline. Sharing the
                # overall one means a target that accepts nothing and refuses
                # nothing -- a dropped route rather than a closed port -- holds
                # a slot for the full timeout, and sixty-four of those hold
                # every slot for fifteen minutes at a time.
                up_reader, up_writer = await asyncio.wait_for(
                    asyncio.open_connection(host, port), fleet.args.mirror_connect_timeout
                )
                lines = [
                    "%s %s HTTP/1.1" % (method, path),
                    "Host: %s:%d" % (host, port),
                    "Connection: close",
                    "Accept-Encoding: identity",
                    "X-Gateway-User: %s" % user,
                    # So the far side can tell copied traffic from the real
                    # thing in its own logs. It has no effect here.
                    "X-Gateway-Mirror: 1",
                ]
                for name, value in headers:
                    if name.lower() in STRIP_REQUEST_HEADERS:
                        continue
                    lines.append("%s: %s" % (name, value))
                up_writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
                if body:
                    up_writer.write(body)
                await up_writer.drain()
                # The status is read before the body is drained, because
                # "delivered" and "accepted" are different questions and only
                # the second one says the mirror is working. A target that
                # answers 404 to everything completes the exchange exactly
                # like one that is serving: connection made, request written,
                # response read to EOF. Counting only that made a mirror that
                # had never processed a single request report 2959 sent.
                # The head, and then nothing. Measured against this fleet's
                # own target: a request closed immediately after its status
                # line still produced all 200 requested tokens, exactly as one
                # read to completion did. The server does not take the hang-up
                # as a cancellation, so draining the body buys no extra work
                # from it -- it only moves the bytes.
                #
                # And those bytes are the expensive part. The traffic being
                # copied here carries prompts with a median around 80k tokens,
                # so reading every response back to EOF would put a second
                # full response through the same event loop that is serving
                # the first, for nothing.
                head, _ = await read_head(up_reader)
                status = 0
                if head is not None:
                    try:
                        line, _ = parse_response_head(head)
                        status = int(line.split(" ")[1])
                    except (ValueError, IndexError):
                        status = 0
            if 200 <= status < 300:
                _mirror_count(fleet, target, "sent")
                fleet.mirror_misses.pop(target, None)
            elif status == 0:
                # Connected, wrote, and got nothing back that parses as a
                # response. Not a transport failure and not an answer either.
                _mirror_count(fleet, target, "no_response")
                if _mirror_missed(fleet, target, "no parsable response"):
                    need_save = True
            else:
                # A target rejecting every copy is as useless as one that is
                # down, so it counts against the same budget. Without this the
                # only symptom is a counter nobody is watching -- which is how
                # a mirror can run for an hour against a server that processed
                # none of it.
                _mirror_count(fleet, target, "rejected_%dxx" % (status // 100))
                if _mirror_missed(fleet, target, "HTTP %d" % status):
                    need_save = True
        except asyncio.CancelledError:
            _mirror_count(fleet, target, "failed")
            raise
        except (OSError, ConnectionError, TimeoutError, asyncio.TimeoutError) as exc:
            _mirror_count(fleet, target, "failed")
            if _mirror_missed(fleet, target, exc):
                need_save = True
            # One line per distinct failure would be one line per request when
            # a target is down, so this is deliberately quiet; the counters in
            # /_gateway/fleet are the place to notice.
            LOG.debug("mirror to %s:%d failed: %s", host, port, exc)
        except Exception:  # noqa: BLE001 - a mirror may not take down a request
            _mirror_count(fleet, target, "failed")
            LOG.exception("mirror to %s:%d raised", host, port)
        finally:
            if up_writer is not None:
                await close(up_writer)
    if need_save:
        await save_router_state(fleet)
