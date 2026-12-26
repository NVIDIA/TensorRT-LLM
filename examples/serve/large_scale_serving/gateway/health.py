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
"""Backend health probing, fleet discovery, and periodic state persistence loops."""

import asyncio
import errno
import time

from .protocol import DEFAULT_POOL, LOG, close, format_host_header, in_thread

# ---------------------------------------------------------------------------
# Background loops
# ---------------------------------------------------------------------------
PROBE_PATH = "/v1/models"


async def probe(backend, timeout):
    """GET the probe path, classified into three outcomes rather than a boolean.

    "dead" and "timeout" look the same to a boolean probe but mean opposite
    things. A refused connection or an unresolvable host says the process is
    gone -- unambiguous, act at once. A timeout usually says the server is too
    busy to answer a health check, and a server that busy is normally still
    generating tokens fine; taking it out of rotation would turn "slow" into
    "503" with nowhere better to send the traffic.

    The path is `/v1/models` rather than `/health`, and the difference is not
    cosmetic. `/health` answers 200 from anything at that address: on these
    GPU nodes a container registry listens on one of the ports a fleet might
    pick, and it returns a cheerful 200 OK to /health while 404ing every real
    request. The gateway elected it, called it healthy for half an hour, and
    404ed the traffic it sent there -- while the actual worker had died on
    "Address already in use" and nothing said so.

    `/v1/models` cannot be answered by accident. It is 404 until the OpenAI
    routes are mounted, which happens only once the deployment is genuinely
    able to serve, so it tests the two things that matter together: something
    is listening, and that something is ours and ready. It costs a static list
    and no engine work.
    """
    return await probe_addr(backend.host, backend.port, timeout)


async def probe_addr(host, port, timeout):
    """probe(), addressed directly rather than through a Backend record.

    Split out for the mirror control endpoint, which has to ask the same
    question about something that is not a fleet member and therefore has no
    Backend. Sharing the body rather than writing a second check keeps one
    definition of "reachable and ours" -- including the reason probe() uses
    PROBE_PATH and not /health, which applies to a mirror target unchanged and
    for the same reason: a registry container answering 200 to /health on the
    port a fleet member might have used is exactly the thing that looks
    healthy and serves nothing.
    """
    writer = None
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
        writer.write(
            b"GET %s HTTP/1.1\r\nHost: %s\r\nConnection: close\r\n\r\n"
            % (PROBE_PATH.encode("latin-1"), format_host_header(host, port).encode("latin-1"))
        )
        await writer.drain()
        line = await asyncio.wait_for(reader.readline(), timeout)
        return "ok" if b" 200 " in line else "dead"
    except asyncio.TimeoutError:
        return "timeout"
    except (ConnectionError, OSError):
        return "dead"
    finally:
        if writer is not None:
            await close(writer)


def is_refusal(exc):
    """True when nothing was listening, as opposed to anything else.

    ECONNREFUSED only. A timeout is deliberately not counted: a backend too
    busy to accept a connection is usually still generating tokens, and that
    is the case the probe's 20-timeout threshold exists to protect. This adds
    a fast path for the unambiguous death, not a second way to evict a loaded
    backend.

    Unwraps SideError, which tags the side but keeps the original as `cause`.
    """
    inner = getattr(exc, "cause", exc)
    return (
        isinstance(inner, ConnectionRefusedError)
        or getattr(inner, "errno", None) == errno.ECONNREFUSED
    )


def note_refusal(backend, now, window, threshold):
    """Count a refusal against a backend; drop it once they cluster.

    Thresholded rather than acted on at the first one, because ECONNREFUSED is
    also what a healthy backend returns when its listen backlog overflows --
    evicting on a single refusal would turn a load spike into an outage. The
    gap between the two cases is wide enough that the threshold does not need
    to be delicate: a real death produced 192 refusals in a minute and 551 in
    four seconds, while backlog noise is a handful.

    Returns True if this call is what made the backend unhealthy.
    """
    cutoff = now - window
    backend.refusals = [t for t in backend.refusals if t > cutoff]
    backend.refusals.append(now)
    if not backend.healthy or len(backend.refusals) < threshold:
        return False
    LOG.warning(
        "backend %s refused %d connections in %.0fs; dropping it without waiting for the probe",
        backend.job_id,
        len(backend.refusals),
        window,
    )
    backend.healthy = False
    backend.healthy_since = 0.0
    backend.refusals = []
    return True


def apply_probe(backend, result, unhealthy_after):
    if result == "ok":
        backend.timeouts = 0
        # A backend that answers the probe is serving, whatever the request
        # stream said a moment ago: the refusals were either transient or
        # belong to an instance that has since come back.
        backend.refusals = []
        if not backend.healthy:
            backend.healthy = True
            backend.healthy_since = time.time()
            LOG.info("backend %s healthy", backend.job_id)
        return
    if result == "dead":
        if backend.healthy:
            LOG.warning("backend %s unreachable; dropping it now", backend.job_id)
        backend.timeouts = 0
        backend.healthy = False
        backend.healthy_since = 0.0
        return
    backend.timeouts += 1
    if backend.healthy and backend.timeouts >= unhealthy_after:
        LOG.warning(
            "backend %s timed out %d times in a row; marking unhealthy",
            backend.job_id,
            backend.timeouts,
        )
        backend.healthy = False
        backend.healthy_since = 0.0
    elif backend.healthy:
        LOG.info(
            "backend %s health probe timed out (%d/%d)",
            backend.job_id,
            backend.timeouts,
            unhealthy_after,
        )


def read_fleet_state(fleet):
    """The blocking half of one discovery sweep. Runs on a thread.

    reload_users() belongs here because it ends in a single rebind of
    fleet.users, which a reader either sees or does not; the registration
    records are returned rather than applied for the opposite reason.
    """
    fleet.reload_users()
    return fleet.read_registrations()


async def discovery_loop(fleet):
    while True:
        try:
            # Reads on a thread, mutation on the loop. The fleet directory is
            # on the shared filesystem every serving job writes to, and a stall
            # there used to land directly on the request path: 46 backends cost
            # ~45 ms a sweep there against ~1 ms locally.
            records = await in_thread(read_fleet_state, fleet)
            fleet.discover(records)
            if fleet.router.policies is not None:
                fleet.router.policies.reload()
        except Exception:
            LOG.exception("discovery failed")
        await asyncio.sleep(fleet.args.discover_interval)


# Latched, so a misconfiguration says so once instead of once per 30s forever.
_UNLOCKED_SAVE_WARNED = False


def may_save_router_state(fleet):
    """True when this process is the one allowed to persist the pin table.

    Only the supervisor-lock holder writes router state. A handover has two
    gateways alive at once, each holding a full pin table, and every save ends
    in an os.replace onto one path -- so whichever writes last wins and the
    other one's conversations lose their affinity with nothing logged and
    nothing to notice. Hanging the write off the lock makes "who owns the state
    file" the same question as "who owns the fleet", and that one is already
    answered exactly once by construction.
    """
    global _UNLOCKED_SAVE_WARNED
    lock = getattr(fleet, "supervisor_lock", None)
    if lock is None:
        lock = getattr(fleet, "lock", None)
    if lock is None:
        # No lock on the fleet means one gateway, which is how this file ran
        # for its whole life before handover. Keep saving -- silently dropping
        # persistence would be a worse regression than the race the lock
        # guards -- but say it once, because the other way to reach this line
        # is a lock that got renamed out from under the check.
        if not _UNLOCKED_SAVE_WARNED:
            _UNLOCKED_SAVE_WARNED = True
            LOG.warning(
                "no supervisor lock on the fleet; saving router state unguarded, "
                "which is last-writer-wins if two gateways ever overlap"
            )
        return True
    return bool(lock.held) and not bool(getattr(lock, "retired", False))


async def save_router_state(fleet):
    """Persist dirty router state on a worker thread when this process holds the lock."""
    if not may_save_router_state(fleet):
        # A gateway without the lock routes and pins exactly as usual,
        # it just does not own the file. `dirty` is left standing
        # rather than cleared, so everything pinned while waiting for
        # the lock lands in the first snapshot taken after it arrives.
        return False
    # Snapshot on the loop, write on a thread: at 20000 pins the write
    # is a 43 ms json.dump onto the shared filesystem, and the snapshot
    # is what makes it safe to leave the loop.
    state = fleet.router.snapshot()
    if state is None:
        return False
    write_async = getattr(fleet.router, "write_snapshot_async", None)
    if callable(write_async):
        return await write_async(state)
    await in_thread(fleet.router.write_snapshot, state)
    return True


async def router_state_loop(fleet):
    """Snapshot the pin table periodically rather than on every request.

    Saving inline would put a filesystem write on the request path for a
    benefit that is entirely about surviving a restart. A periodic flush costs
    at most one interval's worth of pins, and losing those only means a few
    conversations re-home.
    """
    while True:
        await asyncio.sleep(30)
        try:
            await save_router_state(fleet)
        except Exception:
            LOG.exception("router state save failed")


async def health_loop(fleet):
    while True:
        try:
            backends = [
                b for b in fleet.backends.values() if not getattr(b, "awaiting_rediscovery", False)
            ]
            if backends:
                probed = [(b, getattr(b, "health_epoch", 0)) for b in backends]
                results = await asyncio.gather(
                    *[probe(b, fleet.args.probe_timeout) for b, _ in probed],
                    return_exceptions=True,
                )
                for (backend, epoch), result in zip(probed, results):
                    if (
                        fleet.backends.get(backend.job_id) is not backend
                        or getattr(backend, "awaiting_rediscovery", False)
                        or getattr(backend, "health_epoch", 0) != epoch
                    ):
                        continue
                    if not isinstance(result, str):
                        result = "timeout"
                    apply_probe(backend, result, fleet.args.unhealthy_after)
            fleet.elect()
        except Exception:
            LOG.exception("health loop failed")
        await asyncio.sleep(fleet.args.health_interval)


def newest_registrations(records):
    """One record per (pool, job): the one with the newest heartbeat."""
    newest = {}
    for item in records:
        path, record, pool = item[0], item[1], item[2] if len(item) > 2 else DEFAULT_POOL
        if not isinstance(record, dict):
            continue
        key = (pool, str(record.get("job_id", "")))
        try:
            heartbeat = float(record.get("heartbeat") or 0.0)
        except (TypeError, ValueError):
            heartbeat = 0.0
        if key not in newest or heartbeat >= newest[key][0]:
            newest[key] = (heartbeat, (path, record, pool))
    return [item for _, item in newest.values()]


# The start-up sweep: listings taken a second apart and merged, and how much
# older than --stale-after a heartbeat may be in it (see main_async).
STARTUP_LISTINGS = 3

STARTUP_LISTING_PAUSE = 1.0

STARTUP_STALE_FACTOR = 3


async def startup_registrations(fleet):
    """Registrations for a gateway that has just started, from several listings.

    A gateway taking over by handover restores its predecessor's pins before
    it has seen a single backend. A backend its first listing misses reads as
    gone to every pinned conversation that arrives before the next sweep, and
    each one re-homes: production 14:05Z, two of 19 backends showed up 7 s and
    27 s late and 296 conversations moved for nothing. Several listings a
    second apart cover one that missed an entry mid-rename.
    """
    records = []
    for listing in range(STARTUP_LISTINGS):
        if listing:
            await asyncio.sleep(STARTUP_LISTING_PAUSE)
        records.extend(fleet.read_registrations())
    return newest_registrations(records)


async def initial_health_pass(fleet):
    """One probe sweep, before the listener exists.

    Without SO_REUSEPORT this did not matter: a process that had not bound yet
    was simply not reachable, and by the time anything could ask it a question
    health_loop had long since run. With SO_REUSEPORT the kernel starts handing
    this process a share of new connections the instant it binds, so whatever it
    does not know at that moment is answered *wrongly* rather than late -- every
    backend still healthy=False, so the first requests get 503 "no backend" from
    a process sitting next to a perfectly healthy fleet. Measured over five
    handovers: 16 non-200s in 51408 requests, every one of them the successor's
    first request.

    Bounded, and its outcome is deliberately ignored. A first-ever gateway, or
    one whose fleet is genuinely down, has nothing to find here and must still
    reach its listener and answer 503 from there; refusing to listen until
    something is healthy would turn a degraded deployment into an unreachable
    one. The bound is belt and braces -- probe() already bounds itself to two
    probe_timeouts and they all run concurrently -- so it costs nothing on the
    path where the probes answer.
    """
    backends = [b for b in fleet.backends.values() if not getattr(b, "awaiting_rediscovery", False)]
    if not backends:
        fleet.elect()
        return
    probed = [(b, getattr(b, "health_epoch", 0)) for b in backends]
    deadline = 2 * fleet.args.probe_timeout + 1.0
    try:
        results = await asyncio.wait_for(
            asyncio.gather(
                *[probe(b, fleet.args.probe_timeout) for b, _ in probed],
                return_exceptions=True,
            ),
            deadline,
        )
    except asyncio.TimeoutError:
        LOG.warning("initial health pass unfinished after %.1fs; listening anyway", deadline)
        return
    for (backend, epoch), result in zip(probed, results):
        if (
            fleet.backends.get(backend.job_id) is not backend
            or getattr(backend, "awaiting_rediscovery", False)
            or getattr(backend, "health_epoch", 0) != epoch
        ):
            continue
        if not isinstance(result, str):
            result = "timeout"
        apply_probe(backend, result, fleet.args.unhealthy_after)
    fleet.elect()
