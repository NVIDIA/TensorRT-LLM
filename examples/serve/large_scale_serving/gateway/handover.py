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
"""In-flight request tracking and same-host hot handover lifecycle."""

import asyncio
import json
import logging
import os
import signal
import sys
import threading
import time
import uuid

from .protocol import LOG, MAX_HEAD_BYTES, close


class InflightCounter:
    """How many requests this PROCESS is currently serving.

    `Fleet.inflight` already counts requests, but per backend, and it is the
    wrong instrument for a drain: it is keyed by job id, it is only maintained
    around `proxy`, and every early return above that -- an unparsable head, a
    401, a 503 with no backend, anything under `/_gateway/` -- never touches
    it. A handover has to answer a different question, "does this process
    still owe anybody a response", and that one has to count all of them.

    One module-level instance guards every concurrent handler at once, which
    is safe because `__enter__`/`__exit__` only add and subtract; there is no
    per-use state to collide.

    No lock, deliberately. Every mutation happens on the event loop thread, so
    `+= 1` is already exact -- `in_thread` work never reaches here. An
    `asyncio.Lock` would be worse than useless: acquiring it is an `await`, and
    that would open a suspension point between the increment and the guarded
    block where a cancellation could slip in and leak a count forever.
    """

    def __init__(self):
        self.count = 0
        self._idle_waiters = []

    def __enter__(self):
        self.count += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        # Synchronous, so it runs on the cancellation path too -- which is the
        # entire point. This gateway used to see a steady trickle of "Task was
        # destroyed but it is pending!" from clients that hung up mid-stream
        # (HANDLERS now holds every handler), and a counter those could escape
        # would never fall back to zero, so every drain would sit out its full
        # deadline and then report phantom abandoned requests.
        self.count -= 1
        if self.count == 0:
            for waiter in self._idle_waiters:
                if not waiter.done():
                    waiter.set_result(None)
            self._idle_waiters.clear()
        return False

    async def wait_idle(self):
        """Block until this process owes nobody a response."""
        if self.count == 0:
            return
        # A future made here, on the loop that is actually draining, rather
        # than an asyncio.Event built in __init__. INFLIGHT is a module global
        # constructed at import time, and an asyncio primitive binds to the
        # first loop that awaits it and then refuses every other one with
        # "bound to a different event loop" -- measured. One gateway process
        # only ever runs one loop, but a test that calls asyncio.run() twice
        # would trip over it, and that is precisely what a drain test does.
        waiter = asyncio.get_running_loop().create_future()
        self._idle_waiters.append(waiter)
        try:
            await waiter
        finally:
            # The deadline expiring cancels this; leaving a dead future behind
            # would make the next zero-crossing call set_result on it.
            if waiter in self._idle_waiters:
                self._idle_waiters.remove(waiter)


# Process-level, not per-Gateway: the drain and the handover endpoints ask
# about the process, and there is exactly one Gateway in it anyway.
INFLIGHT = InflightCounter()

# The event loop references tasks only weakly, so a task that nothing else
# references can be garbage-collected in the middle of an await. asyncio reports
# that as "Task was destroyed but it is pending!", and the work just stops. These
# sets are the references: request handlers (see Gateway.handle), and work that
# nobody awaits (see spawn).
HANDLERS = set()

BACKGROUND = set()


def spawn(coro):
    """Start work that nobody awaits, and keep it referenced until it is done."""
    task = asyncio.create_task(coro)
    BACKGROUND.add(task)
    task.add_done_callback(BACKGROUND.discard)
    return task


# ---------------------------------------------------------------------------
# Hot handover
# ---------------------------------------------------------------------------
# Replacing the gateway process without refusing a connection. The successor
# binds the same port with SO_REUSEPORT while this process is still serving on
# it, proves itself, and only then does this process stop accepting.
#
# Phases are exactly the ones the design contract names; nothing else may
# appear in a status answer, because that answer is what a script driving a
# rollout branches on.
HANDOVER_PHASES = ("idle", "spawning", "waiting_ready", "draining", "done", "aborted")

# The phases a new handover may be started from. "aborted" is one of them on
# purpose: an abort leaves this process fully in service, so a second attempt
# once the reason has been fixed is an ordinary request, not a retry of
# something still running. "done" is not: this process is on its way out and
# the successor is the one to ask.
HANDOVER_RESTARTABLE = ("idle", "aborted")

HANDOVER_POLL_INTERVAL = 1.0

# How long the successor gets to answer SIGTERM before SIGKILL. It has its own
# drain to run and almost nothing to drain, so this is short.
HANDOVER_TERM_GRACE = 10.0

HANDOVER_KILL_GRACE = 10.0

# 202 and 409 are not errors, so they are not in ERROR_REASONS -- which
# error_response() indexes in step with ERROR_BODIES, and neither has a body
# for these. Kept here rather than widening that pair.
HANDOVER_REASONS = {
    202: "Accepted",
    400: "Bad Request",
    409: "Conflict",
    503: "Service Unavailable",
}


def dial_host(host):
    """The address to connect to for a listener bound to `host`.

    A wildcard bind has no address to dial back: 0.0.0.0 as a *destination*
    only works by accident, and on some stacks not at all. The successor binds
    exactly what this process bound, so the question is only ever "what reaches
    our own port from here".
    """
    if host in ("", "0.0.0.0", "*"):
        return "127.0.0.1"
    if host in ("::", "[::]"):
        return "::1"
    return host


def successor_argv():
    """The command line for the next generation: this one, with --router-only.

    Absolute, because the successor is started with start_new_session and will
    outlive the process whose relative paths made sense. --router-only appears
    exactly once. Every generation after the first already carries it, and
    appending it unconditionally, which argparse tolerates, grew the command
    line by one copy per handover (three copies in production by 10-15 19:08Z); copies
    an earlier generation added are dropped here too.
    """
    args = [arg for arg in sys.argv[1:] if arg != "--router-only"]
    return [sys.executable, os.path.abspath(sys.argv[0])] + args + ["--router-only"]


def pid_file_path(args):
    """Where this generation announces itself: `<GW_DIR>/gateway.pid`.

    GW_DIR is not passed to this process. gateway.sbatch keeps the users file
    in it (`--users "$GW_OWN/users.txt"`), and --users is both required and
    always inside that directory, so it is the handle on GW_DIR that already
    exists. Deriving the path from it keeps the two in step without adding a
    CLI knob the contract does not list.
    """
    return os.path.join(os.path.dirname(os.path.abspath(args.users)), "gateway.pid")


def write_pid_file(args):
    """Announce this generation's pid, atomically. Returns the path, or None.

    Atomic because the job script reads this while a successor is writing it,
    and a reader that catches a half-written file does not get an error -- it
    gets a shorter number, which is a perfectly valid pid belonging to somebody
    else. The temporary name carries the pid for the reason Router.save's does:
    two generations overlap by design during a handover, and one shared
    temporary name is one of them clobbering the other's write.
    """
    path = pid_file_path(args)
    tmp = "%s.tmp.%d" % (path, os.getpid())
    try:
        with open(tmp, "w") as handle:
            handle.write("%d\n" % os.getpid())
            handle.flush()
            # The reader is a shell script on a different clock; a pid sitting
            # in the page cache is not an announcement.
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        # Advisory. Losing it costs the job script its handle on the current
        # generation, which is a problem for the job script -- not a reason for
        # a gateway that is otherwise serving fine to refuse to start.
        LOG.warning("could not write pid file %s: %s", path, exc)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        return None
    LOG.info("pid file: %s (pid %d)", path, os.getpid())
    return path


async def successor_ready(host, port, pid, timeout):
    """Is the gateway that answered on `port` the successor, and is it ready?

    The pid check is not belt and braces. The successor binds with
    SO_REUSEPORT, so for the length of the handover there are two listeners on
    this port and the kernel gives each new connection to whichever one the
    4-tuple hashes to -- which means roughly half of these polls reach the
    *outgoing* gateway. That one is ready by definition and would cheerfully
    answer 200 to its own question, and taking that as proof would close the
    outgoing listener while the successor was still loading: precisely the
    outage this sequence exists to prevent. Every new connection re-hashes, so
    the poll that reaches the successor arrives within a few attempts.

    The answer is the successor's ready report when it is the successor and
    ready -- truthy, so a caller that only asks "is it" can treat it as a
    bool -- and False otherwise.
    """
    writer = None
    raw = b""
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
        writer.write(
            b"GET /_gateway/ready HTTP/1.1\r\nHost: %s\r\nConnection: close\r\n\r\n"
            % host.encode("latin-1")
        )
        await writer.drain()
        # Read to EOF rather than one chunk: the answer is small, but "small"
        # is not "one segment", and a truncated body reads as a pid mismatch,
        # which would stall the handover until the timeout for no reason.
        while len(raw) < MAX_HEAD_BYTES:
            chunk = await asyncio.wait_for(reader.read(8192), timeout)
            if not chunk:
                break
            raw += chunk
    except (asyncio.TimeoutError, ConnectionError, OSError):
        return False
    finally:
        if writer is not None:
            await close(writer)
    head, _, body = raw.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n")[0] if head else b""
    if b" 200 " not in status_line:
        return False
    try:
        report = json.loads(body)
        answered_by = report.get("pid")
    except (ValueError, AttributeError):
        return False
    return report if answered_by == pid else False


async def terminate_successor(proc):
    """Stop a successor that never became ready. Does not return until it is gone.

    SIGTERM first, so its own drain runs and the handful of connections the
    kernel already handed it finish instead of being cut; SIGKILL only once it
    has had its grace period. The signals go to the process *group*: the
    successor leads one of its own (start_new_session), so the group is the way
    to reach anything it spawned -- serve.sh, fleetctl, an sbatch -- which a
    bare proc.terminate() would orphan.
    """
    if proc.returncode is not None:
        return proc.returncode
    escalation = ((signal.SIGTERM, HANDOVER_TERM_GRACE), (signal.SIGKILL, HANDOVER_KILL_GRACE))
    for sig, grace in escalation:
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except (ProcessLookupError, PermissionError, OSError) as exc:
            # Racing its exit, or a group this process may not signal. Fall
            # back to the child itself: it is the one holding the port, which
            # is the part that must not survive.
            LOG.debug("could not signal successor group: %s", exc)
            try:
                proc.send_signal(sig)
            except ProcessLookupError:
                pass
        try:
            # wait() also reaps it. An unreaped successor is a zombie holding
            # nothing, but it is also the only evidence left that the abort
            # finished, and the status endpoint would keep reporting a pid that
            # no longer means anything.
            return await asyncio.wait_for(proc.wait(), grace)
        except asyncio.TimeoutError:
            LOG.warning("successor %d ignored %s; escalating", proc.pid, sig.name)
    # SIGKILL cannot be ignored, so getting here means the child is stuck in
    # uninterruptible sleep and there is nothing further to try. Say so loudly:
    # it may still hold a share of the port.
    LOG.error("successor %d survived SIGKILL; it may still be sharing the port", proc.pid)
    return None


class Handover:
    """Hands this process's port to a fresh one without refusing a connection.

    The eight steps of the design contract, with the ordering property that
    makes the whole thing tractable stated once, here: **this process does not
    close its listener until step 6**, which is after the successor has proved
    itself on the port. Every failure before that point is therefore a no-op
    for traffic -- the successor is killed and this process carries on with a
    listener it never stopped using, so there is nothing to reopen and no
    window in which nobody is accepting. Nothing below may move the close()
    earlier, and nothing before it may become irreversible.

    Steps 2, 7 and 8 are not implemented here. The pin-table flush belongs to
    the router, the supervisor lock to the supervisor and the drain to the
    request path; this class calls them and owns the order they happen in.
    They are resolved by name at call time rather than assumed, so this
    sequence can land and be exercised before they do: a missing collaborator
    degrades one step and says so, instead of turning the whole handover into
    an AttributeError halfway through.

    One trap, because it is invisible and it is fatal. asyncio's subprocess
    transport kills the child it is holding when the transport closes, and the
    transport closes on any orderly interpreter shutdown -- so from step 6,
    when the successor is the only listener left, this process exiting
    *politely* takes the gateway down with it. `_run` leaves through os._exit
    for that reason and swallows a cancel during the drain for the same one.
    Anything else added here that can end this process between step 6 and the
    exit has to go the same way.
    """

    def __init__(self, fleet):
        self.fleet = fleet
        self.server = None
        self.phase = "idle"
        self.successor = None
        self.successor_pid = None
        self.started_at = None
        self.detail = "no handover has been started"
        # Held so the task is not collected mid-handover; see _run().
        self.task = None
        self.supervisor_task = None
        self.discovery_task = None
        self._handover_token = None
        # Pools the operator retired with this handover. Any other pool this
        # process serves, the successor has to serve too; see _wait_ready().
        self.dropping = ()

    def attach(self, server):
        """Take the listener. Called once the bind has succeeded, never before."""
        self.server = server

    def attach_supervisor(self, task):
        """Record the supervisor loop task so handover can quiesce it before lock release."""
        self.supervisor_task = task

    def attach_discovery(self, task):
        """Record the discovery loop task so handover can quiesce it before final ledger flush."""
        self.discovery_task = task

    def listening(self):
        # Server.close() drops the socket list, so this is the question
        # "is the listener still open" and not "was it ever opened".
        return self.server is not None and bool(self.server.sockets)

    def inflight(self):
        """Requests this process is still serving, from the process-level counter.

        The same number the drain works from, deliberately: a status answer
        that counts differently from the thing deciding when to stop waiting is
        worse than no status answer at all.
        """
        counter = globals().get("INFLIGHT")
        if counter is None:
            # Not merged yet. The per-backend table the request path already
            # keeps is the nearest thing this file has on its own, and it
            # misses every request that never reached a backend -- which is
            # the gap the process-level counter exists to close.
            return sum(self.fleet.inflight.values())
        return counter.count

    def ready(self):
        """(ready, why): can this process take traffic right now?

        The contract's three conditions, cheapest first. "Fleet dir read" is
        checked as "the directory is still there" plus the healthy-backend test
        below, which cannot pass unless a sweep has read a registration out of
        it and a probe has answered.
        """
        if not self.listening():
            return False, "not listening"
        if self.phase in ("draining", "done"):
            return False, "handed over; no longer taking new traffic"
        fleet_dir = self.fleet.args.fleet_dir
        if not os.path.isdir(fleet_dir):
            return False, "fleet dir %s is not a readable directory" % fleet_dir
        healthy = self.fleet.serving()
        if not healthy:
            return False, "no healthy backend"
        return True, "%d healthy backend(s)" % len(healthy)

    def _supervisor_unavailable(self):
        lock = getattr(self.fleet, "supervisor_lock", None)
        return lock is not None and (
            not lock.held
            or getattr(lock, "retired", False)
            or getattr(self.fleet, "_takeover_loading", False)
            or getattr(self.fleet, "_takeover_pending", False)
        )

    def lifecycle_refusal(self):
        """Why this process must not act on the fleet's lifecycle, or None.

        `start_server` and `stop_server` submit and cancel jobs -- the same
        actions `supervise` takes, reached through a different door. `supervise`
        is gated on the supervisor lock; these two were not, and a handover is
        what makes that gap load-bearing: through steps 4 to 6 both generations
        are accepting HTTP, and the kernel decides which of them gets the POST.
        A `stop_server` landing on the *successor* would release every serving
        job and clear `superseded` while the outgoing process was still the
        supervisor -- and that one would see an empty fleet and resubmit. Two
        supervisors acting at once is the single thing the lock exists to
        prevent, so these two have to answer to it as well.

        The two conditions are different failures, and the messages say which.
        Without the lock this process is not the supervisor and was never
        entitled to act. With the lock but mid-handover it is about to stop
        being one: it would take the action, record `stopped` on itself alone,
        and hand the fleet to a successor that knows nothing about it and
        resubmits within the minute.

        A deployment with no supervisor lock at all -- the class missing, not
        the lock unheld -- keeps today's behaviour. There is only one gateway
        in that world, so there is nothing to be exclusive about.
        """
        lock = getattr(self.fleet, "supervisor_lock", None)
        if self._supervisor_unavailable():
            return {
                "error": "this gateway is not the fleet's supervisor",
                "detail": "lifecycle actions belong to whichever generation holds %s"
                % getattr(lock, "path", "the supervisor lock"),
                "phase": self.phase,
            }
        if self.phase not in HANDOVER_RESTARTABLE:
            return {
                "error": "a handover is in progress on this gateway",
                "detail": self.detail,
                "phase": self.phase,
            }
        return None

    def status(self):
        """Exactly the five fields the contract names, and no others."""
        return {
            "phase": self.phase,
            "successor_pid": self.successor_pid,
            "inflight": self.inflight(),
            "started_at": self.started_at,
            "detail": self.detail,
        }

    # -- steps 1-3, on the request's own task ------------------------------
    async def start(self, drop_pools=()):
        """Steps 1 to 3. Returns (http status, body).

        The spawn happens here rather than on the background task because the
        answer has to carry the successor's pid, and a 503 has to mean "the
        spawn failed" rather than "ask again later". Everything after the spawn
        can be answered for asynchronously, and is.

        `drop_pools` names pools this process serves that the successor may
        leave out: retiring a pool, on purpose. Any other pool the successor
        lacks aborts the handover -- see _wait_ready().
        """
        if self.phase not in HANDOVER_RESTARTABLE:
            return 409, {
                "status": "already_running",
                "successor_pid": self.successor_pid,
                "phase": self.phase,
                "detail": self.detail,
            }
        if self._supervisor_unavailable():
            return 409, {
                "status": "not_supervisor",
                "detail": "this gateway does not hold the supervisor lock; handover refused",
                "phase": self.phase,
            }
        unknown = sorted(set(drop_pools) - set(self.fleet.pools))
        if unknown:
            return 400, {
                "status": "bad_request",
                "detail": "drop_pools names pool(s) this gateway does not serve: %s"
                % ", ".join(unknown),
                "pools": list(self.fleet.pools),
            }
        self.dropping = tuple(drop_pools)
        # The test above and the claim below are one block on purpose: there is
        # no await between them, so on a single-threaded loop a second POST
        # arriving mid-handover cannot pass the test. An await here would
        # reintroduce exactly the double spawn this prevents -- two successors
        # racing for one port, one of which nobody holds a handle on.
        self.phase = "spawning"
        self.started_at = time.time()
        self.successor = None
        self.successor_pid = None
        self.detail = "flushing the pin table"
        LOG.info("handover requested; flushing the pin table before spawning")

        # -- step 2 --------------------------------------------------------
        # Before the spawn, and on the event loop rather than a thread, so
        # "before" is a fact rather than a scheduling accident: the successor
        # reads this file as it boots, and a pin table one flush behind
        # re-homes every conversation that moved since the last periodic save.
        # Awaited to completion here rather than alongside the spawn: "before"
        # is the guarantee, and a flush racing the successor's startup read is
        # not one.
        # Pause new backend reclaims and wait for any in-flight `serve.sh quit`
        # before flushing state and spawning the successor so outgoing and
        # incoming gateways cannot disagree on quitting state during overlap.
        from .supervisor import pause_reclaims, resume_reclaims

        reclaim_timeout = min(
            30.0, max(5.0, float(getattr(self.fleet.args, "probe_timeout", 5.0)) * 2.0)
        )
        try:
            if not await pause_reclaims(self.fleet, timeout=reclaim_timeout):
                resume_reclaims(self.fleet)
                self._set(
                    "aborted",
                    "in-flight backend reclaim did not finish within %.1fs" % reclaim_timeout,
                )
                LOG.error("handover: %s", self.detail)
                return 503, {
                    "status": "reclaim_busy",
                    "successor_pid": None,
                    "detail": self.detail,
                }

            await self._flush_router()
            if not await self._flush_relay_jobs():
                resume_reclaims(self.fleet)
                self._set(
                    "aborted",
                    "could not flush relay/quitting state before spawning successor",
                )
                LOG.error("handover: %s", self.detail)
                return 503, {
                    "status": "relay_flush_failed",
                    "successor_pid": None,
                    "detail": self.detail,
                }

            # -- step 3 --------------------------------------------------------
            try:
                self.successor = await self._spawn()
            except OSError as exc:
                self._clear_handover_pending()
                resume_reclaims(self.fleet)
                self._set("aborted", "could not spawn a successor: %s" % exc)
                LOG.error("handover: %s", self.detail)
                return 503, {
                    "status": "spawn_failed",
                    "successor_pid": None,
                    "detail": self.detail,
                }
        except BaseException:
            self._clear_handover_pending()
            resume_reclaims(self.fleet)
            self._set("aborted", "handover interrupted before spawning successor")
            raise
        self.successor_pid = self.successor.pid
        self._set(
            "waiting_ready",
            "successor %d spawned; waiting for it to report ready" % self.successor_pid,
        )
        LOG.info("handover: successor is pid %d", self.successor_pid)
        self.task = asyncio.ensure_future(self._run())
        return 202, {"status": "started", "successor_pid": self.successor_pid}

    async def _spawn(self):
        argv = successor_argv()
        LOG.info("handover: spawning %s", " ".join(argv))
        # start_new_session because the successor has to outlive this process:
        # it is still serving after step 8 exits, and under SLURM it must not
        # be in a process group the scheduler tears down with its parent.
        #
        # stdout and stderr are deliberately inherited rather than piped. A
        # pipe nobody reads fills at 64 KiB and blocks the successor on its
        # next log line -- an outage with no symptom, from a gateway that looks
        # alive in every way except that it never answers. The inherited
        # descriptors are the job's own output file and stay valid after this
        # process is gone. stdin is closed for the opposite reason: nothing
        # will ever write to it, and inheriting a terminal would make the
        # successor stop on SIGTTIN.
        return await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )

    # -- steps 4-8, on a task of its own -----------------------------------
    async def _run(self):
        ready = False
        try:
            ready = await self._wait_ready()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOG.exception("handover: waiting for the successor failed")
            self.detail = "waiting for the successor failed: %s" % exc
        if not ready:
            await self._abort(self.detail)
            return

        # -- step 6: the point of no return --------------------------------
        # Everything above this line is reversible and everything below it is
        # not. The listener closes here and not one step earlier, which is the
        # entire reason the abort above is safe -- and the reason no failure
        # from here on may kill the successor: it is the only listener left.
        self._set("draining", "listener closed; successor %d owns the port" % self.successor_pid)
        LOG.info(
            "handover: closing the listener; every new connection now goes to %d",
            self.successor_pid,
        )
        self.server.close()

        # -- step 7 --------------------------------------------------------
        # Past step 6 this process must reach os._exit(0) regardless of
        # cancellation or exceptions; normal teardown would SIGKILL the
        # successor that now owns the listener.
        cancelled = False
        try:
            await self._release_lock()
        except asyncio.CancelledError:
            cancelled = True
            LOG.warning("handover: lock release cancelled; completing handoff anyway")
        except Exception:
            LOG.exception("handover: releasing the supervisor lock failed")

        # -- step 8 --------------------------------------------------------
        if not cancelled:
            try:
                await self._drain()
            except asyncio.CancelledError:
                # Deliberately not re-raised, which nothing else in this file does.
                # A cancel here means the process is winding down some other way,
                # and winding down is the one thing that must not happen now: see
                # the exit below for what an orderly shutdown does to the
                # successor. Fall through to it instead.
                LOG.warning("handover: drain cancelled; leaving without finishing it")
            except Exception:
                # Exiting is still right: this process has no listener and no lock,
                # so staying up serves nobody. Say what went wrong and go.
                LOG.exception("handover: drain failed; exiting anyway")
        self._set("done", "handed over to %d" % self.successor_pid)
        LOG.info("handover complete; exiting 0")
        # os._exit, and not for speed. asyncio's subprocess transport kills the
        # child it is holding when it is closed, and it is closed on the way
        # out of asyncio.run() -- so an orderly exit here reaches interpreter
        # shutdown and SIGKILLs the successor, which by this point is the only
        # listener on the port. start_new_session does not help: the kill is a
        # direct one, aimed at a pid this process still holds a handle on.
        # Measured on 3.12.3: an ordinary exit leaves the successor dead, this
        # one leaves it serving.
        #
        # Nothing is lost by leaving this way. The listener is closed, the
        # drain is done, the supervisor lock is gone, and the pin table must
        # NOT be written from here -- after step 7 this process is no longer
        # the lock holder, and the lock holder is the only one allowed to
        # persist router state.
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (ValueError, OSError):
                pass
        logging.shutdown()
        os._exit(0)

    async def _wait_ready(self):
        """Steps 4 and 5: poll the successor until it reports ready, or give up."""
        args = self.fleet.args
        host = dial_host(args.host)
        limit = time.monotonic() + args.handover_ready_timeout
        while True:
            # Asked first, and every round: a successor that failed to bind --
            # the likeliest reason for one not to come up -- exits in under a
            # second, and waiting out a three minute timeout to report that
            # would be three minutes of a handover nobody can cancel.
            if self.successor.returncode is not None:
                self.detail = "successor exited with status %s before reporting ready" % (
                    self.successor.returncode,
                )
                return False
            report = await successor_ready(host, args.port, self.successor_pid, args.probe_timeout)
            if report:
                missing = self.missing_pools(report)
                if missing:
                    # Ready, and incomplete. From the moment the listener
                    # closes a missing pool's backends would get no traffic,
                    # their conversations would re-home and nothing would
                    # supervise them -- so this is refused outright rather
                    # than waited on: nothing about the successor will change
                    # by itself.
                    self.detail = (
                        "successor %d does not serve pool(s) %s, so their backends would drop "
                        "out of routing and supervision; restore them (--pool or %s) and hand "
                        'over again, or retire them on purpose with {"drop_pools": [...]}'
                        % (
                            self.successor_pid,
                            ", ".join(missing),
                            getattr(args, "pools_file", None) or "a pools file",
                        )
                    )
                    return False
                LOG.info("handover: successor %d reports ready", self.successor_pid)
                return True
            left = limit - time.monotonic()
            if left <= 0:
                self.detail = "successor %d did not report ready within %ds" % (
                    self.successor_pid,
                    args.handover_ready_timeout,
                )
                return False
            self.detail = "waiting for successor %d to report ready (%ds left)" % (
                self.successor_pid,
                round(left),
            )
            await asyncio.sleep(HANDOVER_POLL_INTERVAL)

    def missing_pools(self, report):
        """Pools this process serves that the successor's ready report lacks.

        Less the ones being retired with this handover. A successor that says
        nothing about pools -- one built before they existed -- serves none.
        """
        theirs = report.get("pools") if isinstance(report, dict) else None
        theirs = set(theirs) if isinstance(theirs, list) else set()
        return sorted(set(self.fleet.pools) - set(self.dropping) - theirs)

    async def _abort(self, why):
        """Kill the successor and stay in service.

        Safe only because step 6 has not run: this process still holds the
        listener it has held all along, so there is nothing to reopen and no
        moment when nobody was accepting. The one thing that must not survive
        this function is the successor -- it is bound to our port with
        SO_REUSEPORT, so a survivor keeps taking a share of every new
        connection while believing it is still starting up.
        """
        proc = self.successor
        self.successor = None
        if proc is not None:
            await terminate_successor(proc)
        # Put the pid file back. The successor wrote its own at startup and the
        # job script waits on whichever generation it names; leaving a dead pid
        # there ends the SLURM job while this gateway is still serving, which
        # turns a handover that failed safely into an outage.
        from .supervisor import resume_reclaims

        self._clear_handover_pending()
        resume_reclaims(self.fleet)
        write_pid_file(self.fleet.args)
        self._set("aborted", why)
        LOG.warning("handover aborted: %s; still serving on the original listener", why)

    def _clear_handover_pending(self):
        token = self._handover_token
        self._handover_token = None
        if not token:
            return
        from .supervisor import clear_handover_pending, record_stale_handover_marker

        if not clear_handover_pending(self.fleet.args, expected_token=token):
            record_stale_handover_marker(self.fleet, token)

    # -- collaborators owned by other work items ---------------------------
    async def _flush_router(self):
        """Step 2, via Router.flush_now()."""
        flush = getattr(self.fleet.router, "flush_now", None)
        if flush is None:
            LOG.error(
                "handover: Router.flush_now() is missing; the successor will boot from "
                "whatever the periodic save last wrote"
            )
            return
        try:
            # It is a coroutine, and the await is the entire point: without it
            # this line builds a coroutine object, drops it, and returns having
            # written nothing -- and the successor then boots from a stale pin
            # table with not one word in the log to say so.
            written = await flush()
        except OSError:
            # A pin table one flush behind costs cache warmth on whatever moved
            # recently, and nothing else. Not a reason to refuse a handover
            # that is otherwise fine.
            LOG.exception("handover: flushing the pin table failed; continuing")
            return
        if written is False:
            LOG.info("handover: --router-state is disabled; nothing to flush")

    def _relay_state_is_dirty(self):
        from .supervisor import _pool_states, _quitting_snapshot, _relay_state_snapshot

        dirty_quitting = _quitting_snapshot(self.fleet) != getattr(
            self.fleet, "_last_saved_quitting", {}
        )
        last_relay_state = getattr(self.fleet, "_last_saved_relay_state", None)
        dirty_relay_state = (
            last_relay_state is not None and _relay_state_snapshot(self.fleet) != last_relay_state
        )
        flag_dirty = getattr(self.fleet, "_relay_save_dirty", False) or any(
            getattr(state, "_relay_save_dirty", False) for _, state in _pool_states(self.fleet)
        )
        return dirty_quitting or dirty_relay_state or flag_dirty

    async def _flush_relay_jobs(
        self, allow_retired=False, only_if_dirty=False, handover_commit=None, timeout=5.0
    ):
        """Step 2b: persist quitting/relay state before spawning the successor."""
        from .supervisor import (
            _pool_states,
            _relay_state_snapshot,
            clear_handover_pending,
            record_stale_handover_marker,
            save_relay_jobs,
            wait_pending_relay_saves,
            write_handover_pending,
        )

        deadline = time.monotonic() + max(0.0, float(timeout))
        has_state = (
            False
            if only_if_dirty
            else any(
                getattr(state, "quitting", None)
                or getattr(state, "relay_jobs", None)
                or getattr(state, "recovery_jobs", None)
                or getattr(state, "pending", None)
                or getattr(state, "stopped", False)
                or getattr(state, "_stop_released", None)
                or getattr(state, "_failed_releases", None)
                or getattr(state, "_relay_save_dirty", False)
                for _, state in _pool_states(self.fleet)
            )
        )
        ok = True
        need_save = bool(handover_commit) or (
            self._relay_state_is_dirty()
            if only_if_dirty
            else (has_state or self._relay_state_is_dirty())
        )
        for _ in range(4):
            if not need_save:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                ok = False
                break
            pre_snap = _relay_state_snapshot(self.fleet)
            try:
                ok = await asyncio.wait_for(
                    save_relay_jobs(
                        self.fleet,
                        allow_retired=allow_retired,
                        handover_commit=handover_commit,
                    ),
                    timeout=remaining,
                )
            except asyncio.TimeoutError:
                ok = False
                break
            if not ok:
                break
            if getattr(self.fleet, "_last_saved_relay_state", None) is not None:
                need_save = self._relay_state_is_dirty()
            else:
                need_save = _relay_state_snapshot(self.fleet) != pre_snap
        remaining = max(0.0, deadline - time.monotonic())
        drained = await wait_pending_relay_saves(self.fleet, timeout=remaining)
        if ok and drained and self._relay_state_is_dirty():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                ok = False
            else:
                try:
                    ok = await asyncio.wait_for(
                        save_relay_jobs(
                            self.fleet,
                            allow_retired=allow_retired,
                            handover_commit=handover_commit,
                        ),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError:
                    ok = False
                if ok:
                    remaining = max(0.0, deadline - time.monotonic())
                    drained = await wait_pending_relay_saves(self.fleet, timeout=remaining)
        if not (ok and drained and not self._relay_state_is_dirty()):
            return False
        if not allow_retired:
            lock = getattr(self.fleet, "supervisor_lock", None)
            if lock is not None and getattr(lock, "held", False):
                token = self._handover_token or (
                    "%d:%d:%s" % (os.getpid(), time.time_ns(), uuid.uuid4().hex)
                )
                remaining = max(0.05, deadline - time.monotonic())
                cancel_event = threading.Event()
                arm_task = asyncio.create_task(
                    asyncio.to_thread(write_handover_pending, self.fleet.args, token, cancel_event)
                )

                def _cleanup_aborted_marker(
                    _fut, _fleet=self.fleet, _args=self.fleet.args, _tok=token
                ):
                    if not clear_handover_pending(_args, expected_token=_tok):
                        record_stale_handover_marker(_fleet, _tok)

                try:
                    armed = await asyncio.wait_for(asyncio.shield(arm_task), timeout=remaining)
                except (OSError, asyncio.TimeoutError) as exc:
                    cancel_event.set()
                    if arm_task.done():
                        if not clear_handover_pending(self.fleet.args, expected_token=token):
                            record_stale_handover_marker(self.fleet, token)
                    else:
                        arm_task.add_done_callback(_cleanup_aborted_marker)
                    LOG.warning("handover: cannot arm handover pending marker: %s", exc)
                    return False
                except BaseException:
                    cancel_event.set()
                    if arm_task.done():
                        if not clear_handover_pending(self.fleet.args, expected_token=token):
                            record_stale_handover_marker(self.fleet, token)
                    else:
                        arm_task.add_done_callback(_cleanup_aborted_marker)
                    raise
                if not armed:
                    return False
                self._handover_token = token
        return True

    async def _release_lock(self):
        """Step 7, via the SupervisorLock on the fleet."""
        lock = getattr(self.fleet, "supervisor_lock", None)
        if lock is None:
            LOG.warning(
                "handover: no supervisor lock on the fleet; the successor will start "
                "supervising only once that work item lands"
            )
            return
        try:
            if not getattr(lock, "held", True):
                LOG.info("handover: supervisor lock was not held here; nothing to release")
                return
            # Stop accepting new router-state writes and supervisor actions
            # before dropping flock.
            lock.retired = True
            timeout = min(
                float(getattr(self.fleet.args, "handover_drain_deadline", 10.0) or 10.0),
                10.0,
            )
            sup_task = self.supervisor_task
            supervisor_stopped = True
            if sup_task is not None and not sup_task.done():
                sup_task.cancel()
                deadline = time.monotonic() + timeout
                while not sup_task.done():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        LOG.warning(
                            "handover: supervisor task did not stop within %.1fs; "
                            "holding supervisor lock until process exit",
                            timeout,
                        )
                        break
                    try:
                        await asyncio.wait_for(asyncio.shield(sup_task), remaining)
                    except asyncio.TimeoutError:
                        LOG.warning(
                            "handover: supervisor task did not stop within %.1fs; "
                            "holding supervisor lock until process exit",
                            timeout,
                        )
                        break
                    except asyncio.CancelledError:
                        if sup_task.done():
                            break
                    except Exception:
                        break
                supervisor_stopped = sup_task.done()
            disc_task = self.discovery_task
            discovery_stopped = True
            if disc_task is not None and not disc_task.done():
                disc_task.cancel()
                deadline = time.monotonic() + timeout
                while not disc_task.done():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        LOG.warning(
                            "handover: discovery task did not stop within %.1fs; "
                            "holding supervisor lock until process exit",
                            timeout,
                        )
                        break
                    try:
                        await asyncio.wait_for(asyncio.shield(disc_task), remaining)
                    except asyncio.TimeoutError:
                        LOG.warning(
                            "handover: discovery task did not stop within %.1fs; "
                            "holding supervisor lock until process exit",
                            timeout,
                        )
                        break
                    except asyncio.CancelledError:
                        if disc_task.done():
                            break
                    except Exception:
                        break
                discovery_stopped = disc_task.done()
            wait_pending = getattr(self.fleet.router, "wait_pending_saves", None)
            if callable(wait_pending):
                deadline = time.monotonic() + timeout
                drained = False
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        drained = await wait_pending(timeout=remaining)
                        break
                    except TypeError:
                        await wait_pending()
                        drained = True
                        break
                    except asyncio.CancelledError:
                        # Do not skip the pending-save wait on cancellation.
                        continue
                if not drained:
                    LOG.warning(
                        "handover: pending router state write did not finish within %.1fs; "
                        "fencing commits before releasing supervisor lock",
                        timeout,
                    )
            fence = getattr(self.fleet.router, "fence_commits", None)
            fenced = True
            if callable(fence):
                # Bound BOTH thread-pool queueing and lock acquisition so a
                # stalled os.replace() or saturated executor cannot hang step 7.
                fence_deadline = time.monotonic() + timeout
                fenced = False
                while True:
                    remaining = fence_deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        try:
                            fenced = await asyncio.wait_for(
                                asyncio.to_thread(fence, remaining), timeout=remaining
                            )
                        except TypeError:
                            await asyncio.wait_for(asyncio.to_thread(fence), timeout=remaining)
                            fenced = True
                        break
                    except asyncio.TimeoutError:
                        fenced = False
                        break
                    except asyncio.CancelledError:
                        continue
            from .supervisor import (
                clear_handover_pending,
                fence_relay_commits,
                wait_pending_relay_saves,
                write_handover_pending,
            )

            relay_deadline = time.monotonic() + timeout
            while True:
                remaining = relay_deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    await wait_pending_relay_saves(self.fleet, timeout=remaining)
                    break
                except asyncio.CancelledError:
                    continue
            commit_token = self._handover_token
            dirty_relay = self._relay_state_is_dirty()
            if commit_token is None and dirty_relay:
                token = "%d:%d:%s" % (os.getpid(), time.time_ns(), uuid.uuid4().hex)
                arm_deadline = time.monotonic() + timeout
                while True:
                    remaining = arm_deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    cancel_event = threading.Event()
                    try:
                        armed = await asyncio.wait_for(
                            asyncio.to_thread(
                                write_handover_pending, self.fleet.args, token, cancel_event
                            ),
                            timeout=remaining,
                        )
                        if armed:
                            commit_token = token
                            self._handover_token = token
                        break
                    except (OSError, asyncio.TimeoutError):
                        cancel_event.set()
                        break
                    except asyncio.CancelledError:
                        cancel_event.set()
                        continue
            need_final_flush = bool(commit_token) or dirty_relay
            relay_flushed = True
            if need_final_flush:
                if not supervisor_stopped or not discovery_stopped:
                    relay_flushed = False
                else:
                    flush_deadline = time.monotonic() + timeout
                    relay_flushed = False
                    while True:
                        remaining = flush_deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        try:
                            relay_flushed = await self._flush_relay_jobs(
                                allow_retired=True,
                                only_if_dirty=not bool(commit_token),
                                handover_commit=commit_token,
                                timeout=remaining,
                            )
                            break
                        except asyncio.CancelledError:
                            continue
                        except Exception:
                            LOG.warning(
                                "handover: final dirty relay flush failed before lock release",
                                exc_info=True,
                            )
                            relay_flushed = False
                            break
                    if not relay_flushed:
                        LOG.warning(
                            "handover: final relay state flush did not complete within %.1fs; "
                            "leaving handover pending marker armed and holding supervisor lock "
                            "until process exit",
                            timeout,
                        )
            relay_fenced = False
            relay_fence_deadline = time.monotonic() + timeout
            while True:
                remaining = relay_fence_deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    relay_fenced = await asyncio.wait_for(
                        asyncio.to_thread(fence_relay_commits, self.fleet, remaining),
                        timeout=remaining,
                    )
                    break
                except asyncio.TimeoutError:
                    relay_fenced = False
                    break
                except asyncio.CancelledError:
                    continue
            if not supervisor_stopped or not discovery_stopped:
                # A lifecycle subprocess or discovery sweep may still be running.
                # Keep flock held and handover pending marker armed until os._exit(0)
                # ends this process so the successor cannot take over an unfinalized ledger.
                return
            if not fenced or not relay_fenced or not relay_flushed:
                # A worker thread may still be inside os.replace() or final dirty
                # relay state failed to persist. Keep flock held and handover
                # pending marker armed until os._exit(0) terminates this process.
                LOG.warning(
                    "handover: state commit/flush did not complete within %.1fs "
                    "(router=%s, relay_flushed=%s, relay_fenced=%s); holding supervisor lock "
                    "until process exit",
                    timeout,
                    fenced,
                    relay_flushed,
                    relay_fenced,
                )
                return
            if commit_token:
                self._handover_token = None
                clear_deadline = time.monotonic() + timeout
                clear_task = asyncio.create_task(
                    asyncio.to_thread(
                        clear_handover_pending,
                        self.fleet.args,
                        commit_token,
                    )
                )
                marker_clear_done = False
                while True:
                    remaining = clear_deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        await asyncio.wait_for(asyncio.shield(clear_task), timeout=remaining)
                        marker_clear_done = True
                        break
                    except asyncio.TimeoutError:
                        break
                    except asyncio.CancelledError:
                        continue
                if not marker_clear_done and not clear_task.done():
                    # Background unlink thread may still be blocked inside os.unlink().
                    # Keep flock held until os._exit(0) terminates this process so a
                    # delayed unlink cannot delete the successor's next handover marker.
                    LOG.warning(
                        "handover: clearing handover pending marker did not finish within %.1fs; "
                        "holding supervisor lock until process exit",
                        timeout,
                    )
                    return
            lock.release()
        except OSError:
            # Nothing to do about it from here, and the listener is already
            # closed. flock is released by the kernel when this process exits,
            # so the successor gets it either way -- a few seconds later.
            LOG.exception("handover: releasing the supervisor lock failed")
            return
        LOG.info("handover: supervisor lock released; %d may take over", self.successor_pid)

    async def _drain(self):
        """Step 8, via the drain routine on the request path."""
        routine = globals().get("drain")
        if routine is None:
            # No local substitute is offered on purpose. wait_closed() looks
            # like one and is not: it is keyed on the transport, so it returns
            # the moment a client's socket dies and says "idle" with the
            # handler still running -- which for this gateway is the normal
            # case, not an edge one. Abandoning the requests loudly beats
            # abandoning them while reporting a clean drain.
            LOG.error(
                "handover: drain() is missing; step 8 cannot run and %d request(s) are "
                "being abandoned",
                self.inflight(),
            )
            return
        await routine(self.server, self.fleet.args.handover_drain_deadline)

    def _set(self, phase, detail):
        self.phase = phase
        self.detail = detail


async def drain(server, deadline):
    """Stop accepting, let the requests already in flight finish, count the losses.

    Returns the number of requests abandoned -- zero unless the deadline ran
    out. The figure comes from `INFLIGHT` rather than from the server, because
    once the deadline has expired the server will no longer say how many
    handlers it is still holding.

    Waiting on BOTH the server and `INFLIGHT` is not belt and braces; neither
    one is sufficient, and the reason was measured on the 3.12.3 interpreter
    this runs against rather than taken from the docs.

    `close()` behaves as advertised: it returns immediately and the listening
    socket starts refusing at once (ECONNREFUSED, not a hang), while
    `wait_closed()` blocks for every connection still attached -- all of them,
    not just the first to finish.

    But "attached" is the catch. `wait_closed()` is keyed on the server's
    active *transport* count, which drops the moment the client's socket dies,
    not when the handler finishes. That distinction is invisible in a normal
    HTTP server, where the handler finishes by answering the client. It is not
    invisible in a proxy: when an agent CLI is killed mid-stream, this gateway
    is still holding the backend connection, still reading from it, and still
    has a request to finish or abandon -- and `wait_closed()` has already
    returned. Measured: with six streams whose clients had been RST, it
    returned in 0.02s with all six handlers still running. Draining on that
    alone would call the process idle and exit while it was demonstrably not.

    So `INFLIGHT.wait_idle()` covers the work, and `wait_closed()` covers the
    two edges the counter cannot see: a connection accepted whose handler task
    has not started yet, and the transport teardown after the handler returns.

    The deadline is not paranoia either. A connection that was accepted but
    whose client then went quiet holds the drain open exactly as firmly as one
    still streaming tokens -- `_handle` blocks in `read_head` for a request
    that never arrives. Unbounded, one such client keeps the outgoing gateway
    alive forever and the handover never completes.
    """
    at_start = INFLIGHT.count
    server.close()
    LOG.info("listener closed; draining %d in-flight request(s), deadline %gs", at_start, deadline)
    started = time.time()

    async def finished():
        await server.wait_closed()
        await INFLIGHT.wait_idle()

    try:
        await asyncio.wait_for(finished(), deadline)
    except TimeoutError:
        abandoned = INFLIGHT.count
        # WARNING, not INFO: this is the one outcome where a client genuinely
        # lost a response, which is the thing the handover exists to prevent.
        # It has to be greppable afterwards, with the count, or "did anyone
        # actually get hurt" is unanswerable.
        LOG.warning(
            "drain deadline of %gs expired with %d request(s) still in flight; "
            "abandoning them and exiting",
            deadline,
            abandoned,
        )
        return abandoned
    LOG.info("drained %d request(s) in %.1fs", at_start, time.time() - started)
    return 0
