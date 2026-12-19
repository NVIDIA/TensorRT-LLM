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
"""Slurm/fleetctl/serve.sh supervision, preemption recovery, and per-instance relay."""

import asyncio
import fcntl
import json
import math
import os
import re
import signal
import threading
import time
import uuid
import weakref

from .fleet import (
    SUPERVISOR_LOCK_POLL,
    Backend,
    PoolView,
    _parse_attempt,
    clear_quitting_state,
    instance_label,
    is_same_live_run,
    is_same_quitting_run,
    pool_tag,
    reset_backend_health,
    unpack_quitting_meta,
)
from .protocol import DEFAULT_POOL, LOG, PENDING_VISIBILITY_GRACE, fmt_time, in_thread
from .router import registration_path


def _fleet_pool_dir(fleet, pool_name):
    """Resolve the fleet directory for `pool_name`, or None if unavailable."""
    pool_dir_fn = getattr(fleet, "pool_dir", None)
    if callable(pool_dir_fn):
        try:
            return pool_dir_fn(pool_name)
        except KeyError:
            return None
    if hasattr(fleet, "args"):
        return getattr(fleet.args, "fleet_dir", None)
    return None


def _registration_exists(fleet, job_id, now=None):
    """Return True if a fresh, discoverable registration exists on disk (or cannot be proven absent)."""
    pool_name = getattr(fleet, "name", None) or getattr(fleet, "pool", None) or DEFAULT_POOL
    pdir = _fleet_pool_dir(fleet, pool_name)
    if not pdir:
        return False
    reg = registration_path(pdir, job_id)
    if not reg:
        return False
    try:
        st = os.stat(reg)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    stale_after = getattr(getattr(fleet, "args", None), "stale_after", None)
    if stale_after is None:
        stale_after = 30.0
    try:
        with open(reg) as handle:
            record = json.load(handle)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    except ValueError:
        # Mid-write or truncated JSON: defer only while the file mtime is fresh.
        return time.time() - st.st_mtime <= stale_after
    if not isinstance(record, dict):
        return False
    try:
        parsed = Backend(record, pool_name)
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return False
    if parsed.job_id != str(job_id):
        return False
    check_now = time.time() if now is None else now
    if check_now - parsed.heartbeat > stale_after:
        return False
    owner = getattr(fleet, "fleet", fleet)
    accept_fn = getattr(owner, "would_accept_registration", None)
    if callable(accept_fn) and not accept_fn(pool_name, job_id, record):
        return False
    return True


def _probe_disk_identity(fleet, pool_name, job_id):
    """Probe disk registration identity for `job_id` even when absent from `fleet.backends`."""
    pdir = _fleet_pool_dir(fleet, pool_name)
    if not pdir:
        return "missing", ("", 0.0, "")
    reg = registration_path(pdir, job_id)
    if not reg:
        return "missing", ("", 0.0, "")
    try:
        with open(reg) as handle:
            record = json.load(handle)
    except FileNotFoundError:
        return "missing", ("", 0.0, "")
    except (OSError, ValueError):
        return "unreadable", ("", 0.0, "")
    if not isinstance(record, dict):
        return "unreadable", ("", 0.0, "")
    if record.get("manual"):
        return "manual", ("", 0.0, "")
    run_dir = record.get("run_dir") or ""
    if not isinstance(run_dir, str):
        return "unreadable", ("", 0.0, "")
    raw_id = record.get("run_id")
    run_id = raw_id.strip() if isinstance(raw_id, str) else ""
    raw_end = record.get("end_time")
    try:
        parsed_end = float(raw_end) if raw_end is not None else 0.0
    except (TypeError, ValueError, OverflowError):
        parsed_end = 0.0
    end_time = parsed_end if math.isfinite(parsed_end) else 0.0
    return "disk", (run_dir, end_time, run_id)


def _probe_trusted_run_record(fleet, backend):
    """Resolve `(source, (run_dir, end_time, run_id), state, attempt)` from one trusted read.

    `source` distinguishes:
      - `"disk"`: registration file on disk was read and validated;
      - `"cached"`: no fleet directory is configured, so cached backend fields were used;
      - `"missing"`: fleet directory is configured, but the registration file is absent;
      - `"unreadable"`: registration file could not be read/parsed or was malformed;
      - `"manual"`: manual backend (or disk record marked manual).
    """
    if backend is None or getattr(backend, "manual", False):
        return "manual", ("", 0.0, ""), None, None
    run_dir = backend.run_dir or ""
    raw_backend_run_id = getattr(backend, "run_id", "")
    run_id = raw_backend_run_id.strip() if isinstance(raw_backend_run_id, str) else ""
    raw_backend_end = getattr(backend, "end_time", 0.0)
    try:
        end_time = float(raw_backend_end) if raw_backend_end is not None else 0.0
    except (TypeError, ValueError):
        end_time = 0.0
    if not math.isfinite(end_time):
        end_time = 0.0
    cached_state = getattr(backend, "state", None)
    cached_attempt = _parse_attempt(getattr(backend, "attempt", None))
    pdir = _fleet_pool_dir(fleet, backend.pool)
    if pdir:
        reg = registration_path(pdir, backend.job_id)
        if reg:
            try:
                with open(reg) as handle:
                    record = json.load(handle)
            except FileNotFoundError:
                if getattr(backend, "from_disk", False):
                    return "missing", ("", 0.0, ""), None, None
                if not isinstance(run_dir, str):
                    return "unreadable", ("", 0.0, ""), None, None
                return "cached", (run_dir, end_time, run_id), cached_state, cached_attempt
            except (OSError, ValueError):
                return "unreadable", ("", 0.0, ""), None, None
            if not isinstance(record, dict):
                return "unreadable", ("", 0.0, ""), None, None
            if record.get("manual"):
                return "manual", ("", 0.0, ""), None, None
            run_dir = record.get("run_dir") or ""
            raw_id = record.get("run_id")
            run_id = raw_id.strip() if isinstance(raw_id, str) else ""
            raw_end = record.get("end_time")
            try:
                parsed_end = float(raw_end) if raw_end is not None else 0.0
            except (TypeError, ValueError, OverflowError):
                parsed_end = 0.0
            end_time = parsed_end if math.isfinite(parsed_end) else 0.0
            if not isinstance(run_dir, str):
                return "unreadable", ("", 0.0, ""), None, None
            raw_state = record.get("state")
            disk_state = raw_state if isinstance(raw_state, str) else None
            if "attempt" in record:
                disk_attempt = _parse_attempt(record.get("attempt"))
                if disk_attempt is None:
                    return "unreadable", ("", 0.0, ""), None, None
            else:
                disk_attempt = None
            return "disk", (run_dir, end_time, run_id), disk_state, disk_attempt
    if not isinstance(run_dir, str):
        return "unreadable", ("", 0.0, ""), None, None
    return "cached", (run_dir, end_time, run_id), cached_state, cached_attempt


def _probe_trusted_run_identity(fleet, backend):
    """Resolve `(source, (run_dir, end_time, run_id))` from one trusted fleet metadata read."""
    source, ident, _state, _attempt = _probe_trusted_run_record(fleet, backend)
    return source, ident


def _trusted_run_identity(fleet, backend):
    """Resolve `(run_dir, end_time, run_id)` from one trusted fleet metadata read, never HTTP."""
    source, ident = _probe_trusted_run_identity(fleet, backend)
    if source in ("disk", "cached"):
        return ident
    return "", 0.0, ""


def trusted_run_dir(fleet, backend):
    """Resolve `run_dir` from trusted fleet metadata, never from HTTP registrations."""
    return _trusted_run_identity(fleet, backend)[0]


_DEFAULT_TRUSTED_RUN_DIR = trusted_run_dir


def trusted_run_identity_status(fleet, backend):
    """Resolve `(source, (run_dir, end_time, run_id))`, honoring patched `trusted_run_dir`."""
    if trusted_run_dir is not _DEFAULT_TRUSTED_RUN_DIR:
        run_dir = trusted_run_dir(fleet, backend)
        if not run_dir:
            return "unreadable", ("", 0.0, "")
        source, (_, end_time, run_id) = _probe_trusted_run_identity(fleet, backend)
        if source == "manual":
            return "manual", ("", 0.0, "")
        if source == "disk":
            return "disk", (run_dir, end_time, run_id)
        raw_end = getattr(backend, "end_time", 0.0) if backend is not None else 0.0
        try:
            fallback_end = float(raw_end) if raw_end is not None else 0.0
        except (TypeError, ValueError):
            fallback_end = 0.0
        if not math.isfinite(fallback_end):
            fallback_end = 0.0
        raw_id = getattr(backend, "run_id", "") if backend is not None else ""
        fallback_id = raw_id.strip() if isinstance(raw_id, str) else ""
        return "cached", (run_dir, fallback_end, fallback_id)
    return _probe_trusted_run_identity(fleet, backend)


def trusted_run_identity(fleet, backend):
    """Resolve `(run_dir, end_time, run_id)` from trusted fleet metadata, honoring patched `trusted_run_dir`."""
    source, ident = trusted_run_identity_status(fleet, backend)
    if source in ("disk", "cached"):
        return ident
    return "", 0.0, ""


async def _read_trusted_run_identity_async(fleet, backend):
    """Offload shared-filesystem registration identity verification onto a worker thread."""
    return await in_thread(trusted_run_identity_status, fleet, backend)


def _invalidate_replaced_backend(
    state, job_id, backend, live_dir, live_end, live_run_id, *, owner=None
):
    """Reset health on a replaced backend and block probing until discovery refreshes stale fields."""
    if backend is None:
        return
    cached_meta = (
        backend.run_dir or "",
        float(backend.end_time or 0.0),
        getattr(backend, "run_id", "") or "",
    )
    stale = bool(
        (live_dir or live_run_id or live_end)
        and not is_same_live_run(
            cached_meta, run_dir=live_dir, end_time=live_end, run_id=live_run_id
        )
    )
    expected = (live_dir or "", float(live_end or 0.0), live_run_id or "") if stale else None
    target = owner if owner is not None else state
    root = getattr(target, "fleet", target)
    if stale:
        retired_fn = getattr(root, "is_retired_identity", None)
        if callable(retired_fn) and retired_fn(
            backend.pool,
            job_id,
            run_dir=live_dir,
            end_time=live_end,
            run_id=live_run_id,
            backend=backend,
        ):
            # Never let a late/reappearing record for an already-retired run
            # invalidate the current live backend.
            return
    seq_fn = getattr(target, "next_snapshot_seq", None)
    min_seq = seq_fn() if stale and callable(seq_fn) else None
    reset_backend_health(
        backend,
        awaiting_rediscovery=stale,
        expected_identity=expected,
        min_rediscovery_seq=min_seq,
    )
    if stale:
        sync_fn = getattr(root, "_sync_retired_identities", None)
        if callable(sync_fn):
            sync_fn(backend.pool, job_id, (cached_meta,))
    if stale and hasattr(target, "revived"):
        target.revived.pop(job_id, None)
    if stale and hasattr(target, "revived_meta"):
        target.revived_meta.pop(job_id, None)
    if getattr(state, "active", None) == job_id:
        state.active = None


def _has_verifiable_quitting_identity(saved_meta, live_end_time, live_run_id):
    """Return True when an inherited quitting record carries enough identity to auto-quit safely."""
    saved_dir, saved_end, saved_id = unpack_quitting_meta(saved_meta)
    if not saved_dir:
        return False
    if saved_id:
        return True
    if live_run_id:
        return False
    return saved_end > 0 and live_end_time > 0 and live_end_time <= saved_end


def _supervisor_lock_retired(fleet):
    root = getattr(fleet, "fleet", fleet)
    lock = getattr(root, "supervisor_lock", None) or getattr(fleet, "supervisor_lock", None)
    return lock is not None and bool(getattr(lock, "retired", False))


_TERMINATE_GRACE = 2.0
_KILL_GRACE = 1.0


def _process_group_alive(pgid):
    """True if at least one process in `pgid` still exists."""
    if pgid is None or not hasattr(os, "killpg"):
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True


def _signal_process_tree(proc, sig, pgid=None):
    """Signal the child's entire process group when isolated, falling back to the direct PID."""
    target_pgid = pgid
    if target_pgid is None:
        pid = getattr(proc, "pid", None)
        if pid is not None and hasattr(os, "killpg"):
            try:
                if os.getpgid(pid) == pid:
                    target_pgid = pid
            except (ProcessLookupError, PermissionError, OSError):
                target_pgid = None
    if target_pgid is not None and hasattr(os, "killpg"):
        try:
            os.killpg(target_pgid, sig)
            return
        except ProcessLookupError:
            return
        except (PermissionError, OSError):
            pass
    if proc.returncode is None:
        try:
            if sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.terminate()
        except ProcessLookupError:
            pass


async def _wait_tree_exit(proc, pgid, timeout):
    """Wait up to `timeout` seconds for both `proc` and its isolated process group to exit."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    if proc.returncode is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            await asyncio.wait_for(proc.wait(), timeout=remaining)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            return False
    while pgid is not None and _process_group_alive(pgid):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            await asyncio.sleep(min(0.02, remaining))
        except asyncio.CancelledError:
            return False
    return proc.returncode is not None and (pgid is None or not _process_group_alive(pgid))


async def _communicate_or_terminate(proc, isolated_pgid=None):
    try:
        out, _ = await proc.communicate()
    except asyncio.CancelledError:
        needs_cleanup = proc.returncode is None or _process_group_alive(isolated_pgid)
        if needs_cleanup:
            _signal_process_tree(proc, signal.SIGTERM, pgid=isolated_pgid)
            exited = await _wait_tree_exit(proc, isolated_pgid, _TERMINATE_GRACE)
            if not exited and (proc.returncode is None or _process_group_alive(isolated_pgid)):
                _signal_process_tree(proc, signal.SIGKILL, pgid=isolated_pgid)
                await _wait_tree_exit(proc, isolated_pgid, _KILL_GRACE)
        raise
    return proc.returncode, out.decode(errors="replace").strip()


async def run_serve_sh(fleet, *serve_args):
    if _supervisor_lock_retired(fleet):
        LOG.info(
            "skipping %s %s: supervisor lock retired", fleet.args.serve_sh, " ".join(serve_args)
        )
        return 1, "supervisor lock retired"
    try:
        proc = await asyncio.create_subprocess_exec(
            fleet.args.serve_sh,
            *serve_args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
    except OSError as exc:
        # --no-relay skips the start-up check that this path exists, so a
        # missing or unexecutable serve.sh first shows up here. Returning like
        # any other failure keeps it local: raising would abandon the rest of
        # the sweep, and every backend after this one would go unexamined
        # while having already spent its retry budget.
        LOG.error("cannot run %s: %s", fleet.args.serve_sh, exc)
        return None, ""
    return await _communicate_or_terminate(proc, isolated_pgid=proc.pid)


async def run_fleetctl(fleet, *fleetctl_args):
    """Invoke fleetctl, the only thing that knows the configured fleet."""
    if _supervisor_lock_retired(fleet):
        LOG.info(
            "skipping %s %s: supervisor lock retired", fleet.args.fleetctl, " ".join(fleetctl_args)
        )
        return 1, "supervisor lock retired"
    try:
        proc = await asyncio.create_subprocess_exec(
            fleet.args.fleetctl,
            "--config",
            fleet.args.fleet_config,
            *fleetctl_args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
    except OSError as exc:
        LOG.error("cannot run %s: %s", fleet.args.fleetctl, exc)
        return None, ""
    return await _communicate_or_terminate(proc, isolated_pgid=proc.pid)


SLURM_WRAPPER = ""


async def run_slurm_command(*command):
    """Ask the scheduler something, wherever the scheduler happens to be.

    `SLURM_WRAPPER` is empty when the gateway runs on the cluster, which is the
    case this started as. Off-cluster there is no squeue to exec, and the
    failure is silent in the worst way: the query returns "cannot tell", and
    every caller correctly declines to act on an answer it did not get.
    """
    if SLURM_WRAPPER:
        command = (SLURM_WRAPPER,) + command
    try:
        proc = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
    except OSError as exc:
        LOG.error("cannot run %s: %s", command[0], exc)
        return None, ""
    return await _communicate_or_terminate(proc, isolated_pgid=proc.pid)


async def slurm_job_status(job_id):
    """Return (state, reason), ("GONE", ""), or None on query failure."""
    code, out = await run_slurm_command("squeue", "-h", "-j", job_id, "-o", "%T|%r")
    if code is not None and code != 0 and "invalid job id" in out.lower():
        return "GONE", ""
    if code is None or code != 0:
        LOG.warning("cannot query successor %s: %s", job_id, out)
        return None
    if not out:
        return "GONE", ""
    state, _, reason = out.splitlines()[0].partition("|")
    return state.strip().upper(), reason.strip()


# job id -> the PreemptTime last reported for it, so each notice is logged once.
_PREEMPTION_NOTED = {}

# The same, for the relay declining to replace a job Slurm requeues.
_REQUEUE_NOTED = {}

# job id -> the end time its registration advertised when the relay declined it for a requeue.
_REQUEUE_EXPECTED = {}

_SLURM_UNSET = ("None", "Unknown", "N/A", "(null)")


async def slurm_preemption(job_id):
    """(when Slurm signalled the job's current run for preemption, Requeue=1), or None.

    A preempted job is not killed at once. Slurm sends SIGTERM, which ends the
    serving attempt, and takes the allocation back when the grace period runs
    out, so the allocation looks retained and idle in between. PreemptTime is
    when the signal went out; a notice earlier than the run's StartTime belongs
    to a run before a requeue, not to this one. Requeue decides what the end of
    the grace period does: with PreemptMode=REQUEUE, as on these clusters, a
    job that allows it goes back to the queue under the same id, and one that
    does not is cancelled. None also when the scheduler cannot be asked, which
    leaves the caller to act as it would without the question.
    """
    code, out = await run_slurm_command("scontrol", "show", "job", str(job_id))
    if code != 0:
        return None
    fields = dict(re.findall(r"\b(PreemptTime|StartTime|Requeue)=(\S+)", out))
    notice = fields.get("PreemptTime")
    if not notice or notice in _SLURM_UNSET:
        return None
    start = fields.get("StartTime")
    if start and start not in _SLURM_UNSET and notice < start:
        return None
    return notice, fields.get("Requeue") == "1"


async def slurm_preemption_notice(job_id):
    """When Slurm signalled the job's current run for preemption, or None."""
    found = await slurm_preemption(job_id)
    return found[0] if found is not None else None


async def find_untracked_job(fleet):
    """Newest queued job for this deployment that the fleet has no handle on."""
    name = os.path.basename(os.path.normpath(fleet.args.fleet_dir))
    code, out = await run_slurm_command(
        "squeue", "--me", "--noheader", "--name", name, "--format", "%i", "--sort", "-V"
    )
    if code != 0:
        LOG.error("cannot reconcile %s by job name (rc=%s): %s", name, code, out)
        return None
    known = set(fleet.backends) | ({fleet.pending[0]} if fleet.pending else set())
    return next((job_id for job_id in out.split() if job_id not in known), None)


async def submit_successor(fleet, now, label):
    fleet.last_submit = now
    code, out = await run_serve_sh(fleet, "submit", "--yaml", fleet.args.yaml, "--label", label)
    match = re.search(r"Submitted batch job (\d+)", out)
    if code == 0 and match:
        fleet.pending = (match.group(1), now)
        LOG.info("successor submitted: job %s", match.group(1))
        return True
    LOG.error("submit failed (rc=%d): %s", code, out)
    job_id = await find_untracked_job(fleet)
    if job_id is None:
        return False
    fleet.pending = (job_id, now)
    LOG.warning("adopted %s: submit reported failure but the job exists", job_id)
    return True


async def release_job(fleet, job_id, run_dir):
    """Stop one serving job. `quit` needs a live control dir; else scancel."""
    if _supervisor_lock_retired(fleet):
        return False
    if run_dir:
        code, out = await run_serve_sh(fleet, "quit", run_dir)
        if _supervisor_lock_retired(fleet):
            return False
        if code == 0:
            LOG.info("released %s via quit (%s)", job_id, run_dir)
            return True
        LOG.warning("quit %s failed (rc=%s): %s; falling back to scancel", job_id, code, out)
    code, out = await run_slurm_command("scancel", job_id)
    if code == 0:
        LOG.info("released %s via scancel", job_id)
        return True
    LOG.error("scancel %s failed (rc=%s): %s", job_id, code, out)
    return False


async def start_server(fleet):
    """POST /_gateway/start_server: get a serving job going if there is none."""
    fleet.stopped = False
    if fleet.backends or fleet.pending:
        # Name the job being adopted: the one still loading if there is one,
        # else the one taking traffic, else whatever registered.
        if fleet.pending:
            job_id = fleet.pending[0]
        else:
            job_id = fleet.active or sorted(fleet.backends)[0]
        LOG.info("start_server: a serving job is already present (%s)", job_id)
        return 200, {"action": "adopted", "job_id": job_id, "active": fleet.active}
    if await submit_successor(fleet, time.time(), "start"):
        return 200, {
            "action": "submitted",
            "job_id": fleet.pending[0],
            "active": None,
            "message": "queued; poll /_gateway/health until status is ok",
        }
    return 503, {
        "action": "submit_failed",
        "job_id": None,
        "active": None,
        "message": "sbatch refused the job; the gateway log has its output",
    }


async def stop_server(fleet):
    """POST /_gateway/stop_server: release every serving job, keep the gateway."""
    targets = []
    if fleet.pending and fleet.pending[0] not in fleet.backends:
        # Submitted but never registered, so scancel is the only handle on it.
        targets.append((fleet.pending[0], ""))
    targets.extend(
        (job_id, trusted_run_dir(fleet, b))
        for job_id, b in sorted(fleet.backends.items())
        if not getattr(b, "manual", False)
    )
    fleet.pending = None
    # The supervisor resubmits whenever a fleet that once had a backend goes
    # empty, which is exactly what is about to happen. Recorded in its own flag
    # rather than by clearing ever_active: the job being released stays
    # discoverable until its heartbeat goes stale, so it can win one more
    # election on the way down -- and elect() sets ever_active back to True.
    fleet.stopped = True

    inflight = sum(fleet.inflight.get(job_id, 0) for job_id, _ in targets)
    had_quitting = bool(fleet.quitting)
    fleet.draining.clear()
    fleet.quitting.clear()
    fleet.quitting_at.clear()
    fleet.quitting_meta.clear()
    fleet._synced_quitting.clear()
    fleet.reclaim_retry.clear()
    fleet.superseded.clear()
    # Stop routing before the servers go down: a clean 503 beats a truncated
    # response mid-stream.
    fleet.active = None
    if had_quitting:
        await save_relay_jobs(fleet)

    outcomes = await asyncio.gather(
        *[release_job(fleet, job_id, run_dir) for job_id, run_dir in targets],
        return_exceptions=True,
    )
    released, failed = [], []
    for (job_id, _), outcome in zip(targets, outcomes):
        if isinstance(outcome, BaseException):
            LOG.error("releasing %s raised: %r", job_id, outcome)
        (released if outcome is True else failed).append(job_id)

    LOG.info(
        "stop_server: released %s (interrupted %d request(s))%s",
        ", ".join(released) or "nothing",
        inflight,
        "; FAILED on %s" % ", ".join(failed) if failed else "",
    )
    message = (
        "could not stop %s; check it with squeue and scancel it by hand" % ", ".join(failed)
        if failed
        else "POST /_gateway/start_server to bring a serving job back"
    )
    return (502 if failed else 200), {
        "action": "stopped",
        "released": released,
        "failed": failed,
        "interrupted_requests": inflight,
        "message": message,
    }


def _state_failed(state):
    return isinstance(state, str) and (
        " exited with status " in state or state.startswith("stopped;")
    )


def attempt_failed(backend):
    """True when a deployment has declared its own server dead.

    serve.sh writes this state itself and keeps the allocation, waiting for a
    `restart` control file that nothing writes on its own. Read from the state
    rather than inferred from probes: a failed probe can be a network blip,
    while this string is the deployment saying so.
    """
    return _state_failed(backend.state)


def _read_trusted_identity_and_state(fleet, backend):
    """Read identity, live state, and attempt atomically from one registration file open."""
    if trusted_run_dir is not _DEFAULT_TRUSTED_RUN_DIR:
        run_dir = trusted_run_dir(fleet, backend)
        if not run_dir:
            return "unreadable", ("", 0.0, ""), None, None
        source, (_, end_time, run_id), disk_state, disk_attempt = _probe_trusted_run_record(
            fleet, backend
        )
        if source == "manual":
            return "manual", ("", 0.0, ""), None, None
        if source in ("disk", "cached"):
            return source, (run_dir, end_time, run_id), disk_state, disk_attempt
        raw_end = getattr(backend, "end_time", 0.0) if backend is not None else 0.0
        try:
            end_time = float(raw_end) if raw_end is not None else 0.0
        except (TypeError, ValueError):
            end_time = 0.0
        if not math.isfinite(end_time):
            end_time = 0.0
        raw_id = getattr(backend, "run_id", "") if backend is not None else ""
        run_id = raw_id.strip() if isinstance(raw_id, str) else ""
        return (
            "cached",
            (run_dir, end_time, run_id),
            getattr(backend, "state", None),
            _parse_attempt(getattr(backend, "attempt", None)),
        )
    return _probe_trusted_run_record(fleet, backend)


async def _read_trusted_identity_and_state_async(fleet, backend):
    """Offload `_read_trusted_identity_and_state` onto a worker thread."""
    return await in_thread(_read_trusted_identity_and_state, fleet, backend)


def _conditional_restart_args(run_dir, expected_state, run_id="", attempt=None):
    """Build serve.sh arguments for an automatic restart fenced to one failed attempt."""
    args = [
        "restart",
        run_dir,
        "--if-state",
        expected_state,
        "--run-id",
        run_id or "--no-run-id",
    ]
    if attempt is not None:
        args.extend(["--attempt", str(attempt)])
    return tuple(args)


def _pending_backend_active(fleet, job_id):
    """Return True when `job_id` is discovered and not pinned in awaiting_rediscovery."""
    cur = fleet.backends.get(job_id)
    return cur is not None and not getattr(cur, "awaiting_rediscovery", False)


def _drop_awaiting_backend(fleet, job_id):
    """Drop an awaiting_rediscovery placeholder once Slurm confirms the job is gone/cancelled."""
    owner = getattr(fleet, "fleet", fleet)
    cur = owner.backends.get(job_id)
    if cur is not None and getattr(cur, "awaiting_rediscovery", False):
        remember_fn = getattr(owner, "_remember_backend_retired", None)
        if callable(remember_fn):
            remember_fn(cur)
        owner.backends.pop(job_id, None)


def _acquire_cancel_fence(
    run_dir,
    expected_run_id,
    expected_attempt,
    expected_state,
    reg_path=None,
    expected_identity=None,
    cancel_event=None,
):
    """Exclusively lock registration + control locks and verify the run is still on the failed attempt.

    Fail-closed: returns `(ctrl_lock_fd, reg_lock_fd, control_dir)` with
    `LOCK_EX` held ONLY when:
    1. If `reg_path` is provided, `<reg_path>.lock` is exclusively acquired and
       the registration JSON on disk still matches `expected_identity`,
       `expected_state`, and `expected_attempt` (closing cross-`run_dir` races);
    2. `run_dir/control/.quit.lock` is exclusively acquired, no `server_pid`
       is active, and `run_id`, `attempt`, and `state` still match.
    Returns `None` whenever verification fails, either lock is busy, or
    `cancel_event` is set.
    """
    if cancel_event is not None and cancel_event.is_set():
        return None
    if not run_dir or not os.path.isdir(run_dir):
        return None
    control_dir = os.path.join(run_dir, "control")
    if not os.path.isdir(control_dir):
        return None

    reg_lock_fd = None
    ctrl_lock_fd = None
    verified = False
    try:
        if reg_path:
            try:
                reg_lock_fd = os.open(reg_path + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
                fcntl.flock(reg_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return None
        try:
            ctrl_lock_fd = os.open(
                os.path.join(control_dir, ".quit.lock"), os.O_CREAT | os.O_RDWR, 0o600
            )
            fcntl.flock(ctrl_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None

        # Re-verify the per-job registration JSON while holding both locks so
        # a replacement run in another run_dir cannot slip in before scancel.
        if reg_path:
            try:
                with open(reg_path) as handle:
                    record = json.load(handle)
            except (OSError, ValueError):
                return None
            if not isinstance(record, dict):
                return None
            rec_dir = record.get("run_dir", "")
            if not isinstance(rec_dir, str):
                return None
            raw_rid = record.get("run_id")
            rec_id = raw_rid.strip() if isinstance(raw_rid, str) else ""
            raw_end = record.get("end_time")
            try:
                rec_end = float(raw_end) if raw_end is not None else 0.0
            except (TypeError, ValueError, OverflowError):
                rec_end = 0.0
            if not math.isfinite(rec_end):
                rec_end = 0.0
            if expected_identity is not None and not is_same_live_run(
                expected_identity, run_dir=rec_dir, end_time=rec_end, run_id=rec_id
            ):
                return None
            if rec_dir != run_dir or rec_id != (expected_run_id or ""):
                return None
            rec_state = record.get("state")
            if not isinstance(rec_state, str) or rec_state != expected_state:
                return None
            if "attempt" in record:
                rec_attempt = _parse_attempt(record.get("attempt"))
                if rec_attempt is None or rec_attempt != expected_attempt:
                    return None
            elif expected_attempt is not None:
                return None

        if os.path.exists(os.path.join(control_dir, "server_pid")):
            return None
        run_id_path = os.path.join(control_dir, "run_id")
        live_run_id = ""
        if os.path.exists(run_id_path):
            try:
                with open(run_id_path) as handle:
                    live_run_id = handle.readline().strip()
            except OSError:
                return None
        if expected_run_id:
            if live_run_id != expected_run_id:
                return None
        elif live_run_id:
            return None
        attempt_path = os.path.join(control_dir, "attempt")
        if expected_attempt is not None:
            if not os.path.exists(attempt_path):
                return None
            try:
                with open(attempt_path) as handle:
                    live_attempt = _parse_attempt(handle.readline())
            except OSError:
                return None
            if live_attempt is None or live_attempt != expected_attempt:
                return None
        elif os.path.exists(attempt_path):
            # Registration lacked attempt, yet controller tracks attempts; defer
            # rather than treating missing attempt as a wildcard.
            return None
        state_path = os.path.join(control_dir, "state")
        if not os.path.exists(state_path):
            return None
        try:
            with open(state_path) as handle:
                live_state = handle.readline().rstrip("\r\n")
        except OSError:
            return None
        if live_state != expected_state or not _state_failed(live_state):
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None
        verified = True
        return ctrl_lock_fd, reg_lock_fd, control_dir
    finally:
        if not verified:
            _release_cancel_fence((ctrl_lock_fd, reg_lock_fd, control_dir))


def _write_fenced_cancel_quit(control_dir, expected_run_id):
    """Write a run-id-fenced quit marker while holding `.quit.lock` after scancel succeeds."""
    marker_value = expected_run_id if expected_run_id else "--no-run-id"
    tmp_path = os.path.join(control_dir, ".quit.cancel.%s" % uuid.uuid4().hex[:8])
    try:
        with open(tmp_path, "w") as handle:
            handle.write("%s\n" % marker_value)
        os.replace(tmp_path, os.path.join(control_dir, "quit"))
        return True
    except OSError as exc:
        LOG.error(
            "failed to write fenced quit marker under %s: %s",
            control_dir,
            exc,
        )
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return False


def _retry_fenced_cancel_quit(run_dir, expected_run_id):
    """Retry writing the fenced quit marker for an already-cancelled run under `.quit.lock`."""
    if not run_dir or not os.path.isdir(run_dir):
        return False
    control_dir = os.path.join(run_dir, "control")
    if not os.path.isdir(control_dir):
        return False
    lock_fd = None
    try:
        lock_fd = os.open(os.path.join(control_dir, ".quit.lock"), os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        if lock_fd is not None:
            try:
                os.close(lock_fd)
            except OSError:
                pass
        return False
    try:
        run_id_path = os.path.join(control_dir, "run_id")
        live_run_id = ""
        if os.path.exists(run_id_path):
            try:
                with open(run_id_path) as handle:
                    live_run_id = handle.readline().strip()
            except OSError:
                return False
        if expected_run_id:
            if live_run_id != expected_run_id:
                return True
        elif live_run_id:
            return True
        return _write_fenced_cancel_quit(control_dir, expected_run_id)
    finally:
        _release_cancel_fence((lock_fd, None, control_dir))


def _acquire_unregistered_cancel_fence(fleet, job_id, now, cancel_event=None):
    """Acquire `<reg_path>.lock` and confirm no discoverable registration exists before scancel."""
    if cancel_event is not None and cancel_event.is_set():
        return None
    existing = fleet.backends.get(job_id)
    pool_name = existing.pool if existing is not None else getattr(fleet, "name", DEFAULT_POOL)
    pdir = _fleet_pool_dir(fleet, pool_name)
    if not pdir or not os.path.isdir(pdir):
        # Fail closed when the fleet registration directory cannot be locked.
        return None
    reg_path = registration_path(pdir, job_id)
    reg_lock_fd = None
    verified = False
    try:
        try:
            reg_lock_fd = os.open(reg_path + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(reg_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None
        if _registration_exists(fleet, job_id, now):
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None
        verified = True
        return (None, reg_lock_fd, None)
    finally:
        if not verified:
            _release_cancel_fence((None, reg_lock_fd, None))


async def _acquire_fence_safely(acquire_fn, *args):
    """Run a blocking fence acquisition in a thread without leaking fds on cancellation or loop shutdown."""
    cancel_event = threading.Event()
    handoff_lock = threading.Lock()
    handoff = {"fence": None, "cancelled": False}

    def _run():
        fence = acquire_fn(*args, cancel_event)
        if fence is None:
            return None
        with handoff_lock:
            if handoff["cancelled"]:
                _release_cancel_fence(fence)
                return None
            handoff["fence"] = fence
        return fence

    try:
        fence = await in_thread(_run)
    except asyncio.CancelledError:
        cancel_event.set()
        with handoff_lock:
            handoff["cancelled"] = True
            leaked = handoff["fence"]
            handoff["fence"] = None
        if leaked is not None:
            _release_cancel_fence(leaked)
        raise
    with handoff_lock:
        handoff["fence"] = None
    return fence


def _release_cancel_fence(fence):
    """Release and close all file descriptors held by `_acquire_cancel_fence`."""
    if fence is None:
        return
    if isinstance(fence, int):
        fds = (fence,)
    else:
        fds = (fence[0], fence[1])
    for fd in fds:
        if fd is None:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


async def supervise_pending(fleet, now):
    """Keep a submitted successor tracked until it is actually healthy."""
    if not fleet.pending:
        return
    pending_entry = fleet.pending
    job_id, submitted_at = pending_entry
    backend = fleet.backends.get(job_id)
    root = getattr(fleet, "fleet", fleet)
    cancelled_meta = getattr(root, "cancelled_runs", {}).get(job_id)
    if cancelled_meta is not None and (
        backend is None
        or (not backend.awaiting_rediscovery and is_same_live_run(cancelled_meta, backend))
    ):

        def _still_same_cancelled():
            if _supervisor_lock_retired(fleet) or fleet.pending != pending_entry:
                return False
            if root.cancelled_runs.get(job_id) != cancelled_meta:
                return False
            cur = fleet.backends.get(job_id)
            return cur is None or (
                not cur.awaiting_rediscovery and is_same_live_run(cancelled_meta, cur)
            )

        c_dir, _, c_id = unpack_quitting_meta(cancelled_meta)
        quit_ok = await in_thread(_retry_fenced_cancel_quit, c_dir, c_id)
        if not _still_same_cancelled():
            return
        if quit_ok:
            fleet.pending = None
            return
        status = await slurm_job_status(job_id)
        if not _still_same_cancelled():
            return
        if status is not None and status[0] in _STOPPED_JOB_STATES:
            if job_id not in root.backends and root.cancelled_runs.get(job_id) == cancelled_meta:
                root.cancelled_runs.pop(job_id, None)
            fleet.pending = None
        return
    if backend is not None and not backend.awaiting_rediscovery:
        if not backend.healthy and attempt_failed(backend):
            if _supervisor_lock_retired(fleet):
                return
            expected_epoch = backend.health_epoch
            expected_identity = (backend.run_dir, backend.end_time, backend.run_id)
            expected_state = backend.state
            expected_attempt = _parse_attempt(getattr(backend, "attempt", None))
            (
                src,
                (live_dir, live_end, live_run_id),
                live_state,
                live_attempt,
            ) = await _read_trusted_identity_and_state_async(fleet, backend)
            if _supervisor_lock_retired(fleet) or fleet.pending != pending_entry:
                return
            cur_backend = fleet.backends.get(job_id)
            if (
                cur_backend is not backend
                or cur_backend.healthy
                or cur_backend.awaiting_rediscovery
                or cur_backend.health_epoch != expected_epoch
                or (cur_backend.run_dir, cur_backend.end_time, cur_backend.run_id)
                != expected_identity
                or cur_backend.state != expected_state
                or _parse_attempt(getattr(cur_backend, "attempt", None)) != expected_attempt
                or not attempt_failed(cur_backend)
            ):
                return
            if src not in ("disk", "cached"):
                return
            if not is_same_live_run(
                expected_identity, run_dir=live_dir, end_time=live_end, run_id=live_run_id
            ):
                _invalidate_replaced_backend(
                    fleet, job_id, backend, live_dir, live_end, live_run_id
                )
                return
            if (
                live_state != expected_state
                or not _state_failed(live_state)
                or live_attempt != expected_attempt
            ):
                # Controller on disk has already moved on from this failed
                # attempt (e.g. recovered or started a newer attempt).
                return
            LOG.warning("successor %s failed to start; restarting its retained allocation", job_id)
            run_dir = live_dir
            if run_dir:
                restart_args = _conditional_restart_args(
                    run_dir, expected_state, live_run_id, live_attempt
                )
                code, out = await run_serve_sh(fleet, *restart_args)
                if _supervisor_lock_retired(fleet) or fleet.pending != pending_entry:
                    return
            else:
                code, out = 1, "no trusted run_dir for %s" % job_id
            if code == 0:
                fleet.pending = (job_id, now)
            else:
                cur_backend = fleet.backends.get(job_id)
                if (
                    cur_backend is not backend
                    or cur_backend.healthy
                    or cur_backend.awaiting_rediscovery
                    or cur_backend.health_epoch != expected_epoch
                    or (cur_backend.run_dir, cur_backend.end_time, cur_backend.run_id)
                    != expected_identity
                    or cur_backend.state != expected_state
                    or _parse_attempt(getattr(cur_backend, "attempt", None)) != expected_attempt
                    or not attempt_failed(cur_backend)
                ):
                    return
                (
                    cur_src,
                    (cur_dir, cur_end, cur_id),
                    disk_state,
                    disk_attempt,
                ) = await _read_trusted_identity_and_state_async(fleet, cur_backend)
                if _supervisor_lock_retired(fleet) or fleet.pending != pending_entry:
                    return
                cur_backend = fleet.backends.get(job_id)
                if (
                    cur_backend is not backend
                    or cur_backend.healthy
                    or cur_backend.awaiting_rediscovery
                    or cur_backend.health_epoch != expected_epoch
                    or (cur_backend.run_dir, cur_backend.end_time, cur_backend.run_id)
                    != expected_identity
                    or cur_backend.state != expected_state
                    or _parse_attempt(getattr(cur_backend, "attempt", None)) != expected_attempt
                    or not attempt_failed(cur_backend)
                ):
                    return
                if (
                    cur_src not in ("disk", "cached")
                    or not (cur_dir or cur_id or cur_end)
                    or (expected_identity[0] and not cur_dir)
                ):
                    # Registration file is unreadable, absent, or lacks
                    # verifiable identity on disk: defer scancel rather than
                    # risking cancelling a replacement run.
                    return
                if cur_src == "disk" and (
                    disk_state != expected_state
                    or not _state_failed(disk_state)
                    or disk_attempt != expected_attempt
                    or disk_attempt != live_attempt
                ):
                    # Disk registration already moved on from this failed
                    # attempt before discovery refreshed memory: do not scancel.
                    return
                if not is_same_live_run(
                    expected_identity, run_dir=cur_dir, end_time=cur_end, run_id=cur_id
                ) or not is_same_live_run(
                    (live_dir, live_end, live_run_id),
                    run_dir=cur_dir,
                    end_time=cur_end,
                    run_id=cur_id,
                ):
                    _invalidate_replaced_backend(
                        fleet, job_id, cur_backend, cur_dir, cur_end, cur_id
                    )
                    return
                pdir = _fleet_pool_dir(fleet, cur_backend.pool)
                reg_path = registration_path(pdir, job_id) if pdir else None
                cancel_fence = await _acquire_fence_safely(
                    _acquire_cancel_fence,
                    cur_dir,
                    cur_id,
                    disk_attempt,
                    expected_state,
                    reg_path,
                    expected_identity,
                )
                if cancel_fence is None:
                    return
                control_dir = cancel_fence[2]
                try:
                    if _supervisor_lock_retired(fleet) or fleet.pending != pending_entry:
                        return
                    cur_backend = fleet.backends.get(job_id)
                    if (
                        cur_backend is not backend
                        or cur_backend.healthy
                        or cur_backend.awaiting_rediscovery
                        or cur_backend.health_epoch != expected_epoch
                        or (cur_backend.run_dir, cur_backend.end_time, cur_backend.run_id)
                        != expected_identity
                        or cur_backend.state != expected_state
                        or _parse_attempt(getattr(cur_backend, "attempt", None)) != expected_attempt
                        or not attempt_failed(cur_backend)
                    ):
                        return
                    LOG.error("restart %s failed (rc=%d): %s", job_id, code, out)
                    cancel_code, cancel_out = await run_slurm_command("scancel", job_id)
                    if cancel_code == 0:
                        if hasattr(root, "cancelled_runs"):
                            root.cancelled_runs[job_id] = (
                                cur_dir,
                                float(cur_end or 0.0),
                                cur_id,
                            )
                        quit_written = await in_thread(
                            _write_fenced_cancel_quit, control_dir, cur_id
                        )
                        if quit_written and fleet.pending == pending_entry:
                            fleet.pending = None
                    else:
                        LOG.error("scancel %s failed (rc=%s): %s", job_id, cancel_code, cancel_out)
                finally:
                    _release_cancel_fence(cancel_fence)
        return
    if backend is not None and backend.awaiting_rediscovery:
        if await in_thread(_registration_exists, fleet, job_id, now):
            # Fresh replacement registration exists on disk; let discovery apply it.
            return
        if (
            _supervisor_lock_retired(fleet)
            or fleet.pending != pending_entry
            or _pending_backend_active(fleet, job_id)
        ):
            return

    # sbatch can take a moment to publish a new job into squeue. Do not mistake
    # that visibility gap for an immediate terminal failure.
    if now - submitted_at < PENDING_VISIBILITY_GRACE:
        return
    status = await slurm_job_status(job_id)
    if status is None:
        return
    if _supervisor_lock_retired(fleet):
        return
    if fleet.pending != pending_entry or _pending_backend_active(fleet, job_id):
        return
    state, reason = status
    terminal = {
        "BOOT_FAIL",
        "CANCELLED",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "TIMEOUT",
    }
    if state == "GONE" or state in terminal:
        LOG.warning("successor %s is no longer runnable (%s); retrying", job_id, state)
        _drop_awaiting_backend(fleet, job_id)
        root = getattr(fleet, "fleet", fleet)
        if hasattr(root, "cancelled_runs"):
            root.cancelled_runs.pop(job_id, None)
        fleet.pending = None
        return

    # Slurm reports RUNNING as soon as it hands the node over, which is before
    # the prolog finishes and therefore before the batch script exists to
    # register anything. Restart the grace clock instead of reading that as a
    # launcher failure: node setup here regularly outlasts
    # PENDING_VISIBILITY_GRACE, and cancelling mid-prolog throws away a
    # successor that was about to come up -- repeatedly, since every retry
    # meets the same prolog. A prolog cannot stall forever, because Slurm caps
    # it with PrologEpilogTimeout and fails the job into a terminal state the
    # branch above already handles.
    if state == "RUNNING" and "prolog" in reason.lower():
        LOG.info("successor %s is still in prolog; deferring its failure check", job_id)
        fleet.pending = (job_id, now)
        return

    if state == "RUNNING" and job_id not in fleet.seen_running:
        fleet.seen_running.add(job_id)
        fleet.pending = (job_id, now)
        return

    # A RUNNING job reaches its serving command and registers before it starts
    # loading the model. If it remains invisible here, the launcher failed
    # before that point. Held jobs cannot make progress either. Cancel before
    # retrying so a delayed job cannot later appear as a duplicate successor.
    should_cancel = state == "RUNNING" or "held" in reason.lower()
    if should_cancel:
        if _supervisor_lock_retired(fleet):
            return
        if fleet.pending != pending_entry or _pending_backend_active(fleet, job_id):
            return
        unreg_fence = await _acquire_fence_safely(
            _acquire_unregistered_cancel_fence, fleet, job_id, now
        )
        if unreg_fence is None:
            # A fresh registration file appeared on disk or its lock is busy;
            # defer cancellation so discovery can pick it up.
            return
        try:
            if (
                _supervisor_lock_retired(fleet)
                or fleet.pending != pending_entry
                or _pending_backend_active(fleet, job_id)
            ):
                return
            LOG.warning(
                "successor %s is %s without registering (%s); cancelling and retrying",
                job_id,
                state,
                reason or "no reason",
            )
            code, out = await run_slurm_command("scancel", job_id)
            if code == 0:
                _drop_awaiting_backend(fleet, job_id)
                if fleet.pending == pending_entry:
                    fleet.pending = None
            else:
                LOG.error("scancel %s failed (rc=%s): %s", job_id, code, out)
        finally:
            _release_cancel_fence(unreg_fence)


async def supervisor_loop(fleet):
    """Sweep the fleet's lifecycle, but only while holding the supervisor lock.

    Two gateways overlap for the length of a handover and both run this. Only
    one of them may act, so everything `supervise` does is behind the lock,
    while the loops either side of this one -- discovery, probing, routing --
    are read-only and run in both.

    A gateway that cannot get the lock keeps asking rather than giving up, and
    that polling *is* the takeover: the predecessor releases at handover step 7,
    or dies and the kernel releases on its behalf, and one poll later the
    successor is supervising. Nothing is handed over explicitly, so there is no
    message that can be lost and no state that can disagree.
    """
    lock = fleet.supervisor_lock
    if getattr(fleet.args, "router_only", False):
        LOG.info("--router-only: routing now, supervising once %s comes free", lock.path)
    while True:
        try:
            if not lock.held and not lock.retired:
                # On a thread, for the same reason a discovery sweep is: the
                # lock file sits in the fleet directory, on the shared
                # filesystem every serving job writes to, and an open() there
                # can stall long enough to be felt on the request path.
                acquired = await in_thread(lock.acquire)
                path = relay_jobs_path(fleet.args)
                status, data = await in_thread(read_relay_jobs_status, path)
                apply_data = None
                sync_only = False
                if acquired:
                    # Reload and reconcile the relay ledger and quitting state
                    # after takeover so any successor submitted or backend quit
                    # (or rolled back) by the predecessor after this process
                    # booted is visible before the first supervisor sweep runs.
                    if status == "ok":
                        apply_data = data
                    elif status == "missing":
                        apply_data = {"pools": {}}
                elif status == "ok":
                    # While waiting to take over, mirror the active supervisor's
                    # quitting state so this process stops routing to backends
                    # already told to shut down.
                    apply_data = data
                    sync_only = True
                elif status == "missing":
                    apply_data = {}
                    sync_only = True
                if apply_data is not None:
                    targets = _pending_quitting_identity_targets(fleet, apply_data)
                    identities = (
                        await in_thread(_probe_identities_batch, fleet, targets) if targets else {}
                    )
                    _apply_relay_jobs(
                        fleet,
                        apply_data,
                        path=path,
                        sync_quitting_only=sync_only,
                        identities=identities,
                    )
            if lock.held:
                await supervise(fleet)
        except Exception:
            LOG.exception("supervisor failed")
        # Poll quickly while waiting for the lock, sweep at the configured
        # interval while holding it. A retired gateway asks for nothing and is
        # only still here to finish draining.
        delay = fleet.args.supervisor_interval
        if not lock.held and not lock.retired:
            delay = min(SUPERVISOR_LOCK_POLL, delay)
        await asyncio.sleep(delay)


async def revive_dead_backends(fleet, now):
    """Restart an in-service deployment that exited but kept its allocation.

    `supervise_pending` already does exactly this, but only for a successor the
    gateway itself submitted -- so a backend that served for hours and then had
    its server killed sat dead indefinitely, holding eight idle nodes, while
    the controller waited for a `restart` nobody was going to write. Twice in
    one night that cost tens of minutes of a quarter of the fleet.

    Restarting in place reuses the existing allocation and takes about ten
    seconds, against roughly fifteen minutes and eight more nodes to roll.

    Deliberately conservative, because this is the routing process taking a
    lifecycle action:
      - only on the deployment's own "exited" state, never on probe failure;
      - never while a roll is in flight (`draining`, plus `superseded` when
        relay is on), or the gateway would fight fleetctl over the same job;
      - only while the heartbeat is fresh, since a controller that is gone
        cannot see the file;
      - capped per job, so a deployment that cannot start is left alone and
        reported instead of being restarted forever.
    """
    if fleet.args.revive_limit <= 0:
        return
    tag = pool_tag(fleet)
    pending_job = fleet.pending[0] if fleet.pending else None
    for job_id, backend in sorted(fleet.backends.items()):
        if job_id == pending_job:
            continue  # supervise_pending owns this one
        # `superseded` only gates revive when a roll can actually happen. It
        # means "a longer-lived backend exists", which under --no-relay is true
        # of every instance but one and never clears: the promotion to
        # `draining` that would discard it is behind the same --no-relay
        # return. Consulting it there disabled revive fleet-wide -- 10 of 14
        # healthy backends were permanently disqualified, and three died
        # holding eight nodes each until a human rolled them by hand. This is
        # the same "superseded by definition" trap that `serving_candidates`
        # documents for routing.
        if (
            job_id in fleet.draining
            or backend.awaiting_rediscovery
            or (not fleet.args.no_relay and job_id in fleet.superseded)
        ):
            continue
        if backend.healthy or not attempt_failed(backend):
            continue
        cancelled_meta = (
            fleet.cancelled_runs.get(job_id) if hasattr(fleet, "cancelled_runs") else None
        )
        if cancelled_meta is not None:
            if is_same_live_run(cancelled_meta, backend):
                continue
            fleet.cancelled_runs.pop(job_id, None)
        if now - backend.heartbeat > fleet.args.stale_after:
            continue  # controller is not there to act
        expected_epoch = backend.health_epoch
        expected_identity = (backend.run_dir, backend.end_time, backend.run_id)
        expected_state = backend.state
        expected_attempt = _parse_attempt(getattr(backend, "attempt", None))
        (
            src,
            (live_dir, live_end, live_run_id),
            live_state,
            live_attempt,
        ) = await _read_trusted_identity_and_state_async(fleet, backend)
        if _supervisor_lock_retired(fleet):
            return
        cur = fleet.backends.get(job_id)
        if (
            cur is not backend
            or cur.healthy
            or cur.awaiting_rediscovery
            or cur.health_epoch != expected_epoch
            or (cur.run_dir, cur.end_time, cur.run_id) != expected_identity
            or cur.state != expected_state
            or _parse_attempt(getattr(cur, "attempt", None)) != expected_attempt
            or not attempt_failed(cur)
            or job_id in fleet.draining
            or (not fleet.args.no_relay and job_id in fleet.superseded)
        ):
            continue
        if src not in ("disk", "cached") or not live_dir:
            continue
        if not is_same_live_run(
            expected_identity, run_dir=live_dir, end_time=live_end, run_id=live_run_id
        ):
            _invalidate_replaced_backend(fleet, job_id, backend, live_dir, live_end, live_run_id)
            continue
        if (
            live_state != expected_state
            or not _state_failed(live_state)
            or live_attempt != expected_attempt
        ):
            continue
        run_dir = live_dir
        tries, last = fleet.revived.get(job_id, (0, 0.0))
        if now - last < fleet.args.revive_cooldown:
            continue
        # A preemption notice is what ended this attempt, and the scheduler
        # takes the allocation back when the grace period runs out. Reviving
        # there admits ten minutes of new requests that are then all cut
        # mid-stream together; Slurm requeues the job on its own afterwards.
        notice = await slurm_preemption_notice(job_id)
        if _supervisor_lock_retired(fleet):
            return
        cur = fleet.backends.get(job_id)
        if (
            cur is not backend
            or cur.healthy
            or cur.awaiting_rediscovery
            or cur.health_epoch != expected_epoch
            or (cur.run_dir, cur.end_time, cur.run_id) != expected_identity
            or cur.state != expected_state
            or _parse_attempt(getattr(cur, "attempt", None)) != expected_attempt
            or not attempt_failed(cur)
            or job_id in fleet.draining
            or (not fleet.args.no_relay and job_id in fleet.superseded)
        ):
            continue
        (
            cur_src,
            (cur_dir, cur_end, cur_run_id),
            cur_state,
            cur_attempt,
        ) = await _read_trusted_identity_and_state_async(fleet, cur)
        if _supervisor_lock_retired(fleet):
            return
        cur = fleet.backends.get(job_id)
        if (
            cur is not backend
            or cur.healthy
            or cur.awaiting_rediscovery
            or cur.health_epoch != expected_epoch
            or (cur.run_dir, cur.end_time, cur.run_id) != expected_identity
            or cur.state != expected_state
            or _parse_attempt(getattr(cur, "attempt", None)) != expected_attempt
            or not attempt_failed(cur)
            or job_id in fleet.draining
            or (not fleet.args.no_relay and job_id in fleet.superseded)
        ):
            continue
        if cur_src not in ("disk", "cached") or not cur_dir:
            continue
        if not is_same_live_run(
            expected_identity, run_dir=cur_dir, end_time=cur_end, run_id=cur_run_id
        ):
            _invalidate_replaced_backend(fleet, job_id, cur, cur_dir, cur_end, cur_run_id)
            continue
        if (cur_dir, cur_end, cur_run_id) != (live_dir, live_end, live_run_id):
            continue
        if (
            cur_state != expected_state
            or not _state_failed(cur_state)
            or cur_attempt != expected_attempt
            or cur_attempt != live_attempt
        ):
            continue
        if notice is not None:
            if _PREEMPTION_NOTED.get(job_id) != notice:
                _PREEMPTION_NOTED[job_id] = notice
                LOG.warning(
                    "%s%s exited after Slurm signalled it for preemption at %s; "
                    "not restarting an allocation the scheduler is taking back",
                    tag,
                    job_id,
                    notice,
                )
            continue
        if tries >= fleet.args.revive_limit:
            if tries == fleet.args.revive_limit:
                LOG.error(
                    "%s%s exited %d times; leaving it alone -- roll or investigate it by hand",
                    tag,
                    job_id,
                    tries,
                )
                fleet.revived[job_id] = (tries + 1, now)
                if hasattr(fleet, "revived_meta"):
                    fleet.revived_meta[job_id] = (
                        cur_dir,
                        float(cur_end or 0.0),
                        cur_run_id,
                    )
            continue
        LOG.warning(
            "%s%s is not serving (%s); restarting its retained allocation (attempt %d of %d)",
            tag,
            job_id,
            backend.state,
            tries + 1,
            fleet.args.revive_limit,
        )
        fleet.revived[job_id] = (tries + 1, now)
        if hasattr(fleet, "revived_meta"):
            fleet.revived_meta[job_id] = (cur_dir, float(cur_end or 0.0), cur_run_id)
        restart_args = _conditional_restart_args(run_dir, expected_state, cur_run_id, cur_attempt)
        code, out = await run_serve_sh(fleet, *restart_args)
        if code != 0:
            LOG.error("%srestart %s failed (rc=%d): %s", tag, job_id, code, out)


# What fleetctl prints for each job it submits.
SUBMITTED_JOB = re.compile(r"submitted job (\d+)")

# Scheduler states in which a submitted successor is still on its way to
# registering. Anything else -- ended, cancelled, failed, or gone from the
# queue -- means it is not coming, and the relay may submit another.
COMING_STATES = frozenset(
    ("PENDING", "CONFIGURING", "RUNNING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "SUSPENDED")
)

# A recorded successor older than this is not trusted on load: no relay
# waits that long, and the record would only suppress a submission.
RELAY_JOB_MAX_AGE = 6 * 3600.0


def relay_jobs_path(args):
    """`relay_jobs.json` beside the users file, where pools.conf and gateway.pid live."""
    return os.path.join(os.path.dirname(os.path.abspath(args.users)), "relay_jobs.json")


def _pool_states(root):
    """(pool name, the object holding that pool's lifecycle state) for every pool."""
    yield DEFAULT_POOL, root
    for name, pool in getattr(root, "pools", {}).items():
        yield name, pool


def _quitting_snapshot(root):
    """Per-pool snapshot of quitting backends, draining deadlines, and run identity."""
    return {
        name: {
            job_id: (
                state.draining.get(job_id),
                unpack_quitting_meta(getattr(state, "quitting_meta", {}).get(job_id)),
            )
            for job_id in sorted(state.quitting)
        }
        for name, state in _pool_states(root)
        if getattr(state, "quitting", None)
    }


def read_relay_jobs_status(path):
    """Read and decode `relay_jobs.json`, returning ('ok'|'missing'|'error', data)."""
    try:
        with open(path) as handle:
            return "ok", json.load(handle)
    except FileNotFoundError:
        return "missing", None
    except (OSError, ValueError) as exc:
        LOG.warning("ignoring %s: %s", path, exc)
        return "error", None


def read_relay_jobs(path):
    """Read and decode `relay_jobs.json`, or return None when absent/unreadable."""
    _, data = read_relay_jobs_status(path)
    return data


def _pending_quitting_identity_targets(root, data):
    """Collect `(pool_name, job_id, backend, health_epoch)` entries whose disk identity needs probing."""
    if not isinstance(data, dict):
        return []
    quitting_map = data.get("quitting")
    targets = []
    for name, state in _pool_states(root):
        synced = getattr(state, "_synced_quitting", None)
        if not synced:
            continue
        raw_entries = quitting_map.get(name) if isinstance(quitting_map, dict) else None
        disk_ids = {str(k) for k in raw_entries} if isinstance(raw_entries, dict) else set()
        pool_backends = {
            j: b
            for j, b in getattr(root, "backends", {}).items()
            if getattr(b, "pool", DEFAULT_POOL) == name
        }
        for job_id in list(synced):
            if job_id in disk_ids:
                continue
            backend = pool_backends.get(job_id)
            if backend is not None and getattr(backend, "manual", False):
                continue
            epoch = getattr(backend, "health_epoch", 0) if backend is not None else None
            targets.append((name, job_id, backend, epoch))
    return targets


def _probe_identities_batch(root, targets):
    """Probe trusted disk identities for a batch of `(pool_name, job_id, backend, epoch)` targets."""
    results = {}
    for name, job_id, backend, epoch in targets:
        view = root.view(name) if getattr(root, "pools", None) else root
        if backend is not None:
            source, ident = trusted_run_identity_status(view, backend)
        else:
            source, ident = _probe_disk_identity(view, name, job_id)
        results[(name, job_id)] = (backend, epoch, source, ident)
    return results


def _apply_relay_jobs(root, data, now=None, path=None, sync_quitting_only=False, identities=None):
    """Apply decoded `relay_jobs.json` data on the event loop."""
    if data is None:
        return
    if not isinstance(data, dict):
        if path and not sync_quitting_only:
            LOG.warning("ignoring %s: no pools mapping", path)
        return
    now = time.time() if now is None else now
    if not sync_quitting_only:
        pools = data.get("pools")
        if not isinstance(pools, dict):
            if path:
                LOG.warning("ignoring %s: no pools mapping", path)
            return
        for name, state in _pool_states(root):
            entries = pools.get(name)
            if not isinstance(entries, dict):
                continue
            for label, entry in entries.items():
                try:
                    job_id, submitted = str(entry[0]), float(entry[1])
                except (TypeError, ValueError, IndexError, KeyError):
                    continue
                if math.isfinite(submitted) and now - submitted <= RELAY_JOB_MAX_AGE:
                    state.relay_jobs[label] = (job_id, submitted)
        restored = sum(len(state.relay_jobs) for _, state in _pool_states(root))
        if restored and path:
            LOG.info("relay: %d submitted successor(s) restored from %s", restored, path)

    quitting_map = data.get("quitting")
    quitting_restored = 0
    disk_quitting_snapshot = {}
    reelect = False
    for name, state in _pool_states(root):
        if not hasattr(state, "quitting"):
            continue
        quitting_at = getattr(state, "quitting_at", None)
        quitting_meta = getattr(state, "quitting_meta", None)
        synced = getattr(state, "_synced_quitting", None)
        raw_entries = quitting_map.get(name) if isinstance(quitting_map, dict) else None
        disk_entries = {}
        if isinstance(raw_entries, dict):
            for job_id, entry in raw_entries.items():
                try:
                    deadline, recorded_at = float(entry[0]), float(entry[1])
                except (TypeError, ValueError, IndexError, KeyError):
                    continue
                run_dir = ""
                end_time = 0.0
                run_id = ""
                if len(entry) >= 3 and isinstance(entry[2], str):
                    run_dir = entry[2]
                if len(entry) >= 4:
                    try:
                        parsed_end = float(entry[3])
                    except (TypeError, ValueError):
                        parsed_end = 0.0
                    if math.isfinite(parsed_end):
                        end_time = parsed_end
                if len(entry) >= 5 and isinstance(entry[4], str):
                    run_id = entry[4].strip()
                if math.isfinite(deadline) and math.isfinite(recorded_at):
                    disk_entries[str(job_id)] = (deadline, recorded_at, run_dir, end_time, run_id)
        if disk_entries:
            disk_quitting_snapshot[name] = {
                job_id: (deadline, (run_dir, end_time, run_id))
                for job_id, (deadline, _, run_dir, end_time, run_id) in sorted(disk_entries.items())
            }
        pool_backends = (
            {j: b for j, b in root.backends.items() if b.pool == name}
            if getattr(root, "pools", None)
            else getattr(root, "backends", {})
        )
        for job_id, (deadline, recorded_at, run_dir, end_time, run_id) in disk_entries.items():
            meta = (run_dir, end_time, run_id)
            backend = pool_backends.get(job_id)
            if backend is not None and not is_same_quitting_run(meta, backend):
                continue
            if synced is not None and job_id not in synced and job_id not in state.quitting:
                synced[job_id] = state.draining.get(job_id)
            state.quitting.add(job_id)
            if quitting_at is not None:
                quitting_at[job_id] = recorded_at
            if quitting_meta is not None:
                if run_dir or end_time > 0 or run_id:
                    quitting_meta[job_id] = meta
                else:
                    quitting_meta.setdefault(job_id, ("", 0.0, ""))
            clamped = deadline if deadline > 0 else now
            existing = state.draining.get(job_id)
            if existing is not None and existing > 0:
                state.draining[job_id] = min(existing, clamped)
            else:
                state.draining[job_id] = clamped
            quitting_restored += 1
            if getattr(state, "active", None) == job_id:
                reelect = True
        if synced is not None:
            for job_id, prev_deadline in list(synced.items()):
                if job_id not in disk_entries:
                    prev_meta = quitting_meta.get(job_id) if quitting_meta is not None else None
                    backend = pool_backends.get(job_id)
                    replaced = False
                    live_dir, live_end, live_run_id = "", 0.0, ""
                    if backend is None:
                        if identities is not None and (name, job_id) in identities:
                            probed_backend, _probed_epoch, source, _ident = identities[
                                (name, job_id)
                            ]
                            if probed_backend is not None:
                                continue
                        elif identities is not None:
                            continue
                        else:
                            view = root.view(name) if getattr(root, "pools", None) else root
                            source, _ident = _probe_disk_identity(view, name, job_id)
                        if source == "unreadable" or (
                            source == "missing" and not isinstance(quitting_map, dict)
                        ):
                            # Keep quitting/draining isolation intact when the
                            # registration file is unreadable or vanished while
                            # `relay_jobs.json` itself was absent.
                            continue
                    elif not getattr(backend, "manual", False):
                        if identities is not None and (name, job_id) in identities:
                            (
                                probed_backend,
                                probed_epoch,
                                source,
                                (live_dir, live_end, live_run_id),
                            ) = identities[(name, job_id)]
                            if (
                                probed_backend is not backend
                                or getattr(backend, "health_epoch", 0) != probed_epoch
                            ):
                                # Backend changed while worker thread read disk;
                                # defer until the next poll verifies fresh state.
                                continue
                        elif identities is not None:
                            # Backend was added after the off-loop probe batch
                            # was collected; defer verification to next poll.
                            continue
                        else:
                            view = root.view(name) if getattr(root, "pools", None) else root
                            source, (live_dir, live_end, live_run_id) = trusted_run_identity_status(
                                view, backend
                            )
                        if source in ("unreadable", "missing") or (
                            source == "cached" and not (live_dir or live_run_id or live_end)
                        ):
                            # Registration file is transiently unreadable or absent
                            # while the backend is still tracked: keep synced
                            # quitting/draining intact until verified or dropped.
                            continue
                        if source != "manual":
                            cached_meta = (
                                backend.run_dir or "",
                                float(backend.end_time or 0.0),
                                getattr(backend, "run_id", "") or "",
                            )
                            if (live_dir or live_run_id or live_end) and not is_same_live_run(
                                cached_meta,
                                run_dir=live_dir,
                                end_time=live_end,
                                run_id=live_run_id,
                            ):
                                replaced = True
                            elif prev_meta is not None and not is_same_quitting_run(
                                prev_meta,
                                backend,
                                run_dir=live_dir or backend.run_dir,
                                end_time=live_end if (live_dir or live_end) else backend.end_time,
                                run_id=(
                                    live_run_id
                                    if (live_dir or live_run_id)
                                    else getattr(backend, "run_id", "")
                                ),
                            ):
                                replaced = True
                    synced.pop(job_id, None)
                    state.quitting.discard(job_id)
                    if quitting_at is not None:
                        quitting_at.pop(job_id, None)
                    if quitting_meta is not None:
                        quitting_meta.pop(job_id, None)
                    if replaced:
                        _invalidate_replaced_backend(
                            state, job_id, backend, live_dir, live_end, live_run_id, owner=root
                        )
                        state.draining.pop(job_id, None)
                        if hasattr(state, "superseded"):
                            state.superseded.discard(job_id)
                    elif prev_deadline is None or backend is None:
                        state.draining.pop(job_id, None)
                    else:
                        state.draining[job_id] = prev_deadline
    if not sync_quitting_only:
        root._last_saved_quitting = disk_quitting_snapshot
        if quitting_restored and path:
            LOG.info("reclaim: %d quitting backend(s) restored from %s", quitting_restored, path)
    if reelect and callable(getattr(root, "elect", None)):
        root.elect()


def load_relay_jobs(root, now=None):
    """Restore submitted relay successors and quitting backends written by a predecessor."""
    path = relay_jobs_path(root.args)
    status, data = read_relay_jobs_status(path)
    if status == "ok":
        _apply_relay_jobs(root, data, now=now, path=path, sync_quitting_only=False)
    elif status == "missing":
        _apply_relay_jobs(root, {"pools": {}}, now=now, path=path, sync_quitting_only=False)


class _ReclaimGate:
    """Pauses new backend reclaims and waits for in-flight quits during handover."""

    def __init__(self):
        self.paused = False
        self.active = 0
        self._idle_events = weakref.WeakKeyDictionary()

    def _idle_event(self):
        loop = asyncio.get_running_loop()
        event = self._idle_events.get(loop)
        if event is None:
            event = asyncio.Event()
            if self.active == 0:
                event.set()
            self._idle_events[loop] = event
        return event

    def enter(self):
        self.active += 1
        self._idle_event().clear()

    def leave(self):
        self.active = max(0, self.active - 1)
        if self.active == 0:
            for event in list(self._idle_events.values()):
                event.set()

    async def wait_idle(self, timeout=10.0):
        if self.active == 0:
            return True
        try:
            await asyncio.wait_for(self._idle_event().wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return self.active == 0


def _reclaim_gate(fleet):
    root = fleet.fleet if isinstance(fleet, PoolView) else fleet
    gate = getattr(root, "_reclaim_gate", None)
    if gate is None:
        gate = _ReclaimGate()
        root._reclaim_gate = gate
    return gate


async def pause_reclaims(fleet, timeout=10.0):
    """Pause new backend reclaims and wait for any in-flight quit to finish."""
    gate = _reclaim_gate(fleet)
    gate.paused = True
    return await gate.wait_idle(timeout=timeout)


def resume_reclaims(fleet):
    """Re-enable backend reclaims after an aborted handover."""
    _reclaim_gate(fleet).paused = False


class _RelayWriteFence:
    """Tracks in-flight relay-ledger writes and fences renames during handover."""

    def __init__(self):
        self._lock = threading.Lock()
        self._fenced = False
        self._next_seq = 0
        self._written_seq = 0
        self._pending = 0
        self._tasks = set()
        self._idle_events = weakref.WeakKeyDictionary()

    def _idle_event(self):
        loop = asyncio.get_running_loop()
        event = self._idle_events.get(loop)
        if event is None:
            event = asyncio.Event()
            if self._pending == 0:
                event.set()
            self._idle_events[loop] = event
        return event

    def fence(self, timeout=None):
        self._fenced = True
        if timeout is None:
            with self._lock:
                self._fenced = True
            return True
        acquired = self._lock.acquire(timeout=max(0.0, float(timeout)))
        if acquired:
            try:
                self._fenced = True
            finally:
                self._lock.release()
        return acquired

    async def wait_pending(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        while self._pending > 0:
            event = self._idle_event()
            if self._pending == 0:
                return True
            if deadline is None:
                await event.wait()
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                try:
                    await asyncio.wait_for(event.wait(), remaining)
                except asyncio.TimeoutError:
                    return self._pending == 0
        return True


def _relay_write_fence(fleet):
    root = fleet.fleet if isinstance(fleet, PoolView) else fleet
    fence = getattr(root, "_relay_write_fence", None)
    if fence is None:
        fence = _RelayWriteFence()
        root._relay_write_fence = fence
    return fence


async def wait_pending_relay_saves(fleet, timeout=None):
    """Wait until every in-flight background relay-ledger write completes (or timeout)."""
    return await _relay_write_fence(fleet).wait_pending(timeout=timeout)


def fence_relay_commits(fleet, timeout=None):
    """Prevent any late worker-thread relay-ledger write from replacing relay_jobs.json."""
    return _relay_write_fence(fleet).fence(timeout=timeout)


def write_relay_jobs(path, data, fence=None, seq=None):
    """Replace the record in one rename, so a reader never sees half of it."""
    temporary = "%s.tmp.%d.%s" % (path, os.getpid(), uuid.uuid4().hex[:8])
    try:
        with open(temporary, "w") as handle:
            json.dump(data, handle, indent=1)
        if fence is None:
            os.replace(temporary, path)
            return True
        with fence._lock:
            if fence._fenced:
                return False
            if seq is not None and seq < fence._written_seq:
                return False
            os.replace(temporary, path)
            if seq is not None:
                fence._written_seq = seq
        return True
    finally:
        if os.path.exists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass


async def save_relay_jobs(fleet):
    """Write every pool's submitted successors and quitting backends.

    Returns True iff the atomic rename succeeded; False if retired, fenced,
    superseded by a newer write, or failed with OSError.
    """
    root = fleet.fleet if isinstance(fleet, PoolView) else fleet
    if _supervisor_lock_retired(root):
        return False
    fence = _relay_write_fence(root)
    if fence._fenced:
        return False
    now = time.time()
    quitting = {}
    for name, state in _pool_states(root):
        qset = getattr(state, "quitting", None)
        if not qset:
            continue
        qat = getattr(state, "quitting_at", {})
        qmeta = getattr(state, "quitting_meta", {})
        quitting[name] = {
            job_id: [
                state.draining.get(job_id, qat.get(job_id, now)),
                qat.get(job_id, now),
                *unpack_quitting_meta(qmeta.get(job_id)),
            ]
            for job_id in sorted(qset)
        }
    data = {
        "version": 1,
        "pools": {
            name: {label: list(entry) for label, entry in state.relay_jobs.items()}
            for name, state in _pool_states(root)
        },
    }
    if quitting:
        data["quitting"] = quitting
    saved_quitting = _quitting_snapshot(root)
    path = relay_jobs_path(root.args)
    fence._next_seq += 1
    seq = fence._next_seq
    fence._pending += 1
    fence._idle_event().clear()

    def _run():
        return write_relay_jobs(path, data, fence=fence, seq=seq)

    _run.__name__ = "write_relay_jobs"
    write_task = asyncio.create_task(in_thread(_run))
    fence._tasks.add(write_task)

    def _on_done(fut):
        fence._tasks.discard(fut)
        if not fut.cancelled():
            exc = fut.exception()
            if exc is not None:
                LOG.warning("cannot record relay jobs: %s", exc)
            elif fut.result() and seq >= getattr(root, "_last_saved_quitting_seq", 0):
                root._last_saved_quitting = saved_quitting
                root._last_saved_quitting_seq = seq
        fence._pending -= 1
        if fence._pending == 0:
            for ev in list(fence._idle_events.values()):
                ev.set()

    write_task.add_done_callback(_on_done)
    try:
        written = await asyncio.shield(write_task)
    except OSError as exc:
        # Only a handover loses by this: the running process keeps its record.
        LOG.warning("cannot record relay jobs: %s", exc)
        return False
    return bool(written)


def reclaim_due(fleet, inflight, deadline, now):
    """Why a draining backend may be released now ("drained" or "deadline"), or None to keep it.

    A backend that never published an end_time yields deadline < 0, so a bare
    `now <= deadline` is false immediately and the quit would kill whatever is
    still streaming. Without a real deadline there is nothing to time out
    against, so the drain is waited for instead.

    Drained early is not yet safe to release either. A paced handover empties a
    predecessor minutes after its successor turns healthy, and in production (10-20
    16:08Z) the predecessor was reclaimed at once; the successor then crashed
    (an illegal memory access, 16:12Z) and nothing was left to fail back to for
    25 min. Kept until the active backend has been healthy for
    --reclaim-after, an idle predecessor is that fallback: the election
    re-elects it and cancels its drain if the successor goes down.
    """
    if inflight and (deadline <= 0 or now <= deadline):
        return None
    if not inflight and deadline > 0 and now <= deadline:
        hold = getattr(fleet.args, "reclaim_after", 0.0) or 0.0
        winner = fleet.backends.get(fleet.active) if fleet.active else None
        stable = (
            now - winner.healthy_since
            if winner is not None and winner.healthy and winner.healthy_since
            else 0.0
        )
        if stable < hold:
            return None
    return "drained" if not inflight else "deadline"


async def relay_per_instance(fleet, now):
    """Roll each instance before its own wall clock, independently.

    The single-lineage relay above asks one question -- is `active` about to
    expire -- and submits one successor. That is right for a deployment with
    one instance and wrong for this fleet, where several serve at once and each
    has its own end time; the expiring one is usually not `active`.

    So the question is asked per instance label instead. `fleetctl up --only
    <label> --force` is what submits, rather than `serve.sh submit --yaml`:
    fleetctl is the only thing that knows the configured shape of a named
    instance, and --force is required because the instance still has a job --
    the overlap is the entire point. Retirement is not done here: marking the
    predecessor superseded lets the existing drain and reclaim take it, which
    already waits for the successor to hold up and for in-flight requests to
    finish.

    A submitted job takes minutes to register, and much longer when the
    scheduler holds it, so "is there a newer sibling yet" stays false for a
    while. Each submission is therefore tracked by its job id (`relay_jobs`,
    persisted for handovers) until it registers, and no other is submitted for
    the label while the scheduler still has that one coming. The per-label
    cooldown remains for submissions fleetctl reported no job id for. Both are
    keyed per label, so one instance rolling cannot block another.
    """
    tag = pool_tag(fleet)
    by_label = {}
    for job_id, backend in fleet.backends.items():
        label = instance_label(backend.run_dir)
        if not label:
            continue
        by_label.setdefault(label, []).append((job_id, backend))

    changed = False
    for label, members in sorted(by_label.items()):
        # Newest by end time is the one that will still be here; anything older
        # of the same label is what it replaces.
        members.sort(key=lambda kv: kv[1].end_time)
        newest_id, newest = members[-1]
        older = members[:-1]

        # The successor this relay submitted is serving: the record has done
        # its job. Checked by job id, before any timing test, because the
        # member it became is the next one to be relayed -- a record left
        # behind would read as "already submitted" two hours later and
        # suppress that relay.
        #
        # Serving, not merely registered. A job writes its registration as
        # soon as its controller starts, and while it loads, its heartbeat can
        # lapse past --stale-after, so it drops out of the table and comes back
        # (observed 10-15: 1019556 appeared and went every 40-50 s). Dropped on the
        # first appearance, the record was gone at the next lapse; the label
        # then showed one member and no submitted successor, and a duplicate
        # went out every --min-submit-interval (11 in two hours, all cancelled
        # by the dedupe pass). Kept until the successor is healthy, a lapse
        # finds the record, and the scheduler still has the job coming.
        submitted = fleet.relay_jobs.get(label)
        if submitted is not None and any(
            job_id == submitted[0] and backend.healthy for job_id, backend in members
        ):
            fleet.relay_jobs.pop(label, None)
            submitted = None
            changed = True

        if older and newest.healthy:
            for job_id, backend in older:
                if backend.end_time <= 0:
                    continue  # unknown end_time cannot prove this run is older than newest
                if job_id in fleet.superseded or job_id in fleet.draining:
                    continue
                fleet.superseded.add(job_id)
                LOG.info(
                    "%ssuperseded %s; %s is the newer %s and is serving",
                    tag,
                    job_id,
                    newest_id,
                    label,
                )

        if newest.end_time <= 0:
            continue  # no wall clock to relay against; recover_lost_backends still covers it
        remaining = newest.end_time - now
        if remaining >= fleet.args.lead_time:
            continue
        if len(members) > 1:
            continue  # a successor for this label already exists
        if submitted is not None:
            # Submitted, not yet registered. The cooldown alone resubmitted
            # every --min-submit-interval while a successor sat in the queue,
            # and a successor queues for as long as the QoS node cap says --
            # three spare 12-node jobs on 10-13 took the short QoS to 60 of
            # its 64 nodes. Only a successor the scheduler no longer has
            # coming earns a replacement.
            status = await slurm_job_status(submitted[0])
            if status is None:
                continue  # cannot tell; a blind submit is how duplicates start
            if status[0] in COMING_STATES:
                continue
            if status[0] == "COMPLETING":
                # A requeue passes through COMPLETING on its way back to
                # PENDING: Slurm's own after a node failure, or a placement
                # gate's requeuehold. In production 11-09 15:01Z a gate requeued
                # successor 692585 off a dead KV rack pair; read as "never
                # registered", its record was dropped and 692651 submitted a
                # second later, two successors for one instance. Whether it is
                # coming is known once it settles: PENDING again, or gone.
                continue
            # Only the record goes here. Whether a successor is submitted is
            # decided below (cooldown, preemption), and the submit logs itself:
            # in production 10-15 22:38Z this line said "submitting another" for h00
            # and h01, which the preemption check then rightly did not do.
            LOG.warning(
                "%ssuccessor %s for %s is %s and never registered; dropping its record",
                tag,
                submitted[0],
                label,
                status[0].lower(),
            )
            fleet.relay_jobs.pop(label, None)
            changed = True
        last = fleet.relaying.get(label, 0.0)
        if now - last < fleet.args.min_submit_interval:
            continue
        fleet.relaying[label] = now
        # A preemption notice ends a job early by moving its end time into the
        # grace period, which reads here exactly like a wall clock coming up.
        # A job Slurm requeues comes back by itself under the same id, so a
        # successor would be a second job for the label: in production 10-15 h00 and
        # h01 were each preempted, relayed (1025629, 1026331) and requeued,
        # and both successors were cancelled by hand. Asked after the
        # cooldown, so a job in its grace period costs one query per interval.
        # A job Slurm cancels instead still gets its successor now, the
        # earliest it can start loading.
        #
        # The decision is kept for as long as the registration advertises the
        # same moved end time. When the grace period runs out, Slurm requeues
        # the job and stops reporting the notice, while the registration
        # stays in the table a few seconds more: in production 10-16 03:48:46Z, 21 s
        # after h00's grace ended, the same check found no notice and
        # submitted 1036853, 20 minutes after it had declined. A new run
        # registers a new end time, which ends the decision.
        if _REQUEUE_EXPECTED.get(newest_id) == newest.end_time:
            continue
        # A process that took over by handover has no such memory. A backend
        # past its end time whose job the scheduler holds again (requeued,
        # pending) is coming back by itself. Only asked once the end time has
        # passed, which a backend on its wall clock never shows here.
        if remaining <= 0:
            status = await slurm_job_status(newest_id)
            if status is not None and status[0] in COMING_STATES and status[0] != "RUNNING":
                _REQUEUE_EXPECTED[newest_id] = newest.end_time
                LOG.warning(
                    "%s%s (%s) is past its end and Slurm holds it again (%s); "
                    "not submitting a successor",
                    tag,
                    label,
                    newest_id,
                    status[0].lower(),
                )
                continue
        preemption = await slurm_preemption(newest_id)
        if preemption is not None and preemption[1]:
            _REQUEUE_EXPECTED[newest_id] = newest.end_time
            if _REQUEUE_NOTED.get(newest_id) != preemption[0]:
                _REQUEUE_NOTED[newest_id] = preemption[0]
                LOG.warning(
                    "%s%s (%s) was signalled for preemption at %s and Slurm requeues it; "
                    "not submitting a successor",
                    tag,
                    label,
                    newest_id,
                    preemption[0],
                )
            continue
        LOG.info(
            "%s%s (%s) ends in %ds; submitting its successor", tag, label, newest_id, int(remaining)
        )
        code, out = await run_fleetctl(fleet, "up", "--only", label, "--force")
        if code != 0:
            # `out` as-is, like the recovery path below: an undefined helper
            # here raised NameError exactly when a successor submit failed,
            # replacing fleetctl's reason with a traceback and skipping the
            # rest of that supervise tick.
            LOG.error(
                "%srelay submit for %s failed (rc=%s): %s", tag, label, code, out or "(no output)"
            )
            continue
        jobs = SUBMITTED_JOB.findall(out or "")
        if jobs:
            fleet.relay_jobs[label] = (jobs[-1], now)
            changed = True
            LOG.info("%srelay for %s submitted job %s", tag, label, jobs[-1])
        else:
            # Nothing to track, so this label falls back to the cooldown alone.
            LOG.warning("%srelay for %s: no job id in fleetctl's output: %s", tag, label, out)
    if changed:
        await save_relay_jobs(fleet)


async def recover_lost_backends(fleet, now):
    """Bring back instances the scheduler is not going to bring back itself.

    revive_dead_backends cannot cover preemption. It acts on the deployment's
    own "exited" state, written by a controller that is still running -- and
    preemption takes the controller with it. All three ways a node is lost end
    with the backend simply absent: SIGTERM and "allocation gone" delete the
    registration through clear_fleet, and SIGKILL leaves one that goes stale.
    Nothing in the table is left to iterate, so recovery works off `fleet.lost`
    instead.

    The hard part is not noticing, it is not fighting SLURM. `PreemptMode` here
    is REQUEUE, so a preempted job usually comes back on its own, keeping its
    job id -- and resubmitting on top of that both duplicates the instance and
    throws away the PreemptExemptTime already earned. So nothing is submitted
    until the scheduler says it has no record of the job at all, which is the
    one state that means nobody else is going to bring it back.

    The action is `fleetctl up`, not a direct submit, because fleetctl is what
    knows the configured fleet -- and it reconciles against squeue itself, so
    an instance the scheduler is still holding is skipped there too. That makes
    this idempotent: the worst a spurious call does is print what is already
    running.
    """
    if not fleet.args.fleet_config or fleet.args.recover_limit <= 0:
        return
    if now - fleet.last_recovery < fleet.args.recover_cooldown:
        return
    tag = pool_tag(fleet)
    due = [
        (j, rec)
        for j, rec in sorted(fleet.lost.items())
        if now - rec[1] >= fleet.args.recover_grace
    ]
    if not due:
        return

    orphaned = []
    root = getattr(fleet, "fleet", fleet)
    for job_id, (run_dir, _) in due:
        cancelled_before = getattr(root, "cancelled_runs", {}).get(job_id)
        status = await slurm_job_status(job_id)
        if status is None:
            continue  # cannot tell; ask again next sweep
        if status[0] != "GONE":
            continue  # requeued or still queued: not ours
        if (
            cancelled_before is not None
            and job_id not in root.backends
            and root.cancelled_runs.get(job_id) == cancelled_before
        ):
            root.cancelled_runs.pop(job_id, None)
        tries, _ = fleet.recovered.get(job_id, (0, 0.0))
        if tries >= fleet.args.recover_limit:
            if tries == fleet.args.recover_limit:
                LOG.error(
                    "%s%s never came back after %d recovery attempts; leaving it to an operator",
                    tag,
                    job_id,
                    tries,
                )
                fleet.recovered[job_id] = (tries + 1, now)
            continue
        orphaned.append((job_id, run_dir, tries))
    if not orphaned:
        return

    labels = sorted(
        {label for label in (instance_label(run_dir) for _, run_dir, _ in orphaned) if label}
    )
    LOG.warning(
        "%sscheduler has no record of %s (was %s); reconciling the fleet",
        tag,
        ", ".join(job_id for job_id, _, _ in orphaned),
        ", ".join(labels) if labels else "unlabelled",
    )
    # Counted before the call, so a fleetctl that cannot run still spends the
    # budget rather than being retried every cooldown forever.
    for job_id, _, tries in orphaned:
        fleet.recovered[job_id] = (tries + 1, now)
    fleet.last_recovery = now
    code, out = await run_fleetctl(fleet, "up")
    if code == 0:
        for job_id, _, _ in orphaned:
            fleet.lost.pop(job_id, None)
        LOG.info("%sfleetctl up: %s", tag, out or "(no output)")
    else:
        # Left in `lost` on purpose: a scheduler that was busy this minute may
        # not be the next, and the attempt counter bounds the retries.
        LOG.error("%sfleetctl up failed (rc=%s): %s", tag, code, out)


async def check_recovery(fleet):
    """check_recovery_pool() for each supervised pool, against its own fleet config."""
    if not getattr(fleet, "pools", None):
        await check_recovery_pool(fleet)
        return
    for view in fleet.supervised_views():
        await check_recovery_pool(view)


async def check_recovery_pool(fleet):
    """Prove at startup that recovery could actually run -- both halves of it.

    The failure this catches is quiet and slow: recovery has to reach the
    cluster's scheduler, and a gateway running anywhere else cannot. Pointed at
    a local fleetctl from off-cluster it execs fine and then fails on squeue --
    which nobody sees until the first preemption, hours later, by which time
    the fleet has been shrinking unattended. Two calls here turn that into a
    line in the startup log.

    Two, not one, because recovery is a query and an action and they travel by
    different routes. `fleetctl up` is the action; asking whether the job is
    really gone is the query, and it runs squeue directly rather than through
    fleetctl. Wrapping only the action leaves the gateway announcing that
    recovery is ready and then never recovering anything, because the query it
    gates on can never answer. That is the exact failure this probe existed to
    prevent, reintroduced one level down.

    A warning rather than a refusal: the scheduler being briefly unreachable is
    not a reason to decline to route traffic, and recovery retries anyway.
    """
    if not fleet.args.fleet_config:
        return
    tag = pool_tag(fleet)

    code, out = await run_fleetctl(fleet, "status")
    if code != 0:
        LOG.warning(
            "%spreemption recovery is configured but `%s --config %s status` failed (rc=%s): %s",
            tag,
            fleet.args.fleetctl,
            fleet.args.fleet_config,
            code,
            (out or "")[-300:],
        )
        LOG.warning(
            "nothing will bring a preempted instance back until this works. "
            "fleetctl runs squeue and sbatch, so it has to run on the cluster's "
            "login node -- from elsewhere, point --fleetctl at a wrapper that "
            "ssh-es there and give --fleet-config the path as that host sees it."
        )
        return

    code, out = await run_slurm_command("squeue", "--me", "--noheader", "--format", "%i")
    if code != 0:
        LOG.warning(
            "%spreemption recovery can submit but cannot ask whether a job is gone: "
            "squeue failed (rc=%s): %s",
            tag,
            code,
            (out or "")[-300:],
        )
        LOG.warning(
            "a lost instance is only replaced once the scheduler says it has no record "
            "of the job, so this leaves recovery permanently undecided -- it will never "
            "act, and never say why. Off-cluster, point --slurm-wrapper at slurm-remote "
            "with SLURM_SSH_HOST set."
        )
        return

    LOG.info(
        "%spreemption recovery ready: %s %s (scheduler reachable via %s)",
        tag,
        fleet.args.fleetctl,
        fleet.args.fleet_config,
        fleet.args.slurm_wrapper or "local squeue",
    )


async def supervise(fleet):
    """One lifecycle sweep, pool by pool.

    With no extra pool this is the sweep it always was, over the Fleet itself.
    With extra pools, each supervised pool is swept through its own PoolView:
    its own backends, its own fleet config, its own relay labels -- GLM's i00
    and K3's i00 are two instances, and one sweep over both would have the
    longer-lived one supersede, drain and quit the other. A pool with no fleet
    config is never swept at all.

    Each pool's sweep is contained: a failure acting on one fleet's jobs must
    not cost the other fleets their supervision.
    """
    if not getattr(fleet, "pools", None):
        await _supervise_pool(fleet)
    else:
        for view in fleet.supervised_views():
            try:
                await _supervise_pool(view)
            except Exception:
                LOG.exception("%ssupervisor failed", pool_tag(view))
    root = fleet.fleet if isinstance(fleet, PoolView) else fleet
    if not _supervisor_lock_retired(root) and _quitting_snapshot(root) != getattr(
        root, "_last_saved_quitting", {}
    ):
        await save_relay_jobs(root)


_STOPPED_JOB_STATES = frozenset(
    {
        "GONE",
        "BOOT_FAIL",
        "CANCELLED",
        "COMPLETED",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "PENDING",
        "REQUEUED",
        "REQUEUE_FED",
        "REQUEUE_HOLD",
        "TIMEOUT",
    }
)


async def _prune_stopped_quitting(fleet, now):
    """Clear quitting records only after the run is confirmed stopped or replaced."""
    for job_id in list(fleet.quitting):
        if _supervisor_lock_retired(fleet):
            return
        if job_id == fleet.active:
            continue
        backend = fleet.backends.get(job_id)
        if backend is not None:
            expected_epoch = backend.health_epoch
            src, (live_dir, live_end, live_run_id) = await _read_trusted_run_identity_async(
                fleet, backend
            )
            if _supervisor_lock_retired(fleet):
                return
            if (
                job_id not in fleet.quitting
                or job_id == fleet.active
                or fleet.backends.get(job_id) is not backend
                or backend.health_epoch != expected_epoch
            ):
                continue
            if src in ("unreadable", "missing"):
                continue
            if not is_same_quitting_run(
                fleet.quitting_meta.get(job_id),
                backend,
                run_dir=live_dir or backend.run_dir,
                end_time=live_end if (live_dir or live_end) else backend.end_time,
                run_id=(
                    live_run_id if (live_dir or live_run_id) else getattr(backend, "run_id", "")
                ),
            ):
                _invalidate_replaced_backend(
                    fleet, job_id, backend, live_dir, live_end, live_run_id
                )
                clear_quitting_state(fleet, job_id)
            continue
        status = await slurm_job_status(job_id)
        if _supervisor_lock_retired(fleet):
            return
        if job_id not in fleet.quitting or job_id == fleet.active or job_id in fleet.backends:
            continue
        if status is None or status[0] not in _STOPPED_JOB_STATES:
            continue
        clear_quitting_state(fleet, job_id)
    root = getattr(fleet, "fleet", fleet)
    for job_id, cancelled_meta in list(getattr(root, "cancelled_runs", {}).items()):
        if _supervisor_lock_retired(fleet):
            return
        if job_id in root.backends:
            continue
        status = await slurm_job_status(job_id)
        if _supervisor_lock_retired(fleet):
            return
        if status is None or status[0] not in _STOPPED_JOB_STATES:
            continue
        if job_id not in root.backends and root.cancelled_runs.get(job_id) == cancelled_meta:
            root.cancelled_runs.pop(job_id, None)


async def _supervise_pool(fleet):
    now = time.time()
    await supervise_pending(fleet, now)
    await revive_dead_backends(fleet, now)
    # Ahead of the --no-relay return below, deliberately. Relay is about a job
    # reaching its own wall clock, which a proxy-only gateway has no business
    # preempting; losing a node to the scheduler is the opposite situation --
    # nothing else is watching for it, and the fleet only shrinks until
    # somebody notices.
    await recover_lost_backends(fleet, now)
    await _prune_stopped_quitting(fleet, now)

    # Relay: submit the next job early enough that it finishes loading weights
    # before this one hits the wall clock.
    if fleet.args.relay_per_instance:
        await relay_per_instance(fleet, now)

    tag = pool_tag(fleet)
    # The single-lineage relay below resubmits --yaml, a serve.sh deployment
    # file that only the default pool has.
    lineage = getattr(fleet, "single_lineage", True)
    backend = fleet.backends.get(fleet.active) if fleet.active else None
    if (
        lineage
        and backend is not None
        and not fleet.args.no_relay
        and not fleet.args.relay_per_instance
    ):
        remaining = backend.end_time - now
        # A submitted/loading successor is represented by `pending`. An older
        # job that took traffic and then failed remains discoverable so it can
        # recover, but must not block a replacement successor forever.
        successors = [
            j for j, candidate in fleet.backends.items() if j != fleet.active and candidate.healthy
        ]
        if backend.end_time <= 0:
            # Registration could not determine the wall clock. Routing still
            # works; relaying on `0 - now` would read as "already expired" and
            # submit a job every single sweep.
            LOG.warning("backend %s has no end time; relay disabled for it", fleet.active)
        elif remaining < fleet.args.lead_time and not successors and not fleet.pending:
            LOG.info("%s ends in %ds; submitting successor", fleet.active, int(remaining))
            await submit_successor(fleet, now, "relay")
    elif (
        lineage
        and not fleet.args.no_relay
        and fleet.ever_active
        and not fleet.stopped
        and not fleet.backends
        and not fleet.pending
        and now - fleet.last_submit >= fleet.args.min_submit_interval
    ):
        # Recovery cannot depend on a live active backend: a cancelled pending
        # job may disappear just as its predecessor reaches the wall clock.
        LOG.warning("fleet lost every backend; submitting recovery successor")
        await submit_successor(fleet, now, "recovery")

    # Reclaim, and the drain that prepares for it, are two halves of the same
    # authority, and --no-relay withholds it. Draining a backend that will
    # never be reclaimed only takes it out of rotation for nothing -- which is
    # exactly what it did to every instance but the longest-lived one once
    # routing began serving them all at once.
    # Per-instance relay needs the same authority: it marks predecessors
    # superseded and relies on the drain below to retire them.
    if fleet.args.no_relay and not fleet.args.relay_per_instance:
        return

    # Promote superseded backends to draining, but only once the successor has
    # held up. Handing over routing is reversible and happens the instant the
    # successor is healthy; releasing the predecessor's allocation is not, so it
    # waits. Without this, a successor that passes one probe and then dies takes
    # the predecessor down with it and leaves nothing serving until the next job
    # finishes loading.
    winner = fleet.backends.get(fleet.active) if fleet.active else None
    if winner is not None and fleet.superseded:
        stable_for = now - winner.healthy_since if winner.healthy_since else 0
        if winner.healthy and stable_for >= fleet.args.promote_after:
            for job_id in sorted(fleet.superseded):
                fleet.superseded.discard(job_id)
                if job_id == fleet.active:
                    LOG.warning("%srefusing to drain active backend %s", tag, job_id)
                    continue
                backend = fleet.backends.get(job_id)
                if backend is None:
                    continue
                expected_epoch = backend.health_epoch
                src, (live_dir, live_end, live_run_id) = await _read_trusted_run_identity_async(
                    fleet, backend
                )
                if _supervisor_lock_retired(fleet):
                    return
                if (
                    job_id == fleet.active
                    or fleet.backends.get(job_id) is not backend
                    or backend.health_epoch != expected_epoch
                ):
                    continue
                if src in ("unreadable", "missing"):
                    fleet.superseded.add(job_id)
                    continue
                if src == "manual":
                    continue
                cached_meta = (
                    backend.run_dir or "",
                    float(backend.end_time or 0.0),
                    getattr(backend, "run_id", "") or "",
                )
                if (live_dir or live_run_id or live_end) and not is_same_live_run(
                    cached_meta, run_dir=live_dir, end_time=live_end, run_id=live_run_id
                ):
                    _invalidate_replaced_backend(
                        fleet, job_id, backend, live_dir, live_end, live_run_id
                    )
                    fleet.superseded.discard(job_id)
                    continue
                deadline = backend.end_time - 60
                # A relay predecessor ends within the lead time anyway. A
                # superseded backend with days left is a duplicate of its
                # label, and with its own end as the reclaim deadline its pins
                # never moved (they move --request-margin before it): production,
                # a second h00 (1036853) superseded at 04:16Z went on serving
                # ~40 requests/min with 12 nodes, a week from its deadline.
                # Capped at the lead time, it drains like a predecessor.
                if backend.end_time > 0:
                    deadline = min(deadline, now + fleet.args.lead_time)
                fleet.draining[job_id] = deadline
                LOG.info(
                    "%sdraining %s (%s stable %ds, inflight=%d, reclaim by %s)",
                    tag,
                    job_id,
                    fleet.active,
                    int(stable_for),
                    fleet.inflight.get(job_id, 0),
                    fmt_time(deadline),
                )

    # Reclaim: the drained job is already past being useful, and its allocation
    # is worth releasing a little early.
    reclaim_retry = fleet.reclaim_retry
    for job_id, deadline in list(fleet.draining.items()):
        if _supervisor_lock_retired(fleet):
            return
        if fleet.draining.get(job_id) != deadline:
            continue
        if job_id == fleet.active:
            LOG.warning("%scancelled stale drain of active backend %s", tag, job_id)
            clear_quitting_state(fleet, job_id)
            continue
        backend = fleet.backends.get(job_id)
        if backend is None:
            if job_id not in fleet.quitting:
                fleet.draining.pop(job_id, None)
                reclaim_retry.pop(job_id, None)
            continue
        if getattr(backend, "manual", False):
            clear_quitting_state(fleet, job_id)
            continue
        expected_epoch = backend.health_epoch
        src, (run_dir, live_end_time, live_run_id) = await _read_trusted_run_identity_async(
            fleet, backend
        )
        if _supervisor_lock_retired(fleet):
            return
        if (
            fleet.draining.get(job_id) != deadline
            or job_id == fleet.active
            or fleet.backends.get(job_id) is not backend
            or backend.health_epoch != expected_epoch
        ):
            continue
        if src == "manual":
            clear_quitting_state(fleet, job_id)
            continue
        if src in ("unreadable", "missing"):
            run_dir, live_end_time, live_run_id = "", 0.0, ""
        cached_meta = (
            backend.run_dir or "",
            float(backend.end_time or 0.0),
            getattr(backend, "run_id", "") or "",
        )
        if (run_dir or live_run_id or live_end_time) and not is_same_live_run(
            cached_meta, run_dir=run_dir, end_time=live_end_time, run_id=live_run_id
        ):
            _invalidate_replaced_backend(
                fleet, job_id, backend, run_dir, live_end_time, live_run_id
            )
            clear_quitting_state(fleet, job_id)
            continue
        if job_id in fleet.quitting and src not in ("unreadable", "missing"):
            saved_meta = fleet.quitting_meta.get(job_id)
            if not is_same_quitting_run(
                saved_meta,
                backend,
                run_dir=run_dir or backend.run_dir,
                end_time=live_end_time if (run_dir or live_end_time) else backend.end_time,
                run_id=(
                    live_run_id if (run_dir or live_run_id) else getattr(backend, "run_id", "")
                ),
            ):
                _invalidate_replaced_backend(
                    fleet, job_id, backend, run_dir, live_end_time, live_run_id
                )
                clear_quitting_state(fleet, job_id)
                continue
        inflight = fleet.inflight.get(job_id, 0)
        why = reclaim_due(fleet, inflight, deadline, now)
        if why is None:
            continue
        attempts, next_retry = reclaim_retry.get(job_id, (0, 0.0))
        if now < next_retry:
            continue
        if job_id in fleet.quitting:
            saved_meta = fleet.quitting_meta.get(job_id)
            if not _has_verifiable_quitting_identity(saved_meta, live_end_time, live_run_id):
                LOG.warning(
                    "%sskipping auto-quit for %s: inherited quitting entry lacks run identity",
                    tag,
                    job_id,
                )
                continue
        gate = _reclaim_gate(fleet)
        if gate.paused:
            return
        LOG.info("%sreclaiming %s (%s, inflight=%d)", tag, job_id, why, inflight)
        if run_dir:
            if _supervisor_lock_retired(fleet):
                return
            gate.enter()
            try:
                was_quitting = job_id in fleet.quitting
                prev_deadline = fleet.draining.get(job_id)
                prev_meta = fleet.quitting_meta.get(job_id)
                clamped_deadline = min(deadline, now) if deadline > 0 else now
                run_meta = (run_dir, live_end_time, live_run_id)
                prev_active = fleet.active
                prev_active_backend = fleet.backends.get(prev_active) if prev_active else None
                prev_active_epoch = (
                    prev_active_backend.health_epoch if prev_active_backend is not None else None
                )

                def _evaluate_live_identity(cb, csrc, cdir, cend, cid):
                    replaced = bool(
                        cb is not None
                        and not getattr(cb, "manual", False)
                        and csrc in ("disk", "cached")
                        and (cdir or cid or cend)
                        and (
                            (cdir and cdir != run_dir)
                            or cid != live_run_id
                            or not is_same_quitting_run(
                                run_meta,
                                cb,
                                run_dir=cdir or run_dir,
                                end_time=cend if (cdir or cend) else live_end_time,
                                run_id=cid if (cdir or cid) else live_run_id,
                            )
                        )
                    )
                    changed = (
                        cb is None or getattr(cb, "manual", False) or csrc == "manual" or replaced
                    )
                    unreadable = (
                        cb is not None
                        and not getattr(cb, "manual", False)
                        and csrc != "manual"
                        and (csrc in ("unreadable", "missing") or not cdir)
                    )
                    return cb, cdir, cend, cid, changed or unreadable, replaced, unreadable

                def _check_live_identity_in_memory():
                    cb = fleet.backends.get(job_id)
                    if cb is None or getattr(cb, "manual", False):
                        return _evaluate_live_identity(cb, "manual", "", 0.0, "")
                    cdir = cb.run_dir or ""
                    cend = float(cb.end_time or 0.0)
                    cid = getattr(cb, "run_id", "") or ""
                    return _evaluate_live_identity(cb, "cached", cdir, cend, cid)

                async def _check_live_identity_async():
                    cb = fleet.backends.get(job_id)
                    if cb is None or getattr(cb, "manual", False):
                        return _evaluate_live_identity(cb, "manual", "", 0.0, "")
                    csrc, (cdir, cend, cid) = await _read_trusted_run_identity_async(fleet, cb)
                    cur_cb = fleet.backends.get(job_id)
                    if cur_cb is not cb:
                        return _check_live_identity_in_memory()
                    return _evaluate_live_identity(cur_cb, csrc, cdir, cend, cid)

                def _rollback_or_clear(cb, cdir, cend, cid, changed, replaced=False):
                    unreadable = cb is not None and not getattr(cb, "manual", False) and not cdir
                    if unreadable:
                        if not was_quitting:
                            fleet.quitting.discard(job_id)
                            fleet.quitting_at.pop(job_id, None)
                            fleet.quitting_meta.pop(job_id, None)
                            if fleet.draining.get(job_id) == clamped_deadline:
                                fleet.draining[job_id] = prev_deadline
                        return
                    if changed and not (was_quitting and cb is None):
                        if replaced:
                            _invalidate_replaced_backend(fleet, job_id, cb, cdir, cend, cid)
                        clear_quitting_state(fleet, job_id, clear_draining=True)
                    elif not was_quitting:
                        fleet.quitting.discard(job_id)
                        fleet.quitting_at.pop(job_id, None)
                        fleet.quitting_meta.pop(job_id, None)
                        if fleet.draining.get(job_id) == clamped_deadline:
                            fleet.draining[job_id] = prev_deadline

                fleet.quitting.add(job_id)
                fleet.quitting_at.setdefault(job_id, now)
                fleet.quitting_meta[job_id] = run_meta
                fleet.draining[job_id] = clamped_deadline
                if (
                    not was_quitting
                    or prev_deadline != clamped_deadline
                    or unpack_quitting_meta(prev_meta) != run_meta
                ):
                    try:
                        persisted = await save_relay_jobs(fleet)
                    except BaseException as exc:
                        (
                            cur_backend,
                            cur_dir,
                            cur_end,
                            cur_id,
                            identity_changed,
                            run_replaced,
                            _identity_unreadable,
                        ) = (
                            await _check_live_identity_async()
                            if isinstance(exc, Exception)
                            else _check_live_identity_in_memory()
                        )
                        _rollback_or_clear(
                            cur_backend, cur_dir, cur_end, cur_id, identity_changed, run_replaced
                        )
                        raise
                    if _supervisor_lock_retired(fleet):
                        return
                    (
                        cur_backend,
                        cur_dir,
                        cur_end,
                        cur_id,
                        identity_changed,
                        run_replaced,
                        _identity_unreadable,
                    ) = await _check_live_identity_async()
                    if _supervisor_lock_retired(fleet):
                        return
                    if identity_changed:
                        _rollback_or_clear(
                            cur_backend, cur_dir, cur_end, cur_id, identity_changed, run_replaced
                        )
                        continue
                    if not persisted and not was_quitting:
                        _rollback_or_clear(cur_backend, cur_dir, cur_end, cur_id, False)
                        LOG.warning(
                            "%sdeferring quit for %s: failed to persist quitting state",
                            tag,
                            job_id,
                        )
                        delay = min(300.0, 30.0 * (2 ** min(attempts, 10)))
                        reclaim_retry[job_id] = (attempts + 1, now + delay)
                        continue
                    if was_quitting and not _has_verifiable_quitting_identity(
                        prev_meta, cur_end, cur_id
                    ):
                        LOG.warning(
                            "%sskipping auto-quit for %s: inherited quitting entry lacks run identity",
                            tag,
                            job_id,
                        )
                        continue
                    if fleet.draining.get(job_id) != clamped_deadline or job_id == fleet.active:
                        if job_id == fleet.active or fleet.draining.get(job_id) is None:
                            clear_quitting_state(fleet, job_id, clear_draining=False)
                        continue
                    if not was_quitting:
                        cur_winner = fleet.backends.get(fleet.active) if fleet.active else None
                        early_successor_lost = (
                            deadline > 0
                            and now <= deadline
                            and prev_active_backend is not None
                            and (
                                cur_winner is None
                                or not cur_winner.healthy
                                or (
                                    cur_winner is prev_active_backend
                                    and cur_winner.health_epoch != prev_active_epoch
                                )
                            )
                        )
                        if (
                            reclaim_due(fleet, fleet.inflight.get(job_id, 0), deadline, now) is None
                            or early_successor_lost
                        ):
                            _rollback_or_clear(cur_backend, cur_dir, cur_end, cur_id, False)
                            await save_relay_jobs(fleet)
                            if _supervisor_lock_retired(fleet):
                                return
                            (
                                cur_backend,
                                cur_dir,
                                cur_end,
                                cur_id,
                                post_rb_changed,
                                post_rb_replaced,
                                _post_rb_unreadable,
                            ) = await _check_live_identity_async()
                            if not _supervisor_lock_retired(fleet) and post_rb_changed:
                                _rollback_or_clear(
                                    cur_backend,
                                    cur_dir,
                                    cur_end,
                                    cur_id,
                                    post_rb_changed,
                                    post_rb_replaced,
                                )
                            continue
                quit_args = ("quit", run_dir, live_run_id or "--no-run-id")
                try:
                    code, out = await run_serve_sh(fleet, *quit_args)
                except BaseException as exc:
                    if not _supervisor_lock_retired(fleet):
                        (
                            cur_backend,
                            cur_dir,
                            cur_end,
                            cur_id,
                            identity_changed,
                            run_replaced,
                            _identity_unreadable,
                        ) = (
                            await _check_live_identity_async()
                            if isinstance(exc, Exception)
                            else _check_live_identity_in_memory()
                        )
                        if identity_changed or not was_quitting:
                            _rollback_or_clear(
                                cur_backend,
                                cur_dir,
                                cur_end,
                                cur_id,
                                identity_changed,
                                run_replaced,
                            )
                            if isinstance(exc, Exception):
                                save_cancelled = False
                                try:
                                    await save_relay_jobs(fleet)
                                except BaseException as save_exc:
                                    save_cancelled = not isinstance(save_exc, Exception)
                                    raise
                                finally:
                                    if not _supervisor_lock_retired(fleet):
                                        (
                                            cur_backend,
                                            cur_dir,
                                            cur_end,
                                            cur_id,
                                            identity_changed,
                                            run_replaced,
                                            _identity_unreadable,
                                        ) = (
                                            _check_live_identity_in_memory()
                                            if save_cancelled
                                            else await _check_live_identity_async()
                                        )
                                        if not _supervisor_lock_retired(fleet) and identity_changed:
                                            _rollback_or_clear(
                                                cur_backend,
                                                cur_dir,
                                                cur_end,
                                                cur_id,
                                                identity_changed,
                                                run_replaced,
                                            )
                    raise
                if _supervisor_lock_retired(fleet):
                    return
                (
                    cur_backend,
                    cur_dir,
                    cur_end,
                    cur_id,
                    identity_changed,
                    run_replaced,
                    identity_unreadable,
                ) = await _check_live_identity_async()
                if _supervisor_lock_retired(fleet):
                    return
                if code != 0 and (identity_changed or not was_quitting):
                    _rollback_or_clear(
                        cur_backend, cur_dir, cur_end, cur_id, identity_changed, run_replaced
                    )
                    post_save_changed = False
                    save_cancelled = False
                    try:
                        await save_relay_jobs(fleet)
                    except BaseException as save_exc:
                        save_cancelled = not isinstance(save_exc, Exception)
                        raise
                    finally:
                        if not _supervisor_lock_retired(fleet):
                            (
                                cur_backend,
                                cur_dir,
                                cur_end,
                                cur_id,
                                post_save_changed,
                                post_save_replaced,
                                _post_save_unreadable,
                            ) = (
                                _check_live_identity_in_memory()
                                if save_cancelled
                                else await _check_live_identity_async()
                            )
                            if not _supervisor_lock_retired(fleet) and post_save_changed:
                                _rollback_or_clear(
                                    cur_backend,
                                    cur_dir,
                                    cur_end,
                                    cur_id,
                                    post_save_changed,
                                    post_save_replaced,
                                )
                    if _supervisor_lock_retired(fleet):
                        return
                    if identity_changed or post_save_changed:
                        continue
                elif identity_changed and not identity_unreadable and cur_backend is not None:
                    _rollback_or_clear(
                        cur_backend, cur_dir, cur_end, cur_id, identity_changed, run_replaced
                    )
                    continue
                expected_deadline = (
                    prev_deadline if (code != 0 and not was_quitting) else clamped_deadline
                )
                if (
                    fleet.draining.get(job_id) != expected_deadline
                    or job_id == fleet.active
                    or job_id not in fleet.backends
                ):
                    if job_id == fleet.active or fleet.draining.get(job_id) is None:
                        clear_quitting_state(fleet, job_id, clear_draining=False)
                    continue
                if code != 0:
                    LOG.error("%squit %s failed (rc=%s): %s", tag, job_id, code, out)
            finally:
                gate.leave()
        else:
            LOG.warning("%sskipping quit for %s: no trusted run_dir", tag, job_id)
        delay = min(300.0, 30.0 * (2 ** min(attempts, 10)))
        reclaim_retry[job_id] = (attempts + 1, now + delay)
