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
"""Backend registry, multi-pool fleet model, and cross-process supervisor lock."""

import argparse
import asyncio
import collections
import fcntl
import glob
import json
import os
import re
import time

from .protocol import DEFAULT_POOL, LAST_RESORT_MIN_REMAINING, LOG, finite_float, fmt_time
from .router import DEFAULT_KEY_SOURCES, PolicyDir, Router, known_policies


class Backend:
    """One serving job, as seen through its registration file."""

    def __init__(self, record, pool=DEFAULT_POOL):
        self.job_id = str(record["job_id"])
        # Which pool's directory it registered in, and so which fleet config
        # supervises it. Decided by the directory, never by anything the record
        # says about itself: a record that could name its own pool could hand
        # its lifecycle to another fleet's supervisor. Routing never reads it.
        self.pool = pool
        self.url = record["url"].rstrip("/")
        self.run_dir = record.get("run_dir", "")
        raw_run_id = record.get("run_id")
        self.run_id = raw_run_id.strip() if isinstance(raw_run_id, str) else ""
        self.manual = bool(record.get("manual"))
        self.state = record.get("state", "")
        self.end_time = finite_float(record.get("end_time"), "end_time")
        self.heartbeat = finite_float(record.get("heartbeat"), "heartbeat")
        self.healthy = False
        self.timeouts = 0  # consecutive probe timeouts
        self.healthy_since = 0.0
        # Timestamps of recent connection refusals on REAL requests, which is
        # the same evidence probe() acts on ("dead") arriving from a much
        # denser sampler. The probe asks once every few seconds; traffic asks
        # hundreds of times. When a backend died here the request stream
        # reported 192 refusals inside one minute while the probe had taken
        # about seven samples, and every one of those 192 was a 502 somebody
        # had to retry.
        self.refusals = []
        # Probing resolves the URL once; every request reuses host/port.
        match = re.match(r"^http://([^:/]+):(\d+)$", self.url)
        if not match:
            raise ValueError("unusable url %r" % self.url)
        self.host = match.group(1)
        self.port = int(match.group(2))

    def refresh(self, record):
        """Take every mutable field, not just state and heartbeat.

        A registration file is rewritten as the job learns about itself. Two
        fields in particular arrive late, so latching the first value read is
        not enough: `end_time`, absent until the job resolves its wall clock -
        and `end_time == 0` makes the supervisor skip relay entirely, so the
        fleet would expire with no successor queued, which is the one failure
        the relay exists to prevent. And `url`, which changes when a failed
        successor is restarted in place and binds a different port, leaving the
        gateway proxying a dead address while a fresh heartbeat keeps the entry
        from ever being retired.
        """
        self.state = record.get("state", self.state)
        self.heartbeat = finite_float(record.get("heartbeat"), "heartbeat")
        raw_run_id = record.get("run_id")
        new_run_id = raw_run_id.strip() if isinstance(raw_run_id, str) else ""
        new_run_dir = record.get("run_dir", self.run_dir)
        run_replaced = bool(
            new_run_id != self.run_id
            or (self.run_dir and new_run_dir and new_run_dir != self.run_dir)
        )
        raw_end = record.get("end_time")
        if run_replaced:
            self.end_time = finite_float(raw_end, "end_time")
        else:
            self.end_time = finite_float(raw_end or self.end_time, "end_time")
        self.run_dir = new_run_dir
        self.run_id = new_run_id
        self.manual = bool(record.get("manual"))
        # Normalised the same way as in __init__, so a rewrite that differs
        # only by a trailing slash does not read as a move.
        url = (record.get("url") or "").rstrip("/")
        if url and url != self.url:
            match = re.match(r"^http://([^:/]+):(\d+)$", url)
            if not match:
                LOG.warning("ignoring unusable url %r for %s", url, self.job_id)
            else:
                LOG.info("%s moved from %s to %s", self.job_id, self.url, url)
                self.url = url
                self.host = match.group(1)
                self.port = int(match.group(2))


# ---------------------------------------------------------------------------
# Pools: fleet directories beyond --fleet-dir
# ---------------------------------------------------------------------------
PoolSpec = collections.namedtuple("PoolSpec", "name fleet_dir fleet_config")

# The name tags log lines, keys the status report, and is what an HTTP
# registration says to land in a pool's directory, so it gets the same
# whitelist a job id does.
_POOL_NAME = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")


def parse_pool_spec(text):
    """`NAME=FLEET_DIR[,FLEET_CONFIG]` as a PoolSpec. Raises ValueError.

    FLEET_CONFIG is kept exactly as written, like --fleet-config: it is handed
    to fleetctl, which may run on another host where this one's idea of a
    relative path means nothing.
    """
    text = (text or "").strip()
    name, sep, rest = text.partition("=")
    name = name.strip()
    if not sep or not name:
        raise ValueError("pool spec %r is not NAME=FLEET_DIR[,FLEET_CONFIG]" % text)
    if not _POOL_NAME.match(name):
        raise ValueError(
            "pool name %r must be 1-64 chars of [A-Za-z0-9._-] and start alphanumeric" % name
        )
    if name == DEFAULT_POOL:
        raise ValueError("pool name %r is reserved for --fleet-dir" % name)
    items = [item.strip() for item in rest.split(",")]
    if not items[0]:
        raise ValueError("pool %s names no fleet directory" % name)
    if len(items) > 2:
        raise ValueError("pool %s: %r has more than NAME=FLEET_DIR[,FLEET_CONFIG]" % (name, text))
    fleet_config = items[1] if len(items) == 2 else ""
    if len(items) == 2 and not fleet_config:
        raise ValueError("pool %s: empty fleet config in %r" % (name, text))
    return PoolSpec(name, os.path.abspath(items[0]), fleet_config)


def read_pools_file(path):
    """Pool specs from a file, one per line, `#` comments. [] if there is no file.

    Any other failure raises, deliberately: a gateway that started without a
    pool it was told about would silently drop that pool's backends -- out of
    routing, and out of supervision. Refusing to start is safe -- a handover
    successor that exits is aborted, and its predecessor keeps serving.
    """
    try:
        with open(path) as handle:
            lines = handle.read().splitlines()
    except FileNotFoundError:
        return []
    specs = []
    for number, line in enumerate(lines, 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            specs.append(parse_pool_spec(line))
        except ValueError as exc:
            raise ValueError("%s:%d: %s" % (path, number, exc)) from None
    return specs


def combine_pools(flags, from_file, default_fleet_dir):
    """The configured pools, checked as a set. Raises ValueError.

    A pool may be stated both by flag and in the file -- the usual way to move
    one from the file a live gateway picked it up from into the job script for
    its next start -- but only if both say the same thing.
    """
    pools = collections.OrderedDict()
    for spec in list(flags) + list(from_file):
        known = pools.get(spec.name)
        if known is not None and known != spec:
            raise ValueError(
                "pool %s is defined twice, differently: %s / %s" % (spec.name, known, spec)
            )
        pools[spec.name] = spec
    owners = {os.path.abspath(default_fleet_dir): DEFAULT_POOL}
    for spec in pools.values():
        # One directory, one pool: a backend's pool is read off the directory
        # its registration is in, so a shared one would make it both.
        if spec.fleet_dir in owners:
            raise ValueError(
                "pool %s shares fleet dir %s with pool %s"
                % (spec.name, spec.fleet_dir, owners[spec.fleet_dir])
            )
        owners[spec.fleet_dir] = spec.name
    return list(pools.values())


class Pool:
    """An extra pool: its configuration, and the lifecycle state kept per pool.

    The state attributes have the names and meanings of the Fleet attributes
    the default pool has always kept them in. PoolView relies on that to run
    one lifecycle implementation over either. None of it is routing state:
    new conversations are placed across every directory, and only the Router
    keeps a placed conversation inside its pool.
    """

    def __init__(self, spec):
        self.name = spec.name
        self.fleet_dir = spec.fleet_dir
        self.fleet_config = spec.fleet_config
        self.active = None
        self.pending = None
        self.ever_active = False
        self.stopped = False
        self.last_submit = 0.0
        self.seen_running = set()
        self.superseded = set()
        self.draining = {}
        self.quitting = set()
        self.quitting_at = {}
        self.quitting_meta = {}
        self._synced_quitting = {}
        self.reclaim_retry = {}
        self.relaying = {}
        self.relay_jobs = {}
        self.lost = {}
        self.recovered = {}
        self.last_recovery = 0.0


def pool_tag(fleet):
    """Log-line prefix naming the pool a lifecycle message is about.

    Empty for the default pool -- and for anything that predates pools, which
    is what the getattr is for -- so its lines read exactly as they always did.
    """
    return getattr(fleet, "pool_tag", "")


def extra_pool(backend):
    """The pool a backend registered in, for a log line -- None for the default."""
    return None if backend.pool == DEFAULT_POOL else backend.pool


def decode_json_object(data):
    """A request body as a dict, or None for anything that is not a JSON object."""
    if not data:
        return None
    try:
        payload = json.loads(data)
    except (ValueError, RecursionError):
        return None
    return payload if isinstance(payload, dict) else None


def unpack_quitting_meta(meta):
    """Normalize quitting_meta into `(run_dir, end_time, run_id)`."""
    if not meta:
        return "", 0.0, ""
    saved_run_dir = meta[0] if len(meta) >= 1 and isinstance(meta[0], str) else ""
    saved_end_time = meta[1] if len(meta) >= 2 else 0.0
    saved_run_id = meta[2].strip() if len(meta) >= 3 and isinstance(meta[2], str) else ""
    return saved_run_dir, saved_end_time, saved_run_id


def is_same_quitting_run(meta, backend=None, *, run_dir=None, end_time=None, run_id=None):
    """Return False when a candidate run under the same job_id is clearly a new run."""
    if not meta:
        return True
    if run_dir is None and backend is not None:
        run_dir = backend.run_dir
    if end_time is None and backend is not None:
        end_time = backend.end_time
    if run_id is None and backend is not None:
        run_id = getattr(backend, "run_id", "")
    run_id = run_id.strip() if isinstance(run_id, str) else ""
    saved_run_dir, saved_end_time, saved_run_id = unpack_quitting_meta(meta)
    if saved_run_id and run_id:
        return run_id == saved_run_id
    if saved_run_id and not run_id:
        return False
    if saved_run_dir and run_dir and run_dir != saved_run_dir:
        return False
    if saved_end_time > 0 and end_time is not None and end_time > saved_end_time:
        return False
    return True


def is_same_live_run(prev_meta, backend=None, *, run_dir=None, end_time=None, run_id=None):
    """Return False when a live backend's identity changed (including legacy <-> run_id transitions)."""
    if not prev_meta:
        return True
    if run_dir is None and backend is not None:
        run_dir = backend.run_dir
    if end_time is None and backend is not None:
        end_time = backend.end_time
    if run_id is None and backend is not None:
        run_id = getattr(backend, "run_id", "")
    run_id = run_id.strip() if isinstance(run_id, str) else ""
    saved_run_dir, saved_end_time, saved_run_id = unpack_quitting_meta(prev_meta)
    if saved_run_id != run_id:
        return False
    if saved_run_dir and run_dir and run_dir != saved_run_dir:
        return False
    if saved_end_time > 0 and end_time is not None and end_time > saved_end_time:
        return False
    return True


def clear_quitting_state(state, job_id, *, clear_draining=True):
    """Remove per-job quitting metadata (and optionally draining/superseded/retry state)."""
    if clear_draining:
        state.draining.pop(job_id, None)
        state.reclaim_retry.pop(job_id, None)
        if hasattr(state, "superseded"):
            state.superseded.discard(job_id)
    state.quitting.discard(job_id)
    state.quitting_at.pop(job_id, None)
    if hasattr(state, "quitting_meta"):
        state.quitting_meta.pop(job_id, None)
    if hasattr(state, "_synced_quitting"):
        state._synced_quitting.pop(job_id, None)


class Fleet:
    """Everything the request path and the supervisor share."""

    def __init__(self, args):
        self.args = args
        self.backends = {}  # job_id -> Backend
        self.active = None  # job_id currently taking new requests
        self.draining = {}  # job_id -> reclaim deadline (unix ts)
        self.quitting = set()  # job_ids already sent `serve.sh quit` (rc=0)
        self.quitting_at = {}  # job_id -> unix ts when quit state was recorded
        self.quitting_meta = {}  # job_id -> (run_dir, end_time, run_id) of the quitting run
        self._synced_quitting = {}  # job_id -> prior local drain deadline (or None)
        self.reclaim_retry = {}  # job_id -> (attempts, next_retry_ts)
        # A default dict on purpose. Requests outlive their backend's entry --
        # discovery can retire a job while its streams are still draining -- and
        # the release below runs in a finally that also closes the client
        # socket. A KeyError there would leak the connection, so counting must
        # not be able to raise.
        self.inflight = collections.defaultdict(int)
        self.users = set()
        self.users_mtime = 0.0
        # (job_id, submitted_at), retained through registration until healthy.
        self.pending = None
        self.ever_active = False  # distinguish recovery from initial startup
        # Set by stop_server, cleared by start_server. Separate from
        # ever_active because elect() overwrites that one.
        self.stopped = False
        self.last_submit = 0.0
        self.seen_running = set()
        # Replaced, but not yet cleared for reclaim: draining ends in a `quit`,
        # so it waits until the successor has proven itself.
        self.superseded = set()
        # instance label -> when its successor was last submitted. Per label so
        # that one instance rolling never delays another.
        self.relaying = {}
        # instance label -> (job id, submitted at) of the successor the relay
        # submitted and has not yet seen register. Kept on disk as well
        # (relay_jobs.json), so a gateway handed over mid-relay knows the job
        # is already on its way. See relay_per_instance.
        self.relay_jobs = {}
        # job_id -> (restarts attempted, last attempt). Kept on the fleet
        # rather than the Backend so a job that re-registers cannot reset its
        # own budget by being rediscovered.
        self.revived = {}
        # job_id -> (run_dir, retired_at) for backends that left the table.
        # revive_dead_backends cannot see these: a preempted deployment takes
        # its controller with it, and the controller is what deletes the
        # registration. Recovery therefore needs its own record of what used
        # to be here, kept until the job is confirmed gone from the scheduler
        # or the instance comes back.
        self.lost = {}
        # job_id -> (recoveries attempted, last attempt), same reasoning as
        # `revived`: a job that reappears and vanishes again must not get a
        # fresh budget just for having been rediscovered.
        self.recovered = {}
        self.last_recovery = 0.0
        # Extra pools -- fleet directories beyond --fleet-dir -- in the order
        # configured. The default pool is not in here: its lifecycle state is
        # this object's own attributes above, exactly as before pools existed,
        # and each Pool carries the same attributes for itself.
        self.pools = collections.OrderedDict(
            (spec.name, Pool(spec)) for spec in getattr(args, "pools", None) or ()
        )
        # The default pool's log prefix. A PoolView carries its own.
        self.pool_tag = ""
        # (job id, pool) pairs already reported as registered in two pools, so
        # a stray copy of a registration says so once rather than every sweep.
        self._collisions = set()
        # Lifecycle authority, which is not routing authority: during a handover
        # two gateways both route, and only the one holding this may act on the
        # fleet. It lives here rather than in main_async because "everything the
        # request path and the supervisor share" is what this class is, and both
        # halves need to be able to ask whether this process is the supervisor.
        # Nothing is opened until the first acquire, so building a Fleet still
        # touches no files.
        self.supervisor_lock = SupervisorLock(
            getattr(args, "supervisor_lock", None)
            or os.path.join(args.fleet_dir, ".supervisor.lock")
        )
        self.started = time.time()
        # job id -> [(host, port), ...] to copy that backend's requests to.
        # A target is not a fleet member and never becomes one: it is not
        # discovered, not probed, not routed to, and its answers are read only
        # to be thrown away. The point is to put a real workload in front of a
        # server whose behaviour is being compared, without that server being
        # able to affect the answer any caller receives. Several targets per
        # backend, because the comparison is usually between candidates -- two
        # builds shadowing one live instance -- and running them one at a time
        # is comparing against different traffic.
        self.mirror_stats = collections.Counter()
        # The same counters, split by target. With one target the totals were
        # the story; with two, "failed: 50" does not say which one, and the
        # answer decides whether an experiment's numbers are worth keeping.
        self.mirror_target_stats = collections.defaultdict(collections.Counter)
        # Consecutive failures per target. A mirror is added to measure
        # something and then forgotten about; without this, a target that goes
        # away leaves the gateway attempting a connection per request for as
        # long as nobody notices, and the only trace is a counter nobody is
        # watching. Reset by the first copy that succeeds.
        self.mirror_misses = collections.Counter()
        # Bounds the copies, because they are the half of this that can hurt.
        # A mirror target that stops reading would otherwise accumulate one
        # pending connection per request until the gateway runs out of them,
        # and the traffic being mirrored is the traffic that matters.
        self.mirror_slots = asyncio.Semaphore(max(1, getattr(args, "mirror_concurrency", 64)))
        self.router = Router(
            args.sticky_ttl,
            args.sticky_capacity,
            policy=args.route_policy,
            state_path=args.router_state,
            key_sources=args.key_sources or DEFAULT_KEY_SOURCES,
            pool_affinity=getattr(args, "pool_affinity", True),
            move_rate=getattr(args, "handover_move_rate", 0.0),
        )
        # Loaded before the saved state is restored, so a policy that came from
        # a file is a legitimate thing to have been using before the restart.
        # Otherwise every rotation would silently demote a custom policy back
        # to the default, which is the sort of thing nobody notices until the
        # placement they tuned for stops happening.
        policy_dir = getattr(args, "policy_dir", None)
        self.router.policies = PolicyDir(policy_dir) if policy_dir else None
        if self.router.policies is not None:
            self.router.policies.reload()
        self.router.load()
        # A predecessor may have served a pool this process does not (a
        # drop_pools handover, or a line taken out of the pools file). Its
        # conversations' pool is forgotten here, or each of them would be held
        # for a pool that never gets a backend again (Router.forget_pools).
        forgotten = self.router.forget_pools(self.pool_names())
        if forgotten:
            LOG.info(
                "forgot the pool of %d conversation(s) placed in pool(s) this gateway does not "
                "serve: %s",
                sum(forgotten.values()),
                ", ".join("%s=%d" % item for item in sorted(forgotten.items())),
            )
        if getattr(args, "route_policy", "least_conversations") not in known_policies(self.router):
            LOG.warning(
                "--route-policy %r is not a built-in and no such file is in "
                "--policy-dir; placement will use least_conversations until "
                "it appears",
                getattr(args, "route_policy", None),
            )

    # -- users ------------------------------------------------------------
    def reload_users(self):
        path = self.args.users
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            if self.users:
                LOG.warning(
                    "users file disappeared: %s (keeping %d entries)", path, len(self.users)
                )
            return
        if mtime == self.users_mtime:
            return
        names = set()
        with open(path) as handle:
            for line in handle:
                line = line.split("#", 1)[0].strip()
                if line:
                    names.add(line)
        self.users_mtime = mtime
        if names != self.users:
            LOG.info("users reloaded: %d entries", len(names))
        self.users = names

    # -- discovery --------------------------------------------------------
    def read_registrations(self):
        """Read the registration directory. Blocking, and nothing else.

        Split out of discover() so the caller can put it on a thread: the
        directory lives on the shared filesystem every serving job writes to,
        and at 46 backends one sweep costs ~45 ms there against ~1 ms locally.
        Spent on the event loop that is 45 ms of added tail latency on every
        stream in flight. Only the reads move -- applying the result stays on
        the loop, because the backend table is read by the request path and a
        dict that changes size mid-iteration raises.

        Every pool's directory, the default first: (path, record, pool).
        """
        records = []
        for pool, fleet_dir in self.pool_dirs():
            for path in glob.glob(os.path.join(fleet_dir, "*.json")):
                try:
                    with open(path) as handle:
                        records.append((path, json.load(handle), pool))
                except (OSError, ValueError):
                    # Mid-rename or truncated. The writer replaces the file
                    # atomically, so the next sweep gets a whole one. Stay
                    # quiet: this is expected and would otherwise log on
                    # every sweep.
                    continue
        return records

    # -- pools ------------------------------------------------------------
    def pool_names(self):
        return [DEFAULT_POOL] + list(self.pools)

    def pool_dirs(self):
        """(pool, fleet dir) for every pool, the default first."""
        return [(DEFAULT_POOL, self.args.fleet_dir)] + [
            (pool.name, pool.fleet_dir) for pool in self.pools.values()
        ]

    def pool_dir(self, name):
        return self.args.fleet_dir if name == DEFAULT_POOL else self.pools[name].fleet_dir

    def known_pool(self, name):
        return name == DEFAULT_POOL or name in self.pools

    def state_for(self, name):
        """Where a pool's lifecycle state lives: an extra pool's own, or here."""
        return self if name == DEFAULT_POOL else self.pools.get(name, self)

    @staticmethod
    def tag_for(name):
        return "" if name == DEFAULT_POOL else "[%s] " % name

    def view(self, name):
        return PoolView(self, name)

    def lifecycle_view(self):
        """What the default pool's lifecycle endpoints act on.

        The Fleet itself while it is the only pool, which is exactly what they
        always acted on; with extra pools, the default pool's view, so that
        stop_server cannot release jobs another pool's fleet config owns.
        """
        return self.view(DEFAULT_POOL) if self.pools else self

    def supervised_views(self):
        """Every pool that lifecycle actions may touch.

        The default pool always, and each extra pool with a fleet config --
        the only thing that may act on that pool's jobs.
        """
        return [self.view(DEFAULT_POOL)] + [
            self.view(pool.name) for pool in self.pools.values() if pool.fleet_config
        ]

    def pool_actives(self):
        return [(DEFAULT_POOL, self.active)] + [
            (pool.name, pool.active) for pool in self.pools.values()
        ]

    def overall_active(self):
        """The backend one election over every pool would pick.

        Each pool elects its own `active` for its lifecycle -- whose successor
        supersedes whom is a question inside one fleet. Routing is one pool, so
        what /health reports is the longest-lived of those winners, which is
        exactly what a single election over every backend picks. With no extra
        pool it is simply `active`.
        """
        if not self.pools:
            return self.active
        winners = [job for _, job in self.pool_actives() if job in self.backends]
        if not winners:
            return None
        return max(winners, key=lambda job: self.backends[job].end_time)

    def pool_report(self, accepting, conversations):
        """Per-pool counts for /_gateway/fleet."""
        report = {}
        for name in self.pool_names():
            pool = self.pools.get(name)
            members = {j: b for j, b in self.backends.items() if b.pool == name}
            report[name] = {
                "fleet_dir": pool.fleet_dir if pool else self.args.fleet_dir,
                "fleet_config": (
                    pool.fleet_config if pool else getattr(self.args, "fleet_config", "")
                )
                or None,
                # The default pool is always supervised; recovery inside it
                # still needs --fleet-config, as it always has.
                "supervised": bool(pool.fleet_config) if pool else True,
                "active": pool.active if pool else self.active,
                "backends": len(members),
                "healthy": sum(1 for b in members.values() if b.healthy),
                "accepting": sorted(j for j in members if j in accepting),
                "serving": sorted(j for j, b in members.items() if b.healthy),
                "inflight": sum(self.inflight.get(j, 0) for j in members),
                "conversations": sum(conversations.get(j, 0) for j in members),
            }
        return report

    def discover(self, records=None, stale_after=None):
        """Rebuild the backend table from the registration directory.

        Each serving job owns exactly one file named after its scheduler job id,
        so there is never more than one writer per file and the gateway never
        has to coordinate with anybody. The union is just the directory listing.

        `records` is what read_registrations() returned, for callers that did
        the reads elsewhere; omitting it reads them here, which is what the
        synchronous start-up path and the tests want. `stale_after` overrides
        --stale-after for this sweep (the start-up sweep, see main_async).
        """
        now = time.time()
        stale_after = self.args.stale_after if stale_after is None else stale_after
        seen = set()
        if records is None:
            records = self.read_registrations()
        for item in records:
            path, record = item[0], item[1]
            pool = item[2] if len(item) > 2 else DEFAULT_POOL
            # A registration has to be a JSON object. Valid JSON that is not one
            # (a bare array, string or number) would otherwise reach .get() and
            # raise AttributeError, which is not a coercion error and escapes
            # the guard below -- aborting the sweep before the retirement pass.
            if not isinstance(record, dict):
                LOG.warning("ignoring %s: registration is not a JSON object", path)
                continue
            try:
                job_id = str(record.get("job_id", ""))
                heartbeat = finite_float(record.get("heartbeat"), "heartbeat")
            except (ValueError, TypeError) as exc:
                # One unusable field must not cost every other backend its
                # sweep, so the failure stays local to this file.
                LOG.warning("ignoring %s: %s", path, exc)
                continue
            if not job_id:
                continue
            known = self.backends.get(job_id)
            if known is not None and known.pool != pool:
                # Job ids are unique per scheduler, so this is a registration
                # copied or misdirected into a second pool's directory. The
                # pool that has the backend keeps it: flapping between two
                # would hand its lifecycle to each pool's supervisor in turn.
                if (job_id, pool) not in self._collisions:
                    self._collisions.add((job_id, pool))
                    LOG.warning(
                        "ignoring %s: job %s is already registered in pool %s",
                        path,
                        job_id,
                        known.pool,
                    )
                continue
            if record.get("manual") and job_id in self.backends:
                # Nothing writes heartbeats for a backend registered by hand,
                # so the staleness rule below would retire it the moment it
                # first went unhealthy -- and then never re-add it, because
                # the re-add path also refuses a stale record. The probe is
                # already the authority on whether a backend can serve; for
                # these it is the only authority.
                pass
            elif now - heartbeat > stale_after:
                # A stale heartbeat is a hint, not a verdict. The file lives on
                # a shared filesystem that every serving job writes to, so one
                # stall there makes every backend look stale in the same sweep
                # -- and that is exactly what happened under load: all four went
                # `gone: no heartbeat for 30s` together and all four came back
                # five seconds later, having answered /health throughout. The
                # gateway served 503 to 43 requests for a fleet that was fine.
                #
                # The probe is the authority on whether a backend can serve, so
                # a backend that is still passing it keeps its place. One that
                # is not gets retired as before, and a backend whose file is
                # gone entirely never reaches this branch.
                existing = self.backends.get(job_id)
                if existing is None or not existing.healthy:
                    continue
                LOG.debug(
                    "%s heartbeat is %ds stale but it is still passing probes; keeping",
                    job_id,
                    int(now - heartbeat),
                )
            seen.add(job_id)
            prev_identity = None
            if job_id in self.backends:
                prev_backend = self.backends[job_id]
                prev_identity = (prev_backend.run_dir, prev_backend.end_time, prev_backend.run_id)
                try:
                    prev_backend.refresh(record)
                except (ValueError, TypeError, AttributeError) as exc:
                    # Same exposure as construction: keep a bad rewrite local to
                    # its own file and hold the last good view of the backend.
                    LOG.warning("ignoring refresh from %s: %s", path, exc)
            else:
                try:
                    self.backends[job_id] = Backend(record, pool)
                # AttributeError covers a non-string url, which reaches
                # .rstrip() in __init__. One unusable record must cost only
                # itself, never the rest of the sweep.
                except (KeyError, ValueError, TypeError, AttributeError) as exc:
                    LOG.warning("ignoring %s: %s", path, exc)
                    continue
                self.inflight.setdefault(job_id, 0)
                # It came back on its own -- SLURM requeued it, or an operator
                # brought it up. Either way nothing needs recovering.
                self.state_for(pool).lost.pop(job_id, None)
                LOG.info(
                    "%sbackend appeared: %s at %s (ends %s)",
                    self.tag_for(pool),
                    job_id,
                    self.backends[job_id].url,
                    fmt_time(self.backends[job_id].end_time),
                )
            state = self.state_for(pool)
            cur_backend = self.backends[job_id]
            if prev_identity is not None and not is_same_live_run(prev_identity, cur_backend):
                state.superseded.discard(job_id)
                if (
                    job_id in state.draining
                    or job_id in state.quitting
                    or job_id in state.reclaim_retry
                ):
                    clear_quitting_state(state, job_id)
            elif job_id in state.quitting and not is_same_quitting_run(
                state.quitting_meta.get(job_id), cur_backend
            ):
                clear_quitting_state(state, job_id)

        for job_id in [j for j in self.backends if j not in seen]:
            backend = self.backends[job_id]
            # Each pool's own records: recovering this one is its pool's
            # business, under that pool's fleet config.
            state = self.state_for(backend.pool)
            LOG.info(
                "%sbackend gone: %s (no heartbeat for %ds)",
                self.tag_for(backend.pool),
                job_id,
                self.args.stale_after,
            )
            # Remember it before dropping it. Every way a node is preempted
            # ends here -- SIGTERM and "allocation gone" both delete the
            # registration through clear_fleet, and SIGKILL leaves one that
            # goes stale -- so this is the single place that sees all three,
            # and the only place still holding the run_dir.
            state.lost.setdefault(job_id, (backend.run_dir, now))
            self.backends.pop(job_id, None)
            if job_id not in state.quitting:
                state.draining.pop(job_id, None)
                state.reclaim_retry.pop(job_id, None)
            state.superseded.discard(job_id)
            # Keep the counter while anything is still streaming off this
            # backend; a later sweep collects it once the count reaches zero.
            if not self.inflight.get(job_id):
                self.inflight.pop(job_id, None)

        # Discovery, probing and supervision run on independent timers, so
        # retiring a backend has to clear the pointer to it here rather than
        # waiting for the next election. Otherwise `active` names a job that is
        # no longer in the table, and everything that dereferences it raises.
        if self.active is not None and self.active not in self.backends:
            LOG.warning("active backend %s retired; serving 503", self.active)
            self.active = None
        for pool in self.pools.values():
            if pool.active is not None and pool.active not in self.backends:
                LOG.warning("[%s] active backend %s retired; serving 503", pool.name, pool.active)
                pool.active = None

    # -- routable sets ----------------------------------------------------
    def serving(self):
        """Every backend that can still answer, including ones being drained.

        A conversation pinned to a draining backend keeps going there. Moving
        it would throw away the KV cache the pin exists to preserve. That holds
        only while the backend can still finish what it is sent, which
        expiring() bounds. Backends already told to quit are excluded so
        neither manual pins nor last-backend fallback keep sending requests to
        a shutting-down server.
        """
        return {
            j
            for j, b in self.backends.items()
            if b.healthy and j not in self.state_for(b.pool).quitting
        }

    def last_resort(self):
        """Backends that may still continue a conversation already placed in their pool.

        The ones `accepting` leaves out only for being within the
        new-conversation margin: healthy, not paused by hand, not draining,
        and more than LAST_RESORT_MIN_REMAINING from their end. Router.route
        offers them to a conversation whose pool has no accepting backend.
        Returns job_id -> (0, inflight, remaining seconds), like `accepting`.
        """
        now = time.time()
        offered = {}
        for job_id, backend in self.backends.items():
            if not backend.healthy or job_id in self.router.paused:
                continue
            if job_id in self.state_for(backend.pool).draining:
                continue
            remaining = backend.end_time - now if backend.end_time else 0.0
            if backend.end_time and remaining < LAST_RESORT_MIN_REMAINING:
                continue
            offered[job_id] = (0, self.inflight.get(job_id, 0), remaining)
        return offered

    def expiring(self, now=None):
        """Serving backends that will be gone before one more request could finish.

        "Gone" is the earlier of the wall clock and, while the backend drains,
        its reclaim deadline: the supervisor quits a drained backend at that
        deadline whatever is still running on it. "One more request" is
        --request-margin.

        This is the bound on the promise in serving(). Pins kept every
        conversation on a draining backend until the end, and an agent session
        outlasts any drain, so the drain never emptied it: a draining backend (10-14) went
        from 128 requests in flight when its drain began to 115 at the reclaim
        26 minutes later, and the reclaim cut those off. Router.route moves a
        conversation pinned to one of these instead.
        """
        margin = getattr(self.args, "request_margin", 0.0) or 0.0
        if margin <= 0:
            return set()
        now = time.time() if now is None else now
        ending = set()
        for job_id, backend in self.backends.items():
            if not backend.healthy:
                continue
            end = backend.end_time if backend.end_time and backend.end_time > 0 else 0.0
            deadline = self.state_for(backend.pool).draining.get(job_id)
            # A drain without a real deadline (no end time was published) is
            # waited out by the reclaim, so it bounds nothing here either.
            if deadline is not None and deadline > 0:
                end = min(end, deadline) if end else deadline
            if end and end - now < margin:
                ending.add(job_id)
        return ending

    def retiring(self):
        """Serving backends that are being replaced: superseded or draining.

        Their pinned conversations still go there (serving()), and expiring()
        moves them all once the backend is --request-margin from its end. Moving
        them all at once is the problem this answers: every one of them pays a
        cold prefill on the successor in the same few minutes. In production (10-19)
        ~170 long-context sessions with p50 268k-token contexts moved at 22:00:24Z, and
        TTFT on the successor climbed to 15 min before its cache warmed. So
        Router.route moves conversations pinned here a few per minute
        (--handover-move-rate), ahead of the margin.
        """
        out = set()
        for job_id, backend in self.backends.items():
            if not backend.healthy:
                continue
            state = self.state_for(backend.pool)
            if job_id in state.superseded or job_id in state.draining:
                out.add(job_id)
        return out

    @property
    def mirrors(self):
        """Delegated to the router so that --router-state carries it.

        The mirror table is gateway state that a successor has to inherit, and
        the router's state file is exactly the bag of such things; keeping a
        second copy on the Fleet would mean a second thing to remember to
        persist, which is how this one came to be dropped by a handover in the
        first place.
        """
        return self.router.mirrors

    def accepting(self):
        """Backends eligible for a NEW conversation, with their load.

        Returns job_id -> (conversations, inflight) so the router can order
        them without reaching back into the fleet.

        Excluded: anything draining, superseded, or too close to its own end
        time to see a conversation through. That last one is what replaces the
        single-active election -- instead of one backend holding all traffic
        until it is replaced, an ageing backend simply stops being offered new
        work and empties out on its own.

        Every pool's backends alike: a new conversation may go to any pool
        (Router.route keeps an existing one inside its pool). Only the drain
        is read per pool, because each pool's supervisor keeps its own.
        """
        now = time.time()
        horizon = self.args.new_conversation_margin
        eligible = {}
        for job_id, backend in self.backends.items():
            if not backend.healthy:
                continue
            # `superseded` is deliberately not consulted. It means "a
            # longer-lived backend exists", which is a statement about which
            # allocation to reclaim first -- not about whether this one can
            # take work. Excluding it here collapsed a fleet of N healthy
            # instances down to one accepting instance the moment a successor
            # was elected, because every other instance is superseded by
            # definition. Only `draining`, which means "this one is going
            # away", keeps new conversations out.
            if job_id in self.state_for(backend.pool).draining:
                continue
            if job_id in self.router.paused:
                continue
            remaining = backend.end_time - now if backend.end_time else 0.0
            if backend.end_time and remaining < horizon:
                continue
            eligible[job_id] = (0, self.inflight.get(job_id, 0), remaining)
        # Every backend is ageing out at once: rather than serve 503, offer the
        # longest-lived one. A conversation started here may be cut short, which
        # is strictly better than refusing to start it.
        if not eligible:
            # A hand-set pause or active drain is an instruction, so both
            # survive this fallback; ageing out is not, so it does not.
            healthy = [
                j
                for j, b in self.backends.items()
                if b.healthy
                and j not in self.router.paused
                and j not in self.state_for(b.pool).draining
            ]
            if healthy:
                best = max(healthy, key=lambda j: self.backends[j].end_time)
                eligible[best] = (0, self.inflight.get(best, 0), self.backends[best].end_time - now)
        return eligible

    # -- election ---------------------------------------------------------
    def elect(self):
        """Run the election in every pool, each over its own backends only.

        The election is lifecycle state, not routing: it decides which job
        supersedes which, and so what a pool's supervisor drains and quits.
        One election across pools would let a K3 job that outlives every GLM
        job become GLM's `active` -- and mark GLM's own active superseded,
        which ends in a drain and a `quit`.
        """
        if not getattr(self, "pools", None):
            return self._elect_one()
        for name in self.pool_names():
            self.view(name)._elect_one()

    def _elect_one(self):
        """Pick the healthy backend that will live the longest.

        Choosing by end time is what makes relay work without anybody
        orchestrating it: a freshly started job outlives the one it replaces,
        so the moment it passes /health it wins the election on its own.
        """
        tag = pool_tag(self)
        quitting = getattr(self, "quitting", ())
        candidates = [j for j, b in self.backends.items() if b.healthy and j not in quitting]
        if self.pending and self.pending[0] in candidates:
            LOG.info("%ssuccessor %s is healthy", tag, self.pending[0])
            self.pending = None
        winner = max(candidates, key=lambda j: self.backends[j].end_time) if candidates else None
        if winner == self.active:
            return
        previous = self.active
        self.active = winner
        if winner is None:
            LOG.warning("%sno healthy backend; serving 503", tag)
        else:
            self.ever_active = True
            LOG.info("%sactive backend -> %s (%s)", tag, winner, self.backends[winner].url)
            # Won the election back: whatever replaced it is gone or sicker, so
            # it is no longer a candidate for reclaim.
            self.superseded.discard(winner)
            if winner in self.draining:
                self.draining.pop(winner, None)
                self.reclaim_retry.pop(winner, None)
                LOG.info("%scancelled drain of re-elected backend %s", tag, winner)

        # Only a forward handover marks the predecessor. Falling back to an
        # older job after the active backend fails is reversible: the newer job
        # may merely be restarting and must remain eligible to win back routing.
        #
        # And only within one instance. The election ranks every backend by end
        # time, which across a multi-instance fleet says nothing about
        # replacement: i02 submitted an hour after i00 outlives it and would
        # "supersede" it here, though the two serve side by side and neither is
        # replacing anything. Acting on that drained every instance but the
        # longest-lived one, which is why relay had to be switched off
        # fleet-wide. Comparing labels costs nothing in the single-instance
        # case -- consecutive jobs of one instance share a label, so the
        # condition is simply true.
        if winner is not None and previous and previous in self.backends:
            same_instance = instance_label(self.backends[winner].run_dir) == instance_label(
                self.backends[previous].run_dir
            )
            if not same_instance:
                LOG.info(
                    "%s%s outlives %s but is a different instance; neither supersedes the other",
                    tag,
                    winner,
                    previous,
                )
            elif self.backends[winner].end_time > self.backends[previous].end_time:
                self.superseded.add(previous)
                LOG.info("%ssuperseded %s; reclaim held until %s is stable", tag, previous, winner)
            else:
                LOG.warning(
                    "%sfailed back from %s to older backend %s; keeping %s available for recovery",
                    tag,
                    previous,
                    winner,
                    previous,
                )


class PoolView:
    """One pool of the fleet, shaped like the Fleet itself.

    The lifecycle code -- election, revive, recovery, relay, drain, reclaim and
    the start/stop endpoints -- was written against a Fleet, and every line of
    it is right for a single pool. Rather than teach each function about
    pools, each is handed one of these: `backends` holds only this pool's
    members, `args` names this pool's fleet config, and the per-pool state
    lives on the pool. For the default pool that state is the Fleet's own
    attributes, so its supervision reads and writes exactly what it always did.

    `inflight` and `revived` stay shared: both are keyed by job id, and no job
    id is in two pools (discovery refuses the second).
    """

    STATE = (
        "active",
        "pending",
        "ever_active",
        "stopped",
        "last_submit",
        "seen_running",
        "superseded",
        "draining",
        "quitting",
        "quitting_at",
        "quitting_meta",
        "_synced_quitting",
        "reclaim_retry",
        "relaying",
        "relay_jobs",
        "lost",
        "recovered",
        "last_recovery",
    )

    def __init__(self, fleet, name):
        pool = fleet.pools.get(name)
        args = fleet.args
        if pool is not None:
            # A copy, so the pool's fleet config is what run_fleetctl passes
            # and the default pool's stays the default pool's.
            args = argparse.Namespace(**vars(fleet.args))
            args.fleet_dir = pool.fleet_dir
            args.fleet_config = pool.fleet_config
            args.yaml = ""
        set_ = object.__setattr__
        set_(self, "fleet", fleet)
        set_(self, "name", name)
        set_(self, "args", args)
        set_(self, "state", pool if pool is not None else fleet)
        # The single-lineage relay resubmits --yaml, one serve.sh deployment;
        # it is the default pool's alone. An extra pool rolls per instance.
        set_(self, "single_lineage", pool is None)
        set_(self, "pool_tag", fleet.tag_for(name))

    @property
    def backends(self):
        return {j: b for j, b in self.fleet.backends.items() if b.pool == self.name}

    @property
    def inflight(self):
        return self.fleet.inflight

    @property
    def revived(self):
        return self.fleet.revived

    @property
    def supervisor_lock(self):
        return self.fleet.supervisor_lock

    def __getattr__(self, attr):
        if attr in PoolView.STATE:
            return getattr(self.state, attr)
        raise AttributeError("a pool view has no %r" % attr)

    def __setattr__(self, attr, value):
        if attr not in PoolView.STATE:
            raise AttributeError("%r is not per-pool state" % attr)
        setattr(self.state, attr, value)

    # The election, over this pool's backends and this pool's state.
    _elect_one = Fleet._elect_one


# How often a gateway that does not hold the supervisor lock asks for it again.
# Far shorter than --supervisor-interval on purpose: this poll is the entire
# takeover mechanism, so it decides how long the fleet goes unsupervised across
# a handover, and what waits on it is a dead deployment sitting on eight idle
# nodes. It costs one open() and one flock() per second, and only while the
# lock is *not* held -- a gateway that is supervising sweeps at
# --supervisor-interval as before.
SUPERVISOR_LOCK_POLL = 1.0


class SupervisorLock:
    """The exclusive right to take lifecycle actions on the fleet.

    A handover runs two gateways at once and both of them run `supervisor_loop`.
    Nothing that loop does is idempotent: two supervisors would each submit an
    eight-node successor for the same dead instance, or both drop a `restart`
    control file into one run dir and race the controller reading it. So
    `supervise` happens only while this is held. Discovery, probing and routing
    are read-only and deliberately keep running in both processes -- the
    successor has to already have a current fleet view at the moment it is asked
    to take traffic, not start building one then.

    `fcntl.flock`, and deliberately **not** a lease with a TTL or a heartbeat.
    The point of a kernel lock is that the kernel is what releases it: a gateway
    that segfaults, is SIGKILLed, or is torn down with its job drops this the
    instant its last fd closes -- no cleanup path that has to have run, no clock
    that has to be right, no operator deciding whether a record is stale. A TTL
    reintroduces the exact production failure this fleet has already paid for
    once, a state file insisting a controller was alive after it was gone, and
    adds a window where the lease has expired but its holder has not noticed,
    which is precisely the window in which two supervisors act at the same time.
    Handover is same-node by construction, so this never has to mean anything
    across hosts and nothing here leans on the shared filesystem's lock manager.

    The file's *contents* are diagnostics and nothing more: who holds it, where,
    since when -- so a handover that never completes can be read out of a log
    instead of guessed at. They are only ever reported after flock has already
    proved that somebody holds it, and nothing decides anything from them.
    Reading a pid out of this file and acting on it is the same trap as the TTL.
    """

    def __init__(self, path):
        self.path = path
        # The flock lives on the open file description, so the fd and the lock
        # are one fact with one representation. There is no second flag to fall
        # out of sync with the kernel.
        self._fd = None
        # Set once this process has handed supervision over for good (handover
        # step 7). Both gateways poll for the lock a second apart, so without
        # this the one that just stepped down wins about half of those races and
        # takes back the authority it had just given away.
        self.retired = False
        # Last holder reported by acquire(), so a successor waiting minutes for
        # its predecessor logs the name of what it is waiting for once instead
        # of once a second.
        self._reported = None
        # Whether each active `with` block was the thing that took the lock, so
        # a nested one cannot release a lock it did not acquire.
        self._entered = []

    @property
    def held(self):
        return self._fd is not None

    def acquire(self):
        """Take the lock if it is free. Never blocks and never raises.

        Blocking would park the supervisor behind whatever the other gateway is
        doing, which for most of a handover is "still serving traffic". Raising
        would put a traceback in the log every second of a normal takeover.
        """
        if self._fd is not None:
            return True
        if self.retired:
            return False
        try:
            # O_CLOEXEC explicitly, even though CPython has defaulted to
            # non-inheritable fds since 3.4. The successor gateway is spawned by
            # this process, and an inherited fd would carry this lock into it on
            # the same open file description -- so the lock would outlive the
            # death of its holder, which is the one thing the kernel is here to
            # prevent, and the successor would end up blocked on a lock it was
            # itself holding open.
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
        except OSError as exc:
            # Not fatal and not silent: routing is unaffected, but nothing will
            # ever supervise until this works, and that has to be visible.
            LOG.warning("supervisor lock %s cannot be opened: %s", self.path, exc)
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._report_contention(fd)
            os.close(fd)
            return False
        self._fd = fd
        self._reported = None
        LOG.info("supervisor lock acquired: %s by %s; supervising", self.path, self._stamp())
        return True

    def release(self, retire=True):
        """Give the lock up. Idempotent, and never raises.

        Releasing is a stand-down rather than a pause, so `retire` defaults on.
        Every explicit caller is on its way out -- handover step 7, or a
        graceful shutdown -- and both gateways poll for this lock a second
        apart, so a predecessor that released without retiring wins about half
        of those races and takes back the authority it had just handed over.
        That costs more than an untidy log: the successor is the one taking new
        traffic by then, but the predecessor would still be the lock holder, and
        the lock holder is what decides who persists the router state.

        The one release that is not a stand-down is `__exit__`'s, which passes
        retire=False because a `with` block ending is not the process ending.
        """
        if retire:
            self.retired = True
        fd = self._fd
        if fd is None:
            return False
        self._fd = None
        self._reported = None
        try:
            # Clear the record before dropping the lock, never after: after, the
            # thing being wiped would be the *next* holder's record. Empty
            # therefore means "released cleanly" and a leftover record means the
            # holder died still holding it -- which flock has already forgiven,
            # and which is the only difference between the two worth seeing.
            os.ftruncate(fd, 0)
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError as exc:
            LOG.warning("supervisor lock %s: unlock failed: %s (closing anyway)", self.path, exc)
        finally:
            # The close is the release that actually counts: dropping the last
            # fd on the open file description frees the flock whatever went
            # wrong above, and it is the same path the kernel takes on our
            # behalf when the process dies.
            try:
                os.close(fd)
            except OSError:
                pass
        LOG.info(
            "supervisor lock released: %s by pid %d%s",
            self.path,
            os.getpid(),
            "; retired, it will not be taken back" if self.retired else "",
        )
        return True

    def holder(self):
        """How the current holder describes itself, or "" if nobody has said.

        Diagnostics only -- see the class docstring. A caller that needs to know
        whether the lock is free has to ask for the lock, because that is the
        only answer still true by the time it is acted on.
        """
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
            return ""
        try:
            return self._record(fd)
        finally:
            os.close(fd)

    def _stamp(self):
        """Write this process into the lock file and return what it wrote.

        Returned as well as written so the acquire log line and the file say the
        same words: grepping the log for what the lock file contains finds the
        moment it was taken.
        """
        now = time.time()
        record = "pid %d on %s since %s (%d)" % (
            os.getpid(),
            os.uname().nodename,
            fmt_time(now),
            now,
        )
        try:
            os.ftruncate(self._fd, 0)
            os.pwrite(self._fd, record.encode(), 0)
        except OSError as exc:
            # The lock is the flock; this is a label on it. Losing the label
            # costs the next debugging session a clue and costs correctness
            # nothing, so it must not cost us the lock we just took.
            LOG.warning("supervisor lock %s: could not record the holder: %s", self.path, exc)
        return record

    def _report_contention(self, fd):
        """Name the holder, once per holder, at INFO.

        Once per holder rather than once per attempt: this runs every second for
        as long as a successor waits for its predecessor to step down, and a
        handover that is stuck is diagnosed from the one line naming what it is
        stuck behind, not from a thousand copies of it.
        """
        holder = self._record(fd) or "an unidentified process"
        if holder == self._reported:
            return
        self._reported = holder
        LOG.info(
            "supervisor lock %s is held by %s; routing only, retrying every %.0fs",
            self.path,
            holder,
            SUPERVISOR_LOCK_POLL,
        )

    @staticmethod
    def _record(fd):
        try:
            return os.pread(fd, 4096, 0).decode("utf-8", "replace").strip()
        except OSError:
            return ""

    def __enter__(self):
        # `with lock:` means the body runs holding it or not at all -- running
        # lifecycle code because nobody checked a return value is the failure
        # this class exists to prevent. Callers that can carry on without it,
        # like supervisor_loop, call acquire() and read the answer.
        self._entered.append(self.held)
        if not self.acquire():
            self._entered.pop()
            raise BlockingIOError(
                "supervisor lock %s is held by %s"
                % (self.path, self.holder() or "an unidentified process")
            )
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._entered.pop():
            self.release(retire=False)
        return False


def instance_label(run_dir):
    """serve.sh names a run <user>_<date>_<jobid>_<cfgname>_<label>."""
    base = os.path.basename(os.path.normpath(run_dir or ""))
    return base.rsplit("_", 1)[-1] if "_" in base else ""
