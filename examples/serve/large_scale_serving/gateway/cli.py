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
"""Command-line parser, graceful drain handling, and async entrypoint."""

import argparse
import asyncio
import logging
import math
import os
import signal
import sys

from . import supervisor as _supervisor
from .fleet import Fleet, combine_pools, parse_pool_spec, read_pools_file
from .handover import INFLIGHT, drain, write_pid_file
from .health import (
    STARTUP_STALE_FACTOR,
    discovery_loop,
    health_loop,
    initial_health_pass,
    router_state_loop,
    startup_registrations,
)
from .protocol import LOG, REQUEST_HEAD_TIMEOUT
from .proxy import Gateway
from .router import POLICIES, default_policy_dir
from .supervisor import check_recovery, load_relay_jobs, supervisor_loop

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="stable front door for the Anthropic-compatibility server"
    )
    parser.add_argument(
        "--fleet-dir", required=True, help="directory the serving jobs register into"
    )
    parser.add_argument(
        "--pool",
        dest="pools",
        action="append",
        default=None,
        metavar="NAME=FLEET_DIR[,FLEET_CONFIG]",
        help="add another fleet directory beside --fleet-dir; repeatable. Its backends are "
        "discovered, probed and routed exactly like the default fleet's -- every "
        "directory is one routing pool, whatever model a request names -- and "
        "supervised (revive, recovery, walltime relay, drain) through FLEET_CONFIG, the "
        "pool's own fleet.yaml. Without one the pool is routed but never supervised",
    )
    parser.add_argument(
        "--pools-file",
        default=None,
        help="more --pool specs, one per line, read at startup (default: pools.conf beside "
        "--users; an empty string disables). A handover successor inherits its "
        "predecessor's command line, so this file is how a pool is added to a running "
        "gateway: write it, then POST /_gateway/handover",
    )
    parser.add_argument("--users", required=True, help="allowlist, one username per line")
    parser.add_argument("--yaml", default="", help="deployment YAML the supervisor resubmits")
    parser.add_argument(
        "--serve-sh",
        default="",
        help="launcher script exposing submit/restart/quit (defaults to serve.sh next to this file)",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8333)
    parser.add_argument(
        "--reuse-port",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="bind the listener with SO_REUSEPORT (default on). This is what "
        "lets a successor bind the port while the outgoing gateway is still "
        "holding it, which is the whole basis of a handover with no refused "
        "connection; --no-reuse-port restores the exclusive bind and with it "
        "the restart gap.",
    )
    parser.add_argument(
        "--relay-per-instance",
        action="store_true",
        help="roll each configured instance before its own wall clock, via "
        "fleetctl. Use instead of the single-lineage relay on a fleet where "
        "several instances serve at once",
    )
    parser.add_argument(
        "--lead-time",
        type=int,
        default=2700,
        help="seconds before the wall clock to submit the successor (default "
        "45min). Must exceed the successor's cold start, or the predecessor "
        "expires before its replacement serves and the relay buys nothing: "
        "measured 50min for large multi-node models with install_repo (30min of pip, then "
        "weights and CUDA graphs), so that deployment sets 3300",
    )
    parser.add_argument(
        "--stale-after",
        type=int,
        default=30,
        help="drop a backend after this long without a heartbeat",
    )
    parser.add_argument(
        "--min-submit-interval",
        type=int,
        default=300,
        help="minimum seconds between recovery submits (default 5min); start_server ignores it",
    )
    parser.add_argument(
        "--mirror-concurrency",
        type=int,
        default=64,
        help="most request copies in flight to mirror targets at once. Past "
        "this, copies are dropped rather than queued: a target that has "
        "stopped draining would otherwise build a backlog of copies that are "
        "stale by the time they are sent (default 64)",
    )
    parser.add_argument(
        "--mirror-timeout",
        type=float,
        default=900.0,
        help="seconds a single mirrored request may take, including reading "
        "and discarding its response. Generous, because the point is to make "
        "the target do the whole job -- a copy cut short measures nothing "
        "(default 900)",
    )
    parser.add_argument(
        "--mirror-connect-timeout",
        type=float,
        default=5.0,
        help="seconds to wait for a mirror target to accept a connection. "
        "Separate from --mirror-timeout because a target that drops packets "
        "rather than refusing them would otherwise hold a slot for the whole "
        "of it (default 5)",
    )
    parser.add_argument(
        "--mirror-max-misses",
        type=int,
        default=50,
        help="consecutive failed copies after which a target stops being "
        "mirrored to, loudly. Without it a target that goes away is retried "
        "once per request for as long as nobody notices (default 50)",
    )
    parser.add_argument("--discover-interval", type=float, default=5.0)
    parser.add_argument("--health-interval", type=float, default=5.0)
    parser.add_argument("--supervisor-interval", type=float, default=30.0)
    parser.add_argument("--probe-timeout", type=float, default=3.0)
    parser.add_argument(
        "--revive-limit",
        type=int,
        default=3,
        help="restart a deployment that exited but kept its allocation, at most "
        "this many times (0 disables)",
    )
    parser.add_argument(
        "--revive-cooldown",
        type=int,
        default=180,
        help="seconds to wait between restart attempts on the same job",
    )
    parser.add_argument(
        "--fleet-config",
        default="",
        help="fleet.yaml to reconcile against when an instance is lost to the "
        "scheduler; unset disables preemption recovery entirely",
    )
    parser.add_argument(
        "--fleetctl",
        default="",
        help="fleet launcher used for that reconciliation (defaults to fleetctl next to this file)",
    )
    parser.add_argument(
        "--slurm-wrapper",
        default="",
        help="run squeue and friends through this instead of directly; needed when the "
        "gateway is not on the cluster, since recovery gates on asking the scheduler "
        "whether a lost job still exists (see slurm-remote)",
    )
    parser.add_argument(
        "--recover-grace",
        type=int,
        default=120,
        help="seconds a backend must stay absent before the scheduler is asked "
        "whether anything still owns its job",
    )
    parser.add_argument(
        "--recover-cooldown",
        type=int,
        default=600,
        help="seconds between fleet reconciliations, whatever went missing",
    )
    parser.add_argument(
        "--recover-limit",
        type=int,
        default=3,
        help="reconcile on behalf of the same lost job at most this many times (0 disables)",
    )
    parser.add_argument(
        "--unhealthy-after",
        type=int,
        default=20,
        help="consecutive probe timeouts before a backend is taken out of rotation; a refused "
        "connection is acted on immediately regardless",
    )
    parser.add_argument(
        "--client-head-timeout",
        type=float,
        default=REQUEST_HEAD_TIMEOUT,
        help="seconds a client has to finish sending its HTTP request headers before the "
        "socket is closed (default %.0f; 0 disables)" % REQUEST_HEAD_TIMEOUT,
    )
    parser.add_argument(
        "--upstream-connect-timeout",
        type=float,
        default=10.0,
        help="seconds to wait for a backend to accept a connection before treating the "
        "attempt as failed and retrying elsewhere. A backend that drops packets rather than "
        "refusing them otherwise holds the request for the kernel's two-minute connect "
        "timeout, longer than a Codex client waits for its first event (default 10)",
    )
    parser.add_argument(
        "--retry-upstream",
        type=int,
        default=1,
        help="how many other backends to try when one fails before any byte has "
        "reached the client. 0 restores the old behaviour of returning 502 at once",
    )
    parser.add_argument(
        "--retry-server-errors-within",
        type=float,
        default=30.0,
        # Counted from when the request went to the backend. The disaggregated
        # front end opens a /v1/responses stream itself after 30 s
        # (TLLM_RESPONSES_STREAM_EARLY_OPEN_S), so a later server error there
        # cannot arrive as a status line at all; elsewhere a slow one is more
        # likely about the request than the backend, and retrying it would
        # double a slow failure. Shares --retry-upstream's budget.
        help="retry a 500/502/503/504 on another backend, within --retry-upstream, when "
        "the backend answered it within this many seconds and nothing has reached the "
        "client; inference paths with a buffered body only (default 30; 0 relays every "
        "answer as it came)",
    )
    parser.add_argument(
        "--refusals-before-drop",
        type=int,
        default=3,
        help="connection refusals on real requests, within --refusal-window, that "
        "take a backend out of rotation without waiting for the probe",
    )
    parser.add_argument(
        "--refusal-window",
        type=float,
        default=5.0,
        help="seconds over which --refusals-before-drop is counted",
    )
    parser.add_argument(
        "--promote-after",
        type=float,
        default=180.0,
        help="seconds a successor must stay healthy before its predecessor may be reclaimed",
    )
    parser.add_argument(
        "--reclaim-after",
        type=float,
        default=1200.0,
        # --promote-after decides when the predecessor stops taking work; this
        # decides when a drained one may be released early. A paced handover
        # drains it within minutes, so without this the fallback was gone
        # before the successor had proved itself (observed 10-20 16:08Z).
        help="seconds the active backend must have been healthy before a drained predecessor is "
        "released ahead of its own deadline; until then it stays up, idle, to fail back to "
        "(default 1200; 0 releases it as soon as it is drained). Changeable at runtime "
        "through /_gateway/route reclaim_after",
    )
    # --handover-drain-deadline belongs to the drain, not to this sequence:
    # the drain is what enforces it, and a second definition here would be a
    # second default to keep in step with it.
    parser.add_argument(
        "--handover-ready-timeout",
        type=int,
        default=180,
        # Long, deliberately: it covers a successor reading a fleet directory
        # on a shared filesystem and probing every backend in it. Spending it
        # costs nothing -- this gateway is still serving the whole time -- and
        # cutting a successor off just short of ready wastes the handover.
        help="seconds to wait for a spawned successor to report ready before the handover "
        "is abandoned and the successor killed (default 180)",
    )
    parser.add_argument(
        "--no-relay",
        action="store_true",
        help="proxy only; never submit a successor and never reclaim a drained job",
    )
    parser.add_argument(
        "--router-only",
        action="store_true",
        help="start routing without supervising, and keep asking for the supervisor "
        "lock until it is free. How a gateway spawned to replace a running one "
        "comes up: it serves traffic immediately and takes over the fleet's "
        "lifecycle the moment its predecessor steps down or dies",
    )
    parser.add_argument(
        "--supervisor-lock",
        default=None,
        # In the fleet directory because that is the thing being supervised, and
        # the one path every gateway for this fleet is already given. Dotted so
        # it stays out of the `*.json` glob discovery reads.
        help="file whose flock decides which gateway may act on the fleet "
        "(default <fleet-dir>/.supervisor.lock)",
    )
    parser.add_argument(
        "--sticky-ttl",
        type=float,
        default=1800.0,
        help="seconds of silence after which a conversation loses its pin (default 1800)",
    )
    parser.add_argument(
        "--sticky-capacity",
        type=int,
        default=20000,
        help="most conversations pinned at once; the oldest are dropped (default 20000)",
    )
    parser.add_argument(
        "--max-body-buffer",
        type=int,
        default=4 * 1024 * 1024,
        # Agent turns resend the whole history, so the request grows with the
        # conversation. 4 MiB covers a long one; past that the request still
        # goes through, it just loses its affinity.
        help="largest request body read whole to identify a conversation (default 4 MiB)",
    )
    parser.add_argument(
        "--new-conversation-margin",
        type=float,
        default=1800.0,
        # A conversation started on a backend with less time left than this
        # would be cut off partway. Better to start it somewhere it can finish.
        help="stop giving a backend new conversations this many seconds before it ends "
        "(default 1800)",
    )
    parser.add_argument(
        "--request-margin",
        type=float,
        default=900.0,
        # The same idea one level down: a request started on a backend with
        # less time left than this may be cut off partway, so a conversation
        # pinned there moves for its next request (Fleet.expiring). Sized from
        # long-context turn lengths in production, 10-14: p99 347 s, p99.9 704 s, 0.03% longer
        # than 900 s.
        help="move a pinned conversation to another backend of its pool once its own "
        "is this many seconds from its end or, while draining, its reclaim deadline "
        "(default 900; 0 keeps a pin until its backend is gone)",
    )
    parser.add_argument(
        "--handover-move-rate",
        type=float,
        default=6.0,
        # Every conversation pinned to a relay predecessor otherwise moves in
        # the same minute, at --request-margin, and each pays a full cold
        # prefill on the successor at once. With K3 contexts of 200-400k tokens
        # that queued TTFT up to 15 min (observed 10-19 22:00Z). Sized from the same
        # successor: ~44k prefill tokens/s across its 16 ctx ranks, ~270k
        # tokens per moved conversation, so ~10/min saturates it.
        help="while a backend is being replaced (superseded or draining), move its pinned "
        "conversations to a backend of their pool that is not, at most this many per minute, "
        "ahead of --request-margin (default 6; 0 moves them only at the margin). Changeable "
        "at runtime through /_gateway/route move_rate",
    )
    parser.add_argument(
        "--hold-no-backend",
        type=float,
        default=90.0,
        # batch clients pauses an endpoint after a few 502/503/504 and then
        # fails every agent request itself, so a 503 per request during a relay
        # gap costs far more than the wait (Gateway.hold_for_backend).
        help="hold a request that finds no backend for up to this many seconds, looking again "
        "every second, before answering 503. Keep it under the client's no-response timeout "
        "(Codex: 120 s). Default 90; 0 answers 503 at once. Changeable at runtime through "
        "/_gateway/route hold_no_backend",
    )
    parser.add_argument(
        "--pool-affinity",
        action=argparse.BooleanOptionalAction,
        default=True,
        # Pools are models here (distinct model pools). A conversation moved across
        # them continues on a model that did not write its history.
        help="re-place a conversation only inside the pool it was first served from; while "
        "none of that pool's backends is accepting, its requests get no backend. "
        "--no-pool-affinity lets it move to any pool (default on)",
    )
    parser.add_argument(
        "--route-policy",
        default="least_conversations",
        help="how a new conversation picks a backend (default least_conversations). "
        "One of %s, or the name of a file in --policy-dir." % ", ".join(POLICIES),
    )
    parser.add_argument(
        "--policy-dir",
        default=None,
        help="directory of custom routing policies (default: policies/ beside "
        "--users, if it exists). Each <name>.py defines select(accepting) or "
        "select(accepting, pools) and supplies the policy <name>; accepting "
        "maps job id to (conversations, inflight, remaining_seconds), pools maps "
        "job id to pool. Rescanned when a file changes, so a policy can be added "
        "or fixed without a restart.",
    )
    parser.add_argument(
        "--router-state",
        default=None,
        # Defaults next to the fleet directory below, so the pins live with the
        # deployment they describe rather than in whatever the cwd happens to be.
        help="file the pin table is saved to and restored from "
        "(default <fleet-dir>/../router_state.json; empty string disables)",
    )
    parser.add_argument(
        "--key-source",
        dest="key_sources",
        action="append",
        default=None,
        metavar="SOURCE",
        help="where to look for a conversation id, in order; repeatable. "
        "header:<name>, body:<a.b.c>, or prefix. Replaces the built-in chain.",
    )
    parser.add_argument(
        "--no-conversation-routing",
        dest="route_by_conversation",
        action="store_false",
        help="ignore conversation identity and balance every request independently",
    )
    parser.add_argument(
        "--handover-drain-deadline",
        type=float,
        default=3600.0,
        # Sized from the longest long-context turns, not the typical ones: what is still
        # in flight when a handover starts is the long tail, since short turns
        # are always about to finish. 120 s abandoned 51 of 255 requests at the
        # handover of 10-14 13:21Z; 900 s, taken from p99.9 (704 s),
        # abandoned 59 of 708 at 10-15 17:52Z. In the gateway log every
        # hour from 10-15 04Z to 18Z had turns past 900 s, with hourly maxima
        # of 1088-1962 s. A long drain costs nothing: the successor already
        # holds the listener and the supervisor lock, so the outgoing process
        # only finishes its streams. Under a scheduler's SIGTERM the
        # scheduler's own kill wait ends it first anyway. --request-margin is
        # different and has to stay short: it takes an ending backend out of
        # rotation for that long.
        help="seconds to let in-flight requests finish after a handover or SIGTERM/SIGINT "
        "before exiting anyway (default 3600)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING"),
        # DEBUG additionally prints the last SSE data line before a failure,
        # which is response content -- useful when reproducing a truncation,
        # inappropriate as a standing default.
        help="DEBUG also logs response previews on failure (contains model output)",
    )
    args = parser.parse_args(argv)
    if args.router_state is None:
        args.router_state = os.path.join(
            os.path.dirname(os.path.normpath(args.fleet_dir)), "router_state.json"
        )
    elif not args.router_state:
        args.router_state = None
    if not args.supervisor_lock:
        # No way to switch this off. A gateway without it is a gateway that will
        # supervise beside another one, and the whole reason the lock exists is
        # that doing so costs eight nodes at a time.
        args.supervisor_lock = os.path.join(args.fleet_dir, ".supervisor.lock")
    if args.key_sources:
        bad = [
            x for x in args.key_sources if not (x.startswith(("header:", "body:")) or x == "prefix")
        ]
        if bad:
            parser.error(
                "unusable --key-source %s; expected header:<name>, "
                "body:<a.b.c> or prefix" % ", ".join(bad)
            )
    if not args.serve_sh:
        args.serve_sh = os.path.join(PACKAGE_ROOT, "slurm", "serve.sh")
    if not args.fleetctl:
        args.fleetctl = os.path.join(PACKAGE_ROOT, "slurm", "fleetctl")
    if args.pools_file is None:
        # Beside the users file, the one path every generation is given that
        # sits in GW_DIR -- the same derivation as the pid file. A default
        # rather than an opt-in, because the generation that most needs it is
        # a handover successor, and that one cannot be given a new flag.
        args.pools_file = os.path.join(os.path.dirname(os.path.abspath(args.users)), "pools.conf")
    if args.policy_dir is None:
        args.policy_dir = default_policy_dir(args.users)
    try:
        flags = [parse_pool_spec(text) for text in args.pools or ()]
        from_file = read_pools_file(args.pools_file) if args.pools_file else []
        args.pools = combine_pools(flags, from_file, args.fleet_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.pools_from_file = [spec.name for spec in from_file]
    if args.fleet_config or any(spec.fleet_config for spec in args.pools):
        # --fleetctl is something this host executes, so it is checked here.
        # --fleet-config deliberately is not: it is passed *to* fleetctl, and
        # fleetctl has to run where the cluster's scheduler is. A gateway that
        # outlives the scheduler is by definition not there, so it points
        # --fleetctl at a wrapper that runs the real one over ssh -- and then
        # --fleet-config names a path on that host, which does not exist on
        # this one. Whether the pair actually works is a question only running
        # them can answer; check_recovery does that at startup.
        if not os.path.isfile(args.fleetctl):
            parser.error("--fleetctl %s does not exist" % args.fleetctl)
        if not os.access(args.fleetctl, os.X_OK):
            parser.error("--fleetctl %s is not executable" % args.fleetctl)
    # Checked whether or not recovery is configured: it is also what the
    # successor chain queries with, and a wrapper named by mistake should fail
    # at startup rather than at the first handover.
    if args.slurm_wrapper:
        if not os.path.isfile(args.slurm_wrapper):
            parser.error("--slurm-wrapper %s does not exist" % args.slurm_wrapper)
        if not os.access(args.slurm_wrapper, os.X_OK):
            parser.error("--slurm-wrapper %s is not executable" % args.slurm_wrapper)
    if not math.isfinite(args.client_head_timeout) or args.client_head_timeout < 0:
        parser.error("--client-head-timeout must be 0 or a finite positive number")
    if args.relay_per_instance and not args.fleet_config:
        parser.error("--relay-per-instance requires --fleet-config")
    if not args.no_relay:
        if not args.yaml:
            parser.error("--yaml is required unless --no-relay is given")
        # Relay drives job lifecycles through the launcher script. That script
        # does not ship with this example, so refuse at startup rather than
        # discovering it hours later at the first handover, which is exactly
        # when there is no time to recover.
        if not os.path.isfile(args.serve_sh):
            parser.error(
                "launcher script %s does not exist; pass --serve-sh or run with --no-relay"
                % args.serve_sh
            )
    return args


def install_drain_signals(loop, request_drain):
    """Make SIGTERM and SIGINT start a drain instead of killing the process.

    Registered on the loop rather than with `signal.signal`: a loop signal
    handler runs as an ordinary loop callback, so it may touch asyncio objects.
    A `signal.signal` handler runs between bytecodes on whatever the
    interpreter was doing and may not.

    Note what this costs: once registered, SIGINT no longer raises
    KeyboardInterrupt. That is the point -- Ctrl-C on an interactive gateway
    should drain too -- but it does leave an operator who has decided the drain
    is taking too long with no lever short of SIGKILL. So the SECOND signal is
    deliberately not a drain request: it exits now and says how many requests
    that cost.
    """

    def on_signal(name):
        if request_drain.is_set():
            LOG.warning("%s during drain; exiting now, %d request(s) dropped", name, INFLIGHT.count)
            # os._exit, not sys.exit: this is a loop callback, so a SystemExit
            # raised here would be reported by the exception handler and
            # swallowed, and the process would carry on draining. Flush first,
            # because os._exit runs no atexit hooks -- and the line above is
            # the only explanation anyone will get.
            logging.shutdown()
            os._exit(1)
        LOG.info("%s received; draining %d in-flight request(s)", name, INFLIGHT.count)
        request_drain.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, on_signal, signal.Signals(sig).name)


async def main_async(args):
    # A module global rather than something threaded through, because
    # slurm_job_status is handed a job id and nothing else, and the alternative
    # is passing a transport down four call sites that have no other reason to
    # know about one. Set once, at startup, before anything can query.
    global SLURM_WRAPPER
    SLURM_WRAPPER = args.slurm_wrapper
    _supervisor.SLURM_WRAPPER = args.slurm_wrapper

    fleet = Fleet(args)
    os.makedirs(args.fleet_dir, exist_ok=True)
    for pool in fleet.pools.values():
        # Not fatal: an extra pool whose directory cannot be made has no
        # backends, which costs only its own share of the fleet; every other
        # pool's backends serve as normal.
        try:
            os.makedirs(pool.fleet_dir, exist_ok=True)
        except OSError as exc:
            LOG.warning("[%s] cannot create fleet dir %s: %s", pool.name, pool.fleet_dir, exc)
    fleet.reload_users()
    if not fleet.users:
        LOG.warning("users file %s is empty; every request will get 401", args.users)
    # Several listings merged (startup_registrations), and heartbeats accepted
    # up to STARTUP_STALE_FACTOR times older than usual: a predecessor kept a
    # healthy backend whose heartbeat had gone stale, and this process must not
    # be the one that drops it. The health pass below is the authority on
    # whether each one serves.
    fleet.discover(
        await startup_registrations(fleet),
        stale_after=STARTUP_STALE_FACTOR * args.stale_after,
    )
    # Before the supervisor's first sweep, which would otherwise resubmit
    # every successor a predecessor gateway had already submitted.
    load_relay_jobs(fleet)
    # Before the listener, not after: with reuse_port the bind is the moment
    # traffic can arrive, so anything this process has not learned by then it
    # answers wrongly. See initial_health_pass.
    await initial_health_pass(fleet)

    drain_requested = asyncio.Event()
    install_drain_signals(asyncio.get_running_loop(), drain_requested)
    if drain_requested.is_set():
        return 0

    gateway = Gateway(fleet)
    server = await asyncio.start_server(
        gateway.handle, args.host, args.port, reuse_port=args.reuse_port
    )
    # The handover owns the listener from here: step 6 closes it and
    # /_gateway/ready answers on whether it is still open. Attached after the
    # bind rather than before, so a port that could not be taken leaves no
    # half-armed handover behind.
    gateway.handover.attach(server)
    # Written once the port is genuinely held, for the same reason: the pid
    # file is what the job script waits on, and it must never name a
    # generation that lost the bind race. Every generation writes it.
    write_pid_file(args)
    LOG.info("listening on %s:%d", args.host, args.port)
    LOG.info("fleet dir: %s", args.fleet_dir)
    for pool in fleet.pools.values():
        LOG.info(
            "pool %s: fleet dir %s, routed together with every other pool%s",
            pool.name,
            pool.fleet_dir,
            " (from %s)" % args.pools_file if pool.name in args.pools_from_file else "",
        )
        if pool.fleet_config:
            LOG.info("pool %s: supervised against %s", pool.name, pool.fleet_config)
        else:
            # Once, here, rather than every supervisor sweep: the pool is
            # skipped by every sweep, and saying so each time would bury the
            # log in a message that never changes.
            LOG.warning(
                "pool %s has no fleet config: its backends are routed but never revived, "
                "recovered or relayed",
                pool.name,
            )
    LOG.info(
        "relay: %s",
        "off" if args.no_relay else "lead time %ds from %s" % (args.lead_time, args.yaml),
    )
    LOG.info(
        "pinned conversations move %s",
        "only once their backend is gone"
        if args.request_margin <= 0
        else "%ds before their backend ends or is reclaimed" % args.request_margin,
    )
    if drain_requested.is_set():
        return await drain(server, args.handover_drain_deadline)

    # After the listener is up, so a slow or unreachable scheduler delays the
    # answer about recovery rather than the serving of traffic. Race it
    # against drain_requested so SIGTERM during a stalled scheduler probe
    # stops accepting connections and enters the bounded drain immediately.
    recovery_task = asyncio.create_task(check_recovery(fleet))
    signalled = asyncio.ensure_future(drain_requested.wait())
    try:
        done, _ = await asyncio.wait(
            {recovery_task, signalled}, return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        if not signalled.done():
            signalled.cancel()
            try:
                await signalled
            except asyncio.CancelledError:
                pass
    if drain_requested.is_set():
        if not recovery_task.done():
            recovery_task.cancel()
        try:
            await recovery_task
        except asyncio.CancelledError:
            pass
        return await drain(server, args.handover_drain_deadline)
    await recovery_task

    supervisor_task = asyncio.create_task(supervisor_loop(fleet))
    gateway.handover.attach_supervisor(supervisor_task)
    discovery_task = asyncio.create_task(discovery_loop(fleet))
    gateway.handover.attach_discovery(discovery_task)

    async def _discover_until_shutdown():
        try:
            await discovery_task
        except asyncio.CancelledError:
            lock = getattr(fleet, "supervisor_lock", None)
            if lock is not None and getattr(lock, "retired", False):
                await asyncio.Future()
            raise
        finally:
            if not discovery_task.done():
                discovery_task.cancel()
                try:
                    await discovery_task
                except asyncio.CancelledError:
                    pass

    async def _supervise_until_shutdown():
        try:
            await supervisor_task
        except asyncio.CancelledError:
            # Handover step 7 cancels supervisor_task after marking the lock
            # retired. Keep background alive so main_async does not wake up and
            # run a second drain while Handover._run() finishes its exit.
            lock = getattr(fleet, "supervisor_lock", None)
            if lock is not None and getattr(lock, "retired", False):
                await asyncio.Future()
            raise
        finally:
            if not supervisor_task.done():
                supervisor_task.cancel()
                try:
                    await supervisor_task
                except asyncio.CancelledError:
                    pass

    background = asyncio.gather(
        _discover_until_shutdown(),
        health_loop(fleet),
        _supervise_until_shutdown(),
        router_state_loop(fleet),
    )
    signalled = asyncio.ensure_future(drain_requested.wait())
    # Deliberately not `async with server` any more. Its __aexit__ awaits
    # wait_closed() with no timeout, so a drain that hit its deadline would
    # hang there forever on the very connections the deadline just gave up on
    # -- measured, not inferred. The drain below closes the server itself, so
    # nothing is lost by dropping the context manager.
    await asyncio.wait({background, signalled}, return_when=asyncio.FIRST_COMPLETED)
    signalled.cancel()

    # Cancelled before the drain, not after. These loops are lifecycle
    # actions -- submitting successors, writing restart control files, reviving
    # backends -- and a gateway on its way out has no business taking any of
    # them; during a handover its replacement is already doing so. The requests
    # still draining are unaffected: each one resolved its backend when it
    # arrived (see `_handle`), so a fleet view that stops updating cannot move
    # anything out from under them.
    background.cancel()
    abandoned = await drain(server, args.handover_drain_deadline)
    # Re-raise whatever took a background loop down, if that is why we are
    # here rather than a signal. `cancel()` above did nothing to an
    # already-finished gather, so its exception is still there to collect; when
    # we got here on a signal this is just the cancellation coming back.
    try:
        await background
    except asyncio.CancelledError:
        pass
    return abandoned


def main():
    args = parse_args(sys.argv[1:])
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        # Only reachable in the window before install_drain_signals runs --
        # reading the users file, the first fleet discovery, check_recovery.
        # After that SIGINT is a drain request and never becomes an exception,
        # so the normal Ctrl-C path is the clean return below.
        LOG.info("interrupted")
        return 0
    # Zero even when the deadline abandoned requests: a bounded loss is still a
    # completed handover, and drain() has already logged the count at WARNING.
    return 0
