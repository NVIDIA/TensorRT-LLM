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
"""The directory service's process: its command line (``parser``), the ZeroMQ loop that feeds
``AtriumService.handle`` and ``tick``, the console that drops what it cannot write, the stats lines, and the
address file the workers read. ``trtllm-atrium service`` runs ``main``."""

import argparse
import gc
import json
import os
import socket
import sys
import time
from typing import Optional

from ..metrics.gcpause import GcPauses
from . import protocol as P
from . import settings
from .service import AtriumService


def _my_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return socket.gethostbyname(socket.gethostname())


def _gc_freeze() -> None:
    """--gc-mode freeze: one full collection of what is not frozen yet, then everything that survived it is taken out
    of the collector's view (gc.freeze). A full collection walks every container it tracks: under Python's own
    schedule that is the whole directory (its key index, every run's key list), and every message waits for it. Frozen
    objects are still freed by their reference counts; only a reference cycle among them is never collected, so the
    core keeps its long-lived objects out of cycles (an ended request lets go of its lease)."""
    gc.collect()
    gc.freeze()


def _rss_mb() -> float:
    """This process's resident memory (Linux /proc; 0 elsewhere): with --gc-mode freeze, a frozen cycle would show
    here as growth."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except (OSError, ValueError, IndexError):
        return 0.0


class _LossyStream:
    """The service's console (stdout / stderr), where a failed write is counted and dropped instead of raised.

    The console is a log, usually redirected to a file on a shared filesystem. When that filesystem refuses writes
    (a full disk or project quota), print() raises OSError at its flush, including inside the handlers that report
    an error. Every engine of the deployment depends on the directory, so a log that cannot be written must cost
    log lines, never the deployment. `lost` counts the failed writes and flushes; the stats show it."""

    def __init__(self, stream):
        self._s = stream
        self.lost = 0

    def write(self, text):
        try:
            return self._s.write(text)
        except OSError:
            self.lost += 1
            return len(text)

    def flush(self):
        try:
            self._s.flush()
        except OSError:
            self.lost += 1

    def __getattr__(self, name):
        return getattr(self._s, name)


def _append_stats(path: str, st: dict) -> bool:
    """One stats line appended to --stats-file; False when the filesystem refused it (counted by the caller, the
    service keeps serving)."""
    try:
        with open(path, "a") as f:
            f.write(json.dumps(st, default=str) + "\n")
        return True
    except OSError:
        return False


def write_address_file(path: str, addr: str, token: Optional[str] = None) -> None:
    """The file the workers read the directory's address from (client.resolve_service): the address on its first line
    (alone: readers that take its first field keep working), then ``token=<value>`` when the directory has a
    deployment token. Replaced atomically."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(addr + "\n" + (f"token={token}\n" if token is not None else ""))
    os.replace(tmp, path)


def parser() -> argparse.ArgumentParser:
    """The service's command line."""
    ap = argparse.ArgumentParser(description="atrium directory service")
    ap.add_argument("--bind", default="tcp://0.0.0.0:8790")
    ap.add_argument("--address-file", default="")
    ap.add_argument("--token", default=os.environ.get("ATRIUM_DEPLOY_TOKEN", ""),
                    help="deployment token (default ATRIUM_DEPLOY_TOKEN; empty: none, no check): a worker's hello must "
                         "carry it, others are refused; written to --address-file after the address. auto: a random "
                         "one (workers then read it from --address-file: it does not guard a shared address file, a "
                         "token the launcher gives the directory and every worker does)")
    ap.add_argument("--expect", type=int, required=True)
    ap.add_argument("--expect-timeout-s", type=float, default=None,
                    help="build the directory with the members that came this long after the first hello, naming what "
                         "is missing by role (default: wait for --expect hellos however long)")
    ap.add_argument("--policy", default="value", choices=("value", "lru"))
    ap.add_argument("--claim-timeout-s", type=float, default=300.0)
    ap.add_argument("--rank-timeout-s", type=float, default=0.0,
                    help="a rank silent this long is lost: its copies are dropped (0: only on bye or a new process)")
    ap.add_argument("--host-timeout-s", type=float, default=30.0,
                    help="a host daemon (atrium.hostd) silent this long is lost: its arena's copies are dropped "
                         "(0: only on bye or a new process)")
    ap.add_argument("--dedupe-wait-s", type=float, default=None,  # (the dedupe values: the workload's, its profile's)
                    help="with --set dedupe=1: longest an admit waits for the request computing its next blocks")
    ap.add_argument("--dedupe-max-per-rank", type=int, default=None,
                    help="with --set dedupe=1: waiting admits a ctx rank holds at most (each takes a late-bind place; "
                         "staged admits, of queued requests, do not count)")
    ap.add_argument("--dedupe-min-tokens", type=int, default=None,
                    help="with --set dedupe=1: an admit waits only for at least this many tokens")
    ap.add_argument("--ctx-resident-tokens", type=float, default=None,  # (resident sessions: the profile's values)
                    help="with --set ctx_resident=1: the tokens a ctx keeps resident (as the pool's only copy) at most")
    ap.add_argument("--ctx-resident-gap-s", type=float, default=None,
                    help="with --set ctx_resident=1: a conversation's hold may become resident when it came back to its "
                         "ctx within this long")
    ap.add_argument("--ctx-resident-idle-s", type=float, default=None,
                    help="with --set ctx_resident=1: a resident hold nobody used for this long makes room for another")
    ap.add_argument("--lease-timeout-s", type=float, default=300.0)
    ap.add_argument("--tick-s", type=float, default=0.5)
    ap.add_argument("--rewind-tokens", type=int, default=1024)
    ap.add_argument("--log-s", type=float, default=30.0)
    ap.add_argument("--stats-file", default="")
    ap.add_argument("--stats-detail", action="store_true",
                    help="detailed stats: per log period the messages per second and handle() times (a line of its "
                         "own), per stats line the pool report (O(runs + requests)), the open leases, the bytes "
                         "moving, each move reason's bytes per destination; off: none of it is kept")
    ap.add_argument("--validate-export-epoch", action="store_true",
                    help="validated reads: a read of a copy whose owner exports with an epoch "
                         "(capability export_epoch) is granted only with the epoch its bytes were reported under, and "
                         "only to a reader that checks it; off: every read as before")
    ap.add_argument("--gen-pool", action="store_true", help="gen VRAM pool: prompt FA stays in gen HBM, read over NICs")
    ap.add_argument("--gen", default="auto", choices=("auto", "pool", "none"),
                    help="gen servers in the pool (pool), not (none: they run without atrium), or none exactly when "
                         "no gen worker says hello (auto)")
    ap.add_argument("--instance-main", default="ctx", choices=("ctx", "gen"),
                    help="where the main copy of a request handed to an attention-TP gen instance stays: on the ctx "
                         "side, the gen nodes' host arenas taking ctx demotions (ctx); or on the instance, spilled to "
                         "its host domain as head slices and gathered by ctx ranks (gen, experimental: the ctx side "
                         "keeps no copy, so every hit is a cross-NIC gather)")
    ap.add_argument("--gc-mode", default="auto", choices=("auto", "freeze"),
                    help="Python's garbage collector: its own schedule (auto: a full collection walks the whole "
                         "directory and every message waits for it), or freeze: once the directory is built and then "
                         "every --gc-freeze-s, one full collection of what is not frozen yet and gc.freeze() of what "
                         "survives it, so no collection walks the directory again")
    ap.add_argument("--gc-freeze-s", type=float, default=60.0,
                    help="with --gc-mode freeze: seconds between two collect-and-freeze steps (each one walks only "
                         "what was made since the last one)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="a core switch (PolicyConfig / PathConfig field), e.g. --set strict_room=1")
    ap.add_argument("--profile", action="append", default=[], metavar="KEY",
                    help="a deployment profile (trtllm-atrium profiles explain KEY): a key, engine/model/system/"
                         "ctx/gen/workload, or one facet, DIMENSION=VALUE (workload=NAME); repeatable, a later one "
                         "wins. Its policy.* and path.* values apply as --set, its service.* values as their flags; an "
                         "explicit --set or flag wins. Each value is printed with its source. Its <role>.rank.* values "
                         "are compared with the settings each rank's hello reports: every difference is logged and in "
                         "the stats (rank_settings), none is applied")
    return ap


def service(ap: argparse.ArgumentParser, a: argparse.Namespace, argv, token: Optional[str]):
    """(the AtriumService of a parsed command line, the start-up lines of its settings). With --profile, the profile's
    values apply first (settings.resolve) and its ranks' values are what their hellos are compared with (reported,
    never applied: ranksettings.py). A setting refused raises ValueError."""
    sets, said = settings.resolve(ap, a, argv)  # (--profile's values first; --set and explicit flags win)
    ranks = settings.rank_profile(a.profile) if a.profile else None
    svc = AtriumService(a.expect, policy=a.policy, claim_timeout_s=a.claim_timeout_s,
                        lease_timeout_s=a.lease_timeout_s, rewind_tokens=a.rewind_tokens,
                        gen_pool=a.gen_pool,
                        sets=sets, rank_timeout_s=a.rank_timeout_s, gen=a.gen,
                        instance_main=a.instance_main, host_timeout_s=a.host_timeout_s, token=token,
                        dedupe_wait_s=a.dedupe_wait_s, dedupe_min_tokens=a.dedupe_min_tokens,
                        dedupe_max_per_rank=a.dedupe_max_per_rank, expect_timeout_s=a.expect_timeout_s,
                        ctx_resident_tokens=a.ctx_resident_tokens, ctx_resident_gap_s=a.ctx_resident_gap_s,
                        ctx_resident_idle_s=a.ctx_resident_idle_s, stats_detail=a.stats_detail,
                        validate_export_epoch=a.validate_export_epoch, rank_profile=ranks, profile=a.profile)
    return svc, said


def main(argv=None):
    ap = parser()
    a = ap.parse_args(argv)
    token = a.token.strip() or None
    if token == "auto":  # nosec B105
        if not a.address_file:
            ap.error("--token auto needs --address-file (workers read the token there)")
        import secrets

        token = secrets.token_hex(16)
    if token is not None and any(c.isspace() for c in token):
        ap.error("--token: no whitespace")
    import zmq

    out, err = _LossyStream(sys.stdout), _LossyStream(sys.stderr)
    sys.stdout, sys.stderr = out, err

    try:
        svc, said = service(ap, a, argv, token)
    except ValueError as exc:  # (a simulator-only --set, a profile that does not load, ...): exit status 2
        ap.error(str(exc))
    for line in said:
        print(f"[atrium-svc] {line}", flush=True)
    ctx = zmq.Context()
    sock = ctx.socket(zmq.ROUTER)
    sock.setsockopt(zmq.ROUTER_MANDATORY, 0)
    sock.setsockopt(zmq.ROUTER_HANDOVER, 1)  # a worker that reconnects under its name takes the name over
    sock.setsockopt(zmq.SNDHWM, 0)
    sock.setsockopt(zmq.RCVHWM, 0)
    sock.bind(a.bind)
    port = sock.getsockopt(zmq.LAST_ENDPOINT).decode().rsplit(":", 1)[1]
    addr = f"{_my_ip()}:{port}"
    if a.address_file:
        write_address_file(a.address_file, addr, token)
    print(f"[atrium-svc] listening on {addr} (expect {a.expect} workers)"
          + (f", deployment token {token}" if token is not None else ""), flush=True)
    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    t_tick = t_log = time.monotonic()
    if svc._detail is not None:
        svc._detail.window(svc.nmsg, t_log)  # (the first window starts now)
    gcp = GcPauses.get()
    t_gc = None  # (--gc-mode freeze: the last collect-and-freeze; the first comes once the directory is built)
    cpu0 = time.process_time()

    mx_in = svc._mx.counter_id("service_bytes_in") if svc._mx is not None else 0
    mx_out = svc._mx.counter_id("service_bytes_out") if svc._mx is not None else 0

    def send(outs):
        for name, m in outs:
            data = P.encode(m)
            if svc._mx is not None:
                svc._mx.count(mx_out, len(data))
            sock.send_multipart([name.encode(), data])

    while True:
        ev = dict(poller.poll(timeout=int(a.tick_s * 1000)))
        now = time.monotonic()
        if sock in ev:
            for _ in range(1000):
                try:
                    ident, raw = sock.recv_multipart(zmq.NOBLOCK)
                except zmq.Again:
                    break
                # each message's own time: one per poll stamped a busy batch's late messages up to 46 ms before
                # they were handled, before the gen's admission that sent the claim
                now = time.monotonic()
                try:
                    if svc._mx is not None:
                        svc._mx.count(mx_in, len(raw))
                    msg = P.decode(raw)
                    send(svc.handle(ident.decode(), msg, now))
                except Exception as exc:  # noqa: BLE001 - one bad message must not take the deployment down
                    svc.counters["handler_error"] += 1
                    print(f"[atrium-svc] ERROR handling {raw[:80]!r} from {ident!r}: {exc!r}", flush=True)
                    import traceback

                    traceback.print_exc()
        if now - t_tick >= a.tick_s:
            t_tick = now
            try:
                send(svc.tick(now))
            except Exception as exc:  # noqa: BLE001
                svc.counters["tick_error"] += 1
                print(f"[atrium-svc] ERROR in tick: {exc!r}", flush=True)
        if a.gc_mode == "freeze" and svc.core is not None and (t_gc is None or now - t_gc >= a.gc_freeze_s):
            t_gc = now
            _gc_freeze()
        if now - t_log >= a.log_s:
            t_log = now
            if svc._detail is not None:
                svc._detail.window(svc.nmsg, now)
                if svc._detail.line():
                    print(f"[atrium-svc] {svc._detail.line()}", flush=True)
            st = svc.stats()
            st["process_cpu_s"] = time.process_time() - cpu0
            st["t"] = time.time()
            st["gc"] = gcp.summary() | {"mode": a.gc_mode}
            st["rss_mb"] = round(_rss_mb())
            st["console_lost"] = out.lost + err.lost
            c = st["counters"]
            print(f"[atrium-svc] admits {c.get('admits', 0)} hits {c.get('plan_hits', 0)} "
                  f"hit_blocks {c.get('plan_hit_blocks', 0)} prefills {c.get('prefills', 0)} "
                  f"claims {c.get('claims', 0)} open {st['reqs_open']} moves {st['moves_open']} "
                  f"stale {st.get('moves_stale', 0)} cpu/admit {st.get('cpu_ms_per_admit', 0):.2f} ms "
                  f"process cpu {st['process_cpu_s']:.1f} s "
                  f"gc2 {st['gc']['g2']['n']} max {st['gc']['g2']['max_ms']:.0f} ms",
                  flush=True)
            cc = st.get("core") or {}
            if c.get("staged_ok") or c.get("staged_failed"):  # (prefix streaming: how its pieces were staged)
                print(f"[atrium-svc] prefix stream: staged ok {c.get('staged_ok', 0)} not ok "
                      f"{c.get('staged_failed', 0)}; stage moves main {cc.get('stage_moves_main', 0)} ctx push "
                      f"{cc.get('stage_moves_ctx_push', 0)}; pieces without a host source: passive "
                      f"{cc.get('stage_source_passive', 0)} gpu {cc.get('stage_source_gpu', 0)} other "
                      f"{cc.get('stage_source_other', 0)}", flush=True)
            if a.stats_file and not _append_stats(a.stats_file, st):
                svc.counters["stats_write_error"] += 1
