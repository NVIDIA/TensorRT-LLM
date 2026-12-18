#!/usr/bin/env python3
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
"""GPU smoke test of the cross-worker shared L1 (TRTLLM_KV_L1_GLOBAL): two workers, two MPI worlds, two nodes.

One mpirun per node, each its own MPI world standing in for one context worker (2-4 ranks)::

    mpirun -np 2 python3 kv_l1_global_smoke.py --worker 0 --workers 2 --rdv DIR   # node A
    mpirun -np 2 python3 kv_l1_global_smoke.py --worker 1 --workers 2 --rdv DIR   # node B

(`kv_l1_global_smoke.sbatch` next to this file does that inside the container on two nodes.) Every rank builds a
standalone KV Cache Manager v2 with the Muse Spark context layout (as the phase-A smoke test does), commits prompts
with a byte pattern per (owner, layer group, region, block), and starts `L1GlobalService` as the executor does:
phase A's collective start inside its worker, then the side channel (ZMQ) and the endpoint allgather. The workers
exchange endpoints through files in --rdv (as the frontend would read them from /server_info). Then rank r of each
worker is the target of a request whose prefix only rank r of the OTHER worker holds:

  import    the first hint of a donor starts the lazy import (EXPORT + FABRIC import/map of its pools); timed
  main      PIN -> GRANT (pin RTT) -> offer -> claim -> submit -> READY -> copy on the target's loader -> byte-exact
            compare on the GPU -> RELEASE -> the donor's pin closes (checked on the donor after a cross-worker barrier)
  bw        the same with a longer prompt, for the copy bandwidth and the READY wait
  stale     a hint for a prefix the donor does not hold is declined (stale) and the target never reserves it
  pin_cap   a donor at its pin cap declines (pin_cap)
  dead      a hint naming an endpoint nobody serves: routing and the reservation return at once, the import fails
            after its timeout, and the donor is cooled down (skipped)
  shutdown  every global thread joins, other workers' pools unmapped, and each KVCM shuts down (it refuses with a
            cache still open, so a leaked pin fails here)

Every check prints `PASS|FAIL|SKIP|INFO <check> w<worker>r<rank> <detail>`; each worker's rank 0 writes
results/worker<w>.json, and worker 0's rank 0 prints both workers' checks and `OVERALL PASS` / `OVERALL FAIL (<n>)`.
The exit code is 0 only on PASS. A watchdog ends a hung run with tracebacks.

The l1_peer package is taken from this repository (`--src`), grafted in front of the installed one, so an image
built before phase B runs it unchanged.
"""

import argparse
import faulthandler
import hashlib
import json
import os
import socket
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

MIB, GIB = 1 << 20, 1 << 30


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--worker", type=int, required=True, help="this MPI world's worker index")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--rdv", required=True, help="shared directory for the cross-worker rendezvous")
    ap.add_argument(
        "--out", default="", help="directory for results/worker<w>.json (default: --rdv)"
    )
    ap.add_argument("--quota-gib", type=float, default=16.0)
    ap.add_argument("--prompt-tokens", type=int, default=4096)
    ap.add_argument("--bw-tokens", type=int, default=32768)
    ap.add_argument("--num-layers", type=int, default=62)
    ap.add_argument("--full-every", type=int, default=4)
    ap.add_argument("--swa-window", type=int, default=2048)
    ap.add_argument("--kv-heads", type=int, default=16)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--tokens-per-block", type=int, default=32)
    ap.add_argument(
        "--host", default=os.environ.get("TRTLLM_KV_L1_GLOBAL_HOST", ""), help="advertised address"
    )
    ap.add_argument("--timeout-s", type=float, default=120.0, help="per phase")
    ap.add_argument("--watchdog-s", type=float, default=1500.0)
    ap.add_argument(
        "--src", default=str(Path(__file__).resolve().parents[3]), help="repository root"
    )
    return ap.parse_args()


class Checks:
    def __init__(self, tag):
        self.tag = tag
        self.items = []

    def add(self, status, name, detail=""):
        self.items.append((status, name, str(detail)[:600]))
        print(f"{status} {name} {self.tag} {detail}", flush=True)

    def ok(self, cond, name, detail=""):
        self.add("PASS" if cond else "FAIL", name, detail)
        return cond


class _DeviceBytes:
    def __init__(self, address, size):
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "data": (address, False),
            "version": 3,
        }


def import_l1(src):
    """This repository's l1_peer package, in front of whatever the image has installed."""
    import tensorrt_llm._torch.pyexecutor.connectors as connectors

    path = Path(src) / "tensorrt_llm" / "_torch" / "pyexecutor" / "connectors"
    if (path / "l1_peer" / "global_service.py").is_file():
        # Anything of an installed l1_peer imported already goes, so every module comes from `src`.
        prefix = "tensorrt_llm._torch.pyexecutor.connectors.l1_peer"
        for name in [m for m in sys.modules if m == prefix or m.startswith(prefix + ".")]:
            del sys.modules[name]
        connectors.__path__.insert(0, str(path))
        origin = f"grafted from {path}"
    else:
        origin = "installed"
    from tensorrt_llm._torch.pyexecutor.connectors.l1_peer import (
        channel,
        fabric,
        global_channel,
        global_service,
        global_settings,
        protocol,
        service,
        settings,
    )

    return SimpleNamespace(
        channel=channel,
        fabric=fabric,
        global_channel=global_channel,
        global_service=global_service,
        global_settings=global_settings,
        protocol=protocol,
        service=service,
        settings=settings,
    ), f"{origin}: {service.__file__}"


def main():
    a = parse_args()
    faulthandler.enable()
    faulthandler.dump_traceback_later(a.watchdog_s, exit=True)
    local = int(os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK", os.environ.get("LOCAL_RANK", "0")))
    import torch

    torch.cuda.set_device(local)
    torch.empty(1, device="cuda")  # primary context current on this thread
    from tensorrt_llm._utils import mpi_comm

    comm = mpi_comm()
    rank, world = comm.Get_rank(), comm.Get_size()
    checks = Checks(f"w{a.worker}r{rank}")
    out = a.out or a.rdv
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    try:
        run(a, torch, comm, rank, world, local, checks)
    except BaseException as exc:  # noqa: BLE001 - every rank must reach the summary gather
        checks.add(
            "FAIL", "smoke.fatal", f"{type(exc).__name__}: {exc} | {traceback.format_exc()[-1500:]}"
        )
    gathered = comm.gather(checks.items, root=0)
    n_fail = 0
    if rank == 0:
        mine = [(f"w{a.worker}r{r}", items) for r, items in enumerate(gathered)]
        with open(os.path.join(out, "results", f"worker{a.worker}.json"), "w") as f:
            json.dump(mine, f, indent=1)
        if a.worker == 0:
            n_fail = summarize(a, out)
    n_fail = comm.bcast(n_fail, root=0)
    faulthandler.cancel_dump_traceback_later()
    return 1 if n_fail else 0


def summarize(a, out) -> int:
    """Worker 0's rank 0: every worker's checks (waiting a bounded time for the others' files) and the verdict."""
    paths = [os.path.join(out, "results", f"worker{w}.json") for w in range(a.workers)]
    deadline = time.monotonic() + 120
    while not all(os.path.exists(p) for p in paths) and time.monotonic() < deadline:
        time.sleep(0.5)
    n_fail = 0
    print("=" * 30 + " kv-l1-global smoke summary " + "=" * 30, flush=True)
    for w, path in enumerate(paths):
        if not os.path.exists(path):
            print(f"FAIL smoke.missing w{w} no results from worker {w} ({path})", flush=True)
            n_fail += 1
            continue
        with open(path) as f:
            for tag, items in json.load(f):
                for status, name, detail in items:
                    print(f"{status} {name} {tag} {detail}", flush=True)
                    n_fail += status == "FAIL"
    print("OVERALL PASS" if n_fail == 0 else f"OVERALL FAIL ({n_fail} FAIL)", flush=True)
    return n_fail


def run(a, torch, comm, rank, world, dev, checks):
    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import build_kv_cache_layout_v2
    from tensorrt_llm.runtime import kv_cache_manager_v2 as kv

    L, origin = import_l1(a.src)
    checks.ok(
        world >= 1 and a.workers == 2,
        "smoke.env",
        f"worker {a.worker}/{a.workers}, world {world}, device {dev}, host {socket.gethostname()}, l1 {origin}",
    )
    tpb = a.tokens_per_block
    stream = torch.cuda.current_stream()
    rdv = a.rdv
    other = 1 - a.worker

    def xbarrier(name, timeout_s=None):
        """Every rank of every worker: an MPI barrier inside the worker, files between the workers."""
        comm.Barrier()
        ok = True
        if rank == 0:
            Path(rdv, f"{name}.w{a.worker}").write_text(str(time.time()))
            deadline = time.monotonic() + (timeout_s or a.timeout_s)
            while not all(Path(rdv, f"{name}.w{w}").exists() for w in range(a.workers)):
                if time.monotonic() > deadline:
                    ok = False
                    break
                time.sleep(0.02)
        return comm.bcast(ok, root=0)

    # ---- a standalone KVCM with the Muse Spark context layout ----
    bpb = a.kv_heads * a.head_dim * 1 * tpb
    layers = []
    for i in range(a.num_layers):
        full = (a.num_layers - 1 - i) % a.full_every == 0
        layers.append(
            kv.AttentionLayerConfig(
                layer_id=i,
                buffers=[
                    kv.BufferConfig(role="key", size=bpb),
                    kv.BufferConfig(role="value", size=bpb),
                ],
                sliding_window_size=None if full else a.swa_window,
            )
        )
    mgr = kv.KVCacheManager(
        kv.KVCacheManagerConfig(
            tokens_per_block=tpb,
            cache_tiers=[kv.GpuCacheTierConfig(quota=int(a.quota_gib * GIB))],
            layers=layers,
        )
    )
    stub = SimpleNamespace(
        impl=mgr, pp_layers=list(range(a.num_layers)), tokens_per_block=tpb, dtype=None
    )
    layout = build_kv_cache_layout_v2(stub)
    life = [kv.AttnLifeCycle.make(g.window_size, g.num_sink_tokens, tpb) for g in layout.groups]
    groups = len(layout.groups)

    def stale(group, history):
        r = life[group].get_stale_range(history, tpb)
        return int(r.beg), int(r.end)

    max_words = max(r.size for g in layout.groups for r in g.regions) // 8
    words = torch.arange(max_words, dtype=torch.int64, device="cuda")

    def region_view(address, size):
        return torch.as_tensor(_DeviceBytes(int(address), int(size)), device="cuda").view(
            torch.int64
        )

    def owner_of(worker, r):
        return 1 + 50 * worker + r

    def pattern(owner, group, region, block):
        return (owner << 56) | (group << 52) | (region << 48) | (block << 26)

    def page_indices(cache):
        return [list(cache.get_aggregated_page_indices(g, valid_only=False)) for g in range(groups)]

    def tokens_of(owner, which, n):
        return [owner * 10_000_000 + which * 1_000_000 + i for i in range(n)]

    me = owner_of(a.worker, rank)
    committed = {}
    for which, n in ((0, a.prompt_tokens), (1, a.bw_tokens)):
        n = n // tpb * tpb
        cache = mgr.create_kv_cache(kv.ReuseScope(), None)
        assert cache.resume(stream.cuda_stream), "resume failed"
        assert cache.resize(n, n), f"no room for {n} tokens (raise --quota-gib)"
        pages = page_indices(cache)
        for g, group in enumerate(layout.groups):
            for block, page in enumerate(pages[g][: n // tpb]):
                if page < 0:
                    continue
                for i, region in enumerate(group.regions):
                    view = region_view(region.base + region.stride * page, region.size)
                    torch.add(words[: view.numel()], pattern(me, g, i, block), out=view)
        cache.commit(tokens_of(me, which, n))
        cache.close()
        committed[which] = n
    torch.cuda.synchronize()

    # ---- the service, as the executor starts it ----
    settings = L.settings.PeerSettings(
        min_tokens=tpb, report_s=0, grant_timeout_s=30.0, route_ttl_s=600.0
    )
    gsettings = L.global_settings.GlobalSettings(
        host=a.host or ("eth0" if "eth0" in {n for _, n in socket.if_nameindex()} else ""),
        min_tokens=tpb,
        grant_timeout_s=30.0,
        ready_timeout_s=60.0,
        lease_s=120.0,
        lease_margin_s=30.0,
        offer_wait_s=0.0,
        import_timeout_s=3.0,
        cooldown_s=600.0,
        failures=1,
        report_s=0.0,
        # The two nodes need not share a /16 (the default); the dead-endpoint round names this host.
        allow=os.environ.get("TRTLLM_KV_L1_GLOBAL_ALLOW", "*"),
    )
    holders = L.service.HolderFactory(mgr, lambda salt: None, stream, stale, groups, tpb, 0)
    t0 = time.perf_counter()
    service = L.global_service.L1GlobalService.create(
        layout=layout,
        pools=L.fabric.pools_from_kvcm(mgr),
        holders=holders,
        settings=settings,
        channel_factory=L.channel.MpiChannel.duplicate_world,
        driver_factory=L.fabric.CuDriver,
        copier_factory=L.fabric.CopyEngine,
        device=None,
    )
    started = service is not None and service.start_global(
        gsettings,
        channel_factory=L.global_channel.ZmqChannel,
        remote_fabric_factory=lambda: L.fabric.PeerFabric(
            L.fabric.CuDriver(), service._fabric.device, layout, service._fabric.pools
        ),
        event_factory=L.global_service._blocking_event_factory(stream),
        host_resolver=L.global_channel.advertised_host,
    )
    if not checks.ok(
        started, "smoke.start", f"phase A + side channel in {time.perf_counter() - t0:.2f}s"
    ):
        if service is not None:
            service.shutdown()
        mgr.shutdown()
        return
    checks.add("INFO", "smoke.endpoints", f"{service.endpoints}")

    # ---- endpoints between the workers (the frontend reads them from /server_info) ----
    if rank == 0:
        Path(rdv, f"endpoints.w{a.worker}.json").write_text(json.dumps(service.endpoints))
    xbarrier("endpoints")
    theirs = json.loads(Path(rdv, f"endpoints.w{other}.json").read_text())
    donor_rank = rank % len(theirs)
    endpoint = theirs[donor_rank]
    donor_owner = owner_of(other, donor_rank)

    def hinted(request_id, tokens, ep, hint_tokens):
        request = SimpleNamespace(
            input_token_ids=list(tokens),
            lora_config=None,
            cache_salt=None,
            multimodal_input=None,
            multimodal_embedding=None,
            py_multimodal_data=None,
            mrope_config=None,
            py_scheduling_params=SimpleNamespace(
                kv_l1_hint={"ep": ep, "t": int(hint_tokens), "w": "x", "r": 0}
            ),
        )
        return SimpleNamespace(id=request_id, request=request, child_req_ids=None)

    def route(request_id, tokens, ep, hint_tokens):
        """This rank is the target; nothing local or in the worker matches. Returns the time routing took."""
        t = time.perf_counter()
        service.on_routed({rank: [hinted(request_id, tokens, ep, hint_tokens)]}, lambda r, rid: 0)
        return time.perf_counter() - t

    def destination(end):
        cache = mgr.create_kv_cache(kv.ReuseScope(), None)
        assert cache.resume(stream.cuda_stream) and cache.resize(end, end), (
            "no room for the destination"
        )
        pages = page_indices(cache)
        out = {}
        for g, group in enumerate(layout.groups):
            lo, hi = stale(g, end)
            entries = [
                (b, p) for b, p in enumerate(pages[g][: end // tpb]) if p >= 0 and not lo <= b < hi
            ]
            out[g] = entries
            for _b, p in entries:
                for region in group.regions:
                    region_view(region.base + region.stride * p, region.size).zero_()
        ready = torch.cuda.Event()
        ready.record(stream)
        return cache, out, ready

    def verify(pages, owner):
        bad = n = 0
        digest = hashlib.sha256()
        for g, entries in pages.items():
            for block, p in entries:
                for i, region in enumerate(layout.groups[g].regions):
                    view = region_view(region.base + region.stride * p, region.size)
                    want = words[: view.numel()] + pattern(owner, g, i, block)
                    n += 1
                    if not torch.equal(view, want):
                        bad += 1
                    elif n <= 64:
                        digest.update(view[:64].cpu().numpy().tobytes())
        return bad, n, digest.hexdigest()[:16]

    def wait_for(cond, timeout_s):
        deadline = time.monotonic() + timeout_s
        while not cond():
            service.poll()
            if time.monotonic() > deadline:
                return False
            time.sleep(0.0005)
        return True

    def samples(series):
        return list(service.gstats._samples.get(series, ()))

    # ---- import: the first hint of a donor maps it lazily ----
    toks0 = tokens_of(donor_owner, 0, committed[0]) + [7]
    took = route(100, toks0, endpoint, committed[0])
    skipped = service.gstats.totals.get("skip_importing", 0)
    mapped = wait_for(lambda: service._remote.ready(endpoint), a.timeout_s)
    service.forget(100)
    imports = samples("import_s")
    checks.ok(
        skipped == 1 and mapped,
        "import.lazy",
        f"first hint skipped (importing) in {1e3 * took:.2f} ms; mapped {endpoint} in "
        f"{imports[-1] if imports else -1:.2f}s; {service._remote._fabric.describe()}",
    )

    def load_round(base, which, name):
        request_id = base + rank
        n = committed[which]
        tokens = tokens_of(donor_owner, which, n) + [7]
        state = {"cache": None, "done": None}
        result = {}
        try:
            took = route(request_id, tokens, endpoint, n)
            replied = service.global_routes.wait_reply(request_id, a.timeout_s)
            route_ = service.global_routes.get(request_id)
            offer = service.offer(request_id, 0)
            if checks.ok(
                replied and offer is not None and offer[1] == n,
                f"{name}.grant",
                f"routing {1e3 * took:.2f} ms; offer {offer and offer[1]} of {n}; pin RTT "
                f"{1e3 * (route_.granted_at - route_.sent_at) if route_ and route_.granted else -1:.2f} ms",
            ):
                assert service.claim(request_id), "claim refused"
                state["cache"], pages, ready = destination(n)
                done = threading.Event()
                started = time.perf_counter()

                def finished(error):
                    result["s"] = time.perf_counter() - started
                    result["error"] = error
                    done.set()

                service.submit(L.protocol.PeerLoad(request_id, -1, 0, n, pages), ready, finished)
                state["done"], state["pages"] = done, pages
            else:
                service.forget(request_id)
        except Exception as exc:  # noqa: BLE001
            checks.add("FAIL", f"{name}.setup", f"{type(exc).__name__}: {exc}")
        done = state["done"]
        finished = wait_for(lambda: done is None or done.is_set(), a.timeout_s)
        if done is not None and finished:
            error = result.get("error")
            if checks.ok(
                error is None, f"{name}.load", f"{type(error).__name__}: {error}" if error else ""
            ):
                bad, count, digest = verify(state["pages"], donor_owner)
                route_ = service.global_routes.get(request_id)
                nbytes = sum(
                    region.size
                    for g, entries in state["pages"].items()
                    for _ in entries
                    for region in layout.groups[g].regions
                )
                copy = samples("copy_ms")
                checks.ok(
                    bad == 0,
                    f"{name}.bytes",
                    f"{count - bad}/{count} page regions byte-exact (sha {digest}); "
                    f"{nbytes / MIB:.1f} MiB, submit->done {1e3 * result['s']:.2f} ms, "
                    f"copy {copy[-1] if copy else -1:.2f} ms = "
                    f"{nbytes / max(1e-9, (copy[-1] if copy else 1) / 1e3) / 1e9:.1f} GB/s; READY wait "
                    f"{samples('ready_wait_ms')[-1] if samples('ready_wait_ms') else -1:.2f} ms",
                )
        elif done is not None:
            checks.add("FAIL", f"{name}.load", "no callback in time")
        both = xbarrier(f"{name}.done")
        # The other worker's target released this rank's pin.
        closed = wait_for(lambda: not service._donor.pins, a.timeout_s)
        checks.ok(
            both and closed, f"{name}.released", f"donor pins left {list(service._donor.pins)}"
        )
        if state["cache"] is not None:
            state["cache"].close()
        xbarrier(f"{name}.closed")

    # Every rank has routed once (its donor side serves pins from then on) and mapped its donor.
    xbarrier("import.done")
    load_round(1000, 0, "main")
    load_round(2000, 1, "bw")

    # ---- a stale hint: the donor holds nothing of it ----
    request_id = 3000 + rank
    nobody = tokens_of(99, 0, committed[0]) + [7]
    route(request_id, nobody, endpoint, committed[0])
    replied = service.global_routes.wait_reply(request_id, a.timeout_s)
    offer = service.offer(request_id, 0)
    checks.ok(
        replied and offer is None and service.gstats.totals.get("declined_stale", 0) == 1,
        "stale.declined",
        f"declines seen {service.gstats.totals.get('declined_stale', 0)}",
    )
    service.forget(request_id)
    xbarrier("stale.done")

    # ---- every donor at its pin cap ----
    cap, service._donor.max_pins = service._donor.max_pins, 0
    xbarrier("cap.set")
    request_id = 4000 + rank
    route(request_id, toks0, endpoint, committed[0])
    replied = service.global_routes.wait_reply(request_id, a.timeout_s)
    checks.ok(
        replied
        and service.offer(request_id, 0) is None
        and service.gstats.totals.get("declined_pin_cap", 0) == 1,
        "pin_cap.declined",
        f"declines sent {service.gstats.totals.get('decline_pin_cap', 0)}",
    )
    service.forget(request_id)
    xbarrier("cap.done")
    service._donor.max_pins = cap

    # ---- a donor that is not there ----
    host = service.endpoints[0].rsplit(":", 1)[0]
    dead = f"{host}:1"
    request_id = 5000 + rank
    took = route(request_id, toks0, dead, committed[0])
    t = time.perf_counter()
    offer = service.offer(request_id, 0)
    offer_s = time.perf_counter() - t
    failed = wait_for(lambda: service.gstats.totals.get("import_failures", 0) >= 1, a.timeout_s)
    route(request_id + 100, toks0, dead, committed[0])
    checks.ok(
        offer is None
        and took < 0.05
        and offer_s < 0.05
        and failed
        and service.gstats.totals.get("skip_cooldown", 0) == 1,
        "dead.no_block",
        f"routing {1e3 * took:.2f} ms, offer {1e3 * offer_s:.2f} ms, import failed, then cooled down",
    )
    xbarrier("dead.done")

    # ---- shutdown in order ----
    totals = dict(service.gstats.totals)
    checks.add("INFO", "smoke.stats", f"{totals}")
    service.shutdown(loaders_stopped=True)
    names = {t.name for t in threading.enumerate() if t.is_alive()}
    leftover = sorted(n for n in names if n.startswith("kv-l1-global"))
    checks.ok(not leftover, "shutdown.threads", f"still running: {leftover}")
    checks.ok(
        not service._remote._fabric.peers, "shutdown.unmapped", "other workers' pools unmapped"
    )
    xbarrier("shutdown", timeout_s=2 * a.timeout_s)
    try:
        mgr.shutdown()
        checks.ok(True, "shutdown.kvcm", "no KV cache left open (every pin closed)")
    except Exception as exc:  # noqa: BLE001
        checks.ok(False, "shutdown.kvcm", f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    sys.exit(main())
