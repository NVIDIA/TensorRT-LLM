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
"""GPU smoke test of the intra-worker shared L1 (TRTLLM_KV_L1_PEER): the real service on real KV pools.

One process per GPU on one node, launched by mpirun (2-4 ranks)::

    mpirun --allow-run-as-root -np 4 python3 kv_l1_peer_smoke.py [--quota-gib 16] [--out DIR]

(`kv_l1_peer_smoke.sbatch` next to this file does that inside the container on one node.) Each rank builds a
standalone KV Cache Manager v2 with the Muse Spark context layout (62 layers: 46 SWA-2048 + 16 full attention, FP8 K/V
of 16 heads x 64, 32 tokens per block), commits prompts into it with a known byte pattern per
(owner rank, layer group, region, block), and starts `L1PeerService` exactly as the executor does (FABRIC export of
every pool chunk, allgather, import + map of the peers' pools, MPI side channel). Then, rank t is the target of a
request whose prefix only rank t+1 holds:

  route    every rank probes the round with `probe_reuse` (the router's probe) and allgathers the matches; the routes
           `on_routed` derives must name donor t+1 and the whole prompt
  pin      the donor pins with a transient suspended cache (`create_kv_cache`) and grants after its stream event
  copy     the target allocates its own pages, zero-fills them, and `submit`s the load as the connector does: the
           service's own loader thread copies from the donor's mapping (batched cudaMemcpyBatchAsync), then the same
           again one cudaMemcpy per copy; both checked byte for byte on the GPU
  release  the donor's pin closes once the target released it
  decline  a donor at its pin cap declines; the target sees it before reserving
  window   a load trimmed below the donor's sliding window fails with donor_page_missing and releases the pin
  shutdown pins closed, peers unmapped, the UNMAPPED handshake completes, and each KVCM shuts down (it refuses with a
           cache still open, so a leaked pin fails here)

Every check prints `PASS|FAIL|SKIP <check> rank=<r> <detail>`; rank 0 prints all ranks' checks and `OVERALL PASS` or
`OVERALL FAIL (<n> FAIL)`, and the exit code is 0 only on PASS. A watchdog ends a hung run with tracebacks.

The service's code is taken from this repository when the installed tensorrt_llm has no l1_peer package (`--src`,
default: the repository this file is in), so an image built before the feature runs it unchanged.
"""

import argparse
import faulthandler
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

KIB, MIB, GIB = 1 << 10, 1 << 20, 1 << 30


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--quota-gib", type=float, default=16.0, help="GPU quota of each rank's KVCM")
    ap.add_argument(
        "--pool-ratio", default="", help="initial_pool_ratio per life cycle ('' = KVCM default)"
    )
    ap.add_argument(
        "--prompt-tokens", type=int, default=4096, help="prompt of the main round (whole blocks)"
    )
    ap.add_argument(
        "--bw-tokens", type=int, default=16384, help="prompt of the bandwidth rounds (whole blocks)"
    )
    ap.add_argument("--num-layers", type=int, default=62)
    ap.add_argument(
        "--full-every", type=int, default=4, help="every Nth layer from the last is full attention"
    )
    ap.add_argument("--swa-window", type=int, default=2048)
    ap.add_argument("--kv-heads", type=int, default=16)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--tokens-per-block", type=int, default=32)
    ap.add_argument("--access", choices=("ro", "rw"), default="ro")
    ap.add_argument("--timeout-s", type=float, default=120.0, help="per phase")
    ap.add_argument("--watchdog-s", type=float, default=1200.0)
    ap.add_argument(
        "--src", default=str(Path(__file__).resolve().parents[3]), help="repository root"
    )
    ap.add_argument("--out", default="", help="directory for results/r<rank>.json (optional)")
    return ap.parse_args()


class Checks:
    def __init__(self, rank):
        self.rank = rank
        self.items = []

    def add(self, status, name, detail=""):
        self.items.append((status, name, str(detail)[:500]))
        print(f"{status} {name} rank={self.rank} {detail}", flush=True)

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


def import_l1_peer(src):
    """The l1_peer package: installed, else this repository's, grafted onto the installed connectors package."""
    import tensorrt_llm._torch.pyexecutor.connectors as connectors

    origin = "installed"
    try:
        import tensorrt_llm._torch.pyexecutor.connectors.l1_peer  # noqa: F401
    except ImportError:
        path = Path(src) / "tensorrt_llm" / "_torch" / "pyexecutor" / "connectors"
        if not (path / "l1_peer").is_dir():
            raise
        connectors.__path__.insert(0, str(path))
        import tensorrt_llm._torch.pyexecutor.connectors.l1_peer  # noqa: F401

        origin = f"grafted from {path}"
    from tensorrt_llm._torch.pyexecutor.connectors.l1_peer import (
        channel,
        fabric,
        protocol,
        service,
        settings,
    )

    return SimpleNamespace(
        channel=channel, fabric=fabric, protocol=protocol, service=service, settings=settings
    ), origin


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
    checks = Checks(rank)
    try:
        run(a, torch, comm, rank, world, local, checks)
    except BaseException as exc:  # noqa: BLE001 - every rank must reach the summary gather
        checks.add(
            "FAIL", "smoke.fatal", f"{type(exc).__name__}: {exc} | {traceback.format_exc()[-1500:]}"
        )
    gathered = comm.allgather(checks.items)
    n_fail = 0
    if rank == 0:
        print("=" * 30 + " kv-l1-peer smoke summary " + "=" * 30, flush=True)
        for r, items in enumerate(gathered):
            for status, name, detail in items:
                print(f"{status} {name} rank={r} {detail}", flush=True)
                n_fail += status == "FAIL"
        print("OVERALL PASS" if n_fail == 0 else f"OVERALL FAIL ({n_fail} FAIL)", flush=True)
    n_fail = comm.bcast(n_fail, root=0)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, f"r{rank}.json"), "w") as f:
            json.dump({"rank": rank, "checks": checks.items}, f, indent=1)
    faulthandler.cancel_dump_traceback_later()
    return 1 if n_fail else 0


def run(a, torch, comm, rank, world, dev, checks):
    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import build_kv_cache_layout_v2
    from tensorrt_llm.runtime import kv_cache_manager_v2 as kv

    L, origin = import_l1_peer(a.src)
    checks.ok(
        world >= 2,
        "smoke.env",
        f"world {world}, device {dev}, l1_peer {origin}, torch {torch.__version__}",
    )
    if world < 2:
        return
    tpb = a.tokens_per_block
    stream = torch.cuda.current_stream()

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
    cfg = dict(
        tokens_per_block=tpb,
        cache_tiers=[kv.GpuCacheTierConfig(quota=int(a.quota_gib * GIB))],
        layers=layers,
    )
    if a.pool_ratio:
        cfg["initial_pool_ratio"] = [float(x) for x in a.pool_ratio.split(",")]
    mgr = kv.KVCacheManager(kv.KVCacheManagerConfig(**cfg))
    stub = SimpleNamespace(
        impl=mgr, pp_layers=list(range(a.num_layers)), tokens_per_block=tpb, dtype=None
    )
    layout = build_kv_cache_layout_v2(stub)
    life = [kv.AttnLifeCycle.make(g.window_size, g.num_sink_tokens, tpb) for g in layout.groups]
    groups = len(layout.groups)
    windowed = [g.layer_group_id for g in layout.groups if g.window_size is not None]
    checks.ok(
        groups >= 2 and windowed,
        "smoke.kvcm",
        f"{groups} layer groups ({len(windowed)} windowed), regions per group "
        f"{[len(g.regions) for g in layout.groups]}, bytes/page {[g.bytes_per_page for g in layout.groups]}",
    )

    def stale(group, history):
        r = life[group].get_stale_range(history, tpb)
        return int(r.beg), int(r.end)

    max_words = max(r.size for g in layout.groups for r in g.regions) // 8
    words = torch.arange(max_words, dtype=torch.int64, device="cuda")

    def region_view(address, size):
        return torch.as_tensor(_DeviceBytes(int(address), int(size)), device="cuda").view(
            torch.int64
        )

    def pattern(owner, group, region, block):
        return (owner << 56) | (group << 52) | (region << 48) | (block << 26)

    def page_indices(cache):
        return [list(cache.get_aggregated_page_indices(g, valid_only=False)) for g in range(groups)]

    def tokens_of(owner, which, n):
        return [owner * 10_000_000 + which * 1_000_000 + i for i in range(n)]

    # ---- commit prompts with a known pattern: [0] main, [1] bandwidth ----
    committed = {}
    for which, n in ((0, a.prompt_tokens), (1, a.bw_tokens)):
        n = n // tpb * tpb
        toks = tokens_of(rank, which, n)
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
                    torch.add(words[: view.numel()], pattern(rank, g, i, block), out=view)
        cache.commit(toks)
        cache.close()
        committed[which] = n
    torch.cuda.synchronize()
    probe = mgr.probe_reuse(kv.ReuseScope(), tokens_of(rank, 0, committed[0]))
    checks.ok(probe == committed[0], "smoke.commit", f"own probe {probe} of {committed[0]} tokens")

    # ---- the service, as the executor starts it ----
    settings = L.settings.PeerSettings(
        min_tokens=tpb,
        report_s=0,
        grant_timeout_s=30.0,
        route_ttl_s=600.0,
        read_only=a.access == "ro",
        shutdown_wait_s=30.0,
    )
    holders = L.service.HolderFactory(mgr, lambda salt: None, stream, stale, groups, tpb, 0)
    t0 = time.perf_counter()
    service = L.service.L1PeerService.create(
        layout=layout,
        pools=L.fabric.pools_from_kvcm(mgr),
        holders=holders,
        settings=settings,
        channel_factory=L.channel.MpiChannel.duplicate_world,
        driver_factory=L.fabric.CuDriver,
        copier_factory=L.fabric.CopyEngine,
        device=None,
    )
    if not checks.ok(
        service is not None, "smoke.start", f"export + import in {time.perf_counter() - t0:.2f}s"
    ):
        mgr.shutdown()
        return
    fab = service._fabric
    checks.ok(
        fab.device == dev,
        "smoke.device",
        f"cuCtxGetDevice {fab.device}, torch {dev}; {fab.export_stats}; {fab.describe()}",
    )
    donor_of = (rank + 1) % world
    peers = [r for r in range(world) if r != rank]

    def item(request_id, tokens):
        request = SimpleNamespace(
            input_token_ids=list(tokens),
            lora_config=None,
            cache_salt=None,
            multimodal_input=None,
            multimodal_embedding=None,
            py_multimodal_data=None,
            mrope_config=None,
        )
        return SimpleNamespace(id=request_id, request=request, child_req_ids=None)

    def route_round(base, which):
        """Every rank t gets request base+t whose prompt only rank t+1 holds; probe, allgather, on_routed."""
        placement = {}
        for t in range(world):
            d = (t + 1) % world
            placement[t] = [item(base + t, tokens_of(d, which, committed[which]) + [7])]
        local = {
            it.id: mgr.probe_reuse(kv.ReuseScope(), it.request.input_token_ids[:-1])
            for its in placement.values()
            for it in its
        }
        gathered = comm.allgather(local)
        service.on_routed(placement, lambda r, rid: gathered[r].get(rid, 0))
        return base + rank, placement

    def drive(done, timeout_s):
        deadline = time.monotonic() + timeout_s
        while not done():
            service.poll()
            if time.monotonic() > deadline:
                return False
            time.sleep(0.0002)
        service.poll()  # flush this rank's last releases
        return True

    def destination(end):
        cache = mgr.create_kv_cache(kv.ReuseScope(), None)
        assert cache.resume(stream.cuda_stream) and cache.resize(end, end), (
            "no room for the destination"
        )
        pages = page_indices(cache)
        out = {}
        for g, group in enumerate(layout.groups):
            # As KVCacheManagerV2.get_page_indices_by_layer_group reports them: blocks the window passed are masked.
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

    def load_round(base, which, name, copier=None, trim_tokens=0, expect_error=None):
        """One routing round: every rank routes, pins, loads its own request and serves its donor duties.

        The collectives (the probe allgather, the closing barrier) run on every rank whatever happens locally, so a
        failed check or an exception on one rank fails its checks instead of hanging the others.
        """
        request_id, _ = route_round(base, which)
        state = {"thread": None, "cache": None}
        result = {}
        try:
            route = service.requests.get(request_id)
            end = committed[which]
            if checks.ok(
                route is not None and route.donor == donor_of and route.end == end,
                f"{name}.route",
                f"route {route}",
            ):
                state["offer"] = service.offer(request_id, 0)
                service.claim(request_id)
                load_end = end - trim_tokens
                state["cache"], pages, ready = destination(load_end)
                peer_load = L.protocol.PeerLoad(request_id, donor_of, 0, load_end, pages)
                if copier is not None:
                    service._copier = copier
                done = threading.Event()
                started = time.perf_counter()

                def finished_load(error):
                    # On the service's own loader thread, as the connector's callback runs.
                    result["s"] = time.perf_counter() - started
                    if error is None:
                        result["bytes"] = sum(
                            region.size
                            for g, entries in pages.items()
                            for _ in entries
                            for region in layout.groups[g].regions
                        )
                    else:
                        result["error"] = error
                    done.set()

                service.submit(peer_load, ready, finished_load)
                state["thread"] = done
            else:
                service.forget(request_id)
        except Exception as exc:  # noqa: BLE001
            checks.add("FAIL", f"{name}.setup", f"{type(exc).__name__}: {exc}")
        thread = state["thread"]
        finished = drive(
            lambda: (
                (thread is None or thread.is_set())
                and not service.pins.pins
                and not service._outbox
            ),
            a.timeout_s,
        )
        comm.Barrier()
        checks.ok(
            finished,
            f"{name}.drive",
            f"offer {state.get('offer') and state['offer'][1]}; pins left {list(service.pins.pins)}",
        )
        if thread is None:
            return
        try:
            error = result.get("error")
            if expect_error is not None:
                checks.ok(
                    getattr(error, "reason", None) == expect_error,
                    f"{name}.fails",
                    f"expected {expect_error}: {type(error).__name__ if error else None}: {error}",
                )
            elif checks.ok(
                error is None, f"{name}.load", f"{type(error).__name__}: {error}" if error else ""
            ):
                bad, n, digest = verify(pages, donor_of)
                gbps = result["bytes"] / max(result["s"], 1e-9) / 1e9
                checks.ok(
                    bad == 0,
                    f"{name}.bytes",
                    f"{n - bad}/{n} page regions byte-exact (sha {digest}); {result['bytes'] / MIB:.1f} MiB "
                    f"in {result['s'] * 1e3:.2f} ms incl. grant wait = {gbps:.1f} GB/s",
                )
            checks.ok(
                not service.pins.pins,
                f"{name}.released",
                "donor pins closed after the target's release",
            )
        except Exception as exc:  # noqa: BLE001
            checks.add("FAIL", f"{name}.verify", f"{type(exc).__name__}: {exc}")
        finally:
            if state["cache"] is not None:
                state["cache"].close()

    # ---- the rounds ----
    load_round(1000, 0, "main")
    batched = service._copier
    checks.add("INFO", "smoke.copy_path", f"batched={getattr(batched, 'batched', '?')}")
    load_round(2000, 1, "bw_batched")
    load_round(3000, 1, "bw_per_copy", copier=L.fabric.CopyEngine(batched=False))
    service._copier = batched

    # A donor at its cap declines; the target knows before it reserves.
    cap, service.pins.max_bytes = service.pins.max_bytes, 0
    request_id, _ = route_round(4000, 0)
    known = drive(
        lambda: service.requests.offer(request_id, 0, time.monotonic())[2] == "declined",
        a.timeout_s,
    )
    checks.ok(
        known and service.offer(request_id, 0) is None,
        "decline.pin_cap",
        f"declines sent {service.stats.totals.get('decline_pin_cap', 0)}, seen before reserving "
        f"{service.stats.totals.get('declined_early', 0)}",
    )
    service.forget(request_id)
    comm.Barrier()
    service.pins.max_bytes = cap

    # A load trimmed below the donor's window cannot be served from it.
    if windowed and committed[0] > a.swa_window:
        load_round(5000, 0, "window", trim_tokens=a.swa_window, expect_error="donor_page_missing")
    else:
        checks.add("SKIP", "window.fails", "no sliding window or prompt shorter than the window")

    # ---- shutdown in order ----
    comm.Barrier()
    totals = dict(service.stats.totals)
    service.shutdown(loaders_stopped=True)
    checks.ok(
        set(peers) <= service._unmapped_from,
        "shutdown.handshake",
        f"UNMAPPED from {sorted(service._unmapped_from)}",
    )
    checks.ok(not fab.peers, "shutdown.unmapped", f"stats {totals}")
    comm.Barrier()
    try:
        mgr.shutdown()
        checks.ok(True, "shutdown.kvcm", "no KV cache left open (every pin closed)")
    except Exception as exc:  # noqa: BLE001
        checks.ok(False, "shutdown.kvcm", f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    sys.exit(main())
