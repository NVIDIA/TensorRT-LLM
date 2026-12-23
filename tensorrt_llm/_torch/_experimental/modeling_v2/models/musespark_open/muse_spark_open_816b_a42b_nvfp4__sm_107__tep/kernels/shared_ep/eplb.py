# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Online expert placement of ``shared_ep`` (``MUSESPARK_OPEN_TEP8_SHARED_EP_EPLB=1``, default off).

The placement maps every routed expert id through a per-layer table to a slot of the ring-buddy placement (expert ->
slot, ``shared_ep_assign``'s ``eplb`` argument); a rank's stack holds ``2 * BLOCK`` rows for the slots it holds plus
as many spare rows, and a per-rank row table says which row holds each held slot. Every layer has two such tables
and a control word ``ctl = 2 * flip + new``: a call whose index (the layer's call count) is below ``flip`` reads table
``1 - new``, from ``flip`` on table ``new``. The call count is the same on every rank for the same call (the groups
step in lockstep), so every rank switches tables at the same call.

The tables come from the run's own routing: the placement adds every call's census to a ``[layers, 258]`` accumulator
(slots per expert, the call count, the count of busy calls: those with at least one valid row), copied to pinned host
memory once per forward. Domain rank 0 plans in a background thread every ``PERIOD`` s (the first time as soon as
``MIN_BUSY`` busy calls are seen) from the census of the last window, per busy call (``eplb_plan``: per layer, keep a
new permutation only when it lowers the expected slowest-rank expert call by ``MIN_GAIN`` us) and publishes it in the
domain's store under a flip call ``C`` (a multiple of ``GRID`` at least ``LEAD`` calls ahead of its own count).

Every rank, from the executor's pre-forward hook (host only; no device synchronization):

* reads its own call count ``m`` from the pinned copy: the next forward's index is ``m`` or ``m + 1`` (forward
  ``i - 2`` is complete at the hook of forward ``i``);
* at ``m >= C - CHECK`` for the next grid call ``C``, looks up the store once; a plan for ``C`` is there by then
  (published while every rank's count was at most ``C - LEAD + 3``);
* on a plan: writes the inactive tables and the control word (stream order, current stream), and copies the experts
  it newly holds into spare rows, from a current holder's active rows over NVLink (the stacks live in fabric memory
  every rank maps), on side streams, a few hundred rows per forward;
* at ``m >= C - GUARD`` makes the current stream wait for the copies (stream order: forward ``C`` reads them);
* at ``m >= C + 2`` the new tables are active everywhere: the rows of the slots that changed become spare.

Rows a forward reads are never written: copies target spare rows, sources are active rows. Expert outputs do not
change; which rank computes each of a token's expert terms does (the BF16 partials' rounding), as with the token split.
"""

from __future__ import annotations

import os
import pickle  # nosec B403 - only loads payloads this job's own ranks wrote to its TCPStore
import threading
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from . import eplb_plan as _plan

EPLB_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_EPLB"
EXPERTS = 256


def _knob(name: str, default: float) -> float:
    raw = os.environ.get(f"{EPLB_ENV}_{name}", "").strip()
    return float(raw) if raw else float(default)


def enabled() -> bool:
    return os.environ.get(EPLB_ENV, "").strip() == "1"


#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_EPLB_WIN64=1`` (default off): allow EPLB windows of 33..64 stack rows (16 domain
#: ranks: 2 x 16 held + 32 spare); the CUDA placement then scans the window's tile counts in two warp passes (the same
#: integers as one pass for windows <= 32, whose build is unchanged).
WIN64 = os.environ.get(f"{EPLB_ENV}_WIN64", "").strip() == "1"


#: planning period and first plan (s), the gain gate (us per layer), the hold (s), calls between publication and flip,
#: flip grid (calls), store lookup ahead of a grid call, copy wait ahead of the flip (calls), row copies per forward
PERIOD = _knob("PERIOD", 60)
FIRST = _knob("FIRST", 60)
MIN_GAIN = _knob("MIN_GAIN", 0.5)
HOLD = _knob("HOLD", 300)
LEAD = int(_knob("LEAD", 256))
GRID = int(_knob("GRID", 512))
CHECK = int(_knob("CHECK", 128))
GUARD = int(_knob("GUARD", 8))
COPIES = int(_knob("COPIES", 32))
#: plans only when the window's calls carry at least MIN_ROWS valid rows on average (all groups; the census is the same
#: on every rank and rank 0 decides; rows per busy call, so idle always-step calls do not dilute it): below it tiles
#: barely differ between ranks and the call is set by its expert count; the tables go back to identity below 3/4 of it
MIN_ROWS = _knob("MIN_ROWS", 256)
#: busy calls (calls with at least one valid row) a window needs for any decision; also the first plan's trigger
MIN_BUSY = int(_knob("MIN_BUSY", 512))
OFF_FILE = os.environ.get(f"{EPLB_ENV}_OFF_FILE", "").strip()
#: seconds of swap search per layer on top of the LPT candidates (``eplb_plan.local_search``, in a separate process so
#: the executor thread never waits for the GIL; 0: off).
SEARCH = _knob("SEARCH", 0)
#: a layer whose tables are already off identity re-plans only for a predicted gain of at least this (us)
REPLAN_GAIN = _knob("REPLAN_GAIN", 2.0)
#: diagnostics: domain rank 0 writes every planning window (census, tables, per-layer predicted costs) to
#: ``<DUMP>/eplb_window_<n>.npz`` (default off)
DUMP = os.environ.get(f"{EPLB_ENV}_DUMP", "").strip()
assert LEAD - CHECK >= 64 and CHECK - GUARD >= 32 and GRID >= LEAD, (
    "EPLB: LEAD - CHECK >= 64, CHECK - GUARD >= 32"
)


class FabricArena:
    """One fabric-exportable allocation per rank (every layer's stacks), with every domain rank's mapped here."""

    def __init__(self, domain, nbytes: int):
        from cuda.bindings import driver as cu

        self.cu = cu

        def chk(r):
            if int(r[0]) != 0:
                raise RuntimeError(f"shared_ep eplb arena: CUDA error {r[0]!r}")
            return r[1] if len(r) == 2 else None

        t0 = time.time()
        dev = torch.cuda.current_device()
        self.dev = dev
        fab = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        prop = cu.CUmemAllocationProp()
        prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = dev
        prop.requestedHandleTypes = fab
        gran = int(
            chk(
                cu.cuMemGetAllocationGranularity(
                    prop, cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
                )
            )
        )
        self.nbytes = -(-int(nbytes) // gran) * gran
        acc = cu.CUmemAccessDesc()
        acc.location = prop.location
        acc.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        mem = chk(cu.cuMemCreate(self.nbytes, prop, 0))
        handle = chk(cu.cuMemExportToShareableHandle(mem, fab, 0)).data
        self._mem = [mem]
        self._va = []
        rank, size = domain.Get_rank(), domain.Get_size()
        every = domain.allgather(handle)
        self.base = [0] * size
        for q in range(size):
            h = mem if q == rank else chk(cu.cuMemImportFromShareableHandle(every[q], fab))
            if q != rank:
                self._mem.append(h)
            va = int(chk(cu.cuMemAddressReserve(self.nbytes, gran, 0, 0)))
            chk(cu.cuMemMap(va, self.nbytes, 0, h, 0))
            chk(cu.cuMemSetAccess(va, self.nbytes, [acc], 1))
            self._va.append(va)
            self.base[q] = va
        self.rank = rank
        domain.allgather(None)  # every rank mapped before any copies
        if rank == 0:
            logger.info(
                f"[musespark_open] shared_ep eplb arena per rank: {self.nbytes / 2**30:.2f} GiB unicast fabric "
                f"memory (1 export, {size - 1} imports, {self.nbytes * size / 2**40:.2f} TiB mapped, no "
                f"multicast objects) in {time.time() - t0:.1f} s"
            )

    def tensor(self, q: int, offset: int, nbytes: int) -> torch.Tensor:
        """``nbytes`` uint8 of rank ``q``'s arena from ``offset``, as a tensor on this device."""
        from tensorrt_llm._dlpack_utils import pack_strided_memory

        return pack_strided_memory(
            self.base[q] + offset, nbytes, nbytes, 1, torch.uint8, self.dev
        ).reshape(-1)


class StackLayout:
    """Byte layout of every layer's stack tensors (``[rows, ...]`` each, contiguous) in an arena; the same on every
    rank."""

    def __init__(
        self,
        shapes: List[Dict[str, tuple]],
        dtypes: Dict[str, torch.dtype],
        rows: int,
        align: int = 256,
    ):
        self.rows = rows
        self.offset: List[Dict[str, int]] = []
        self.row_bytes: Dict[str, int] = {}
        self.shapes = shapes
        self.dtypes = dtypes
        off = 0
        for layer in shapes:
            d = {}
            for name, shape in layer.items():
                rb = int(np.prod(shape)) * torch.empty((), dtype=dtypes[name]).element_size()
                self.row_bytes[name] = rb
                d[name] = off
                off += -(-rb * rows // align) * align
            self.offset.append(d)
        self.nbytes = off

    def views(self, arena: FabricArena, layer: int) -> Dict[str, torch.Tensor]:
        out = {}
        for name, off in self.offset[layer].items():
            rb = self.row_bytes[name]
            t = arena.tensor(arena.rank, off, rb * self.rows)
            out[name] = t.view(self.dtypes[name]).reshape((self.rows, *self.shapes[layer][name]))
        return out

    def row_ptr(self, arena: FabricArena, q: int, layer: int, name: str, row: int) -> int:
        """Device address (in this rank's mapping) of rank ``q``'s row ``row`` of a layer's tensor."""
        return arena.base[q] + self.offset[layer][name] + row * self.row_bytes[name]


class _Store:
    """The domain's store (the rendezvous form), or one this class hosts on domain rank 0 (an MPI-communicator
    domain: the op tests)."""

    def __init__(self, domain):
        store = getattr(domain, "_store", None)
        if store is None:
            from datetime import timedelta

            import torch.distributed as dist

            from ...ops.comm.shared_ep_domain import _host_ip

            rank, size = domain.Get_rank(), domain.Get_size()
            if rank == 0:
                store = dist.TCPStore(
                    _host_ip(), 0, size, True, timedelta(seconds=600), wait_for_workers=False
                )
                addr = (_host_ip(), store.port)
            else:
                addr = None
            addr = domain.allgather(addr)[0]
            if rank != 0:
                store = dist.TCPStore(addr[0], addr[1], size, False, timedelta(seconds=600))
            domain.Barrier()
        self.store = store

    def set(self, key: str, value: bytes) -> None:
        self.store.set(key, value)

    def get_if(self, key: str) -> Optional[bytes]:
        return self.store.get(key) if self.store.check([key]) else None


class OnlineEplb:
    """One rank's online expert placement over the shared layers (see the module docstring)."""

    def __init__(
        self, st, layers, arena: FabricArena, layout: StackLayout, loads_host: torch.Tensor
    ):
        self.st = st
        self.layers = layers
        self.arena = arena
        self.layout = layout
        self.n, self.rank, self.block = st.n, st.rank, st.block
        self.window = layout.rows
        self.nl = len(layers)
        B, n = self.block, self.n
        dev = torch.device("cuda", torch.cuda.current_device())
        # held slots of every rank: its block, then its predecessor's (the stack order)
        self.held = np.array(
            [
                [B * q + i for i in range(B)] + [(B * (q - 1) + i) % EXPERTS for i in range(B)]
                for q in range(n)
            ]
        )
        self.perm = np.tile(np.arange(EXPERTS), (self.nl, 1))  # active expert -> slot per layer
        self.rows = np.tile(
            np.arange(2 * B), (n, self.nl, 1)
        )  # active held slot -> row per (rank, layer)
        self.active = 0
        width = 2 * EXPERTS + 2 * B
        tab = np.zeros((self.nl, 2, width), dtype=np.int32)
        tab[:, :, :EXPERTS] = np.arange(EXPERTS)
        tab[:, :, EXPERTS : 2 * EXPERTS] = np.arange(EXPERTS)
        tab[:, :, 2 * EXPERTS :] = np.arange(2 * B)
        self.tab = torch.from_numpy(tab).to(dev)
        self.ctl = torch.zeros((self.nl,), dtype=torch.int64, device=dev)
        self._tab_host = torch.empty(
            (self.nl, width), dtype=torch.int32, pin_memory=prefer_pinned()
        )
        self._ctl_host = torch.empty((self.nl,), dtype=torch.int64, pin_memory=prefer_pinned())
        self.mirror = loads_host.numpy()  # pinned host copy of the census (cumulative)
        self.store = _Store(st.domain)
        self.streams = [torch.cuda.Stream(device=dev) for _ in range(4)]
        self.pending = (
            None  # (flip call, new table index, [row copies left], events, plan, start time)
        )
        self.copied = 0
        self.checked = set()
        self.last_flip = -1
        self.log = []
        # rank 0: the planner
        self._proposal = None
        self._published = -1  # rank 0: the last flip call published (one plan in flight at a time)
        self._serving_t = None  # the first hook call (serving)
        self.last_eval = {}
        self._lock = threading.Lock()
        self._forced = None
        self._kept_at = np.full(self.nl, -1e18)
        self._kept_gain = np.zeros(self.nl)
        if self.rank == 0 and PERIOD > 0:
            threading.Thread(target=self._planner, daemon=True).start()

    # ---- the placement's arguments
    def args(self, i: int):
        return (self.tab[i], self.ctl[i : i + 1], self.window)

    # ---- planner (domain rank 0, background thread; host memory only, no CUDA call)
    def _planner(self) -> None:
        while (
            self._serving_t is None
        ):  # the census of warmup forwards is not traffic: start with the first hook
            time.sleep(1.0)
        t0 = self._serving_t
        prev, prev_t = None, None
        rng = np.random.default_rng(1234)
        planned = False
        while True:
            time.sleep(1.0)
            now = time.time()
            if prev is None:
                if now - t0 >= max(FIRST - PERIOD, 0):
                    prev, prev_t = self.mirror.copy(), now
                continue
            snap = self.mirror.copy()
            win = snap - prev
            # a window closes after PERIOD s, or, until the first plan, as soon as it holds MIN_BUSY busy calls (the
            # first traffic after warm-up is planned for within seconds, not after a window of idle calls)
            early = not planned and _busy_calls(win) >= MIN_BUSY
            if now - prev_t < PERIOD and not early:
                continue
            prev, prev_t = snap, now
            with self._lock:
                busy = (
                    self.pending is not None
                    or self._proposal is not None
                    or self._published > self.last_flip
                )
                cur = self.perm.copy()
            if busy:
                continue
            off = bool(OFF_FILE) and os.path.exists(OFF_FILE)
            plan, gains = self.plan_window(win, cur, now, rng, off)
            planned = planned or bool(plan and not off)
            if DUMP:
                self._dumps = getattr(self, "_dumps", 0) + 1
                ev = self.last_eval
                try:
                    np.savez(
                        os.path.join(DUMP, f"eplb_window_{self._dumps:04d}.npz"),
                        win=win,
                        cur=cur,
                        t=now,
                        off=off,
                        planned=np.array(sorted(plan), dtype=np.int64),
                        c_now=ev.get("c_now", np.zeros(0)),
                        c_new=ev.get("c_new", np.zeros(0)),
                        rows=ev.get("rows", -1.0),
                        busy=ev.get("busy", -1),
                    )
                except OSError:
                    pass
            if plan:
                with self._lock:
                    self._proposal = (plan, gains, now)

    def plan_window(
        self,
        win: np.ndarray,
        cur: np.ndarray,
        now: float,
        rng,
        off: bool = False,
        pause: float = 0.002,
    ):
        """``(plan, predicted gains)`` for a window's census ``win`` ``[layers, 258]`` against the tables ``cur``."""
        busy = _busy_calls(win)
        rows = float(win[0, :EXPERTS].sum()) / max(busy, 1) / 8
        self.last_eval = {
            "rows": rows,
            "busy": busy,
            "c_now": np.full(self.nl, np.nan),
            "c_new": np.full(self.nl, np.nan),
        }
        if busy < MIN_BUSY and not off:
            # too little traffic to judge (warm-up, idle): no plan and no revert
            return {}, {}
        if rows < MIN_ROWS:
            # too few rows to plan for; back to identity well below the threshold (the tables now cost nothing)
            off = off or rows < 0.75 * MIN_ROWS
            if not off:
                return {}, {}
        plan, gains = {}, {}
        if off:
            for i in range(self.nl):
                # back to identity, and the hold restarts from scratch
                self._kept_at[i] = -1e18
                if not np.array_equal(cur[i], np.arange(EXPERTS)):
                    plan[i] = np.arange(EXPERTS)
            return plan, gains
        ev = self._evaluate(win, cur)
        if ev is None:
            return plan, gains
        cand, c_now, c_new = ev
        self.last_eval["c_now"], self.last_eval["c_new"] = c_now, c_new
        ident = np.arange(EXPERTS)
        for i in range(self.nl):
            if not np.isfinite(c_now[i]):
                continue
            gain = c_now[i] - c_new[i]
            # a layer already off identity re-plans only for a clear gain (window-to-window LPT churn is noise)
            need = MIN_GAIN if np.array_equal(cur[i], ident) else max(MIN_GAIN, REPLAN_GAIN)
            held_ok = now - self._kept_at[i] >= HOLD or gain >= 2 * self._kept_gain[i]
            if gain > need and held_ok and not np.array_equal(cand[i], cur[i]):
                plan[i] = cand[i]
                gains[i] = float(gain)
        return plan, gains

    def _evaluate(self, win: np.ndarray, cur: np.ndarray):
        """``eplb_plan.evaluate_window`` in a child process (the executor thread never waits for the planner's GIL);
        None on any failure (the window is skipped)."""
        import subprocess  # nosec B404 - runs the solver with a fixed argv, no shell
        import sys
        import tempfile

        self._seed = getattr(self, "_seed", 0) + 1
        try:
            with tempfile.TemporaryDirectory() as d:
                np.savez(
                    f"{d}/in.npz",
                    win=win,
                    cur=cur,
                    ranks=self.n,
                    tile=32,
                    seed=1000 * self._seed,
                    search=SEARCH,
                )
                subprocess.run(
                    [sys.executable, _plan.__file__, "plan", f"{d}/in.npz", f"{d}/out.npz"],
                    check=True,
                    timeout=120 + 8 * SEARCH * self.nl,
                    capture_output=True,
                )
                out = np.load(f"{d}/out.npz")
                return out["cand"], out["c_now"], out["c_new"]
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as err:
            logger.warning(f"[musespark_open] shared_ep eplb: planning window skipped ({err})")
            return None

    def force(self, plan: Dict[int, np.ndarray]) -> None:
        """Rank 0: publish ``plan`` (layer -> expert -> slot) at the next hook (tests, comparisons)."""
        with self._lock:
            self._proposal = (dict(plan), {}, time.time())

    # ---- every forward
    def hook(self, scheduled_requests=None, tokens_per_request: int = 1) -> None:
        if self._serving_t is None:
            self._serving_t = time.time()
        m = int(self.mirror[0, EXPERTS])
        if (
            self.rank == 0
            and self._proposal is not None
            and self.pending is None
            and m >= self.last_flip + 8
            and self._published <= self.last_flip
        ):
            with self._lock:
                plan, gains, stamp = self._proposal
                self._proposal = None
            flip = -(-(m + LEAD) // GRID) * GRID
            self._published = flip
            self.store.set(
                f"shared_ep_eplb/{flip}",
                pickle.dumps({int(k): np.asarray(v, dtype=np.int64) for k, v in plan.items()}),
            )
            for i, g in gains.items():
                self._kept_at[i], self._kept_gain[i] = stamp, g
            logger.info(
                f"[musespark_open] shared_ep eplb: published {len(plan)} layers for call {flip} (count {m}); "
                f"predicted slowest-rank gain {sum(gains.values()):.1f} us per step; layers "
                f"{','.join(str(i) for i in sorted(plan))}"
            )
        if self.pending is None:
            nxt = (m // GRID + 1) * GRID
            if m >= nxt - CHECK and nxt not in self.checked:
                self.checked.add(nxt)
                raw = self.store.get_if(f"shared_ep_eplb/{nxt}")
                if raw is not None:
                    self._begin(nxt, pickle.loads(raw), m)  # nosec B301 - written by this job's ranks
            return
        flip, new, copies, events, plan, t_begin = self.pending
        if copies:
            self._issue(copies, COPIES if m < flip - GUARD else len(copies))
        if m >= flip - GUARD and events is not None:
            cur = torch.cuda.current_stream()
            for ev in events:
                cur.wait_event(ev)
            self.pending = (flip, new, copies, None, plan, t_begin)
        if m >= flip + 2:
            self._commit()

    def _begin(self, flip: int, plan: Dict[int, np.ndarray], m: int) -> None:
        """A plan for call ``flip``: the inactive tables, the control words, and this rank's row copies."""
        if m >= flip - GUARD - 2:
            raise RuntimeError(
                f"[musespark_open] shared_ep eplb: the plan for call {flip} arrived at count {m}"
            )
        B, n = self.block, self.n
        new = 1 - self.active
        new_perm = self.perm.copy()
        new_rows = self.rows.copy()
        copies = []
        W, ranks = self.window, np.arange(n)[:, None]
        for i, p in plan.items():
            p = np.asarray(p, dtype=np.int64)
            inv_old, inv_new = _plan.inverse(self.perm[i]), _plan.inverse(p)
            old_e, new_e = inv_old[self.held], inv_new[self.held]  # [rank, held]
            changed = old_e != new_e
            if (changed.sum(1) > W - 2 * B).any():
                raise RuntimeError(
                    f"[musespark_open] shared_ep eplb: layer {i} needs more than {W - 2 * B} spare rows"
                )
            # every rank's changed held slots take its lowest free rows, in held order (every rank computes all)
            occ = np.zeros((n, W), dtype=bool)
            occ[ranks, self.rows[:, i]] = True
            free = np.argsort(occ, axis=1, kind="stable")
            k = np.clip(np.cumsum(changed, axis=1) - 1, 0, W - 1)
            new_rows[:, i] = np.where(changed, free[ranks, k], self.rows[:, i])
            for j in np.flatnonzero(changed[self.rank]):
                e = int(new_e[self.rank, j])
                s_old = int(self.perm[i, e])
                o = s_old // B
                holders = [(o, s_old % B), ((o + 1) % n, B + s_old % B)]
                # a holder on this rank, then on this node, then the owner
                src = min(holders, key=lambda h: (h[0] != self.rank, h[0] // 4 != self.rank // 4))
                copies.append(
                    (i, int(new_rows[self.rank, i, j]), src[0], int(self.rows[src[0], i, src[1]]))
                )
            new_perm[i] = p
        # tables of every layer (unchanged layers copy the active ones) and the control words, in stream order
        width = 2 * EXPERTS + 2 * B
        tab = self._tab_host.numpy()
        for i in range(self.nl):
            tab[i, :EXPERTS] = new_perm[i]
            tab[i, EXPERTS : 2 * EXPERTS] = _plan.inverse(new_perm[i])
            tab[i, 2 * EXPERTS : width] = new_rows[self.rank, i]
        self.tab[:, new].copy_(self._tab_host, non_blocking=True)
        self._ctl_host.fill_(2 * flip + new)
        self.ctl.copy_(self._ctl_host, non_blocking=True)
        events = [torch.cuda.Event() for _ in self.streams]
        cur = torch.cuda.current_stream()
        for s in self.streams:
            s.wait_stream(cur)  # (the tables' copies first; the rows need nothing else)
        self.pending = (flip, new, copies, events, (new_perm, new_rows, len(plan)), time.time())
        self._issue(copies, COPIES if m < flip - GUARD else len(copies))

    def _issue(self, copies: list, k: int) -> None:
        """Up to ``k`` row copies (every stacked tensor of the row) on the side streams; the events once all are."""
        cu = self.arena.cu
        lay = self.layout
        events = self.pending[3]
        for c in range(min(k, len(copies))):
            i, row, q, src_row = copies.pop(0)
            h = self.streams[c % len(self.streams)].cuda_stream
            for name, rb in lay.row_bytes.items():
                r = cu.cuMemcpyDtoDAsync(
                    lay.row_ptr(self.arena, self.rank, i, name, row),
                    lay.row_ptr(self.arena, q, i, name, src_row),
                    rb,
                    h,
                )
                if int(r[0]) != 0:
                    raise RuntimeError(f"shared_ep eplb: row copy failed {r!r}")
            self.copied += 1
        if not copies and events is not None:
            for s, ev in zip(self.streams, events):
                ev.record(s)

    def _commit(self) -> None:
        flip, new, _, _, (new_perm, new_rows, nlayers), t_begin = self.pending
        with self._lock:
            self.perm, self.rows, self.active = new_perm, new_rows, new
            self.pending = None
        self.last_flip = flip
        rec = dict(flip=flip, layers=nlayers, s=round(time.time() - t_begin, 3))
        self.log.append(rec)
        if self.rank == 0:
            logger.info(
                f"[musespark_open] shared_ep eplb: tables of call {flip} active ({nlayers} layers changed)"
            )


def _busy_calls(win: np.ndarray) -> int:
    """The first layer's busy calls in a census window (its call count when the census has no busy column)."""
    return int(win[0, EXPERTS + 1]) if win.shape[1] > EXPERTS + 1 else int(win[0, EXPERTS])


def stack_shapes(layers, names) -> tuple:
    """Per layer, each stacked tensor's per-expert shape and dtype (from the EP owner tensors)."""
    from ..replicated_experts.ring_buddy import _backend

    shapes, dtypes = [], {}
    for moe in layers:
        backend = _backend(moe)
        d = {}
        for name in names:
            t = getattr(backend, name).data
            d[name] = tuple(t.shape[1:])
            dtypes[name] = t.dtype
        shapes.append(d)
    return shapes, dtypes
