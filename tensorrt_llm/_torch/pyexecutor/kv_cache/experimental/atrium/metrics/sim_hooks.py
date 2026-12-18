# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Simulator side of the metrics: the same schema as a real run, so sim and real reports compare one to one.

Two ways in:
1. ``SimHooks`` methods are the hook API (``arrive``, ``ctx_step``, ``gen_step``, ``prefill_done``, ``handoff``,
   ``transfer``): the calls the simulator would make at its events.
2. Until the simulator calls them itself, ``instrument(sim)`` attaches them from outside by wrapping methods of the
   one ``Sim`` instance (arrive, ready, ctx_step / ctx_done, gen_step / gen_done, prefill_done, call, run_orders and
   the data plane's transfer). Nothing is wrapped when metrics are off, so the simulator runs unchanged.

The directory's own hooks (core_hooks) record placement, capacity, evictions and stage times the directory sees;
this module adds arrival (ISL, max tokens, the trace's ideal reuse), ctx / gen lockstep steps with DEP balance,
first-chunk and prefill times (U, TTFT) and every transfer of the data plane (path, bytes, queueing, duration); the
directory times its own calls (core_hooks.time_calls).
"""
import collections
import math

import numpy as np

from . import schema as S

NAN = float("nan")
GiB = 2 ** 30
# device sizes the simulator does not model: HBM per GPU, host memory per node
HBM_TOTAL_GIB = 276.6
HOST_TOTAL_GIB = 950.6

_PATH = {"nvl_gpu_read": S.P_NVL_READ, "gen_nvl_read": S.P_NVL_READ, "c2c_in": S.P_C2C_IN,
         "nic_host_host": S.P_NIC_HOST}


def _path_of(cls):
    p = _PATH.get(cls)
    if p is not None:
        return p
    if cls.endswith("_c2c_out"):
        return S.P_C2C_OUT
    if cls.endswith("_fabric_write"):
        return S.P_FABRIC_WRITE
    if cls.startswith("nic_from_"):
        return S.P_NIC_READ
    if cls.startswith("fabric_from_"):
        return S.P_FABRIC_READ
    return S.P_OTHER


def instrument(sim, argv=None):
    """Attach the metrics hooks to a Sim instance (before ``run()``); None when metrics are off."""
    from . import get

    rec = get()
    if rec is None:
        return None
    h = SimHooks(sim, rec, argv)
    h.wrap()
    return h


def finish(sim, out=None):
    """After the run: the simulator's own summary into the run's meta, then flush and close the recorder."""
    from . import stop

    h = getattr(sim, "_metrics", None)
    if h is None:
        return
    h.close(out)
    stop()


class SimHooks:
    def __init__(self, sim, rec, argv=None):
        self.sim = sim
        self.rec = rec
        rec.set_clock("sim")
        rec.proc = "sim"
        rec.role = "sim"
        self.core = getattr(sim.dir, "_mx", None)
        self.cfg = sim.cfg
        self.fa_tok = sim.fa_tok
        self.lid = {l: rec.dev_id(l.name, l.kind, l.role, l.node) for l in sim.locs}
        self.ctx_ids = [[self.lid[l] for l in row] for row in sim.ctx_locs]
        self.srv_ids = [rec.dev_id(f"ctx{s}", "server", "ctx", s) for s in range(sim.nctx)]
        self.gen_srv = rec.dev_id("gen", "server", "gen", -1)
        self._pending_handoff = {}
        self._placed = collections.defaultdict(set)  # ctx rank -> requests placed there, not landed yet
        self._sacc = {}  # rank device -> per-second step accumulator (step_sec)
        self._why = collections.Counter()  # (dev, reason) -> request-passes this second
        self._sec = None
        self.gen_ids = [self.lid[l] for l in sim.gen_locs]
        self._gacc = self._gcap = self._gkv = None
        self.moves = collections.deque()  # (Move or None, request) in the order the data plane will see them
        self._route_cache = {}
        self._ctx_t0 = {}
        self._gen_t0 = None
        p = sim.p
        meta = {"sim_params": dict(p), "argv": list(argv or []), "nctx": sim.nctx, "ranks_per_ctx": sim.R,
                "ngen": sim.G, "gpus": sim.nctx * sim.R + sim.G}
        rec.update_meta(**meta)
        for l in sim.locs:
            cap = sim.dir.ls[l].total_cap()
            total = (HBM_TOTAL_GIB if l.kind == "gpu" else HOST_TOTAL_GIB) * GiB
            rec.device(0.0, self.lid[l], total, total - cap, cap)

    # ------------------------------------------------------------------------------------------ attach by wrapping
    def wrap(self):
        sim = self.sim
        sim._metrics = self
        o_arrive, o_ctx_step, o_ctx_done = sim.arrive, sim.ctx_step, sim.ctx_done
        o_gen_step, o_gen_done = sim.gen_step, sim.gen_done
        o_prefill, o_call, o_orders = sim.prefill_done, sim.call, sim.run_orders
        o_xfer = sim.dp.transfer

        def arrive(t, j):
            loads = self._loads_snapshot()
            o_arrive(t, j)
            self.arrive(t, j, loads)

        def ctx_step(t, srv):
            b0 = float(sim.ctx_busy_time[srv])
            o_ctx_step(t, srv)
            if sim.ctx_busy[srv]:
                self._ctx_t0[srv] = (t, float(sim.ctx_busy_time[srv]) - b0)

        def ctx_done(t, data):
            st = self._ctx_t0.pop(data[0], None)
            if st is not None:
                self.ctx_step(st[0], data[0], st[1], data[1], t_end=t)
            o_ctx_done(t, data)

        def gen_step(t):
            o_gen_step(t)
            if sim.gen_busy:
                self._gen_t0 = t

        def gen_done(t):
            if self._gen_t0 is not None:
                b, kv = self._gen_state()
                self.gen_step(self._gen_t0, t - self._gen_t0, b, kv)
                self._gen_t0 = None
            o_gen_done(t)

        def prefill_done(t, j, srv, rk):
            o_prefill(t, j, srv, rk)
            self.prefill_done(t, j, srv, rk)

        def call(name, fn, *a, **k):  # (the directory times its own calls: core_hooks.time_calls)
            r = o_call(name, fn, *a, **k)
            if name == "acquire":
                req = a[2] if len(a) > 2 else k.get("req_ref")
                for mv in r.loads:
                    self.moves.append((mv, req))
                self._placed[self.lid.get(a[1], -1)].add(req)
            elif name == "transfer_main":
                self.handoff(k.get("now", a[2] if len(a) > 2 else 0.0), a[0], a[1])
            return r

        def run_orders(t, orders):
            for o in orders:
                if hasattr(o, "dst"):
                    self.moves.append((o, None))
            o_orders(t, orders)

        def transfer(now, src, dst, nbytes):
            mv, req = self.moves.popleft() if self.moves else (None, None)
            end = o_xfer(now, src, dst, nbytes)
            if src is not dst and nbytes > 0:
                self.transfer(now, end, src, dst, nbytes, mv, req)
            return end

        o_ready, o_finish = sim.ready, sim.finish

        def ready(t, data):
            w = sim.req_where.get(data[0])
            if w is not None and w[1] is not None:
                self._placed[self.ctx_ids[w[0]][w[1]]].discard(data[0])
                if data[1] is not None and data[1].loads:  # (its landing ended: a rank stamps it once its bytes are in)
                    self.rec.stage(t, data[0], S.ST_LANDED, self.ctx_ids[w[0]][w[1]])
            o_ready(t, data)

        def finish(t, j):
            w = sim.req_where.get(j)
            if w is not None and w[1] is None and not sim.server_only:  # (on its gen rank)
                self.rec.stage(t, j, S.ST_DECODE_DONE, self.lid[sim.gen_locs[w[0]]])
            o_finish(t, j)

        sim.ready, sim.finish = ready, finish
        sim.arrive, sim.ctx_step, sim.ctx_done = arrive, ctx_step, ctx_done
        sim.gen_step, sim.gen_done = gen_step, gen_done
        sim.prefill_done, sim.call, sim.run_orders = prefill_done, call, run_orders
        sim.dp.transfer = transfer

    def _loads_snapshot(self):
        """Requests in flight per ctx server: the load the frontend routes by (join the shortest queue)."""
        return list(self.sim.ctx_nreq)

    def _gen_state(self):
        """(batch size, KV tokens) per gen rank."""
        sim = self.sim
        n, gi, sa, tc, S_ = sim.g_n, sim.g_isl, sim.g_sa, sim.tps_c, sim.gS
        return list(n), [(gi[r] + tc * (n[r] * S_ - sa[r])) / 100 for r in range(len(n))]

    # ------------------------------------------------------------------------------------------ hook API
    def arrive(self, t, j, server_loads=None):
        sim, rec = self.sim, self.rec
        isl, osl = int(sim.R_isl[j]), int(sim.R_osl[j])
        src = sim.R_srcany[j]
        age = NAN
        if src >= 0:  # age of the reusable prefix = start - end of its source (0 while the source still runs)
            e = sim.end[src]
            age = max(0.0, t - e) if e == e else 0.0
        ins = sim.inst[sim.R_inst[j]]
        T, base = ins[0], ins[1]
        rec.req_meta(t, j, isl, osl, sim.R_inst[j], int(sim.R_reuse[j]), age, 1 if sim.R_prof[j] else 0)
        rec.stage(t, j, S.ST_ARRIVE, -1, isl)
        if self.core is not None:
            self.core.note_osl(j, osl)
            k = j - base
            pk = int(T.pred[k]) if 0 <= k < len(T.pred) else -1
            if pk >= 0:
                pj = base + pk
                e = sim.end[pj]
                if e == e and abs((t - e) - float(T.gap[k])) < 1e-6:  # a think gap (not a request held back)
                    self.core.arrival(t, j, pj)
        w = sim.req_where.get(j)
        if w is not None and server_loads is not None and w[1] is not None:
            srv = w[0]
            alt = [x for i, x in enumerate(server_loads) if i != srv]
            rec.route(t, j, self.ctx_ids[srv][w[1]], server_loads[srv], min(alt) if alt else NAN,
                      sum(alt) / len(alt) if alt else NAN, max(alt) if alt else NAN, len(alt))

    def ctx_step(self, t, srv, dt, plan, t_end=None):
        """One ctx DEP lockstep step that started at t (its launch: the simulator models no host run-ahead), took dt
        and ended at t_end; plan = [(rank, [j, left, done, cached, t_arr], tokens)] (the request entries before the
        step is applied). A request's first chunk stamps first_chunk_launched, its last prefill_launched (with U) at
        the start and prefill_gpu_done at the end."""
        R = self.sim.R
        tok = [0.0] * R
        pairs = [0.0] * R
        cnt = [0] * R
        rec = self.rec
        for rk, jb, c in plan:
            tok[rk] += c
            pairs[rk] += c * (jb[3] + jb[2] + c / 2)
            cnt[rk] += 1
            if jb[2] == 0:
                rec.stage(t, jb[0], S.ST_FIRST_CHUNK_LAUNCHED, self.ctx_ids[srv][rk], int(c))
            if jb[1] - c <= 1e-9:  # (its last chunk: Sim.ctx_done's test)
                j, dev = jb[0], self.ctx_ids[srv][rk]
                rec.stage(t, j, S.ST_PREFILL_LAUNCHED, dev, int(round(self.sim.u[j])))
                rec.stage(t + dt if t_end is None else t_end, j, S.ST_PREFILL_GPU_DONE, dev)
        rec.step(t, dt, self.srv_ids[srv], S.ROLE_CTX, R, max(tok), sum(tok) / R, max(pairs), sum(pairs) / R,
                 max(cnt), sum(cnt) / R)
        self._roll(t)
        sim = self.sim
        p = sim.p
        hook = (p.get("ctx_hook_ms", 0.0) + p.get("ctx_req_ms", 0.0) * len(plan)) / 1e3
        inplan = {id(jb) for _, jb, _ in plan}
        mt = sum(tok) / R
        for rk in range(R):
            dev = self.ctx_ids[srv][rk]
            q = [jb for jb in sim.ctxq[srv][rk] if jb[2] == 0 and id(jb) not in inplan]
            oldest = max((t - sim.t_ready[jb[0]] for jb in q if sim.t_ready[jb[0]] == sim.t_ready[jb[0]]),
                         default=NAN)
            st = sim.dir.ls[sim.ctx_locs[srv][rk]]
            self._acc_step(dev, self.srv_ids[srv], S.ROLE_CTX, R, dt, tok[rk], cnt[rk], hook, len(q), oldest,
                           st.total_used() + sum(st.external.values()), st.total_cap(),
                           (max(tok) / mt if mt > 0 else NAN) if rk == 0 else NAN,
                           (max(cnt) * R / sum(cnt) if sum(cnt) else NAN) if rk == 0 else NAN)
            if q:
                self._why[(dev, S.WHY_SCHED_BUDGET)] += len(q)
            if self._placed[dev]:
                self._why[(dev, S.WHY_NOT_LANDED)] += len(self._placed[dev])
        w = len(sim.ctxw[srv])
        if w:
            self._why[(self.srv_ids[srv], S.WHY_NO_LATE_BIND_ROOM)] += w

    def gen_step(self, t, dt, batch, kv):
        """One gen DEP lockstep step: batch size and KV tokens per gen rank."""
        n = len(batch)
        if not n:
            return
        self.rec.step(t, dt, self.gen_srv, S.ROLE_GEN, n, NAN, NAN, NAN, NAN, max(batch), sum(batch) / n, max(kv),
                      sum(kv) / n)
        self._roll(t)
        # all gen ranks at once (one step of the DEP16 server): numpy over the ranks
        g = self._gacc
        if g is None or g.shape[0] != n:
            g = self._gacc = np.zeros((n, 9))
            self._gcap = np.array([self.sim.dir.ls[l].total_cap() for l in self.sim.gen_locs[:n]], np.float64)
        b = np.asarray(batch, np.float64)
        busy = b > 0
        g[:, 0] += 1
        g[:, 1] += dt
        g[:, 2] += dt * busy
        g[:, 3] += busy
        g[:, 4] += ~busy
        g[:, 5] += b
        np.maximum(g[:, 6], dt, out=g[:, 6])
        mb, mk = b.sum() / n, sum(kv) / n
        if mk > 0:
            g[0, 7] += max(kv) / mk
        if mb > 0:
            g[0, 8] += b.max() / mb
        self._gkv = kv

    def prefill_done(self, t, j, srv, rk):
        """The last chunk's outputs processed (the overlap scheduler: after the next step ran): the hand-off starts
        (the service's prefill_reported is stamped by the core hooks at the same time)."""
        sim = self.sim
        dev = self.ctx_ids[srv][rk]
        p = sim.p
        xfer = p["hand_s"] + p["xfer_s0"] + sim.R_isl[j] * self.fa_tok / (p["xfer2_gbs"] * 1e9)
        self._pending_handoff[j] = (t, xfer, dev, sim.nblk[j] * self.cfg.fa_block_bytes)
        # the simulator's hand-off: hand_s of waiting for the gen, then the transfer; the KV arrives at t + xfer
        self.rec.stage(t + p["hand_s"], j, S.ST_GEN_FETCHED, -1)
        self.rec.stage(t + xfer, j, S.ST_GEN_ADMIT, -1)

    def handoff(self, t, j, gen_loc):
        """The request was admitted on a gen rank (its prompt KV handed off): its first token (TTFT = gen admission +
        ttft_gen, as the simulator scores it) and the hand-off transfer."""
        sim = self.sim
        self.rec.stage(t + sim.p["ttft_gen"], j, S.ST_FIRST_TOKEN, self.lid[gen_loc], 0, float(sim.ttft[j]))
        p = self._pending_handoff.pop(j, None)
        if p is None:
            return
        t0, xfer, dev, nb = p
        self.rec.transfer(t0, t0, t0 + xfer, dev, self.lid[gen_loc], S.P_NVL_WRITE, S.R_HANDOFF, 0, nb, 1, dev, j, 1)

    def transfer(self, now, end, src, dst, nbytes, mv=None, req=None):
        k = (src.id, dst.id)
        rc = self._route_cache.get(k)
        if rc is None:
            dp = self.sim.dp
            _, rate, cls = dp.route(src, dst)
            rc = self._route_cache[k] = (rate, _path_of(cls), dp.lat)
        rate, path, lat = rc
        start = end - nbytes / rate - lat
        si, di = self.lid[src], self.lid[dst]
        if mv is None or mv.reason == "load":
            reason, init = S.R_LOAD, di
        elif src.kind == "host" and dst.kind == "host":
            reason, init = S.R_HOST_MOVE, si
        else:
            reason, init = (S.R_SPILL if mv.reason == "spill" else S.R_DEMOTE), si
        kind = 1 if (mv is not None and mv.kind == "snap") else 0
        self.rec.transfer(now, start, end, si, di, path, reason, kind, nbytes, 1, init, req, 1)

    # ------------------------------------------------------------------------------------------ per second (step_sec)
    def _acc_step(self, dev, server, role, n_ranks, dt, real, reqs, hook, queue_n, queue_oldest, kv_used, kv_cap,
                  tok_bal, req_bal):
        """One lockstep step of a rank: the simulated step time is both its host and its device time; a rank without
        work in its server's step ran a dummy step (attention DP)."""
        a = self._sacc.get(dev)
        if a is None:
            # steps, host_s, busy_s, busy_steps, dummy_steps, real_tok, reqs, hook_s, max_step_s, queue_n, oldest,
            # kv_used, kv_cap, tok_bal sum, req_bal sum, bal n, server, role, n_ranks
            a = self._sacc[dev] = [0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, NAN, NAN, NAN, 0.0, 0.0, 0, server, role,
                                   n_ranks]
        a[0] += 1
        a[1] += dt
        if real > 0:
            a[2] += dt
            a[3] += 1
        else:
            a[4] += 1
        a[5] += real
        a[6] += reqs
        a[7] += hook
        a[8] = max(a[8], dt)
        a[9], a[10], a[11], a[12] = queue_n, queue_oldest, kv_used, kv_cap
        if tok_bal == tok_bal or req_bal == req_bal:
            a[13] += tok_bal if tok_bal == tok_bal else 0.0
            a[14] += req_bal if req_bal == req_bal else 0.0
            a[15] += 1

    def _roll(self, t, force=False):
        sec = int(t)
        if self._sec is None:
            self._sec = sec
        if sec <= self._sec and not force:  # (a step stamped by its start may come a little after a later one)
            return
        rows = self.rec._bufs[S.T_STEP_SEC]
        for dev, a in self._sacc.items():
            bn = a[15]
            rows.append((float(self._sec), dev, a[16], a[17], a[18], a[0], a[1], a[1], a[0], a[2], a[3], a[4], a[5],
                         a[5], a[6], a[7], a[8], a[0], a[9], a[10], a[11], a[12], a[13] / bn if bn else NAN,
                         a[14] / bn if bn else NAN))
        for (dev, why), n in self._why.items():
            self.rec.why(float(self._sec), dev, why, n)
        g = self._gacc
        if g is not None and g[0, 0]:
            kv = self._gkv
            for r in range(g.shape[0]):
                a = g[r]
                rows.append((float(self._sec), self.gen_ids[r], self.gen_srv, S.ROLE_GEN, g.shape[0], int(a[0]), a[1],
                             a[1], int(a[0]), a[2], int(a[3]), int(a[4]), a[5], a[5], a[5], 0.0, a[6], int(a[0]), 0,
                             NAN, kv[r] * self.fa_tok, self._gcap[r], a[7] / a[0] if r == 0 else NAN,
                             a[8] / a[0] if r == 0 else NAN))
            g[:] = 0.0
        self._sacc, self._why = {}, collections.Counter()
        self._sec = sec

    # ------------------------------------------------------------------------------------------ end of run
    def close(self, out=None):
        sim, rec = self.sim, self.rec
        if self._sec is not None:
            self._roll(self._sec, force=True)
        keep = ("gpus", "lanes", "done", "tps", "ttft50", "ttft90", "U", "U_ideal", "ctx_busy", "lat", "isl",
                "by_age", "mem", "eta", "raw_tib", "paths_gib", "paths_gibps", "link_util", "drops_gib", "H",
                "snapshots", "fa_tib", "snap_tib", "dir_calls", "dir_calls_per_req", "py_us_per_req", "requests",
                "wall_s", "summary", "source", "core")
        summ = {k: v for k, v in (out or {}).items() if k in keep}
        barrier = getattr(sim, "barrier", None)
        win = [barrier, barrier + 3600.0] if barrier is not None else None
        summ = _jsonable(summ)
        rec.update_meta(summary=summ, window=win, wall_s=getattr(sim, "wall", NAN),
                        metrics_bytes=rec.bytes_written)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x
