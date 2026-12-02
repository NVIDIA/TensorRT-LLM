# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Router exchange between the o_proj router CTAs and the routing post: rx workspaces and slots, the routing-post
factory, the NVFP4 hand-off buffers and the hang record written at exit.

Knobs (bound at load): H9_RH_ROLL (TP2 rolled routing path; the router variant binds 0), H9_RH_DEADLINE_NS (rx poll
deadline; seams.install binds the target's hang cap), TMPDIR / RANK (base_knobs). The post always writes the engine's
NVFP4 activation (x4), with cluster width CL and RX_SLOTS rx slots per bucket.
"""

from __future__ import annotations

import atexit
import hashlib
import logging
import os
import struct
import tempfile

import torch
import torch.distributed as dist

from ....runtime.knobs import KNOBS as _K
from ....toolchain.paths import csrc_dir
from ...moe.engine import router_hoist_weights as hw
from . import allreduce_norm_quant_host as lb

_log = logging.getLogger(__name__)

_HERE = csrc_dir("comm", "allreduce_norm_quant")
SRC = os.path.join(_HERE, "allreduce_norm_quant_route_ext.cu")
HDRS = (
    "allreduce_norm_quant_route_ext.cu",
    "allreduce_norm_quant_route.cuh",
    "allreduce_norm_quant.cuh",
    "lamport_exchange.cuh",
)
EPS = 1e-6
NPART = hw.NPART
TDBG_W = 4  # rh::TDBG_W: entry, routing start, published, CTA end (globaltimer ns)
MAXRP = 6  # rh::MAXRP: world * npart
RCTR_STRIDE = hw.RCTR_STRIDE
CL = 8  # the post's cluster width (rows per cluster)
RX_SLOTS = 128  # rx slots per prx bucket (one per (o_proj rh, post_rh) pair)
_st = {}
_COUNTERS = []  # tensors rx_reset_all zeroes: every post_rh rxc + registered writer counters
_SLOTS = {}  # id(blk) -> RxSlot (single owner)
_RXC = []  # (blk, rxc, arm) of every post_rh: the hang records at exit are read from these


def src_hash() -> str:
    """sha1 over the extension source and every header it includes: torch's JIT key hashes only SRC."""
    h = hashlib.sha1(usedforsecurity=False)
    for f in HDRS:
        with open(os.path.join(_HERE, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:12]


def ext():
    """Build/load once per process (rank 0 first, as lbcore.ext); the header hash is in the name and the flags."""
    if "ext" not in _st:
        from torch.utils.cpp_extension import load

        hh = src_hash()
        bd = os.path.join(_K.get("TMPDIR", tempfile.gettempdir()), "h9lbh-build-" + hh)
        os.makedirs(bd, exist_ok=True)

        def _load():
            return load(
                name="h9_lbh_" + hh,
                sources=[SRC],
                build_directory=bd,
                verbose=False,
                extra_cuda_cflags=[
                    "-O3",
                    "-std=c++20",
                    "-gencode=arch=compute_107a,code=sm_107a",
                    f"-DH9_HDR_HASH=0x{hh}",
                ],
                extra_cflags=["-O3", "-std=c++20"],
            )

        if dist.is_initialized():
            if dist.get_rank() == 0:
                _st["ext"] = _load()
            dist.barrier()
            if dist.get_rank() != 0:
                _st["ext"] = _load()
        else:
            _st["ext"] = _load()
    return _st["ext"]


def prx_spec(t):
    """(push-params bytes, rank, world, maxt) of the prx bucket the o_proj pushes into (lb._prx_ws: k2.prx_ws). rank and
    world come from here (not dist), the same source as the o_proj's push spec."""
    pext, w = lb._prx_ws(t)
    pp = pext.push_params_bytes(w)
    rank, world, maxt, cluster, ndst = struct.unpack_from("5i", bytes(pp[:92].tolist()), 72)
    assert cluster == 4 and ndst == world, (cluster, ndst, world)
    return pp, rank, world, maxt


def _gloo():
    if "gloo" not in _st:
        _st["gloo"] = dist.new_group(backend="gloo")
    return _st["gloo"]


class RxWorkspace:
    """rx v2 of one prx bucket: u64 [nslots][maxt][world][npart][128] = tag << 32 | fp32, zero
    at creation and after rx_reset_all. One slot per (o_proj rh, post_rh) pair, so no other layer or arm ever writes
    an address this pair reads (per-pair tags alone would collide: every layer counts calls from 1)."""

    def __init__(self, rank: int, world: int, maxt: int, npart: int, nslots: int):
        e = ext()
        assert world * npart <= MAXRP, (world, npart)
        assert dist.get_world_size() == world, "rx workspace: prx world != process group world"
        self.rank, self.world, self.maxt, self.npart, self.nslots = rank, world, maxt, npart, nslots
        self.slot_words = maxt * world * npart * hw.E
        self.rx, h = e.router_exchange_create(rank, world, maxt, npart, nslots)
        got = [None] * world
        dist.all_gather_object(got, (rank, h.tolist()), group=_gloo())
        by = dict(got)
        assert sorted(by) == list(range(world)), f"rx workspace: prx ranks {sorted(by)}"
        self.bases0 = e.router_exchange_open(
            [torch.tensor(by[r], dtype=torch.uint8) for r in range(world)], rank, self.rx
        )
        self.bases0_host = [int(v) for v in self.bases0.cpu().tolist()]
        self.used = 0
        dist.barrier()

    def reset(self):
        """Zero the local rx words (stream-ordered; never during graph capture)."""
        ext()._router_exchange_reset(self.rx)


class RxSlot:
    """One (o_proj rh, post_rh) pair's rx slot: `bases` device int64 [world] (the o_proj's `rx_bases`), `bases_host`
    (allreduce_norm_quant_route), `maxt` (the o_proj MUST index rx with this, = the prx bucket), `index(t, src, part,
    e)` (u64 words), `rxc` device int32 [maxt][32] (the post's consumed-call counters, word 0 of row t; the o_proj's
    counter check reads rxc[0] post-wait: oep[bx] == rxc[0]). The slot owns rxc, so both factories see one tensor;
    rx_reset_all zeroes it."""

    def __init__(self, ws: RxWorkspace, k: int, layer: int):
        off = k * ws.slot_words * 8
        self.ws, self.k, self.layer = ws, k, layer
        self.maxt, self.world, self.npart = ws.maxt, ws.world, ws.npart
        self.bases_host = [b + off for b in ws.bases0_host]
        self.bases = torch.tensor(self.bases_host, dtype=torch.int64, device="cuda")
        self.rxc = torch.zeros(ws.maxt * RCTR_STRIDE, dtype=torch.int32, device="cuda")
        _COUNTERS.append(self.rxc)

    def index(self, t, src, part, e):
        return ((t * self.world + src) * self.npart + part) * hw.E + e


def rx_slot(blk, npart: int = NPART) -> RxSlot:
    """The rx slot of blk (allocated on first call by either factory, same order on every rank)."""
    s = _SLOTS.get(id(blk))
    if s is not None:
        assert s.npart == npart, (s.npart, npart)
        return s
    _, rank, world, maxt = prx_spec(blk.t)
    key = ("rx", maxt, npart)
    if key not in _st:
        _st[key] = RxWorkspace(rank, world, maxt, npart, RX_SLOTS)
    ws = _st[key]
    assert ws.used < ws.nslots, f"rx bucket {maxt}: out of slots ({ws.nslots})"
    s = RxSlot(ws, ws.used, blk.layer_idx)
    ws.used += 1
    _SLOTS[id(blk)] = s
    blk.h9_rx_slot = s  # keeps blk's id unique for the slot's lifetime
    return s


def register_counter(t: torch.Tensor):
    """A writer-side call counter (o_proj oep) that must restart with the reader's: zeroed by rx_reset_all."""
    assert t.is_cuda
    _COUNTERS.append(t)


def rx_reset_all():
    """Collective (every rank, same point): sync, zero every rx bucket and every registered counter (post rxc,
    writer oep), sync. Call at every arm boundary and after any o_proj rh call without its post_rh. Never in capture."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("lbh.rx_reset_all: refused during graph capture")
    ext()  # every rank loads the extension before the collective below
    torch.cuda.synchronize()
    tab = sorted((s.ws.maxt, s.k, s.layer) for s in _SLOTS.values())
    got = [None] * dist.get_world_size()
    dist.all_gather_object(got, tab, group=_gloo())
    if any(g != tab for g in got):
        raise RuntimeError("lbh.rx_reset_all: rx slot tables differ across ranks")
    dist.barrier()
    for k, ws in _st.items():
        if isinstance(k, tuple) and k[0] == "rx":
            ws.reset()
    for c in _COUNTERS:
        c.zero_()
    torch.cuda.synchronize()
    dist.barrier()


def _warm(call):
    """Build-time launch with rows = 0: one idle cluster that loads the module (no spinning launch may load it later)
    and touches no rx, prx slot, flag, counter or output, so it can never hang or desync the
    counters. A live-rows call at build time would wait for an o_proj push that never comes: never do that; harnesses
    that need a build-time call use fn.build_call()."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("router_exchange: post factories must be built outside graph capture")
    call(0)
    torch.cuda.synchronize()


def _roll():
    """H9_RH_ROLL=1: rolled routing path + world-2 polls (same ops, bitwise-equal outputs). Default 0."""
    return int(_K.get("H9_RH_ROLL", "0"))


X4_ROWS_MIN = (
    16  # x4 buffers hold max(blk.t, 16) rows; row strides are fixed (3072 B values, 384 B scales)
)


class X4Bufs:
    """One blk's post-x4 buffers (single owner, blk.h9_x4): q uint8 [rows][3072] packed e2m1 (low nibble = even
    column), sf uint8 [rows][384] e4m3 block-16 scales, both row-major; sfsc fp32 [1] = the layer's fc31_input_scale
    (blk.mw.a1_gscale). `post` is set when an X4 post factory was built on this blk (the pairing guard reads it)."""

    def __init__(self, blk):
        self.rows = max(blk.t, X4_ROWS_MIN)
        self.q = torch.zeros(self.rows, hw.H // 2, dtype=torch.uint8, device="cuda")
        self.sf = torch.zeros(self.rows, hw.H // 16, dtype=torch.uint8, device="cuda")
        self.sfsc = blk.mw.a1_gscale.reshape(1).float().contiguous()
        self.post = False


def x4_bufs(blk) -> X4Bufs:
    """blk's X4 buffers (created on first call by either factory; the engine's b1_x4 must read exactly these)."""
    b = getattr(blk, "h9_x4", None)
    if b is None:
        b = blk.h9_x4 = X4Bufs(blk)
    return b


def check_x4_pair(blk, engine_b1_x4: bool, x4_q=None, x4_sf=None, sfsc=None):
    """Build-time pairing guard (call after both of blk's factories are built): engine b1_x4 <=> blk's post is an X4
    post, and the engine reads the post's own q / sf tensors with the same sfsc value. A b1_x4 engine without its X4
    post reads a previous call's bytes, silently, so this must raise."""
    b = getattr(blk, "h9_x4", None)
    post = b is not None and b.post
    if bool(engine_b1_x4) != post:
        raise RuntimeError(
            f"hoist x4 pairing (layer {blk.layer_idx}): engine b1_x4={int(bool(engine_b1_x4))} but the "
            f"post {'writes' if post else 'does not write'} x4 (post factory)"
        )
    if not engine_b1_x4:
        return
    if x4_q is not None and x4_q.data_ptr() != b.q.data_ptr():
        raise RuntimeError(
            "hoist x4 pairing: engine x4 values are not this blk's post buffer (lbh.x4_bufs(blk).q)"
        )
    if x4_sf is not None and x4_sf.data_ptr() != b.sf.data_ptr():
        raise RuntimeError(
            "hoist x4 pairing: engine x4 scales are not this blk's post buffer (lbh.x4_bufs(blk).sf)"
        )
    if sfsc is not None and not torch.equal(sfsc.reshape(1).float().to(b.sfsc.device), b.sfsc):
        raise RuntimeError("hoist x4 pairing: engine fc31_input_scale != the post's sfsc")


def _kw(blk):
    """allreduce_norm_quant_route kwargs: roll (only when on: older ext builds / fakes lack it) and the x4 outputs (the
    post writes the engine's NVFP4 B1 activation into blk's X4 buffers)."""
    kw = {"roll": 1} if _roll() else {}
    b = x4_bufs(blk)
    b.post = True
    kw.update(x4_q=b.q, x4_sf=b.sf, x4_sfsc=b.sfsc)
    return kw


def _deadline():
    """The rx poll deadline (traps when it passes; hang_dbg 0)."""
    return int(_K.get("H9_RH_DEADLINE_NS", "2000000000")), 0


def _check_rb(blk, rb):
    assert rb.maxt == blk.t, (
        f"RouteBuf maxt {rb.maxt} != blk.t {blk.t} (rows >= t would never publish)"
    )
    owner = getattr(rb, "h9_owner", None)
    assert owner is None or owner == id(blk), "RouteBuf shared by two blks: one post per RouteBuf"
    rb.h9_owner = id(blk)
    assert rb.route.data_ptr() % 128 == 0 and rb.rctr.data_ptr() % 128 == 0
    assert 1 <= rb.repl <= 32


def post_rh(blk, rb, npart: int = NPART, cl: int | None = None, arm: str | None = None):
    """boundary_post for the full hoist: lbv3 (residual_out, normed2) + tagged rx poll (tag == rxc[t] + 1) + MiniMax2
    top-4 + publish into RouteBuf rb (hoist.RouteBuf, maxt == blk.t, one blk per RouteBuf). Pair with the o_proj
    router role writing rx_slot(blk).bases (tag = its per-CTA counter + 1, counter registered via register_counter)."""
    _check_rb(blk, rb)
    e, t = ext(), blk.t
    pp, _, _, _ = prx_spec(t)
    slot = rx_slot(blk, npart)
    rxc = slot.rxc
    bias = blk.mw.bias.float().contiguous()
    _RXC.append((blk, rxc, arm or "a"))
    dl, hang = _deadline()
    c = cl or CL
    rk = _kw(blk)
    blk.h9_rh = (slot, rxc, bias)  # keep alive

    def call(rows):
        e.allreduce_norm_quant_route(
            pp,
            rows,
            blk.residual_mid,
            blk.aw.post_norm,
            EPS,
            1,
            blk.normed2,
            blk.residual_out,
            None,
            None,
            c,
            slot.bases_host,
            rb.route,
            rb.rctr,
            bias,
            None,
            0,
            None,
            None,
            rb.repl,
            npart,
            rxc,
            dl,
            hang,
            **rk,
        )

    _warm(call)

    def fn():
        call(t)

    fn.build_call = lambda: call(0)
    return fn


def _loud(what, ex):
    _log.error("H9 LBH DUMP FAILED (%s): %r", what, ex, exc_info=ex)


def _rows(x, t, w):
    """Row-major [*, w] view of a buffer sized for any maxt >= t, cut to t rows (buffers are sized by the bucket's or
    the RouteBuf's maxt, rows by blk.t)."""
    return x.reshape(-1, w)[:t]


def collect(rxc_list=None):
    """{arm: {"hang": [...]}}: the rx deadline records of every post (CPU tensors work too), each under its own try."""
    rxc_list = _RXC if rxc_list is None else rxc_list
    per_arm = {}
    for blk, rxc, arm in rxc_list:
        try:
            x = _rows(rxc, blk.t, RCTR_STRIDE)[:, :4].cpu()
            if bool(
                (x[:, 1] != 0).any()
            ):  # [consumed tag, deadline hits, expected tag, observed stale tag]
                per_arm.setdefault(arm, {"hang": []})["hang"].append(
                    {
                        "layer": blk.layer_idx,
                        "blk": f"{blk.layer_idx}:{id(blk):x}",
                        "rows": x.tolist(),
                    }
                )
        except Exception as ex:  # noqa: BLE001
            _loud(f"hang record layer {getattr(blk, 'layer_idx', '?')}", ex)
    return per_arm


def write(per_arm, out, rk):
    """One file per (kind, arm), each under its own try. Returns the paths written."""
    import json

    done = []
    for arm, a in per_arm.items():
        if not a["hang"]:
            continue
        path = os.path.join(out, f"h9_rh_hang_{arm}_r{rk}.json")
        try:
            with open(path, "w") as f:
                json.dump(a["hang"], f)
            done.append(path)
        except Exception as ex:  # noqa: BLE001
            _loud(path, ex)
    return done


# The hang record at exit, an always-on diagnostic with no environment switch.
# Why it exists: when a routing post's rx poll passes its deadline (H9_RH_DEADLINE_NS, bound at load to the target's
# hang cap), the post's counters [consumed tag, deadline hits, expected tag, observed stale tag] are the only record of
# which router CTAs never arrived; ``_dump`` writes them to h9_rh_hang_<arm>_r<rank>.json in the working directory.
# Default: on; it reads the counters after the run, writes nothing unless a deadline was hit, and changes no
# computation. Turn it off: no switch does; a run without a deadline hit writes no file.
def _dump():
    if not _RXC:
        return
    try:
        rk = dist.get_rank() if dist.is_initialized() else 0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception as ex:  # noqa: BLE001
        _loud("sync / rank", ex)
        rk = int(_K.get("RANK", "0"))
    write(collect(), ".", rk)


atexit.register(_dump)
