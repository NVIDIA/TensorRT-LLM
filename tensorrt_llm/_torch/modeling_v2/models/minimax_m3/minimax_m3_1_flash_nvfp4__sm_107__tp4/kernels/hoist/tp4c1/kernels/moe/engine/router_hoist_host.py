# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Router hoist: the post publishes each token's top-4 route into tagged route lines (RouteBuf) and the engine polls
them before its grid wait. Builds the fused engine (_c1_build) on those routes, the route-reading post adapter and the
host-side route checks."""

from __future__ import annotations

import contextlib
import inspect
import os
import sys
from types import SimpleNamespace

import torch

from . import router_hoist_weights as hw

REPL = 16  # route-line replicas: engine CTA bx polls replica bx % REPL
POLL_NS = 64  # the engine's route-line poll interval (ns)
EPS = 1e-6
BF16_QUARTER = 0x3E80  # bf16(0.25): seed weight of the placeholder routes
C1_PORTS = ("fused",)
_st = {}


class RouteBuf:
    """Per-layer route lines [REPL][maxt][16] int64 (u64 words 0..3 used) and row counters [maxt][32] int32, both
    local to the GPU. The post (lbv3r) is the only writer of both; the engine reads the lines."""

    def __init__(self, maxt: int, dev, repl: int = REPL):
        self.maxt, self.repl = maxt, repl
        self.route = torch.zeros(repl * maxt * hw.ROUTE_LINE_U64, dtype=torch.int64, device=dev)
        self.rctr = torch.zeros(maxt * hw.RCTR_STRIDE, dtype=torch.int32, device=dev)

    def lines(self) -> torch.Tensor:
        """[repl][maxt][16] view of the route lines (the engine ops reject the flat tensor)."""
        return self.route.view(self.repl, self.maxt, hw.ROUTE_LINE_U64)

    def tag(self) -> int:
        """The last published tag (rows move in lockstep: row 0's counter)."""
        return int(self.rctr[0].item())

    def host_publish(self, ids: torch.Tensor, w: torch.Tensor):
        """Publish [t, 4] routes from the host with tag = counter + 1, exactly as the post would: keeps the post's
        counter aligned with the engine's epoch across engine-only calls (the factory's build-time compile call)."""
        t = ids.shape[0]
        tag = self.tag() + 1
        words = hw.pack_route(tag, ids.to(self.route.device), w.to(self.route.device))
        v = self.route.view(self.repl, self.maxt, hw.ROUTE_LINE_U64)
        v[:, :t, : hw.TOP_K] = words.unsqueeze(0)
        self.rctr.view(self.maxt, hw.RCTR_STRIDE)[:, 0] = tag
        return tag


def check_route_alignment(rb: RouteBuf, epochs: torch.Tensor, ncta: int) -> None:
    """Debug assert (after a sync): every routed CTA's epoch equals the post's counter, else the next engine call
    waits for a tag that never comes (HANG_DBG stamp 57)."""
    ep = epochs[:ncta].cpu()
    if not bool((ep == rb.tag()).all()):
        raise RuntimeError(
            f"hoist: route counter {rb.tag()} != engine epochs {ep.unique().tolist()}"
        )


def route_giveup_rows(route_dbg: torch.Tensor, t: int) -> list[int]:
    """Rows of the consumed routing (route_dbg, CTA 0's view) that are the route poll's give-up fallback: experts 0..3
    with all four weights 0. Real routing never yields four zero weights (they sum to the route scale)."""
    rd = route_dbg[:t].cpu()
    ids = torch.arange(hw.TOP_K, dtype=rd.dtype)
    return [
        i
        for i in range(rd.shape[0])
        if not bool(rd[i, 4:8].any()) and torch.equal(rd[i, :4].sort().values, ids)
    ]


def check_route_consumed(st, t: int, who: str) -> None:
    """Raise if CTA 0 consumed the give-up fallback route for any row (the engine would have served weight-0
    experts)."""
    rows = route_giveup_rows(st.route_dbg, t)
    if rows:
        raise RuntimeError(
            f"hoist {who}: the route poll gave up on rows {rows} and fell back to experts 0..3 at weight "
            "0 (no post published this call's route lines)"
        )


def _seed_routes(t, dev):
    """Placeholder routes for engine calls no post feeds (build-time compile call): experts 0..3, weight 0.25."""
    return torch.arange(hw.TOP_K, device=dev).repeat(t, 1), torch.full(
        (t, hw.TOP_K), 0.25, device=dev
    )


def _seed_table(t, dev):
    ids = torch.arange(hw.TOP_K, device=dev, dtype=torch.int32).repeat(t, 1)
    return ((ids << 16) | BF16_QUARTER).contiguous()


def _rank_world():
    import torch.distributed as dist

    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _bucket(t):
    return 8 if t <= 8 else 16 if t <= 16 else 48


# ----------------------------------------------------------------------------- engine build adapters
class _LayerProxy:
    """run()-kwarg form of the route binding: lay(hidden, out, arp) -> state.run(lay, ..., **kw)."""

    def __init__(self, lay, kw):
        self._lay, self._kw = lay, kw

    def __call__(self, hidden, out=None, arp=None):
        return self._lay.state.run(self._lay, hidden, out, arp=arp, **self._kw)

    def __getattr__(self, k):
        return getattr(self._lay, k)


@contextlib.contextmanager
def _route_kwargs(cls, on_layer=None, **kw):
    """Bind route_lines / rt_tab when the factory creates the layer, so its build-time compile call already reads them:
    op.layer(...) kwargs if the port takes them there (r0), else run(...) (x0's op16). on_layer(state) runs right
    after the state's layer() returns, i.e. after the state exists and before the factory's compile call."""
    kw = {k: v for k, v in kw.items() if v is not None}
    if not kw:
        yield
        return
    orig = cls.layer
    at_layer = all(k in inspect.signature(orig).parameters for k in kw)
    if not at_layer and not all(k in inspect.signature(cls.run).parameters for k in kw):
        raise RuntimeError(
            f"hoist: {cls.__module__}.{cls.__name__} takes {sorted(kw)} at neither layer() nor run(): "
            "wrong engine port (H4_DL_PORT / H9_C2_PORT)?"
        )

    def layer(self, *a, **k):
        lay = orig(self, *a, **k, **kw) if at_layer else _LayerProxy(orig(self, *a, **k), kw)
        if on_layer is not None:
            on_layer(self)
        return lay

    cls.layer = layer
    try:
        yield
    finally:
        cls.layer = orig


def _c1_port(want=C1_PORTS):
    from . import fused_die_local_host as dl

    name = os.path.basename(os.path.normpath(dl.DL_PORT))
    if name not in want:
        raise RuntimeError(
            f"hoist: the fused engine directory must be one of {'|'.join(want)} (got {dl.DL_PORT})"
        )
    return dl


def _c1_build(blk, reg, cfg, *, shared_ctas_le4=None, **route):
    """The shipped fused engine (fused_die_local_host.build_shipped) with extra engine cfg and route bindings."""
    dl = _c1_port()
    op = dl._op_dl()
    with _route_kwargs(op.M3MoeState, **route):
        return dl.build_shipped(blk, reg, cfg, shared_ctas_le4=shared_ctas_le4)


def _state_c1(blk):
    return blk.h4_state


def _hold(blk):
    """The push-hold dict of the engine factory that last registered blk.ffn_out (its fn pushes with hold["arp"])."""
    for name in (
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.kernels.hoist.tp4c1.kernels.moe.engine.fused_host",
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.kernels.hoist.tp4c1.kernels.moe.engine.expert_local_host",
    ):
        mod = sys.modules.get(name)
        if mod is None or not hasattr(mod, "_push_reg"):
            continue
        reg = mod._push_reg().get(id(blk.ffn_out))
        if reg is not None and reg[2] is blk.ffn_out:
            return reg[0]
    return None


# ----------------------------------------------------------------------------- engine factories (generic cores)
def _check_pairing(blk, who):
    """o_proj rh <-> post_rh on the same blk, both directions (the o_proj factory is built first, the post second)."""
    op_rh = getattr(blk, "h9_oproj_rh", None)
    post_rh = getattr(blk, "h9_post_rh", False)
    if op_rh is not None and not op_rh.solo and not post_rh:
        raise RuntimeError(
            f"h9 hoist {who} L{blk.layer_idx}: o_proj router role without make_post_rh on this layer "
            "(an unpaired rh o_proj; tier C must use make_oproj_rh_solo)"
        )
    if post_rh and (op_rh is None or op_rh.solo):
        raise RuntimeError(
            f"h9 hoist {who} L{blk.layer_idx}: make_post_rh without make_oproj_rh on this layer"
        )


def _check_dl_grid(st):
    """R11: roles by SM (C1 dl, C2 XL die roles) need one CTA per SM: grid == SM count, and the
    die split needs SM count % 4 == 0."""
    cfg = getattr(st, "config", {}) or {}
    if not (cfg.get("dl") or cfg.get("xl_smid") or cfg.get("xl_s0")):
        return
    mod = st.mod
    grid = int(st.num_ctas) + int(getattr(mod, "NXTRA", getattr(mod, "NSH", 0)))
    sms = torch.cuda.get_device_properties(st.device).multi_processor_count
    if grid != sms or sms % 4:
        raise RuntimeError(
            f"h9 hoist R11: DL roles need grid ({st.num_ctas} + {grid - int(st.num_ctas)}) == SM count "
            f"({sms}) and SM count % 4 == 0"
        )


def _align_for_compile(rb, st, blk):
    """Before the factory's compile call: read the new state's routed epochs (must be uniform), clear the lines, set the
    counter to that epoch and publish once, so the call finds tag = epoch + 1 however often the post published
    before."""
    n = int(getattr(st, "num_ctas", st.epochs.numel()))
    ep = st.epochs[:n].cpu()
    if ep.numel() == 0 or not bool((ep == ep[0]).all()):
        raise RuntimeError(
            f"h9 hoist L{blk.layer_idx}: engine epochs not uniform before the compile call "
            f"{ep.unique().tolist()}: cannot align the route counter"
        )
    rb.route.zero_()
    rb.rctr.view(rb.maxt, hw.RCTR_STRIDE)[:, 0] = int(ep[0])
    tag = rb.host_publish(*_seed_routes(blk.t, blk.normed2.device))
    if tag != int(ep[0]) + 1:
        raise RuntimeError(
            f"h9 hoist L{blk.layer_idx}: seeded tag {tag} != engine epoch {int(ep[0])} + 1"
        )


def _ext(blk, arm, build, state_of, extra=None):
    """The engine on the post's tagged route lines (ext_route 1), built and checked: the build-time compile call
    consumed exactly the seeded publish, and the engine's b1_x4 matches this layer's post."""
    _check_pairing(blk, arm)
    rh = getattr(blk, "h9_hoist", None)
    if rh is None:
        raise RuntimeError(
            f"h9 hoist {arm}: this layer's boundary_post is not an lbv3r post (plugins.h9.hoist:"
            "make_post_rh): nothing would publish the route lines and the engine hangs"
        )
    rb = rh.rb
    cfg = dict(
        extra or {},
        ext_route=1,
        xstage=0,
        pad_x=1,
        route_repl=rb.repl,
        route_poll_ns=POLL_NS,
        route_maxt=rb.maxt,
    )
    fb = build(
        blk,
        f"blks_h9h{arm}x",
        cfg,
        route_lines=rb.lines(),
        rctr=rb.rctr,  # R9: the engine's post-wait check
        on_layer=lambda st: _align_for_compile(rb, st, blk),
    )
    sb = state_of(blk)
    _check_dl_grid(sb)
    check_route_alignment(
        rb, sb.epochs, sb.num_ctas
    )  # the compile call consumed exactly the seeded publish
    check_route_consumed(
        sb, blk.t, arm
    )  # the seeded weights are 0.25, so a zero-weight row is a give-up
    from ...comm.allreduce_norm_quant import router_exchange as lbh

    # K-POST: an X4 post needs a b1_x4 engine and back (b1x4.py checks the tensors)
    lbh.check_x4_pair(blk, bool(getattr(sb, "b1_x4", 0)))
    return fb


ARRIVE_ALL = {
    "arrive_all": 1
}  # R10 (K-SAFE): routed CTAs wait for the idle arrivals; r1 asserts it off at nidle 0


# ----------------------------------------------------------------------------- post (lbv3r) and o_proj adapters
def _arm_label(blk, kind):
    """lbh hang-record arm: "rh" + post kind + this process's build index, so two builds never share a record."""
    key = ("armb", kind)
    if blk.layer_idx == 0 or key not in _st:
        _st[key] = _st.get(key, -1) + 1
    return f"rh-{kind}-b{_st[key]}"


def _route_state(blk):
    """The layer's RouteBuf (maxt = M = the engine's route_maxt); the engine factory finds it on blk."""
    rb = RouteBuf(blk.t, blk.normed2.device, REPL)
    blk.h9_hoist = SimpleNamespace(rb=rb)
    return blk.h9_hoist


def _no_rh_oproj(blk, who):
    op_rh = getattr(blk, "h9_oproj_rh", None)
    if op_rh is not None and not op_rh.solo:
        raise RuntimeError(
            f"h9 hoist {who} L{blk.layer_idx}: this layer's o_proj is the router role (make_oproj_rh): "
            "its post must be make_post_rh"
        )


def make_post_rh(blk):
    """full trio: lbv3r polls the o_proj's tagged router partials (rx v2 slot of this blk), routes and publishes into
    this layer's RouteBuf. Pairs only with make_oproj_rh on the same blk (checked here and by the engine factory)."""
    from ...comm.allreduce_norm_quant import router_exchange as lbh

    op_rh = getattr(blk, "h9_oproj_rh", None)
    if op_rh is None or op_rh.solo:
        raise RuntimeError(
            f"h9 hoist make_post_rh L{blk.layer_idx}: the o_proj of this layer is not make_oproj_rh"
        )
    rh = _route_state(blk)
    blk.h9_post_rh = True
    fn = lbh.post_rh(blk, rh.rb, npart=op_rh.slot.npart, arm=_arm_label(blk, "rh"))
    assert lbh.rx_slot(blk, op_rh.slot.npart) is op_rh.slot, (
        "post_rh and o_proj rh must share one rx slot"
    )
    return fn


def _boundary_claim():
    """R13: True for the first tagged-buffer factory of a build (none of them has run since the previous claim)."""
    first = not _st.get("rh_building")
    _st["rh_building"] = True
    return first
