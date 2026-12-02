# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Builds one fused engine state per layer (make_k3) and keeps the push registry the next layer's front reads."""

import torch

_st = {}


def _g3():
    from ...comm.allreduce_norm_quant import lamport_allreduce_host as g3

    return g3


def _bucket(t):
    return 8 if t <= 8 else 16 if t <= 16 else 48


def _push_reg():
    return _st.setdefault("pushed", {})


V5 = {"sf2_w6": 1, "b2buf": 1, "stages": 16, "smem_slack": 3584}


def make_k3(blk, cfg_over=None, reg="blks", *, op, sharded=False, shared_ctas_le4=None):
    mw, t = blk.mw, blk.t
    if t > 8:
        raise ValueError("H4 make_k3: rows <= 8")
    dev = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    tp2 = mw.inter > 768
    big = t > 4
    if shared_ctas_le4 is not None and not big:
        nsh = shared_ctas_le4
    else:
        nsh = 48 if tp2 else 24  # shared-expert CTAs
    ncta = sms - nsh
    extra = {"early0": 0} if (big and tp2) else {}
    if cfg_over:
        extra = dict(extra, **cfg_over)
    if tp2 and not sharded:
        extra.setdefault(
            "sfa_bulk", 1
        )  # FC1 scales pre-spliced: one bulk copy per stage (-1 us/layer, bit-exact)
    extra.setdefault(
        "roll_fc2", 1
    )  # FC2 k-tile loops rolled: i-cache hot (C1 -2.2, C2 -4.1 us/layer, bit-exact)
    # the finalize pushes its rows into the next boundary's lamport slots
    g3 = _g3()
    ext, wss = g3._pr(1)
    arp, peers, ar_v3 = op.push_params_v3(ext.push_params_bytes(wss[_bucket(t)]), dev)
    blk.h4_peers = peers  # keep the peer-pointer array alive
    st = op.M3MoeState(
        dev,
        num_tokens=t,
        num_ctas=ncta,
        shared=True,
        n_shared=nsh,
        extra_cfg=extra or None,
        ar_v3=ar_v3,
        sharded=sharded,
        sharded_scales_full=sharded,
    )
    sw = (mw.shared_gu.w, mw.shared_gu.s, mw.shared_dn.w, mw.shared_dn.s)
    sc = (
        mw.g1_alphas,
        mw.g1_scale_c,
        mw.gemm1_alpha,
        mw.gemm1_beta,
        mw.gemm1_clamp_limit,
        mw.g2_alphas,
        mw.bias,
    )
    kw = dict(router_weight=mw.router, fc31_input_scale=mw.a1_gscale.reshape(1), shared_weights=sw)
    if sharded:
        from . import expert_shards as g1e

        sh = g1e._shards(mw)
        lay = st.layer(*sh[0], *sc, shard1=sh[1], **kw)
    else:
        lay = st.layer(*mw.experts, *sc, **kw)
    blk.h4_state = st
    _st.setdefault("states", []).append(st)
    lay(blk.normed2, out=blk.ffn_out)  # compile outside capture (no push: the slots stay untouched)
    torch.cuda.synchronize()
    # push only when a later boundary_in claims these rows (the last layer has no consumer: unconsumed pushes would
    # race the next step's layer-0 boundary on the same slots); read at capture time, after every layer is built
    base = torch.zeros(8, dtype=torch.int64, device=dev)
    pfq = bool(
        extra.get("pf_next")
    )  # H4_CFG {"pf_next":1,"pf_where":1}: shared CTAs prefetch the next layer's QKV
    pf2 = bool(extra.get("pf_fc2")) and not sharded
    if pf2:  # arp[7]: the FC2 weight base for the engine's routing-time L2 prefetch
        base[7] = mw.experts[2].data_ptr()
        arp[7] = mw.experts[2].data_ptr()
    blk.h4_arp0 = base
    hold = {"arp": base if (pf2 or pfq) else None}
    blks = _st.setdefault(reg, [])
    blks.append(blk)
    pfs = {}

    def pf_init():
        # the next layer's QKV weight + scales (K1 reads them first after this engine): table for arp[6] / arp[7]
        if pfs or not pfq:
            return
        i = next(k for k, b in enumerate(blks) if b is blk)
        nx = blks[(i + 1) % len(blks)].aw.qkv
        segs = [nx.w, nx.s]
        tb = torch.tensor(
            [v for t_ in segs for v in (t_.data_ptr(), t_.numel() * t_.element_size())],
            dtype=torch.int64,
            device=dev,
        )
        pfs["tb"] = tb
        for a_ in (base, arp):
            a_[6] = tb.data_ptr()
            a_[7] = len(segs)

    _push_reg()[id(blk.ffn_out)] = (hold, arp, blk.ffn_out)  # the tensor ref pins the id

    def fn():
        if pfq and not pfs:
            pf_init()  # first (eager) call: every layer is built by then
        lay(blk.normed2, out=blk.ffn_out, arp=hold["arp"])

    return fn
