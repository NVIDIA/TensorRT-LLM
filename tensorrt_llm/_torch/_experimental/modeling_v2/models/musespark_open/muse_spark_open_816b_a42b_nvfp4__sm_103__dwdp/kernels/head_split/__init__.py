# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ctx lever ``ctx_head_split``: the model side of the context head split (sink: ``sink``; forward: ``runtime``)."""

from __future__ import annotations

from typing import Any

from tensorrt_llm.logger import logger

from ...dispatch import TAG


def fuse_eligible(q_lens: tuple, kv_lens: tuple) -> bool:
    """Lengths FUSE serves (``FuseKernel.decide_forced`` builds these): at least one chunk, every chunk non-empty, every
    KV length covering its chunk. Host arithmetic only."""
    return (
        bool(q_lens)
        and len(q_lens) == len(kv_lens)
        and all(int(q) >= 1 and int(kv) >= int(q) for q, kv in zip(q_lens, kv_lens))
    )


def call_fuse_ratio(route: Any, q_lens: tuple, kv_lens: tuple) -> float:
    """The sink's FUSE ratio of a rank's whole call: ``route.fuse_ratio`` at the route's FUSE kernel (SMs, served MMA K,
    SM number); 1.0 without a FUSE route. Where the route has the ``context_mi_fmha`` kernel and MI would take the call
    unsplit, FUSE's term over MI's: the plan then charges a split owner the FUSE it must run instead of MI (its owner
    pushes from inside a FUSE call). The MI decision is cached per length tuple, so the route reuses it."""
    from ..context_fuse_fmha import route as _fuse_route

    fuse = getattr(route, "fuse", None)
    if fuse is None:
        return 1.0
    q, kv = tuple(int(x) for x in q_lens), tuple(int(x) for x in kv_lens)
    mi = getattr(route, "mi", None)
    if mi is not None:
        from .. import context_mi_fmha as _mi

        bound = mi.decide(
            q, kv, sum(q), lambda: _fuse_route.served_us(q, kv, fuse.sms, fuse.mma_k, fuse.sm)
        )
        if bound is not None:
            return _fuse_route.fuse_us(q, kv, fuse.sms, fuse.mma_k, fuse.sm) / _mi.mi_us(
                bound.plan, mi.sm
            )
    return _fuse_route.fuse_ratio(q, kv, fuse.sms, fuse.mma_k, fuse.sm)


def call_kept_ratio(route: Any, q_lens: tuple, kv_lens: tuple) -> tuple:
    """The sink's kept ratio of a rank's whole call: with ``mi_head_split`` (A+) armed, a split owner whose kept KV-head
    count K is in ``context_mi_fmha.OWNER_KEPT`` runs MI's kept-head plan where MI takes the call unsplit and it is in
    MI's domain (``decide_owner``'s own conditions, the same cached decision): ratio 1.0 for those K (bit K // 2 of the
    mask); every other K (and any call A+ does not take) runs FUSE, charged ``call_fuse_ratio``. (1.0, 0) otherwise."""
    from ..context_fuse_fmha import route as _fuse_route

    fuse = getattr(route, "fuse", None)
    mi = getattr(route, "mi", None)
    if fuse is None or mi is None or not getattr(mi, "aplus", False):
        return 1.0, 0
    from .. import context_mi_fmha as _mi

    q, kv = tuple(int(x) for x in q_lens), tuple(int(x) for x in kv_lens)
    if not _mi.in_domain(q):
        return 1.0, 0
    bound = mi.decide(
        q, kv, sum(q), lambda: _fuse_route.served_us(q, kv, fuse.sms, fuse.mma_k, fuse.sm)
    )
    return (1.0, _mi.owner_kept_mask()) if bound is not None else (1.0, 0)


def install(text_model: Any, mapping: Any) -> Any:
    """Make the sink and the runtime on ``text_model`` (``_d8_head_split``) and point every global attention layer at
    it. Collective (MNNVL fabric allocation): every rank of the TP group calls it at construction."""
    from ...layers import _attentions
    from ...ops.attention.context_fuse_fmha import context_fuse_fmha
    from . import runtime as _runtime
    from . import sink as _sink

    globals_ = sorted(
        (a for a in _attentions(text_model) if not a.is_sliding), key=lambda a: a.layer_idx
    )
    if len(globals_) != _runtime.NUM_GLOBAL:
        raise ValueError(
            f"{TAG} dep8 ctx_head_split: {len(globals_)} global layers, expected {_runtime.NUM_GLOBAL}"
        )

    def fuse_takes(q_lens: tuple, kv_lens: tuple) -> bool:
        """Whether FUSE can serve a pure context call of these lengths on every global layer: each layer's route is
        FUSE's and not refused at runtime, and the lengths are ones FUSE runs (``fuse_eligible``). ELIGIBILITY, not the
        cost model's preference: the owner's call of a split runs FUSE even where the model would keep the
        context kernel (``LayerContextFmhaFuse.forced_for_split_owner``); unsplit calls keep the model's choice."""
        from ..context_fuse_fmha import route as _fuse_route
        from ..context_gen_fmha import route as _gen_route

        fuse = None
        for a in globals_:
            r = getattr(a, "_d8_ctx_fmha", None)
            if not isinstance(r, _fuse_route.LayerContextFmhaFuse):
                return False
            refused = r.refused if r.refused is not None else (_gen_route.runtime_refusal(a) or "")
            if refused:  # (computed, not stored: the route's own first call still logs its warning)
                return False
            fuse = r.fuse
        return fuse is not None and fuse_eligible(tuple(q_lens), tuple(kv_lens))

    def fuse_ratio(q_lens: tuple, kv_lens: tuple) -> float:
        """``call_fuse_ratio`` on the first global layer's route (every global layer shares its FUSE / MI kernels)."""
        return call_fuse_ratio(getattr(globals_[0], "_d8_ctx_fmha", None), q_lens, kv_lens)

    def kept_ratio(q_lens: tuple, kv_lens: tuple) -> tuple:
        """``call_kept_ratio`` on the first global layer's route."""
        return call_kept_ratio(getattr(globals_[0], "_d8_ctx_fmha", None), q_lens, kv_lens)

    sink = _sink.HeadSplitSink(
        mapping.tp_rank, mapping.tp_size, fuse_takes, fuse_ratio=fuse_ratio, kept_ratio=kept_ratio
    )
    rt = _runtime.HeadSplitRuntime(
        sink, mapping, context_fuse_fmha, [a.layer_idx for a in globals_]
    )
    rt.mma_k_of = lambda: globals_[0]._d8_ctx_fmha.fuse.mma_k
    text_model._d8_head_split = rt
    for a in globals_:
        a._d8_head_split = rt
    _runtime.ACTIVE = rt
    logger.info(
        f"{TAG} dep8 ctx lever ctx_head_split: global layers {[a.layer_idx for a in globals_]} follow the "
        "executor's per-step head-split plan (RuntimeHooks.head_split); no plan or a "
        "refused one = today's path"
    )
    return rt
