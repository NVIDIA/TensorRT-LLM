# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode routed-MoE dispatch (the engine's fast_ops.moe_experts 'auto' below T_HI) and warm-up.

Adapted from cz-inference-engine 04989526 recipes/deepseek_v41/fast_ops.py:1203-1284 (moe_experts_auto,
moe_auto_impl, PAIRS_MAX_PERSIST = 47 with persist served): T * top_k <= 47 (T <= 7) -> pairs.py, 48 ..
2048 (T 8 .. 341) -> persist.py, above -> None (the caller's prefill path). Crossover (engine idea 377, jobs
2565 / 2577 / 2632): persist beats pairs from T = 8 with router routing (b=8 decode step 10.65 -> 10.07 ms);
pairs win at T <= 4 at every routing.
"""

from __future__ import annotations

from typing import Iterable, Optional

import torch

from ..common import counters as _cnt
from .pairs import PAIRS_MAX, routed_decode_pairs
from .pairs import supported as pairs_supported
from .persist import ready as persist_ready
from .persist import reduce_rows, routed_decode_persist, routed_decode_persist_rows  # noqa: F401
from .route import DECODE_MAX_PAIRS, N_ROUTED, RouteDecode
from .weights import RoutedExpertWeights, SharedTPWeights


def impl_for(t: int, topk: int) -> Optional[str]:
    """'pairs', 'persist' or None for T tokens (host-side)."""
    p = t * topk
    if p <= 0:
        return None
    if p <= PAIRS_MAX:
        return "pairs"
    if p <= DECODE_MAX_PAIRS:
        return "persist"
    return None


def available(x: torch.Tensor, topk: int, w: RoutedExpertWeights) -> Optional[str]:
    """Host-side pre-check (no launch, no sync): the impl routed_moe_decode(x, indices [T, topk], ...) will run
    ('pairs' / 'persist'), or None (then route and run the existing path). Call it before routing, so a decode
    step never routes twice."""
    impl = impl_for(x.shape[0], topk) if x.dim() == 2 else None
    if impl == "pairs":
        return impl if pairs_supported(x, torch.empty((x.shape[0], topk), device="meta"), w) else None
    if impl == "persist":
        return impl if persist_ready(x, topk, w) else None
    return None


def routed_moe_decode(x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor, w: RoutedExpertWeights, *,
                      enable_pdl: bool = True, routing: Optional[RouteDecode] = None, pad=None,
                      add: Optional[torch.Tensor] = None, out_dtype: torch.dtype = torch.float32,
                      capturing: Optional[bool] = None) -> Optional[torch.Tensor]:
    """This rank's routed partial y [T, D] (FP32 by default) for x [T, D] BF16, indices / weights [T, top_k]
    (global expert ids, FP32 route weights incl. routed_scaling_factor), or None when neither decode path
    applies (the caller runs its existing routed MoE). See persist.routed_decode_persist for routing / pad /
    add. ``routing`` forces persist (the router already produced its routing pack)."""
    impl = "persist" if routing is not None else impl_for(*indices.shape) if indices.dim() == 2 else None
    if impl == "pairs":
        return routed_decode_pairs(x, indices, weights, w, add=add, out_dtype=out_dtype)
    if impl == "persist":
        return routed_decode_persist(x, indices, weights, w, enable_pdl=enable_pdl, routing=routing, pad=pad,
                                     add=add, out_dtype=out_dtype, capturing=capturing)
    return None


def warmup(w: RoutedExpertWeights, *, topk: int, token_counts: Iterable[int], enable_pdl: bool = True,
           gate_weight: Optional[torch.Tensor] = None, gate_bias: Optional[torch.Tensor] = None,
           route_scale: float = 1.0, shared: Optional[SharedTPWeights] = None) -> None:
    """Eager, once, after load and before any CUDA-graph capture (it asserts it is not capturing): allocates the
    shared counter pool (ops/common/counters.py), compiles every Triton specialization the captured calls take
    (the PDL and TMA variants included, by running them with capturing=True; Triton specializes on T, so pass the
    exact CUDA-graph batch sizes), and records the persistent kernel's measured occupancy (cps) so the captured grid
    uses it. Counter regions for the capture streams are carved from the pool at capture time (no allocation), so
    one call on any stream suffices. Also warms the shared-expert split when ``shared`` is given and the router
    (gate_bf16 / gate_route) when ``gate_weight`` / ``gate_bias`` are given. token_counts: decode T values."""
    from . import router as _router
    from . import shared_tp as _shared
    assert not torch.cuda.is_current_stream_capturing(), "warm-up must run eagerly"
    dev = w.w13.device
    _cnt.ensure_pool(dev)
    for t in sorted(set(int(v) for v in token_counts)):
        if t <= 0:
            continue
        g = torch.Generator(device=dev).manual_seed(t)
        x = (torch.randn(t, w.hidden, device=dev, generator=g) * 0.1).to(torch.bfloat16)
        n_total = max(N_ROUTED, w.e0 + w.num_local)      # local and other ranks' experts, as in serving
        ids = torch.stack([torch.randperm(n_total, device=dev, generator=g)[:topk] for _ in range(t)])
        ids = ids.to(torch.int32)
        wts = torch.full((t, topk), 1.0 / topk, dtype=torch.float32, device=dev)
        for cap in (False, True):
            routed_moe_decode(x, ids, wts, w, enable_pdl=enable_pdl, capturing=cap)
            if gate_weight is not None and gate_bias is not None:
                _router.gate_bf16(x, gate_weight, gate_bias, topk, route_scale, enable_pdl=enable_pdl,
                                  capturing=cap)
                r = _router.gate_route(x, gate_weight, gate_bias, topk, route_scale, e0=w.e0, n_local=w.num_local,
                                       enable_pdl=enable_pdl, capturing=cap)
                if r is not None:
                    routed_moe_decode(x, r[1], r[0], w, enable_pdl=enable_pdl, routing=r[2], capturing=cap)
        if shared is not None:
            _shared.shared_tp_partial(x, shared)
            _shared.shared_tp_partial(x, shared, y=torch.zeros(t, w.hidden, dtype=torch.float32, device=dev))
    torch.cuda.synchronize(dev)
