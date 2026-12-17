# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_GEMM_PROVIDER: the provider of the small-M MXFP8 GEMMs of a decode step (qkv, o_proj, the shared expert's
gate_up / down, the dense MLP's gate_up / down). The hand-off GEMMs (``merge_mxfp8.DepMergeMxfp8LinearMethod`` and its
subclasses) ask ``run`` first; None keeps the pinned CuTe DSL tactic or the stock apply. ``run`` picks one route per
call from the shape and the row count; each route is decided once per shape from the tables below.

Routes, tried in this order:

1. Low-M kernel (``m31_lowm_mx``): qkv at 1..32 rows and o_proj at 1..64 rows (``LOWM_ROUTES``): weight rows on the
   UMMA M axis, cluster split-K over the K tiles with a fixed-order FP32 reduction, the weight streamed and staged in
   tensor memory before the kernel waits on its producer. Paired single-GPU microbenchmark against the pinned route,
   us a call: o_proj -2.77 / -2.71 / -2.41 / -2.33 / -1.59 / -1.49 at 8 / 16 / 24 / 32 / 48 / 64 rows; qkv -1.41 /
   -1.50 / -0.81 / -0.83 at 8 / 16 / 24 / 32. Not bitwise the pinned route (split-K sums its K-tile partials in rank
   order; relative error against fp64 equal to the pinned route's; deterministic); GSM8K and the natural acceptance
   length match within noise. o_proj of a layer whose router fold GEMM runs beside it takes ``LOWM_BESIDE_FOLD``'s
   bands only (split-K 2, unstaged): the heuristic split's CTAs would leave the fold GEMM no SMs. qkv at 9..16 rows
   hints the post-wait weight tiles into L2 before its wait (``QKV_L2PF_ROWS``, a hint only).
2. Pre-zeroed split-K 2 (``oskn``): o_proj into its layer's prologue-zeroed slot.
3. Pre-wait FlashInfer configuration (``m31_prewait_mx``) at the rows FlashInfer's CuTe DSL GEMM serves
   (``PREWAIT_ROUTES``: qkv / o_proj at 1..16 rows, the dense MLP's gate_up at 1..32 and down at 1..16 rows): TRT-LLM's
   SM100 block-scaled kernel at FlashInfer's own low-M configuration with the weight of its first ring stages loaded
   before ``griddepcontrol.wait``. Same MMA instruction and K order into one FP32 accumulator: bit for bit FlashInfer's
   output. Needs PDL. Behind a fold-late norm it may release its dependent right after its own wait
   (``prewait_early_release``).
4. cuBLASLt algo 66 (``CUBLASLT_ALGO66``) for qkv / o_proj at 24..64 rows (``MID_ROUTES``) and for all four shapes at
   65..128 rows (``ROUTES``). Deterministic, relative L2 <= 7e-5 against the pinned tactic (not bitwise); GSM8K and the
   natural acceptance length match within noise. Where it serves qkv / o_proj at 24..48 rows, TRT-LLM's SM107
   persistent dense kernel at split-K 1 with every ring stage's weight loaded before its wait runs instead
   (``MID_PRESTAGE_ROUTES``, needs PDL): a split-K 1 GEMM keeps one FP32 accumulator over K in MMA-instruction order,
   so it is bit for bit algo 66. o_proj beside the router fold on that kernel at 24..32 rows releases the fold norm
   right after its own wait (``mid_early_release``; exact only where that norm sums the fold partials after its wait).
   ``MID_ALGO_PINS`` holds algo 66 configurations bit for bit the default one that run faster at their rows.
5. Split-K 2 on the persistent dense kernel (``PHASE1``): o_proj and the shared gate_up where cuBLASLt declines a
   shape. Deterministic, relative L2 2.9e-3 against the full-K tactic (one BF16 rounding).

A shape whose first call fails on a route is declined for the process, with a warning; the call falls through to the
next route. ``TRTLLM_M31_DISABLE_DEP_GEMM_PROVIDER=1`` restores the pinned tactic. Read at import.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

from .. import m31_mxfp8_cublaslt, m31_rubin_mxfp8
from ..native import family_ops
from . import oskn as _oskn
from .m31_switches import m31_disabled
from .ops import m31_lowm_mx, m31_prewait_mx

DEP_GEMM_PROVIDER = not m31_disabled("DEP_GEMM_PROVIDER")

#: qkv_proj's [N, K]; its low-M route prefetches its post-wait weight tiles into L2 at QKV_L2PF_ROWS.
QKV_SHAPE = (9856, 6144)
QKV_L2PF_ROWS = range(9, 17)

_TAG = "[M3.1 DEP] DEP_GEMM_PROVIDER"
_LOWM_TAG = "[M3.1 DEP] DEP_GEMM_PROVIDER low-M"
_OSKN_TAG = "[M3.1 DEP] DEP_OSKN"
_MID_PRESTAGE_TAG = "[M3.1 DEP] DEP_GEMM_PROVIDER prestaged"
_PREWAIT_TAG = "[M3.1 DEP] DEP_GEMM_PROVIDER pre-wait"
#: The rows of ``ROUTES``; outside them (and MID's) the pinned tactic runs.
MIN_ROWS, MAX_ROWS = 65, 128
RUBIN, CUBLASLT = "rubin", "cublaslt"
#: CuteDSLMXFP8RubinLinear's base tactic: mma 128 x 64, cluster (1, 2), swap_ab, no prefetch, static scheduler,
#: raster along m, split-K 2.
RUBIN_SPLIT_K2 = ("base", (128, 64, 128), (128, 64, 64), (1, 2), True, False, "static", "m", 2)
#: cuBLASLt's nine CUBLASLT_ALGO_CONFIG attributes (id, tile, stages, split-K, reduction, CTA swizzle, custom option,
#: inner shape, cluster shape): one deterministic configuration for qkv / shared gate_up / shared down.
CUBLASLT_ALGO66 = (66, 20, 36, 1, 0, 0, 3, 0, 3)
#: (N, K) -> (provider, tactic or algorithm) at MIN_ROWS..MAX_ROWS.
ROUTES = {
    (9856, 6144): (CUBLASLT, CUBLASLT_ALGO66),  # qkv_proj
    (6144, 8192): (CUBLASLT, CUBLASLT_ALGO66),  # o_proj
    (6144, 6144): (CUBLASLT, CUBLASLT_ALGO66),  # shared expert gate_up
    (6144, 3072): (CUBLASLT, CUBLASLT_ALGO66),  # shared expert down
}
#: The route of a shape whose cuBLASLt route is declined (None keeps the pinned tactic).
PHASE1 = {(6144, 8192): (RUBIN, RUBIN_SPLIT_K2), (6144, 6144): (RUBIN, RUBIN_SPLIT_K2)}
#: The rows below MIN_ROWS at which qkv_proj and o_proj also take cuBLASLt algo 66 (a declined cuBLASLt keeps the
#: pinned tactic there). Algo 66 loses at 16 rows, so the band starts at 24.
MID_MIN_ROWS = 24
MID_ROUTES = {
    (9856, 6144): (CUBLASLT, CUBLASLT_ALGO66),  # qkv_proj
    (6144, 8192): (CUBLASLT, CUBLASLT_ALGO66),  # o_proj
}
#: The low-M kernel's shapes -> (provider, largest row count it takes, cluster split-K (0 = the kernel's single-wave
#: heuristic), weight staged in tensor memory). qkv stops at 32 rows (algo 66 is faster at 48 / 64).
LOWM = "lowm"
LOWM_ROUTES = {
    (9856, 6144): (LOWM, 32, 0, True),  # qkv_proj
    (6144, 8192): (LOWM, 64, 0, True),  # o_proj
}
#: o_proj of a layer whose router fold (router_fold.py) runs its GEMM beside o_proj: split-K 2 (96 CTAs), unstaged,
#: only in these (first row, last row, split-K, staged) bands; rows between or past them keep the next route. o_proj +
#: fold pair microbenchmark, us a layer: -0.96 / -0.78 at 8 / 16 rows, -0.53 / -0.52 / -0.39 at 48 / 56 / 64; at 24 / 32
#: rows the prestaged algo 66 kernel with its early release is faster.
LOWM_BESIDE_FOLD = {(6144, 8192): ((1, 16, 2, False), (48, 64, 2, False))}
#: Algo 66's rows on TRT-LLM's SM107 persistent kernel at split-K 1 (2-CTA 256 x 64 tile, cluster 2 x 1), bit for bit
#: algo 66: shapes -> (largest row count, tactic).
MID_PRESTAGE_TACTIC = ("base", (256, 64, 128), (256, 64, 64), (2, 1), True, False, "static", "m", 1)
MID_PRESTAGE_ROUTES = {
    (9856, 6144): (48, MID_PRESTAGE_TACTIC),  # qkv_proj
    (6144, 8192): (48, MID_PRESTAGE_TACTIC),  # o_proj
}
#: ``pdl_prestage`` of that kernel: every ring stage (the kernel loads min(this, its stage count)).
MID_PRESTAGE_STAGES = 64
#: The shapes whose dependent is the fold-route norm (o_proj), and the rows at which that norm's route launch without
#: the emit sums the fold partials after its PDL wait (the norm kernel's kFoldLateMidFirstRow..kFoldLateMidLastRow;
#: the two must change together).
EARLY_RELEASE_SHAPES = frozenset({(6144, 8192)})
FOLD_LATE_MID_ROWS = (24, 32)
#: The rows at which the route launch sums the fold partials after its PDL wait when asked to (the norm kernel's
#: kAddRmsNormFoldLateLowLastRow; the two must change together).
FOLD_LATE_LOW_ROWS = (1, 16)
#: (N, K, rows) -> an algo 66 configuration bit for bit CUBLASLT_ALGO66, faster at those rows.
MID_ALGO_PINS = {
    (9856, 6144, 32): (66, 20, 36, 1, 0, 0, 1, 0, 3),  # qkv_proj
}
#: The pre-wait route's shapes -> the largest row count it takes (1..rows, where no route above serves). The dense
#: MLP's down_proj stops at 16 rows (the pinned tactic is faster at 24 / 32).
PREWAIT_ROUTES = {
    (9856, 6144): 16,  # qkv_proj
    (6144, 8192): 16,  # o_proj
    (24576, 6144): 32,  # dense gate_up_proj
    (6144, 12288): 16,  # dense down_proj
}


def lowm_route(m: int, n: int, k: int, beside_fold: bool = False):
    """The low-M route's (provider, largest rows of the band, split-K, staged) for an [m, k] x [n, k]^T GEMM, or None.
    ``beside_fold``: the layer's router fold GEMM runs beside this one; only LOWM_BESIDE_FOLD's bands then apply."""
    if not DEP_GEMM_PROVIDER or m < 1:
        return None
    if beside_fold:
        chosen = next(
            (
                (LOWM, last, split_k, staged)
                for first, last, split_k, staged in LOWM_BESIDE_FOLD.get((n, k), ())
                if first <= m <= last
            ),
            None,
        )
    else:
        chosen = LOWM_ROUTES.get((n, k))
        if chosen is not None and m > chosen[1]:
            chosen = None
    if chosen is None or m31_lowm_mx.declined(n, k):
        return None
    return chosen


def qkv_l2_prefetch(m: int, n: int, k: int, beside_fold: bool = False) -> bool:
    """Whether the low-M kernel takes its pre-wait L2 hint at this GEMM (qkv_proj at QKV_L2PF_ROWS, PDL only)."""
    return not beside_fold and (n, k) == QKV_SHAPE and m in QKV_L2PF_ROWS and get_env_enable_pdl()


def _mid_serves(m: int, n: int, k: int) -> bool:
    """Whether cuBLASLt algo 66 is MID's route of an [m, k] x [n, k]^T GEMM (the low-M / pre-zeroed routes aside)."""
    return (
        DEP_GEMM_PROVIDER
        and MID_MIN_ROWS <= m < MIN_ROWS
        and (n, k) in MID_ROUTES
        and not m31_mxfp8_cublaslt.declined(n, k)
    )


def prewait_serves(m: int, n: int, k: int) -> bool:
    """Whether the pre-wait route runs an [m, k] x [n, k]^T GEMM: a PREWAIT_ROUTES shape at its rows, with PDL, where no
    route other than the low-M one serves (FlashInfer's CuTe DSL GEMM is then the route). ``run`` tries the low-M route
    first, with the caller's beside-the-fold context, so a GEMM it does not take reaches this check."""
    top = PREWAIT_ROUTES.get((n, k))
    return (
        DEP_GEMM_PROVIDER
        and top is not None
        and 1 <= m <= min(top, m31_prewait_mx.MAX_ROWS)
        and get_env_enable_pdl()
        and route(m, n, k, with_lowm=False) is None
        and not m31_prewait_mx.declined(n, k)
    )


def mid_prestage_tactic(m: int, n: int, k: int):
    """The persistent kernel's tactic for an [m, k] x [n, k]^T GEMM that MID serves at these rows, else None (also
    without PDL: no head start)."""
    if not (_mid_serves(m, n, k) and get_env_enable_pdl()):
        return None
    chosen = MID_PRESTAGE_ROUTES.get((n, k))
    if chosen is None or m > chosen[0] or m31_rubin_mxfp8.declined(n, k):
        return None
    return chosen[1]


def fold_late_rows(m: int) -> bool:
    """Whether the fold-route norm's route launch without the emit sums the fold partials after its PDL wait at ``m``
    rows."""
    return FOLD_LATE_MID_ROWS[0] <= m <= FOLD_LATE_MID_ROWS[1]


def mid_early_release(m: int, n: int, k: int) -> bool:
    """Whether an [m, k] x [n, k]^T GEMM beside its layer's router fold, on the prestaged persistent kernel, releases
    its dependent right after its own wait."""
    return (
        (n, k) in EARLY_RELEASE_SHAPES
        and fold_late_rows(m)
        and mid_prestage_tactic(m, n, k) is not None
    )


_PIN_OK: dict = {}


def prewait_early_release(m: int, n: int, k: int) -> bool:
    """Whether an [m, k] x [n, k]^T GEMM beside its layer's router fold, on the pre-wait kernel, may release its
    dependent right after its own wait (at FOLD_LATE_LOW_ROWS); the caller asks for it only behind a fold-late norm
    (``early_release``)."""
    return (
        (n, k) in EARLY_RELEASE_SHAPES
        and FOLD_LATE_LOW_ROWS[0] <= m <= FOLD_LATE_LOW_ROWS[1]
        and prewait_serves(m, n, k)
    )


def fold_late_low(m: int, n: int, k: int, lowm_beside: bool) -> bool:
    """Whether o_proj ([m, k] x [n, k]^T beside its layer's router fold) releases the fold norm before its own
    completion at these rows, so the norm may sum the fold partials after its wait behind a plain join.
    ``lowm_beside``: the low-M beside-the-fold route takes o_proj (its kernel releases at its start)."""
    if not (
        (n, k) in EARLY_RELEASE_SHAPES
        and FOLD_LATE_LOW_ROWS[0] <= m <= FOLD_LATE_LOW_ROWS[1]
        and get_env_enable_pdl()
    ):
        return False
    return lowm_beside or prewait_early_release(m, n, k)


def mid_algo(m: int, n: int, k: int, default):
    """The algo 66 configuration MID runs an [m, k] x [n, k]^T GEMM at: MID_ALGO_PINS' entry for the rows when cuBLASLt
    accepts it for the shape on this build (checked once per entry), else ``default``."""
    pin = MID_ALGO_PINS.get((n, k, m)) if _mid_serves(m, n, k) else None
    if pin is None:
        return default
    ok = _PIN_OK.get((n, k, m))
    if ok is None:
        check = getattr(family_ops(), "minimax_m31_mxfp8_cublaslt_algo_check", None)
        try:
            ok = check is not None and int(check(m, n, k, list(pin))) >= 0
        except RuntimeError:
            ok = False
        _PIN_OK[(n, k, m)] = ok
    return pin if ok else default


def route(m: int, n: int, k: int, with_lowm: bool = True):
    """(provider, tactic) for an [m, k] x [n, k]^T GEMM, or None to keep the pinned tactic (``with_lowm``: whether the
    low-M route is a candidate)."""
    if not DEP_GEMM_PROVIDER:
        return None
    lowm = lowm_route(m, n, k) if with_lowm else None
    if lowm is not None:
        return lowm
    if MID_MIN_ROWS <= m < MIN_ROWS:
        chosen = MID_ROUTES.get((n, k))
        if chosen is None or m31_mxfp8_cublaslt.declined(n, k):
            return None
        return chosen
    if not MIN_ROWS <= m <= MAX_ROWS:
        return None
    chosen = ROUTES.get((n, k))
    if chosen is not None and chosen[0] == CUBLASLT and m31_mxfp8_cublaslt.declined(n, k):
        chosen = PHASE1.get((n, k))
    if chosen is not None and chosen[0] == RUBIN and m31_rubin_mxfp8.declined(n, k):
        return None
    return chosen


def run(
    act_e4m3: torch.Tensor,
    act_sf: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    zeroed_output: Optional[torch.Tensor] = None,
    beside_fold: bool = False,
    early_release: bool = False,
) -> Optional[torch.Tensor]:
    """The GEMM's bf16 output on the routed provider, or None (not routed, not bf16, or the runner unavailable).

    ``zeroed_output``: a zeroed [m, 6144] slot for o_proj (``oskn``); the GEMM then runs split-K 2 into it.
    ``beside_fold``: the layer's router fold GEMM runs beside this one (LOWM_BESIDE_FOLD's bands).
    ``early_release``: the caller's dependent reads nothing before its own wait that this GEMM or a kernel beside it
    writes; the prestaged kernel then releases it after its own wait where ``mid_early_release`` allows, the pre-wait
    kernel where ``prewait_early_release`` allows."""
    n, k = int(weight.shape[0]), int(weight.shape[1])
    m = int(act_e4m3.shape[0])
    lowm = lowm_route(m, n, k, beside_fold) if out_dtype == torch.bfloat16 else None
    if lowm is not None:
        output = m31_lowm_mx.run(
            act_e4m3,
            act_sf,
            weight,
            weight_scale,
            _LOWM_TAG,
            lowm[2],
            staged=lowm[3],
            l2_prefetch=qkv_l2_prefetch(m, n, k, beside_fold),
        )
        if output is not None:
            return output
    if (
        zeroed_output is not None
        and out_dtype == torch.bfloat16
        and (n, k) == (_oskn.N, _oskn.K)
        and _oskn.serves_rows(m)
        and not m31_rubin_mxfp8.declined(n, k)
    ):
        output = m31_rubin_mxfp8.run(
            act_e4m3,
            act_sf,
            weight,
            weight_scale,
            RUBIN_SPLIT_K2,
            _OSKN_TAG,
            zeroed_output,
            pdl_prestage=_oskn.prestage(get_env_enable_pdl()),
        )
        if output is not None:
            return output
    if out_dtype == torch.bfloat16 and prewait_serves(m, n, k):
        output = m31_prewait_mx.run(
            act_e4m3,
            act_sf,
            weight,
            weight_scale,
            _PREWAIT_TAG,
            **(
                {"pdl_early_release": True}
                if early_release and prewait_early_release(m, n, k)
                else {}
            ),
        )
        if output is not None:
            return output
    # The low-M route was tried above; a decline falls through to the route the rows take without it.
    chosen = route(m, n, k, with_lowm=False)
    if chosen is None or out_dtype != torch.bfloat16:
        return None
    if chosen[0] == CUBLASLT:
        mid = mid_prestage_tactic(m, n, k)
        if mid is not None:
            output = m31_rubin_mxfp8.run(
                act_e4m3,
                act_sf,
                weight,
                weight_scale,
                mid,
                _MID_PRESTAGE_TAG,
                pdl_prestage=MID_PRESTAGE_STAGES,
                **(
                    {"pdl_early_release": True}
                    if early_release and mid_early_release(m, n, k)
                    else {}
                ),
            )
            if output is not None:
                return output
        output = m31_mxfp8_cublaslt.run(
            act_e4m3, act_sf, weight, weight_scale, mid_algo(m, n, k, chosen[1]), _TAG
        )
        if output is not None:
            return output
        chosen = PHASE1.get((n, k))
        if chosen is None or m31_rubin_mxfp8.declined(n, k):
            return None
    return m31_rubin_mxfp8.run(act_e4m3, act_sf, weight, weight_scale, chosen[1], _TAG)


def engagement() -> str:
    """The provider's routes for the engagement line."""
    if not DEP_GEMM_PROVIDER:
        return "off (TRTLLM_M31_DISABLE_DEP_GEMM_PROVIDER=1)"
    lowm = ", ".join(
        f"[{n}, {k}] at 1..{rows} rows" for (n, k), (_, rows, _, _) in LOWM_ROUTES.items()
    )
    beside = " and ".join(
        f"{first}..{last}" for first, last, _, _ in LOWM_BESIDE_FOLD[(6144, 8192)]
    )
    prewait = ", ".join(f"[{n}, {k}] at 1..{top} rows" for (n, k), top in PREWAIT_ROUTES.items())
    return (
        f"low-M kernel for {lowm} (o_proj beside the router fold at {beside} rows); pre-wait FlashInfer "
        f"configuration for {prewait} (with PDL); cuBLASLt algo 66 for qkv_proj / o_proj at {MID_MIN_ROWS}.."
        f"{MIN_ROWS - 1} rows (prestaged persistent kernel up to 48 rows) and for {len(ROUTES)} shapes at "
        f"{MIN_ROWS}..{MAX_ROWS} rows"
    )
