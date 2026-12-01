# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Programmatic Dependent Launch switches for this package's Triton kernels.

Port of cz-inference-engine kernels/pdl.py + recipes/deepseek_v41/kernels/pdl_succ.py at the engine's shipped
defaults (CZIE_PDL=1, CZIE_PDL_TRIGGER=1, CZIE_PDL_EARLY=1, CZIE_PDL_OFF empty), as module constants: this
target reads no new environment variables. A probe may flip the constants and call ``clear()``.

PDL correctness rules every kernel here follows:
  (R1) griddepcontrol.wait (``tl.extra.cuda.gdc_wait()``) comes before ANY global read of activations and ANY
       global write (the caching allocator and the graph pool reuse memory, so an output may alias a buffer the
       predecessor still reads; an input is the predecessor's output). Before the wait only weights / constants
       may be read (the split-K GEMVs L2-prefetch their weight tile there).
  (R2) The wait runs in every CTA, at entry, above any early return.
  (R3) griddepcontrol.launch_dependents sits after the kernel's work, or (EARLY) right after the entry wait.
       Safety of the early trigger: a dependent's wait still blocks until the WHOLE primary grid has completed and
       its memory is visible; the trigger only lets dependents launch (and run their pre-wait prologue) sooner.
The wait returns at once when there is no programmatic edge (eager launch after a non-PDL kernel), so every kernel
is correct with or without a PDL predecessor. A successor of ours that is launched with the PDL attribute must itself
wait before reading our output (TRT-LLM's PDL kernels do).
"""

from __future__ import annotations

ENABLED = True  # CZIE_PDL=1: kernels launch with the programmatic-stream-serialization attribute
TRIGGER = True  # CZIE_PDL_TRIGGER=1: kernels execute griddepcontrol.launch_dependents
EARLY = True  # CZIE_PDL_EARLY=1: the trigger right after the entry wait (engine A/B job 1423: never slower)
# Kernel names launched WITHOUT the attribute (their end-of-work trigger stays). Shipped: empty.
#   linear_fp8_smallm / wo_a_smallm (the split-K GEMVs), linear_fp8_smallm_prefetch / wo_a_smallm_prefetch (only
#   their pre-wait weight prefetch), reduce_norm / reduce_widen / reduce_swiglu (the GEMVs' successors).
OFF: frozenset = frozenset()

_KW: dict = {}


def clear() -> None:
    """Drop the cached launch decisions (after flipping the constants above)."""
    _KW.clear()


def enabled(kernel: str | None = None) -> bool:
    return ENABLED and (kernel is None or kernel not in OFF)


def triton_kwargs(kernel: str, early_ok: bool = True) -> dict:
    """Triton launch kwargs for a kernel with USE_PDL / PDL_TRIGGER (/ PDL_EARLY) constexprs."""
    if not ENABLED:
        return {}
    if not enabled(kernel):
        return {"PDL_TRIGGER": TRIGGER}
    kw = {"USE_PDL": True, "PDL_TRIGGER": TRIGGER, "launch_pdl": True}
    if EARLY and early_ok:
        kw["PDL_EARLY"] = True
    return kw


def _gemv_pdl(n: int, bm: int, k: int | None) -> bool:
    """Does the split-K GEMV of shape (n, k, bm) launch with PDL (and so trigger early)? k None: decided on
    (n, bm) alone, False when any PF_TABLE entry of that (n, bm) is mode -1."""
    from . import linear_fp8_smallm as _lsm

    if not enabled("linear_fp8_smallm"):
        return False
    if k is not None:
        if (n, k) in _lsm.NO_PDL_NK:
            return False
        return bool(_lsm.pdl_kwargs("linear_fp8_smallm", (n, k, bm)).get("USE_PDL"))
    if any(nk[0] == n for nk in _lsm.NO_PDL_NK):
        return False
    return not any(
        key[0] == n and key[2] == bm and mode < 0 for key, (mode, _) in _lsm.PF_TABLE.items()
    )


def wait_kwargs(name: str, gemv: tuple | None = None, trigger: bool = False) -> dict:
    """Kwargs for a GEMV successor kernel ``name`` (USE_PDL constexpr = entry wait, plus the attribute).

    ``gemv`` = (N, K or None, BM) of its predecessor GEMV: the successor takes the attribute only when that GEMV
    itself launches with PDL (an edge whose primary never triggers early costs time: engine job 1068).
    ``trigger``: also PDL_TRIGGER (+ PDL_EARLY) for kernels with those constexprs.
    """
    key = (name, gemv, trigger)
    kw = _KW.get(key)
    if kw is None:
        base = triton_kwargs(name)
        ok = bool(base.get("USE_PDL"))
        if ok and gemv is not None:
            n, k, bm = gemv
            ok = _gemv_pdl(n, bm, k)
        kw = {"USE_PDL": True, "launch_pdl": True} if ok else {}
        if ok and trigger:
            kw.update({k_: v for k_, v in base.items() if k_ in ("PDL_TRIGGER", "PDL_EARLY")})
        _KW[key] = kw
    return kw
