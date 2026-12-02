# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loads the fused engine package (fused_engine_dir) and builds its shipped config with die-local roles on the
uGPU expert shards."""

import importlib
import os

from ..knobs import require

DL_PORT = require(
    "fused_engine_dir"
)  # bound at load (seams.install: H4_DL_PORT, the in-tree fused package)
_st = {}


_FUSED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fused")


def _op_dl():
    """The fused engine's host module, imported as the in-tree ``fused`` package (its modules import relative to it)."""
    if "op" not in _st:
        if os.path.realpath(DL_PORT) != os.path.realpath(_FUSED_DIR):
            raise ValueError(
                f"fused_engine_dir must be the in-tree fused engine package {_FUSED_DIR} (got {DL_PORT})"
            )
        _st["op"] = importlib.import_module(".fused.host", __package__)
    return _st["op"]


def _build(blk, over, reg, shared_ctas_le4=None):
    from . import fused_host as k3

    op = _op_dl()
    return k3.make_k3(blk, over, reg=reg, op=op, sharded=True, shared_ctas_le4=shared_ctas_le4)


# B2LAG: the 5-8 row engine with a double-buffered FC2 B image and the kernel's FC2 six phases behind FC1 (b2buf 2,
# stages 6, lag 6) instead of b2buf 1, stages 7, lag 2; the host's phase plan stays at lag 2 (M3_MOE_LAG untouched: a
# plan built for lag 6 measured slower at D >= 20).
# Scheduling only (same MMAs, same reduction order): outputs bitwise equal to the shipped config (a microbenchmark,
# rows 5..8, D 4..32). With one B2 buffer the FC2 B loader of group g waits until the epilogue has drained FC2 of
# group g - 1, so every FC2 phase exposes the image wait + bulk copy + TMEM copy and the weight ring backs up behind
# it. Standalone (cold L2, 8 rows): -2.4 / -2.7 / -3.2 / -2.7 us per layer at D 16 / 20 / 24 / 32 distinct experts,
# 0 at D 4..8. Same smem footprint as the shipped config (stages 7 with b2buf 2 adds 18 KB
# and lost 0.5 us at D 4).


def _dev_b2lag():
    """The 5-8 row engine's B2LAG keys over the shipped schedule, or None (the shipped schedule). The target's
    ``seams.install`` sets this to the measured HYB setting (seam 7: b2buf 2, stages 6, lag 6)."""
    return None


def _c2(blk):
    if blk.t > 4:
        return dict({"sf2_w6": 1, "b2buf": 1, "stages": 7}, **(_dev_b2lag() or {}))
    return {"sf2_w6": 1}


def build_shipped(blk, reg, cfg, shared_ctas_le4=None):
    """The shipped fused engine config (K128 FC1, die-local roles, bulk FC1 scales, early trigger, 4 shared stages)
    with cfg on top."""
    return _build(
        blk,
        dict(_c2(blk), early_trig=1, dl=1, sfa_bulk=1, k128=1, sh_nst=4, sh_pf=0, **cfg),
        reg,
        shared_ctas_le4,
    )
