# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The moe.sht-x4 entry point: the fused engine on the post's routes and x4 input, with the shared CTAs triggering
PDL right after their own wait (sh_trig)."""

from __future__ import annotations

import json

from ..knobs import knob
from . import post_nvfp4_handoff as b1x4
from . import router_hoist_host as hoist


def _cfg():
    """sh_trig, over H9_SHT_CFG (bound at load by the moe variants' make from their sh_trig param)."""
    cfg = {"sh_trig": 1}
    cfg.update(json.loads(knob("fused_shared_trigger_cfg", "{}") or "{}"))
    bad = [k for k in cfg if k != "sh_trig"]
    if bad:
        raise ValueError(f"h9 shtrig: H9_SHT_CFG takes sh_trig only, got {bad}")
    return cfg


def _sht_build(ext_only, engine_cfg=None, shared_ctas_le4=None):
    over = _cfg()

    def b(blk, reg, cfg, **route):
        if not ext_only or int(cfg.get("ext_route", 0)):
            cfg = dict(cfg, **over)
        if engine_cfg:
            cfg = {**cfg, **engine_cfg}
        return hoist._c1_build(blk, reg, cfg, shared_ctas_le4=shared_ctas_le4, **route)

    return b


def _check(blk, arm):
    mod = getattr(hoist._state_c1(blk), "mod", None)
    if not hasattr(mod, "SH_TRIG") or int(mod.SH_TRIG) != int(_cfg()["sh_trig"]):
        raise RuntimeError(
            f"h9 shtrig {arm} L{blk.layer_idx}: engine module SH_TRIG={getattr(mod, 'SH_TRIG', None)}: "
            "the fused engine directory does not carry the shared-trigger build"
        )


def make_x4_sht(blk, engine_cfg=None, shared_ctas_le4=None):
    """The fused engine on the post's routes and x4 with sh_trig; engine_cfg keys go on top of every engine config,
    shared_ctas_le4 sets the shared CTAs at <= 4 rows (default: the H4_NSH4 knob)."""
    fn = b1x4._ext_x4(
        blk, "extx4sht", _sht_build(True, engine_cfg, shared_ctas_le4), hoist._state_c1
    )
    _check(blk, "extx4sht")
    return fn
