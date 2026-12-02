# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The moe.sht4-n48 entry point: the fused engine at TP4 (48 shared CTAs, the TP4 engine keys over the shipped
config)."""

import contextlib
import json

from ..knobs import knob


def _over():
    """The TP4 engine keys (TP4_MOE_OVER, bound at load by the moe variants' make from their b2img param)."""
    return json.loads(knob("fused_tp4_engine_cfg", '{"b2img": 1}') or "{}")


@contextlib.contextmanager
def _patched():  # compat: comm's TP4 per-token factory still wraps hoist._c1_build with this
    from . import router_hoist_host as hoist

    orig = hoist._c1_build
    over = _over()

    def b(blk, reg, cfg, **route):
        return orig(blk, reg, {**cfg, **over}, **route)

    hoist._c1_build = b
    try:
        yield
    finally:
        hoist._c1_build = orig


def _sht_n(blk, n):
    """The TP4 fused engine: n shared CTAs and the TP4 engine keys (TP4_MOE_OVER) over the shipped config. The moe
    family's sht4-n48 make() calls it with its nsh param."""
    from . import fused_shared_trigger_host as sht

    return sht.make_x4_sht(blk, engine_cfg=_over(), shared_ctas_le4=n)


def make_x4_sht4_n48(blk):
    return _sht_n(blk, 48)
