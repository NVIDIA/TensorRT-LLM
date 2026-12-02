# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KNOBS the MoE hosts read, under descriptive names, each with the legacy name it replaces.

A knob is bound as M31_TP4C1_MOE_<NAME> or under its legacy alias (seams.install and the variants bind the aliases);
binding both to different values raises. Values are strings with env semantics; each read site keeps its own parse and
default. The knobs nothing bound to another value than their default were folded into their read sites.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...runtime.knobs import KNOBS, KnobConflict

PREFIX = "M31_TP4C1_MOE_"


@dataclass(frozen=True)
class Knob:
    name: str
    alias: str
    doc: str

    @property
    def env(self) -> str:
        return PREFIX + self.name.upper()


TABLE = (
    # Every knob left is bound at load: seams.install binds fused_engine_dir and routed_inter_per_rank, the moe
    # variants' make() binds fused_shared_trigger_cfg and fused_tp4_engine_cfg from their typed Params.
    Knob("fused_engine_dir", "H4_DL_PORT", "fused engine package dir (kernels/moe/engine/fused)"),
    Knob(
        "fused_shared_trigger_cfg",
        "H9_SHT_CFG",
        'json {"sh_trig": 0|1}: shared CTAs trigger PDL after their wait',
    ),
    Knob(
        "fused_tp4_engine_cfg",
        "TP4_MOE_OVER",
        'json engine keys merged into every TP4 build (default {"b2img": 1})',
    ),
    Knob(
        "routed_inter_per_rank",
        "M3_G1_ITP",
        "routed intermediate per TP rank; bound by seams.install, read at engine host import",
    ),
)
BY_NAME = {k.name: k for k in TABLE}
BY_ALIAS = {k.alias: k for k in TABLE}


def knob(name: str, default: str | None = None) -> str | None:
    """The value bound under the descriptive name or its alias; default when neither is bound."""
    k = BY_NAME[name]
    new, old = KNOBS.get(k.env), KNOBS.get(k.alias)
    if new is not None and old is not None and new != old:
        raise KnobConflict(f"{k.env}={new!r} and its alias {k.alias}={old!r} differ")
    v = new if new is not None else old
    return default if v is None else v


def require(name: str) -> str:
    """knob(name), raising KeyError(alias) when unbound (the legacy KNOBS[alias] behaviour)."""
    v = knob(name)
    if v is None:
        raise KeyError(BY_NAME[name].alias)
    return v


__all__ = ["BY_ALIAS", "BY_NAME", "Knob", "PREFIX", "TABLE", "knob", "require"]
