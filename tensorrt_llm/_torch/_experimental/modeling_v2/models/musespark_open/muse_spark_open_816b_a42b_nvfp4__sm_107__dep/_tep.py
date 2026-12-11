# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one place this target reaches into the sm107 TEP target, and what it reaches.

A DEP rank uses the TEP target's lever resolver and knob grammar (``MUSESPARK_OPEN_LEVER_*``),
its TP-group agreement and its registry of fast path names, so one knob names one lever on
both targets. They are imported rather than copied, so a fix there reaches this target too.
Nothing here changes the TEP target: this target installs nothing of it.

Every other module of this target imports the TEP target through ``module`` only, and only
the modules named in ``MODULES``. ``levers`` and ``dispatch`` are imported when this module is
(both are pure: no torch, no device); the expert op only when ``dep_cute_experts`` builds.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

_FAMILY = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open"

#: The TEP target's package (the sm107 one: this target serves sm107 only).
TEP_PACKAGE = f"{_FAMILY}.muse_spark_open_816b_a42b_nvfp4__sm_107__tep"

#: The TEP modules this target reads, relative to ``TEP_PACKAGE``, and what for.
MODULES = {
    "levers": "the lever resolver, its rules and the knob grammar",
    "dispatch": "the names of every TEP fast path and the TP-group agreement",
    "ops.moe.prefill_cutedsl_experts": "the Rubin CuTe DSL expert op (``dep_cute_experts``)",
}


def module(name: str) -> ModuleType:
    """The TEP target's module ``name`` (a key of ``MODULES``).

    Raises:
        KeyError: for a module this target does not declare it reads.
    """
    if name not in MODULES:
        raise KeyError(f"the dep target does not read the TEP module {name!r}")
    return import_module(f"{TEP_PACKAGE}.{name}")


levers = module("levers")
tep_dispatch = module("dispatch")
