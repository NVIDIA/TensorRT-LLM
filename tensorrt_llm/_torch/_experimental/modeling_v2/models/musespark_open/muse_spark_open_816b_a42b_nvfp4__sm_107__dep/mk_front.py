# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The installer of the megakernel front region (``mk/front/``, ``mk/registry.py``).

The front region's levers, all installed once the weights load:

* ``dep_mk_front_prep``: the QKV projection and the folded decode prep of a folded layer as one
  2-CTA pair GEMM whose epilogue writes the prep's outputs (``mk/front/prep_fuse.py``);
* ``dep_mk_front_prep_x2``: that kernel's paired-instruction and staged-store epilogue form
  (``prep_fuse.X2_FORM``), read from the plan when the kernel compiles;
* ``dep_mk_front_join``: a decode layer's FFN-side residual join with the next prenorm as
  ``dep_mk_join2`` (``mk/front/join_fast.py``), after ``dep_router_feed``'s construction-time
  mixin.

Each is proven bitwise against the path it replaces on the device before it is armed.
"""

from __future__ import annotations

from typing import Dict, Optional

#: The log tag of this region.
TAG = "[musespark_open dep] dep_mk_front:"

#: The levers of the front region this tree builds.
BUILT = (
    "dep_mk_front_prep",
    "dep_mk_front_prep_x2",
    "dep_mk_front_join",
)


def install(name: str, model, plan, compute_capability, moe_config) -> Dict[str, int]:
    """A front lever at construction: nothing to do before the weights load (``post_load``).

    Raises:
        ValueError: for a front lever this tree does not build.
    """
    if name not in BUILT:
        raise ValueError(f"{TAG} {name} is not built in this tree")
    return {}


def post_load(name: str, shell, plan) -> Optional[Dict[str, int]]:
    """A front lever after the weights load: compile, prove bitwise on this device and arm;
    once (the shell calls it twice)."""
    if name not in BUILT or name == "dep_mk_front_prep_x2":
        return None
    model = shell.llm.model
    if name == "dep_mk_front_prep":
        if model.__dict__.get("_dep_mk_front_prep_armed"):
            return None
        from .mk.front import prep_fuse

        form = prep_fuse.X2_FORM if "dep_mk_front_prep_x2" in getattr(plan, "paths", ()) else (0, 0)
        counts = prep_fuse.install(model, rank0=getattr(plan, "rank0", False), form=form)
        model._dep_mk_front_prep_armed = True
        return counts
    if model.__dict__.get("_dep_mk_front_join_armed"):
        return None
    from .mk.front import join_fast

    counts = join_fast.install(model, rank0=getattr(plan, "rank0", False))
    model._dep_mk_front_join_armed = True
    return counts
