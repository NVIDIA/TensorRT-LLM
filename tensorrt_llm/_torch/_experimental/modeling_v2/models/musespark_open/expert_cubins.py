# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packaged expert cubin sets of the sm107 TEP target, selected by name.

A Vera Rubin generation server can load its expert FC1 / FC2 cubins from a directory
(``TLLM_BMM_CUBIN_OVERRIDE_DIR``, read by the batched-GEMM runner when it loads a kernel).
The sets ship with this package, so a recipe names a set instead
of copying files from a private path:

``MUSESPARK_OPEN_EXPERT_CUBINS=<name>`` sets ``TLLM_BMM_CUBIN_OVERRIDE_DIR`` to the packaged
directory of that set. Precedence: an explicit ``TLLM_BMM_CUBIN_OVERRIDE_DIR`` wins (the knob is
then ignored, with a warning if they differ); the knob wins over the die-local ``fc12`` default
(``replicated_experts.die_local.PACKAGED_CUBIN_DIR``), because ``apply`` runs before ``route``
imports the target. Unset (or empty): nothing changes. An unknown name raises.
"""

from __future__ import annotations

import os
from typing import Dict, MutableMapping, Optional

ENV = "MUSESPARK_OPEN_EXPERT_CUBINS"
OVERRIDE_ENV = "TLLM_BMM_CUBIN_OVERRIDE_DIR"

_CUBINS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep",
    "kernels",
    "replicated_experts",
    "cubins",
)

#: name -> packaged directory (each holds 4 cubins + MD5 + PROVENANCE).
SETS: Dict[str, str] = {
    "v53_exk1c": os.path.join(_CUBINS, "expert_cubins_v53_exk1c"),
    "v53_dlc2": os.path.join(_CUBINS, "expert_cubins_v53_dlc2"),
}


def resolve(name: str) -> str:
    """The packaged directory of set ``name``; raises ``ValueError`` for an unknown name."""
    if name not in SETS:
        raise ValueError(f"{ENV}={name!r}: expected one of {sorted(SETS)} or unset")
    return SETS[name]


def apply(env: Optional[MutableMapping[str, str]] = None) -> Optional[str]:
    """Set ``TLLM_BMM_CUBIN_OVERRIDE_DIR`` from ``MUSESPARK_OPEN_EXPERT_CUBINS`` when the former is unset.

    Returns the directory now in effect because of the knob, or ``None`` when the knob is unset or
    an explicit override wins.
    """
    env = os.environ if env is None else env
    name = env.get(ENV, "").strip()
    if not name:
        return None
    path = resolve(name)
    if not os.path.isfile(os.path.join(path, "MD5")):
        raise FileNotFoundError(f"{ENV}={name!r}: packaged set missing at {path}")
    explicit = env.get(OVERRIDE_ENV, "")
    if explicit:
        if os.path.realpath(explicit) != os.path.realpath(path):
            from tensorrt_llm.logger import logger

            logger.warning(f"{ENV}={name} ignored: {OVERRIDE_ENV}={explicit} is set explicitly")
        return None
    env[OVERRIDE_ENV] = path
    return path


__all__ = ["ENV", "OVERRIDE_ENV", "SETS", "apply", "resolve"]
