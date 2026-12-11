# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Optimizations ("levers") of the FLUX.3-klein NVFP4 sm_107 target, and which run by default.

Without levers the target computes V1's arithmetic; where it launches other kernels than V1,
they reproduce V1's values bit for bit, except the NVFP4 blocks' fused LayerNorm + modulate +
quantize, which rounds differently (``transformer.py``, ``ops/adaln_nvfp4.py``; not a lever: it
is on by default, and ``TLLM_FLUX3_SM107_FUSED_ADALN=0`` switches it off). Each lever below
changes how it runs. ``TLLM_FLUX3_SM107_LEVERS``, read once when the pipeline is built, selects
them:

- unset, empty, or naming no lever (only commas and spaces): ``DEFAULT``, the levers that keep
  the output bitwise and were measured faster (``text_rms_norm``);
- ``none``: no lever;
- otherwise a comma-separated list of lever names and group names (``default``, ``lossless``):
  exactly those (``default,graph_copy_skip`` adds one lever to the default).

A default lever the deployment cannot run is left out instead of failing (``resolve``):
``text_rms_norm`` takes a bf16 text encoder, so the default drops it for another pipeline
dtype; named explicitly, it still raises there.
"""

from __future__ import annotations

import os

ENV_VAR = "TLLM_FLUX3_SM107_LEVERS"

#: Levers that keep the output bitwise equal to the target without levers.
LOSSLESS = (
    "text_rms_norm",  # exact 3-kernel RMSNorm op, and a compiled + CUDA-graphed text encoder
    "copy_removals",  # one cat for the text context; the output layer reads the joint rows
    "edit_cuda_graph",  # image edits also run under the transformer CUDA graph
    "graph_copy_skip",  # CUDA graph replay skips copies of step-invariant tensor kwargs
)

#: The levers on when ``ENV_VAR`` names none: lossless, and measured faster (the text encoder's
#: compiled, CUDA-graphed forward). The other levers are opt-in.
DEFAULT = ("text_rms_norm",)

#: The ``ENV_VAR`` value that turns every lever off, the default ones included.
NONE = "none"

GROUPS = {"default": DEFAULT, "lossless": LOSSLESS}
KNOWN = frozenset(LOSSLESS)

#: Levers that take a bf16 pipeline dtype (``text_encoder.load`` raises on another one);
#: ``resolve`` leaves them out of the default on another dtype.
BF16_ONLY = frozenset({"text_rms_norm"})


def _items(value: str | None) -> list[str]:
    """The names in an ``ENV_VAR`` value (comma-separated, blanks dropped)."""
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def parse(value: str | None) -> frozenset[str]:
    """Lever names enabled by an ``ENV_VAR`` value: ``DEFAULT`` when it names none (unset,
    empty, only commas or spaces), no lever for ``NONE``, else exactly the named levers and
    groups. Raises ValueError on an unknown name, or on ``NONE`` with another name."""
    items = _items(value)
    if not items:
        return frozenset(DEFAULT)
    if NONE in items:
        if set(items) != {NONE}:
            raise ValueError(f"{ENV_VAR}={value!r}: {NONE!r} turns every lever off; name no other")
        return frozenset()
    names: set[str] = set()
    for item in items:
        if item in GROUPS:
            names.update(GROUPS[item])
        elif item in KNOWN:
            names.add(item)
        else:
            raise ValueError(
                f"{ENV_VAR}: unknown lever {item!r}; known: {sorted(KNOWN)}, "
                f"groups: {sorted(GROUPS)}, or {NONE!r} for no lever"
            )
    return frozenset(names)


def resolve(value: str | None, *, bf16: bool) -> tuple[frozenset[str], str]:
    """The levers a pipeline runs for an ``ENV_VAR`` value, and where they come from (for its
    log line).

    ``parse``'s levers. When the value names none (``DEFAULT``) and the pipeline dtype is not
    bf16 (``bf16`` false), the default leaves out ``BF16_ONLY``, so that a default never fails
    a deployment that runs without it; named explicitly, those levers still raise at load.
    """
    enabled = parse(value)
    items = _items(value)
    if items:
        return enabled, f"{ENV_VAR}={','.join(items)}"
    skipped = sorted(enabled & BF16_ONLY) if not bf16 else []
    if not skipped:
        return enabled, "default"
    return enabled - frozenset(skipped), (
        f"default; {', '.join(skipped)} not taken: the pipeline dtype is not bfloat16"
    )


def from_env(*, bf16: bool) -> tuple[frozenset[str], str]:
    """``resolve`` of this process's ``ENV_VAR`` (read when the pipeline is built)."""
    return resolve(os.environ.get(ENV_VAR), bf16=bf16)
