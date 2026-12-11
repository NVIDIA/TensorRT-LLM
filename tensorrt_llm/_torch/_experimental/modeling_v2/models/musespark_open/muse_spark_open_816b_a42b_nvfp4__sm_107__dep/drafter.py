# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The drafter block decode of a DEP rank (the attention-DP drafter forward).

Under attention DP every rank holds the whole DFlash drafter (all query and KV heads of each
of its layers, an unsharded MLP) and runs its block decode on its own requests, over its own
drafter context: the KV cache manager's draft pages (a TRTLLM drafter with a shared draft KV)
or the DFlash worker's arena. The built-in block decode convolves each sublayer's input and
output with a chain of elementwise launches (``dflash2_grouped_conv``) and, over pages, runs
the trtllm-gen decode kernel causally, then fixes up each query's later block keys
(``block_upper_triangle_fixup``). This module puts the TEP target's drafter kernels on that
world-1 drafter. They take any head count whose query heads per KV head fit their tile, so a
DEP rank installs them as they are; nothing here changes the TEP target:

* ``block_conv``: every built-in ``DFlash2BlockConv`` re-classed as the TEP target's
  ``FusedDFlash2BlockConv`` (``kernels/drafter_block_decode``): the convolution behind the
  coefficient projection as one kernel, bit for bit the built-in convolution.
* ``block_decode``: the TEP target's ``windowed_block_decode`` bound as the drafter's
  ``dflash_forward``: the built-in forward written out for the path this drafter takes, with
  each layer's block K/V append and its windowed attention one ``dflash_window_attention``
  call over the pages (or the arena), and the multi-request split geometry
  (``kernels/wide_drafter_window_attention``) for block decodes of 33..1024 rows. A step
  outside that path runs the built-in forward. Its attention is not the built-in kernel's
  arithmetic: a DEP rank's drafts are then those of the TEP target's drafter (lossless
  numerics, not bit for bit the built-in drafter).

Selected by ``MUSESPARK_OPEN_DEP_DRAFTER`` (``KNOB``): a comma-separated subset of ``PARTS``,
or ``all``; unset or empty installs nothing, imports nothing and makes no collective call, so
the knob must be set on every rank or on none. A selection is agreed over the ranks of the
group (``agreed_refusal``) together with each rank's reason to refuse, so a part one rank
cannot take is refused on every rank.

``install`` is the one entry. The drafter's DFlash 2 convolutions exist only once its
checkpoint has loaded, so the shell calls it after the drafter load (``t_path.install`` calls
it first); a second call changes nothing.
"""

from __future__ import annotations

import os
from importlib import import_module
from types import ModuleType
from typing import Mapping, Optional, Tuple

from . import _tep

#: The environment variable that selects the drafter parts of this target.
KNOB = "MUSESPARK_OPEN_DEP_DRAFTER"

#: The parts ``KNOB`` selects, in install order.
PARTS: Tuple[str, ...] = ("block_conv", "block_decode")

#: The log and error tag of this module.
TAG = "[musespark_open dep] drafter:"

#: The TEP target modules this module reads (relative to ``_tep.TEP_PACKAGE``), and what for.
TEP_MODULES: Mapping[str, str] = {
    "kernels.drafter_block_decode.block_decode": (
        "the fused block convolution and the windowed block decode"
    ),
    "kernels.wide_drafter_window_attention.attention": (
        "the block decode's window attention on a multi-request split geometry"
    ),
    "dispatch": "the agreement over the attention-DP ranks",
}


def tep(name: str) -> ModuleType:
    """The TEP target's module ``name`` (a key of ``TEP_MODULES``), imported on first use.

    Raises:
        KeyError: for a module this target does not declare it reads.
    """
    if name not in TEP_MODULES:
        raise KeyError(f"{TAG} the dep target does not read the TEP module {name!r}")
    return import_module(f"{_tep.TEP_PACKAGE}.{name}")


def selected_parts(environ: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]:
    """The parts ``KNOB`` selects, in ``PARTS`` order; () when it is unset or empty.

    Raises:
        ValueError: an unknown part.
    """
    environ = os.environ if environ is None else environ
    raw = environ.get(KNOB, "").strip().lower()
    if not raw:
        return ()
    if raw == "all":
        return PARTS
    names = {item.strip() for item in raw.split(",") if item.strip()}
    unknown = sorted(names - set(PARTS))
    if unknown:
        raise ValueError(f"{TAG} {KNOB}={raw!r}: unknown parts {unknown}; expected {list(PARTS)}")
    return tuple(name for name in PARTS if name in names)


def attention_tp(mapping) -> int:
    """The tensor-parallel size of attention: 1 on an attention-DP rank, else ``tp_size``."""
    if getattr(mapping, "enable_attention_dp", False):
        return 1
    return int(getattr(mapping, "tp_size", 1) or 1)


def block_convs(draft_model) -> int:
    """How many DFlash 2 block convolutions ``draft_model`` holds (none before its checkpoint loads)."""
    return sum(
        len(convs or ())
        for convs in (
            getattr(draft_model, "attention_convs", None),
            getattr(draft_model, "mlp_convs", None),
        )
    )


def unsupported_reason(draft_model, mapping, parts: Tuple[str, ...]) -> Optional[str]:
    """Why this rank cannot install ``parts`` on ``draft_model``, or None.

    Host checks only. ``block_decode`` reads the TEP target's own refusal of the drafter
    (class, forward, attention geometry at every context dtype the block decode reads) and
    the wide geometry of its block.
    """
    tp = attention_tp(mapping)
    if tp != 1:
        return (
            f"attention is {tp}-way tensor parallel: the drafter's heads are sharded, which the "
            "TEP target serves"
        )
    if draft_model is None:
        return "the model has no drafter"
    if "block_conv" in parts and not block_convs(draft_model):
        return "the drafter has no DFlash 2 block convolutions (not loaded, or not DFlash 2)"
    if "block_decode" in parts:
        block_decode = tep("kernels.drafter_block_decode.block_decode")
        reason = block_decode.block_decode_unsupported_reason(draft_model)
        if reason is not None:
            return f"block_decode: {reason}"
        wide = tep("kernels.wide_drafter_window_attention.attention")
        reason = wide.wide_geometry_unsupported_reason(int(draft_model.block_size))
        if reason is not None:
            return f"block_decode: the wide window attention: {reason}"
    return None


def install(shell, environ: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]:
    """Install the parts ``KNOB`` selects on ``shell.llm.draft_model``; returns the parts.

    Unset or empty ``KNOB``: returns () and touches nothing (no import, no collective).
    Otherwise collective over the ranks of the mapping's group: the selection and each
    rank's refusal are agreed first, then the parts install in ``PARTS`` order. Idempotent:
    each TEP install logs only what it changed.

    Raises:
        ValueError: a selection error, ranks that disagree, or a part that cannot install
            (every rank alike).
    """
    parts = selected_parts(environ)
    if not parts:
        return ()
    llm = shell.llm
    mapping = llm.model.model_config.mapping
    draft_model = getattr(llm, "draft_model", None)
    local = unsupported_reason(draft_model, mapping, parts)
    reason = tep("dispatch").agreed_refusal(mapping, local, facts=parts)
    if reason is not None:
        raise ValueError(f"{TAG} {KNOB} cannot install {list(parts)}: {reason}")
    tep("kernels.drafter_block_decode.block_decode").install(
        draft_model, "block_conv" in parts, "block_decode" in parts
    )
    if "block_decode" in parts:
        tep("kernels.wide_drafter_window_attention.attention").install(draft_model)
    return parts
