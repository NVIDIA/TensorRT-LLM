# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""``fmk_pure_context_fmha`` on a stage: pure context steps' full-attention FMHA on the
multi-instance paged context FMHA, at the stage's 128 query / 16 KV heads.

The TEP target's library (``kernels/fmk_context_fmha/attention.FmkPureContextFmha``) goes just
before the thop fallback of every full-attention layer the stage owns; the stripped layers of
the other stages are never touched. It runs the same three steps as on a TEP4 rank: the thop
context preprocess (Q to E4M3, K / V appended to the paged cache), the host plan of the
step's lengths, and the CuTe DSL kernel. The kernel is compiled per (query, KV) head pair
and needs the query heads of one KV head to be a multiple of its 4 instances per CTA; 128 /
16 has the 8 query heads per KV head of a TEP4 rank's 32 / 4, so the same build serves it.
The plan is made at the stage's head counts (``stage_library.StagePlans``): 32 head groups of
4 per 128-row block, four times a TEP4 rank's work units, over the same per-CTA workspace
slots.

Numerics are the TEP library's: the same E4M3 Q / K / V and P, fp32 accumulation and BF16
output as the thop op's cubin, in another summation order and P rounding point (numeric, not
bitwise); the K / V appended to the cache are the preprocess's, bitwise the thop op's. A call
the library declines runs the thop op as before.

Construction-time, before any CUDA graph capture: the workspace is reserved and the kernel
compiled and warmed up at the stage's head counts (``stage_library.prepare``). Agreed over the
stages (``dispatch.agreed_install``): every stage checks its layers and builds the workspace,
the outcome is agreed, and only then are the libraries inserted.

The same install also serves the stage's sliding-window
layers with the kernel's sliding-window build (``stage_swa``), checked, warmed up and agreed
with the full-attention layers.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

from tensorrt_llm.logger import logger

from ... import dispatch as _dispatch
from ..._tep import module as _tep_module
from . import stage_library as _stage
from . import stage_swa as _swa

#: ``MUSESPARK_OPEN_FMK_TRIPLE_ROUTE`` (unset / ``kf`` / ``wide``), the TEP knob of the v53
#: build's triple-issuer route, honoured on the stages too (unset = the default route, the previous behaviour).
TRIPLE_ROUTE_ENV = "MUSESPARK_OPEN_FMK_TRIPLE_ROUTE"


def triple_route_knob() -> str:
    """``""`` (unset: leave the route alone), ``"kf"`` or ``"wide"``.

    Raises:
        ValueError: for any other value.
    """
    value = os.environ.get(TRIPLE_ROUTE_ENV, "").strip()
    if value not in ("", "kf", "wide"):
        raise ValueError(f"{_dispatch.TAG} {TRIPLE_ROUTE_ENV}={value!r}: expected kf or wide")
    return value


def install(text_model, mapping, compute_capability: Optional[Tuple[int, int]]) -> int:
    """Put the multi-instance context FMHA in front of the thop fallback of every full-attention
    layer of the stage, and its sliding-window build first in every sliding-window layer's FMHA
    list (``stage_swa``); returns the number of full-attention layers changed.

    Collective over the stages (the outcome is agreed before any layer changes). Raises
    ``ValueError`` on every stage alike when some stage refuses (not sm107, a layer the kernel
    does not serve, head counts other than ``dispatch.FMK_STAGE_HEADS``, a stage without a
    full-attention layer, or a failing compile / warm-up).
    """
    layers = _dispatch.owned_layers(text_model)

    route = triple_route_knob()

    def build():
        if not any(not layer.self_attn.is_sliding for layer in layers):
            raise ValueError(
                f"{_dispatch.TAG} fmk_pure_context_fmha: stage {text_model._pp_stage} has no "
                "full-attention layer"
            )
        try:
            prepared = _stage.prepare(layers, compute_capability)
            swa = _swa.prepare_swa(
                layers, compute_capability, prepared.workspace, prepared.num_ctas
            )
            return prepared, swa
        except ValueError:
            raise
        except Exception as error:  # noqa: BLE001 - the warm-up's failure must reach the agreement
            raise RuntimeError(
                f"{_dispatch.TAG} fmk_pure_context_fmha could not build its workspace or warm "
                f"up: {error!r}"
            ) from error

    prepared, (sliding, window) = _dispatch.agreed_install(
        mapping, build, (ValueError, RuntimeError)
    )
    changed = prepared.commit()
    swa_note = ""
    if sliding:
        swa_changed = _swa.commit_swa(sliding, window, prepared.workspace, prepared.num_ctas)
        swa_note = (
            f"; sliding-window build on its {swa_changed} sliding-window layers (window {window})"
        )
    logger.info(
        f"{_dispatch.TAG} fmk_pure_context_fmha: pure context steps of stage "
        f"{text_model._pp_stage} run the multi-instance context FMHA on its {changed} "
        f"full-attention layers at {_dispatch.FMK_STAGE_HEADS[0]} / "
        f"{_dispatch.FMK_STAGE_HEADS[1]} heads ({prepared.num_ctas} CTAs, workspace "
        f"{prepared.workspace.nbytes / 2**20:.1f} MiB; {_stage._fmk.build_note()}){swa_note}"
    )
    if route:
        # The v53 library's triple route is set only by the TEP install; the stages' v53 calls
        # (attention.py ``_triple``) read the same module state, so set it here too (dual and triple builds are bitwise).
        lib53 = _tep_module("kernels.fmk_context_fmha.attention_v53")
        lib53._ROUTE["wide"] = route == "wide"
        if lib53._ROUTE["wide"]:
            logger.info(
                f"{_dispatch.TAG} fmk_pure_context_fmha: stage {text_model._pp_stage} triple route wide "
                f"(full-attention calls with every request >= {lib53.TRIPLE_WIDE_MIN_KV} keys)"
            )
    return changed
