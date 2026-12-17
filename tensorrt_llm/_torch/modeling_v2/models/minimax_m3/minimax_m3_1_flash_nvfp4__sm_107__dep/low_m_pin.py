# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_LOW_M: every MXFP8 GEMM of up to 32 rows the DEP target serves through FlashInfer's CuTe DSL path runs
FlashInfer's SM100 low-M runner at its default tactic (``mxfp8_cute_pinned_tactics.run_low_m``), as the fork point's
engine table did for an opted-in model, where FlashInfer's own path now runs its SM107 kernel.

The final install pass gives each MXFP8 linear a frozen handle at build time:

* the target's MXFP8 projections (trunk qkv_proj / o_proj, the shared experts, the dense MLPs) without one from
  DEP_PROJ_PIN / DEP_DENSE_PIN take a low-M-only handle (``merge_mxfp8.set_stock_pin``): their stock apply and their
  hand-off method's FlashInfer fallback run it up to 32 rows;
* the drafter's routed MXFP8 weights (MXDRAFT) take one per weight shape (``drafter_mxfp8.set_low_m``): the CuTe DSL
  fallback of its GEMM runs it up to 32 rows.

A projection whose method takes no handle logs why. TRT-LLM's FlashInfer runner and the engine's table are untouched;
the table's ``TRTLLM_M31_DISABLE_MXFP8_CUTE_PIN=1`` turns the route off.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Optional

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm import (
    mxfp8_cute_pinned_tactics as _pin,
)
from tensorrt_llm._torch.modules.linear import Linear, MXFP8LinearMethod
from tensorrt_llm._utils import mpi_rank
from tensorrt_llm.logger import logger

from . import drafter_mxfp8 as _mxd
from .merge_mxfp8 import set_stock_pin, stock_pinned

_TAG = "[M3.1 DEP] DEP_LOW_M"
_LOGGED: set = set()


def _log_once(outcome: str, detail: str) -> None:
    if (outcome, detail) not in _LOGGED:
        _LOGGED.add((outcome, detail))
        logger.info(f"{_TAG} {outcome}: {detail}")


def install(
    target: Optional[torch.nn.Module], draft: Optional[torch.nn.Module] = None
) -> Dict[str, int]:
    """Freeze the low-M handles of ``target``'s MXFP8 linears and ``draft``'s routed MXFP8 weights (after every other
    install). Returns how many got one, per method class (the drafter's under ``"drafter"``); logs the counts once."""
    counts: Counter = Counter()
    for name, module in target.named_modules() if target is not None else ():
        if not isinstance(module, Linear) or not isinstance(
            getattr(module, "quant_method", None), MXFP8LinearMethod
        ):
            continue
        if not stock_pinned(module):
            n, k = module.weight.shape
            why = set_stock_pin(module, _pin.freeze_low_m(f"DEP_LOW_M {name}", n, k))
            if why is not None:
                _log_once("not installed", f"{name}: {why}")
                continue
        counts[type(module.quant_method).__name__] += 1
    shapes = set()
    for module in draft.modules() if draft is not None else ():
        form = module.__dict__.get(_mxd.ATTR)
        if not isinstance(form, tuple) or not form or not isinstance(form[0], torch.Tensor):
            continue
        shape = (int(form[0].shape[0]), int(form[0].shape[1]))
        if shape not in shapes:
            shapes.add(shape)
            handle = _pin.freeze_low_m(f"DEP_LOW_M drafter [{shape[0]}, {shape[1]}]", *shape)
            if handle is None:
                _log_once("not installed", "drafter: the table is off, or not SM107")
                break
            _mxd.set_low_m(*shape, handle)
        counts["drafter"] += 1
    if counts:
        detail = ", ".join(f"{cls} {count}" for cls, count in sorted(counts.items()))
        logger.info(
            f"{_TAG} rank {mpi_rank()}: low-M handles on {sum(counts.values())} projections ({detail})"
        )
    return dict(counts)
