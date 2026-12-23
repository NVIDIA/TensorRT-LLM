# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stage's sliding-window layers on the multi-instance context FMHA.

The ``fmk_pure_context_fmha`` install also puts the multi-instance context FMHA in front of every
sliding-window layer the stage owns, with the kernel's sliding-window build (``window`` = the
layers' cyclic window): pure context steps only. A call whose cyclic window differs, or that the
library declines for another reason, runs the library the layer would run without this path (the
first of its other FMHA libraries that takes the call). The library goes first in the layer's
list, so it is found before the built-in library that otherwise takes pure context steps whole.

Numerics: the same E4M3 Q / K / V and P, fp32 accumulation and BF16 output as on the
full-attention layers, against the built-in library's cubin in another summation order and P
rounding point (numeric, not bitwise); the K / V appended to the cache are the thop
preprocess's, bitwise the built-in op's.
"""

from __future__ import annotations

import dataclasses
import time
from typing import List, Optional, Tuple

import torch
from torch.utils._python_dispatch import _disable_current_modes

from tensorrt_llm._torch.attention.backends.fmha.fallback import FallbackFmha
from tensorrt_llm._torch.attention.backends.fmha.interface import FmhaPhase
from tensorrt_llm._torch.attention.backends.fmha.phased import PhasedFmha

from ... import dispatch as _dispatch
from ..._tep import module as _tep_module
from . import stage_library as _stage

_library = _tep_module("kernels.fmk_context_fmha.attention")
_fmk = _tep_module("ops.attention.context_fmha_fmk")

#: Planner settings of sliding-window plans: their items are short (at most window / tile_n + 2
#: key tiles), so pieces may be shorter and cost less than on full-attention layers.
WINDOW_PLAN_KWARGS = dict(min_piece=8, piece_overhead=6.0)


def _window_plan(q_lens, kv_lens, num_ctas: int, window: int, device) -> "_fmk.FmkPlan":
    num_heads, num_kv_heads = _dispatch.FMK_STAGE_HEADS
    return _stage._op.plan_context_fmha(
        q_lens,
        kv_lens,
        num_ctas=num_ctas,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        num_inst=_library.NUM_INST,
        tile_n=_library.TILE_N,
        device=device,
        window=window,
        **WINDOW_PLAN_KWARGS,
    )


class StageWindowPlans(_stage.StagePlans):
    """``StagePlans`` of the sliding-window build: the latest lengths' plan at the stage's
    heads, shared by the stage's sliding-window layers of a step."""

    def __init__(self, num_ctas: int, window: int):
        super().__init__(num_ctas)
        self.window = int(window)

    def get(self, q_lens, kv_lens, device) -> "_fmk.FmkPlan":
        key = (q_lens, kv_lens, device)
        if key != self._key:
            start = time.perf_counter()
            self._plan = _window_plan(q_lens, kv_lens, self.num_ctas, self.window, device)
            self.plan_seconds += time.perf_counter() - start
            self.planned += 1
            self._key = key
        return self._plan


class FmkPureContextSwaFmha(_library.FmkPureContextFmha):
    """``FmkPureContextFmha`` on a sliding-window layer: the kernel's sliding-window build; a
    declined call runs the first of the layer's other libraries that takes it."""

    LEVER = "fmk_pure_context_fmha_swa"
    KERNEL_V53 = _stage.V53

    def __init__(self, attn, fallback: FallbackFmha, plans: StageWindowPlans, workspace, others):
        super().__init__(attn, fallback, plans, workspace)
        self.window = plans.window
        #: The layer's FMHA libraries without this one, in their order.
        self._others: List = list(others)

    def _decline(self, params, lengths) -> Optional[str]:
        if params.cyclic_attention_window_size != self.window:
            return (
                f"a cyclic window of {params.cyclic_attention_window_size} (built for "
                f"{self.window})"
            )
        # The base refuses every window shorter than the context; this build serves it.
        unwindowed = dataclasses.replace(params, cyclic_attention_window_size=0)
        return super()._decline(unwindowed, lengths)

    def _baseline(self):
        """The library the manager would pick for this call without this one."""
        q, k, v, metadata, forward_args = self._call
        for fmha in self._others:
            if fmha.is_supported(q, k, v, metadata, forward_args):
                return fmha
            if isinstance(fmha, PhasedFmha) and fmha.is_supported(
                q, k, v, metadata, forward_args, phase=FmhaPhase.CONTEXT
            ):
                return fmha
        return self._fallback

    def _run_declined(self, params) -> None:
        self._baseline().forward(*self._call)
        self.context_calls += 1


def window_of(layers) -> int:
    """The one cyclic window of the stage's sliding-window layers (0 if it owns none).

    Raises:
        ValueError: for sliding-window layers of more than one window.
    """
    windows = sorted(
        {
            int(layer.self_attn.attention_window_size or 0)
            for layer in layers
            if layer.self_attn.is_sliding
        }
        - {0}
    )
    if len(windows) > 1:
        raise ValueError(f"{_dispatch.TAG} fmk SWA: sliding windows {windows} on one stage")
    return windows[0] if windows else 0


def stage_swa_warm_up(device, num_ctas: int, workspace, window: int) -> None:
    """Compile the sliding-window build at the stage's heads on a synthetic call (one request
    of 256 rows at the end of 12,800 zero keys) and check that every head was written finite."""
    num_heads, num_kv_heads = _dispatch.FMK_STAGE_HEADS
    pages, rows = 400, 256
    q = torch.zeros(rows, num_heads, _fmk.HEAD_DIM, dtype=torch.float8_e4m3fn, device=device)
    pool = torch.zeros(
        2 * pages, num_kv_heads, _fmk.PAGE, _fmk.HEAD_DIM, dtype=torch.float8_e4m3fn, device=device
    )
    ids = torch.arange(pages, dtype=torch.int32, device=device)
    table = torch.stack([2 * ids, 2 * ids + 1]).unsqueeze(0).contiguous()
    cu_q = torch.tensor([0, rows], dtype=torch.int32, device=device)
    kv_lens = torch.tensor([pages * _fmk.PAGE], dtype=torch.int32, device=device)
    scales = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)
    out = torch.full(
        (rows, num_heads, _fmk.HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=device
    )
    plan = _window_plan((rows,), (pages * _fmk.PAGE,), num_ctas, window, device)
    _stage._op.paged_context_fmha_fmk(
        q,
        pool,
        table,
        cu_q,
        kv_lens,
        plan,
        scales[0:1],
        scales[1:2],
        out,
        workspace=workspace,
        **_stage.stage_kernel_kwargs(window),
    )
    if not bool(torch.isfinite(out).all()):
        raise ValueError(f"{_dispatch.TAG} fmk SWA: the sliding-window warm-up call failed")


def prepare_swa(layers, compute_capability, workspace, num_ctas: int) -> Tuple[List, int]:
    """The stage's sliding-window layers the build serves and their window, after the checks
    and a warm-up of the sliding-window build on ``workspace``; no layer changes.

    Raises:
        ValueError: if a sliding-window layer is not one the kernel serves, or the warm-up
            failed.
    """
    sm = _dispatch.sm_of(compute_capability)
    sliding = [layer.self_attn for layer in layers if layer.self_attn.is_sliding]
    if not sliding:
        return [], 0
    window = window_of(layers)
    refused = [
        f"layer {attention.layer_idx}: {reason}"
        for attention in sliding
        if (reason := _stage.stage_refusal(attention, sm)) is not None
    ]
    if refused:
        raise ValueError(
            f"{_dispatch.TAG} fmk SWA cannot take the stage's sliding-window layers: "
            + "; ".join(refused)
        )
    device = torch.device("cuda", torch.cuda.current_device())
    with _disable_current_modes():
        stage_swa_warm_up(device, num_ctas, workspace, window)
    return sliding, window


def commit_swa(sliding, window: int, workspace, num_ctas: int) -> int:
    """Put an ``FmkPureContextSwaFmha`` first in every sliding-window layer's FMHA list that has
    none; returns the number of layers."""
    plans = StageWindowPlans(num_ctas, window)
    for attention in sliding:
        attn = attention.attn
        libs = attn._fmha_manager.fmha_libs
        if any(isinstance(fmha, FmkPureContextSwaFmha) for fmha in libs):
            continue
        fallback = next(fmha for fmha in libs if isinstance(fmha, FallbackFmha))
        others = list(libs)
        libs.insert(0, FmkPureContextSwaFmha(attn, fallback, plans, workspace, others))
        attn._fmha_manager._cache.clear()
    return len(sliding)


__all__ = [
    "FmkPureContextSwaFmha",
    "StageWindowPlans",
    "commit_swa",
    "prepare_swa",
]
