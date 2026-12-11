# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_OSKN: the target's o_proj [6144, 8192] at the decode rows runs the SM107 CuTe DSL split-K 2 kernel
(``gemm_provider.RUBIN_SPLIT_K2``) into a per-layer output buffer that the step's prologue zeroed, instead of
cuBLASLt algo 66.

Split-K 2 streams o_proj's weight through twice the CTAs of a full-K tactic (o_proj is per-SM-ingress bound at the
decode rows) and reduces the two K halves with TMA reduce-add stores, so its output must hold zeros at launch. The
runner's own zero-fill costs a launch on the chain before every call; here every installed o_proj owns a slot of one
device buffer ([sites, MAX_ROWS, 6144] BF16, reserved outside capture), and the target's forward zeroes the step's
slots with one memset before the first layer (``begin``). A slot serves one o_proj call per step; any other call (a
second call of the same layer, other rows, no armed step) takes the provider's route.

Only layers whose router does not fold beside o_proj get a slot (at DEP8 and up the dense layers; every layer where
DEP_ROUTER_FOLD is not installed): split-K 2 takes the SMs the fold's aux work runs on, which then serializes
(microbenchmark at 80 rows, chain with the fold: +2.0..+2.6 us a layer; without it: -0.6..-1.5 us at 24..80 rows).

Numerics: the two halves are BF16-rounded partials added into zeros, 0 + a = a exactly and then a + b, so the result
does not depend on which half lands first (deterministic over replays) but is not bitwise the full-K GEMM (rel-L2
about 3e-3, one BF16 rounding). Target only: the drafter's o_proj has no slot. Gated on GSM8K and natural AL.

With PDL the split-K 2 GEMM launches as a programmatic dependent of the kernel before it and loads the weight of its
first ``PRESTAGE_STAGES`` pipeline stages before it waits for that kernel (the weight is a parameter, never written by
the step). Bit for bit the plain launch (same tiles, same K order). Microbenchmark (chain qkv -> quantize -> o_proj ->
add + RMSNorm -> gate_up, 57 cold layers, CUDA graph): -0.20 us a layer from the PDL launch, -0.25 / -0.25 / -0.31 /
-0.27 us with 4 stages prestaged at 80 / 64 / 48 / 24 rows; prestaging every stage loses (+0.06).

Rows: MIN_ROWS..MAX_ROWS (a 3-request step with 7 draft tokens, 24 rows, keeps the provider's route; GSM8K and the
natural acceptance length match a floor of 24 within noise).
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional

import torch

from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm._utils import mpi_rank
from tensorrt_llm.logger import logger

#: The pipeline stages whose weight the split-K GEMM loads before its PDL wait.
PRESTAGE_STAGES = 4
#: o_proj's [N, K] at the attention-DP geometry.
N, K = 6144, 8192
#: The decode rows the route serves (per rank); MAX_ROWS sizes the slots.
MIN_ROWS, MAX_ROWS = 32, 128

_SITE = "_m31_oskn_site"
_TAG = "[M3.1 DEP] DEP_OSKN"
# Per device: the flat BF16 slot buffer, [sites * MAX_ROWS * N].
_POOLS: dict = {}
# The step in flight: (device, rows) while armed, and the sites that took their slot.
_STEP: dict = {"armed": None, "used": set()}
_STATE: dict = {"sites": 0}
_LOGGED: set = set()


def _log_once(outcome: str, detail: str) -> None:
    if (outcome, detail) not in _LOGGED:
        _LOGGED.add((outcome, detail))
        logger.info(f"{_TAG} {outcome}: {detail}")


def serves_rows(rows: int) -> bool:
    return MIN_ROWS <= rows <= MAX_ROWS


def install(
    layers: Iterable[torch.nn.Module],
    method_type: type,
    folds: Callable[[torch.nn.Module], bool] = lambda layer: False,
) -> int:
    """Give a slot to the o_proj of each layer whose quant method is ``method_type`` (or a subclass: the decode's
    MXFP8 hand-off GEMM) with an E4M3 [6144, 8192] weight, unless ``folds(layer)`` (its router folds beside o_proj);
    returns how many layers have one."""
    sites = _STATE["sites"]
    for layer in layers:
        o_proj = getattr(getattr(layer, "self_attn", None), "o_proj", None)
        if o_proj is None or getattr(o_proj, _SITE, None) is not None:
            continue
        if folds(layer):
            _log_once("not installed", "the layer's router folds beside o_proj (DEP_ROUTER_FOLD)")
            continue
        weight = getattr(o_proj, "weight", None)
        if not isinstance(getattr(o_proj, "quant_method", None), method_type):
            _log_once("not installed", "o_proj does not take the decode's MXFP8 hand-off")
            continue
        if (
            not isinstance(weight, torch.Tensor)
            or tuple(weight.shape) != (N, K)
            or weight.dtype != torch.float8_e4m3fn
        ):
            _log_once("not installed", f"o_proj weight {getattr(weight, 'shape', None)}")
            continue
        setattr(o_proj, _SITE, sites)
        sites += 1
    _STATE["sites"] = sites
    return sites


def reserve(device: torch.device) -> int:
    """Allocate the slot buffer on ``device`` once, outside any graph capture; returns its bytes."""
    sites = _STATE["sites"]
    if not sites:
        return 0
    pool = _POOLS.get(device)
    if pool is None or pool.numel() < sites * MAX_ROWS * N:
        _POOLS[device] = torch.zeros(sites * MAX_ROWS * N, dtype=torch.bfloat16, device=device)
    return _POOLS[device].numel() * 2


def begin(rows: int, device: torch.device) -> bool:
    """Arm the step: zero the slots of a ``rows``-row step on ``device`` (one memset on the current stream, before the
    first layer). Returns whether it armed."""
    _STEP["armed"] = None
    _STEP["used"] = set()
    pool = _POOLS.get(device)
    if pool is None or not serves_rows(rows) or is_torch_compiling():
        return False
    pool[: _STATE["sites"] * rows * N].zero_()
    _STEP["armed"] = (device, rows)
    return True


def end() -> None:
    _STEP["armed"] = None
    _STEP["used"] = set()


def slot(module: torch.nn.Module, rows: int) -> Optional[torch.Tensor]:
    """The zeroed [rows, 6144] output slot of ``module`` (an installed o_proj) for this step, or None."""
    site = getattr(module, _SITE, None)
    armed = _STEP["armed"]
    if site is None or armed is None:
        return None
    device, step_rows = armed
    if rows != step_rows or module.weight.device != device:
        _log_once("declined", f"an o_proj call of {rows} rows in a {step_rows}-row step")
        return None
    if site in _STEP["used"]:
        _log_once("declined", "a second o_proj call of one layer in a step")
        return None
    _STEP["used"].add(site)
    _log_once("taken", f"rank {mpi_rank()}: o_proj split-K 2 into its zeroed slot at {rows} rows")
    pool = _POOLS[device]
    return pool[site * rows * N : (site + 1) * rows * N].view(rows, N)


def prestage(pdl: bool) -> Optional[int]:
    """The split-K GEMM's ``pdl_prestage`` (None: plain launch)."""
    return PRESTAGE_STAGES if pdl else None


def engagement() -> str:
    sites = _STATE["sites"]
    if not sites:
        return "not installed: no o_proj takes the decode's MXFP8 hand-off"
    return (
        f"o_proj on CuTe DSL split-K 2 into prologue-zeroed slots on {sites} layers at "
        f"{MIN_ROWS}..{MAX_ROWS} rows ({sites * MAX_ROWS * N * 2 / 2**20:.1f} MiB); "
        f"{PRESTAGE_STAGES} weight stages before the PDL wait"
    )
