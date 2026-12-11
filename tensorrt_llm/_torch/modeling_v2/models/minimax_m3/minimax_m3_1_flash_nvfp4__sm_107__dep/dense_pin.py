# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_DENSE_PIN: the dense layers' MLP GEMMs (gate_up_proj [24576, 6144] and down_proj [6144, 12288], the first
layers' unsharded MLP under attention DP) run FlashInfer's CuTe DSL MXFP8 GEMM at a pinned non-split-K tactic in the
decode rows, instead of the CuTe DSL heuristic config (the AutoTuner's pick there; FlashInfer's CUTLASS is 2-3x
slower at these shapes).

The custom_ops/mxfp8_cute_pinned_tactics table has no entry for either shape; these entries are engaged for the two
projections' own calls only (``engaged_for`` overrides), like DEP_PROJ_PIN's qkv_proj / o_proj. Every non-split-K
tactic keeps each output's full-K accumulation order, so the output is bitwise the heuristic config's (and FlashInfer's
CUTLASS GEMM's). Single-GPU microbenchmark (cold weights, six rotating weight sets, CUDA graph, PDL; us per GEMM, two
replicates): gate_up 15.41..15.46 -> 14.18..14.31 at 58 / 64 rows (bucket 64, tile (128, 64), cluster (1, 1), swap) and
-> 15.10..15.14 at 80 rows (bucket 128, tile (256, 128), cluster (2, 1), swap); down 19.96..20.04 -> 12.53..12.74 at 58
/ 64 / 80 rows (tile (256, 64), cluster (2, 2), swap, prefetch). About -8.5 / -7.6 us a dense layer at 64 / 80 rows.

DEP_DENSE_PIN_DOWN17: down_proj's calls lower the table's row floor to DOWN_MIN_ROWS (17), so 17..32 rows take its
bucket-64 tactic too instead of FlashInfer's CuTe DSL heuristic config (the AutoTuner's pick there). The tactic is
non-split-K like the heuristic config, so the output is unchanged bit for bit (checked at every row count 17..32). Chain
microbenchmark (three dense layers, cold weights, CUDA graph): about -0.45 us per down_proj at 24 / 32 rows; at 16 rows
the heuristic is faster (+0.24 us for the pin), so 16 rows and fewer keep it. gate_up_proj keeps the floor (the
bucket-64 tactic ties the heuristic at 24 / 32 rows).

The pins act where the projection's GEMM runs through the family table: the MXFP8 hand-off apply (``merge_mxfp8``),
inside ``engaged``, and a stock-apply call that would run FlashInfer's MXFP8 runner (decode-graph capture), through
the projection's ``PinnedGemm`` handle frozen at install (``merge_mxfp8.STOCK_PIN_ATTR``): the pinned tactic from the
projection's row floor, FlashInfer's SM100 low-M runner below it up to 32 rows. TRT-LLM's FlashInfer runner and the
engine's table are untouched. The table's ``TRTLLM_M31_DISABLE_MXFP8_CUTE_PIN=1`` disables
every entry.
"""

from __future__ import annotations

import types
from typing import TYPE_CHECKING, Dict, Iterable, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm import (
    mxfp8_cute_pinned_tactics as _pin,
)
from tensorrt_llm._torch.modules.linear import Linear, MXFP8LinearMethod
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig

#: down_proj's row floor for the pinned tactics.
DOWN_MIN_ROWS = 17
PROJECTIONS = ("gate_up_proj", "down_proj")
#: (N, K, M bucket) -> tactic, ahead of the table for the dense MLP projections' own calls.
DENSE_TACTICS: Dict[Tuple[int, int, int], _pin.Tactic] = {
    (24576, 6144, 64): ((128, 64), (1, 1), True, False, 1),
    (24576, 6144, 128): ((256, 128), (2, 1), True, False, 1),
    (6144, 12288, 64): ((256, 64), (2, 2), True, True, 1),
    (6144, 12288, 128): ((256, 64), (2, 2), True, True, 1),
}

# The (outcome, detail) pairs already logged.
_LOGGED: set = set()


def _log_once(outcome: str, detail: str) -> None:
    if (outcome, detail) not in _LOGGED:
        _LOGGED.add((outcome, detail))
        logger.info(f"[M3.1 DEP] DEP_DENSE_PIN {outcome}: {detail}")


def proj_decline_reason(proj: Optional[torch.nn.Module]) -> Optional[str]:
    """Why the projection ``proj`` keeps its stock forward, or None if its GEMM may run with the pins engaged."""
    if not isinstance(proj, Linear):
        return f"{type(proj).__name__} is not a Linear"
    if not isinstance(proj.quant_method, MXFP8LinearMethod):
        return f"quant method {type(proj.quant_method).__name__}"
    n, k = proj.weight.shape
    if not any(key[:2] == (n, k) for key in DENSE_TACTICS):
        return f"no pinned tactic for [{n}, {k}]"
    if "forward" in proj.__dict__:
        return "its forward is already replaced"
    return None


def min_rows(name: str) -> Optional[int]:
    """The pinned tactics' row floor for projection ``name``'s calls (None: the table's)."""
    return DOWN_MIN_ROWS if name == "down_proj" else None


def engaged(name: str):
    """The pins' engagement for the calls of projection ``name`` (gate_up_proj / down_proj) made inside."""
    return _pin.engaged_for(f"DEP_DENSE_PIN {name}", DENSE_TACTICS, min_rows(name))


def _pinned_forward(self: Linear, *args, **kwargs):
    with engaged(self._dep_dense_pin):
        return type(self).forward(self, *args, **kwargs)


def freeze(name: str, proj: torch.nn.Module) -> Optional[_pin.PinnedGemm]:
    """Projection ``name``'s pinned tactics for its [N, K] weight, resolved once (None: table off or not SM107)."""
    n, k = proj.weight.shape
    return _pin.freeze(
        f"DEP_DENSE_PIN {name} (stock apply)", int(n), int(k), DENSE_TACTICS, min_rows(name)
    )


def _installed(proj: torch.nn.Module) -> bool:
    return getattr(proj.__dict__.get("forward"), "__func__", None) is _pinned_forward


def install(layers: Iterable[torch.nn.Module], model_config: ModelConfig) -> int:
    """Engage the pins for the GEMM of each layer's MLP gate_up_proj / down_proj that ``proj_decline_reason`` admits
    (the dense layers'; the MoE layers' MLP has no such projections). Returns how many projections' methods consume
    their frozen pinned tactics, including any an earlier call installed; an admitted projection whose method takes
    none logs "stock apply not pinned" and is not counted; 0 under torch.compile (the engagement is a Python context
    around the call). Logs each distinct decline once."""
    if model_config.extra_attrs.get("torch_compile_enabled", False):
        _log_once("not installed", "torch.compile is on")
        return 0
    from .merge_mxfp8 import set_stock_pin, stock_pinned

    count = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        for name in PROJECTIONS:
            proj = getattr(mlp, name, None)
            if proj is None:
                continue
            if not _installed(proj):
                reason = proj_decline_reason(proj)
                if reason is not None:
                    _log_once("not installed", f"{name}: {reason}")
                    continue
                proj._dep_dense_pin = name
                proj.forward = types.MethodType(_pinned_forward, proj)
                why = set_stock_pin(proj, freeze(name, proj))
                if why is not None:
                    # admitted but inert: no method of its consumes a pinned tactic
                    _log_once("stock apply not pinned", f"{name}: {why}")
            if stock_pinned(proj):
                count += 1
    return count


def engagement(count: int) -> str:
    """The engagement line's state for ``count`` installed projections."""
    if not _pin.ENABLED:
        return "off (TRTLLM_M31_DISABLE_MXFP8_CUTE_PIN=1)"
    if not count:
        return "not installed"
    return f"on {count} dense MLP projections (down_proj from {DOWN_MIN_ROWS} rows)"
