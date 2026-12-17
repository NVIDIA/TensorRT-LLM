# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_PROJ_PIN: each layer's qkv_proj and o_proj run FlashInfer's CuTe DSL MXFP8 GEMM at the tuned tactic that
``ops/gemm/mxfp8_cute_pinned_tactics`` pins for their shape (non-split-K, so bitwise the default tactic's output),
where the table has one: 33..128 rows at [9856, 6144] and [6144, 8192].

The table is engaged for these two projections' own calls (``engaged_for``), not for the process: the shared
expert's [6144, 6144] entry stays unengaged. It acts where the projection's GEMM runs through the table's ``run``
(the MXFP8 hand-off apply in ``merge_mxfp8``) and where a stock-apply call would run FlashInfer's MXFP8 runner
(decode-graph capture): there the projection's ``PinnedGemm`` handle, frozen at install
(``merge_mxfp8.STOCK_PIN_ATTR``), runs the GEMM, at the pinned tactic from 33 rows and on FlashInfer's SM100 low-M
runner up to 32 rows. TRT-LLM's FlashInfer runner and the engine's table are untouched.

qkv_proj's own calls take tactic (256, 64), cluster (2, 2), swap, prefetch at bucket 64 (33..64 rows) instead of the
table's (128, 64), cluster (1, 4), no swap (an ``engaged_for`` override for qkv_proj only; the table and every other
caller keep their entry). Non-split-K like the table's entry, so the output is bitwise the same; it measured 8.32 vs
8.46 us per cold call at 64 rows.

The table's ``TRTLLM_MXFP8_CUTE_PIN=0`` disables every entry.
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

PROJECTIONS = ("qkv_proj", "o_proj")
# qkv_proj's bucket-64 tactic, ahead of the table's entry for its own calls.
QKV_PIN64: Dict[Tuple[int, int, int], _pin.Tactic] = {
    (9856, 6144, 64): ((256, 64), (2, 2), True, True, 1),
}

# The (outcome, detail) pairs already logged.
_LOGGED: set = set()


def _log_once(outcome: str, detail: str) -> None:
    if (outcome, detail) not in _LOGGED:
        _LOGGED.add((outcome, detail))
        logger.info(f"[M3.1 DEP] DEP_PROJ_PIN {outcome}: {detail}")


def proj_decline_reason(proj: Optional[torch.nn.Module]) -> Optional[str]:
    """Why the projection ``proj`` keeps its stock forward, or None if its GEMM may run with the table engaged."""
    if not isinstance(proj, Linear):
        return f"{type(proj).__name__} is not a Linear"
    if not isinstance(proj.quant_method, MXFP8LinearMethod):
        return f"quant method {type(proj.quant_method).__name__}"
    n, k = proj.weight.shape
    if not any(key[:2] == (n, k) for key in _pin.TACTICS):
        return f"no pinned tactic for [{n}, {k}]"
    if "forward" in proj.__dict__:
        return "its forward is already replaced"
    return None


def overrides_for(name: str) -> Optional[Dict[Tuple[int, int, int], _pin.Tactic]]:
    """The projection ``name``'s own entries ahead of the table (``engaged_for``'s overrides), or None."""
    return QKV_PIN64 if name == "qkv_proj" else None


def _pinned_forward(self: Linear, *args, **kwargs):
    with _pin.engaged_for(f"DEP_PROJ_PIN {self._dep_proj_pin}", overrides_for(self._dep_proj_pin)):
        return type(self).forward(self, *args, **kwargs)


def freeze(name: str, proj: torch.nn.Module) -> Optional[_pin.PinnedGemm]:
    """Projection ``name``'s pinned tactics for its [N, K] weight, resolved once (None: table off or not SM107)."""
    n, k = proj.weight.shape
    return _pin.freeze(f"DEP_PROJ_PIN {name} (stock apply)", int(n), int(k), overrides_for(name))


def _installed(proj: torch.nn.Module) -> bool:
    return getattr(proj.__dict__.get("forward"), "__func__", None) is _pinned_forward


def install(layers: Iterable[torch.nn.Module], model_config: ModelConfig) -> int:
    """Engage the table for the GEMM of each layer's qkv_proj and o_proj that ``proj_decline_reason`` admits. Returns
    how many projections' methods consume their frozen pinned tactics, including any an earlier call installed; an
    admitted projection whose method takes none logs "stock apply not pinned" and is not counted; 0 under
    torch.compile (the engagement is a Python context around the call). Logs each distinct decline once."""
    if model_config.extra_attrs.get("torch_compile_enabled", False):
        _log_once("not installed", "torch.compile is on")
        return 0
    from .merge_mxfp8 import set_stock_pin, stock_pinned

    count = 0
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        for name in PROJECTIONS:
            proj = getattr(attn, name, None)
            if proj is None:
                continue
            if not _installed(proj):
                reason = proj_decline_reason(proj)
                if reason is not None:
                    _log_once("not installed", f"{name}: {reason}")
                    continue
                proj._dep_proj_pin = name
                proj.forward = types.MethodType(_pinned_forward, proj)
                why = set_stock_pin(proj, freeze(name, proj))
                if why is not None:
                    # admitted but inert: no method of its consumes a pinned tactic
                    _log_once("stock apply not pinned", f"{name}: {why}")
            if stock_pinned(proj):
                count += 1
    return count
