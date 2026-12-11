# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LOGITS_BF16: the target's verify logits stay BF16 (vLLM's logits dtype) instead of the logits processor's FP32
widening, through the logits keep predicate of the target's logits processor
(``modules/logits_processor.install_logits_keep``). The drafter, which shares that processor, gets its own plain
processor first, so its logits keep the FP32 widening (its BF16 path is DEP_LOGITS_BF16_DRAFT, ``dhead_mx8``).

The widening is exact, so it adds no precision: it writes an FP32 [rows, vocab] copy (8.8 us for 96 rows of 200,064
logits, the widening launch) that the sampler's softmax then reads at twice the BF16 bytes. With this on, the
spec sampler's softmax (SOFTMAX_MC: the MC kernel at 1..128 rows, Path B at 129..448) reads the BF16 rows and widens
each value on load before the same FP32 arithmetic, so the target probabilities, and with them the accepted tokens,
are bitwise the FP32 path's (microbenchmark-checked); FlashInfer's softmax, for the shapes SOFTMAX_MC does not
take, widens BF16 logits itself; the greedy argmax and the padding-row fill read either dtype; the fused
probability op gets the FP32 widening (``speculative/interface``). Kept only when SOFTMAX_MC's operations take BF16
(``softmax_mc.bf16_ok``) and
the speculative config has no occurrence penalties (``enable_penalty``: the penalty pass rewrites a copy of the verify
logits in their own dtype, which would round in BF16); else the widening runs.
"""

from __future__ import annotations

import torch

from tensorrt_llm.logger import logger

from . import softmax_mc as _softmax

TAG = "[M3.1 DEP] LOGITS_BF16"
_LOGGED: set = set()
_PENALTY_DECLINED: list = [False]


def keep(logits: torch.Tensor) -> bool:
    """The logits keep override: True for BF16 rows SOFTMAX_MC's operations read (unit inner stride, row stride
    divisible by 4, 16-byte aligned) on a build whose operations take BF16."""
    ok = (
        isinstance(logits, torch.Tensor)
        and logits.is_cuda
        and logits.dtype == torch.bfloat16
        and logits.dim() == 2
        and logits.stride(1) == 1
        and logits.stride(0) % 4 == 0
        and logits.data_ptr() % 16 == 0
        and _softmax.bf16_ok(logits.device)
    )
    key = (
        ok,
        int(logits.shape[0]) if isinstance(logits, torch.Tensor) and logits.dim() == 2 else -1,
    )
    if key not in _LOGGED:
        _LOGGED.add(key)
        what = "taken: BF16 verify logits" if ok else "not taken: the FP32 widening runs for"
        logger.info(f"{TAG} {what} {tuple(logits.shape)} {logits.dtype} stride {logits.stride()}")
    return ok


def prebuild(device=None) -> bool:
    """Run SOFTMAX_MC's BF16 probe outside capture (so a captured step never probes)."""
    return _softmax.mc_op() is not None and _softmax.bf16_ok(device)


def engagement() -> str:
    if _softmax.mc_op() is None:
        return "not taken: SOFTMAX_MC is not built; FP32 verify logits"
    if not _probe_passed():
        return "not taken: this build's SOFTMAX_MC operations do not take BF16; FP32 verify logits"
    if _PENALTY_DECLINED[0]:
        return "not taken: occurrence penalties on or no speculative config; FP32 verify logits"
    return "engaged: BF16 verify logits to SOFTMAX_MC (bitwise the FP32 widening)"


def _probe_passed() -> bool:
    """SOFTMAX_MC's BF16 probe result, without running it."""
    return bool(_softmax._STATE.get("bf16", False))


def install(model) -> bool:
    """Install ``keep`` on ``model``'s logits processor (SOFTMAX_MC's BF16 probe passed), giving a
    drafter that shares that processor a plain one. Outside capture, once the weights are real."""
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor, install_logits_keep

    if not prebuild():
        return False
    spec_config = getattr(getattr(model, "spec_worker", None), "spec_config", None)
    if spec_config is None or getattr(spec_config, "enable_penalty", False):
        _PENALTY_DECLINED[0] = True
        logger.info(
            f"{TAG} not installed: occurrence penalties on or no speculative config; FP32 verify logits"
        )
        return False
    processor = getattr(model, "logits_processor", None)
    if processor is None:
        return False
    draft = getattr(model, "draft_model", None)
    if draft is not None and getattr(draft, "logits_processor", None) is processor:
        draft.logits_processor = LogitsProcessor()
    install_logits_keep(processor, keep)
    return True
