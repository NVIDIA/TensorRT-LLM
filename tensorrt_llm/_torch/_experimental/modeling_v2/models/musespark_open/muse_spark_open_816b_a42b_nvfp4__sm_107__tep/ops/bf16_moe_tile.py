# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``bf16_moe_tile``: a fixed TRTLLM-Gen tactic for the BF16-expert MoE on large context steps.

The checkpoint keeps the experts of layers 0 and 61 in BF16; they run flashinfer's
``trtllm_bf16_routed_moe``, whose tactic (token tile ``tile_n``, kernel config) comes from
flashinfer's ``AutoTuner.choose_one``. TRT-LLM never runs flashinfer's tuner for this op, so
every call takes the untuned default: 64-token tiles. On ctx steps of 4096+ tokens the
128-token tiles stream each expert's weights half as often (whole op -3.9 / -14.7 / -12.3 %
at 4096 / 6144 / 8192 tokens, slower below 4096; finalized output bitwise at every token count).

``install`` wraps ``AutoTuner.choose_one`` for the op ``flashinfer::trtllm_bf16_moe`` only:
a call of at least ``min_tokens`` rows whose valid tactics include ``(tile_n, config)`` runs
that tactic; any other call is exactly the tuner's answer. Deterministic: the same tactic on
every rank for a given row count (no timing at run time). Bitwise: tile shape and config
change no value (checked over 512..8192 tokens).
"""

from __future__ import annotations

from typing import Tuple

from tensorrt_llm.logger import logger

OP_NAME = "flashinfer::trtllm_bf16_moe"
#: Measured on sm_107: the 128-token tile wins from 4096 tokens up;
#: config 2 is within 0.3 % of the best 128-token config at 4096 / 6144 / 8192.
MIN_TOKENS = 4096
TACTIC: Tuple[int, int] = (128, 2)

_STATE = {"installed": False, "pinned": 0, "kept": 0}


def install(min_tokens: int = MIN_TOKENS, tactic: Tuple[int, int] = TACTIC) -> bool:
    """Wrap flashinfer's ``AutoTuner.choose_one`` once; returns False if flashinfer lacks it."""
    if _STATE["installed"]:
        return True
    try:
        from flashinfer.autotuner import AutoTuner
        from flashinfer.fused_moe.core import MoeRunnerInputs
    except ImportError as exc:
        logger.warning(
            f"[musespark_open] bf16_moe_tile: flashinfer AutoTuner not importable ({exc}); not installed"
        )
        return False
    original = AutoTuner.choose_one
    pin = [int(tactic[0]), int(tactic[1])]

    def choose_one(self, custom_op, runners, *args, **kwargs):
        runner, best = original(self, custom_op, runners, *args, **kwargs)
        if custom_op != OP_NAME:
            return runner, best
        inputs = args[1] if len(args) > 1 else kwargs.get("inputs")
        try:
            rows = int(MoeRunnerInputs.from_list(inputs).hidden_states.shape[0])
        except Exception:  # noqa: BLE001 - an input list this wrapper does not know keeps the tuner's answer
            return runner, best
        if rows >= min_tokens:
            valid = {tuple(int(v) for v in t) for t in runner.get_valid_tactics(inputs, None)}
            if tuple(pin) in valid:
                _STATE["pinned"] += 1
                return runner, list(pin)
        _STATE["kept"] += 1
        return runner, best

    AutoTuner.choose_one = choose_one
    _STATE["installed"] = True
    logger.info(
        f"[musespark_open] bf16_moe_tile: {OP_NAME} calls of >= {min_tokens} rows run tactic {tuple(pin)}"
    )
    return True


__all__ = ["MIN_TOKENS", "TACTIC", "install"]
