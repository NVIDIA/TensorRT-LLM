# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed FlashInfer CuTe DSL tactics for the decode-graph MXFP8 GEMMs of the sm_103 DEP target.

The decode-graph MXFP8 GEMMs otherwise pick a backend per token bucket with the AutoTuner, which profiles with the
weight L2-resident. A decode step streams every weight from HBM, so that ranking is wrong at decode sizes: at 128 rows
it picks FlashInfer's CUTLASS kernel for about half the projections, and the CuTe DSL heuristic tile (128 x 128)
launches too few CTAs above 32 rows.

``TACTICS`` holds, per (N, K, M bucket), the fastest CuTe DSL tactic measured with every call streaming its weight from
HBM. Every entry is split_k 1 (each output keeps its full-K accumulation in one CTA), so the output is bitwise the
native MXFP8 GEMM's; ``HEUR`` marks a bucket where FlashInfer's CuTe DSL heuristic config was as fast (never the CUTLASS
backend). The shapes are the main model's: qkv (9856, 6144), o (6144, 8192), shared gate_up (6144, 6144), shared down
(6144, 3072), and the dense layers' gate_up (24576, 6144) and down (6144, 12288).

A shape the table does not hold, at 33 to 256 rows, runs the low-M swap-AB tactic (``lowm_tactic``): the weight rows
on a 2-CTA 256-row MMA tile and the tokens on 64-row tiles, 128-row ones once 64-row tiles would exceed one wave of
CTAs. Its time follows the CTA count, and it too keeps the whole K reduction in one CTA.
"""

from __future__ import annotations

import functools
from typing import Dict, Optional, Tuple, Union

import torch

from tensorrt_llm.logger import logger

from .limits import DECODE_MAX_ROWS

HEUR = "heur"
_SM_VERSIONS = (100, 103)

Tactic = Tuple[Tuple[int, int], Tuple[int, int], bool, bool, int]
# (N, K, M bucket = next power of two >= M, at least 8) -> tactic or HEUR.
TACTICS: Dict[Tuple[int, int, int], Union[Tactic, str]] = {
    (6144, 3072, 8): HEUR,
    (6144, 3072, 16): HEUR,
    (6144, 3072, 32): HEUR,
    (6144, 3072, 64): ((256, 64), (2, 1), True, False, 1),
    (6144, 3072, 128): ((128, 64), (1, 1), True, False, 1),
    (6144, 3072, 256): ((256, 64), (2, 1), True, False, 1),
    (6144, 6144, 8): HEUR,
    (6144, 6144, 16): HEUR,
    (6144, 6144, 32): HEUR,
    (6144, 6144, 64): ((128, 64), (1, 4), False, True, 1),
    (6144, 6144, 128): ((128, 64), (1, 4), False, True, 1),
    (6144, 6144, 256): ((256, 64), (2, 1), True, False, 1),
    (6144, 8192, 8): HEUR,
    (6144, 8192, 16): HEUR,
    (6144, 8192, 32): HEUR,
    (6144, 8192, 64): ((128, 64), (1, 4), False, True, 1),
    (6144, 8192, 128): ((128, 64), (1, 4), False, True, 1),
    (6144, 8192, 256): ((256, 64), (2, 1), True, False, 1),
    (6144, 12288, 8): HEUR,
    (6144, 12288, 16): HEUR,
    (6144, 12288, 32): HEUR,
    (6144, 12288, 64): ((256, 64), (2, 2), True, True, 1),
    (6144, 12288, 128): ((256, 64), (2, 2), True, True, 1),
    (6144, 12288, 256): ((256, 64), (2, 1), True, False, 1),
    (9856, 6144, 8): HEUR,
    (9856, 6144, 16): HEUR,
    (9856, 6144, 32): HEUR,
    (9856, 6144, 64): ((256, 64), (2, 1), True, False, 1),
    (9856, 6144, 128): ((256, 128), (2, 1), True, False, 1),
    (9856, 6144, 256): ((256, 192), (2, 1), True, False, 1),
    (24576, 6144, 8): HEUR,
    (24576, 6144, 16): HEUR,
    (24576, 6144, 32): HEUR,
    (24576, 6144, 64): ((256, 64), (4, 1), True, False, 1),
    (24576, 6144, 128): ((128, 192), (1, 1), False, False, 1),
    (24576, 6144, 256): ((256, 192), (2, 2), False, False, 1),
}

# The low-M swap-AB tactic serves these rows of a shape the table does not hold.
LOWM_MIN_ROWS = 33
LOWM_MAX_ROWS = DECODE_MAX_ROWS

_STATE: dict = {}
_LOWM_TACTICS: dict = {}


def bucket(m: int) -> int:
    """The table's row bucket of an ``m``-row GEMM: the next power of two, at least 8."""
    return max(8, 1 << (m - 1).bit_length())


def entry_for(m: int, n: int, k: int) -> Optional[Union[Tactic, str]]:
    """The table entry of an [m, k] x [n, k]^T GEMM, or None."""
    if not 0 < m <= DECODE_MAX_ROWS:
        return None
    return TACTICS.get((n, k, bucket(m)))


def lowm_candidate(m: int, n: int, num_sms: int) -> Optional[Tactic]:
    """The swap-AB tactic of an [m, n] output whose token tiles fit one wave of ``num_sms`` CTAs, else None."""
    if not LOWM_MIN_ROWS <= m <= LOWM_MAX_ROWS:
        return None
    weight_tiles = -(-n // 128)
    for tile_m in (64, 128):
        if weight_tiles * -(-m // tile_m) <= num_sms:
            return ((256, tile_m), (2, 1), True, False, 1)
    return None


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _supported_device(device: torch.device) -> bool:
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor in _SM_VERSIONS


def _runner_state(out_dtype: torch.dtype, device: torch.device):
    key = (out_dtype, device)
    state = _STATE.get(key)
    if state is None:
        from flashinfer.gemm import gemm_base as _gb

        major, minor = _gb.get_compute_capability(device)
        state = _STATE[key] = (
            _gb._cute_dsl_gemm_mxfp8_runner(major, minor, True, out_dtype),
            _gb._get_cache_buf("mm_mxfp8_workspace", _gb.DEFAULT_WORKSPACE_SIZE, device),
        )
        logger.info(
            f"[M3.1 sm103 DEP] decode MXFP8 GEMMs take the fixed CuTe DSL tactics ({len(TACTICS)} table entries; "
            f"swap-AB low-M tactic at {LOWM_MIN_ROWS}..{LOWM_MAX_ROWS} rows off the table)"
        )
    return state


def _lowm_tactic(act, act_scale, weight, weight_scale, out_dtype) -> Optional[Tactic]:
    m, k = act.shape
    n = weight.shape[0]
    device_index = act.device.index
    key = (m, n, k, out_dtype, device_index)
    if key not in _LOWM_TACTICS:
        tactic = lowm_candidate(m, n, _num_sms(device_index))
        if tactic is not None:
            runner, workspace = _runner_state(out_dtype, act.device)
            probe = torch.empty((m, n), dtype=out_dtype, device="meta")
            valid = runner.get_valid_tactics(
                [act, weight.t(), act_scale, weight_scale, out_dtype, probe, workspace], None
            )
            if tactic not in valid:
                tactic = None
        _LOWM_TACTICS[key] = tactic
    return _LOWM_TACTICS[key]


def run(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """``act @ weight^T`` on FlashInfer's CuTe DSL MXFP8 GEMM at the table's tactic, or at the low-M tactic for a
    shape the table does not hold; None when neither covers the call (the caller's own path runs)."""
    m, k = act.shape
    n = weight.shape[0]
    if out_dtype not in (torch.bfloat16, torch.float16) or not _supported_device(act.device):
        return None
    entry = entry_for(m, n, k)
    if entry == HEUR:
        from tensorrt_llm._torch.custom_ops.torch_custom_ops import FlashInferMXFP8GemmRunner

        return FlashInferMXFP8GemmRunner(out_dtype).forward(
            [act, act_scale, weight, weight_scale], tactic=FlashInferMXFP8GemmRunner.CUTE_DSL
        )
    if entry is None:
        entry = _lowm_tactic(act, act_scale, weight, weight_scale, out_dtype)
        if entry is None:
            return None
    runner, workspace = _runner_state(out_dtype, act.device)
    out = torch.empty((m, n), dtype=out_dtype, device=act.device)
    runner(
        inputs=[act, weight.t(), act_scale, weight_scale, out_dtype, out, workspace],
        tactic=entry,
    )
    return out
