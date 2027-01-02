# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): SM103 152-SM specialization of
# ../../mistral_large_4_nvfp4__sm_107__tp/ops/moe/ml4_moe_kernel.py (ARCHS=SM_103, uniform
# locality, and DeepGEMM FP8 scale packing); sm_103 and sm_107 targets are tuned independently.
"""Mistral Large 4 persistent CuTe DSL MoE engine for 1..8 decode tokens on GB300 (SM103, 152 SMs).

Covers TP4 (``I=1536``), TP8 (``I=768``), and TP16 (``I=384``) with:
* ML4 BF16 router GEMV + softmax top-4 renormalized routing (exact match to ``renorm_moe_routing_op``),
* Standard SwiGLU (``silu(gate) * up``) for both routed NVFP4 experts and FP8 shared expert,
* Lossless ``FP8_PB_WO`` (128x128 power-of-2 block scales) and DeepGEMM MN-major packed UE8M0
  ``int32`` scales -> 1x32 UE8M0 R128c4 uint8 conversion for pre-tiled shared-expert execution,
* Uniform single-domain HBM3e execution (``locality_mode="none"``) sized dynamically to
  ``min(192, sms_all - nsh)`` routed CTAs plus ``nsh`` shared CTAs from the per-M tuning tables,
* Optional direct multicast all-reduce push (``ar_push_desc``, ``ar_push_desc_from_lamport``,
  ``world_size`` in ``{4, 8, 16}``).
"""

from __future__ import annotations

import importlib.util
import os
import struct
import sys
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

__all__ = [
    "AR_PUSH_LAMPORT_3SLOT",
    "AR_PUSH_M3_MC",
    "AR_PUSH_MCAST_HOP",
    "HIDDEN",
    "MIN_CTAS",
    "NUM_EXPERTS",
    "SHARED_CTAS",
    "SUPPORTED_INTER",
    "SUPPORTED_WORLD_SIZES",
    "TOP_K",
    "Ml4MoeEngine",
    "Ml4MoeHandle",
    "Ml4MoeLayer",
    "Ml4MoeState",
    "ar_push_desc",
    "ar_push_desc_from_lamport",
    "build",
    "default_shared_ctas",
    "expand_fp8_128x128_scale_to_ue8m0_r128c4",
    "fine_ranges",
    "is_exact_power_of_two_ue8m0",
    "is_supported",
    "make_phase_plan",
    "make_phase_plan_host",
    "ml4_moe_engine",
    "ml4_moe_reference",
    "ml4_moe_route_reference",
    "ml4_shared_expert_reference",
    "ml4_swiglu_quant_reference",
    "packed_ue8m0_to_r128c4",
    "pretile_shared",
    "r128c4_to_packed_ue8m0",
    "unswizzle_sf",
]

HIDDEN = 6144
NUM_EXPERTS = 128
TOP_K = 4
SHARED_CTAS = 24
_DEFAULT_SHARED_CTAS_BY_INTER: dict[int, int] = {
    384: 24,
    768: 24,
    1536: 24,
}
MIN_CTAS = 64
SUPPORTED_INTER = (384, 768, 1536)
SUPPORTED_WORLD_SIZES = (4, 8, 16)
_S1 = 6
_LAG = 2


def _is_valid_shared_ctas(shared_inter: int, n_cta: int) -> bool:
    if (
        shared_inter not in SUPPORTED_INTER
        or n_cta <= 0
        or (HIDDEN // 128) % n_cta != 0
        or shared_inter % n_cta != 0
    ):
        return False
    p = shared_inter // n_cta
    gu_passes = 1 if 2 * p <= 128 else (p + 63) // 64
    if p % gu_passes != 0:
        return False
    pass_rows = p // gu_passes
    if pass_rows > 64:
        return False
    if gu_passes == 1 and 128 % (2 * pass_rows) != 0:
        return False
    split = 128 // (2 * pass_rows) if gu_passes == 1 else 1
    sh_nb = 8 * split
    sh_dn_jt = (HIDDEN // 128) // n_cta
    sh_gt = (HIDDEN // 32) // 4 // split
    sh_dkt = shared_inter // 128
    return sh_nb * gu_passes + sh_dn_jt * 8 + 32 + 4 * sh_gt + 4 * sh_dkt <= 512


def _resolve_cta_layout(
    sms_all: int,
    shared_inter: int,
    num_tokens: int,
    *,
    shared: bool,
    num_ctas: Optional[int] = None,
    shared_ctas: Optional[int] = None,
    nsh_override: Optional[int] = None,
) -> tuple[int, int]:
    max_routed = HIDDEN // 32  # 192
    if shared:
        if nsh_override is not None:
            nsh = int(nsh_override)
        elif shared_ctas is not None:
            nsh = int(shared_ctas)
        else:
            nsh = default_shared_ctas(shared_inter, num_tokens, num_sms=sms_all)
    else:
        nsh = 0
    default_ctas = min(max_routed, sms_all - nsh)
    resolved_ctas = default_ctas if num_ctas is None else num_ctas
    if not (MIN_CTAS <= resolved_ctas <= max_routed):
        raise ValueError(f"ml4_moe: num_ctas={resolved_ctas} must be in [{MIN_CTAS}, {max_routed}]")
    if resolved_ctas + nsh > sms_all:
        raise ValueError(f"ml4_moe: {resolved_ctas} routed + {nsh} shared exceeds {sms_all} SMs")
    return resolved_ctas, nsh


def default_shared_ctas(inter: int, num_tokens: int = 1, *, num_sms: Optional[int] = None) -> int:
    """Return the default shared-expert CTA count for ``inter``, ``num_tokens``, and ``num_sms``."""
    tbl = _TUNING_TABLES.get(inter)
    if tbl is not None and 1 <= num_tokens <= len(tbl["nsh"]):
        nsh = int(tbl["nsh"][num_tokens - 1])
    else:
        nsh = _DEFAULT_SHARED_CTAS_BY_INTER.get(inter, SHARED_CTAS)
    if num_sms is None or num_sms - nsh >= MIN_CTAS:
        return nsh
    max_nsh = num_sms - MIN_CTAS
    for cand in range(min(nsh, max_nsh), 0, -1):
        if _is_valid_shared_ctas(inter, cand):
            return cand
    return nsh


# All-reduce push descriptor wire modes (arp[6]).
AR_PUSH_M3_MC = 0  # 2-slot parity multicast exchange
AR_PUSH_LAMPORT_3SLOT = 1  # 3-slot LamportWorkspace
AR_PUSH_MCAST_HOP = 2  # 3-slot McastGPUBuffer ([3][t][rank][H])

LocalityModeStr = Literal["none"]

# Per-token-count GB300 (SM103, 152 SMs: routed = 152 - nsh, shared = nsh) tuning tables for
# TP4 (I=1536), TP8 (I=768), and TP16 (I=384).
_TP4_NSH_BY_M = (24, 24, 24, 24, 24, 24, 24, 12)
_TP4_B2IMG_BY_M = (0, 0, 1, 0, 1, 0, 0, 1)
_TP4_AR_PRE_BY_M = (1, 1, 1, 1, 1, 1, 1, 1)
_TP4_STAGES_BY_M = (0, 0, 0, 0, 0, 0, 0, 0)
_TP4_HB_REPL_BY_M = (1, 1, 1, 1, 1, 1, 1, 1)
_TP4_HEAVY_FC2_ONLY_BY_M = (1, 0, 0, 0, 0, 0, 0, 0)
_TP4_EARLY0_BY_M = (1, 0, 0, 0, 1, 1, 1, 0)
_TP4_LATE_TRIGGER_BY_M = (1, 1, 1, 1, 0, 0, 0, 0)
_TP4_LG_REPL_BY_M = (16, 16, 16, 16, 32, 32, 32, 16)
_TP4_B2_POLL_NS_BY_M = (0, 0, 0, 0, 0, 0, 0, 0)
_TP4_CUM_BALANCE_BY_M = (0, 0, 0, 0, 0, 0, 0, 0)

# Mixing nsh=24 and nsh=12 across M caches a second shared-expert pretiled image
# (FP8 weights + scales) per MoE layer: 14,598,144 B at TP8 and 7,299,072 B at TP16.
_TP8_NSH_BY_M = (24, 24, 24, 24, 24, 24, 24, 12)
_TP8_B2IMG_BY_M = (0, 0, 1, 1, 0, 0, 0, 1)
_TP8_AR_PRE_BY_M = (1, 1, 1, 1, 1, 1, 1, 1)
_TP8_STAGES_BY_M = (0, 0, 0, 0, 0, 0, 0, 6)
_TP8_HB_REPL_BY_M = (32, 1, 1, 1, 1, 1, 1, 1)
_TP8_HEAVY_FC2_ONLY_BY_M = (1, 0, 0, 0, 0, 0, 0, 0)
_TP8_EARLY0_BY_M = (0, 1, 1, 1, 1, 1, 1, 1)
_TP8_LATE_TRIGGER_BY_M = (0, 1, 1, 1, 0, 1, 0, 0)
_TP8_LG_REPL_BY_M = (32, 16, 16, 16, 32, 32, 32, 32)
_TP8_B2_POLL_NS_BY_M = (0, 0, 0, 0, 0, 50, 0, 0)
_TP8_CUM_BALANCE_BY_M = (0, 0, 0, 0, 0, 0, 0, 1)

_TP16_NSH_BY_M = (24, 24, 24, 24, 12, 24, 12, 12)
_TP16_B2IMG_BY_M = (0, 0, 0, 0, 0, 0, 0, 0)
_TP16_AR_PRE_BY_M = (1, 1, 1, 1, 1, 1, 1, 0)
_TP16_STAGES_BY_M = (5, 0, 6, 0, 5, 5, 5, 6)
_TP16_HB_REPL_BY_M = (32, 32, 8, 8, 8, 1, 1, 1)
_TP16_HEAVY_FC2_ONLY_BY_M = (0, 0, 0, 0, 0, 0, 0, 0)
_TP16_EARLY0_BY_M = (1, 1, 1, 1, 1, 1, 1, 0)
_TP16_LATE_TRIGGER_BY_M = (0, 1, 1, 1, 1, 1, 0, 1)
_TP16_LG_REPL_BY_M = (32, 32, 16, 32, 32, 32, 32, 16)
_TP16_B2_POLL_NS_BY_M = (0, 25, 0, 0, 0, 0, 0, 0)
_TP16_CUM_BALANCE_BY_M = (1, 1, 0, 0, 1, 0, 1, 1)

_TUNING_TABLES: dict[int, dict[str, tuple[int, ...]]] = {
    1536: {
        "nsh": _TP4_NSH_BY_M,
        "b2img": _TP4_B2IMG_BY_M,
        "ar_pre": _TP4_AR_PRE_BY_M,
        "stages": _TP4_STAGES_BY_M,
        "hb_repl": _TP4_HB_REPL_BY_M,
        "heavy_fc2_only": _TP4_HEAVY_FC2_ONLY_BY_M,
        "early0": _TP4_EARLY0_BY_M,
        "late_trigger": _TP4_LATE_TRIGGER_BY_M,
        "lg_repl": _TP4_LG_REPL_BY_M,
        "b2_poll_ns": _TP4_B2_POLL_NS_BY_M,
        "cum_balance": _TP4_CUM_BALANCE_BY_M,
    },
    768: {
        "nsh": _TP8_NSH_BY_M,
        "b2img": _TP8_B2IMG_BY_M,
        "ar_pre": _TP8_AR_PRE_BY_M,
        "stages": _TP8_STAGES_BY_M,
        "hb_repl": _TP8_HB_REPL_BY_M,
        "heavy_fc2_only": _TP8_HEAVY_FC2_ONLY_BY_M,
        "early0": _TP8_EARLY0_BY_M,
        "late_trigger": _TP8_LATE_TRIGGER_BY_M,
        "lg_repl": _TP8_LG_REPL_BY_M,
        "b2_poll_ns": _TP8_B2_POLL_NS_BY_M,
        "cum_balance": _TP8_CUM_BALANCE_BY_M,
    },
    384: {
        "nsh": _TP16_NSH_BY_M,
        "b2img": _TP16_B2IMG_BY_M,
        "ar_pre": _TP16_AR_PRE_BY_M,
        "stages": _TP16_STAGES_BY_M,
        "hb_repl": _TP16_HB_REPL_BY_M,
        "heavy_fc2_only": _TP16_HEAVY_FC2_ONLY_BY_M,
        "early0": _TP16_EARLY0_BY_M,
        "late_trigger": _TP16_LATE_TRIGGER_BY_M,
        "lg_repl": _TP16_LG_REPL_BY_M,
        "b2_poll_ns": _TP16_B2_POLL_NS_BY_M,
        "cum_balance": _TP16_CUM_BALANCE_BY_M,
    },
}

_DSL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "kernels", "moe", "_ml4_moe_dsl.py")
)


# =============================================================================
# Pure-Python CPU-testable planning and scale helpers.
# =============================================================================


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def is_exact_power_of_two_ue8m0(scales) -> bool:
    """Return True iff every element of ``scales`` is an exact positive normal power of two."""
    if isinstance(scales, torch.Tensor):
        if scales.is_meta:
            return True
        if scales.dtype != torch.float32:
            scales = scales.float()
        bits = scales.contiguous().view(torch.int32)
        exp = (bits >> 23) & 0xFF
        exact = ((bits & 0x807FFFFF) == 0) & (exp > 0) & (exp < 255)
        return bool(exact.all().item())

    def _walk(obj) -> bool:
        if isinstance(obj, (list, tuple)):
            return all(_walk(x) for x in obj)
        bits = _f32_to_u32(float(obj))
        exp = (bits >> 23) & 0xFF
        return ((bits & 0x807FFFFF) == 0) and (0 < exp < 255)

    return _walk(scales)


def expand_fp8_128x128_scale_to_ue8m0_r128c4(
    scale_f32,
    n: int,
    k: int,
    *,
    strict: bool = False,
):
    """Losslessly convert ML4 ``FP8_PB_WO`` 128x128 fp32 block scales ``[N/128, K/128]`` (or
    ``[N/128, 1, K/128, 1]``) into 128x4-swizzled (R128c4) ``1x32`` UE8M0 uint8 scales."""
    if n % 128 != 0 or k % 128 != 0:
        raise ValueError(f"FP8_PB_WO expansion requires N, K divisible by 128, got ({n}, {k})")
    if not isinstance(scale_f32, torch.Tensor):
        if not is_exact_power_of_two_ue8m0(scale_f32):
            if strict:
                raise ValueError(
                    "non-power-of-two FP8 block scale cannot be losslessly converted to UE8M0"
                )
            return None, False
        n_blk, k_blk = n // 128, k // 128
        grid = scale_f32
        if len(grid) == n_blk and isinstance(grid[0], (list, tuple)) and len(grid[0]) == 1:
            grid = [[cell[0] for cell in row[0]] for row in grid]
        if len(grid) != n_blk or any(len(row) != k_blk for row in grid):
            raise ValueError(f"expected scale grid [{n_blk}, {k_blk}]")
        out = bytearray(n * (k // 32))
        for nb in range(n_blk):
            for kb in range(k_blk):
                exp = (_f32_to_u32(float(grid[nb][kb])) >> 23) & 0xFF
                atom_off = (nb * k_blk + kb) * 512
                out[atom_off : atom_off + 512] = bytes([exp]) * 512
        return bytes(out), True

    s = scale_f32
    if s.dim() == 4 and s.shape[1] == 1 and s.shape[3] == 1:
        s = s.reshape(s.shape[0], s.shape[2])
    if tuple(s.shape) != (n // 128, k // 128):
        raise ValueError(
            f"expected FP8 128x128 scale shape ({n // 128}, {k // 128}), got {tuple(s.shape)}"
        )
    if not is_exact_power_of_two_ue8m0(s):
        if strict:
            raise ValueError(
                "FP8 block scale contains non-power-of-two entries; cannot expand losslessly to UE8M0"
            )
        return None, False
    exps = ((s.contiguous().float().view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    r128c4 = exps.unsqueeze(-1).expand(n // 128, k // 128, 512).contiguous().reshape(-1)
    return r128c4, True


def packed_ue8m0_to_r128c4(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Losslessly convert MN-major packed UE8M0 ``int32`` scales ``[N, ceil(K/512)]`` into
    128x4-swizzled (R128c4) ``1x32`` UE8M0 ``uint8`` scales ``[N * K // 32]``."""
    if packed.dtype != torch.int32 or packed.dim() != 2:
        raise ValueError(
            f"packed_ue8m0_to_r128c4: expected 2D int32 scales, got {packed.dtype} {tuple(packed.shape)}"
        )
    rows = packed.shape[0]
    if rows % 128 != 0 or k % 128 != 0:
        raise ValueError(f"packed_ue8m0_to_r128c4: N={rows} and K={k} must be divisible by 128")
    k_blocks = k // 128
    expected_words = (k_blocks + 3) // 4
    if packed.shape[1] != expected_words:
        raise ValueError(
            f"packed_ue8m0_to_r128c4: expected {expected_words} int32 words for K={k}, "
            f"got {packed.shape[1]}"
        )
    exponents = packed.reshape(-1).view(torch.uint8).reshape(rows, -1)[:, :k_blocks]
    k32 = exponents.repeat_interleave(4, dim=1)
    if k32.is_cuda:
        return torch.ops.trtllm.block_scale_interleave(k32).reshape(-1)
    cols = k32.shape[1]
    return (
        k32.reshape(rows // 128, 4, 32, cols // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(-1)
    )


def r128c4_to_packed_ue8m0(r128c4: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Invert :func:`packed_ue8m0_to_r128c4` into an MN-major ``[N, ceil(K/512)]`` ``int32`` view."""
    if n % 128 != 0 or k % 128 != 0:
        raise ValueError(f"r128c4_to_packed_ue8m0: N={n} and K={k} must be divisible by 128")
    k_blocks = k // 128
    exp_k128 = (
        r128c4.view(torch.uint8)
        .reshape(n // 128, k_blocks, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)[..., 0]
        .reshape(n, k_blocks)
    )
    words = (k_blocks + 3) // 4
    pad = words * 4 - k_blocks
    if pad:
        exp_k128 = torch.nn.functional.pad(exp_k128, (0, pad))
    return (
        exp_k128.reshape(n, words, 4)
        .permute(1, 0, 2)
        .contiguous()
        .view(torch.int32)
        .reshape(words, n)
        .t()
    )


def fine_ranges(weights: Sequence[float], total: int, *, stages: int = _S1) -> list[int]:
    """Contiguous FC1 item ranges over CTAs where every unit (``stages`` items) has at most one
    CTA boundary strictly inside it."""
    n = len(weights)
    items = [0] * n
    s = 0
    acc = 0.0
    for c in range(n):
        acc += weights[c]
        e = total if c == n - 1 else min(total, max(s, int(acc + 0.5)))
        if s % stages and e < total:
            e = max(e, min(total, (s // stages + 1) * stages))
        items[c] = e - s
        s = e
    if s != total:
        raise RuntimeError(f"fine_ranges sum mismatch: {s} != {total}")
    return items


def _plan_fc1_group(
    fc2: list[int],
    total: int,
    *,
    stages: int,
    item_bytes: int,
    fine: bool,
    no_fc1: list[bool],
) -> list[int]:
    num_ctas = len(fc2)
    items = [0] * num_ctas
    active_ctas = sum(1 for skip in no_fc1 if not skip)
    if total == 0:
        return items
    if total >= stages * active_ctas and active_ctas > 0:

        def counts_for(limit: int) -> list[int]:
            return [
                0 if no_fc1[c] else max(stages, (limit - f) // item_bytes)
                for c, f in enumerate(fc2)
            ]

        lo = 0
        hi = max(f for c, f in enumerate(fc2) if not no_fc1[c]) + total * item_bytes
        while lo < hi:
            mid = (lo + hi) // 2
            if sum(counts_for(mid)) >= total:
                hi = mid
            else:
                lo = mid + 1
        items = counts_for(lo)
        extra = sum(items) - total
        while extra > 0:
            c = min(
                (c for c in range(num_ctas) if items[c] > stages),
                key=lambda c: (-(fc2[c] + items[c] * item_bytes), c),
            )
            items[c] -= 1
            extra -= 1
    elif fine:
        lo_f, hi_f = 0.0, float(max(fc2) + total * item_bytes)
        for _ in range(100):
            mid = 0.5 * (lo_f + hi_f)
            if sum(max(0.0, (mid - f) / item_bytes) for f in fc2) >= total:
                hi_f = mid
            else:
                lo_f = mid
        wts = [max(0.0, (hi_f - f) / item_bytes) for f in fc2]
        sw = sum(wts)
        items = fine_ranges([w * total / sw for w in wts], total, stages=stages)
    else:
        chosen = sorted(sorted(range(num_ctas), key=lambda c: (fc2[c], c))[: total // stages])
        for c in chosen:
            items[c] = stages
    return items


def make_phase_plan_host(
    num_ctas: int,
    m_max: int,
    *,
    i_tp: int = 1536,
    lag: int = _LAG,
    tail_w: float = 1.0,
    early0: bool = True,
    fine: bool = True,
    heavy_fc2_only: bool = False,
    cum_balance: bool = True,
) -> tuple[list[list[list[int]]], int]:
    """Pure-Python host phase planner for SM103 ML4 MoE (uniform ``locality_mode='none'``)."""
    if i_tp not in SUPPORTED_INTER:
        raise ValueError(f"unsupported i_tp={i_tp}; expected one of {SUPPORTED_INTER}")
    gcap = TOP_K * m_max
    nb2 = HIDDEN // 32
    u1_full = 2 * i_tp // 32
    unit_bytes = 32 * (HIDDEN // 2 + HIDDEN // 16)
    row2_bytes = i_tp // 2 + i_tp // 16
    item_bytes = unit_bytes // _S1
    blk_bytes = 32 * row2_bytes
    plan = [[[0] * (m_max + 1) for _ in range(num_ctas)] for _ in range(gcap + 1)]
    big_w = 1 << 40

    nbs = [nb2 // num_ctas + (1 if c < nb2 % num_ctas else 0) for c in range(num_ctas)]
    b0s = [sum(nbs[:c]) for c in range(num_ctas)]
    min_nb = min(nbs)
    no_fc1 = [heavy_fc2_only and nbs[c] > min_nb for c in range(num_ctas)]
    for g in range(TOP_K, gcap + 1):
        ng = (g + 3) // 4
        for c in range(num_ctas):
            plan[g][c][m_max] = b0s[c] | (nbs[c] << 16)
        cum_fc1 = [0] * num_ctas
        tot_fc2 = [nbs[c] * g * blk_bytes for c in range(num_ctas)]
        for p in range(ng):
            n_p = min(4, g - 4 * p)
            total = n_p * u1_full * _S1
            keep_early0 = early0 and p == 0 and m_max >= 2
            fc2 = [0] * num_ctas
            for c in range(num_ctas):
                if p >= lag:
                    fc2[c] += nbs[c] * min(4, g - 4 * (p - lag)) * blk_bytes
                if p == ng - 1 and not keep_early0:
                    for q in range(max(0, ng - lag), ng):
                        fc2[c] += int(tail_w * nbs[c] * min(4, g - 4 * q) * blk_bytes)
                if no_fc1[c]:
                    fc2[c] += big_w
            items = _plan_fc1_group(
                fc2, total, stages=_S1, item_bytes=item_bytes, fine=fine, no_fc1=no_fc1
            )
            ranges = []
            i0 = 0
            for cnt in items:
                ranges.append((i0, i0 + cnt, cnt))
                i0 += cnt
            if not cum_balance or keep_early0:
                for c, (a, b, cnt) in enumerate(ranges):
                    if cnt:
                        plan[g][c][p] = a | (b << 16)
                        cum_fc1[c] += cnt * item_bytes
            else:
                ranges.sort(key=lambda r: -r[2])
                ctas_by_load = sorted(
                    range(num_ctas), key=lambda c: (no_fc1[c], cum_fc1[c] + tot_fc2[c], c)
                )
                for (a, b, cnt), c in zip(ranges, ctas_by_load):
                    if cnt:
                        plan[g][c][p] = a | (b << 16)
                        cum_fc1[c] += cnt * item_bytes
            if i0 != total:
                raise RuntimeError(f"phase plan mismatch: {i0} != {total}")
    return plan, max(nbs)


def make_phase_plan(
    num_ctas: int,
    m_max: int,
    *,
    i_tp: int = 1536,
    lag: int = _LAG,
    tail_w: float = 1.0,
    early0: bool = True,
    fine: bool = True,
    heavy_fc2_only: bool = False,
    cum_balance: bool = True,
) -> tuple[torch.Tensor, int]:
    """Torch-tensor wrapper over :func:`make_phase_plan_host`."""
    plan_list, nb_cap = make_phase_plan_host(
        num_ctas,
        m_max,
        i_tp=i_tp,
        lag=lag,
        tail_w=tail_w,
        early0=early0,
        fine=fine,
        heavy_fc2_only=heavy_fc2_only,
        cum_balance=cum_balance,
    )
    return torch.tensor(plan_list, dtype=torch.int32), nb_cap


# =============================================================================
# All-reduce push descriptor helpers (world_size in {4, 8, 16}).
# =============================================================================


def ar_push_desc(
    mc_ptr: int,
    flags_or_state_ptr: int,
    rank: int,
    world: int,
    max_tokens: int,
    device,
    *,
    mode: int = AR_PUSH_M3_MC,
    bytes_per_buffer: int = 0,
) -> torch.Tensor:
    """Build the ``int64 [8]`` ``arp`` descriptor enabling direct multicast AR push."""
    if world not in SUPPORTED_WORLD_SIZES:
        raise ValueError(f"ar_push_desc: world={world} not in {SUPPORTED_WORLD_SIZES}")
    if not (0 <= rank < world):
        raise ValueError(f"ar_push_desc: rank={rank} out of range [0, {world})")
    if mode not in (AR_PUSH_M3_MC, AR_PUSH_LAMPORT_3SLOT, AR_PUSH_MCAST_HOP):
        raise ValueError(f"ar_push_desc: unsupported mode={mode}")
    if mc_ptr == 0 or flags_or_state_ptr == 0:
        raise ValueError("ar_push_desc: multicast and flags/state pointers must be non-zero")
    if mode == AR_PUSH_MCAST_HOP and (bytes_per_buffer <= 0 or bytes_per_buffer % 16 != 0):
        raise ValueError(
            f"ar_push_desc(AR_PUSH_MCAST_HOP): bytes_per_buffer={bytes_per_buffer} must be "
            "positive multiple of 16"
        )
    return torch.tensor(
        [
            1,
            int(mc_ptr),
            int(flags_or_state_ptr),
            int(rank),
            int(world),
            int(max_tokens),
            int(mode),
            int(bytes_per_buffer),
        ],
        dtype=torch.int64,
        device=device,
    )


def ar_push_desc_from_lamport(workspace, max_tokens: int | None = None) -> Optional[torch.Tensor]:
    """Build a ``mode=1`` push descriptor from ML4's ``LamportWorkspace``, or None if multicast
    is unavailable or ``world`` is unsupported."""
    mc = int(getattr(workspace, "multicast_base", 0) or 0)
    world = int(getattr(workspace, "world", 0))
    if mc == 0 or world not in SUPPORTED_WORLD_SIZES:
        return None
    cap = workspace.max_rows if max_tokens is None else max_tokens
    return ar_push_desc(
        mc,
        workspace.state.data_ptr(),
        workspace.rank,
        world,
        cap,
        workspace.state.device,
        mode=AR_PUSH_LAMPORT_3SLOT,
    )


# =============================================================================
# Shared expert pre-tiling and runtime support.
# =============================================================================


def is_supported(device=None) -> tuple[bool, str]:
    if not torch.cuda.is_available():
        return False, "no CUDA"
    major, _ = torch.cuda.get_device_capability(device)
    if major != 10:
        return False, "requires SM100-family GPU (tcgen05 block-scaled MMA)"
    try:
        import cutlass  # noqa: F401
        from cutlass.experimental import primitives  # noqa: F401
    except ImportError:
        return False, "CuTe DSL (nvidia-cutlass-dsl) is not installed"
    return True, ""


def _view(t: torch.Tensor, align: int):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(t.detach(), assumed_align=align)


def _load_dsl_module(config: dict[str, int]):
    """Load an isolated instance of ``_ml4_moe_dsl.py`` specialized with ``config``."""
    key = tuple(sorted(config.items()))
    name = f"{__name__}__dsl_" + "_".join(f"{k}{v}" for k, v in key)
    spec = importlib.util.spec_from_file_location(name, _DSL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    mod.ML4_CONFIG = dict(config)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def pretile_shared(
    gu8: torch.Tensor,
    gusf8: torch.Tensor,
    dn8: torch.Tensor,
    dnsf8: torch.Tensor,
    n_cta: int = SHARED_CTAS,
    *,
    shared_inter: int,
) -> torch.Tensor:
    """Pre-tile ML4 shared-expert FP8 weights and R128c4 UE8M0 scales into the exact 16 KB +
    512 B SMEM stage images streamed by the ``n_cta`` shared CTAs."""
    if shared_inter not in SUPPORTED_INTER:
        raise ValueError(f"pretile_shared: unsupported shared_inter={shared_inter}")
    h_, i_ = HIDDEN, shared_inter
    if n_cta <= 0 or (h_ // 128) % n_cta != 0 or i_ % n_cta != 0:
        raise ValueError(
            f"pretile_shared: n_cta={n_cta} must divide H//128={h_ // 128} and shared_inter={i_}"
        )
    dev = gu8.device
    dn_jt = (h_ // 128) // n_cta
    p = i_ // n_cta
    gu_passes = 1 if 2 * p <= 128 else (p + 63) // 64
    if p % gu_passes != 0:
        raise ValueError(f"pretile_shared: p={p} must be divisible by gu_passes={gu_passes}")
    pass_rows = p // gu_passes
    if gu_passes == 1 and 128 % (2 * pass_rows) != 0:
        raise ValueError(
            f"pretile_shared: 2 * pass_rows={2 * pass_rows} must divide 128 for n_cta={n_cta}"
        )
    split = 128 // (2 * pass_rows) if gu_passes == 1 else 1
    gt = h_ // 128 // split
    dkt = i_ // 128
    gu = gu8.view(torch.uint8).reshape(2 * i_, h_)
    dn = dn8.view(torch.uint8).reshape(h_, i_)
    gusf = gusf8.view(torch.uint8).reshape(-1)
    dnsf = dnsf8.view(torch.uint8).reshape(-1)
    gkb, dkb = h_ // 32, i_ // 32

    def sf_bytes(sf, n, b, kbn):
        return sf[
            ((n >> 7) * (kbn // 4) + (b >> 2)) * 512 + (n & 31) * 16 + ((n >> 5) & 3) * 4 + (b & 3)
        ]

    r = torch.arange(128, device=dev)
    q = r >> 5
    ri = r & 31
    chunk = torch.arange(8, device=dev)
    swz = chunk[None, :] ^ (r[:, None] & 7)
    kb = torch.arange(4, device=dev)
    k128 = torch.arange(128, device=dev)
    atom_idx = (ri[:, None] * 16 + q[:, None] * 4 + kb[None, :]).reshape(-1)
    out = torch.empty(
        n_cta, gu_passes * gt + dn_jt * dkt, 16384 + 512, dtype=torch.uint8, device=dev
    )
    for s in range(n_cta):
        if gu_passes == 1:
            octant = r // p
            nrow = (octant & 1) * i_ + p * s + r % p
            sl = octant >> 1
            for g in range(gt):
                kt = sl * gt + g
                tile = gu[nrow[:, None], kt[:, None] * 128 + k128[None, :]]
                img = tile.view(128, 8, 16)[r[:, None], swz]
                out[s, g, :16384] = img.reshape(-1)
                codes = sf_bytes(gusf, nrow[:, None], kt[:, None] * 4 + kb[None, :], gkb)
                atom = torch.empty(512, dtype=torch.uint8, device=dev)
                atom[atom_idx] = codes.reshape(-1)
                out[s, g, 16384:] = atom
        else:
            half = r // 64
            local = r % 64
            valid = local < pass_rows
            for gp in range(gu_passes):
                nrow = half * i_ + p * s + gp * pass_rows + local.clamp(max=pass_rows - 1)
                for g in range(gt):
                    tile = gu[nrow[:, None], g * 128 + k128[None, :]]
                    tile = torch.where(valid[:, None], tile, 0)
                    img = tile.view(128, 8, 16)[r[:, None], swz]
                    out[s, gp * gt + g, :16384] = img.reshape(-1)
                    codes = sf_bytes(gusf, nrow[:, None], g * 4 + kb[None, :], gkb)
                    codes = torch.where(valid[:, None], codes, 127)
                    atom = torch.empty(512, dtype=torch.uint8, device=dev)
                    atom[atom_idx] = codes.reshape(-1)
                    out[s, gp * gt + g, 16384:] = atom
        for gd in range(dn_jt * dkt):
            jt, kt = gd // dkt, gd % dkt
            row0 = (128 * dn_jt) * s + 128 * jt
            tile = dn[row0 : row0 + 128, kt * 128 : (kt + 1) * 128]
            img = tile.reshape(128, 8, 16)[r[:, None], swz]
            out[s, gu_passes * gt + gd, :16384] = img.reshape(-1)
            atom_off = ((row0 >> 7) * (dkb // 4) + kt) * 512
            out[s, gu_passes * gt + gd, 16384:] = dnsf[atom_off : atom_off + 512]
    return out.view(-1)


# =============================================================================
# Frozen Ml4MoeLayer / Ml4MoeHandle, load-time Ml4MoeState, and Ml4MoeEngine
# =============================================================================


@dataclass(frozen=True)
class Ml4MoeLayer:
    """Frozen per-layer weight + workspace handle passed explicitly to :data:`ml4_moe_engine`."""

    state: "Ml4MoeState"
    fc1_w: torch.Tensor
    fc1_s: torch.Tensor
    fc2_w: torch.Tensor
    fc2_s: torch.Tensor
    router_weight: torch.Tensor
    gscale: torch.Tensor
    escal: torch.Tensor
    a1_d0: torch.Tensor
    a1_d1: torch.Tensor
    a2_d0: torch.Tensor
    a2_d1: torch.Tensor
    s1w_d0: torch.Tensor
    s1w_d1: torch.Tensor
    s2w_d0: torch.Tensor
    s2w_d1: torch.Tensor
    shared_mxfp8: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    sh_pretiled: torch.Tensor


Ml4MoeHandle = Ml4MoeLayer


class Ml4MoeState:
    """Load-time workspace and compiled CuTe DSL kernel owner for SM103 ML4 MoE (1..8 tokens).

    Sizes routed CTAs dynamically to ``min(192, sms_all - nsh)`` with ``nsh`` from the per-M tuning
    tables and ``locality_mode="none"``.
    """

    def __init__(
        self,
        device,
        num_tokens: int,
        *,
        inter: int = 1536,
        shared_inter: Optional[int] = None,
        num_ctas: Optional[int] = None,
        shared_ctas: Optional[int] = None,
        shared: bool = True,
        locality_mode: Literal["none", "auto"] = "none",
        early_ar_release: bool = False,
        use_pdl: Optional[bool] = None,
        pretiled: Optional[dict[tuple, torch.Tensor]] = None,
        tune_overrides: Optional[dict[str, int]] = None,
    ) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Ml4MoeState allocates and compiles: build before CUDA-graph capture"
            )
        if inter not in SUPPORTED_INTER:
            raise ValueError(f"ml4_moe: inter={inter} not in {SUPPORTED_INTER}")
        if not (1 <= num_tokens <= 8):
            raise ValueError(f"ml4_moe: takes 1..8 tokens per call, got {num_tokens}")
        if locality_mode not in ("none", "auto"):
            raise ValueError(
                f"ml4_moe (sm_103): unsupported locality_mode={locality_mode!r}; "
                "GB300 uses uniform single-domain HBM3e ('none')"
            )

        self.device = torch.device(device)
        ok, why = is_supported(self.device)
        if not ok:
            raise RuntimeError(f"ml4_moe: {why}")
        self.inter = inter
        self.shared_inter = inter if shared_inter is None else shared_inter
        self.shared = bool(shared)
        self.m = num_tokens

        ovr = dict(tune_overrides) if tune_overrides else {}
        sms_all = torch.cuda.get_device_properties(self.device).multi_processor_count
        resolved_ctas, nsh = _resolve_cta_layout(
            sms_all,
            self.shared_inter,
            num_tokens,
            shared=self.shared,
            num_ctas=num_ctas,
            shared_ctas=shared_ctas,
            nsh_override=ovr.pop("nsh", None),
        )
        self.nsh = nsh
        self.num_ctas = resolved_ctas
        self.locality_mode: LocalityModeStr = "none"
        grid_ctas = self.num_ctas + nsh
        self.lmap = torch.zeros(1, dtype=torch.int32, device=self.device)

        tbl = _TUNING_TABLES[inter]
        m_idx = num_tokens - 1
        heavy_fc2 = bool(ovr.pop("heavy_fc2_only", tbl["heavy_fc2_only"][m_idx]))
        early0 = bool(ovr.pop("early0", tbl["early0"][m_idx]))
        cum_balance = bool(ovr.pop("cum_balance", tbl["cum_balance"][m_idx]))

        plan, nb_cap = make_phase_plan(
            self.num_ctas,
            num_tokens,
            i_tp=inter,
            lag=_LAG,
            tail_w=0.0 if num_tokens == 1 else 1.0,
            early0=early0,
            fine=True,
            heavy_fc2_only=heavy_fc2,
            cum_balance=cum_balance,
        )

        pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
        self.config: dict[str, int] = {
            "m_max": num_tokens,
            "num_ctas": self.num_ctas,
            "nb2_cap": nb_cap,
            "fused_router": 1,
            "timing": 0,
            "use_pdl": int(pdl),
            "i_tp": inter,
            "locality_mode": 0,
            "grid_ctas": grid_ctas,
            "early_ar": int(bool(early_ar_release)),
            "sh_pretile": 1,
            "shared": int(self.shared),
            "nsh": self.nsh,
            "sh_i": self.shared_inter,
            "b2img": int(tbl["b2img"][m_idx]),
            "ar_pre": int(tbl["ar_pre"][m_idx]),
            "late_trigger": int(tbl["late_trigger"][m_idx]),
            "lg_repl": int(tbl["lg_repl"][m_idx]),
        }
        if tbl["hb_repl"][m_idx] > 1:
            self.config["hb_repl"] = int(tbl["hb_repl"][m_idx])
        if tbl["stages"][m_idx] > 0:
            self.config["stages"] = int(tbl["stages"][m_idx])
        if tbl["b2_poll_ns"][m_idx] > 0:
            self.config["b2_poll_ns"] = int(tbl["b2_poll_ns"][m_idx])
        if not early0:
            self.config["early0"] = 0
        for k, v in ovr.items():
            if k in ("stages", "b2_poll_ns") and int(v) <= 0:
                self.config.pop(k, None)
            else:
                self.config[k] = int(v)

        self.mod = mod = _load_dsl_module(self.config)
        kw = dict(device=self.device)
        self.plan = plan.to(self.device)
        self.partials = torch.full(
            (mod.G_CAP * mod.U1 * num_tokens * 32,), -1, dtype=torch.int32, **kw
        )
        hb_words = (
            mod.HB_REPL * mod.HB_STRIDE if mod.HB_REPL > 1 else mod.G_CAP * num_tokens * mod.U1 * 4
        )
        self.hbuf32 = torch.zeros(hb_words, dtype=torch.int32, **kw)
        self.epochs = torch.zeros(self.num_ctas + mod.NSH, dtype=torch.int32, **kw)
        self.route_dbg = torch.zeros(num_tokens, 8, dtype=torch.int32, **kw)
        self.tdbg = torch.zeros(self.num_ctas + mod.NSH, 64, dtype=torch.int64, **kw)
        self.lgbuf = torch.zeros(mod.LG_REPL * mod.LG_STRIDE, dtype=torch.int64, **kw)
        self._dummy = torch.zeros(4, dtype=torch.int32, **kw)
        self._ar_off = torch.zeros(8, dtype=torch.int64, **kw)
        self.img32 = torch.zeros(max(1, mod.NG_CAP * mod.IMG_BYTES // 4), dtype=torch.int32, **kw)
        self.cnt = torch.zeros(mod.NG_CAP * 8 + 8, dtype=torch.int32, **kw)
        self.hx = torch.zeros(max(1, num_tokens * self.shared_inter), dtype=torch.int32, **kw)
        self.dnx = torch.zeros(max(1, num_tokens * HIDDEN), dtype=torch.int32, **kw)
        self.loc_state = torch.zeros(4, dtype=torch.int32, **kw)
        self._pretiled: dict[tuple, torch.Tensor] = {} if pretiled is None else pretiled
        self._fn = None

    def _pretiled_shared(
        self,
        gu_w: torch.Tensor,
        gu_sf: torch.Tensor,
        dn_w: torch.Tensor,
        dn_sf: torch.Tensor,
    ) -> torch.Tensor:
        key = (
            self.shared_inter,
            self.nsh,
            gu_w.data_ptr(),
            gu_sf.data_ptr(),
            dn_w.data_ptr(),
            dn_sf.data_ptr(),
        )
        pt = self._pretiled.get(key)
        if pt is None:
            pt = self._pretiled[key] = pretile_shared(
                gu_w, gu_sf, dn_w, dn_sf, n_cta=self.nsh, shared_inter=self.shared_inter
            )
        return pt

    def layer(
        self,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        out1_gate: torch.Tensor,
        out1: torch.Tensor,
        out2: torch.Tensor,
        router_weight: torch.Tensor,
        gscale: torch.Tensor,
        shared_weights: Optional[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None,
    ) -> Ml4MoeLayer:
        """Build a frozen :class:`Ml4MoeLayer` handle bound to this workspace."""
        inter = self.inter
        e = NUM_EXPERTS
        expected = {
            "fc1_w": (fc1_w, (e, 2 * inter, HIDDEN // 2)),
            "fc1_s": (fc1_s, (e, 2 * inter, HIDDEN // 16)),
            "fc2_w": (fc2_w, (e, HIDDEN, inter // 2)),
            "fc2_s": (fc2_s, (e, HIDDEN, inter // 16)),
        }
        for name, (t, shape) in expected.items():
            if t.element_size() != 1 or tuple(t.shape) != shape or not t.is_contiguous():
                raise ValueError(
                    f"ml4_moe: {name} is {t.dtype} {tuple(t.shape)}, expected contiguous 1-byte {shape}"
                )
        if (
            router_weight.dtype != torch.bfloat16
            or tuple(router_weight.shape) != (e, HIDDEN)
            or not router_weight.is_contiguous()
        ):
            raise ValueError(
                f"ml4_moe: router_weight must be contiguous bf16 [{e}, {HIDDEN}], "
                f"got {router_weight.dtype} {tuple(router_weight.shape)}"
            )
        if gscale.dtype != torch.float32 or gscale.numel() != 1:
            raise ValueError("ml4_moe: gscale must be fp32 [1]")

        fc1_w_u8 = fc1_w.view(torch.uint8)
        fc1_s_u8 = fc1_s.view(torch.uint8)
        fc2_w_u8 = fc2_w.view(torch.uint8)
        fc2_s_u8 = fc2_s.view(torch.uint8)
        zero = torch.zeros_like(out1_gate, dtype=torch.float32)
        escal = (
            torch.stack([out1_gate.float(), out1.float(), out2.float(), zero], dim=0)
            .reshape(4, e)
            .contiguous()
        )

        a1_d0 = a1_d1 = fc1_w_u8
        a2_d0 = a2_d1 = fc2_w_u8
        s1w_d0 = s1w_d1 = fc1_s_u8.reshape(-1).view(torch.int32)
        s2w_d0 = s2w_d1 = fc2_s_u8.reshape(-1).view(torch.int32)

        shared_mxfp8 = None
        sh_pretiled = self._dummy.view(torch.uint8)
        if self.shared:
            if shared_weights is None:
                raise ValueError("ml4_moe (shared=True): shared_weights are required")
            gu_w, gu_sf, dn_w, dn_sf = shared_weights
            sh_i = self.shared_inter
            if (
                gu_w.dtype != torch.float8_e4m3fn
                or tuple(gu_w.shape) != (2 * sh_i, HIDDEN)
                or not gu_w.is_contiguous()
            ):
                raise ValueError(
                    f"ml4_moe (shared): gate_up weight must be contiguous e4m3 ({2 * sh_i}, {HIDDEN})"
                )
            if (
                dn_w.dtype != torch.float8_e4m3fn
                or tuple(dn_w.shape) != (HIDDEN, sh_i)
                or not dn_w.is_contiguous()
            ):
                raise ValueError(
                    f"ml4_moe (shared): down weight must be contiguous e4m3 ({HIDDEN}, {sh_i})"
                )
            if gu_sf.numel() != 2 * sh_i * HIDDEN // 32 or dn_sf.numel() != HIDDEN * sh_i // 32:
                raise ValueError("ml4_moe (shared): UE8M0 scales must be R128c4 [N * K // 32]")
            shared_mxfp8 = (gu_w, gu_sf, dn_w, dn_sf)
            sh_pretiled = self._pretiled_shared(gu_w, gu_sf, dn_w, dn_sf)

        return Ml4MoeLayer(
            state=self,
            fc1_w=fc1_w_u8,
            fc1_s=fc1_s_u8,
            fc2_w=fc2_w_u8,
            fc2_s=fc2_s_u8,
            router_weight=router_weight,
            gscale=gscale.contiguous(),
            escal=escal,
            a1_d0=a1_d0,
            a1_d1=a1_d1,
            a2_d0=a2_d0,
            a2_d1=a2_d1,
            s1w_d0=s1w_d0,
            s1w_d1=s1w_d1,
            s2w_d0=s2w_d0,
            s2w_d1=s2w_d1,
            shared_mxfp8=shared_mxfp8,
            sh_pretiled=sh_pretiled,
        )

    def precompile(self, layer: Ml4MoeLayer) -> None:
        """Compile the CuTe DSL kernel ahead of CUDA-graph capture without launching it."""
        if self._fn is not None:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("ml4_moe compiles on its first call: warm up before graph capture")
        import cutlass.cute as cute

        dummy_hidden = torch.empty(self.m, HIDDEN, dtype=torch.bfloat16, device=self.device)
        dummy_out = torch.empty(self.m, HIDDEN, dtype=torch.bfloat16, device=self.device)
        args = self._build_args(layer, dummy_hidden, dummy_out, arp=None)
        self._ensure_compiled(args, cute)

    def _build_args(
        self,
        layer: Ml4MoeLayer,
        hidden: torch.Tensor,
        out: torch.Tensor,
        arp: Optional[torch.Tensor],
    ) -> tuple:
        return (
            layer.a1_d0,
            layer.a1_d1,
            layer.a2_d0,
            layer.a2_d1,
            self._dummy.view(torch.float32),
            self._dummy,
            self._dummy,
            layer.escal,
            self.plan.view(-1),
            self.partials,
            self.hbuf32,
            self.epochs,
            out.view(-1),
            self.route_dbg.view(-1),
            self.tdbg.view(-1),
            hidden.view(-1).view(torch.int32),
            layer.router_weight.view(-1).view(torch.int32),
            layer.gscale.view(-1),
            self.lgbuf,
            layer.sh_pretiled,
            self.hx,
            self.dnx,
            self._ar_off if arp is None else arp,
            layer.s1w_d0,
            layer.s1w_d1,
            layer.s2w_d0,
            layer.s2w_d1,
            self.img32,
            self.cnt,
            self.lmap,
            self.loc_state,
        )

    def _ensure_compiled(self, args: tuple, cute) -> None:
        aligns = (
            16,
            16,
            16,
            16,
            16,
            16,
            16,
            16,
            16,
            16,
            16,
            4,
            16,
            16,
            16,
            16,
            16,
            4,
            16,
            16,
            16,
            16,
            16,
            16,
            16,
            16,
            16,
            16,
            16,
            4,
            16,
        )
        sig = [_view(t, a) for t, a in zip(args, aligns)]
        self._fn = cute.compile(
            self.mod.ml4_moe,
            *sig,
            cute.runtime.make_fake_stream(),
            options="--enable-tvm-ffi",
        )

    def run(
        self,
        layer: Ml4MoeLayer,
        hidden: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        arp: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        m = self.m
        if (
            hidden.dtype != torch.bfloat16
            or tuple(hidden.shape) != (m, HIDDEN)
            or not hidden.is_contiguous()
            or hidden.data_ptr() % 16 != 0
        ):
            raise ValueError(
                f"ml4_moe: expects 16-byte-aligned contiguous bf16 hidden [{m}, {HIDDEN}]"
            )
        if out is None:
            out = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=self.device)
        elif (
            out.dtype != torch.bfloat16
            or tuple(out.shape) != (m, HIDDEN)
            or not out.is_contiguous()
            or out.data_ptr() % 16 != 0
        ):
            raise ValueError(f"ml4_moe: out must be contiguous bf16 [{m}, {HIDDEN}]")
        if arp is not None and (
            arp.dtype != torch.int64 or arp.numel() != 8 or not arp.is_contiguous()
        ):
            raise ValueError("ml4_moe: arp must be contiguous int64 [8]")

        args = self._build_args(layer, hidden, out, arp)
        if self._fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "ml4_moe compiles on its first call: warm up before graph capture"
                )
            import cutlass.cute as cute

            self._ensure_compiled(args, cute)
        self._fn(*args, torch.cuda.current_stream(self.device).cuda_stream)
        return out


def build(
    device,
    num_tokens: int,
    fc1_w: torch.Tensor,
    fc1_s: torch.Tensor,
    fc2_w: torch.Tensor,
    fc2_s: torch.Tensor,
    out1_gate: torch.Tensor,
    out1: torch.Tensor,
    out2: torch.Tensor,
    router_weight: torch.Tensor,
    gscale: torch.Tensor,
    shared_weights: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    *,
    inter: int = 1536,
    shared_inter: Optional[int] = None,
    num_ctas: Optional[int] = None,
    shared_ctas: Optional[int] = None,
    shared: bool = True,
    locality_mode: Literal["none", "auto"] = "none",
    early_ar_release: bool = False,
    use_pdl: Optional[bool] = None,
) -> Ml4MoeHandle:
    """Load-time constructor returning a compiled frozen :class:`Ml4MoeHandle`."""
    state = Ml4MoeState(
        device,
        num_tokens,
        inter=inter,
        shared_inter=shared_inter,
        num_ctas=num_ctas,
        shared_ctas=shared_ctas,
        shared=shared,
        locality_mode=locality_mode,
        early_ar_release=early_ar_release,
        use_pdl=use_pdl,
    )
    handle = state.layer(
        fc1_w,
        fc1_s,
        fc2_w,
        fc2_s,
        out1_gate,
        out1,
        out2,
        router_weight,
        gscale,
        shared_weights=shared_weights,
    )
    state.precompile(handle)
    return handle


# =============================================================================
# Exact PyTorch reference implementations (CPU & GPU runnable).
# =============================================================================

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_RCP6 = 0.16666667163372039795


def unswizzle_sf(sf: torch.Tensor, rows: int, blocks: int) -> torch.Tensor:
    """Invert 128x4 scale swizzle into logical ``[rows, blocks]`` uint8."""
    flat = sf.reshape(-1).view(torch.uint8)
    r = torch.arange(rows, device=flat.device).view(-1, 1)
    b = torch.arange(blocks, device=flat.device).view(1, -1)
    padded_blocks = (blocks + 3) // 4 * 4
    idx = (
        (r // 128) * (128 * padded_blocks)
        + (b // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (b % 4)
    )
    return flat[idx]


def _e2m1_decode(packed: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=packed.device)
    lo = lut[(packed & 0xF).long()]
    hi = lut[(packed >> 4).long()]
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def _e2m1_round(x: torch.Tensor) -> torch.Tensor:
    a = x.abs()
    q = torch.full_like(a, 6.0)
    for hi, val, inc in (
        (5.0, 4.0, True),
        (3.5, 3.0, False),
        (2.5, 2.0, True),
        (1.75, 1.5, False),
        (1.25, 1.0, True),
        (0.75, 0.5, False),
        (0.25, 0.0, True),
    ):
        q = torch.where(a <= hi if inc else a < hi, torch.full_like(a, val), q)
    return torch.where(x < 0, -q, q)


def _e4m3_round(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


def _k128_quant_dequant(x: torch.Tensor) -> torch.Tensor:
    """Exact ML4 1x128 FP8 quantization round-trip."""
    m, k = x.shape
    blocks = x.float().reshape(m, k // 128, 128)
    amax = blocks.abs().amax(dim=-1).clamp(min=1.0e-10)
    mant, exp = torch.frexp(amax.double() / 448.0)
    e = torch.where(mant == 0.5, exp - 1, exp).clamp(max=127)
    scale = torch.ldexp(torch.ones_like(e, dtype=torch.float64), e).float().unsqueeze(-1)
    return (_e4m3_round(blocks / scale) * scale).reshape(m, k)


def _r128c4_dequant(w: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    codes = unswizzle_sf(sf, n, k // 32).float()
    return w.view(torch.float8_e4m3fn).float() * torch.exp2(codes - 127.0).repeat_interleave(
        32, dim=1
    )


def ml4_moe_route_reference(
    hidden: torch.Tensor, router_weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """ML4 softmax top-4 renormalized routing matching ``renorm_moe_routing_op``."""
    logits = (hidden.double() @ router_weight.double().t()).float()
    ids = torch.sort(logits, dim=-1, descending=True, stable=True).indices[:, :TOP_K]
    selected = logits.gather(1, ids).float()
    e = torch.exp(selected - selected.max(dim=-1, keepdim=True).values)
    weights = (e / e.sum(dim=-1, keepdim=True)).to(torch.bfloat16).float()
    return ids, weights


def ml4_swiglu_quant_reference(
    up_raw: torch.Tensor,
    gate_raw: torch.Tensor,
    out1_gate: torch.Tensor,
    out1: torch.Tensor,
) -> torch.Tensor:
    """ML4 standard SwiGLU + NVFP4 requantization matching ``_swiglu_quant_ml4``."""
    g = gate_raw.float() * out1_gate.float()
    hc = (up_raw.float() * out1.float()) * (g * torch.sigmoid(g))
    blocks = hc.reshape(-1, 16)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    sff = _e4m3_round(amax * _RCP6)
    osc = torch.where(sff != 0, 1.0 / sff, torch.zeros_like(sff))
    return (_e2m1_round(blocks * osc) * sff).reshape(-1)


def ml4_shared_expert_reference(
    hidden: torch.Tensor,
    shared_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """ML4 shared expert reference: K128 FP8 gate_up -> standard SwiGLU -> K128 FP8 down."""
    gu_w, gu_sf, dn_w, dn_sf = shared_weights
    sh_i = dn_w.shape[1]
    gu = (
        (_k128_quant_dequant(hidden).double() @ _r128c4_dequant(gu_w, gu_sf).double().t())
        .float()
        .to(torch.bfloat16)
        .float()
    )
    gate, up = gu[:, :sh_i], gu[:, sh_i:]
    act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).float()
    return (
        (_k128_quant_dequant(act).double() @ _r128c4_dequant(dn_w, dn_sf).double().t())
        .float()
        .to(torch.bfloat16)
        .float()
    )


def _block32_perm_ref(rows: int, device) -> torch.Tensor:
    j = torch.arange(32)
    one = torch.empty(32, dtype=torch.long)
    one[(j % 4) * 8 + j // 4] = j
    blocks = torch.arange(rows // 32).repeat_interleave(32) * 32
    return (one.repeat(rows // 32) + blocks).to(device)


def _fc1_perm_ref(rows: int, device) -> torch.Tensor:
    interleave = torch.empty(rows, dtype=torch.long)
    interleave[0::2] = torch.arange(rows // 2)
    interleave[1::2] = torch.arange(rows // 2, rows)
    return interleave.to(device)[_block32_perm_ref(rows, device)]


def _nvfp4_expert_ref(w: torch.Tensor, sf: torch.Tensor, perm_inv: torch.Tensor) -> torch.Tensor:
    rows, half = w.shape
    codes = unswizzle_sf(sf, rows, 2 * half // 16).view(torch.float8_e4m3fn).float()
    vals = _e2m1_decode(w) * codes.repeat_interleave(16, dim=1)
    return vals[perm_inv]


def _nvfp4_act_ref(x: torch.Tensor, gscale: torch.Tensor) -> torch.Tensor:
    rows, k = x.shape
    sc = gscale.reshape(()).float()
    blocks = x.float().reshape(rows, k // 16, 16)
    vmax = blocks.abs().amax(dim=-1, keepdim=True)
    sff = _e4m3_round(sc * (vmax * _RCP6))
    osc = torch.where(vmax != 0, sc / sff, torch.zeros_like(vmax))
    return (_e2m1_round(blocks * osc) * sff).reshape(rows, k)


def ml4_moe_reference(
    hidden: torch.Tensor, layer: Ml4MoeLayer, shared: Optional[bool] = None
) -> torch.Tensor:
    """Plain-PyTorch reference matching :class:`Ml4MoeEngine` (BF16 ``[M, 6144]``)."""
    use_shared = layer.state.shared if shared is None else shared
    inter = layer.state.inter
    x = hidden.float()
    m = x.shape[0]
    ids, weights = ml4_moe_route_reference(x, layer.router_weight)
    xr = _nvfp4_act_ref(x, layer.gscale)
    inv31 = torch.argsort(_fc1_perm_ref(2 * inter, x.device))
    inv2 = torch.argsort(_block32_perm_ref(HIDDEN, x.device))
    y = torch.zeros(m, TOP_K, HIDDEN, dtype=torch.float32, device=x.device)
    for e in torch.unique(ids).tolist():
        w31 = _nvfp4_expert_ref(layer.fc1_w[e], layer.fc1_s[e], inv31)
        w2 = _nvfp4_expert_ref(layer.fc2_w[e], layer.fc2_s[e], inv2)
        esc = layer.escal[:, e]
        for t, k in (ids == e).nonzero().tolist():
            acc1 = (xr[t : t + 1].double() @ w31.double().t()).float()[0]
            h = ml4_swiglu_quant_reference(acc1[:inter], acc1[inter:], esc[0], esc[1])
            y[t, k] = (
                ((h.unsqueeze(0).double() @ w2.double().t()).float()[0] * esc[2])
                .to(torch.bfloat16)
                .float()
            )
    acc = torch.zeros(m, HIDDEN, dtype=torch.float64, device=x.device)
    for k in range(TOP_K):
        acc = (acc + weights[:, k : k + 1].double() * y[:, k].double()).float().double()
    routed = acc.float()
    if not use_shared:
        return routed.to(torch.bfloat16)
    assert layer.shared_mxfp8 is not None
    sh = ml4_shared_expert_reference(x, layer.shared_mxfp8)
    return (sh + routed.to(torch.bfloat16).float()).to(torch.bfloat16)


class Ml4MoeEngine(OpWrapper):
    """Mistral Large 4 fused persistent CuTe DSL MoE op wrapper (GB300 SM103 TP4/TP8/TP16)."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="ML4 SM103 TP4 (I=1536), M=1, locality=none",
            spec=dict(tokens=1, inter=1536),
        ),
        Cell(
            why="ML4 SM103 TP4 (I=1536), M=2, locality=none",
            spec=dict(tokens=2, inter=1536),
        ),
        Cell(
            why="ML4 SM103 TP4 (I=1536), M=4, locality=none (DSpark B1)",
            spec=dict(tokens=4, inter=1536),
        ),
        Cell(
            why="ML4 SM103 TP4 (I=1536), M=6, locality=none",
            spec=dict(tokens=6, inter=1536),
        ),
        Cell(
            why="ML4 SM103 TP4 (I=1536), M=8, locality=none (DSpark B2)",
            spec=dict(tokens=8, inter=1536),
        ),
        Cell(
            why="ML4 SM103 TP8 (I=768), M=1, locality=none",
            spec=dict(tokens=1, inter=768),
        ),
        Cell(
            why="ML4 SM103 TP8 (I=768), M=4, locality=none (DSpark B1)",
            spec=dict(tokens=4, inter=768),
        ),
        Cell(
            why="ML4 SM103 TP8 (I=768), M=8, locality=none (DSpark B2)",
            spec=dict(tokens=8, inter=768),
        ),
        Cell(
            why="ML4 SM103 TP16 (I=384), M=1, locality=none",
            spec=dict(tokens=1, inter=384),
        ),
        Cell(
            why="ML4 SM103 TP16 (I=384), M=4, locality=none (DSpark B1)",
            spec=dict(tokens=4, inter=384),
        ),
        Cell(
            why="ML4 SM103 TP16 (I=384), M=8, locality=none (DSpark B2)",
            spec=dict(tokens=8, inter=384),
        ),
    )

    def __call__(
        self,
        hidden: torch.Tensor,
        layer: Ml4MoeLayer,
        out: Optional[torch.Tensor] = None,
        arp: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return layer.state.run(layer, hidden, out=out, arp=arp)

    def reference(
        self,
        hidden: torch.Tensor,
        layer: Ml4MoeLayer,
        out: Optional[torch.Tensor] = None,
        arp: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del out, arp
        return ml4_moe_reference(hidden, layer, shared=layer.state.shared)

    def is_valid(
        self,
        hidden: torch.Tensor,
        layer: Ml4MoeLayer,
        out: Optional[torch.Tensor] = None,
        arp: Optional[torch.Tensor] = None,
    ) -> None:
        m = layer.state.m
        assert (
            hidden.dtype == torch.bfloat16
            and tuple(hidden.shape) == (m, HIDDEN)
            and hidden.is_contiguous()
            and hidden.data_ptr() % 16 == 0
        ), f"ml4_moe_engine: hidden must be 16B-aligned contiguous bf16 [{m}, {HIDDEN}]"
        if out is not None:
            assert (
                out.dtype == torch.bfloat16
                and tuple(out.shape) == (m, HIDDEN)
                and out.is_contiguous()
                and out.data_ptr() % 16 == 0
            ), f"ml4_moe_engine: out must be 16B-aligned contiguous bf16 [{m}, {HIDDEN}]"
        if arp is not None:
            assert arp.dtype == torch.int64 and arp.numel() == 8 and arp.is_contiguous(), (
                "ml4_moe_engine: arp must be contiguous int64 [8]"
            )


ml4_moe_engine = Ml4MoeEngine()
