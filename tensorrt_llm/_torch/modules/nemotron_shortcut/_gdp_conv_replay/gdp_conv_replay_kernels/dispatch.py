# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which kernels `gdp_conv_replay` runs for a (T, B, H): one set of tables per GPU architecture.

`device_arch` picks the tables: compute capability 10.3 (B300) runs the sm_103 tables, every other device (B200,
unknown devices, no device) the sm_100 ones.

`select_kernels` returns a Plan: the fused conv + GDP kernel (fused.py) with a knob set, or the separate conv -> GDP
pair with the conv and GDP options of a row. Every table is keyed by B * H items per T. Each kind of table has a part
shared by every H and per-(T, H) entries for the tuned head counts (TUNED_HEADS = 10, 20, 40, 80) where that H
differs; a per-H entry takes precedence at its items. Other head counts use the nearest tuned H on a log scale
(`tuned_heads`), with items still B * H of the real H.

- Fused or separate (fused=None): FUSED_ITEMS_BY_H[arch][T][H] ((lo, hi, fused), ...), else the shared
  FUSED_ITEMS_BY_ARCH[arch][T] ((lo, hi), ...: fused there, separate elsewhere).
- Fused knob sets: FUSED_KNOBS_BY_H[arch][T][H], then the shared FUSED_KNOBS_BY_ARCH[arch][T]
  ((lo, hi, knobs), ...; the shared ranges cover every item count, so fused=True runs at any T and batch).
- Separate rows: SEPARATE_ROWS_BY_H[arch][T][H] ((first item, Row), ...), then the shared SEPARATE_ROWS[arch][T] (Rows
  covering every item count, so fused=False runs at any T and batch).
- A history layout listed in FUSED_*_LAYOUT replaces an architecture's fused entries of a T, shared and per-H
  (B200 T8 with the canonical layout).

Tuning setup: the tables were tuned per H on a 148-SM B200 and a 148-SM B300 for the in_proj -> conv -> GDP ->
gated-norm span, with nothing else running on the GPU. in_proj was the NVFP4 GEMM of FlashInfer 0.7.0's mm_fp4 (CuTe
DSL backend, autotuned per shape), and the op was launched with PDL after it. The choices depend on wave quantization
(items per wave of resident CTAs), which assumes the op has every SM to itself; overlapping work (e.g. kernels on
another stream) changes the best choices.

A range that reaches the largest tuned cell is open-ended. Separate rows and knob ranges at items the default dispatch
does not run them serve forced fused=False / fused=True calls, untimed there. Options and knob sets are speed
choices with the same values, except where the conv's channels per thread change (fused_conv_engine="registers" or a
separate conv at vec 4 where the default is 8): there K / Q can differ by at most 1 ulp.

The GDP and fused kernels derive their launch shape from B * H and the resident CTA slots
(gdp_conv_replay_kernels.host): one item per CTA up to one wave, CLC claiming above; history loads before the PDL wait
up to 2 waves; EVICT_FIRST from 2 to 18 waves (gdp.EVICT_FIRST_WAVES).

The SiLU form is the caller's numerics choice, not a dispatch output: select_kernels takes no SiLU argument and every
kernel it selects computes the form the caller passed.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NamedTuple

import torch

# The conv's code-shape options (conv.CODEGEN_OPTIONS) used by the conv sets below.
CODEGEN_ALL = (
    "hoisted_path",
    "incremental_row_addr",
    "unsigned_ring_mod",
    "state_rows_from_window",
)
_CODEGEN_NO_UNSIGNED_MOD = (
    "hoisted_path",
    "incremental_row_addr",
    "state_rows_from_window",
)  # without unsigned_ring_mod

# Conv-state ring rows per T (any R_c from T + 2 to CONV_STATE_ROWS[8] works; the sizes the tables were tuned with).
CONV_STATE_ROWS = {1: 4, 2: 4, 3: 8, 4: 8, 5: 8, 6: 8, 7: 12, 8: 12}

# The head counts with their own table entries; other head counts use the nearest one (tuned_heads).
TUNED_HEADS = (10, 20, 40, 80)

# GDP option sets (gdp.run_gdp). Every set computes the same values; they differ in speed.
_GDP_ROW_INVERSE = {}  # column inverse off
_GDP_COL_INV = dict(
    column_inverse=True, inverse_packed_f32x2=True
)  # column inverse, packed f32x2 prep
_GDP_COL_INV_EF = dict(
    _GDP_COL_INV, state_evict_first=True
)  # + EVICT_FIRST (acts at (2, 18] waves)
_GDP_COL_INV_BRANCHLESS = dict(
    _GDP_COL_INV, inverse_branchless_select=True
)  # + the branchless W0 inverse select
_GDP_COL_INV_EF_BRANCHLESS = dict(_GDP_COL_INV_EF, inverse_branchless_select=True)


@dataclass(frozen=True)
class Row:
    max_items: int  # B * H <= max_items
    conv: dict = field(default_factory=dict)  # run_conv keywords
    gdp: dict = field(default_factory=dict)  # run_gdp options


_UNBOUNDED = 1 << 30

# Separate-row conv option sets (conv.run_conv keywords; {} = every option off):
# EARLY_TAPS: taps before the PDL wait + static shape + every codegen option + L2 store hints.
_CONV_EARLY_TAPS = dict(
    taps_before_pdl_wait=True, static_shape=True, codegen_options=CODEGEN_ALL, l2_store_hints=True
)
# EARLY_TAPS_VEC4: EARLY_TAPS at 4 channels per thread also above conv.SMALL_ITEMS (640 items), where the default is 8.
_CONV_EARLY_TAPS_VEC4 = dict(_CONV_EARLY_TAPS, channels_per_thread=4)
# EARLY_TAPS_PREFETCH: EARLY_TAPS + L2 prefetch of the conv inputs 296 items (2 x 148 SMs) ahead.
_CONV_EARLY_TAPS_PREFETCH = dict(_CONV_EARLY_TAPS, l2_prefetch_ahead=296)
# NOHINT_EARLY_TAPS: no L2 hint on the conv-state stores + taps before the PDL wait.
_CONV_NOHINT_EARLY_TAPS = dict(conv_state_store_hint="none", taps_before_pdl_wait=True)
# STATIC_CODEGEN: static shape + every codegen option; NOHINT_EARLY_TAPS_STATIC: both sets.
_CONV_STATIC_CODEGEN = dict(static_shape=True, codegen_options=CODEGEN_ALL)
_CONV_NOHINT_EARLY_TAPS_STATIC = dict(_CONV_NOHINT_EARLY_TAPS, **_CONV_STATIC_CODEGEN)
# SMEM_STATIC: SMEM input staging, no conv-state store hint, static shape, no L2 prefetch, every codegen option, L2
# store hints; SMEM_STATIC_EARLY_TAPS: + taps before the PDL wait.
_CONV_SMEM_STATIC = dict(
    input_staging="smem",
    conv_state_store_hint="none",
    static_shape=True,
    l2_prefetch_ahead=0,
    codegen_options=CODEGEN_ALL,
    l2_store_hints=True,
)
_CONV_SMEM_STATIC_EARLY_TAPS = dict(_CONV_SMEM_STATIC, taps_before_pdl_wait=True)
# SMEM_NOHINT: SMEM input staging + no conv-state store hint + L2 store hints.
_CONV_SMEM_NOHINT = dict(input_staging="smem", conv_state_store_hint="none", l2_store_hints=True)
# TAPS_EVICT_FIRST: static shape + L2 store hints + the conv-state tap loads with an L2 evict_first policy.
_CONV_TAPS_EVICT_FIRST = dict(static_shape=True, l2_store_hints=True, taps_evict_first=True)

# ---- Fused-kernel knob sets (fused.FusedConvGdpKernel.KNOBS). Every set computes the same values as the defaults,
# except with the register conv (fused_conv_engine="registers": an inline per-H row (B200 T3 H80) and some norm-on
# knob deltas; 4 channels per lane), where K / Q can differ by at most 1 ulp.
# EARLY: the first item's raw-X / weight TMAs early + the gate parameters loaded with the logits.
_FUSED_EARLY = dict(fused_gate_params_with_logits=True, fused_first_item_early=True)
# EARLY_NOHIST: EARLY + no history loads before the PDL wait.
_FUSED_EARLY_NOHIST = dict(_FUSED_EARLY, fused_prewait_history_max_waves=0)
# EARLY_NOHIST_MATHTAB: EARLY_NOHIST + the gate tables on math warp 2.
_FUSED_EARLY_NOHIST_MATHTAB = dict(_FUSED_EARLY_NOHIST, fused_gate_tables_on_math_warp=True)
# EARLY_HISTMATH: EARLY + math warp 2 stages the first item's pre-wait old K.
_FUSED_EARLY_HISTMATH = dict(_FUSED_EARLY, fused_prewait_history_on_math_warp=True)
# BRANCHLESS_INV: the branchless W0 inverse select.
_FUSED_BRANCHLESS_INV = dict(fused_inverse_branchless_select=True)
# LATENCY_STACK: next-item tap-row L2 prefetch, K-ring TMA store after inverse_ready, V conv stores without the
# valid_len mask, the constant-false non-flush U padding copy, the 32-lane x 6-channel V conv, the conv weight lane
# offset.
_FUSED_LATENCY_STACK = dict(
    fused_next_item_tap_l2_prefetch=True,
    fused_k_ring_store_after_inverse=True,
    fused_v_conv_unmasked_store=True,
    fused_u_pad_constant_copy=True,
    fused_v_conv_32_lanes=True,
    fused_conv_weight_lane_offset=True,
)
# NOHIST_BRANCHLESS_LATENCY = EARLY_NOHIST + BRANCHLESS_INV + LATENCY_STACK; NOHIST_LATENCY = EARLY_NOHIST +
# LATENCY_STACK.
_FUSED_NOHIST_BRANCHLESS_LATENCY = (
    _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
)
_FUSED_NOHIST_LATENCY = _FUSED_EARLY_NOHIST | _FUSED_LATENCY_STACK
# Single-knob modifiers: KQ_UNROLL = the K / Q conv token loop fully unrolled, KQ_PINGPONG_OFF = K / Q ping-pong off.
_KQ_UNROLL = dict(fused_kq_conv_unroll=True)
_KQ_PINGPONG_OFF = dict(fused_kq_conv_pingpong=False)
# PTXAS_O2 = the fused compile with ptxas -O2 (fused_ptxas_o2; see GATED_NORM_TABLE_SM100's comment).
_PTXAS_O2 = dict(fused_ptxas_o2=True)
# Live-range forms of the fused kernel: K = fused_k_ring_addr_per_store, fused_v_addr solve / warp_uniform (S / U),
# WL = fused_v_weights_wait_late. On in the rows where the 4.8 retune (B200, protocol A, 12-14 / 12-15) measured them
# faster at both ends of the row and slower nowhere in it. (The flush-parity form P is always on: no knob.)
_FORM_KU = dict(fused_k_ring_addr_per_store=True, fused_v_addr="warp_uniform")
_FORM_KS = dict(fused_k_ring_addr_per_store=True, fused_v_addr="solve")
_FORM_WL = dict(fused_v_weights_wait_late=True)
# The same forms switched back off, for gated-norm rows (knob_delta) whose norm-off row has them on.
_FORM_OFF_KS = dict(fused_k_ring_addr_per_store=False, fused_v_addr="item_start")
# -O3 source forms that replace fused_ptxas_o2 in some B200 rows (DSL 4.8, 12-15; GATED_NORM_TABLE_SM100's comment).
# Names: K = fused_k_ring_addr_per_store; U / S = fused_v_addr warp_uniform / solve; G2 = fused_kq_conv_tap_major
# 2; SA = fused_math_single_item; DW = fused_conv_defer_wrap; CS = fused_checkpoint_split; RT =
# fused_math_refresh_tid; PW2 = fused_prewait_history_max_waves 2; RP = fused_kq_conv_rolled_partial; QM =
# fused_conv_row_mask with fused_kq_conv_unmasked_full_window off.
_FORM_K = dict(fused_k_ring_addr_per_store=True)
_FORM_QM = dict(fused_conv_row_mask=True, fused_kq_conv_unmasked_full_window=False)
_FORM_KSG2SAQM = _FORM_KS | dict(fused_kq_conv_tap_major=2, fused_math_single_item=True) | _FORM_QM
_FORM_KUSADW = _FORM_KU | dict(fused_math_single_item=True, fused_conv_defer_wrap=True)
_FORM_KSSADW = _FORM_KS | dict(fused_math_single_item=True, fused_conv_defer_wrap=True)
_FORM_KSG2DWRT = dict(
    fused_k_ring_addr_per_store=True,
    fused_v_addr="solve",
    fused_kq_conv_tap_major=2,
    fused_conv_defer_wrap=True,
    fused_math_refresh_tid=True,
)
_FORM_KUG2DWCSRP = dict(
    fused_k_ring_addr_per_store=True,
    fused_v_addr="warp_uniform",
    fused_kq_conv_tap_major=2,
    fused_conv_defer_wrap=True,
    fused_checkpoint_split=True,
    fused_kq_conv_rolled_partial=True,
)
_FORM_USADW = dict(
    fused_v_addr="warp_uniform", fused_math_single_item=True, fused_conv_defer_wrap=True
)

# ======================================================================================================== B200
# B200 (sm_100): separate rows shared by every H (B * H <= max_items).
_B200_SEP_T1 = (
    Row(36, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(64, _CONV_NOHINT_EARLY_TAPS_STATIC, _GDP_COL_INV_EF),
    Row(239, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(760, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(840, _CONV_TAPS_EVICT_FIRST, _GDP_COL_INV_EF_BRANCHLESS),
    Row(920, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(1000, _CONV_EARLY_TAPS_VEC4, _GDP_COL_INV_EF_BRANCHLESS),
    Row(1120, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(5040, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(5120, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS),
    Row(10240, _CONV_TAPS_EVICT_FIRST, _GDP_COL_INV_EF_BRANCHLESS),
    Row(
        12800,
        dict(l2_store_hints=True, conv_state_store_hint="none", static_shape=True),
        _GDP_COL_INV_EF_BRANCHLESS,
    ),
    Row(
        15360,
        dict(_CONV_EARLY_TAPS, codegen_options=("hoisted_path",), conv_state_store_hint="none"),
        dict(column_inverse=True),
    ),
    Row(
        25600,
        dict(_CONV_EARLY_TAPS, codegen_options=("hoisted_path",), conv_state_store_hint="none"),
        dict(column_inverse=True, inverse_branchless_select=True),
    ),
    Row(
        35840,
        dict(
            _CONV_STATIC_CODEGEN,
            codegen_options=("hoisted_path",),
            l2_store_hints=True,
            conv_state_store_hint="none",
        ),
        dict(column_inverse=True),
    ),
    Row(
        _UNBOUNDED,
        dict(
            _CONV_STATIC_CODEGEN,
            codegen_options=("hoisted_path",),
            l2_store_hints=True,
            conv_state_store_hint="none",
        ),
        _GDP_COL_INV_EF_BRANCHLESS,
    ),
)
_B200_SEP_T2 = (
    Row(36, _CONV_SMEM_STATIC, _GDP_COL_INV_EF),
    Row(64, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(399, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(619, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(
        680,
        dict(l2_store_hints=True, conv_state_store_hint="none", static_shape=True),
        _GDP_COL_INV_EF,
    ),
    Row(760, _CONV_EARLY_TAPS, _GDP_ROW_INVERSE),
    Row(840, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(919, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF),
    Row(1000, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(1080, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF),
    Row(1159, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(5040, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(7680, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS),
    Row(8960, _CONV_TAPS_EVICT_FIRST, _GDP_COL_INV_EF),
    Row(
        12800,
        dict(
            _CONV_EARLY_TAPS,
            codegen_options=("hoisted_path", "unsigned_ring_mod", "state_rows_from_window"),
            l2_prefetch_ahead=0,
            input_staging="smem",
        ),
        _GDP_COL_INV_EF_BRANCHLESS,
    ),
    Row(
        17920,
        dict(
            _CONV_EARLY_TAPS,
            codegen_options=("hoisted_path", "unsigned_ring_mod", "state_rows_from_window"),
            l2_prefetch_ahead=0,
            input_staging="smem",
        ),
        _GDP_COL_INV_EF,
    ),
    Row(
        25600, dict(_CONV_SMEM_STATIC_EARLY_TAPS, l2_prefetch_ahead=592), _GDP_COL_INV_EF_BRANCHLESS
    ),
    Row(35840, dict(_CONV_EARLY_TAPS_PREFETCH, input_staging="smem"), _GDP_COL_INV_EF),
    Row(
        _UNBOUNDED,
        dict(
            _CONV_SMEM_STATIC_EARLY_TAPS,
            codegen_options=("hoisted_path", "unsigned_ring_mod", "state_rows_from_window"),
            l2_prefetch_ahead=592,
        ),
        _GDP_COL_INV_EF,
    ),
)
_B200_SEP_T3 = (
    Row(36, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(64, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(119, _CONV_TAPS_EVICT_FIRST, _GDP_COL_INV_EF),
    Row(560, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(640, _CONV_TAPS_EVICT_FIRST, _GDP_COL_INV_EF),
    Row(759, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(839, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF),
    Row(960, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(1440, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF),
    Row(6080, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1), _GDP_COL_INV_EF_BRANCHLESS),
    Row(8960, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1), _GDP_COL_INV_EF),
    Row(
        10240,
        dict(_CONV_EARLY_TAPS, token_chain_group=1, l2_prefetch_ahead=0, input_staging="smem"),
        _GDP_COL_INV_EF_BRANCHLESS,
    ),
    Row(
        13440,
        dict(
            _CONV_SMEM_STATIC_EARLY_TAPS,
            codegen_options=_CODEGEN_NO_UNSIGNED_MOD,
            token_chain_group=1,
            l2_prefetch_ahead=148,
        ),
        _GDP_COL_INV_EF_BRANCHLESS,
    ),
    Row(20480, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1), _GDP_COL_INV_EF_BRANCHLESS),
    Row(
        _UNBOUNDED,
        dict(
            _CONV_SMEM_STATIC_EARLY_TAPS,
            codegen_options=_CODEGEN_NO_UNSIGNED_MOD,
            token_chain_group=1,
            l2_prefetch_ahead=148,
        ),
        _GDP_COL_INV_EF_BRANCHLESS,
    ),
)
_B200_SEP_T4 = (
    Row(63, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(
        119,
        dict(l2_store_hints=True, conv_state_store_hint="none", static_shape=True),
        _GDP_COL_INV_EF,
    ),
    Row(399, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(519, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(579, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF),
    Row(619, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(759, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(839, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(960, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(1040, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF),
    Row(
        2560,
        dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
        _GDP_COL_INV_EF_BRANCHLESS,
    ),
    Row(4480, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF),
    Row(
        5760,
        dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
        _GDP_COL_INV_EF_BRANCHLESS,
    ),
    Row(12800, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF_BRANCHLESS),
    Row(15360, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF_BRANCHLESS),
    Row(
        _UNBOUNDED,
        dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
        _GDP_COL_INV_EF_BRANCHLESS,
    ),
)
_B200_SEP_T5 = (
    Row(36, _CONV_EARLY_TAPS, _GDP_COL_INV),
    Row(64, _CONV_STATIC_CODEGEN, _GDP_COL_INV),
    Row(120, _CONV_NOHINT_EARLY_TAPS_STATIC, _GDP_COL_INV),
    Row(720, _CONV_EARLY_TAPS, _GDP_COL_INV),
    Row(1040, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_BRANCHLESS),
    Row(
        6080,
        dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
        _GDP_COL_INV_EF_BRANCHLESS,
    ),
    Row(6240, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS),
    Row(
        8960,
        dict(_CONV_SMEM_STATIC, codegen_options=_CODEGEN_NO_UNSIGNED_MOD),
        _GDP_COL_INV_EF_BRANCHLESS,
    ),
    Row(10240, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS),
    Row(12160, _CONV_SMEM_NOHINT, _GDP_COL_INV_EF_BRANCHLESS),
    Row(
        _UNBOUNDED,
        dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
        _GDP_COL_INV_EF_BRANCHLESS,
    ),
)
_B200_SEP_T6 = (
    Row(759, _CONV_EARLY_TAPS, _GDP_COL_INV),
    Row(1000, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV),
    Row(1080, _CONV_SMEM_STATIC, _GDP_COL_INV),
    Row(1159, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV),
    Row(4200, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(5040, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(10240, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS),
    Row(12799, _CONV_SMEM_NOHINT, _GDP_COL_INV_EF_BRANCHLESS),
    Row(25599, _CONV_SMEM_STATIC, _GDP_COL_INV_BRANCHLESS),
    Row(_UNBOUNDED, _CONV_SMEM_NOHINT, _GDP_COL_INV_BRANCHLESS),
)
_B200_SEP_T7 = (
    Row(64, _CONV_NOHINT_EARLY_TAPS_STATIC, _GDP_COL_INV),
    Row(759, _CONV_EARLY_TAPS, _GDP_COL_INV),
    Row(919, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV),
    Row(1760, _CONV_EARLY_TAPS_VEC4, _GDP_COL_INV_EF_BRANCHLESS),
    Row(
        3200,
        dict(_CONV_EARLY_TAPS, token_chain_group=1, l2_prefetch_ahead=0, input_staging="smem"),
        _GDP_COL_INV_EF_BRANCHLESS,
    ),
    Row(
        4200,
        dict(
            _CONV_SMEM_NOHINT,
            codegen_options=CODEGEN_ALL,
            token_chain_group=1,
            l2_prefetch_ahead=0,
            taps_before_pdl_wait=True,
        ),
        _GDP_COL_INV_EF_BRANCHLESS,
    ),
    Row(6239, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF_BRANCHLESS),
    Row(8959, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF),
    Row(_UNBOUNDED, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
)
_B200_SEP_T8 = (
    Row(63, _CONV_STATIC_CODEGEN, _GDP_ROW_INVERSE),
    Row(120, _CONV_TAPS_EVICT_FIRST, _GDP_ROW_INVERSE),
    Row(579, _CONV_EARLY_TAPS, _GDP_ROW_INVERSE),
    Row(619, _CONV_NOHINT_EARLY_TAPS_STATIC, _GDP_ROW_INVERSE),
    Row(679, _CONV_EARLY_TAPS, _GDP_ROW_INVERSE),
    Row(720, _CONV_EARLY_TAPS_VEC4, _GDP_ROW_INVERSE),
    Row(840, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(920, _CONV_NOHINT_EARLY_TAPS_STATIC, _GDP_COL_INV_EF_BRANCHLESS),
    Row(5280, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(_UNBOUNDED, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS),
)
_B200_SEPARATE = {
    1: _B200_SEP_T1,
    2: _B200_SEP_T2,
    3: _B200_SEP_T3,
    4: _B200_SEP_T4,
    5: _B200_SEP_T5,
    6: _B200_SEP_T6,
    7: _B200_SEP_T7,
    8: _B200_SEP_T8,
}
# T -> H -> ((first item, Row), ...): an H's own rows, ahead of the shared ones at their items (an override
# covers part of the item axis, so it carries its first item).
_B200_SEPARATE_BY_H = {
    3: {
        80: (
            (
                1201,
                Row(
                    1440,
                    dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
            (
                5761,
                Row(6080, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1), _GDP_COL_INV_EF),
            ),
            (
                7681,
                Row(
                    12800,
                    dict(
                        _CONV_EARLY_TAPS,
                        token_chain_group=1,
                        l2_prefetch_ahead=0,
                        input_staging="smem",
                    ),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
            (
                12801,
                Row(
                    13440,
                    dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
            (
                26881,
                Row(
                    30720,
                    dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
        ),
        40: (
            (
                1441,
                Row(2560, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF),
            ),
            (
                17281,
                Row(
                    20480,
                    dict(
                        _CONV_SMEM_STATIC_EARLY_TAPS,
                        codegen_options=_CODEGEN_NO_UNSIGNED_MOD,
                        token_chain_group=1,
                        l2_prefetch_ahead=148,
                    ),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
        ),
        20: (
            (1441, Row(1600, _CONV_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS)),
            (
                6081,
                Row(
                    7680,
                    dict(_CONV_EARLY_TAPS, token_chain_group=1, input_staging="smem"),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
            (
                7681,
                Row(
                    20480,
                    dict(
                        _CONV_SMEM_STATIC_EARLY_TAPS,
                        codegen_options=_CODEGEN_NO_UNSIGNED_MOD,
                        token_chain_group=1,
                        l2_prefetch_ahead=148,
                    ),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
        ),
        10: (
            (1281, Row(1320, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS)),
            (1321, Row(1360, _CONV_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS)),
            (
                1361,
                Row(
                    1440,
                    dict(
                        _CONV_EARLY_TAPS,
                        token_chain_group=4,
                        l2_prefetch_ahead=0,
                        input_staging="smem",
                    ),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
            (
                6081,
                Row(
                    _UNBOUNDED,
                    dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
        ),
    },
    4: {
        80: (
            (1201, Row(1760, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF)),
            (
                1761,
                Row(
                    2080,
                    dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
            (
                2081,
                Row(2560, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF),
            ),
            (
                4481,
                Row(
                    15360,
                    dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
        ),
        40: (
            (
                1201,
                Row(2560, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF),
            ),
            (
                3841,
                Row(
                    4480,
                    dict(
                        _CONV_EARLY_TAPS,
                        token_chain_group=4,
                        l2_prefetch_ahead=0,
                        input_staging="smem",
                    ),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
            (
                5121,
                Row(
                    5760,
                    dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
        ),
        20: (
            (5761, Row(7680, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS)),
            (7681, Row(8959, _CONV_TAPS_EVICT_FIRST, _GDP_COL_INV_EF)),
            (8960, Row(10240, _CONV_EARLY_TAPS, _GDP_COL_INV_EF)),
            (
                10241,
                Row(
                    12799,
                    dict(l2_store_hints=True, conv_state_store_hint="none", static_shape=True),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
            (12800, Row(12800, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF_BRANCHLESS)),
        ),
        10: (
            (
                2561,
                Row(
                    4160,
                    dict(
                        _CONV_EARLY_TAPS,
                        token_chain_group=4,
                        l2_prefetch_ahead=0,
                        input_staging="smem",
                    ),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
            (4161, Row(4320, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF)),
            (
                4321,
                Row(
                    15360,
                    dict(
                        _CONV_EARLY_TAPS,
                        token_chain_group=4,
                        l2_prefetch_ahead=0,
                        input_staging="smem",
                    ),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
        ),
    },
    5: {
        80: (
            (1761, Row(1840, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS)),
            (2561, Row(5760, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS)),
            (
                5761,
                Row(
                    6240,
                    dict(_CONV_SMEM_STATIC, codegen_options=_CODEGEN_NO_UNSIGNED_MOD),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
            (10241, Row(12160, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS)),
        ),
        40: (
            (1241, Row(1280, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS)),
            (5121, Row(6080, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS)),
        ),
        10: (
            (
                2561,
                Row(
                    2880,
                    dict(_CONV_SMEM_STATIC, codegen_options=_CODEGEN_NO_UNSIGNED_MOD),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
            (
                6081,
                Row(
                    12160,
                    dict(
                        _CONV_EARLY_TAPS,
                        token_chain_group=4,
                        l2_prefetch_ahead=0,
                        input_staging="smem",
                    ),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
        ),
    },
    7: {
        80: (
            (
                2241,
                Row(
                    2560,
                    dict(
                        _CONV_SMEM_NOHINT,
                        codegen_options=CODEGEN_ALL,
                        token_chain_group=1,
                        l2_prefetch_ahead=0,
                        taps_before_pdl_wait=True,
                    ),
                    _GDP_COL_INV_EF_BRANCHLESS,
                ),
            ),
        ),
    },
}
# B200 (sm_100): fused item ranges shared by every H, T -> ((lo, hi), ...).
_B200_FUSED_ITEMS = {
    1: ((1, _UNBOUNDED),),
    2: ((1, _UNBOUNDED),),
    3: ((1, 1200),),
    4: ((1, 1200), (15361, _UNBOUNDED)),
    5: ((1, 1200), (12161, _UNBOUNDED)),
    6: ((1, _UNBOUNDED),),
    7: ((1, 2240), (2881, _UNBOUNDED)),
    8: ((1, _UNBOUNDED),),
}
# T -> H -> ((lo, hi, fused), ...): an H's own fused / separate decision at those items.
_B200_FUSED_ITEMS_BY_H = {
    1: {
        80: ((5121, 10240, False), (15361, _UNBOUNDED, False)),
    },
    3: {
        20: ((601, 640, False), (1121, 1200, False), (1441, 1600, True)),
        10: ((561, 640, False), (961, 1200, False), (1281, 1360, True)),
    },
    4: {
        80: ((1201, 1760, True),),
        40: ((12801, 15360, True),),
        20: ((1121, 1200, False), (6401, 15360, True)),
        10: ((961, _UNBOUNDED, False),),
    },
    5: {
        80: ((1281, 1760, True), (2001, 2080, True)),
        40: ((1201, 1240, True), (1281, 1600, True), (5121, 8000, True), (10241, 12160, True)),
        20: ((1121, 1200, False), (6081, 12160, True)),
        10: ((1041, _UNBOUNDED, False),),
    },
    7: {
        80: ((2561, 2880, True),),
        20: ((1761, 2240, False), (2561, 2880, True)),
        10: ((1921, 3200, False),),
    },
}
# B200 (sm_100): fused knob sets shared by every H, T -> ((lo, hi, knobs), ...) over every item count.
_B200_FUSED_KNOBS = {
    1: (
        (
            1,
            320,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_v_conv_32_lanes=False),
        ),
        (
            321,
            1120,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False),
        ),
        (
            1121,
            1280,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_first_item_early=False),
        ),
        (
            1281,
            7680,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(
                fused_state_evict_first="waves",
                fused_first_item_early=False,
                fused_v_conv_unmasked_store=False,
            ),
        ),
        (
            7681,
            _UNBOUNDED,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_state_evict_first="waves", fused_first_item_early=False),
        ),
    ),
    2: (
        (
            1,
            160,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_v_conv_32_lanes=False),
        ),
        (
            161,
            640,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_first_item_early=False),
        ),
        (
            641,
            _UNBOUNDED,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(
                fused_kq_conv_unmasked_full_window=False,
                fused_state_evict_first="waves",
                fused_first_item_early=False,
            ),
        ),
    ),
    3: (
        (
            1,
            200,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False),
        ),
        (
            201,
            520,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_kq_conv_unmasked_full_window=True),
        ),
        (
            521,
            720,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False),
        ),
        (
            721,
            960,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_kq_conv_unmasked_full_window=True),
        ),
        (
            961,
            1200,
            _FUSED_NOHIST_LATENCY
            | dict(fused_kq_conv_unmasked_full_window=True, fused_next_item_tap_l2_prefetch=False),
        ),
        (
            1201,
            _UNBOUNDED,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_LATENCY_STACK
            | dict(fused_kq_conv_unmasked_full_window=True, fused_next_item_tap_l2_prefetch=False),
        ),
    ),
    4: (
        (
            1,
            560,
            _FUSED_EARLY_NOHIST_MATHTAB
            | dict(fused_k_ring_store_after_inverse=True, fused_conv_weight_lane_offset=True),
        ),
        (
            561,
            640,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False),
        ),
        (
            641,
            1120,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
        ),
        (
            1121,
            4080,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False),
        ),
        (
            4081,
            8960,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
        ),
        (
            8961,
            _UNBOUNDED,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
        ),
    ),
    5: (
        (1, 160, _FUSED_EARLY_NOHIST_MATHTAB | dict(fused_first_item_early=False)),
        (
            161,
            240,
            _FUSED_EARLY_NOHIST_MATHTAB
            | dict(fused_k_ring_store_after_inverse=True, fused_conv_weight_lane_offset=True),
        ),
        (
            241,
            560,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
        ),
        (561, 580, _FUSED_NOHIST_BRANCHLESS_LATENCY),
        (
            581,
            680,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False)
            | _FORM_WL,
        ),
        (
            681,
            720,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
        ),
        (
            721,
            960,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
        ),
        (961, 1180, _FUSED_NOHIST_LATENCY | dict(fused_next_item_tap_l2_prefetch=False)),
        (
            1181,
            1260,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_PINGPONG_OFF
            | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
        ),
        (
            1261,
            1880,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(
                fused_next_item_tap_l2_prefetch=False,
                fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False,
            ),
        ),
        (
            1881,
            3600,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_PINGPONG_OFF
            | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
        ),
        (
            3601,
            6080,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
        ),
        (
            6081,
            8000,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(
                fused_k_ring_store_after_inverse=False,
                fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False,
            ),
        ),
        (
            8001,
            8960,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
        ),
        (
            8961,
            _UNBOUNDED,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(
                fused_k_ring_store_after_inverse=False,
                fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False,
            ),
        ),
    ),
    6: (
        (1, 160, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF | _FORM_WL),
        (
            161,
            220,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
        ),
        (221, 360, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF),
        (
            361,
            400,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
        ),
        (401, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF),
        (
            561,
            640,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | _KQ_PINGPONG_OFF
            | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False)
            | _FORM_WL,
        ),
        (
            641,
            5120,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
        ),
        (
            5121,
            8960,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_PINGPONG_OFF
            | dict(fused_unified_history_staging=False),
        ),
        (
            8961,
            _UNBOUNDED,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_PINGPONG_OFF
            | dict(fused_k_ring_store_after_inverse=False, fused_unified_history_staging=False),
        ),
    ),
    7: (
        (1, 40, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _FORM_KS),
        (41, 160, _FUSED_NOHIST_LATENCY),
        (161, 280, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF),
        (
            281,
            400,
            _FUSED_NOHIST_LATENCY
            | _KQ_UNROLL
            | dict(fused_unified_history_staging=False, fused_v_conv_unmasked_store=False)
            | _FORM_KUSADW,
        ),
        (401, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _FORM_KUSADW),
        (
            561,
            1040,
            _FUSED_NOHIST_LATENCY
            | _KQ_UNROLL
            | dict(fused_unified_history_staging=False, fused_v_conv_unmasked_store=False)
            | _PTXAS_O2,
        ),
        (
            1041,
            1120,
            _FUSED_EARLY_HISTMATH
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(
                fused_next_item_tap_l2_prefetch=False,
                fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False,
            ),
        ),
        (
            1121,
            2400,
            _FUSED_EARLY_HISTMATH
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_PINGPONG_OFF
            | dict(fused_next_item_tap_l2_prefetch=False),
        ),
        (
            2401,
            2560,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(
                fused_k_ring_store_after_inverse=False,
                fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False,
            ),
        ),
        (
            2561,
            8960,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
            | _FORM_KSSADW,
        ),
        (
            8961,
            _UNBOUNDED,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(
                fused_k_ring_store_after_inverse=False,
                fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False,
            )
            | _FORM_KS,
        ),
    ),
    8: (
        (1, 280, _FUSED_NOHIST_BRANCHLESS_LATENCY),
        (281, 480, _FUSED_NOHIST_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | _FORM_KS),
        (481, 1160, _FUSED_NOHIST_BRANCHLESS_LATENCY),
        (
            1161,
            2240,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_v_conv_unmasked_store=False),
        ),
        (
            2241,
            2880,
            _FUSED_EARLY_HISTMATH
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_state_evict_first="waves", fused_v_conv_unmasked_store=False),
        ),
        (2881, 8960, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_v_conv_unmasked_store=False)),
        (
            8961,
            _UNBOUNDED,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | dict(fused_k_ring_store_after_inverse=False, fused_v_conv_unmasked_store=False),
        ),
    ),
}
# T -> H -> ((lo, hi, knobs), ...): an H's own knob sets, ahead of the shared ones at their items.
_B200_FUSED_KNOBS_BY_H = {
    1: {
        80: (
            (
                241,
                320,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False),
            ),
            (
                1041,
                1120,
                _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK,
            ),
            (
                1281,
                1680,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_first_item_early=False),
            ),
            (
                1681,
                2320,
                _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK,
            ),
        ),
        40: (
            (
                961,
                1120,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_first_item_early=False),
            ),
            (
                3841,
                7680,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_state_evict_first="waves", fused_first_item_early=False),
            ),
        ),
        20: (
            (
                321,
                580,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_v_conv_32_lanes=False),
            ),
            (
                581,
                1600,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_kq_conv_unmasked_full_window=False,
                    fused_state_evict_first="waves",
                    fused_first_item_early=False,
                ),
            ),
            (
                5761,
                7680,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_state_evict_first="waves", fused_first_item_early=False),
            ),
        ),
        10: (
            (
                281,
                320,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False),
            ),
            (
                801,
                960,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_kq_conv_unmasked_full_window=False,
                    fused_state_evict_first="waves",
                    fused_first_item_early=False,
                ),
            ),
            (
                961,
                _UNBOUNDED,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_state_evict_first="waves",
                    fused_first_item_early=False,
                    fused_v_conv_unmasked_store=False,
                ),
            ),
        ),
    },
    2: {
        80: (
            (
                81,
                160,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_first_item_early=False),
            ),
            (
                10881,
                30720,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | dict(
                    fused_kq_conv_unmasked_full_window=True,
                    fused_state_evict_first="waves",
                    fused_first_item_early=False,
                    fused_next_item_tap_l2_prefetch=False,
                ),
            ),
        ),
        40: (
            (
                121,
                160,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_first_item_early=False),
            ),
            (521, 600, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (
                601,
                640,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_kq_conv_unmasked_full_window=False,
                    fused_state_evict_first="waves",
                    fused_first_item_early=False,
                ),
            ),
            (
                3201,
                4160,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | dict(
                    fused_kq_conv_unmasked_full_window=True,
                    fused_state_evict_first="waves",
                    fused_first_item_early=False,
                    fused_next_item_tap_l2_prefetch=False,
                ),
            ),
        ),
        20: (
            (
                161,
                220,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_v_conv_32_lanes=False),
            ),
        ),
        10: (
            (
                1,
                40,
                _FUSED_EARLY_NOHIST_MATHTAB
                | dict(fused_k_ring_store_after_inverse=True, fused_conv_weight_lane_offset=True)
                | _FORM_WL,
            ),
            (
                161,
                280,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True),
            ),
            (
                561,
                640,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_kq_conv_unmasked_full_window=False,
                    fused_state_evict_first="waves",
                    fused_first_item_early=False,
                ),
            ),
        ),
    },
    3: {
        80: (
            (
                1,
                80,
                _FUSED_EARLY_HISTMATH
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_conv_engine="registers"),
            ),
            (
                201,
                240,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False),
            ),
            (
                481,
                800,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False),
            ),
            (
                1121,
                1240,
                _FUSED_EARLY_HISTMATH
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_kq_conv_unmasked_full_window=True,
                    fused_first_item_early=False,
                    fused_gate_tables_on_math_warp=True,
                ),
            ),
        ),
        40: (
            (
                521,
                720,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True),
            ),
            (
                1201,
                1240,
                _FUSED_NOHIST_LATENCY
                | dict(
                    fused_kq_conv_unmasked_full_window=True, fused_next_item_tap_l2_prefetch=False
                ),
            ),
        ),
        20: (
            (
                121,
                200,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True),
            ),
            (
                541,
                580,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True),
            ),
            (
                581,
                620,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | dict(
                    fused_k_ring_store_after_inverse=True,
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=True,
                ),
            ),
            (
                621,
                800,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_kq_conv_unmasked_full_window=True,
                    fused_state_evict_first="always",
                    fused_first_item_early=False,
                ),
            ),
        ),
        10: (
            (
                101,
                200,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True),
            ),
            (
                321,
                520,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False),
            ),
        ),
    },
    4: {
        80: (
            (1, 160, _FUSED_EARLY_NOHIST_MATHTAB | dict(fused_first_item_early=False)),
            (241, 560, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (
                14081,
                30720,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
            ),
            (
                30721,
                _UNBOUNDED,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_pingpong=True),
            ),
        ),
        40: (
            (361, 480, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (
                481,
                560,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_prewait_history_on_math_warp=True),
            ),
            (
                561,
                680,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_kq_conv_pingpong=True,
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                ),
            ),
            (
                681,
                760,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
            ),
            (
                1121,
                1160,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
            ),
            (
                12801,
                14080,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
            ),
            (
                14081,
                17920,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
            ),
            (
                17921,
                _UNBOUNDED,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_pingpong=True),
            ),
        ),
        20: (
            (
                521,
                580,
                _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_prewait_history_on_math_warp=True),
            ),
            (961, 1140, _FUSED_NOHIST_BRANCHLESS_LATENCY),
        ),
        10: (
            (
                561,
                640,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False)
                | _FORM_QM,
            ),
            (
                641,
                720,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False),
            ),
            (
                1061,
                1120,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False),
            ),
        ),
    },
    5: {
        80: (
            (81, 160, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF),
            (
                241,
                320,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
            ),
            (321, 480, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (481, 560, _FUSED_NOHIST_LATENCY),
            (581, 720, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (721, 1200, _FUSED_NOHIST_LATENCY | dict(fused_next_item_tap_l2_prefetch=False)),
            (
                25601,
                _UNBOUNDED,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
            ),
        ),
        40: (
            (
                241,
                280,
                _FUSED_EARLY_NOHIST_MATHTAB
                | dict(fused_k_ring_store_after_inverse=True, fused_conv_weight_lane_offset=True),
            ),
            (
                561,
                580,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False),
            ),
            (761, 960, _FUSED_NOHIST_LATENCY | dict(fused_next_item_tap_l2_prefetch=False)),
            (
                1161,
                1180,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
            ),
            (
                14081,
                17920,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
            ),
        ),
        20: (
            (101, 120, _FUSED_EARLY_NOHIST),
            (
                121,
                160,
                _FUSED_EARLY_NOHIST_MATHTAB
                | dict(fused_k_ring_store_after_inverse=True, fused_conv_weight_lane_offset=True),
            ),
            (
                201,
                240,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
            ),
            (501, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (
                641,
                1120,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
            ),
        ),
        10: (
            (
                81,
                100,
                _FUSED_EARLY_NOHIST_MATHTAB
                | dict(fused_k_ring_store_after_inverse=True, fused_conv_weight_lane_offset=True),
            ),
            (
                151,
                240,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
            ),
            (
                321,
                480,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
            ),
            (
                561,
                640,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _KQ_PINGPONG_OFF
                | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False),
            ),
            (
                641,
                680,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
            ),
        ),
    },
    6: {
        80: (
            (
                221,
                360,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
            ),
            (
                561,
                5120,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False),
            ),
            (
                5121,
                8960,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_PINGPONG_OFF
                | dict(fused_k_ring_store_after_inverse=False, fused_unified_history_staging=False),
            ),
            (
                25601,
                28160,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
            ),
        ),
        40: (
            (161, 220, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF),
            (361, 400, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (
                641,
                720,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _KQ_PINGPONG_OFF
                | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False),
            ),
            (
                721,
                840,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False),
            ),
            (
                4481,
                5120,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False),
            ),
        ),
        20: (
            (
                1,
                140,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _FORM_WL,
            ),
            (
                141,
                160,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
            ),
            (361, 580, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF),
        ),
        10: (
            (
                1,
                20,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _FORM_WL,
            ),
            (21, 140, _FUSED_EARLY_NOHIST_MATHTAB | dict(fused_first_item_early=False)),
            (
                141,
                150,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
            ),
            (151, 320, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (
                321,
                480,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
            ),
            (
                5121,
                _UNBOUNDED,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
            ),
        ),
    },
    7: {
        80: (
            (1, 40, _FUSED_NOHIST_LATENCY),
            (
                241,
                560,
                _FUSED_NOHIST_LATENCY
                | _KQ_UNROLL
                | dict(fused_unified_history_staging=False, fused_v_conv_unmasked_store=False)
                | _FORM_KUSADW,
            ),
            (
                2001,
                2400,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_next_item_tap_l2_prefetch=False)
                | _FORM_KS,
            ),
            (
                2561,
                8960,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(
                    fused_k_ring_store_after_inverse=False,
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                )
                | _FORM_KS,
            ),
        ),
        40: (
            (1, 40, _FUSED_NOHIST_LATENCY),
            (
                161,
                280,
                _FUSED_NOHIST_LATENCY
                | _KQ_UNROLL
                | dict(fused_unified_history_staging=False, fused_v_conv_unmasked_store=False)
                | _FORM_KUSADW,
            ),
            (
                561,
                640,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | dict(fused_v_conv_unmasked_store=False),
            ),
            (
                801,
                840,
                _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | dict(fused_first_item_early=True),
            ),
            (
                841,
                880,
                _FUSED_NOHIST_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_next_item_tap_l2_prefetch=False)
                | _FORM_KSSADW,
            ),
            (
                1001,
                1160,
                _FUSED_EARLY_HISTMATH
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(
                    fused_next_item_tap_l2_prefetch=False,
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                ),
            ),
            (
                1921,
                2400,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(
                    fused_k_ring_store_after_inverse=False,
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                )
                | _FORM_KS,
            ),
            (
                5121,
                8960,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(
                    fused_k_ring_store_after_inverse=False,
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                )
                | _FORM_KS,
            ),
        ),
        20: (
            (41, 160, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF),
            (341, 400, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF),
            (
                561,
                580,
                _FUSED_NOHIST_LATENCY
                | _KQ_UNROLL
                | dict(fused_v_conv_unmasked_store=False)
                | _FORM_KSSADW,
            ),
            (
                1041,
                1120,
                _FUSED_NOHIST_LATENCY
                | _KQ_UNROLL
                | dict(fused_unified_history_staging=False, fused_v_conv_unmasked_store=False)
                | _PTXAS_O2,
            ),
            (
                1441,
                1760,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
                | _FORM_KS,
            ),
            (
                2241,
                2560,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
            ),
        ),
        10: (
            (41, 80, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _FORM_KUSADW),
            (81, 290, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | _FORM_KS),
            (
                321,
                400,
                _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | _FORM_KUSADW,
            ),
            (
                401,
                560,
                _FUSED_NOHIST_LATENCY
                | _KQ_UNROLL
                | dict(fused_v_conv_unmasked_store=False)
                | _FORM_KSSADW,
            ),
            (721, 800, _FUSED_NOHIST_BRANCHLESS_LATENCY | _FORM_KS),
            (
                801,
                1120,
                _FUSED_EARLY_HISTMATH
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
                | _PTXAS_O2,
            ),
            (
                2401,
                2560,
                _FUSED_EARLY_HISTMATH
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_PINGPONG_OFF
                | dict(fused_next_item_tap_l2_prefetch=False),
            ),
            (
                8961,
                _UNBOUNDED,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
                | _PTXAS_O2,
            ),
        ),
    },
    8: {
        80: (
            (241, 280, _FUSED_NOHIST_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF),
            (
                1041,
                1120,
                _FUSED_EARLY_NOHIST
                | _FUSED_BRANCHLESS_INV
                | _KQ_UNROLL
                | dict(fused_k_ring_store_after_inverse=True),
            ),
            (
                1121,
                2560,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_v_conv_unmasked_store=False),
            ),
            (
                2561,
                2880,
                _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_v_conv_unmasked_store=False),
            ),
            (
                35841,
                _UNBOUNDED,
                _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_k_ring_store_after_inverse=False),
            ),
        ),
        40: (
            (481, 560, _FUSED_NOHIST_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | _FORM_KUSADW),
            (561, 640, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (961, 1080, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | _KQ_UNROLL),
            (
                2241,
                9280,
                _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_v_conv_unmasked_store=False),
            ),
        ),
        20: (
            (261, 280, _FUSED_NOHIST_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | _FORM_KSSADW),
            (581, 640, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (
                1121,
                2240,
                _FUSED_EARLY_HISTMATH
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_state_evict_first="waves", fused_v_conv_unmasked_store=False),
            ),
            (
                4481,
                5760,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | dict(fused_k_ring_store_after_inverse=False, fused_v_conv_unmasked_store=False),
            ),
        ),
        10: (
            (401, 480, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (1121, 1200, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (
                1201,
                _UNBOUNDED,
                _FUSED_EARLY_HISTMATH
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_state_evict_first="waves", fused_v_conv_unmasked_store=False),
            ),
        ),
    },
}

# ======================================================================================================== B300
# B300 (sm_103): separate rows shared by every H (B * H <= max_items).
_B300_SEP_T124 = (
    Row(80, _CONV_STATIC_CODEGEN, _GDP_COL_INV_EF),
    Row(560, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(640, _CONV_NOHINT_EARLY_TAPS_STATIC, _GDP_COL_INV_EF),
    Row(1200, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(2000, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(4640, dict(l2_store_hints=True, static_shape=True), _GDP_COL_INV_EF),
    Row(_UNBOUNDED, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
)
_B300_SEP_T3 = (
    Row(80, _CONV_STATIC_CODEGEN, _GDP_COL_INV_EF),
    Row(560, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(640, dict(l2_store_hints=True, static_shape=True), _GDP_COL_INV_EF),
    Row(960, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(1120, dict(l2_store_hints=True, static_shape=True), _GDP_COL_INV_EF),
    Row(1200, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(1280, dict(l2_store_hints=True, static_shape=True), _GDP_COL_INV_EF),
    Row(1920, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(4320, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF),
    Row(12800, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(
        17920,
        dict(
            _CONV_EARLY_TAPS,
            codegen_options=_CODEGEN_NO_UNSIGNED_MOD,
            conv_state_store_hint="none",
            l2_prefetch_ahead=592,
        ),
        _GDP_COL_INV_BRANCHLESS,
    ),
    Row(
        _UNBOUNDED,
        dict(_CONV_EARLY_TAPS, conv_state_store_hint="none", l2_prefetch_ahead=592),
        _GDP_COL_INV_EF,
    ),
)
_B300_SEP_T567 = (
    Row(640, _CONV_EARLY_TAPS, _GDP_COL_INV),
    Row(720, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV),
    Row(1280, _CONV_EARLY_TAPS_VEC4, _GDP_COL_INV),
    Row(5040, _CONV_SMEM_NOHINT, _GDP_COL_INV),
    Row(15200, dict(l2_store_hints=True), _GDP_COL_INV),
    Row(_UNBOUNDED, _CONV_EARLY_TAPS, _GDP_COL_INV),
)
_B300_SEP_T8 = (
    Row(640, _CONV_EARLY_TAPS, _GDP_ROW_INVERSE),
    Row(720, _CONV_EARLY_TAPS_PREFETCH, _GDP_ROW_INVERSE),
    Row(1280, _CONV_EARLY_TAPS_VEC4, _GDP_COL_INV_EF),
    Row(5040, _CONV_SMEM_NOHINT, _GDP_COL_INV_EF),
    Row(15200, dict(l2_store_hints=True), _GDP_COL_INV_EF),
    Row(_UNBOUNDED, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
)
_B300_SEPARATE = {
    1: _B300_SEP_T124,
    2: _B300_SEP_T124,
    3: _B300_SEP_T3,
    4: _B300_SEP_T124,
    5: _B300_SEP_T567,
    6: _B300_SEP_T567,
    7: _B300_SEP_T567,
    8: _B300_SEP_T8,
}
# T -> H -> ((first item, Row), ...): an H's own rows, ahead of the shared ones at their items (an override
# covers part of the item axis, so it carries its first item).
_B300_SEPARATE_BY_H = {
    3: {
        80: (
            (1761, Row(1920, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF)),
            (3841, Row(4320, _CONV_EARLY_TAPS, _GDP_COL_INV_EF)),
        ),
        20: (
            (1121, Row(1200, dict(l2_store_hints=True, static_shape=True), _GDP_COL_INV_EF)),
            (
                1761,
                Row(3200, dict(_CONV_EARLY_TAPS_PREFETCH, token_chain_group=1), _GDP_COL_INV_EF),
            ),
        ),
        10: (
            (
                1121,
                Row(1280, dict(_CONV_EARLY_TAPS_PREFETCH, token_chain_group=1), _GDP_COL_INV_EF),
            ),
            (1761, Row(2560, dict(l2_store_hints=True, static_shape=True), _GDP_COL_INV_EF)),
            (
                3361,
                Row(
                    3520,
                    dict(
                        l2_store_hints=True,
                        l2_prefetch_ahead=296,
                        static_shape=True,
                        taps_before_pdl_wait=True,
                    ),
                    _GDP_COL_INV_EF,
                ),
            ),
            (
                3521,
                Row(
                    4320,
                    dict(l2_store_hints=True, l2_prefetch_ahead=296, static_shape=True),
                    _GDP_COL_INV_EF,
                ),
            ),
        ),
    },
}
# B300 (sm_103): fused item ranges shared by every H, T -> ((lo, hi), ...).
_B300_FUSED_ITEMS = {
    1: ((1, _UNBOUNDED),),
    2: ((1, _UNBOUNDED),),
    3: ((1, 1200), (1281, 1760), (4321, _UNBOUNDED)),
    4: ((1, _UNBOUNDED),),
    5: ((1, _UNBOUNDED),),
    6: ((1, _UNBOUNDED),),
    7: ((1, _UNBOUNDED),),
    8: ((1, _UNBOUNDED),),
}
# T -> H -> ((lo, hi, fused), ...): an H's own fused / separate decision at those items.
_B300_FUSED_ITEMS_BY_H = {
    3: {
        80: ((4321, 7040, False),),
        40: ((1761, 1920, True), (3521, 4320, True)),
        20: ((581, 640, False), (961, 1200, False), (3201, 4320, True)),
        10: ((561, 640, False), (1041, 1200, False), (2561, 3360, True)),
    },
}
# B300 (sm_103): fused knob sets shared by every H, T -> ((lo, hi, knobs), ...) over every item count.
_B300_FUSED_KNOBS = {
    1: (
        (
            1,
            560,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_first_item_early=False, fused_v_conv_32_lanes=False),
        ),
        (561, 960, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
        (
            961,
            1920,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(
                fused_kq_conv_unmasked_full_window=False,
                fused_state_evict_first="waves",
                fused_first_item_early=False,
            ),
        ),
        (
            1921,
            _UNBOUNDED,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_state_evict_first="waves"),
        ),
    ),
    2: (
        (
            1,
            120,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_first_item_early=False, fused_v_conv_32_lanes=False),
        ),
        (
            121,
            200,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_first_item_early=False),
        ),
        (
            201,
            240,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_kq_conv_unmasked_full_window=True),
        ),
        (241, 480, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
        (
            481,
            _UNBOUNDED,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(
                fused_kq_conv_unmasked_full_window=False,
                fused_state_evict_first="waves",
                fused_first_item_early=False,
            ),
        ),
    ),
    3: (
        (
            1,
            1240,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_kq_conv_unmasked_full_window=True),
        ),
        (
            1241,
            2240,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_kq_conv_unmasked_full_window=True, fused_v_conv_unmasked_store=False),
        ),
        (
            2241,
            5280,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_kq_conv_unmasked_full_window=True, fused_state_evict_first="waves"),
        ),
        (
            5281,
            _UNBOUNDED,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_kq_conv_unmasked_full_window=True),
        ),
    ),
    4: (
        (1, 280, _FUSED_EARLY_NOHIST_MATHTAB),
        (281, 360, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_v_conv_32_lanes=False)),
        (361, 580, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
        (
            581,
            640,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(
                fused_state_evict_first="waves",
                fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False,
            ),
        ),
        (
            641,
            1080,
            _FUSED_EARLY_NOHIST
            | _FUSED_BRANCHLESS_INV
            | dict(fused_unified_history_staging=False)
            | _PTXAS_O2,
        ),
        (
            1081,
            1120,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | dict(fused_next_item_tap_l2_prefetch=False)
            | _PTXAS_O2,
        ),
        (
            1121,
            5120,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(
                fused_state_evict_first="waves",
                fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False,
            ),
        ),
        (
            5121,
            8960,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_state_evict_first="waves"),
        ),
        (
            8961,
            _UNBOUNDED,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_PINGPONG_OFF
            | dict(
                fused_state_evict_first="waves",
                fused_gate_tables_on_math_warp=True,
                fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False,
            ),
        ),
    ),
    5: (
        (
            1,
            60,
            _FUSED_EARLY_HISTMATH
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_v_conv_32_lanes=False),
        ),
        (61, 280, _FUSED_EARLY_NOHIST),
        (281, 600, _FUSED_NOHIST_BRANCHLESS_LATENCY),
        (
            601,
            640,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_PINGPONG_OFF
            | dict(
                fused_state_evict_first="waves",
                fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False,
            ),
        ),
        (641, 760, _FUSED_NOHIST_BRANCHLESS_LATENCY | _PTXAS_O2),
        (
            761,
            1200,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_next_item_tap_l2_prefetch=False),
        ),
        (
            1201,
            _UNBOUNDED,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_PINGPONG_OFF
            | dict(
                fused_state_evict_first="waves",
                fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False,
            ),
        ),
    ),
    6: (
        (1, 10, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | _KQ_PINGPONG_OFF),
        (11, 80, _FUSED_EARLY_NOHIST | _KQ_PINGPONG_OFF),
        (81, 400, _FUSED_NOHIST_LATENCY),
        (401, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF),
        (
            561,
            840,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_PINGPONG_OFF
            | dict(
                fused_state_evict_first="waves",
                fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False,
            ),
        ),
        (
            841,
            960,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | dict(fused_next_item_tap_l2_prefetch=False),
        ),
        (
            961,
            1040,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
        ),
        (
            1041,
            1200,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | dict(fused_next_item_tap_l2_prefetch=False),
        ),
        (
            1201,
            3200,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
        ),
        (
            3201,
            4320,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_PINGPONG_OFF
            | dict(
                fused_state_evict_first="waves",
                fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False,
            ),
        ),
        (
            4321,
            _UNBOUNDED,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_first_item_early=False),
        ),
    ),
    7: (
        (1, 40, _FUSED_EARLY_NOHIST | _KQ_UNROLL),
        (41, 560, _FUSED_NOHIST_LATENCY | _KQ_UNROLL),
        (
            561,
            960,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF,
        ),
        (
            961,
            1280,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | dict(fused_next_item_tap_l2_prefetch=False),
        ),
        (
            1281,
            2560,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF
            | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
        ),
        (
            2561,
            5760,
            _FUSED_EARLY_NOHIST_MATHTAB
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | _KQ_UNROLL
            | _KQ_PINGPONG_OFF,
        ),
        (
            5761,
            _UNBOUNDED,
            _FUSED_NOHIST_BRANCHLESS_LATENCY
            | _KQ_UNROLL
            | dict(fused_unified_history_staging=False),
        ),
    ),
    8: (
        (1, 80, _FUSED_NOHIST_LATENCY | _KQ_PINGPONG_OFF),
        (81, 480, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _PTXAS_O2),
        (481, 1160, _FUSED_NOHIST_BRANCHLESS_LATENCY),
        (
            1161,
            4320,
            _FUSED_EARLY
            | _FUSED_BRANCHLESS_INV
            | _FUSED_LATENCY_STACK
            | dict(fused_state_evict_first="waves"),
        ),
        (4321, 7680, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_u_pad_constant_copy=False)),
        (7681, _UNBOUNDED, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_first_item_early=False)),
    ),
}
# T -> H -> ((lo, hi, knobs), ...): an H's own knob sets, ahead of the shared ones at their items.
_B300_FUSED_KNOBS_BY_H = {
    1: {
        80: (
            (961, 2080, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (
                2561,
                20480,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_state_evict_first="waves", fused_first_item_early=False),
            ),
        ),
        40: (
            (
                961,
                12800,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_state_evict_first="waves", fused_first_item_early=False),
            ),
        ),
        20: (
            (181, 240, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (
                241,
                280,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_first_item_early=False),
            ),
            (
                301,
                640,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_first_item_early=False),
            ),
            (
                641,
                960,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_kq_conv_unmasked_full_window=False,
                    fused_state_evict_first="waves",
                    fused_first_item_early=False,
                ),
            ),
        ),
        10: (
            (151, 280, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (
                281,
                560,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_first_item_early=False),
            ),
            (
                561,
                960,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_kq_conv_unmasked_full_window=False,
                    fused_state_evict_first="waves",
                    fused_first_item_early=False,
                ),
            ),
        ),
    },
    2: {
        80: (
            (
                81,
                240,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_first_item_early=False),
            ),
            (401, 560, _FUSED_NOHIST_LATENCY),
            (
                10881,
                _UNBOUNDED,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_kq_conv_unmasked_full_window=False, fused_k_ring_store_after_inverse=False
                ),
            ),
        ),
        40: (
            (
                481,
                560,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_first_item_early=False, fused_v_conv_32_lanes=False),
            ),
            (561, 600, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
        ),
        20: (
            (
                121,
                140,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_first_item_early=False, fused_v_conv_32_lanes=False),
            ),
            (141, 240, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (
                401,
                460,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_first_item_early=False),
            ),
            (
                461,
                480,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_kq_conv_unmasked_full_window=False,
                    fused_state_evict_first="waves",
                    fused_first_item_early=False,
                ),
            ),
        ),
        10: (
            (
                151,
                200,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True),
            ),
            (
                241,
                400,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False),
            ),
            (
                401,
                480,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_first_item_early=False, fused_v_conv_32_lanes=False),
            ),
        ),
    },
    3: {
        80: (
            (
                1041,
                1120,
                _FUSED_EARLY_NOHIST
                | _FUSED_BRANCHLESS_INV
                | dict(fused_kq_conv_unmasked_full_window=True),
            ),
            (
                1441,
                1760,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True),
            ),
        ),
        40: (
            (
                3521,
                5280,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True),
            ),
        ),
        20: (
            (
                561,
                580,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False),
            ),
            (
                1241,
                1600,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True),
            ),
            (
                1601,
                1760,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True),
            ),
            (
                5281,
                7680,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True, fused_state_evict_first="waves"),
            ),
        ),
        10: (
            (
                321,
                570,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False),
            ),
            (
                3921,
                5280,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_unmasked_full_window=True),
            ),
        ),
    },
    4: {
        80: (
            (1, 160, _FUSED_EARLY_NOHIST_MATHTAB | dict(fused_first_item_early=False)),
            (241, 360, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (401, 960, _FUSED_NOHIST_BRANCHLESS_LATENCY | _PTXAS_O2),
            (
                1081,
                1120,
                _FUSED_EARLY_NOHIST
                | _FUSED_BRANCHLESS_INV
                | dict(fused_unified_history_staging=False)
                | _PTXAS_O2,
            ),
            (
                1121,
                1280,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | dict(fused_unified_history_staging=False)
                | _PTXAS_O2,
            ),
            (
                1281,
                5120,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_state_evict_first="waves",
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                )
                | _PTXAS_O2,
            ),
            (
                8961,
                _UNBOUNDED,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_pingpong=True),
            ),
        ),
        40: (
            (281, 360, _FUSED_EARLY_NOHIST_MATHTAB),
            (
                561,
                600,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_PINGPONG_OFF
                | dict(
                    fused_state_evict_first="waves",
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                ),
            ),
            (
                601,
                640,
                _FUSED_EARLY_NOHIST
                | _FUSED_BRANCHLESS_INV
                | dict(fused_unified_history_staging=False)
                | _PTXAS_O2,
            ),
            (
                681,
                960,
                _FUSED_EARLY_NOHIST
                | _FUSED_BRANCHLESS_INV
                | dict(fused_next_item_tap_l2_prefetch=True, fused_unified_history_staging=False)
                | _PTXAS_O2,
            ),
            (
                1081,
                1160,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_next_item_tap_l2_prefetch=False),
            ),
            (
                1161,
                5120,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_state_evict_first="waves",
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                )
                | _PTXAS_O2,
            ),
            (
                8961,
                _UNBOUNDED,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_kq_conv_pingpong=True),
            ),
        ),
        20: (
            (361, 580, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_v_conv_32_lanes=False)),
            (
                641,
                1080,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | dict(fused_next_item_tap_l2_prefetch=False)
                | _PTXAS_O2,
            ),
            (
                4641,
                8960,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_PINGPONG_OFF
                | dict(
                    fused_state_evict_first="waves",
                    fused_gate_tables_on_math_warp=True,
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                ),
            ),
        ),
        10: (
            (1, 30, _FUSED_EARLY_NOHIST_MATHTAB | dict(fused_conv_weight_lane_offset=True)),
            (
                321,
                560,
                _FUSED_EARLY_HISTMATH
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_first_item_early=False, fused_unified_history_staging=False),
            ),
            (
                561,
                580,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_state_evict_first="waves",
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                )
                | _PTXAS_O2,
            ),
            (
                581,
                640,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_state_evict_first="waves",
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                )
                | _PTXAS_O2,
            ),
            (
                801,
                960,
                _FUSED_EARLY_NOHIST
                | _FUSED_BRANCHLESS_INV
                | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False)
                | _PTXAS_O2,
            ),
            (
                961,
                1080,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | dict(fused_next_item_tap_l2_prefetch=False)
                | _PTXAS_O2,
            ),
            (
                1121,
                3840,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(
                    fused_state_evict_first="waves",
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                )
                | _PTXAS_O2,
            ),
            (
                3841,
                8960,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_PINGPONG_OFF
                | dict(
                    fused_state_evict_first="waves",
                    fused_gate_tables_on_math_warp=True,
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                ),
            ),
        ),
    },
    5: {
        80: (
            (1, 60, _FUSED_EARLY_NOHIST),
            (161, 240, _FUSED_EARLY_NOHIST_MATHTAB),
            (241, 800, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (
                801,
                960,
                _FUSED_EARLY_NOHIST
                | _FUSED_BRANCHLESS_INV
                | dict(fused_unified_history_staging=False),
            ),
            (
                961,
                1200,
                _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_next_item_tap_l2_prefetch=False),
            ),
            (
                1521,
                1760,
                _FUSED_EARLY_NOHIST
                | _FUSED_BRANCHLESS_INV
                | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False),
            ),
        ),
        40: (
            (41, 60, _FUSED_EARLY_NOHIST),
            (281, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _PTXAS_O2),
            (
                561,
                600,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_PINGPONG_OFF
                | dict(
                    fused_state_evict_first="waves",
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                ),
            ),
            (
                1201,
                2560,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False),
            ),
        ),
        20: (
            (241, 300, _FUSED_NOHIST_LATENCY),
            (
                601,
                760,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_next_item_tap_l2_prefetch=False),
            ),
            (
                1121,
                1200,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_PINGPONG_OFF
                | dict(
                    fused_state_evict_first="waves",
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                ),
            ),
        ),
        10: (
            (61, 140, _FUSED_EARLY_NOHIST_MATHTAB),
            (141, 290, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_v_conv_32_lanes=False)),
            (291, 320, _FUSED_NOHIST_LATENCY),
            (
                321,
                560,
                _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _PTXAS_O2,
            ),
            (
                561,
                720,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_PINGPONG_OFF
                | dict(
                    fused_state_evict_first="waves",
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                ),
            ),
            (
                721,
                760,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_next_item_tap_l2_prefetch=False),
            ),
        ),
    },
    6: {
        80: (
            (1, 10, _FUSED_EARLY_NOHIST | _KQ_PINGPONG_OFF),
            (
                161,
                960,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF,
            ),
            (
                961,
                1120,
                _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_next_item_tap_l2_prefetch=False),
            ),
            (1121, 1920, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF),
            (
                1921,
                7680,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_PINGPONG_OFF
                | dict(
                    fused_state_evict_first="waves",
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                ),
            ),
        ),
        40: (
            (1, 10, _FUSED_EARLY_NOHIST | _KQ_PINGPONG_OFF),
            (321, 400, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (
                641,
                840,
                _FUSED_NOHIST_LATENCY
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False),
            ),
            (
                961,
                1280,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | dict(fused_next_item_tap_l2_prefetch=False),
            ),
            (
                1281,
                2560,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
            ),
            (
                2561,
                3840,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves"),
            ),
            (
                3841,
                4320,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_first_item_early=False),
            ),
        ),
        20: (
            (11, 100, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | _KQ_PINGPONG_OFF),
            (101, 160, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (161, 580, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF),
            (
                581,
                640,
                _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF,
            ),
            (
                641,
                840,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | dict(fused_next_item_tap_l2_prefetch=False),
            ),
            (
                1041,
                1200,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
            ),
        ),
        10: (
            (
                11,
                30,
                _FUSED_EARLY_HISTMATH
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_v_conv_32_lanes=False),
            ),
            (31, 80, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | _KQ_PINGPONG_OFF),
            (241, 320, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (
                321,
                400,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | dict(fused_next_item_tap_l2_prefetch=False),
            ),
            (
                641,
                960,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
            ),
            (
                3201,
                4000,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
            ),
            (
                4001,
                _UNBOUNDED,
                _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK,
            ),
        ),
    },
    7: {
        80: (
            (1, 160, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (
                161,
                240,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF,
            ),
            (241, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _PTXAS_O2),
            (
                961,
                2000,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF,
            ),
            (
                2001,
                2160,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves"),
            ),
            (
                2161,
                2320,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
            ),
            (
                2321,
                2560,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | dict(fused_state_evict_first="waves", fused_unified_history_staging=False),
            ),
            (
                2561,
                5760,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | dict(fused_unified_history_staging=False),
            ),
            (
                25601,
                35840,
                _FUSED_NOHIST_LATENCY
                | _KQ_UNROLL
                | dict(fused_first_item_early=False, fused_unified_history_staging=False),
            ),
            (
                35841,
                _UNBOUNDED,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | dict(
                    fused_first_item_early=False,
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                ),
            ),
        ),
        40: (
            (41, 80, _FUSED_EARLY_NOHIST | _KQ_UNROLL),
            (81, 160, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (161, 240, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF),
            (241, 400, _FUSED_NOHIST_LATENCY | _KQ_UNROLL | _PTXAS_O2),
            (401, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL),
            (
                561,
                600,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_PINGPONG_OFF
                | dict(
                    fused_state_evict_first="waves",
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                ),
            ),
            (601, 680, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL),
            (
                1081,
                1920,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_next_item_tap_l2_prefetch=False),
            ),
            (
                1921,
                3520,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves"),
            ),
            (
                3521,
                5760,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | dict(fused_unified_history_staging=False),
            ),
        ),
        20: (
            (561, 580, _FUSED_NOHIST_LATENCY | _KQ_UNROLL),
            (
                581,
                640,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False)
                | _PTXAS_O2,
            ),
            (
                5761,
                8640,
                _FUSED_NOHIST_LATENCY
                | _KQ_UNROLL
                | dict(fused_first_item_early=False, fused_unified_history_staging=False),
            ),
        ),
        10: (
            (21, 40, _FUSED_NOHIST_LATENCY | _KQ_UNROLL),
            (221, 240, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _PTXAS_O2),
            (
                641,
                1280,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False),
            ),
            (
                5761,
                _UNBOUNDED,
                _FUSED_EARLY_NOHIST_MATHTAB
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF,
            ),
        ),
    },
    8: {
        80: (
            (81, 160, _FUSED_NOHIST_LATENCY | _KQ_PINGPONG_OFF),
            (
                561,
                720,
                _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | _PTXAS_O2,
            ),
            (
                721,
                880,
                _FUSED_NOHIST_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_next_item_tap_l2_prefetch=False)
                | _PTXAS_O2,
            ),
            (
                1121,
                1160,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_state_evict_first="waves"),
            ),
            (3841, 4320, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_u_pad_constant_copy=False)),
        ),
        40: (
            (81, 240, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | _PTXAS_O2),
            (
                401,
                560,
                _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | _PTXAS_O2,
            ),
            (
                561,
                600,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | _KQ_PINGPONG_OFF
                | dict(
                    fused_state_evict_first="waves",
                    fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False,
                ),
            ),
            (601, 720, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _PTXAS_O2),
            (4161, 7680, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_first_item_early=False)),
        ),
        20: (
            (41, 80, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _PTXAS_O2),
            (
                481,
                640,
                _FUSED_NOHIST_BRANCHLESS_LATENCY
                | _KQ_UNROLL
                | _KQ_PINGPONG_OFF
                | dict(fused_unified_history_staging=False)
                | _PTXAS_O2,
            ),
            (
                1121,
                1160,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_state_evict_first="waves"),
            ),
            (
                7681,
                _UNBOUNDED,
                _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_u_pad_constant_copy=False),
            ),
        ),
        10: (
            (1, 80, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _PTXAS_O2),
            (401, 480, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (
                561,
                640,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_state_evict_first="waves"),
            ),
            (1161, 1280, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (
                4321,
                _UNBOUNDED,
                _FUSED_EARLY
                | _FUSED_BRANCHLESS_INV
                | _FUSED_LATENCY_STACK
                | dict(fused_state_evict_first="waves"),
            ),
        ),
    },
}

# ================================================================================================ per architecture
# Tuned with the op owning the whole GPU (see the module docstring, "Tuning setup").
SEPARATE_ROWS = {"sm_100": _B200_SEPARATE, "sm_103": _B300_SEPARATE}
SEPARATE_ROWS_BY_H = {"sm_100": _B200_SEPARATE_BY_H, "sm_103": _B300_SEPARATE_BY_H}
FUSED_ITEMS_BY_ARCH = {"sm_100": _B200_FUSED_ITEMS, "sm_103": _B300_FUSED_ITEMS}
FUSED_ITEMS_BY_H = {"sm_100": _B200_FUSED_ITEMS_BY_H, "sm_103": _B300_FUSED_ITEMS_BY_H}
FUSED_KNOBS_BY_ARCH = {"sm_100": _B200_FUSED_KNOBS, "sm_103": _B300_FUSED_KNOBS}
FUSED_KNOBS_BY_H = {"sm_100": _B200_FUSED_KNOBS_BY_H, "sm_103": _B300_FUSED_KNOBS_BY_H}

# A history layout listed here replaces an architecture's fused entries of a T (shared and per-H): on B200 at T8 the
# canonical layout's wrap costs move the fused / separate edges.
FUSED_ITEMS_LAYOUT = {
    "canonical": {"sm_100": {8: ((1, 2240), (25601, _UNBOUNDED))}},
}
FUSED_KNOBS_LAYOUT = {
    "canonical": {
        "sm_100": {
            8: (
                (1, 240, _FUSED_NOHIST_BRANCHLESS_LATENCY),
                (241, 400, _FUSED_NOHIST_LATENCY),
                (401, 580, _FUSED_NOHIST_BRANCHLESS_LATENCY),
                (581, 680, _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
                (681, 920, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
                (921, 1160, _FUSED_NOHIST_LATENCY),
                (1161, 16400, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
                (16401, _UNBOUNDED, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            )
        }
    },
}


# ---------------------------------------------------------------------------------------------- gated norm placement
# Norm-on tables (gated_norm only; norm-off calls never read them). A norm-on call starts from the norm-off decision
# at its exact (arch, T, H, items); the rows only add to it. Per arch, T and H (GATED_NORM_HEADS, nearest on a log
# scale), rows (lo, hi, placement if fused, placement if separate, family override, fused knob delta, separate delta)
# over items = B * H, first match wins:
#   placement       "standalone" (gated_norm.GatedNormKernel, PDL dependent) or an epilogue (gated_norm.EPILOGUE_IMPLS)
#   override        None (the norm-off family) or True / False
#   knob delta      None or {knob: value} over the norm-off fused knobs
#   separate delta  None or {"conv": {...}, "gdp": {...}} over the norm-off separate row
# Every placement writes the same bytes, so the tables trade speed only. Rows are measured per arch (the module
# docstring's tuning setup); bounds lie at geometric midpoints between measured item counts.
# fused_ptxas_o2 (fused.FusedConvGdpKernel; ptxas -O2 for the fused compile) is on where a CuTe DSL 4.8 register spill
# makes the -O3 build slower than -O2, per the B200 and B300 timing studies (B200: >= 1 % at both ends of the fused
# range, or at one end with -O2 not slower at the others; B300: -O2 faster by >= 1 % and >= 2 SE at both ends of the
# knob set's B range, or at one end with -O2 not slower at the other): in the norm-off knob sets marked _PTXAS_O2
# (sm_100: T7; sm_103: T4, T5, T7, T8) and in the norm-on rows below whose knob delta sets it (sm_100: T4, T5, T7;
# sm_103: T4, T7). Norm-on rows give fused_ptxas_o2 False where the study found no such win (or did not time the
# norm-on knob set) at items whose norm-off knob set has it on.
# sm_100, 12-15 (DSL 4.8, flush parity always on): 54 rows dropped fused_ptxas_o2 for an -O3 source form (pairwise
# protocol-A timing, base + one arm, 12 seed sets: the form at most 1 % slower than -O2 at every timed cell of the row,
# rows within 0.5-1 % confirmed by a second run). K: T5 on H80 641-880; KS: T7 off shared 8961+, T7 off H20 1441-1760,
# T7 off H40 1921-2400, T7 off H40 5121-8960, T7 on H20 3521+, T7 on H40 5121+, T7 on H80 5121+, T7 off H80 2001-2400,
# T5 on H40 1281-4480, T5 on H80 1281-1760, T7 on H20 1601-1760, T7 on H80 1601-1680, T7 on H80 161-240; KSG2SAQM: T5 on
# H40 721-760; KSSADW: T7 off H10 401-560, T7 off H40 841-880, T7 off shared 2561-8960, T7 on H6 321-400, T7 on H10
# 401-560, T7 off H20 561-580, T8 off H20 261-280, T5 on H10 241-640, T7 on H10 81-320; KU: T7 on H80 1681-1760; KUSADW:
# T7 off H80 241-560, T7 off shared 281-400, T7 off shared 401-560, T7 on H6 193-320, T7 on H10 321-400, T7 on H10
# 1201-1280, T7 on H10 1521-1600, T7 on H10 1681-1760, T7 on H20 41-60, T7 on H40 1-200, T7 on H40 201-240, T7 on H40
# 1241-1280, T7 on H80 1201-1600, T7 off H10 41-80, T7 off H10 321-400, T7 off H40 161-280, T8 off H40 481-560, T7 on H6
# 41-48, T7 on H6 49-80, T7 on H6 81-186, T7 on H6 187-192, T7 on H10 71-80, T7 on H80 1-160; QM: T4 off H10 561-640;
# _FORM_KIS2DHRW: T7 on H6 721-800; _FORM_KSS2DHRW: T8 on H40 961-1080, T8 on H80 1041-1120; _FORM_KWS1DHRW: T7 on H20
# 61-80; _FORM_KWS2DHRWQ: T7 on H10 561-640. The other -O2 rows keep it (their best -O3 form was more than 1 % slower at
# a timed cell).
# Rechecked 12-15 with B at run time (the final kernels; both ends of each row changed since the pushed tables, DSL 4.8
# and 4.9, vs the pushed plan and the -O2 plan): back on -O2 (the -O3 form > 1 % slower at an end): T7 on H6 7-12,
# 13-40, 1489-2560; T7 on H10 11-20, 21-30, 31-40; T7 on H20 1121-1280. Back to the pushed knob set (the new forms
# > 0.5 % slower at an end): T5 on H40 481-600, T7 on H20 1-20, T8 off H20 581-640, T8 on H6 401-720, T8 on H10 401-560,
# T8 on H20 621-640, T8 on H40 121-160, T8 on H80 481-1040.
# T4 on H6 / H10 561-640 now set -O2 (their norm-off row dropped it for the QM form): with B at run time the
# norm-on -O3 build spills (STL 3 / LDL 2) and -O2 times faster (4.8: 4.8 % at B64 H10 and B106 H6, 2.1 % at B94 H6).
# Why fused_ptxas_o2: we tuned these tables against CuTe DSL 4.6. On 4.8 some cells got slower because of new
# register spills in the fused kernel. Compiling it with ptxas -O2 removes those spills and recovers the time at
# these cells, but it is slower elsewhere, so it is on only here. A stopgap until we optimize directly against 4.8.
# sm_100 (B200).
GATED_NORM_TABLE_SM100 = {
    1: {
        6: (
            (
                1,
                144,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (145, 720, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                721,
                _UNBOUNDED,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
        ),
        10: (
            (
                1,
                120,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (121, 1200, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1201,
                3520,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
            (3521, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        20: (
            (
                1,
                160,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (161, 1120, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1121,
                1600,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
            (1601, 4960, "epilogue_smem_rows", "epilogue_smem_rows", False, None, None),
            (4961, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        24: (
            (
                1,
                144,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (145, 1344, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1345,
                1536,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
            (1537, 4992, "epilogue_smem_rows", "epilogue_smem_rows", False, None, None),
            (4993, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        40: (
            (
                1,
                160,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (161, 1240, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1241,
                1600,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
            (1601, 5120, "epilogue_smem_rows", "epilogue_smem_rows", False, None, None),
            (5121, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        80: (
            (
                1,
                240,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (241, 880, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                881,
                2560,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
            (
                2561,
                3200,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                False,
                None,
                {"conv": {"input_staging": "regs"}},
            ),
            (3201, 5120, "epilogue_smem_rows", "epilogue_smem_rows", False, None, None),
            (
                5121,
                10240,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                None,
                {"conv": {"l2_prefetch_ahead": 0, "min_blocks": 4}},
            ),
            (10241, 15360, "standalone", "epilogue_smem_rows", None, None, None),
            (
                15361,
                _UNBOUNDED,
                "standalone",
                "standalone",
                None,
                None,
                {"conv": {"min_blocks": 4}},
            ),
        ),
    },
    2: {
        6: (
            (
                1,
                144,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_first_item_early": False, "fused_v_weights_wait_late": False},
                None,
            ),
            (145, 1248, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1249,
                1344,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (
                1345,
                1536,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                False,
                None,
                {"conv": {"input_staging": "regs"}},
            ),
            (1537, 2208, "epilogue_smem_rows", "epilogue_smem_rows", False, None, None),
            (
                2209,
                _UNBOUNDED,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                False,
                None,
                {
                    "conv": {
                        "codegen_options": (
                            "hoisted_path",
                            "unsigned_ring_mod",
                            "incremental_row_addr",
                        )
                    }
                },
            ),
        ),
        10: (
            (
                1,
                60,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (61, 2880, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (2881, 3680, "epilogue_smem_rows", "epilogue_smem_rows", False, None, None),
            (
                3681,
                3840,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                False,
                None,
                {
                    "conv": {
                        "codegen_options": (
                            "hoisted_path",
                            "unsigned_ring_mod",
                            "incremental_row_addr",
                        )
                    }
                },
            ),
            (3841, 4000, "standalone", "epilogue_smem_rows", None, None, None),
            (
                4001,
                4160,
                "standalone",
                "epilogue_smem_rows",
                False,
                None,
                {
                    "conv": {
                        "codegen_options": (
                            "hoisted_path",
                            "unsigned_ring_mod",
                            "incremental_row_addr",
                        )
                    }
                },
            ),
            (4161, 4320, "standalone", "epilogue_smem_rows", False, None, None),
            (4321, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        20: (
            (
                1,
                80,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_first_item_early": False} | _FORM_WL,
                None,
            ),
            (81, 2880, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                2881,
                4640,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                False,
                None,
                {
                    "conv": {
                        "codegen_options": (
                            "hoisted_path",
                            "unsigned_ring_mod",
                            "incremental_row_addr",
                        )
                    }
                },
            ),
            (4641, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        24: (
            (
                1,
                144,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (145, 744, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                745,
                768,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (769, 960, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                961,
                1152,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (1153, _UNBOUNDED, "epilogue_smem_rows", "epilogue_smem_rows", False, None, None),
        ),
        40: (
            (1, 1240, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1241,
                1280,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (1281, 1600, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1601,
                1920,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": None},
                None,
            ),
            (1921, 4800, "epilogue_smem_rows", "epilogue_smem_rows", False, None, None),
            (
                4801,
                5120,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                False,
                None,
                {"conv": {"taps_before_pdl_wait": True}},
            ),
            (5121, 6720, "epilogue_smem_rows", "epilogue_smem_rows", False, None, None),
            (6721, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        80: (
            (1, 1200, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1201,
                1280,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": None},
                None,
            ),
            (1281, 2560, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (2561, 7680, "epilogue_smem_rows", "epilogue_smem_rows", False, None, None),
            (7681, 10240, "standalone", "epilogue_smem_rows", None, None, None),
            (10241, 10880, "standalone", "epilogue_smem_rows", True, None, None),
            (10881, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
    },
    3: {
        6: (
            (1, 138, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                139,
                144,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (145, 528, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                529,
                576,
                "epilogue_lanes",
                "epilogue_lanes",
                True,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (
                577,
                624,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                None,
                {"conv": {"l2_store_hints": False}},
            ),
            (
                625,
                960,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (961, 1008, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (1009, 1248, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (1249, 1296, "epilogue_smem_rows", "epilogue_smem_rows", False, None, None),
            (
                1297,
                1344,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                False,
                None,
                {"conv": {"l2_prefetch_ahead": 296, "channels_per_thread": 4, "min_blocks": 8}},
            ),
            (1345, _UNBOUNDED, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
        ),
        10: (
            (
                1,
                10,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unmasked_full_window": None},
                None,
            ),
            (11, 560, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                561,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                None,
                {"conv": {"conv_state_store_hint": "none"}},
            ),
            (641, 880, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                881,
                960,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always", "fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (961, 1280, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (
                1281,
                1360,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (
                1361,
                1440,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                None,
                {"conv": {"l2_prefetch_ahead": 296}},
            ),
            (1441, _UNBOUNDED, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
        ),
        20: (
            (1, 460, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                461,
                480,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (481, 540, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                541,
                560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "always",
                    "fused_first_item_early": False,
                    "fused_gate_tables_on_math_warp": False,
                },
                None,
            ),
            (
                561,
                580,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (581, 600, "epilogue_lanes", "epilogue_smem_rows", False, None, None),
            (601, 800, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (
                801,
                960,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (961, 1440, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1441,
                1600,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (1601, 3520, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (3521, _UNBOUNDED, "epilogue_lanes", "standalone", None, None, None),
        ),
        24: (
            (
                1,
                24,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
            (25, 120, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                121,
                144,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (145, 552, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                553,
                576,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (577, 768, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                769,
                960,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (961, 1152, "epilogue_smem_rows", "epilogue_lanes", True, None, None),
            (1153, 1344, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1345,
                1536,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (1537, 3456, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (3457, _UNBOUNDED, "epilogue_lanes", "standalone", None, None, None),
        ),
        40: (
            (
                1,
                40,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
            (41, 600, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                601,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (641, 960, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (961, 1200, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (1201, 3200, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (3201, 9920, "epilogue_smem_rows", "standalone", None, None, None),
            (
                9921,
                _UNBOUNDED,
                "epilogue_smem_rows",
                "standalone",
                None,
                None,
                {"conv": {"l2_prefetch_ahead": None}},
            ),
        ),
        80: (
            (
                1,
                80,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_prewait_history_max_waves": 0},
                None,
            ),
            (81, 240, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (241, 880, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                881,
                960,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_inverse_branchless_select": False},
                None,
            ),
            (961, 1200, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1201,
                1280,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                None,
                {"conv": {"token_chain_group": 4}},
            ),
            (1281, 2560, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (2561, 9600, "epilogue_lanes", "standalone", None, None, None),
            (
                9601,
                10240,
                "epilogue_lanes",
                "standalone",
                None,
                None,
                {"conv": {"l2_prefetch_ahead": 592}},
            ),
            (10241, _UNBOUNDED, "epilogue_lanes", "standalone", None, None, None),
        ),
    },
    4: {
        6: (
            (1, 138, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                139,
                144,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (145, 384, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                385,
                528,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (529, 560, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                561,
                640,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": True,
                    "fused_conv_row_mask": False,
                    "fused_kq_conv_unmasked_full_window": None,
                },
                None,
            ),
            (641, 912, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                913,
                960,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "always",
                    "fused_unified_history_staging": True,
                    "fused_next_item_tap_l2_prefetch": False,
                },
                None,
            ),
            (961, 1200, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (1201, 1488, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1489,
                _UNBOUNDED,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                None,
                {"conv": {"token_chain_group": 1}},
            ),
        ),
        10: (
            (1, 320, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                321,
                400,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (
                401,
                480,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (481, 560, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                561,
                640,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": True,
                    "fused_conv_row_mask": False,
                    "fused_kq_conv_unmasked_full_window": None,
                },
                None,
            ),
            (641, 880, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                881,
                960,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (
                961,
                1040,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                None,
                {"conv": {"min_blocks": 8}},
            ),
            (1041, _UNBOUNDED, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
        ),
        20: (
            (1, 440, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (441, 460, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                461,
                480,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
            (481, 960, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                961,
                1120,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (1121, 4160, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (4161, 6080, "epilogue_smem_rows", "standalone", None, None, None),
            (
                6081,
                6400,
                "epilogue_smem_rows",
                "standalone",
                None,
                None,
                {"conv": {"l2_prefetch_ahead": None}},
            ),
            (
                6401,
                _UNBOUNDED,
                "epilogue_smem_rows",
                "standalone",
                False,
                None,
                {
                    "conv": {
                        "codegen_options": (
                            "hoisted_path",
                            "unsigned_ring_mod",
                            "incremental_row_addr",
                        )
                    }
                },
            ),
        ),
        24: (
            (1, 480, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                481,
                504,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (505, 552, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                553,
                576,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_pingpong": True},
                None,
            ),
            (577, 768, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                769,
                960,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (961, 1344, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (1345, 1728, "epilogue_smem_rows", "epilogue_lanes", True, None, None),
            (1729, 2880, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                2881,
                3456,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                None,
                {"conv": {"token_chain_group": 1}},
            ),
            (3457, 5952, "epilogue_smem_rows", "standalone", None, None, None),
            (
                5953,
                6144,
                "epilogue_smem_rows",
                "standalone",
                None,
                None,
                {
                    "conv": {
                        "codegen_options": (
                            "hoisted_path",
                            "unsigned_ring_mod",
                            "incremental_row_addr",
                        )
                    }
                },
            ),
            (6145, _UNBOUNDED, "epilogue_smem_rows", "standalone", None, None, None),
        ),
        40: (
            (1, 120, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (121, 200, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (201, 480, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (481, 600, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                601,
                640,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {
                    "fused_kq_conv_unmasked_full_window": False,
                    "fused_next_item_tap_l2_prefetch": False,
                }
                | _FORM_WL,
                None,
            ),
            (641, 920, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                921,
                1120,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (1121, 1200, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (1201, 3840, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (3841, 12800, "epilogue_smem_rows", "standalone", None, None, None),
            (12801, _UNBOUNDED, "standalone", "standalone", None, None, None),
        ),
        80: (
            (
                1,
                160,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unmasked_full_window": False},
                None,
            ),
            (
                161,
                400,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
            (401, 480, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (481, 880, "epilogue_smem_rows", "epilogue_lanes", None, _FORM_WL, None),
            (
                881,
                960,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (961, 2560, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (2561, 3840, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (3841, 10240, "epilogue_smem_rows", "standalone", None, None, None),
            (10241, 15360, "standalone", "standalone", True, None, None),
            (15361, _UNBOUNDED, "standalone", "standalone", None, None, None),
        ),
    },
    5: {
        6: (
            (1, 90, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                91,
                96,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (97, 186, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                187,
                192,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_unified_history_staging": True},
                None,
            ),
            (193, 480, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                481,
                528,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (529, 576, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                577,
                624,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": True},
                None,
            ),
            (
                625,
                672,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always", "fused_kq_conv_pingpong": None},
                None,
            ),
            (
                673,
                720,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always", "fused_kq_conv_pingpong": True},
                None,
            ),
            (
                721,
                960,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (
                961,
                1008,
                "epilogue_smem_rows",
                "epilogue_lanes",
                False,
                None,
                {
                    "conv": {
                        "l2_prefetch_ahead": 592,
                        "codegen_options": (
                            "hoisted_path",
                            "state_rows_from_window",
                            "unsigned_ring_mod",
                        ),
                    }
                },
            ),
            (1009, _UNBOUNDED, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
        ),
        10: (
            (1, 230, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                231,
                240,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_pingpong": True},
                None,
            ),
            (
                241,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KSSADW,
                None,
            ),
            (
                641,
                720,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always", "fused_kq_conv_pingpong": None},
                None,
            ),
            (
                721,
                880,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (
                881,
                960,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "always",
                    "fused_conv_weight_lane_offset": False,
                    "fused_next_item_tap_l2_prefetch": False,
                    "fused_k_ring_store_after_inverse": False,
                    "fused_v_conv_unmasked_store": False,
                    "fused_u_pad_constant_copy": False,
                },
                None,
            ),
            (
                961,
                1040,
                "epilogue_smem_rows",
                "epilogue_lanes",
                False,
                None,
                {
                    "conv": {
                        "codegen_options": (
                            "hoisted_path",
                            "state_rows_from_window",
                            "unsigned_ring_mod",
                        )
                    }
                },
            ),
            (1041, _UNBOUNDED, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
        ),
        20: (
            (1, 140, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                141,
                160,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_unified_history_staging": False},
                None,
            ),
            (161, 580, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                581,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_v_weights_wait_late": False},
                None,
            ),
            (
                641,
                960,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (961, 1120, "epilogue_smem_rows", "epilogue_lanes", False, None, None),
            (1121, 4640, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (4641, 5120, "epilogue_smem_rows", "standalone", None, None, None),
            (5121, _UNBOUNDED, "standalone", "standalone", None, None, None),
        ),
        24: (
            (1, 120, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                121,
                144,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (145, 552, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                553,
                576,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (577, 648, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (
                649,
                672,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_inverse_branchless_select": False, "fused_ptxas_o2": True},
                None,
            ),
            (
                673,
                696,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always", "fused_kq_conv_pingpong": True},
                None,
            ),
            (697, 4224, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (4225, 5376, "epilogue_smem_rows", "standalone", None, None, None),
            (5377, _UNBOUNDED, "standalone", "standalone", None, None, None),
        ),
        40: (
            (1, 440, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                441,
                480,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_v_conv_32_lanes": True},
                None,
            ),
            (
                481,
                600,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_v_weights_wait_late": False},
                None,
            ),
            (
                601,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": True, "fused_kq_conv_pingpong": False},
                None,
            ),
            (641, 720, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                721,
                760,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KSG2SAQM,
                None,
            ),
            (761, 920, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                921,
                960,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_v_conv_32_lanes": False},
                None,
            ),
            (961, 1240, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1241,
                1280,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                None,
                {
                    "conv": {
                        "codegen_options": (
                            "hoisted_path",
                            "state_rows_from_window",
                            "unsigned_ring_mod",
                        )
                    }
                },
            ),
            (
                1281,
                4480,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KS,
                None,
            ),
            (4481, 5120, "epilogue_lanes", "standalone", None, None, None),
            (5121, _UNBOUNDED, "standalone", "standalone", None, None, None),
        ),
        80: (
            (1, 400, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                401,
                480,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_v_conv_unmasked_store": False},
                None,
            ),
            (481, 560, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                561,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_pingpong": False},
                None,
            ),
            (
                641,
                880,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_K,
                None,
            ),
            (
                881,
                960,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_v_conv_32_lanes": False},
                None,
            ),
            (961, 1200, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1201,
                1280,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                None,
                {"conv": {"l2_prefetch_ahead": 592}},
            ),
            (
                1281,
                1760,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KS,
                None,
            ),
            (1761, 3840, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (3841, 6400, "epilogue_lanes", "standalone", None, None, None),
            (6401, 10240, "standalone", "standalone", None, None, None),
            (10241, 12160, "standalone", "standalone", True, None, None),
            (12161, _UNBOUNDED, "standalone", "standalone", None, None, None),
        ),
    },
    6: {
        6: (
            (
                1,
                18,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (
                19,
                20,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_conv_weight_lane_offset": True,
                    "fused_next_item_tap_l2_prefetch": True,
                    "fused_k_ring_store_after_inverse": True,
                    "fused_v_conv_unmasked_store": True,
                    "fused_u_pad_constant_copy": True,
                    "fused_v_conv_32_lanes": True,
                    "fused_v_weights_wait_late": False,
                },
                None,
            ),
            (
                21,
                48,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_conv_weight_lane_offset": True,
                    "fused_next_item_tap_l2_prefetch": True,
                    "fused_k_ring_store_after_inverse": True,
                    "fused_v_conv_unmasked_store": True,
                    "fused_u_pad_constant_copy": True,
                    "fused_v_conv_32_lanes": True,
                },
                None,
            ),
            (49, 138, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                139,
                144,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (145, 336, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                337,
                384,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
            (385, 720, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                721,
                768,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always", "fused_gate_tables_on_math_warp": False},
                None,
            ),
            (769, 1488, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1489,
                _UNBOUNDED,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
        ),
        10: (
            (
                1,
                20,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (
                21,
                120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_conv_weight_lane_offset": True,
                    "fused_next_item_tap_l2_prefetch": True,
                    "fused_k_ring_store_after_inverse": True,
                    "fused_v_conv_unmasked_store": True,
                    "fused_u_pad_constant_copy": True,
                    "fused_v_conv_32_lanes": True,
                },
                None,
            ),
            (121, 560, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                561,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (641, 800, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                801,
                880,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
            (881, 1040, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1041,
                1120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
            (1121, 3135, "epilogue_lanes", "epilogue_lanes", False, None, None),
            (3136, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, None, None),
        ),
        20: (
            (
                1,
                80,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (
                81,
                140,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_v_weights_wait_late": False},
                None,
            ),
            (141, 800, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                801,
                1120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
            (1121, 3200, "epilogue_lanes", "epilogue_lanes", False, None, None),
            (3201, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
        24: (
            (
                1,
                144,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (145, 552, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                553,
                576,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always", "fused_first_item_early": False},
                None,
            ),
            (577, 744, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                745,
                768,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unroll": False, "fused_gate_tables_on_math_warp": False},
                None,
            ),
            (769, 1344, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1345,
                1728,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
            (1729, 1920, "epilogue_lanes", "epilogue_lanes", False, None, None),
            (
                1921,
                2112,
                "epilogue_lanes",
                "epilogue_lanes",
                False,
                None,
                {"conv": {"min_blocks": 8}},
            ),
            (2113, 2496, "epilogue_lanes", "epilogue_lanes", False, None, None),
            (2497, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
        40: (
            (
                1,
                120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_v_weights_wait_late": False},
                None,
            ),
            (
                121,
                160,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_v_weights_wait_late": False},
                None,
            ),
            (161, 560, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                561,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_v_weights_wait_late": False},
                None,
            ),
            (641, 920, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                921,
                1160,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
            (1161, 1240, "epilogue_lanes", "epilogue_lanes", False, None, None),
            (
                1241,
                1280,
                "epilogue_lanes",
                "epilogue_lanes",
                False,
                None,
                {"conv": {"l2_prefetch_ahead": 592}},
            ),
            (1281, 2560, "epilogue_lanes", "epilogue_lanes", False, None, None),
            (2561, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
        80: (
            (
                1,
                160,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_v_weights_wait_late": False},
                None,
            ),
            (161, 1840, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1841,
                2560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "waves"},
                None,
            ),
            (2561, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, None, None),
        ),
    },
    7: {
        6: (
            (
                1,
                6,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unmasked_full_window": False} | _FORM_OFF_KS,
                None,
            ),
            (
                7,
                12,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_kq_conv_unroll": False,
                    "fused_first_item_early": False,
                    "fused_ptxas_o2": True,
                }
                | _FORM_OFF_KS,
                None,
            ),
            (
                13,
                40,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_ptxas_o2": True} | _FORM_OFF_KS,
                None,
            ),
            (
                41,
                48,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_ptxas_o2": False},
                None,
            ),
            (49, 80, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                81,
                186,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KUSADW,
                None,
            ),
            (
                187,
                192,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": False, "fused_ptxas_o2": False} | _FORM_KUSADW,
                None,
            ),
            (
                193,
                290,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_USADW,
                None,
            ),
            (291, 320, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                321,
                400,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False, "fused_v_addr": "solve"},
                None,
            ),
            (
                401,
                560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                }
                | _FORM_KS,
                None,
            ),
            (
                561,
                720,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": True} | _FORM_KS,
                None,
            ),
            (
                721,
                800,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": False,
                    "fused_v_addr": "item_start",
                    "fused_kq_conv_tap_major": 2,
                    "fused_conv_defer_wrap": True,
                    "fused_checkpoint_split": True,
                    "fused_prewait_history_max_waves": 2,
                },
                None,
            ),
            (
                801,
                1116,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": True} | _FORM_KS,
                None,
            ),
            (
                1117,
                1488,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KS,
                None,
            ),
            (
                1489,
                2560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "always",
                    "fused_kq_conv_pingpong": None,
                    "fused_ptxas_o2": True,
                }
                | _FORM_KS,
                None,
            ),
            (
                2561,
                8960,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "always",
                    "fused_kq_conv_pingpong": None,
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                },
                None,
            ),
            (
                8961,
                _UNBOUNDED,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "always",
                    "fused_kq_conv_pingpong": None,
                    "fused_ptxas_o2": True,
                }
                | _FORM_KS,
                None,
            ),
        ),
        10: (
            (
                1,
                10,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unmasked_full_window": False},
                None,
            ),
            (
                11,
                20,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unroll": False, "fused_ptxas_o2": True} | _FORM_OFF_KS,
                None,
            ),
            (
                21,
                30,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_kq_conv_unroll": False,
                    "fused_first_item_early": False,
                    "fused_ptxas_o2": True,
                },
                None,
            ),
            (
                31,
                40,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_ptxas_o2": True} | _FORM_OFF_KS,
                None,
            ),
            (
                41,
                70,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": False,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                }
                | _FORM_OFF_KS,
                None,
            ),
            (71, 80, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                81,
                290,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KSSADW,
                None,
            ),
            (
                291,
                320,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KS,
                None,
            ),
            (
                321,
                400,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KU,
                None,
            ),
            (401, 560, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                561,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "always",
                    "fused_prewait_history_max_waves": 2,
                    "fused_ptxas_o2": False,
                }
                | _FORM_KUG2DWCSRP,
                None,
            ),
            (641, 1120, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (1121, 1200, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                1201,
                1280,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_pingpong": None, "fused_ptxas_o2": False} | _FORM_KUSADW,
                None,
            ),
            (1281, 1520, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1521,
                1600,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_pingpong": True, "fused_ptxas_o2": False} | _FORM_KUSADW,
                None,
            ),
            (1601, 1680, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1681,
                1760,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "waves",
                    "fused_kq_conv_pingpong": True,
                    "fused_ptxas_o2": False,
                }
                | _FORM_KUSADW,
                None,
            ),
            (
                1761,
                1840,
                "epilogue_lanes",
                "epilogue_lanes",
                False,
                None,
                {
                    "conv": {
                        "codegen_options": (
                            "hoisted_path",
                            "unsigned_ring_mod",
                            "incremental_row_addr",
                        )
                    }
                },
            ),
            (1841, 1920, "epilogue_lanes", "epilogue_lanes", False, None, None),
            (1921, 2560, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                2561,
                3200,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                },
                None,
            ),
            (
                3201,
                8960,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "always",
                    "fused_ptxas_o2": False,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                },
                None,
            ),
            (
                8961,
                _UNBOUNDED,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always", "fused_ptxas_o2": False} | _FORM_KS,
                None,
            ),
        ),
        20: (
            (
                1,
                20,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unroll": False} | _FORM_OFF_KS,
                None,
            ),
            (
                21,
                40,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_ptxas_o2": False},
                None,
            ),
            (
                41,
                60,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unmasked_full_window": False, "fused_ptxas_o2": False}
                | _FORM_KUSADW,
                None,
            ),
            (
                61,
                80,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_v_conv_32_lanes": False, "fused_ptxas_o2": False} | _FORM_USADW,
                None,
            ),
            (81, 280, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (
                281,
                340,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                }
                | _FORM_OFF_KS,
                None,
            ),
            (341, 400, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (
                401,
                580,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                }
                | _FORM_OFF_KS,
                None,
            ),
            (581, 1120, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (
                1121,
                1280,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_pingpong": True, "fused_ptxas_o2": True} | _FORM_KS,
                None,
            ),
            (1281, 1440, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                1441,
                1600,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_OFF_KS,
                None,
            ),
            (
                1601,
                1760,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "waves",
                    "fused_prewait_history_max_waves": 4,
                    "fused_ptxas_o2": False,
                },
                None,
            ),
            (
                1761,
                2560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                None,
                {"conv": {"static_shape": False}},
            ),
            (
                2561,
                3360,
                "epilogue_lanes",
                "epilogue_lanes",
                False,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                },
                None,
            ),
            (
                3361,
                3520,
                "epilogue_lanes",
                "epilogue_lanes",
                False,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                },
                {"conv": {"conv_state_store_hint": "evict_first"}},
            ),
            (
                3521,
                8960,
                "standalone",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": False,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                },
                None,
            ),
            (
                8961,
                _UNBOUNDED,
                "standalone",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                None,
            ),
        ),
        24: (
            (
                1,
                24,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unroll": False},
                None,
            ),
            (
                25,
                48,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unmasked_full_window": False},
                None,
            ),
            (
                49,
                96,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_v_conv_32_lanes": False, "fused_ptxas_o2": True},
                None,
            ),
            (97, 160, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (
                161,
                580,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                }
                | _FORM_OFF_KS,
                None,
            ),
            (581, 840, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (
                841,
                880,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                }
                | _FORM_OFF_KS,
                None,
            ),
            (881, 1104, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (1105, 1344, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                1345,
                1440,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always", "fused_ptxas_o2": False},
                None,
            ),
            (
                1441,
                1536,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always", "fused_ptxas_o2": False} | _FORM_OFF_KS,
                None,
            ),
            (
                1537,
                1728,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "always",
                    "fused_prewait_history_max_waves": 4,
                    "fused_prewait_history_on_math_warp": True,
                    "fused_ptxas_o2": True,
                }
                | _FORM_OFF_KS,
                None,
            ),
            (
                1729,
                1760,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_OFF_KS,
                {"conv": {"static_shape": False}},
            ),
            (
                1761,
                1920,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                {"conv": {"static_shape": False}},
            ),
            (
                1921,
                2400,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_OFF_KS,
                {"conv": {"static_shape": False}},
            ),
            (
                2401,
                2496,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                {"conv": {"static_shape": False}},
            ),
            (2497, 2560, "epilogue_lanes", "epilogue_lanes", False, None, None),
            (
                2561,
                3072,
                "epilogue_lanes",
                "epilogue_lanes",
                False,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                },
                None,
            ),
            (
                3073,
                3264,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "always",
                    "fused_ptxas_o2": False,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                },
                None,
            ),
            (
                3265,
                8960,
                "standalone",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                },
                None,
            ),
            (
                8961,
                _UNBOUNDED,
                "standalone",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": True},
                None,
            ),
        ),
        40: (
            (
                1,
                160,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KUSADW,
                None,
            ),
            (161, 200, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                201,
                240,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_unified_history_staging": True, "fused_ptxas_o2": False},
                None,
            ),
            (
                241,
                560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                }
                | _FORM_OFF_KS,
                None,
            ),
            (561, 840, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (
                841,
                880,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                }
                | _FORM_OFF_KS,
                None,
            ),
            (881, 1160, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (1161, 1240, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                1241,
                1280,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_pingpong": True, "fused_ptxas_o2": False} | _FORM_KUSADW,
                None,
            ),
            (1281, 1920, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                1921,
                2240,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_OFF_KS,
                None,
            ),
            (
                2241,
                2400,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": True} | _FORM_OFF_KS,
                {"conv": {"static_shape": False}},
            ),
            (
                2401,
                2560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                None,
                {"conv": {"static_shape": False}},
            ),
            (
                2561,
                2880,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                },
                {"conv": {"static_shape": False}},
            ),
            (
                2881,
                3200,
                "epilogue_lanes",
                "epilogue_lanes",
                False,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                },
                {"conv": {"static_shape": False}},
            ),
            (
                3201,
                3520,
                "epilogue_lanes",
                "epilogue_lanes",
                False,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                },
                {"conv": {"taps_before_pdl_wait": False}},
            ),
            (
                3521,
                5120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": False,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                },
                None,
            ),
            (
                5121,
                _UNBOUNDED,
                "standalone",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                None,
            ),
        ),
        80: (
            (
                1,
                160,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KUSADW,
                None,
            ),
            (
                161,
                240,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_gate_tables_on_math_warp": True,
                    "fused_conv_weight_lane_offset": False,
                    "fused_ptxas_o2": False,
                }
                | _FORM_KS,
                None,
            ),
            (
                241,
                560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": True,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                }
                | _FORM_KS,
                None,
            ),
            (
                561,
                1200,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": True} | _FORM_KS,
                None,
            ),
            (
                1201,
                1600,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_pingpong": None, "fused_ptxas_o2": False} | _FORM_KUSADW,
                None,
            ),
            (
                1601,
                1680,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KS,
                None,
            ),
            (
                1681,
                1760,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_pingpong": True, "fused_ptxas_o2": False} | _FORM_KU,
                None,
            ),
            (
                1761,
                1840,
                "epilogue_lanes",
                "epilogue_lanes",
                False,
                None,
                {"conv": {"static_shape": False}},
            ),
            (
                1841,
                1920,
                "epilogue_lanes",
                "epilogue_lanes",
                False,
                None,
                {
                    "conv": {
                        "codegen_options": (
                            "hoisted_path",
                            "state_rows_from_window",
                            "unsigned_ring_mod",
                        )
                    }
                },
            ),
            (1921, 2000, "epilogue_lanes", "epilogue_lanes", False, None, None),
            (
                2001,
                2080,
                "epilogue_lanes",
                "epilogue_lanes",
                False,
                {"fused_ptxas_o2": True} | _FORM_OFF_KS,
                {
                    "conv": {
                        "conv_state_store_hint": "none",
                        "token_chain_group": 4,
                        "codegen_options": (
                            "hoisted_path",
                            "state_rows_from_window",
                            "unsigned_ring_mod",
                        ),
                    }
                },
            ),
            (
                2081,
                2160,
                "epilogue_lanes",
                "epilogue_lanes",
                False,
                {"fused_ptxas_o2": True} | _FORM_OFF_KS,
                {
                    "conv": {
                        "token_chain_group": None,
                        "codegen_options": (
                            "hoisted_path",
                            "state_rows_from_window",
                            "unsigned_ring_mod",
                        ),
                    }
                },
            ),
            (
                2161,
                2240,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_unified_history_staging": False, "fused_ptxas_o2": False} | _FORM_OFF_KS,
                None,
            ),
            (
                2241,
                2400,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": True} | _FORM_OFF_KS,
                None,
            ),
            (2401, 2480, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                2481,
                2560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                None,
                {"conv": {"taps_before_pdl_wait": False}},
            ),
            (2561, 5120, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                5121,
                _UNBOUNDED,
                "standalone",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False, "fused_v_addr": "solve"},
                None,
            ),
        ),
    },
    8: {
        6: (
            (
                1,
                280,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KS,
                None,
            ),
            (281, 400, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (401, 720, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                721,
                768,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"} | _FORM_KU,
                None,
            ),
            (769, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, _FORM_KU, None),
        ),
        10: (
            (
                1,
                280,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KS,
                None,
            ),
            (281, 400, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (401, 560, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                561,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_prewait_history_max_waves": 4, "fused_v_conv_32_lanes": False} | _FORM_KU,
                None,
            ),
            (641, 1200, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1201,
                1280,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": False} | _FORM_KU,
                None,
            ),
            (1281, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, _FORM_KU, None),
        ),
        20: (
            (1, 260, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                261,
                280,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": False,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                }
                | _FORM_OFF_KS,
                None,
            ),
            (
                281,
                480,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_OFF_KS,
                None,
            ),
            (481, 580, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                581,
                620,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_OFF_KS,
                None,
            ),
            (
                621,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_v_conv_32_lanes": False} | _FORM_OFF_KS,
                None,
            ),
            (641, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, _FORM_KU, None),
        ),
        24: (
            (1, 260, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                261,
                280,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": False,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                }
                | _FORM_OFF_KS,
                None,
            ),
            (281, 480, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                481,
                560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": False,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                }
                | _FORM_OFF_KS,
                None,
            ),
            (561, 1344, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                1345,
                1536,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (1537, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, None, None),
        ),
        40: (
            (
                1,
                120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (
                121,
                160,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_unified_history_staging": True},
                None,
            ),
            (161, 280, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                281,
                480,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_OFF_KS,
                None,
            ),
            (
                481,
                560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_ptxas_o2": False,
                    "fused_math_single_item": False,
                    "fused_conv_defer_wrap": False,
                }
                | _FORM_OFF_KS,
                None,
            ),
            (561, 960, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                961,
                1080,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KSG2DWRT,
                None,
            ),
            (1081, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, _FORM_KU, None),
        ),
        80: (
            (
                1,
                280,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KS,
                None,
            ),
            (281, 480, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (481, 1040, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                1041,
                1120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False} | _FORM_KSG2DWRT,
                None,
            ),
            (1121, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, _FORM_KU, None),
        ),
    },
}
# sm_103 (B300).
GATED_NORM_TABLE_SM103 = {
    1: {
        6: (
            (1, 720, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                721,
                768,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "always", "fused_conv_engine": "registers"},
                None,
            ),
            (769, 1488, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1489,
                _UNBOUNDED,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
        ),
        10: (
            (1, 1200, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1201,
                4800,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
            (4801, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        20: (
            (1, 1120, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1121,
                4640,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
            (4641, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        24: (
            (1, 744, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                745,
                768,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "always", "fused_conv_engine": "registers"},
                None,
            ),
            (769, 1344, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1345,
                3840,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
            (3841, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        40: (
            (1, 920, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                921,
                960,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (961, 1240, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1241,
                3200,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
            (
                3201,
                5120,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                False,
                None,
                {"conv": {"min_blocks": 4}},
            ),
            (5121, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        80: (
            (1, 1200, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1201,
                3200,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
            (
                3201,
                3840,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                False,
                None,
                {"conv": {"min_blocks": 4}},
            ),
            (3841, 10240, "epilogue_smem_rows", "epilogue_smem_rows", False, None, None),
            (10241, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
    },
    2: {
        6: (
            (1, 1056, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1057,
                1104,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "always", "fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (1105, 1152, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1153,
                1200,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (1201, 1536, "epilogue_smem_rows", "epilogue_smem_rows", False, None, None),
            (1537, 1632, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                1633,
                1920,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (1921, _UNBOUNDED, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
        ),
        10: (
            (1, 560, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                561,
                640,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (641, 4640, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (4641, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        20: ((1, _UNBOUNDED, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),),
        24: (
            (1, 2880, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                2881,
                3072,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (3073, 4416, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (4417, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        40: (
            (1, 7040, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (7041, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        80: (
            (1, 4480, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (4481, 5120, "epilogue_smem_rows", "epilogue_smem_rows", False, None, None),
            (5121, 10880, "epilogue_smem_rows", "epilogue_smem_rows", None, None, None),
            (
                10881,
                11520,
                "standalone",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (11521, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
    },
    3: {
        6: (
            (
                1,
                36,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (37, 138, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                139,
                144,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (145, 480, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                481,
                528,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (529, 576, "epilogue_lanes", "epilogue_lanes", True, None, None),
            (577, 624, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                625,
                960,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (961, 1008, "epilogue_lanes", "epilogue_lanes", False, None, None),
            (
                1009,
                1056,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                None,
                {"conv": {"taps_evict_first": True}},
            ),
            (1057, 1200, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (
                1201,
                1248,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                None,
                {"conv": {"taps_before_pdl_wait": False}},
            ),
            (1249, 1632, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (
                1633,
                1728,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "waves", "fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (
                1729,
                1824,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                None,
                {"conv": {"channels_per_thread": 4, "token_chain_group": 4}},
            ),
            (1825, 2400, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (
                2401,
                2496,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                None,
                {"conv": {"token_chain_group": 4}},
            ),
            (
                2497,
                _UNBOUNDED,
                "epilogue_lanes",
                "epilogue_smem_rows",
                False,
                None,
                {"conv": {"taps_before_pdl_wait": False}},
            ),
        ),
        10: (
            (
                1,
                60,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (61, 640, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                641,
                880,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (
                881,
                960,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always", "fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (
                961,
                1040,
                "epilogue_lanes",
                "epilogue_smem_rows",
                False,
                None,
                {"conv": {"l2_prefetch_ahead": 148}},
            ),
            (1041, 1280, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (
                1281,
                1360,
                "epilogue_lanes",
                "epilogue_smem_rows",
                False,
                None,
                {
                    "conv": {
                        "input_staging": "smem",
                        "taps_before_pdl_wait": False,
                        "l2_prefetch_ahead": 148,
                    }
                },
            ),
            (
                1361,
                1440,
                "epilogue_lanes",
                "epilogue_smem_rows",
                False,
                None,
                {"conv": {"input_staging": "smem", "l2_prefetch_ahead": 148}},
            ),
            (
                1441,
                1520,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "waves", "fused_v_conv_unmasked_store": True},
                None,
            ),
            (1521, 1680, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (
                1681,
                1760,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "waves", "fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (1761, 2480, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (
                2481,
                2560,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                None,
                {"conv": {"token_chain_group": 4}},
            ),
            (2561, 3360, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (
                3361,
                3680,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                None,
                {"conv": {"codegen_options": ("unsigned_ring_mod",)}},
            ),
            (
                3681,
                3840,
                "standalone",
                "epilogue_smem_rows",
                None,
                None,
                {"conv": {"codegen_options": ("unsigned_ring_mod",)}},
            ),
            (
                3841,
                4000,
                "standalone",
                "standalone",
                None,
                None,
                {"conv": {"codegen_options": ("incremental_row_addr",)}},
            ),
            (4001, 4160, "standalone", "standalone", None, None, None),
            (
                4161,
                4320,
                "standalone",
                "standalone",
                None,
                None,
                {"conv": {"token_chain_group": 1, "taps_evict_first": True, "min_blocks": 4}},
            ),
            (
                4321,
                _UNBOUNDED,
                "standalone",
                "standalone",
                None,
                {"fused_state_evict_first": "waves"},
                None,
            ),
        ),
        20: (
            (
                1,
                120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (121, 640, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                641,
                960,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (961, 1280, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (
                1281,
                1600,
                "epilogue_smem_rows",
                "epilogue_smem_rows",
                None,
                {"fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (
                1601,
                1760,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "always", "fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (1761, 3040, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (3041, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        24: (
            (
                1,
                24,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
            (
                25,
                72,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (73, 744, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                745,
                960,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (961, 1152, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1153,
                1536,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always", "fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (
                1537,
                1728,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (1729, 1920, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (1921, 3072, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (3073, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        40: (
            (
                1,
                40,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_conv_engine": "registers"},
                None,
            ),
            (41, 600, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                601,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (641, 1080, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1081,
                1120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_conv_weight_lane_offset": False,
                    "fused_next_item_tap_l2_prefetch": False,
                    "fused_k_ring_store_after_inverse": False,
                    "fused_v_conv_unmasked_store": False,
                    "fused_u_pad_constant_copy": False,
                },
                None,
            ),
            (1121, 1200, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1201,
                1240,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                None,
                {"conv": {"l2_prefetch_ahead": 148}},
            ),
            (
                1241,
                1280,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                None,
                {"conv": {"l2_prefetch_ahead": 148}},
            ),
            (1281, 1600, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (
                1601,
                1920,
                "epilogue_lanes",
                "epilogue_smem_rows",
                False,
                None,
                {"conv": {"min_blocks": 4}},
            ),
            (1921, 3520, "standalone", "epilogue_smem_rows", True, None, None),
            (
                3521,
                3840,
                "standalone",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "waves"},
                None,
            ),
            (3841, 4800, "standalone", "epilogue_smem_rows", None, None, None),
            (
                4801,
                5120,
                "standalone",
                "epilogue_smem_rows",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (5121, _UNBOUNDED, "standalone", "epilogue_smem_rows", None, None, None),
        ),
        80: (
            (
                1,
                160,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
            (161, 1040, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1041,
                1120,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_unified_history_staging": False},
                None,
            ),
            (1121, 1200, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1201,
                1280,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                None,
                {"conv": {"l2_prefetch_ahead": 148}},
            ),
            (1281, 1840, "epilogue_lanes", "epilogue_smem_rows", None, None, None),
            (
                1841,
                2560,
                "epilogue_lanes",
                "epilogue_smem_rows",
                None,
                None,
                {
                    "conv": {
                        "codegen_options": (
                            "hoisted_path",
                            "state_rows_from_window",
                            "unsigned_ring_mod",
                        )
                    }
                },
            ),
            (2561, 5120, "standalone", "epilogue_smem_rows", True, None, None),
            (
                5121,
                5760,
                "standalone",
                "epilogue_smem_rows",
                True,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (
                5761,
                6400,
                "standalone",
                "epilogue_smem_rows",
                True,
                {"fused_state_evict_first": "waves"},
                None,
            ),
            (
                6401,
                7040,
                "standalone",
                "standalone",
                None,
                None,
                {
                    "conv": {
                        "conv_state_store_hint": "none",
                        "codegen_options": (
                            "hoisted_path",
                            "state_rows_from_window",
                            "incremental_row_addr",
                        ),
                    }
                },
            ),
            (
                7041,
                7680,
                "standalone",
                "standalone",
                None,
                {"fused_state_evict_first": "waves"},
                None,
            ),
            (7681, _UNBOUNDED, "standalone", "standalone", None, None, None),
        ),
    },
    4: {
        6: (
            (1, 138, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                139,
                144,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (145, 240, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (241, 336, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                337,
                384,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_prewait_history_max_waves": 0},
                None,
            ),
            (385, 558, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                559,
                720,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                None,
            ),
            (
                721,
                768,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "always",
                    "fused_first_item_early": False,
                    "fused_unified_history_staging": True,
                    "fused_ptxas_o2": False,
                },
                None,
            ),
            (
                769,
                1488,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                None,
            ),
            (
                1489,
                3840,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {
                    "fused_unified_history_staging": True,
                    "fused_next_item_tap_l2_prefetch": False,
                    "fused_ptxas_o2": False,
                },
                None,
            ),
            (
                3841,
                _UNBOUNDED,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_unified_history_staging": True, "fused_next_item_tap_l2_prefetch": False},
                None,
            ),
        ),
        10: (
            (1, 280, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (281, 560, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                561,
                640,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {
                    "fused_conv_weight_lane_offset": False,
                    "fused_next_item_tap_l2_prefetch": False,
                    "fused_k_ring_store_after_inverse": False,
                    "fused_v_conv_unmasked_store": False,
                    "fused_u_pad_constant_copy": False,
                    "fused_ptxas_o2": False,
                },
                None,
            ),
            (
                641,
                1200,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                None,
            ),
            (
                1201,
                1280,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {
                    "fused_unified_history_staging": True,
                    "fused_next_item_tap_l2_prefetch": False,
                    "fused_kq_conv_pingpong": True,
                    "fused_ptxas_o2": False,
                },
                None,
            ),
            (
                1281,
                2480,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                None,
            ),
            (
                2481,
                3840,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_pingpong": True, "fused_ptxas_o2": False},
                None,
            ),
            (
                3841,
                _UNBOUNDED,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_pingpong": True},
                None,
            ),
        ),
        20: (
            (1, 280, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (281, 620, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                621,
                640,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {
                    "fused_conv_weight_lane_offset": False,
                    "fused_next_item_tap_l2_prefetch": False,
                    "fused_k_ring_store_after_inverse": False,
                    "fused_v_conv_unmasked_store": False,
                    "fused_u_pad_constant_copy": False,
                },
                None,
            ),
            (
                641,
                1120,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                None,
            ),
            (
                1121,
                1280,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_unified_history_staging": None, "fused_next_item_tap_l2_prefetch": False},
                None,
            ),
            (1281, 3520, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                3521,
                3680,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_kq_conv_pingpong": True},
                None,
            ),
            (3681, 4160, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                4161,
                4320,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_pingpong": True},
                None,
            ),
            (4321, 4640, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (4641, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
        24: (
            (1, 264, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (265, 624, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                625,
                1104,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                None,
            ),
            (1105, 1344, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                1345,
                1536,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_unified_history_staging": True, "fused_kq_conv_pingpong": True},
                None,
            ),
            (1537, 2880, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                2881,
                4608,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_kq_conv_pingpong": True},
                None,
            ),
            (
                4609,
                4632,
                "standalone",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_ptxas_o2": True},
                None,
            ),
            (
                4633,
                _UNBOUNDED,
                "standalone",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
        ),
        40: (
            (1, 400, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                401,
                480,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
            (481, 600, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                601,
                680,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_prewait_history_max_waves": 4, "fused_ptxas_o2": False},
                None,
            ),
            (
                681,
                920,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                None,
            ),
            (
                921,
                960,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_pingpong": True, "fused_ptxas_o2": False},
                None,
            ),
            (
                961,
                1240,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                None,
            ),
            (
                1241,
                1280,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": False, "fused_ptxas_o2": False},
                None,
            ),
            (
                1281,
                5120,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                None,
            ),
            (5121, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
        80: (
            (1, 80, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                81,
                160,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unmasked_full_window": False},
                None,
            ),
            (161, 240, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                241,
                320,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
            (321, 400, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                401,
                1200,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                None,
            ),
            (
                1201,
                1280,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_k_ring_store_after_inverse": True},
                None,
            ),
            (
                1281,
                1840,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                None,
            ),
            (
                1841,
                1920,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": False, "fused_ptxas_o2": False},
                None,
            ),
            (
                1921,
                5120,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_ptxas_o2": False},
                None,
            ),
            (5121, _UNBOUNDED, "standalone", "standalone", None, None, None),
        ),
    },
    5: {
        6: (
            (
                1,
                6,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_prewait_history_max_waves": 0, "fused_first_item_early": False},
                None,
            ),
            (
                7,
                24,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_prewait_history_max_waves": 0},
                None,
            ),
            (25, 66, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                67,
                72,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_conv_weight_lane_offset": True,
                    "fused_next_item_tap_l2_prefetch": True,
                    "fused_k_ring_store_after_inverse": True,
                    "fused_v_conv_unmasked_store": True,
                    "fused_u_pad_constant_copy": True,
                    "fused_v_conv_32_lanes": True,
                },
                None,
            ),
            (73, 90, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                91,
                96,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (97, 138, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                139,
                144,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_gate_tables_on_math_warp": True},
                None,
            ),
            (145, 336, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                337,
                384,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "always",
                    "fused_prewait_history_max_waves": 0,
                    "fused_ptxas_o2": False,
                },
                None,
            ),
            (385, 720, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                721,
                768,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (769, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, None, None),
        ),
        10: (
            (
                1,
                10,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_prewait_history_max_waves": 0, "fused_first_item_early": False},
                None,
            ),
            (
                11,
                40,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_prewait_history_max_waves": 0},
                None,
            ),
            (41, 70, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                71,
                120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (121, 560, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                561,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (641, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, None, None),
        ),
        20: (
            (
                1,
                20,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_prewait_history_max_waves": 0, "fused_first_item_early": False},
                None,
            ),
            (21, 40, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                41,
                60,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_prewait_history_max_waves": 0},
                None,
            ),
            (61, 460, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                461,
                480,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (481, 620, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                621,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
            (641, 4480, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (4481, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
        24: (
            (
                1,
                24,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_prewait_history_max_waves": 0, "fused_first_item_early": False},
                None,
            ),
            (25, 48, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                49,
                72,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (73, 120, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                121,
                144,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_pingpong": False},
                None,
            ),
            (145, 552, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                553,
                576,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_unified_history_staging": False},
                None,
            ),
            (577, 3840, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (3841, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
        40: (
            (
                1,
                40,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_prewait_history_max_waves": 0},
                None,
            ),
            (
                41,
                80,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (81, 280, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (281, 760, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (761, 2240, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                2241,
                2560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (2561, 4160, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (4161, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
        80: (
            (
                1,
                80,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (81, 4480, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (4481, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
    },
    6: {
        6: (
            (1, 6, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                7,
                24,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_prewait_history_max_waves": 0, "fused_kq_conv_pingpong": False},
                None,
            ),
            (25, 720, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                721,
                768,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (769, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, None, None),
        ),
        10: (
            (1, 10, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                11,
                30,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_prewait_history_max_waves": 0, "fused_kq_conv_pingpong": False},
                None,
            ),
            (31, 560, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                561,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_state_evict_first": "always",
                    "fused_conv_weight_lane_offset": False,
                    "fused_next_item_tap_l2_prefetch": False,
                    "fused_k_ring_store_after_inverse": False,
                    "fused_v_conv_unmasked_store": False,
                    "fused_u_pad_constant_copy": False,
                },
                None,
            ),
            (641, 2480, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                2481,
                _UNBOUNDED,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
        ),
        20: (
            (1, 460, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                461,
                480,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (481, 2400, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                2401,
                2560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_gate_tables_on_math_warp": False},
                None,
            ),
            (2561, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, None, None),
        ),
        24: (
            (1, 744, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                745,
                768,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": True},
                None,
            ),
            (769, 2880, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                2881,
                3072,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": True},
                None,
            ),
            (3073, 4416, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (4417, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
        40: (
            (1, 80, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                81,
                120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_kq_conv_pingpong": False},
                None,
            ),
            (121, 2240, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                2241,
                2560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": True},
                None,
            ),
            (2561, 3200, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                3201,
                3520,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_unified_history_staging": False},
                None,
            ),
            (3521, 4480, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (4481, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
        80: (
            (1, 1200, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1201,
                1280,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_unified_history_staging": False},
                None,
            ),
            (1281, 2480, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                2481,
                5120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_v_conv_32_lanes": True},
                None,
            ),
            (5121, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
    },
    7: {
        6: (
            (
                1,
                6,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_first_item_early": False,
                    "fused_kq_conv_unmasked_full_window": False,
                    "fused_conv_weight_lane_offset": True,
                    "fused_next_item_tap_l2_prefetch": True,
                    "fused_k_ring_store_after_inverse": True,
                    "fused_v_conv_unmasked_store": True,
                    "fused_u_pad_constant_copy": True,
                    "fused_v_conv_32_lanes": True,
                },
                None,
            ),
            (
                7,
                12,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_kq_conv_unroll": False,
                    "fused_first_item_early": False,
                    "fused_conv_weight_lane_offset": True,
                    "fused_next_item_tap_l2_prefetch": True,
                    "fused_k_ring_store_after_inverse": True,
                    "fused_v_conv_unmasked_store": True,
                    "fused_u_pad_constant_copy": True,
                    "fused_v_conv_32_lanes": True,
                    "fused_ptxas_o2": True,
                },
                None,
            ),
            (
                13,
                18,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_first_item_early": False,
                    "fused_conv_weight_lane_offset": True,
                    "fused_next_item_tap_l2_prefetch": True,
                    "fused_k_ring_store_after_inverse": True,
                    "fused_v_conv_unmasked_store": True,
                    "fused_u_pad_constant_copy": True,
                    "fused_v_conv_32_lanes": True,
                },
                None,
            ),
            (
                19,
                72,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (73, 90, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                91,
                144,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unroll": False, "fused_ptxas_o2": True},
                None,
            ),
            (145, 216, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (217, 240, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (241, 720, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                721,
                768,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (769, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, None, None),
        ),
        10: (
            (
                1,
                10,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {
                    "fused_kq_conv_unmasked_full_window": False,
                    "fused_conv_weight_lane_offset": True,
                    "fused_next_item_tap_l2_prefetch": True,
                    "fused_k_ring_store_after_inverse": True,
                    "fused_v_conv_unmasked_store": True,
                    "fused_u_pad_constant_copy": True,
                    "fused_v_conv_32_lanes": True,
                },
                None,
            ),
            (
                11,
                20,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_kq_conv_unroll": False,
                    "fused_first_item_early": False,
                    "fused_conv_weight_lane_offset": True,
                    "fused_next_item_tap_l2_prefetch": True,
                    "fused_k_ring_store_after_inverse": True,
                    "fused_v_conv_unmasked_store": True,
                    "fused_u_pad_constant_copy": True,
                    "fused_v_conv_32_lanes": True,
                    "fused_ptxas_o2": True,
                },
                None,
            ),
            (
                21,
                80,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (81, 220, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (221, 240, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (241, 560, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                561,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always", "fused_first_item_early": False},
                None,
            ),
            (641, 2480, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                2481,
                _UNBOUNDED,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": True},
                None,
            ),
        ),
        20: (
            (1, 40, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                41,
                80,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (81, 100, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                101,
                120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unroll": False},
                None,
            ),
            (121, 1120, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                1121,
                1280,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "waves"},
                None,
            ),
            (1281, 2400, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                2401,
                2560,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_next_item_tap_l2_prefetch": True},
                None,
            ),
            (2561, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, None, None),
        ),
        24: (
            (1, 24, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                25,
                48,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_kq_conv_unroll": False,
                    "fused_first_item_early": False,
                    "fused_ptxas_o2": True,
                },
                None,
            ),
            (
                49,
                96,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False},
                None,
            ),
            (97, 120, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                121,
                144,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unroll": False},
                None,
            ),
            (145, 5760, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (5761, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
        40: (
            (1, 40, "epilogue_smem_rows", "epilogue_lanes", None, None, None),
            (
                41,
                80,
                "epilogue_smem_rows",
                "epilogue_lanes",
                None,
                {"fused_k_ring_store_after_inverse": True},
                None,
            ),
            (81, 200, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (
                201,
                240,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_unified_history_staging": True, "fused_ptxas_o2": True},
                None,
            ),
            (241, 400, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (401, 440, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (
                441,
                480,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_k_ring_store_after_inverse": False},
                None,
            ),
            (481, 560, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (561, 600, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (601, 680, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (681, 4800, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                4801,
                6080,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unroll": False, "fused_ptxas_o2": True},
                None,
            ),
            (6081, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
        80: (
            (1, 160, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (161, 240, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                241,
                320,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_unified_history_staging": False, "fused_ptxas_o2": False},
                None,
            ),
            (321, 400, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                401,
                480,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_k_ring_store_after_inverse": False, "fused_ptxas_o2": False},
                None,
            ),
            (481, 560, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (561, 2160, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (2161, 2320, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": True}, None),
            (2321, 2480, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                2481,
                5120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unroll": False, "fused_ptxas_o2": True},
                None,
            ),
            (5121, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
    },
    8: {
        6: (
            (
                1,
                6,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_kq_conv_unroll": False,
                    "fused_first_item_early": False,
                    "fused_ptxas_o2": False,
                },
                None,
            ),
            (
                7,
                48,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_ptxas_o2": False},
                None,
            ),
            (49, 336, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (
                337,
                396,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always", "fused_ptxas_o2": False},
                None,
            ),
            (
                397,
                768,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_state_evict_first": "always"},
                None,
            ),
            (769, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, None, None),
        ),
        10: (
            (
                1,
                80,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_ptxas_o2": False},
                None,
            ),
            (81, 400, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (401, 560, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                561,
                640,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {
                    "fused_conv_weight_lane_offset": False,
                    "fused_next_item_tap_l2_prefetch": False,
                    "fused_k_ring_store_after_inverse": False,
                    "fused_v_conv_unmasked_store": False,
                    "fused_u_pad_constant_copy": False,
                    "fused_v_conv_32_lanes": False,
                },
                None,
            ),
            (641, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, None, None),
        ),
        20: (
            (1, 40, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                41,
                80,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_ptxas_o2": False},
                None,
            ),
            (81, 480, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (481, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, None, None),
        ),
        24: (
            (1, 24, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                25,
                96,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_first_item_early": False, "fused_ptxas_o2": False},
                None,
            ),
            (97, 480, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (481, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, None, None),
        ),
        40: (
            (1, 80, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (
                81,
                120,
                "epilogue_lanes",
                "epilogue_lanes",
                None,
                {"fused_kq_conv_unroll": False, "fused_ptxas_o2": False},
                None,
            ),
            (121, 240, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (241, 400, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (401, 600, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (601, 720, "epilogue_lanes", "epilogue_lanes", None, {"fused_ptxas_o2": False}, None),
            (721, _UNBOUNDED, "epilogue_lanes", "epilogue_lanes", None, None, None),
        ),
        80: (
            (1, 34560, "epilogue_lanes", "epilogue_lanes", None, None, None),
            (34561, _UNBOUNDED, "standalone", "epilogue_lanes", None, None, None),
        ),
    },
}
GATED_NORM_TABLE = {
    "sm_100": GATED_NORM_TABLE_SM100,
    "sm_103": GATED_NORM_TABLE_SM103,
}


# The head counts the norm-on rows are kept for (every measured H: H 6 / 24 differ from H 10 / 20 by up to 4 % of
# post, the time from the in_proj GEMM's end to the op's end, in their best norm-on choice); a call takes the nearest
# on a log scale.
GATED_NORM_HEADS = (6, 10, 20, 24, 40, 80)


def gated_norm_heads(heads):
    """The GATED_NORM_TABLE head count that serves `heads` (nearest on a log scale)."""
    return min(GATED_NORM_HEADS, key=lambda h: abs(math.log(heads / h)))


class GatedNormRow(NamedTuple):
    """A GATED_NORM_TABLE row (the table literals are plain 7-tuples in this order)."""

    lo: int  # item range lo .. hi
    hi: int
    fused_placement: str  # the placement if the call runs fused
    separate_placement: str  # the placement if it runs the separate pair
    family: (
        bool | None
    )  # the family override (True fused, False separate), or None: the norm-off decision
    knob_delta: dict | None  # fused knob changes
    separate_delta: dict | None  # separate-pair changes, {"conv": {...}, "gdp": {...}}


def gated_norm_row(arch, tokens, heads, items):
    """The GatedNormRow of a norm-on call (GATED_NORM_TABLE)."""
    table = GATED_NORM_TABLE[arch][tokens]
    rows = table[gated_norm_heads(heads)]
    return GatedNormRow(*next(r for r in rows if r[0] <= items <= r[1]))


def tuned_heads(heads):
    """The tuned head count whose per-H entries serve `heads`: the nearest on a log scale (H <= 14 -> 10, 15-28 -> 20,
    29-56 -> 40, 57+ -> 80; no integer H is equidistant from two tuned ones)."""
    return min(TUNED_HEADS, key=lambda h: abs(math.log(heads / h)))


def fused_items(arch, tokens, heads, hist_layout="banked"):
    """((lo, hi, fused), ...) of `arch` at T and `heads`, first match wins: the H's own decisions, then fused at the
    shared ranges (or the history layout's replacement) and separate elsewhere."""
    layout = FUSED_ITEMS_LAYOUT.get(hist_layout, {}).get(arch, {}).get(tokens)
    if layout is not None:
        return tuple((lo, hi, True) for lo, hi in layout)
    own = FUSED_ITEMS_BY_H[arch].get(tokens, {}).get(tuned_heads(heads), ())
    return own + tuple((lo, hi, True) for lo, hi in FUSED_ITEMS_BY_ARCH[arch][tokens])


def fused_knobs(arch, tokens, heads, hist_layout="banked"):
    """((lo, hi, knobs), ...) of `arch` at T and `heads`, first match wins: the H's own knob sets, then the shared
    ones (or the history layout's replacement); together they cover every item count."""
    layout = FUSED_KNOBS_LAYOUT.get(hist_layout, {}).get(arch, {}).get(tokens)
    if layout is not None:
        return layout
    own = FUSED_KNOBS_BY_H[arch].get(tokens, {}).get(tuned_heads(heads), ())
    return own + FUSED_KNOBS_BY_ARCH[arch][tokens]


def separate_rows(arch, tokens, heads):
    """((first item, Row), ...) of `arch` at T and `heads`, first match wins: the H's own rows, then the shared ones
    (which cover every item count)."""
    own = SEPARATE_ROWS_BY_H[arch].get(tokens, {}).get(tuned_heads(heads), ())
    rows = SEPARATE_ROWS[arch][tokens]
    return own + tuple((1 if i == 0 else rows[i - 1].max_items + 1, r) for i, r in enumerate(rows))


def device_arch(device):
    """The table key of `device`: "sm_103" for compute capability 10.3 (B300), else "sm_100" (B200, any other
    device, or no CUDA device). Cached per device index."""
    if not torch.cuda.is_available():
        return "sm_100"
    index = torch.cuda._utils._get_device_index(device, optional=True, allow_cpu=True)
    return "sm_100" if index < 0 else _arch_of_index(index)


@functools.cache
def _arch_of_index(index):
    return (
        "sm_103"
        if tuple(torch.cuda.get_device_capability(index)) in ((10, 3), (10, 7))
        else "sm_100"
    )


@dataclass(frozen=True)
class Plan:
    fused: bool  # the fused conv + GDP kernel (fused.py), else the separate conv -> GDP pair
    conv: Mapping  # separate: run_conv keywords (read-only)
    gdp: Mapping  # separate: run_gdp options (read-only)
    knobs: tuple = ()  # fused: tuning knobs ((name, value), ...; FUSED_KNOBS_*)
    gated_norm: str | None = (
        None  # norm-on calls: "standalone" or the epilogue implementation (gated_norm.PLACEMENTS)
    )


_PLANS = {}  # (T, B, H, arch, fused, hist_layout, gated_norm) -> Plan; one entry per distinct call shape


def select_kernels(
    tokens, batch_size, heads, device, *, fused=None, hist_layout="banked", gated_norm=None
):
    """The kernels for one call on `device`'s tables. fused: None = the tables' choice (fused_items); False =
    the separate pair (separate_rows); True = the fused kernel at any T and batch (fused_knobs). gated_norm: None
    (no norm), True (the norm-off plan plus the GATED_NORM_TABLE row: its family override unless `fused` is given, the
    running family's placement, its fused knob delta) or a placement name forcing the placement (family and knobs as
    with True).
    Plans are memoized per (T, B, H, arch, fused, hist_layout, gated_norm) and read-only."""
    arch = device_arch(device)
    key = (tokens, batch_size, heads, arch, fused, hist_layout, gated_norm)
    plan = _PLANS.get(key)
    if plan is None:
        plan = _PLANS[key] = _select(
            arch, tokens, batch_size, heads, fused, hist_layout, gated_norm
        )
    return plan


def _select(arch, tokens, batch_size, heads, fused, hist_layout, gated_norm=None):
    if tokens not in SEPARATE_ROWS[arch]:
        raise ValueError(f"tokens (T) must be one of {sorted(SEPARATE_ROWS[arch])}, got {tokens}")
    items = batch_size * heads
    row = None
    if gated_norm is not None:
        row = gated_norm_row(arch, tokens, heads, items)
        if fused is None:
            fused = row.family  # the family override, or None: the norm-off decision below
    if fused is None:
        fused = next(
            (f for lo, hi, f in fused_items(arch, tokens, heads, hist_layout) if lo <= items <= hi),
            False,
        )
    placement = None
    if gated_norm is not None:
        placement = (
            (row.fused_placement if fused else row.separate_placement)
            if gated_norm is True
            else gated_norm
        )
    if fused:
        ranges = fused_knobs(arch, tokens, heads, hist_layout)
        knobs = next((k for lo, hi, k in ranges if lo <= items <= hi), None)
        if knobs is None:
            raise LookupError(f"no fused knob set for {arch} T{tokens} B{batch_size} H{heads}")
        if row is not None and row.knob_delta:
            knobs = {**knobs, **row.knob_delta}  # the norm-on knob changes (GATED_NORM_TABLE)
        return Plan(
            True,
            MappingProxyType({}),
            MappingProxyType({}),
            tuple(sorted(knobs.items())),
            placement,
        )
    srow = next(
        (r for lo, r in separate_rows(arch, tokens, heads) if lo <= items <= r.max_items), None
    )
    if srow is None:
        raise LookupError(f"no separate row for {arch} T{tokens} B{batch_size} H{heads}")
    conv, gdp = dict(srow.conv), dict(srow.gdp)
    if row is not None and row.separate_delta:
        conv.update(
            row.separate_delta.get("conv", {})
        )  # the norm-on separate delta (GATED_NORM_TABLE)
        gdp.update(row.separate_delta.get("gdp", {}))
    return Plan(False, MappingProxyType(conv), MappingProxyType(gdp), (), placement)
