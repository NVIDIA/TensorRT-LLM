# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SM103 Ultra-High-Occupancy SM103 CuTe-DSL (``--enable-tvm-ffi``) 2-CTA V-Split DEP GDP Decode/Verify (v4).

Attacks the live-diagnosed 40-layer DEP4/DEP16 ``W=4`` GDP decode/verify bottleneck
(``1.28 ms`` @ ``c=32``, ``2.10 ms`` @ ``c=64``, ``3.08 ms`` @ ``c=128`` — only ``8.3%..13.6%``
HBM3e SOL in live GB300 silicon certification Runs ``ae3f17de`` & ``7509267c``):

Live GB300 Hardware Wall Root Cause:
  - SM103 ``v2`` (``gdp_decode_dep_cutedsl.py``) already hides TMA state-load latency behind
    Phase-1 Conv (``~12-15 us``), which is why 3-stage persistent ring ``v3`` yielded ``0.0 us``
    on ``W=4`` (`31.9 / 52.4 / 76.9 us/L` at `B=8 / 16 / 32`).
  - Live wave-edge probes (`B=15->16`: `36.0 -> 52.4 us` crossing `608 = 4 * 152`; `B=30->31`:
    `62.6 -> 74.8-76.9 us` crossing `1,216 = 8 * 152`) proved a **two-part compute + wave-tail
    wall**:
    1. **4-CTA/SM (`608`-pair) wave-tail quantization**: Each CTA ran BOTH ``BLOCK_V=32`` passes
       sequentially (`~24.5 us/CTA`, `32 KiB` FP32 SMEM, `56-64` regs -> capped at `4 CTAs/SM`).
       At `B=16` (`640 = 608 + 32`), `32` leftover pairs forced a second `~16-20 us` wave;
       at `B=32` (`1,280 = 2*608 + 64`), `64` leftover pairs forced a third `~15-20 us` wave!
    2. **Un-pipelined 2-pass scalar-dot recurrence & `114 us` eager host launch floor**:
       ``v2`` used 16 scalar ``FFMA`` + 4 ``LDS.64`` + redundant per-thread ``MUFU.RSQ`` inside
       each substep, compiled WITHOUT ``--enable-tvm-ffi``, and built 2D TensorMaps on host.

SM103 ``v4`` Hardware-SOL Architecture (152-SM GB300 / ``sm_103a``, **6 CTAs/SM = 75% Occupancy**, **0 B Spills**):
  Two TVM-FFI (``--enable-tvm-ffi`` + env stream, zero host TensorMap construction) kernel paths
  sharing the exact same **8x ``Int64`` (``f32x2``-paired) register-resident state + 1-way
  0-bank-conflict ``1D TMA`` (``UBLKCP.S.G`` / ``UBLKCP.G.S``) + fused ``_dot16_i64`` / ``_upd8_i64``
  ``FFMA2`` engine**, both hitting **strict `40` regs/thread (`6 CTAs/SM = 48 warps/SM = 75.0%`
  occupancy!), `0 B` stack frame, `0 B` spills, `0` `LDL`/`STL`, `0` FP64, `0` `STG.E.U16`, and
  `0` `~{memory}` clobbers**:

  1. **Primary ``cluster=(2,1,1)`` 2-CTA V-Split Mode (``mode == "vsplit"``, auto for ``B * H <= 456``)**:
     - **True 2-CTA V-Split (`BLOCK_V=32`, `grid=(2*B*H, 1, 1)`, `cluster=(2,1,1)`, `256` threads)**:
       CTA ``0`` owns ``v = 0..31`` and CTA ``1`` owns ``v = 32..63`` — **strictly 1 pass** of
       ``BLOCK_V=32`` (**halves per-CTA recurrence latency** from `~24.5 us` -> `~11-12 us`!).
     - **Split 2-Round Phase-1 Conv + Async DSMEM K/Q Swap (ZERO duplicate K/Q conv!)**:
       CTA ``0`` computes ``K[j=0,1]`` (8 warps) + ``V[0..31]`` (3 warps) + ``decay/beta`` (warp 3);
       CTA ``1`` computes ``K[j=2], Q`` (8 warps) + ``V[32..63]`` (3 warps) + ``decay/beta`` (warp 3).
       **Only 2 conv rounds instead of 3 (1.5x faster conv!)**, followed by 1 async DSMEM bulk
       exchange (``cp.async.bulk.shared::cluster.shared::cta``, ``W * 544 B <= 2,176 B`` in ~25
       cycles) overlapped with the 16 KiB 1D TMA half-state load (`UBLKCP.S.G` + `L2::evict_first`)!
     - **Write-Once Global Stores (ZERO duplicate writes, ZERO races)**:
       CTA ``0`` writes ``inter_conv``/``compact_verify_k`` for ``K[0,1]`` + ``V[0..31]`` + ``decay``/``beta``;
       CTA ``1`` writes ``inter_conv``/``compact_verify_k`` for ``K[2], Q`` + ``V[32..63]``!
     - **Phase-3 Hardware DSMEM Gated RMSNorm (`STAS.128`)**:
       Each CTA reduces its `W` 32-element half-sums in 4 warps and exchanges all `W` partial
       ``sum_sq`` floats (`16 B`) with its peer CTA in **ONE `st.async.shared::cluster.v4.b32`
       (`STAS.128`)** (~20 cycles, **0 B global workspace**, **0 global atomics**!), then writes
       coalesced 128-bit BF16 (`STG.E.128`) or exact 128x4-swizzled MXFP8 outputs!
     - **SMEM & Occupancy**: `23,296 B` (`W=4` FP32 -> `24 KiB` hw -> up to `9 CTAs/SM` by SMEM)
       and **strict `40` regs/thread (`6 CTAs/SM = 48 warps/SM = 75%` occupancy = `456` pairs/wave)**!

  2. **Ultra-Lean Non-Cluster Single-CTA Mode (``mode == "single"``, auto for ``B * H > 456``, or opt-in via
  ``sm103_default``)**:
     - **Zero-Cluster (`cluster=(1,1,1)`, `grid=(B*H, 1, 1)`, `256` threads) at `6 CTAs/SM = 912` full pairs/wave!**
     - **Reuses ONE single 16 KiB (FP32) / 8 KiB (BF16) 1D TMA state buffer across both passes**:
       Pass 0's 16 KiB 1D TMA overlaps Phase-1 Conv; as soon as Pass 0 loads `s_state` into
       registers (`4 x LDS.128`), `tid == 0` immediately launches Pass 1's 16 KiB 1D TMA into the
       same buffer WHILE all 256 threads execute Pass 0's recurrence!
     - **Eliminates `B=16` (`640 <= 912` -> 1 SINGLE WAVE!) and `B=32` (`1,280 / 912 = 1.40` -> 2 waves instead of 3!)
     tail waves** with **ZERO cluster overhead** (`24,064 B` SMEM, **strict `40` regs/thread = `6 CTAs/SM`**, **0 B
     spills**!).
     - Instant A/B between `"vsplit"` (2-CTA `cluster=(2,1,1)`), `"single"` (1-CTA `6 CTAs/SM`),
       `"auto"` (`vsplit` for `B * H <= 456`, `single` for `B * H > 456`), and `"0"` (rollback to `v2`)!

  3. **Mathematically Verified 1-Way (0 Bank Conflict) SMEM Access + 2x Fewer Inner-Loop LDS + Packed `FFMA2`**:
     - Thread mapping `v_row = tid >> 3` (`0..31`), `k_grp = tid & 7` (`0..7`) owns
       `k in [k_grp*8 .. k_grp*8+7]` and `[64 + k_grp*8 .. 64 + k_grp*8+7]`:
       * `s_kvq` BF16 inner-loop K & Q loads use **2 x `LDS.128`** at `k_grp * 16` and `128 + k_grp * 16`
         -> **exact 1-way (32/32 distinct banks, 0 conflicts)** and **2x fewer LDS instructions** than `v2`!
       * `s_state` FP32 load/store uses bank-permuted offsets `k_grp*32 + (k_grp>>2)*16` and `^16`
         (with a 2-select register swap for `k_grp >= 4`) -> **exact 1-way (32/32 distinct banks, 0 conflicts)**!
       * `s_state` BF16 load/store uses `k_grp*16` and `128 + k_grp*16` -> **exact 1-way (0 conflicts)**!
     - Both dot-product (`_dot16_i64`) AND Householder rank-1 update (`_upd8_i64`) AND query readout
       execute via Blackwell packed **`FFMA2`** / **`FMUL2`** on 8 `Int64`-paired state registers;
       all `W * 4` L2 `inv_norm` scalars are precomputed ONCE in 16 lanes of warp 0 (eliminating
       `256x` redundant inner-loop `MUFU.RSQ`!).

Dispatch & Rollback:
  - Controlled by ``sm103_default`` (default ``"1"`` ON strictly for
    ``B * H >= 152``, ``DK == 128``, ``DV == 64``, ``M == 3``, ``KERNEL_W == 4``, ``W in {1..4}``,
    ``state.dtype in {float32, bfloat16}``, ``proj/conv == bfloat16``).
  - Sub-mode selector ``sm103_default`` in ``{"auto", "vsplit", "single"}``
    (default ``"auto"``: calibrated hybrid routing — 2-CTA ``cluster=(2,1,1)`` V-split for
    ``B * H <= 456``, 6-CTA/SM single-CTA for ``B * H > 456`` — with explicit ``"vsplit"`` /
    ``"single"`` overrides for 1-command silicon A/B!).
  - Setting ``sm103_default`` instantaneously rolls back to SM103 ``v2``
    (``gdp_decode_dep_cutedsl.py``) with zero rebuild and zero side effects.

NOTE: Do NOT add ``from __future__ import annotations`` — keeps CuTe-DSL 4.8.0 JIT annotations intact.
"""

import logging
import math
import os
import threading
from typing import Any, Optional, Tuple

import torch
from torch.nn import functional as F

_LOGGER = logging.getLogger(__name__)

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from cutlass.cutlass_dsl import T as _MT
    from cutlass.cutlass_dsl import dsl_user_op as _dsl_user_op

    try:
        from cutlass.memory import SmemAllocator as _SmemAllocator
    except ImportError:  # pragma: no cover - fallback for older cutlass-dsl releases
        from cutlass.utils import SmemAllocator as _SmemAllocator

    _HAS_CUTEDSL = True
except Exception:  # pragma: no cover - CPU environments without nvidia-cutlass-dsl
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    BFloat16 = None  # type: ignore[assignment]
    Float32 = None  # type: ignore[assignment]
    Int32 = None  # type: ignore[assignment]
    Int64 = None  # type: ignore[assignment]
    _llvm = None  # type: ignore[assignment]
    make_fake_stream = None  # type: ignore[assignment]
    make_fake_tensor = None  # type: ignore[assignment]
    _MT = None  # type: ignore[assignment]
    _SmemAllocator = None  # type: ignore[assignment]

    def _dsl_user_op(fn):  # type: ignore[misc]
        return fn

    _HAS_CUTEDSL = False


# ===========================================================================
# Environment Toggles & Fixed ML5 GDP Geometry Constants
# ===========================================================================

#: Master env toggle for SM103 DEP GDP Decode/Verify v4 (default ON ``"1"``; ``"0"`` -> v2).

#: Sub-mode selector: ``"auto"`` (default: calibrated hybrid — 2-CTA cluster V-split for
#: ``B * H <= 456``, 6-CTA/SM non-cluster single-CTA for ``B * H > 456``),
#: ``"vsplit"`` (force 2-CTA cluster=(2,1,1) V-split), or ``"single"`` (force 6-CTA/SM non-cluster).

#: Optional PDL toggle for v4 launches (default OFF ``"0"`` to match v2; opt-in ``"1"`` for A/B).

#: Minimum ``B * H`` routed to DEP GDP Decode v4 in ``mode == "auto"`` (GB300 SM count = 152).
SM103_DEP_GDP_V4_MIN_BH = 152

#: Target occupancy for both v4 kernel paths: 6 CTAs/SM x 8 warps/CTA = 48 warps/SM (75.0% occ) @ <= 40 regs!
SM103_DEP_GDP_V4_CTAS_PER_SM = 6

#: Silicon-calibrated 1-wave capacity crossover for 2-CTA V-Split on 152-SM GB300:
#: ``6 CTAs/SM * 152 SMs / 2 CTAs/pair = 456`` pairs/wave.
#: ``B * H <= 456`` fits in 1 single half-latency V-Split wave; ``B * H > 456`` switches to
#: 1-CTA ``single`` (``912`` full pairs/wave, zero cluster overhead).
SM103_DEP_GDP_V4_VSPLIT_MAX_BH = 456

_DK = 128
_DV = 64
_BLOCK_V = 32
_M_SUBSTEPS = 3
_KERNEL_W = 4
_NTHR = (
    256  # 8 warps/CTA: v_row = tid >> 3 (0..31), k_grp = tid & 7 (0..7, 16 k-elems = 8 Int64 pairs)
)
_QSCALE = 1.0 / math.sqrt(_DK)  # 0.08838834764831845
_E4M3_RCP = 1.0 / 448.0
_SUPPORTED_WIDTHS = (1, 2, 3, 4)
_VALID_V4_MODES = ("auto", "vsplit", "single")


def dep_gdp_decode_v4_enabled(*, default: bool = True) -> bool:
    """Return True (DEP GDP decode v4 is enabled on SM103)."""
    return bool(default)


def dep_gdp_decode_v4_mode(*, default: str = "auto") -> str:
    """Return the calibrated DEP GDP decode v4 variant selector (auto)."""
    return default


def dep_gdp_decode_v4_pdl_enabled(*, default: bool = False) -> bool:
    """Return False (DEP GDP decode v4 PDL overlap is disabled on SM103)."""
    return bool(default)


def resolve_dep_gdp_v4_variant(
    *,
    width: int,
    compact_verify: bool,
    v4_mode: Optional[str] = None,
    n_pairs: Optional[int] = None,
) -> str:
    """Resolve concrete v4 kernel variant (``"vsplit"`` or ``"single"``) for ``(width, compact_verify, n_pairs)``.

    - ``v4_mode == "vsplit"``: 2-CTA ``cluster=(2,1,1)`` V-split (valid for all ``W in {1..4}``,
      both compact_verify and full_ssm!).
    - ``v4_mode == "single"``: 1-CTA ``cluster=(1,1,1)`` 6-CTA/SM reused-16KiB 1D-TMA (valid for all
      ``W in {1..4}``, both compact_verify and full_ssm!).
    - ``v4_mode == "auto"`` (default, silicon-calibrated hybrid mode gate):
      * When ``n_pairs`` (``B * H``) is provided:
        - ``n_pairs <= 456`` (``SM103_DEP_GDP_V4_VSPLIT_MAX_BH``; ``B <= 11`` for ``H=40``,
          including DEP4 ``c=32 / B=8``, for BOTH ``W > 1`` and ``W == 1``!): **``"vsplit"``**
          (fits cleanly inside 1 half-latency wave of ``6 CTAs/SM * 152 SMs / 2 = 456`` pairs!).
        - ``n_pairs > 456`` (``B >= 12`` for ``H=40``, including DEP4 ``c=64 / B=16``,
          ``c=128 / B=32``, ``B=48/64``): **``"single"``** (``912`` full pairs/wave with zero
          cluster overhead — eliminates ``vsplit``'s 2nd-wave cliff at ``B=12..15`` and maximizes
          speedup ``-408..-735 us/40L`` at ``B >= 16``!).
      * When ``n_pairs is None`` (legacy callers without shape): falls back to
        ``"vsplit"`` if ``width > 1`` else ``"single"``.
    """
    m = dep_gdp_decode_v4_mode() if v4_mode is None else str(v4_mode).strip().lower()
    if m == "vsplit":
        return "vsplit"
    if m == "single":
        return "single"
    if n_pairs is not None:
        return "vsplit" if int(n_pairs) <= SM103_DEP_GDP_V4_VSPLIT_MAX_BH else "single"
    return "vsplit" if int(width) > 1 else "single"


def can_use_dep_gdp_decode_v4(
    *,
    mode: str,
    batch: int,
    heads: int,
    width: int,
    m: int,
    dk: int,
    dv: int,
    kernel_w: int,
    state_dtype: torch.dtype,
    proj_dtype: torch.dtype = torch.bfloat16,
    conv_dtype: torch.dtype = torch.bfloat16,
    return_mxfp8: bool = False,
    is_cuda: bool = True,
    sm_count: int = SM103_DEP_GDP_V4_MIN_BH,
    enabled: Optional[bool] = None,
    has_cutedsl: Optional[bool] = None,
) -> bool:
    """Strict dispatch gate for SM103 DEP GDP Decode/Verify v4.

    - Active when ``mode == "auto"`` and ``sm103_default`` is ON (default
      ``"1"``) AND ``batch * heads >= sm_count`` (``152`` on GB300), OR when explicitly forced via
      ``mode == "v4"``.
    - Dedicated kill-switch ``sm103_default`` (default ``"1"``; set ``"0"``
      for instant rollback to SM103 ``v2`` ``gdp_decode_dep_cutedsl.py``). When ``enabled is None``
      and ``sm103_default`` is explicitly set without an explicit
      ``sm103_default`` override, ``mode == "auto"`` also yields cleanly so
      existing SM103 rollback harnesses comparing against Triton ``2launch_splitv`` remain 100%
      exact!
    - NEVER intercepts ``B * H < 152`` in ``mode == "auto"`` (preserves low-``B*H`` TEP v3 /
      ``2launch_splitv`` routing).
    - Exact geometry: ``dk == 128, dv == 64, m == 3, kernel_w == 4, width in {1, 2, 3, 4}``,
      ``state_dtype in (float32, bfloat16)``, ``proj_dtype == conv_dtype == bfloat16``.
    - For ``return_mxfp8=True``, requires ``((heads * dv) // 32) % 4 == 0``.
    """
    cutedsl_ok = _HAS_CUTEDSL if has_cutedsl is None else bool(has_cutedsl)
    if not cutedsl_ok or not is_cuda:
        return False
    if mode not in ("auto", "v4"):
        return False
    gate_on = dep_gdp_decode_v4_enabled() if enabled is None else bool(enabled)
    if mode == "auto":
        if not gate_on:
            return False
    if (
        int(batch) <= 0
        or int(heads) <= 0
        or int(width) not in _SUPPORTED_WIDTHS
        or int(m) != _M_SUBSTEPS
        or int(dk) != _DK
        or int(dv) != _DV
        or int(kernel_w) != _KERNEL_W
        or state_dtype not in (torch.float32, torch.bfloat16)
        or proj_dtype != torch.bfloat16
        or conv_dtype != torch.bfloat16
    ):
        return False
    if return_mxfp8 and ((int(heads) * int(dv)) // 32) % 4 != 0:
        return False
    if mode == "v4":
        return True
    return int(batch) * int(heads) >= int(sm_count)


# ===========================================================================
# Exact Dynamic SMEM Layout & Alignment Helpers
# ===========================================================================


def _pad_up(x: int, align: int) -> int:
    return ((int(x) + align - 1) // align) * align


def _vsplit_smem_offsets(state_bf16: bool, tokens: int) -> dict[str, int]:
    """Exact 16-/128-byte aligned dynamic SMEM layout for 2-CTA ``cluster=(2,1,1)`` V-split v4.

    All regions live inside ONE flat 128B-aligned byte array (``sb`` = 1 uniform register!):
      - ``s_state``: ``32 * 128 * (2 or 4)`` = ``8,192 B`` (BF16) or ``16,384 B`` (FP32)
      - ``s_kvq``  : ``2 * (tokens * 512 B)`` (Half 0 = K0,K1; Half 1 = K2,Q — both 512B-aligned
                     for ``cp.async.bulk.shared::cluster.shared::cta``!)
      - ``s_v``    : ``pad_up(tokens * 3 * 32 * 2, 128)`` (V_half for this CTA)
      - ``s_work`` : ``1,536 B`` (Phase 1: ``8 * 192 B`` warp convpack; Phase 2: ``[0..tokens*128)``
                     gated FP32 + ``[1024..1088)`` precomputed ``inv_norm`` — strictly disjoint!)
      - ``s_meta`` : ``2 * (tokens * 32 B)`` K/Q partials (16B-aligned per half for DSMEM swap!)
                     + ``decay`` (16 B) + ``beta`` (48 B) + ``rms`` (16 B) + ``peer_sq`` (16 B,
                     16B-aligned for ``STAS.128``!) + ``ptrs`` (32 B) + ``bars`` (32 B: 3 mbarriers)
    """
    tok = max(1, int(tokens))
    st_bytes = _BLOCK_V * _DK * (2 if state_bf16 else 4)
    half_kvq_b = tok * 2 * _DK * 2  # tok * 512 B (multiple of 512 >= 16!)
    half_meta_b = tok * 2 * 4 * 4  # tok * 32 B (multiple of 32 >= 16!)
    off_kvq = st_bytes
    off_v = off_kvq + 2 * half_kvq_b
    off_work = off_v + _pad_up(tok * _M_SUBSTEPS * _BLOCK_V * 2, 128)
    off_invn = off_work + 1024
    off_meta = off_work + 1536
    off_dec = off_meta + 2 * half_meta_b
    off_beta = off_dec + 16
    off_rms = off_beta + 48
    off_psq = off_rms + 16  # always 16-byte aligned!
    off_ptrs = off_psq + 16
    off_bars = off_ptrs + 32
    total = _pad_up(off_bars + 32, 128)
    return {
        "st_bytes": st_bytes,
        "half_kvq_b": half_kvq_b,
        "half_meta_b": half_meta_b,
        "off_kvq": off_kvq,
        "off_v": off_v,
        "off_work": off_work,
        "off_invn": off_invn,
        "off_meta": off_meta,
        "off_dec": off_dec,
        "off_beta": off_beta,
        "off_rms": off_rms,
        "off_psq": off_psq,
        "off_ptrs": off_ptrs,
        "off_bars": off_bars,
        "total": total,
    }


def _single_smem_offsets(state_bf16: bool, tokens: int) -> dict[str, int]:
    """Exact 128-byte aligned dynamic SMEM layout for 1-CTA ``6 CTAs/SM`` reused-16KiB 1D-TMA v4."""
    tok = max(1, int(tokens))
    st_bytes = _BLOCK_V * _DK * (2 if state_bf16 else 4)
    off_k = st_bytes
    off_v = off_k + tok * _M_SUBSTEPS * _DK * 2
    off_q = off_v + tok * _M_SUBSTEPS * _DV * 2
    off_work = _pad_up(off_q + tok * _DK * 2, 128)
    off_invn = off_work + 1024  # gated uses [0..tok*256) <= 1024 B -> disjoint!
    off_meta = off_work + 1536
    off_dec = off_meta + tok * 64
    off_beta = off_dec + 16
    off_rms = off_beta + 48
    off_ptrs = off_rms + 32
    off_bars = off_ptrs + 32
    total = _pad_up(off_bars + 32, 128)
    return {
        "st_bytes": st_bytes,
        "off_k": off_k,
        "off_v": off_v,
        "off_q": off_q,
        "off_work": off_work,
        "off_invn": off_invn,
        "off_meta": off_meta,
        "off_dec": off_dec,
        "off_beta": off_beta,
        "off_rms": off_rms,
        "off_ptrs": off_ptrs,
        "off_bars": off_bars,
        "total": total,
    }


def smem_bytes_for_v4_config(
    state_is_bf16: bool,
    *,
    tokens: int = 4,
    variant: str = "vsplit",
) -> int:
    """Return exact dynamic shared memory bytes for a v4 ``(state_is_bf16, tokens, variant)`` config."""
    if variant == "vsplit":
        return _vsplit_smem_offsets(state_is_bf16, tokens)["total"]
    return _single_smem_offsets(state_is_bf16, tokens)["total"]


def _r128c4_sf_offset_py(row: int, kb: int, padded_k_blocks: int) -> int:
    """Exact CUTLASS/FlashInfer 128x4 swizzled MXFP8 scale byte offset."""
    return (
        (row // 128) * (128 * padded_k_blocks)
        + (kb // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (kb % 4)
    )


def _tma_1d_compatible_state_4d(t: torch.Tensor, heads: int, dv: int, dk: int) -> bool:
    """Verify ``[slots, H, DV, DK]`` state supports contiguous 16-byte-aligned 1D TMA half-state bulk copy."""
    if t.ndim != 4 or t.shape[1:] != (heads, dv, dk) or t.shape[0] <= 0:
        return False
    elem_b = t.element_size()
    if t.stride(3) != 1 or t.stride(2) != dk:
        return False
    if (t.data_ptr() % 16) != 0:
        return False
    return ((t.stride(1) * elem_b) % 16) == 0 and ((t.stride(0) * elem_b) % 16) == 0


def _tma_1d_compatible_inter_ssm_5d(
    t: torch.Tensor, width: int, heads: int, dv: int, dk: int, dtype: torch.dtype
) -> bool:
    """Verify ``[rows, W, H, DV, DK]`` intermediate SSM supports 16-byte-aligned 1D TMA store."""
    if t.ndim != 5 or t.shape[1:] != (width, heads, dv, dk) or t.shape[0] <= 0 or t.dtype != dtype:
        return False
    elem_b = t.element_size()
    if t.stride(4) != 1 or t.stride(3) != dk:
        return False
    if (t.data_ptr() % 16) != 0:
        return False
    return (
        ((t.stride(2) * elem_b) % 16) == 0
        and ((t.stride(1) * elem_b) % 16) == 0
        and ((t.stride(0) * elem_b) % 16) == 0
    )


def _aligned_conv_pool_3d(t: torch.Tensor) -> bool:
    if t.ndim != 3 or t.dtype != torch.bfloat16 or t.stride(2) != 1 or t.stride(1) != 3:
        return False
    return (t.data_ptr() % 16) == 0 and ((t.stride(0) * 2) % 16) == 0


def _aligned_inter_conv_4d(t: torch.Tensor) -> bool:
    if t.ndim != 4 or t.dtype != torch.bfloat16 or t.stride(3) != 1 or t.stride(2) != 3:
        return False
    return (
        (t.data_ptr() % 16) == 0 and ((t.stride(0) * 2) % 16) == 0 and ((t.stride(1) * 2) % 16) == 0
    )


def _aligned_compact_kv_5d(t: torch.Tensor, heads: int, dim: int) -> bool:
    if t.ndim != 5 or t.dtype != torch.bfloat16:
        return False
    if t.stride(4) != 1 or t.stride(3) != dim or t.stride(2) != heads * dim:
        return False
    return (
        (t.data_ptr() % 16) == 0 and ((t.stride(0) * 2) % 16) == 0 and ((t.stride(1) * 2) % 16) == 0
    )


def _is_stream_capturing(device: torch.device) -> bool:
    if not torch.cuda.is_available() or device.type != "cuda":
        return False
    try:
        with torch.cuda.device(device):
            return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


# ===========================================================================
# Inline PTX Helpers (ZERO ~{memory}, 1-Way 0-Bank-Conflict, 8x Int64 f32x2)
# ===========================================================================

if _HAS_CUTEDSL:

    def _asm(ret: Any, args: list[Any], ptx: str, cons: str, side: bool, loc: Any, ip: Any) -> Any:
        return _llvm.inline_asm(
            ret,
            [a.ir_value(loc=loc, ip=ip) for a in args],
            ptx,
            cons,
            has_side_effects=side,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _f32op(ptx: str, nargs: int) -> Any:
        cons = "=f" + ",f" * nargs

        @_dsl_user_op
        def op(*args: Any, loc: Any = None, ip: Any = None) -> Float32:
            return Float32(_asm(_MT.f32(), [Float32(a) for a in args], ptx, cons, False, loc, ip))

        return op

    _fma = _f32op("fma.rn.f32 $0, $1, $2, $3;", 3)
    _mul = _f32op("mul.rn.f32 $0, $1, $2;", 2)
    _add = _f32op("add.rn.f32 $0, $1, $2;", 2)
    _sub = _f32op("sub.rn.f32 $0, $1, $2;", 2)
    _maxf = _f32op("max.f32 $0, $1, $2;", 2)
    _absf = _f32op("abs.f32 $0, $1;", 1)
    _expf = _f32op(
        "{\n\t.reg .f32 t;\n\tmul.rn.f32 t, $1, 0f3FB8AA3B;\n\tex2.approx.f32 $0, t;\n\t}",
        1,
    )
    _lg2 = _f32op("lg2.approx.f32 $0, $1;", 1)
    _rcp = _f32op("rcp.approx.ftz.f32 $0, $1;", 1)
    _rsqrt = _f32op("rsqrt.approx.ftz.f32 $0, $1;", 1)
    _bf16r = _f32op(
        "{\n\t.reg .b16 b, z;\n\tmov.b16 z, 0;\n\tcvt.rn.bf16.f32 b, $1;\n\tmov.b32 $0, {z, b};\n\t}",
        1,
    )

    @_dsl_user_op
    def _f32_to_i32(v: Any, *, loc: Any = None, ip: Any = None) -> Int32:
        return Int32(_asm(_MT.i32(), [Float32(v)], "mov.b32 $0, $1;", "=r,f", False, loc, ip))

    @_dsl_user_op
    def _i32_to_f32(v: Any, *, loc: Any = None, ip: Any = None) -> Float32:
        return Float32(_asm(_MT.f32(), [Int32(v)], "mov.b32 $0, $1;", "=f,r", False, loc, ip))

    @_dsl_user_op
    def _mul_pair_i64(p: Any, s: Any, *, loc: Any = None, ip: Any = None) -> Int64:
        """Packed Blackwell ``FMUL2`` scaling an ``f32x2`` pair stored in an ``Int64``."""
        return Int64(
            _llvm.inline_asm(
                _MT.i64(),
                [Int64(p).ir_value(loc=loc, ip=ip), Float32(s).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .b64 vs;\n\tmov.b64 vs, {$2, $2};\n\tmul.rn.f32x2 $0, $1, vs;\n\t}",
                "=l,l,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @_dsl_user_op
    def _dot16_i64(
        kb0: Any,
        p0: Any,
        p1: Any,
        p2: Any,
        p3: Any,
        p4: Any,
        p5: Any,
        p6: Any,
        p7: Any,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> Float32:
        """Fused 2x ``LDS.128`` (exact 1-way 0-bank-conflict) + 8x packed ``FFMA2`` + 8-lane ``SHFL.BFLY`` dot product.

        Reads 8 BF16 elements from ``[kb0]`` (``k_grp*16``) and 8 BF16 elements from ``[kb0+128]``
        (``128 + k_grp*16``) with **exact 1-way (0 bank conflict)** SMEM access, multiplies and
        accumulates against the 8 ``f32x2`` state pairs ``p0..p7`` using Blackwell ``FMUL2`` +
        7x ``FFMA2``, and performs the 3-step 8-lane butterfly sum.
        """
        return Float32(
            _llvm.inline_asm(
                _MT.f32(),
                [Int32(kb0).ir_value(loc=loc, ip=ip)]
                + [Int64(x).ir_value(loc=loc, ip=ip) for x in (p0, p1, p2, p3, p4, p5, p6, p7)],
                "{\n\t.reg .b32 u0, u1, u2, u3, lo, hi;\n\t.reg .b64 vb, vc;\n\t.reg .f32 d0, d1, dp, t;\n\t"
                "ld.shared.v4.b32 {u0, u1, u2, u3}, [$1];\n\t"
                "shl.b32 lo, u0, 16; and.b32 hi, u0, 0xffff0000; mov.b64 vb, {lo, hi}; mul.rn.f32x2 vc, $2, vb;\n\t"
                "shl.b32 lo, u1, 16; and.b32 hi, u1, 0xffff0000; mov.b64 vb, {lo, hi}; fma.rn.f32x2 vc, $3, vb, vc;\n\t"
                "shl.b32 lo, u2, 16; and.b32 hi, u2, 0xffff0000; mov.b64 vb, {lo, hi}; fma.rn.f32x2 vc, $4, vb, vc;\n\t"
                "shl.b32 lo, u3, 16; and.b32 hi, u3, 0xffff0000; mov.b64 vb, {lo, hi}; fma.rn.f32x2 vc, $5, vb, vc;\n\t"
                "ld.shared.v4.b32 {u0, u1, u2, u3}, [$1+128];\n\t"
                "shl.b32 lo, u0, 16; and.b32 hi, u0, 0xffff0000; mov.b64 vb, {lo, hi}; fma.rn.f32x2 vc, $6, vb, vc;\n\t"
                "shl.b32 lo, u1, 16; and.b32 hi, u1, 0xffff0000; mov.b64 vb, {lo, hi}; fma.rn.f32x2 vc, $7, vb, vc;\n\t"
                "shl.b32 lo, u2, 16; and.b32 hi, u2, 0xffff0000; mov.b64 vb, {lo, hi}; fma.rn.f32x2 vc, $8, vb, vc;\n\t"
                "shl.b32 lo, u3, 16; and.b32 hi, u3, 0xffff0000; mov.b64 vb, {lo, hi}; fma.rn.f32x2 vc, $9, vb, vc;\n\t"
                "mov.b64 {d0, d1}, vc;\n\t"
                "add.rn.f32 dp, d0, d1;\n\t"
                "shfl.sync.bfly.b32 t, dp, 1, 31, 0xffffffff; add.rn.f32 dp, dp, t;\n\t"
                "shfl.sync.bfly.b32 t, dp, 2, 31, 0xffffffff; add.rn.f32 dp, dp, t;\n\t"
                "shfl.sync.bfly.b32 t, dp, 4, 31, 0xffffffff; add.rn.f32 $0, dp, t;\n\t}",
                "=f,r,l,l,l,l,l,l,l,l",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @_dsl_user_op
    def _householder_step16_i64(
        kb0: Any,
        inv_kn: Any,
        bj: Any,
        val_v: Any,
        p0: Any,
        p1: Any,
        p2: Any,
        p3: Any,
        p4: Any,
        p5: Any,
        p6: Any,
        p7: Any,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> Tuple[Int64, Int64, Int64, Int64, Int64, Int64, Int64, Int64]:
        """Single-block fused Householder substep: **3x `LDS.128` (4 temp regs MAX!) + 16x `FFMA2` + STRICT 0 B
        spills!**

        Uses ONLY 4 transient K registers (`u0..u3`, reused across both half-chunks; ``ld.volatile``
        on the second-half reload prevents ``ptxas`` from CSE-hoisting all 16 unpacked K floats across
        the ``SHFL.BFLY`` barrier!), guaranteeing **strict <= 40 regs / 0 B STACK / 0 B SPILLS across
        ALL vsplit + single variants (including W=1 BF16!)**!
        """
        out = _llvm.inline_asm(
            _llvm.StructType.get_literal([_MT.i64()] * 8),
            [
                Int32(kb0).ir_value(loc=loc, ip=ip),
                Float32(inv_kn).ir_value(loc=loc, ip=ip),
                Float32(bj).ir_value(loc=loc, ip=ip),
                Float32(val_v).ir_value(loc=loc, ip=ip),
            ]
            + [Int64(x).ir_value(loc=loc, ip=ip) for x in (p0, p1, p2, p3, p4, p5, p6, p7)],
            "{\n\t.reg .b32 u0, u1, u2, u3, lo, hi;\n\t"
            ".reg .b64 vk, vc, vs;\n\t.reg .f32 d0, d1, dp, t, ds;\n\t"
            "ld.shared.v4.b32 {u0, u1, u2, u3}, [$8];\n\t"
            "shl.b32 lo, u0, 16; and.b32 hi, u0, 0xffff0000; mov.b64 vk, {lo, hi}; mul.rn.f32x2 vc, $12, vk;\n\t"
            "shl.b32 lo, u1, 16; and.b32 hi, u1, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 vc, $13, vk, vc;\n\t"
            "shl.b32 lo, u2, 16; and.b32 hi, u2, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 vc, $14, vk, vc;\n\t"
            "shl.b32 lo, u3, 16; and.b32 hi, u3, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 vc, $15, vk, vc;\n\t"
            "ld.shared.v4.b32 {u0, u1, u2, u3}, [$8+128];\n\t"
            "shl.b32 lo, u0, 16; and.b32 hi, u0, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 vc, $16, vk, vc;\n\t"
            "shl.b32 lo, u1, 16; and.b32 hi, u1, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 vc, $17, vk, vc;\n\t"
            "shl.b32 lo, u2, 16; and.b32 hi, u2, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 vc, $18, vk, vc;\n\t"
            "shl.b32 lo, u3, 16; and.b32 hi, u3, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 vc, $19, vk, vc;\n\t"
            "mov.b64 {d0, d1}, vc;\n\t"
            "add.rn.f32 dp, d0, d1;\n\t"
            "shfl.sync.bfly.b32 t, dp, 1, 31, 0xffffffff; add.rn.f32 dp, dp, t;\n\t"
            "shfl.sync.bfly.b32 t, dp, 2, 31, 0xffffffff; add.rn.f32 dp, dp, t;\n\t"
            "shfl.sync.bfly.b32 t, dp, 4, 31, 0xffffffff; add.rn.f32 dp, dp, t;\n\t"
            "mul.rn.f32 t, dp, $9;\n\t"
            "sub.rn.f32 t, $11, t;\n\t"
            "mul.rn.f32 t, t, $10;\n\t"
            "mul.rn.f32 ds, t, $9;\n\t"
            "mov.b64 vs, {ds, ds};\n\t"
            "ld.volatile.shared.v4.b32 {u0, u1, u2, u3}, [$8+128];\n\t"
            "shl.b32 lo, u0, 16; and.b32 hi, u0, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 $4, vk, vs, $16;\n\t"
            "shl.b32 lo, u1, 16; and.b32 hi, u1, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 $5, vk, vs, $17;\n\t"
            "shl.b32 lo, u2, 16; and.b32 hi, u2, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 $6, vk, vs, $18;\n\t"
            "shl.b32 lo, u3, 16; and.b32 hi, u3, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 $7, vk, vs, $19;\n\t"
            "ld.volatile.shared.v4.b32 {u0, u1, u2, u3}, [$8];\n\t"
            "shl.b32 lo, u0, 16; and.b32 hi, u0, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 $0, vk, vs, $12;\n\t"
            "shl.b32 lo, u1, 16; and.b32 hi, u1, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 $1, vk, vs, $13;\n\t"
            "shl.b32 lo, u2, 16; and.b32 hi, u2, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 $2, vk, vs, $14;\n\t"
            "shl.b32 lo, u3, 16; and.b32 hi, u3, 0xffff0000; mov.b64 vk, {lo, hi}; fma.rn.f32x2 $3, vk, vs, $15;\n\t}",
            "=l,=l,=l,=l,=l,=l,=l,=l,r,f,f,f,0,1,2,3,4,5,6,7",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Int64(_llvm.extractvalue(_MT.i64(), out, [i], loc=loc, ip=ip)) for i in range(8)
        )

    @_dsl_user_op
    def _scale8_i64(
        dec: Any,
        p0: Any,
        p1: Any,
        p2: Any,
        p3: Any,
        p4: Any,
        p5: Any,
        p6: Any,
        p7: Any,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> Tuple[Int64, Int64, Int64, Int64, Int64, Int64, Int64, Int64]:
        """In-place 8x ``FMUL2`` decay scaling on ``p0..p7`` (0 extra registers!)."""
        out = _llvm.inline_asm(
            _llvm.StructType.get_literal([_MT.i64()] * 8),
            [Float32(dec).ir_value(loc=loc, ip=ip)]
            + [Int64(x).ir_value(loc=loc, ip=ip) for x in (p0, p1, p2, p3, p4, p5, p6, p7)],
            "{\n\t.reg .b64 vs;\n\tmov.b64 vs, {$8, $8};\n\t"
            "mul.rn.f32x2 $0, $9, vs;\n\tmul.rn.f32x2 $1, $10, vs;\n\t"
            "mul.rn.f32x2 $2, $11, vs;\n\tmul.rn.f32x2 $3, $12, vs;\n\t"
            "mul.rn.f32x2 $4, $13, vs;\n\tmul.rn.f32x2 $5, $14, vs;\n\t"
            "mul.rn.f32x2 $6, $15, vs;\n\tmul.rn.f32x2 $7, $16, vs;\n\t}",
            "=l,=l,=l,=l,=l,=l,=l,=l,f,0,1,2,3,4,5,6,7",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Int64(_llvm.extractvalue(_MT.i64(), out, [i], loc=loc, ip=ip)) for i in range(8)
        )

    @_dsl_user_op
    def _unpack_bf16x8_to_i64x4(
        saddr: Any, *, loc: Any = None, ip: Any = None
    ) -> Tuple[Int64, Int64, Int64, Int64]:
        """Load 8 BF16 state elements (16 B) via 1-way ``LDS.128`` and unpack to 4 ``f32x2`` ``Int64`` pairs."""
        out = _llvm.inline_asm(
            _llvm.StructType.get_literal([_MT.i64()] * 4),
            [Int32(saddr).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b32 u0, u1, u2, u3, lo, hi;\n\t"
            "ld.shared.v4.b32 {u0, u1, u2, u3}, [$4];\n\t"
            "shl.b32 lo, u0, 16; and.b32 hi, u0, 0xffff0000; mov.b64 $0, {lo, hi};\n\t"
            "shl.b32 lo, u1, 16; and.b32 hi, u1, 0xffff0000; mov.b64 $1, {lo, hi};\n\t"
            "shl.b32 lo, u2, 16; and.b32 hi, u2, 0xffff0000; mov.b64 $2, {lo, hi};\n\t"
            "shl.b32 lo, u3, 16; and.b32 hi, u3, 0xffff0000; mov.b64 $3, {lo, hi};\n\t}",
            "=l,=l,=l,=l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            Int64(_llvm.extractvalue(_MT.i64(), out, [0], loc=loc, ip=ip)),
            Int64(_llvm.extractvalue(_MT.i64(), out, [1], loc=loc, ip=ip)),
            Int64(_llvm.extractvalue(_MT.i64(), out, [2], loc=loc, ip=ip)),
            Int64(_llvm.extractvalue(_MT.i64(), out, [3], loc=loc, ip=ip)),
        )

    @_dsl_user_op
    def _pack_i64x4_to_bf16x8_sts(
        saddr: Any, p0: Any, p1: Any, p2: Any, p3: Any, *, loc: Any = None, ip: Any = None
    ) -> None:
        """Pack 4 ``f32x2`` ``Int64`` pairs into 8 BF16 elements and store via 1-way ``STS.128``."""
        _llvm.inline_asm(
            None,
            [Int32(saddr).ir_value(loc=loc, ip=ip)]
            + [Int64(x).ir_value(loc=loc, ip=ip) for x in (p0, p1, p2, p3)],
            "{\n\t.reg .f32 f0, f1;\n\t.reg .b32 w0, w1, w2, w3;\n\t"
            "mov.b64 {f0, f1}, $1; cvt.rn.bf16x2.f32 w0, f1, f0;\n\t"
            "mov.b64 {f0, f1}, $2; cvt.rn.bf16x2.f32 w1, f1, f0;\n\t"
            "mov.b64 {f0, f1}, $3; cvt.rn.bf16x2.f32 w2, f1, f0;\n\t"
            "mov.b64 {f0, f1}, $4; cvt.rn.bf16x2.f32 w3, f1, f0;\n\t"
            "st.shared.v4.b32 [$0], {w0, w1, w2, w3};\n\t}",
            "r,l,l,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _evict_first() -> Int64:
        return cute.arch.inline_ptx(
            "createpolicy.fractional.L2::evict_first.b64 {$w0}, 1.0;",
            write_only_types=[Int64],
            read_only_args=[],
        )

    def _ld_s32(addr: Any) -> Int32:
        return cute.arch.inline_ptx(
            "ld.global.s32 {$w0}, [{$r0}];",
            write_only_types=[Int32],
            read_only_args=[Int64(addr)],
        )

    def _ld_f32_nc(addr: Any) -> Float32:
        return cute.arch.inline_ptx(
            "ld.global.nc.f32 {$w0}, [{$r0}];",
            write_only_types=[Float32],
            read_only_args=[Int64(addr)],
        )

    def _ld_bf16(addr: Any) -> Float32:
        return cute.arch.inline_ptx(
            "{\n\t.reg .b16 h, z;\n\tmov.b16 z, 0;\n\tld.global.b16 h, [{$r0}];\n\t"
            "mov.b32 {$w0}, {z, h};\n\t}",
            write_only_types=[Float32],
            read_only_args=[Int64(addr)],
        )

    def _ld_bf16_nc(addr: Any) -> Float32:
        return cute.arch.inline_ptx(
            "{\n\t.reg .b16 h, z;\n\tmov.b16 z, 0;\n\tld.global.nc.b16 h, [{$r0}];\n\t"
            "mov.b32 {$w0}, {z, h};\n\t}",
            write_only_types=[Float32],
            read_only_args=[Int64(addr)],
        )

    def _ld_nc_v2_b32(addr: Any) -> Any:
        return cute.arch.inline_ptx(
            "ld.global.nc.v2.b32 {{$w0}, {$w1}}, [{$r0}];",
            write_only_types=[Int32, Int32],
            read_only_args=[Int64(addr)],
        )

    def _ld_v4_b32(addr: Any) -> Any:
        return cute.arch.inline_ptx(
            "ld.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
            write_only_types=[Int32, Int32, Int32, Int32],
            read_only_args=[Int64(addr)],
        )

    def _st_v4_b32(addr: Any, w0: Any, w1: Any, w2: Any, w3: Any) -> None:
        cute.arch.inline_ptx(
            "st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
            read_only_args=[Int64(addr), Int32(w0), Int32(w1), Int32(w2), Int32(w3)],
        )

    def _st_v4_b32_ef(addr: Any, w0: Any, w1: Any, w2: Any, w3: Any) -> None:
        cute.arch.inline_ptx(
            "st.global.L1::evict_first.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
            read_only_args=[Int64(addr), Int32(w0), Int32(w1), Int32(w2), Int32(w3)],
        )

    def _st_f32(addr: Any, v: Any) -> None:
        cute.arch.inline_ptx(
            "st.global.f32 [{$r0}], {$r1};",
            read_only_args=[Int64(addr), Float32(v)],
        )

    def _st_u8(addr: Any, v: Any) -> None:
        cute.arch.inline_ptx(
            "st.global.u8 [{$r0}], {$r1};",
            read_only_args=[Int64(addr), Int32(v)],
        )

    def _syncwarp() -> None:
        cute.arch.inline_ptx("bar.warp.sync 0xffffffff;", read_only_args=[])

    def _lds_f32(a: Any) -> Float32:
        return cute.arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[Float32],
            read_only_args=[Int32(a)],
        )

    def _sts_f32(a: Any, v: Any) -> None:
        cute.arch.inline_ptx(
            "st.shared.f32 [{$r0}], {$r1};",
            read_only_args=[Int32(a), Float32(v)],
        )

    def _lds_u32(a: Any) -> Int32:
        return cute.arch.inline_ptx(
            "ld.shared.u32 {$w0}, [{$r0}];",
            write_only_types=[Int32],
            read_only_args=[Int32(a)],
        )

    def _sts_u32(a: Any, v: Any) -> None:
        cute.arch.inline_ptx(
            "st.shared.u32 [{$r0}], {$r1};",
            read_only_args=[Int32(a), Int32(v)],
        )

    def _lds_i64(a: Any) -> Int64:
        return cute.arch.inline_ptx(
            "ld.shared.s64 {$w0}, [{$r0}];",
            write_only_types=[Int64],
            read_only_args=[Int32(a)],
        )

    def _sts_i64(a: Any, v: Any) -> None:
        cute.arch.inline_ptx(
            "st.shared.s64 [{$r0}], {$r1};",
            read_only_args=[Int32(a), Int64(v)],
        )

    def _lds_v4_f32(a: Any) -> Any:
        return cute.arch.inline_ptx(
            "ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
            write_only_types=[Float32, Float32, Float32, Float32],
            read_only_args=[Int32(a)],
        )

    def _lds_v2_i64(a: Any) -> Any:
        return cute.arch.inline_ptx(
            "ld.shared.v2.b64 {{$w0}, {$w1}}, [{$r0}];",
            write_only_types=[Int64, Int64],
            read_only_args=[Int32(a)],
        )

    def _sts_v2_i64(a: Any, v0: Any, v1: Any) -> None:
        cute.arch.inline_ptx(
            "st.shared.v2.b64 [{$r0}], {{$r1}, {$r2}};",
            read_only_args=[Int32(a), Int64(v0), Int64(v1)],
        )

    def _lds_v4_b32(a: Any) -> Any:
        return cute.arch.inline_ptx(
            "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
            write_only_types=[Int32, Int32, Int32, Int32],
            read_only_args=[Int32(a)],
        )

    def _sts_v4_b32(a: Any, w0: Any, w1: Any, w2: Any, w3: Any) -> None:
        cute.arch.inline_ptx(
            "st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
            read_only_args=[Int32(a), Int32(w0), Int32(w1), Int32(w2), Int32(w3)],
        )

    def _lds_bf16(a: Any) -> Float32:
        return cute.arch.inline_ptx(
            "{\n\t.reg .b16 h, z;\n\tmov.b16 z, 0;\n\tld.shared.b16 h, [{$r0}];\n\t"
            "mov.b32 {$w0}, {z, h};\n\t}",
            write_only_types=[Float32],
            read_only_args=[Int32(a)],
        )

    def _bf16x2_unpack(w: Any) -> Any:
        return cute.arch.inline_ptx(
            "{\n\tshl.b32 {$w0}, {$r0}, 16;\n\tand.b32 {$w1}, {$r0}, 0xffff0000;\n\t}",
            write_only_types=[Float32, Float32],
            read_only_args=[Int32(w)],
        )

    def _bf16x2_pack(a: Any, b: Any) -> Int32:
        return cute.arch.inline_ptx(
            "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
            write_only_types=[Int32],
            read_only_args=[Float32(a), Float32(b)],
        )

    def _e4m3x2_pack_i32(lo: Any, hi: Any) -> Int32:
        return cute.arch.inline_ptx(
            "{\n\t.reg .b16 h, z;\n\tmov.b16 z, 0;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 h, {$r1}, {$r0};\n\tmov.b32 {$w0}, {h, z};\n\t}",
            write_only_types=[Int32],
            read_only_args=[Float32(lo), Float32(hi)],
        )

    def _mbar_init(mbar_saddr: Any) -> None:
        cute.arch.inline_ptx(
            "mbarrier.init.shared::cta.b64 [{$r0}], 1;",
            read_only_args=[Int32(mbar_saddr)],
        )

    def _mbar_fence_cluster() -> None:
        cute.arch.inline_ptx("fence.mbarrier_init.release.cluster;", read_only_args=[])

    def _mbar_arrive_expect_tx(mbar_saddr: Any, tx_bytes: Any) -> None:
        cute.arch.inline_ptx(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [{$r0}], {$r1};",
            read_only_args=[Int32(mbar_saddr), Int32(tx_bytes)],
        )

    def _tma_1d_load(
        dst_saddr: Any, src_gaddr: Any, nbytes: Any, mbar_saddr: Any, pol: Any
    ) -> None:
        cute.arch.inline_ptx(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[{$r0}], [{$r1}], {$r2}, [{$r3}], {$r4};",
            read_only_args=[
                Int32(dst_saddr),
                Int64(src_gaddr),
                Int32(nbytes),
                Int32(mbar_saddr),
                Int64(pol),
            ],
        )

    def _tma_1d_store(dst_gaddr: Any, src_saddr: Any, nbytes: Any, pol: Any) -> None:
        cute.arch.inline_ptx(
            "cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint "
            "[{$r0}], [{$r1}], {$r2}, {$r3};",
            read_only_args=[Int64(dst_gaddr), Int32(src_saddr), Int32(nbytes), Int64(pol)],
        )

    def _fence_proxy_async_shared() -> None:
        cute.arch.inline_ptx("fence.proxy.async.shared::cta;", read_only_args=[])

    _WAIT_COUNTER = [0]

    def _mbar_wait_cta(mbar_saddr: Any, parity: Any) -> None:
        _WAIT_COUNTER[0] += 1
        lbl = f"L_v4_cta_w_{_WAIT_COUNTER[0]}"
        cute.arch.inline_ptx(
            "{\n\t.reg .pred p;\n\t"
            f"{lbl}:\n\t"
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [{$r0}], {$r1}, 10000000;\n\t"
            f"@!p bra {lbl};\n\t}}",
            read_only_args=[Int32(mbar_saddr), Int32(parity)],
        )

    def _mbar_wait_cluster(mbar_saddr: Any, parity: Any) -> None:
        _WAIT_COUNTER[0] += 1
        lbl = f"L_v4_cls_w_{_WAIT_COUNTER[0]}"
        cute.arch.inline_ptx(
            "{\n\t.reg .pred p;\n\t"
            f"{lbl}:\n\t"
            "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [{$r0}], {$r1}, 10000000;\n\t"
            f"@!p bra {lbl};\n\t}}",
            read_only_args=[Int32(mbar_saddr), Int32(parity)],
        )

    def _dsmem_bulk_swap_kq(
        src_kvq: Any,
        src_meta: Any,
        mbar_saddr: Any,
        kvq_bytes: Any,
        meta_bytes: Any,
        peer: Any,
    ) -> None:
        """Async DSMEM bulk transfer of K/Q vectors + L2-norm partials to peer CTA."""
        cute.arch.inline_ptx(
            "{\n\t.reg .b32 dst_k, dst_m, dst_b;\n\t"
            "mapa.shared::cluster.u32 dst_k, {$r0}, {$r5};\n\t"
            "mapa.shared::cluster.u32 dst_m, {$r1}, {$r5};\n\t"
            "mapa.shared::cluster.u32 dst_b, {$r2}, {$r5};\n\t"
            "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
            "[dst_k], [{$r0}], {$r3}, [dst_b];\n\t"
            "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
            "[dst_m], [{$r1}], {$r4}, [dst_b];\n\t}",
            read_only_args=[
                Int32(src_kvq),
                Int32(src_meta),
                Int32(mbar_saddr),
                Int32(kvq_bytes),
                Int32(meta_bytes),
                Int32(peer),
            ],
        )

    def _dsmem_st_async_v4(
        dst_local_saddr: Any,
        mbar_local_saddr: Any,
        v0: Any,
        v1: Any,
        v2: Any,
        v3: Any,
        peer: Any,
    ) -> None:
        """Single 128-bit ``STAS.128`` DSMEM store of 4 partial RMSNorm sum_sq floats to peer CTA."""
        cute.arch.inline_ptx(
            "{\n\t.reg .b32 dst_s, dst_b;\n\t"
            "mapa.shared::cluster.u32 dst_s, {$r0}, {$r6};\n\t"
            "mapa.shared::cluster.u32 dst_b, {$r1}, {$r6};\n\t"
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
            "[dst_s], {{$r2}, {$r3}, {$r4}, {$r5}}, [dst_b];\n\t}",
            read_only_args=[
                Int32(dst_local_saddr),
                Int32(mbar_local_saddr),
                Int32(v0),
                Int32(v1),
                Int32(v2),
                Int32(v3),
                Int32(peer),
            ],
        )

    def _sf(c: Any, a: Any, b: Any) -> Float32:
        return Float32(cutlass.select_(c, Float32(a), Float32(b)))

    def _si(c: Any, a: Any, b: Any) -> Int32:
        return Int32(cutlass.select_(c, Int32(a), Int32(b)))

    def _sl(c: Any, a: Any, b: Any) -> Int64:
        return Int64(cutlass.select_(c, Int64(a), Int64(b)))

    def _bfly(v: Any, m: int) -> Any:
        return cute.arch.shuffle_sync_bfly(v, m)

    def _sigmoid_f32(x: Any) -> Float32:
        return _rcp(_add(Float32(1.0), _expf(_sub(Float32(0.0), x))))

    def _silu_f32(x: Any) -> Float32:
        return _mul(x, _sigmoid_f32(x))

    def _r128c4_sf_offset_i64(row: Int64, kb: Int64, padded_k_blocks: Int64) -> Int64:
        r_blk = row >> Int64(7)
        r_mod128 = row & Int64(127)
        r_mod32 = row & Int64(31)
        r_grp = r_mod128 >> Int64(5)
        kb_blk = kb >> Int64(2)
        kb_rem = kb & Int64(3)
        return (
            r_blk * (Int64(128) * padded_k_blocks)
            + kb_blk * Int64(512)
            + r_mod32 * Int64(16)
            + r_grp * Int64(4)
            + kb_rem
        )

    @_dsl_user_op
    def _load_state_fp32_1way(
        sb: Any, v_row: Any, k_grp: Any, *, loc: Any = None, ip: Any = None
    ) -> Tuple[Int64, Int64, Int64, Int64, Int64, Int64, Int64, Int64]:
        """1-way 0-bank-conflict FP32 state load -> 8 ``f32x2`` ``Int64`` pairs with 0 hoisted address regs!"""
        out = _llvm.inline_asm(
            _llvm.StructType.get_literal([_MT.i64()] * 8),
            [
                Int32(sb).ir_value(loc=loc, ip=ip),
                Int32(v_row).ir_value(loc=loc, ip=ip),
                Int32(k_grp).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .u32 row_b, off_a, off_b, adr;\n\t.reg .pred hi;\n\t"
            ".reg .b64 a0, a1, b0, b1;\n\t"
            "setp.ge.s32 hi, $10, 4;\n\t"
            "mad.lo.u32 row_b, $9, 512, $8;\n\t"
            "shr.u32 off_a, $10, 2; shl.b32 off_a, off_a, 4; mad.lo.u32 off_a, $10, 32, off_a;\n\t"
            "xor.b32 off_b, off_a, 16;\n\t"
            "add.u32 adr, row_b, off_a; ld.shared.v2.b64 {a0, a1}, [adr];\n\t"
            "add.u32 adr, row_b, off_b; ld.shared.v2.b64 {b0, b1}, [adr];\n\t"
            "selp.b64 $0, b0, a0, hi; selp.b64 $1, b1, a1, hi;\n\t"
            "selp.b64 $2, a0, b0, hi; selp.b64 $3, a1, b1, hi;\n\t"
            "add.u32 row_b, row_b, 256;\n\t"
            "add.u32 adr, row_b, off_a; ld.shared.v2.b64 {a0, a1}, [adr];\n\t"
            "add.u32 adr, row_b, off_b; ld.shared.v2.b64 {b0, b1}, [adr];\n\t"
            "selp.b64 $4, b0, a0, hi; selp.b64 $5, b1, a1, hi;\n\t"
            "selp.b64 $6, a0, b0, hi; selp.b64 $7, a1, b1, hi;\n\t}",
            "=l,=l,=l,=l,=l,=l,=l,=l,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Int64(_llvm.extractvalue(_MT.i64(), out, [i], loc=loc, ip=ip)) for i in range(8)
        )

    @_dsl_user_op
    def _store_state_fp32_1way(
        sb: Any,
        v_row: Any,
        k_grp: Any,
        p0: Any,
        p1: Any,
        p2: Any,
        p3: Any,
        p4: Any,
        p5: Any,
        p6: Any,
        p7: Any,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> None:
        """1-way 0-bank-conflict FP32 state store from 8 ``f32x2`` ``Int64`` pairs with 0 hoisted address regs!"""
        _llvm.inline_asm(
            None,
            [
                Int32(sb).ir_value(loc=loc, ip=ip),
                Int32(v_row).ir_value(loc=loc, ip=ip),
                Int32(k_grp).ir_value(loc=loc, ip=ip),
            ]
            + [Int64(x).ir_value(loc=loc, ip=ip) for x in (p0, p1, p2, p3, p4, p5, p6, p7)],
            "{\n\t.reg .u32 row_b, off_a, off_b, adr;\n\t.reg .pred hi;\n\t"
            ".reg .b64 x0, x1;\n\t"
            "setp.ge.s32 hi, $2, 4;\n\t"
            "mad.lo.u32 row_b, $1, 512, $0;\n\t"
            "shr.u32 off_a, $2, 2; shl.b32 off_a, off_a, 4; mad.lo.u32 off_a, $2, 32, off_a;\n\t"
            "xor.b32 off_b, off_a, 16;\n\t"
            "selp.b64 x0, $5, $3, hi; selp.b64 x1, $6, $4, hi; "
            "add.u32 adr, row_b, off_a; st.shared.v2.b64 [adr], {x0, x1};\n\t"
            "selp.b64 x0, $3, $5, hi; selp.b64 x1, $4, $6, hi; "
            "add.u32 adr, row_b, off_b; st.shared.v2.b64 [adr], {x0, x1};\n\t"
            "add.u32 row_b, row_b, 256;\n\t"
            "selp.b64 x0, $9, $7, hi; selp.b64 x1, $10, $8, hi; "
            "add.u32 adr, row_b, off_a; st.shared.v2.b64 [adr], {x0, x1};\n\t"
            "selp.b64 x0, $7, $9, hi; selp.b64 x1, $8, $10, hi; "
            "add.u32 adr, row_b, off_b; st.shared.v2.b64 [adr], {x0, x1};\n\t}",
            "r,r,r,l,l,l,l,l,l,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _load_state_bf16_1way(
        sb: Any, v_row: Any, k_grp: Any, *, loc: Any = None, ip: Any = None
    ) -> Tuple[Int64, Int64, Int64, Int64, Int64, Int64, Int64, Int64]:
        """1-way 0-bank-conflict BF16 state load -> 8 ``f32x2`` ``Int64`` pairs (0 extra live regs!)."""
        out = _llvm.inline_asm(
            _llvm.StructType.get_literal([_MT.i64()] * 8),
            [
                Int32(sb).ir_value(loc=loc, ip=ip),
                Int32(v_row).ir_value(loc=loc, ip=ip),
                Int32(k_grp).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .u32 row_b;\n\t.reg .b32 u0, u1, u2, u3, lo, hi;\n\t"
            "mad.lo.u32 row_b, $9, 256, $8; mad.lo.u32 row_b, $10, 16, row_b;\n\t"
            "ld.shared.v4.b32 {u0, u1, u2, u3}, [row_b];\n\t"
            "shl.b32 lo, u0, 16; and.b32 hi, u0, 0xffff0000; mov.b64 $0, {lo, hi};\n\t"
            "shl.b32 lo, u1, 16; and.b32 hi, u1, 0xffff0000; mov.b64 $1, {lo, hi};\n\t"
            "shl.b32 lo, u2, 16; and.b32 hi, u2, 0xffff0000; mov.b64 $2, {lo, hi};\n\t"
            "shl.b32 lo, u3, 16; and.b32 hi, u3, 0xffff0000; mov.b64 $3, {lo, hi};\n\t"
            "ld.shared.v4.b32 {u0, u1, u2, u3}, [row_b+128];\n\t"
            "shl.b32 lo, u0, 16; and.b32 hi, u0, 0xffff0000; mov.b64 $4, {lo, hi};\n\t"
            "shl.b32 lo, u1, 16; and.b32 hi, u1, 0xffff0000; mov.b64 $5, {lo, hi};\n\t"
            "shl.b32 lo, u2, 16; and.b32 hi, u2, 0xffff0000; mov.b64 $6, {lo, hi};\n\t"
            "shl.b32 lo, u3, 16; and.b32 hi, u3, 0xffff0000; mov.b64 $7, {lo, hi};\n\t}",
            "=l,=l,=l,=l,=l,=l,=l,=l,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Int64(_llvm.extractvalue(_MT.i64(), out, [i], loc=loc, ip=ip)) for i in range(8)
        )

    @_dsl_user_op
    def _store_state_bf16_1way(
        sb: Any,
        v_row: Any,
        k_grp: Any,
        p0: Any,
        p1: Any,
        p2: Any,
        p3: Any,
        p4: Any,
        p5: Any,
        p6: Any,
        p7: Any,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> None:
        """1-way 0-bank-conflict BF16 state store from 8 ``f32x2`` ``Int64`` pairs (0 extra live regs!)."""
        _llvm.inline_asm(
            None,
            [
                Int32(sb).ir_value(loc=loc, ip=ip),
                Int32(v_row).ir_value(loc=loc, ip=ip),
                Int32(k_grp).ir_value(loc=loc, ip=ip),
            ]
            + [Int64(x).ir_value(loc=loc, ip=ip) for x in (p0, p1, p2, p3, p4, p5, p6, p7)],
            "{\n\t.reg .u32 row_b;\n\t.reg .f32 f0, f1;\n\t.reg .b32 w0, w1, w2, w3;\n\t"
            "mad.lo.u32 row_b, $1, 256, $0; mad.lo.u32 row_b, $2, 16, row_b;\n\t"
            "mov.b64 {f0, f1}, $3; cvt.rn.bf16x2.f32 w0, f1, f0;\n\t"
            "mov.b64 {f0, f1}, $4; cvt.rn.bf16x2.f32 w1, f1, f0;\n\t"
            "mov.b64 {f0, f1}, $5; cvt.rn.bf16x2.f32 w2, f1, f0;\n\t"
            "mov.b64 {f0, f1}, $6; cvt.rn.bf16x2.f32 w3, f1, f0;\n\t"
            "st.shared.v4.b32 [row_b], {w0, w1, w2, w3};\n\t"
            "mov.b64 {f0, f1}, $7; cvt.rn.bf16x2.f32 w0, f1, f0;\n\t"
            "mov.b64 {f0, f1}, $8; cvt.rn.bf16x2.f32 w1, f1, f0;\n\t"
            "mov.b64 {f0, f1}, $9; cvt.rn.bf16x2.f32 w2, f1, f0;\n\t"
            "mov.b64 {f0, f1}, $10; cvt.rn.bf16x2.f32 w3, f1, f0;\n\t"
            "st.shared.v4.b32 [row_b+128], {w0, w1, w2, w3};\n\t}",
            "r,r,r,l,l,l,l,l,l,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _load_state_1way(
        sb: Int32, v_row: Int32, k_grp: Int32, *, state_bf16: bool
    ) -> Tuple[Int64, Int64, Int64, Int64, Int64, Int64, Int64, Int64]:
        """Load 16 state elements (``k = k_grp*8..+7`` & ``64+k_grp*8..+7``) with exact 1-way 0-conflict SMEM."""
        if cutlass.const_expr(state_bf16):
            return _load_state_bf16_1way(sb, v_row, k_grp)
        return _load_state_fp32_1way(sb, v_row, k_grp)

    def _store_state_1way(
        sb: Int32,
        v_row: Int32,
        k_grp: Int32,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        p4: Int64,
        p5: Int64,
        p6: Int64,
        p7: Int64,
        *,
        state_bf16: bool,
    ) -> None:
        """Store 16 state elements back to SMEM with exact 1-way 0-conflict ``STS.128``."""
        if cutlass.const_expr(state_bf16):
            _store_state_bf16_1way(sb, v_row, k_grp, p0, p1, p2, p3, p4, p5, p6, p7)
        else:
            _store_state_fp32_1way(sb, v_row, k_grp, p0, p1, p2, p3, p4, p5, p6, p7)

    @cute.jit
    def _emit_epilogue_warp(
        tok_out: Int32,
        head: Int32,
        v_out: Int32,
        half_w: Int32,
        lane: Int32,
        gv: Float32,
        inv_rms: Float32,
        p_norm_w: Int64,
        p_out_bf16: Int64,
        p_out_fp8: Int64,
        p_out_sf: Int64,
        stride_mt: Int64,
        stride_qt: Int64,
        padded_k_blocks: Int32,
        out_mxfp8: cutlass.Constexpr[bool],
    ) -> None:
        """Register-shuffle 128-bit coalesced BF16 or 128x4-swizzled MXFP8 output store (ZERO STG.E.U16!)."""
        nw = _ld_bf16_nc(p_norm_w + Int64(head * Int32(_DV) + v_out) * Int64(2))
        mixed_bf16 = _bf16r(_mul(_mul(gv, inv_rms), nw))
        if cutlass.const_expr(out_mxfp8):
            amax = _absf(mixed_bf16)
            for msk in cutlass.range_constexpr(5):
                amax = _maxf(amax, _bfly(amax, 1 << msk))
            scale_raw = _mul(amax, Float32(_E4M3_RCP))
            bits = _f32_to_i32(scale_raw)
            exp_raw = ((bits >> Int32(23)) & Int32(0xFF)) + _si(
                (bits & Int32(0x7FFFFF)) != Int32(0), Int32(1), Int32(0)
            )
            exp_u8 = _si(
                bits <= Int32(0x00400000),
                Int32(0),
                cutlass.min(exp_raw, Int32(254)),
            )
            recip_bits = _si(
                exp_u8 == Int32(254),
                Int32(0x00400000),
                (Int32(254) - exp_u8) << Int32(23),
            )
            recip = _sf(amax == Float32(0.0), Float32(0.0), _i32_to_f32(recip_bits))
            q_val = _mul(mixed_bf16, recip)
            q_p1 = _bfly(q_val, 1)
            p2 = _e4m3x2_pack_i32(q_val, q_p1)
            p2_hi = _bfly(p2, 2)
            u0 = p2 | (p2_hi << Int32(16))
            u1 = _bfly(u0, 4)
            u2 = _bfly(u0, 8)
            u3 = _bfly(u1, 8)
            if (lane == Int32(0)) | (lane == Int32(16)):
                _st_v4_b32(
                    p_out_fp8
                    + Int64(tok_out) * stride_qt
                    + Int64(head * Int32(_DV) + half_w * Int32(32) + lane),
                    u0,
                    u1,
                    u2,
                    u3,
                )
            if lane == Int32(0):
                sf_kb = Int64(head * Int32(_DV // 32) + half_w)
                _st_u8(
                    p_out_sf + _r128c4_sf_offset_i64(Int64(tok_out), sf_kb, Int64(padded_k_blocks)),
                    exp_u8,
                )
        else:
            m_p1 = _bfly(mixed_bf16, 1)
            u0 = _bf16x2_pack(mixed_bf16, m_p1)
            u1 = _bfly(u0, 2)
            u2 = _bfly(u0, 4)
            u3 = _bfly(u1, 4)
            if (lane & Int32(7)) == Int32(0):
                _st_v4_b32(
                    p_out_bf16
                    + (
                        Int64(tok_out) * stride_mt
                        + Int64(head * Int32(_DV) + half_w * Int32(32) + lane)
                    )
                    * Int64(2),
                    u0,
                    u1,
                    u2,
                    u3,
                )

    # =========================================================================
    # KERNEL 1: 2-CTA V-Split Cluster=(2,1,1) TVM-FFI Kernel (6 CTAs/SM, 40 regs, 0 B spills!)
    # =========================================================================

    class Sm103DepGdpDecodeV4VsplitKernel:
        """SM103 ``cluster=(2,1,1)`` 2-CTA V-Split DEP GDP Decode/Verify kernel (``sm_103a``).

        Grid: ``(2 * B * H, 1, 1)``, Cluster: ``(2, 1, 1)``, Block: ``(256, 1, 1)`` (8 warps).
        Occupancy: **6 CTAs/SM = 48 warps/SM = 75.0%** (`<= 40` regs/thread, `0 B` spills, `<= 24 KiB` hw SMEM).
        """

        def __init__(
            self,
            *,
            tokens: int,
            heads: int,
            state_bf16: bool,
            out_mxfp8: bool,
            compact_verify: bool,
            use_pdl: bool,
        ) -> None:
            self.tokens = int(tokens)
            self.heads = int(heads)
            self.state_bf16 = bool(state_bf16)
            self.out_mxfp8 = bool(out_mxfp8)
            self.compact_verify = bool(compact_verify and self.tokens > 1)
            self.use_pdl = bool(use_pdl)
            self.layout = _vsplit_smem_offsets(self.state_bf16, self.tokens)

        @cute.kernel
        def kernel(
            self,
            g_state: cute.Tensor,
            g_inter_ssm: cute.Tensor,
            g_proj: cute.Tensor,
            g_conv_w: cute.Tensor,
            g_neg_a: cute.Tensor,
            g_dt_bias: cute.Tensor,
            g_norm_w: cute.Tensor,
            g_conv_pool: cute.Tensor,
            g_inter_conv: cute.Tensor,
            g_slots: cute.Tensor,
            g_inter_rows: cute.Tensor,
            g_out_bf16: cute.Tensor,
            g_out_fp8: cute.Tensor,
            g_out_sf: cute.Tensor,
            g_ck: cute.Tensor,
            g_cv: cute.Tensor,
            g_cd: cute.Tensor,
            g_cb: cute.Tensor,
            stride_ss: Int64,
            stride_sh: Int64,
            stride_isr: Int64,
            stride_ist: Int64,
            stride_ish: Int64,
            stride_pt: Int64,
            stride_wc: Int64,
            stride_cs: Int64,
            stride_icr: Int64,
            stride_ict: Int64,
            stride_mt: Int64,
            stride_qt: Int64,
            stride_ck_r: Int64,
            stride_ck_t: Int64,
            stride_cv_r: Int64,
            stride_cv_t: Int64,
            stride_cd_r: Int64,
            stride_cd_t: Int64,
            stride_cb_r: Int64,
            stride_cb_t: Int64,
            n_pairs: Int32,
            total_tokens: Int32,
            padded_tokens: Int32,
            padded_k_blocks: Int32,
            n_tok: Int32,
            g_clamp_value: Float32,
            gdp_eps: Float32,
        ) -> None:
            W: cutlass.Constexpr[int] = self.tokens
            H: cutlass.Constexpr[int] = self.heads
            STATE_BF16: cutlass.Constexpr[bool] = self.state_bf16
            OUT_MXFP8: cutlass.Constexpr[bool] = self.out_mxfp8
            COMPACT_VERIFY: cutlass.Constexpr[bool] = self.compact_verify
            PDL: cutlass.Constexpr[bool] = self.use_pdl
            ST_ELEM_B: cutlass.Constexpr[int] = 2 if STATE_BF16 else 4
            ST_BYTES: cutlass.Constexpr[int] = self.layout["st_bytes"]
            HALF_KVQ_B: cutlass.Constexpr[int] = self.layout["half_kvq_b"]
            HALF_META_B: cutlass.Constexpr[int] = self.layout["half_meta_b"]
            OFF_KVQ: cutlass.Constexpr[int] = self.layout["off_kvq"]
            OFF_V: cutlass.Constexpr[int] = self.layout["off_v"]
            OFF_WORK: cutlass.Constexpr[int] = self.layout["off_work"]
            OFF_INVN: cutlass.Constexpr[int] = self.layout["off_invn"]
            OFF_META: cutlass.Constexpr[int] = self.layout["off_meta"]
            OFF_DEC: cutlass.Constexpr[int] = self.layout["off_dec"]
            OFF_BETA: cutlass.Constexpr[int] = self.layout["off_beta"]
            OFF_RMS: cutlass.Constexpr[int] = self.layout["off_rms"]
            OFF_PSQ: cutlass.Constexpr[int] = self.layout["off_psq"]
            OFF_PTRS: cutlass.Constexpr[int] = self.layout["off_ptrs"]
            OFF_BARS: cutlass.Constexpr[int] = self.layout["off_bars"]
            TOTAL_SMEM: cutlass.Constexpr[int] = self.layout["total"]

            smem = _SmemAllocator()
            s_raw = smem.allocate_tensor(
                Int32, cute.make_layout((TOTAL_SMEM // 4,)), byte_alignment=128
            )
            sb = cute.arch.make_warp_uniform(Int32(s_raw.iterator.toint()))

            tid, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = tid & Int32(31)
            v_half = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            peer = cute.arch.make_warp_uniform(Int32(1) - v_half)

            pid = cute.arch.make_warp_uniform(bidx >> Int32(1))
            seq = cute.arch.make_warp_uniform(pid // Int32(H))
            head = cute.arch.make_warp_uniform(pid - seq * Int32(H))

            slot = cute.arch.make_warp_uniform(
                _ld_s32(Int64(g_slots.iterator.toint()) + Int64(seq) * Int64(4))
            )
            live_seq = slot >= Int32(0)
            inter_row = Int32(-1)
            if cutlass.const_expr(W > 1):
                inter_row = cute.arch.make_warp_uniform(
                    _ld_s32(Int64(g_inter_rows.iterator.toint()) + Int64(seq) * Int64(4))
                )
            live_inter = live_seq & (inter_row >= Int32(0))
            conv_dst_live = live_inter if cutlass.const_expr(W > 1) else live_seq

            # Init 3 mbarriers + pair-level 64-bit base pointers in SMEM.
            if tid == Int32(0):
                _mbar_init(sb + Int32(OFF_BARS + 0))
                _mbar_init(sb + Int32(OFF_BARS + 8))
                _mbar_init(sb + Int32(OFF_BARS + 16))
                _mbar_fence_cluster()
                _sts_i64(
                    sb + Int32(OFF_PTRS + 0),
                    Int64(g_conv_pool.iterator.toint())
                    + Int64(_si(live_seq, slot, Int32(0))) * stride_cs * Int64(2),
                )
                if cutlass.const_expr(W > 1):
                    ir_p = Int64(_si(live_inter, inter_row, Int32(0)))
                    _sts_i64(
                        sb + Int32(OFF_PTRS + 8),
                        Int64(g_inter_conv.iterator.toint()) + ir_p * stride_icr * Int64(2),
                    )
                    if cutlass.const_expr(COMPACT_VERIFY):
                        _sts_i64(
                            sb + Int32(OFF_PTRS + 16),
                            Int64(g_ck.iterator.toint()) + ir_p * stride_ck_r * Int64(2),
                        )
                        _sts_i64(
                            sb + Int32(OFF_PTRS + 24),
                            Int64(g_cv.iterator.toint()) + ir_p * stride_cv_r * Int64(2),
                        )
            cute.arch.barrier()
            cute.arch.cluster_arrive_relaxed()

            # Issue 1D TMA bulk load for THIS CTA's half-state ([32, 128] = 16 KiB FP32 / 8 KiB BF16)
            # immediately so 100% of HBM state load latency hides behind Phase-1 Conv!
            if tid == Int32(0):
                if live_seq:
                    pol0 = _evict_first()
                    st_gaddr = Int64(g_state.iterator.toint()) + (
                        Int64(slot) * stride_ss
                        + Int64(head) * stride_sh
                        + Int64(v_half * Int32(_BLOCK_V * _DK))
                    ) * Int64(ST_ELEM_B)
                    _mbar_arrive_expect_tx(sb + Int32(OFF_BARS), Int32(ST_BYTES))
                    _tma_1d_load(sb, st_gaddr, Int32(ST_BYTES), sb + Int32(OFF_BARS), pol0)
                else:
                    _mbar_arrive_expect_tx(sb + Int32(OFF_BARS), Int32(0))

            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()

            # ================================================================
            # PHASE 1: SPLIT 2-ROUND CONV ACROSS CLUSTER (ZERO DUPLICATE K/Q WORK!)
            #   - Round 0 (8/8 warps):
            #       * CTA 0 (v_half==0): warps 0..3 -> K j=0; warps 4..7 -> K j=1
            #       * CTA 1 (v_half==1): warps 0..3 -> K j=2; warps 4..7 -> Q
            #   - Round 1 (4/8 warps):
            #       * Both CTAs: warps 0..2 -> V[v_half*32..+32] j=0,1,2; warp 3 -> decay & beta
            #   - Write-once global stores: CTA 0 & CTA 1 own strictly disjoint channel ranges!
            # ================================================================
            RAW_OFF: cutlass.Constexpr[int] = H * _DV
            V_SEC: cutlass.Constexpr[int] = 0
            K_SEC: cutlass.Constexpr[int] = _M_SUBSTEPS * H * _DV
            Q_SEC: cutlass.Constexpr[int] = _M_SUBSTEPS * H * (_DV + _DK)
            CONV_DIM: cutlass.Constexpr[int] = Q_SEC + H * _DK
            BETA_OFF: cutlass.Constexpr[int] = RAW_OFF + CONV_DIM
            TIME_OFF: cutlass.Constexpr[int] = BETA_OFF + _M_SUBSTEPS * H
            warp_pack = cute.arch.make_warp_uniform(sb + Int32(OFF_WORK) + warp * Int32(192))

            for rnd in cutlass.range(2, unroll=1):
                rnd_u = cute.arch.make_warp_uniform(Int32(rnd))
                is_v = rnd_u == Int32(1)
                if (not is_v) | (warp < Int32(3)):
                    is_q = (not is_v) & (v_half == Int32(1)) & (warp >= Int32(4))
                    is_k = (not is_v) & (not is_q)
                    w_loc = cute.arch.make_warp_uniform(_si(is_v, v_half, warp & Int32(3)))
                    j_sub = cute.arch.make_warp_uniform(
                        _si(is_v, warp, _si(v_half == Int32(0), warp >> Int32(2), Int32(2)))
                    )
                    ch_wbase_u = cute.arch.make_warp_uniform(
                        _si(
                            is_v,
                            Int32(V_SEC)
                            + (j_sub * Int32(H) + head) * Int32(_DV)
                            + v_half * Int32(32),
                            _si(
                                is_q,
                                Int32(Q_SEC) + head * Int32(_DK) + w_loc * Int32(32),
                                Int32(K_SEC)
                                + (j_sub * Int32(H) + head) * Int32(_DK)
                                + w_loc * Int32(32),
                            ),
                        )
                    )
                    if live_seq & (lane < Int32(12)):
                        c0, c1, c2, c3 = _ld_v4_b32(
                            _lds_i64(sb + Int32(OFF_PTRS + 0))
                            + Int64(ch_wbase_u) * Int64(6)
                            + Int64(lane * Int32(16))
                        )
                        _sts_v4_b32(warp_pack + lane * Int32(16), c0, c1, c2, c3)
                    _syncwarp()
                    h0 = Float32(0.0)
                    h1 = Float32(0.0)
                    h2 = Float32(0.0)
                    if live_seq:
                        c_off = warp_pack + lane * Int32(6)
                        h0 = _lds_bf16(c_off)
                        h1 = _lds_bf16(c_off + Int32(2))
                        h2 = _lds_bf16(c_off + Int32(4))

                    cw0, cw1 = _ld_nc_v2_b32(
                        Int64(g_conv_w.iterator.toint())
                        + Int64(ch_wbase_u + lane) * stride_wc * Int64(2)
                    )

                    for t in cutlass.range(W, unroll=1):
                        t_u = cute.arch.make_warp_uniform(Int32(t))
                        x_val = _ld_bf16(
                            Int64(g_proj.iterator.toint())
                            + (
                                Int64(seq * Int32(W) + t_u) * stride_pt
                                + Int64(Int32(RAW_OFF) + ch_wbase_u + lane)
                            )
                            * Int64(2)
                        )
                        w0, w1 = _bf16x2_unpack(cw0)
                        acc = _fma(h1, w1, _mul(h0, w0))
                        w2, w3 = _bf16x2_unpack(cw1)
                        acc = _fma(x_val, w3, _fma(h2, w2, acc))
                        h0 = h1
                        h1 = h2
                        h2 = x_val

                        if conv_dst_live:
                            ph0 = _bfly(h0, 1)
                            ph1 = _bfly(h1, 1)
                            ph2 = _bfly(h2, 1)
                            if (lane & Int32(1)) == Int32(0):
                                pi3 = (lane >> Int32(1)) * Int32(12)
                                _sts_u32(warp_pack + pi3, _bf16x2_pack(h0, h1))
                                _sts_u32(warp_pack + pi3 + Int32(4), _bf16x2_pack(h2, ph0))
                                _sts_u32(warp_pack + pi3 + Int32(8), _bf16x2_pack(ph1, ph2))
                            _syncwarp()
                            if lane < Int32(12):
                                o0, o1, o2, o3 = _lds_v4_b32(warp_pack + lane * Int32(16))
                                if cutlass.const_expr(W > 1):
                                    dst_conv = (
                                        _lds_i64(sb + Int32(OFF_PTRS + 8))
                                        + Int64(t_u) * stride_ict * Int64(2)
                                        + Int64(ch_wbase_u) * Int64(6)
                                        + Int64(lane * Int32(16))
                                    )
                                else:
                                    dst_conv = (
                                        _lds_i64(sb + Int32(OFF_PTRS + 0))
                                        + Int64(ch_wbase_u) * Int64(6)
                                        + Int64(lane * Int32(16))
                                    )
                                _st_v4_b32_ef(dst_conv, o0, o1, o2, o3)
                            _syncwarp()

                        y_bf16 = _sf(live_seq, _bf16r(_silu_f32(acc)), x_val)
                        y_p1 = _bfly(y_bf16, 1)
                        slot_in_half = cute.arch.make_warp_uniform(warp >> Int32(2))
                        s_dst = cute.arch.make_warp_uniform(
                            _si(
                                is_v,
                                sb + Int32(OFF_V) + (t_u * Int32(3) + j_sub) * Int32(64),
                                sb
                                + Int32(OFF_KVQ)
                                + v_half * Int32(HALF_KVQ_B)
                                + ((t_u * Int32(2) + slot_in_half) * Int32(_DK) + w_loc * Int32(32))
                                * Int32(2),
                            )
                        )
                        if (lane & Int32(1)) == Int32(0):
                            _sts_u32(
                                s_dst + (lane >> Int32(1)) * Int32(4), _bf16x2_pack(y_bf16, y_p1)
                            )

                        if cutlass.const_expr(COMPACT_VERIFY):
                            if live_inter & (not is_q):
                                _syncwarp()
                                if lane < Int32(4):
                                    q0, q1, q2, q3 = _lds_v4_b32(s_dst + lane * Int32(16))
                                    if is_k:
                                        _st_v4_b32_ef(
                                            _lds_i64(sb + Int32(OFF_PTRS + 16))
                                            + (
                                                Int64(t_u) * stride_ck_t
                                                + Int64(j_sub * Int32(H) + head) * Int64(_DK)
                                                + Int64(w_loc * Int32(32))
                                            )
                                            * Int64(2)
                                            + Int64(lane * Int32(16)),
                                            q0,
                                            q1,
                                            q2,
                                            q3,
                                        )
                                    else:
                                        _st_v4_b32_ef(
                                            _lds_i64(sb + Int32(OFF_PTRS + 24))
                                            + (
                                                Int64(t_u) * stride_cv_t
                                                + Int64(j_sub * Int32(H) + head) * Int64(_DV)
                                                + Int64(v_half * Int32(32))
                                            )
                                            * Int64(2)
                                            + Int64(lane * Int32(16)),
                                            q0,
                                            q1,
                                            q2,
                                            q3,
                                        )

                        if not is_v:
                            ysq = _mul(y_bf16, y_bf16)
                            for msk in cutlass.range_constexpr(5):
                                ysq = _add(ysq, _bfly(ysq, 1 << msk))
                            if lane == Int32(0):
                                _sts_f32(
                                    sb
                                    + Int32(OFF_META)
                                    + v_half * Int32(HALF_META_B)
                                    + ((t_u * Int32(2) + slot_in_half) * Int32(4) + w_loc)
                                    * Int32(4),
                                    ysq,
                                )
                else:
                    if warp == Int32(3):
                        if lane < Int32(W):
                            neg_a = _ld_f32_nc(
                                Int64(g_neg_a.iterator.toint()) + Int64(head) * Int64(4)
                            )
                            dt_b = _ld_f32_nc(
                                Int64(g_dt_bias.iterator.toint()) + Int64(head) * Int64(4)
                            )
                            t_raw = _ld_bf16(
                                Int64(g_proj.iterator.toint())
                                + (
                                    Int64(seq * Int32(W) + lane) * stride_pt
                                    + Int64(TIME_OFF + head)
                                )
                                * Int64(2)
                            )
                            sp_in = _add(t_raw, dt_b)
                            sp = _sf(
                                sp_in > Float32(20.0),
                                sp_in,
                                _mul(
                                    Float32(0.6931471805599453),
                                    _lg2(_add(Float32(1.0), _expf(sp_in))),
                                ),
                            )
                            dec = _expf(_maxf(_mul(neg_a, sp), _sub(Float32(0.0), g_clamp_value)))
                            _sts_f32(sb + Int32(OFF_DEC) + lane * Int32(4), dec)
                            if cutlass.const_expr(COMPACT_VERIFY):
                                if live_inter & (v_half == Int32(0)):
                                    _st_f32(
                                        Int64(g_cd.iterator.toint())
                                        + (
                                            Int64(inter_row) * stride_cd_r
                                            + Int64(lane) * stride_cd_t
                                            + Int64(head)
                                        )
                                        * Int64(4),
                                        dec,
                                    )
                        if lane < Int32(W * _M_SUBSTEPS):
                            tb = lane // Int32(_M_SUBSTEPS)
                            jb = lane - tb * Int32(_M_SUBSTEPS)
                            b_raw = _ld_bf16(
                                Int64(g_proj.iterator.toint())
                                + (
                                    Int64(seq * Int32(W) + tb) * stride_pt
                                    + Int64(Int32(BETA_OFF) + jb * Int32(H) + head)
                                )
                                * Int64(2)
                            )
                            bj = _sigmoid_f32(b_raw)
                            _sts_f32(sb + Int32(OFF_BETA) + lane * Int32(4), bj)
                            if cutlass.const_expr(COMPACT_VERIFY):
                                if live_inter & (v_half == Int32(0)):
                                    _st_f32(
                                        Int64(g_cb.iterator.toint())
                                        + (
                                            Int64(inter_row) * stride_cb_r
                                            + Int64(tb) * stride_cb_t
                                            + Int64(jb * Int32(H) + head)
                                        )
                                        * Int64(4),
                                        bj,
                                    )

            # Publish local s_kvq/s_meta to async proxy + wait for peer mbarrier init before DSMEM send!
            _fence_proxy_async_shared()
            cute.arch.barrier()
            cute.arch.cluster_wait()

            # Async DSMEM K01 <-> K2Q swap (<= 2,176 B, ~25 cycles on SM103 cluster fabric!).
            if tid == Int32(0):
                _mbar_arrive_expect_tx(sb + Int32(OFF_BARS + 8), Int32(HALF_KVQ_B + HALF_META_B))
                _dsmem_bulk_swap_kq(
                    sb + Int32(OFF_KVQ) + v_half * Int32(HALF_KVQ_B),
                    sb + Int32(OFF_META) + v_half * Int32(HALF_META_B),
                    sb + Int32(OFF_BARS + 8),
                    Int32(HALF_KVQ_B),
                    Int32(HALF_META_B),
                    peer,
                )

            _mbar_wait_cta(sb + Int32(OFF_BARS), Int32(0))
            _mbar_wait_cluster(sb + Int32(OFF_BARS + 8), Int32(0))
            cute.arch.barrier()

            # Precompute ALL W * 4 inv_norms ONCE in 4*W lanes of warp 0 (0 MUFU.RSQ in inner loop!).
            if tid < Int32(W * 4):
                tk = tid >> Int32(2)
                jk = tid & Int32(3)
                hk = jk >> Int32(1)
                sk = jk & Int32(1)
                kp0, kp1, kp2, kp3 = _lds_v4_f32(
                    sb
                    + Int32(OFF_META)
                    + hk * Int32(HALF_META_B)
                    + (tk * Int32(2) + sk) * Int32(16)
                )
                inv_n = _rsqrt(_add(_add(_add(kp0, kp1), _add(kp2, kp3)), Float32(1e-6)))
                inv_n = _sf(jk == Int32(3), _mul(inv_n, Float32(_QSCALE)), inv_n)
                _sts_f32(sb + Int32(OFF_INVN) + tid * Int32(4), inv_n)
            cute.arch.barrier()

            # ================================================================
            # PHASE 2: SINGLE-PASS BLOCK_V=32 ZERO-BARRIER HOUSEHOLDER RECURRENCE
            #   - 1-way 0-bank-conflict s_state load + 2x LDS.128 1-way s_kvq load
            #   - 8x Int64 f32x2-paired state regs -> strict 40 regs, 0 B spills (6 CTAs/SM!)
            # ================================================================
            v_row = tid >> Int32(3)
            k_grp = tid & Int32(7)
            p0 = Int64(0)
            p1 = Int64(0)
            p2 = Int64(0)
            p3 = Int64(0)
            p4 = Int64(0)
            p5 = Int64(0)
            p6 = Int64(0)
            p7 = Int64(0)
            if live_seq:
                p0, p1, p2, p3, p4, p5, p6, p7 = _load_state_1way(
                    sb, v_row, k_grp, state_bf16=STATE_BF16
                )

            for t in cutlass.range(W, unroll=1):
                t_u = cute.arch.make_warp_uniform(Int32(t))
                dec = _lds_f32(sb + Int32(OFF_DEC) + t_u * Int32(4))
                p0, p1, p2, p3, p4, p5, p6, p7 = _scale8_i64(dec, p0, p1, p2, p3, p4, p5, p6, p7)

                for j in cutlass.range(_M_SUBSTEPS, unroll=1):
                    j_u = cute.arch.make_warp_uniform(Int32(j))
                    half_k = cute.arch.make_warp_uniform(j_u >> Int32(1))
                    slot_k = cute.arch.make_warp_uniform(j_u & Int32(1))
                    kb0 = cute.arch.make_warp_uniform(
                        sb
                        + Int32(OFF_KVQ)
                        + half_k * Int32(HALF_KVQ_B)
                        + (t_u * Int32(2) + slot_k) * Int32(256)
                    ) + k_grp * Int32(16)
                    inv_kn = _lds_f32(sb + Int32(OFF_INVN) + (t_u * Int32(4) + j_u) * Int32(4))
                    bj = _lds_f32(sb + Int32(OFF_BETA) + (t_u * Int32(3) + j_u) * Int32(4))
                    val_v = _lds_bf16(
                        sb + Int32(OFF_V) + ((t_u * Int32(3) + j_u) * Int32(32) + v_row) * Int32(2)
                    )
                    p0, p1, p2, p3, p4, p5, p6, p7 = _householder_step16_i64(
                        kb0, inv_kn, bj, val_v, p0, p1, p2, p3, p4, p5, p6, p7
                    )

                # Optional async 1D TMA state writeback (W==1 or FULLSSM; 0 UBLKCP.G.S on compact verify!).
                if cutlass.const_expr((W == 1) or (not COMPACT_VERIFY)):
                    do_wr = live_seq if cutlass.const_expr(W == 1) else live_inter
                    if do_wr:
                        _store_state_1way(
                            sb, v_row, k_grp, p0, p1, p2, p3, p4, p5, p6, p7, state_bf16=STATE_BF16
                        )
                    _fence_proxy_async_shared()
                    cute.arch.barrier()
                    if do_wr & (tid == Int32(0)):
                        pol_st = _evict_first()
                        if cutlass.const_expr(W == 1):
                            dst_st = Int64(g_state.iterator.toint()) + (
                                Int64(slot) * stride_ss
                                + Int64(head) * stride_sh
                                + Int64(v_half * Int32(_BLOCK_V * _DK))
                            ) * Int64(ST_ELEM_B)
                        else:
                            dst_st = Int64(g_inter_ssm.iterator.toint()) + (
                                Int64(inter_row) * stride_isr
                                + Int64(t_u) * stride_ist
                                + Int64(head) * stride_ish
                                + Int64(v_half * Int32(_BLOCK_V * _DK))
                            ) * Int64(ST_ELEM_B)
                        _tma_1d_store(dst_st, sb, Int32(ST_BYTES), pol_st)
                        cute.arch.cp_async_bulk_commit_group()
                        if cutlass.const_expr(W > 1):
                            if (t_u + Int32(1)) < Int32(W):
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                    if cutlass.const_expr((W > 1) and (not COMPACT_VERIFY)):
                        if (t_u + Int32(1)) < Int32(W):
                            cute.arch.barrier()

                # Query readout -> BF16 round -> silu(gate) -> s_work[t, v_row]
                qb0 = cute.arch.make_warp_uniform(
                    sb + Int32(OFF_KVQ + HALF_KVQ_B) + (t_u * Int32(2) + Int32(1)) * Int32(256)
                ) + k_grp * Int32(16)
                yp = _dot16_i64(qb0, p0, p1, p2, p3, p4, p5, p6, p7)
                if k_grp == Int32(0):
                    inv_qs = _lds_f32(sb + Int32(OFF_INVN) + (t_u * Int32(4) + Int32(3)) * Int32(4))
                    yb = _bf16r(_mul(yp, inv_qs))
                    g_val = _ld_bf16(
                        Int64(g_proj.iterator.toint())
                        + (
                            Int64(seq * Int32(W) + t_u) * stride_pt
                            + Int64(head * Int32(_DV) + v_half * Int32(32) + v_row)
                        )
                        * Int64(2)
                    )
                    _sts_f32(
                        sb + Int32(OFF_WORK) + (t_u * Int32(32) + v_row) * Int32(4),
                        _mul(yb, _silu_f32(g_val)),
                    )

            # ================================================================
            # PHASE 3: DSMEM ``STAS.128`` GATED RMSNORM + 128-BIT BF16/MXFP8 EPILOGUE
            # ================================================================
            cute.arch.barrier()
            if warp < Int32(W):
                gv = _lds_f32(sb + Int32(OFF_WORK) + (warp * Int32(32) + lane) * Int32(4))
                gsq = _mul(gv, gv)
                for msk in cutlass.range_constexpr(5):
                    gsq = _add(gsq, _bfly(gsq, 1 << msk))
                if lane == Int32(0):
                    _sts_f32(sb + Int32(OFF_RMS) + warp * Int32(4), gsq)
            cute.arch.barrier()

            if tid == Int32(0):
                sq0 = _lds_u32(sb + Int32(OFF_RMS + 0))
                sq1 = _lds_u32(sb + Int32(OFF_RMS + 4)) if cutlass.const_expr(W >= 2) else Int32(0)
                sq2 = _lds_u32(sb + Int32(OFF_RMS + 8)) if cutlass.const_expr(W >= 3) else Int32(0)
                sq3 = _lds_u32(sb + Int32(OFF_RMS + 12)) if cutlass.const_expr(W >= 4) else Int32(0)
                _mbar_arrive_expect_tx(sb + Int32(OFF_BARS + 16), Int32(16))
                _dsmem_st_async_v4(
                    sb + Int32(OFF_PSQ),
                    sb + Int32(OFF_BARS + 16),
                    sq0,
                    sq1,
                    sq2,
                    sq3,
                    peer,
                )
            _mbar_wait_cluster(sb + Int32(OFF_BARS + 16), Int32(0))
            cute.arch.barrier()

            if warp < Int32(W):
                tok_out = seq * Int32(W) + warp
                v_out = v_half * Int32(32) + lane
                gv = _lds_f32(sb + Int32(OFF_WORK) + (warp * Int32(32) + lane) * Int32(4))
                ss_loc = _lds_f32(sb + Int32(OFF_RMS) + warp * Int32(4))
                ss_peer = _lds_f32(sb + Int32(OFF_PSQ) + warp * Int32(4))
                inv_rms = _rsqrt(_fma(_add(ss_loc, ss_peer), Float32(1.0 / _DV), gdp_eps))
                _emit_epilogue_warp(
                    tok_out=tok_out,
                    head=head,
                    v_out=v_out,
                    half_w=v_half,
                    lane=lane,
                    gv=gv,
                    inv_rms=inv_rms,
                    p_norm_w=Int64(g_norm_w.iterator.toint()),
                    p_out_bf16=Int64(g_out_bf16.iterator.toint()),
                    p_out_fp8=Int64(g_out_fp8.iterator.toint()),
                    p_out_sf=Int64(g_out_sf.iterator.toint()),
                    stride_mt=stride_mt,
                    stride_qt=stride_qt,
                    padded_k_blocks=padded_k_blocks,
                    out_mxfp8=OUT_MXFP8,
                )

            # Drain any trailing async 1D TMA state store before kernel exit!
            if cutlass.const_expr((W == 1) or (not COMPACT_VERIFY)):
                if tid == Int32(0):
                    cute.arch.cp_async_bulk_wait_group(0, read=True)

            # Inline zero-fill of trailing MXFP8 padded scale rows [total_tokens, padded_tokens).
            if cutlass.const_expr(OUT_MXFP8):
                pad_rows = padded_tokens - total_tokens
                if pad_rows > Int32(0):
                    total_pad_sf = pad_rows * padded_k_blocks
                    idx = bidx * Int32(_NTHR) + tid
                    step = (n_pairs * Int32(2)) * Int32(_NTHR)
                    p_sf = Int64(g_out_sf.iterator.toint())
                    while idx < total_pad_sf:
                        pr = total_tokens + (idx // padded_k_blocks)
                        pk = idx - (pr - total_tokens) * padded_k_blocks
                        _st_u8(
                            p_sf
                            + _r128c4_sf_offset_i64(Int64(pr), Int64(pk), Int64(padded_k_blocks)),
                            Int32(0),
                        )
                        idx = idx + step

            # Mandatory cluster-exit barrier so neither CTA deallocates SMEM while peer reads/writes DSMEM!
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

        @cute.jit
        def __call__(
            self,
            g_state: cute.Tensor,
            g_inter_ssm: cute.Tensor,
            g_proj: cute.Tensor,
            g_conv_w: cute.Tensor,
            g_neg_a: cute.Tensor,
            g_dt_bias: cute.Tensor,
            g_norm_w: cute.Tensor,
            g_conv_pool: cute.Tensor,
            g_inter_conv: cute.Tensor,
            g_slots: cute.Tensor,
            g_inter_rows: cute.Tensor,
            g_out_bf16: cute.Tensor,
            g_out_fp8: cute.Tensor,
            g_out_sf: cute.Tensor,
            g_ck: cute.Tensor,
            g_cv: cute.Tensor,
            g_cd: cute.Tensor,
            g_cb: cute.Tensor,
            stride_ss: Int64,
            stride_sh: Int64,
            stride_isr: Int64,
            stride_ist: Int64,
            stride_ish: Int64,
            stride_pt: Int64,
            stride_wc: Int64,
            stride_cs: Int64,
            stride_icr: Int64,
            stride_ict: Int64,
            stride_mt: Int64,
            stride_qt: Int64,
            stride_ck_r: Int64,
            stride_ck_t: Int64,
            stride_cv_r: Int64,
            stride_cv_t: Int64,
            stride_cd_r: Int64,
            stride_cd_t: Int64,
            stride_cb_r: Int64,
            stride_cb_t: Int64,
            n_pairs: Int32,
            total_tokens: Int32,
            padded_tokens: Int32,
            padded_k_blocks: Int32,
            n_tok: Int32,
            g_clamp_value: Float32,
            gdp_eps: Float32,
            stream: Any,
        ) -> None:
            self.kernel(
                g_state,
                g_inter_ssm,
                g_proj,
                g_conv_w,
                g_neg_a,
                g_dt_bias,
                g_norm_w,
                g_conv_pool,
                g_inter_conv,
                g_slots,
                g_inter_rows,
                g_out_bf16,
                g_out_fp8,
                g_out_sf,
                g_ck,
                g_cv,
                g_cd,
                g_cb,
                stride_ss,
                stride_sh,
                stride_isr,
                stride_ist,
                stride_ish,
                stride_pt,
                stride_wc,
                stride_cs,
                stride_icr,
                stride_ict,
                stride_mt,
                stride_qt,
                stride_ck_r,
                stride_ck_t,
                stride_cv_r,
                stride_cv_t,
                stride_cd_r,
                stride_cd_t,
                stride_cb_r,
                stride_cb_t,
                n_pairs,
                total_tokens,
                padded_tokens,
                padded_k_blocks,
                n_tok,
                g_clamp_value,
                gdp_eps,
            ).launch(
                grid=(n_pairs * Int32(2), 1, 1),
                block=(_NTHR, 1, 1),
                cluster=(2, 1, 1),
                smem=self.layout["total"],
                stream=stream,
                use_pdl=self.use_pdl,
                min_blocks_per_mp=SM103_DEP_GDP_V4_CTAS_PER_SM,
                max_number_threads=[_NTHR, 1, 1],
                preferred_smem_carveout=100,
            )

    Sm103DepGdpDecodeV4VsplitKernel.kernel.set_name_prefix(
        Sm103DepGdpDecodeV4VsplitKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    # =========================================================================
    # KERNEL 2: Non-Cluster Single-CTA 6-CTA/SM TVM-FFI Kernel (912 pairs/wave, 40 regs, 0 B spills!)
    # =========================================================================

    class Sm103DepGdpDecodeV4SingleKernel:
        """SM103 non-cluster ``6 CTAs/SM`` (912 pairs/wave) reused-16KiB 1D-TMA DEP GDP kernel.

        Grid: ``(B * H, 1, 1)``, Cluster: ``(1, 1, 1)``, Block: ``(256, 1, 1)`` (8 warps).
        Occupancy: **6 CTAs/SM = 48 warps/SM = 75.0%** (`<= 40` regs/thread, `0 B` spills, `<= 25 KiB` hw SMEM).
        Reuses a SINGLE 16 KiB (FP32) / 8 KiB (BF16) 1D TMA state buffer between Pass 0 (`v=0..31`)
        and Pass 1 (`v=32..63`), overlapping Pass 1's 1D TMA load with Pass 0's recurrence!
        """

        def __init__(
            self,
            *,
            tokens: int,
            heads: int,
            state_bf16: bool,
            out_mxfp8: bool,
            compact_verify: bool,
            use_pdl: bool,
        ) -> None:
            self.tokens = int(tokens)
            self.heads = int(heads)
            self.state_bf16 = bool(state_bf16)
            self.out_mxfp8 = bool(out_mxfp8)
            self.compact_verify = bool(compact_verify and self.tokens > 1)
            self.use_pdl = bool(use_pdl)
            self.layout = _single_smem_offsets(self.state_bf16, self.tokens)

        @cute.kernel
        def kernel(
            self,
            g_state: cute.Tensor,
            g_inter_ssm: cute.Tensor,
            g_proj: cute.Tensor,
            g_conv_w: cute.Tensor,
            g_neg_a: cute.Tensor,
            g_dt_bias: cute.Tensor,
            g_norm_w: cute.Tensor,
            g_conv_pool: cute.Tensor,
            g_inter_conv: cute.Tensor,
            g_slots: cute.Tensor,
            g_inter_rows: cute.Tensor,
            g_out_bf16: cute.Tensor,
            g_out_fp8: cute.Tensor,
            g_out_sf: cute.Tensor,
            g_ck: cute.Tensor,
            g_cv: cute.Tensor,
            g_cd: cute.Tensor,
            g_cb: cute.Tensor,
            stride_ss: Int64,
            stride_sh: Int64,
            stride_isr: Int64,
            stride_ist: Int64,
            stride_ish: Int64,
            stride_pt: Int64,
            stride_wc: Int64,
            stride_cs: Int64,
            stride_icr: Int64,
            stride_ict: Int64,
            stride_mt: Int64,
            stride_qt: Int64,
            stride_ck_r: Int64,
            stride_ck_t: Int64,
            stride_cv_r: Int64,
            stride_cv_t: Int64,
            stride_cd_r: Int64,
            stride_cd_t: Int64,
            stride_cb_r: Int64,
            stride_cb_t: Int64,
            n_pairs: Int32,
            total_tokens: Int32,
            padded_tokens: Int32,
            padded_k_blocks: Int32,
            n_tok: Int32,
            g_clamp_value: Float32,
            gdp_eps: Float32,
        ) -> None:
            W: cutlass.Constexpr[int] = self.tokens
            H: cutlass.Constexpr[int] = self.heads
            STATE_BF16: cutlass.Constexpr[bool] = self.state_bf16
            OUT_MXFP8: cutlass.Constexpr[bool] = self.out_mxfp8
            COMPACT_VERIFY: cutlass.Constexpr[bool] = self.compact_verify
            PDL: cutlass.Constexpr[bool] = self.use_pdl
            ST_ELEM_B: cutlass.Constexpr[int] = 2 if STATE_BF16 else 4
            ST_BYTES: cutlass.Constexpr[int] = self.layout["st_bytes"]
            OFF_K: cutlass.Constexpr[int] = self.layout["off_k"]
            OFF_V: cutlass.Constexpr[int] = self.layout["off_v"]
            OFF_Q: cutlass.Constexpr[int] = self.layout["off_q"]
            OFF_WORK: cutlass.Constexpr[int] = self.layout["off_work"]
            OFF_INVN: cutlass.Constexpr[int] = self.layout["off_invn"]
            OFF_META: cutlass.Constexpr[int] = self.layout["off_meta"]
            OFF_DEC: cutlass.Constexpr[int] = self.layout["off_dec"]
            OFF_BETA: cutlass.Constexpr[int] = self.layout["off_beta"]
            OFF_RMS: cutlass.Constexpr[int] = self.layout["off_rms"]
            OFF_PTRS: cutlass.Constexpr[int] = self.layout["off_ptrs"]
            OFF_BARS: cutlass.Constexpr[int] = self.layout["off_bars"]
            TOTAL_SMEM: cutlass.Constexpr[int] = self.layout["total"]

            smem = _SmemAllocator()
            s_raw = smem.allocate_tensor(
                Int32, cute.make_layout((TOTAL_SMEM // 4,)), byte_alignment=128
            )
            sb = cute.arch.make_warp_uniform(Int32(s_raw.iterator.toint()))

            tid, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = tid & Int32(31)

            pid = cute.arch.make_warp_uniform(bidx)
            seq = cute.arch.make_warp_uniform(pid // Int32(H))
            head = cute.arch.make_warp_uniform(pid - seq * Int32(H))

            slot = cute.arch.make_warp_uniform(
                _ld_s32(Int64(g_slots.iterator.toint()) + Int64(seq) * Int64(4))
            )
            live_seq = slot >= Int32(0)
            inter_row = Int32(-1)
            if cutlass.const_expr(W > 1):
                inter_row = cute.arch.make_warp_uniform(
                    _ld_s32(Int64(g_inter_rows.iterator.toint()) + Int64(seq) * Int64(4))
                )
            live_inter = live_seq & (inter_row >= Int32(0))
            conv_dst_live = live_inter if cutlass.const_expr(W > 1) else live_seq

            if tid == Int32(0):
                _mbar_init(sb + Int32(OFF_BARS + 0))
                _mbar_init(sb + Int32(OFF_BARS + 8))
                _mbar_fence_cluster()
                _sts_i64(
                    sb + Int32(OFF_PTRS + 0),
                    Int64(g_conv_pool.iterator.toint())
                    + Int64(_si(live_seq, slot, Int32(0))) * stride_cs * Int64(2),
                )
                if cutlass.const_expr(W > 1):
                    ir_p = Int64(_si(live_inter, inter_row, Int32(0)))
                    _sts_i64(
                        sb + Int32(OFF_PTRS + 8),
                        Int64(g_inter_conv.iterator.toint()) + ir_p * stride_icr * Int64(2),
                    )
                    if cutlass.const_expr(COMPACT_VERIFY):
                        _sts_i64(
                            sb + Int32(OFF_PTRS + 16),
                            Int64(g_ck.iterator.toint()) + ir_p * stride_ck_r * Int64(2),
                        )
                        _sts_i64(
                            sb + Int32(OFF_PTRS + 24),
                            Int64(g_cv.iterator.toint()) + ir_p * stride_cv_r * Int64(2),
                        )
            cute.arch.barrier()

            # Issue Pass-0 1D TMA (v=0..31: 16 KiB FP32 / 8 KiB BF16) BEFORE Phase-1 Conv!
            if tid == Int32(0):
                if live_seq:
                    pol0 = _evict_first()
                    st_g0 = Int64(g_state.iterator.toint()) + (
                        Int64(slot) * stride_ss + Int64(head) * stride_sh
                    ) * Int64(ST_ELEM_B)
                    _mbar_arrive_expect_tx(sb + Int32(OFF_BARS), Int32(ST_BYTES))
                    _tma_1d_load(sb, st_g0, Int32(ST_BYTES), sb + Int32(OFF_BARS), pol0)
                else:
                    _mbar_arrive_expect_tx(sb + Int32(OFF_BARS), Int32(0))

            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()

            # ================================================================
            # PHASE 1: 3-ROUND PARALLEL CONV (704 CHANNELS + DECAY/BETA)
            # ================================================================
            RAW_OFF: cutlass.Constexpr[int] = H * _DV
            V_SEC: cutlass.Constexpr[int] = 0
            K_SEC: cutlass.Constexpr[int] = _M_SUBSTEPS * H * _DV
            Q_SEC: cutlass.Constexpr[int] = _M_SUBSTEPS * H * (_DV + _DK)
            CONV_DIM: cutlass.Constexpr[int] = Q_SEC + H * _DK
            BETA_OFF: cutlass.Constexpr[int] = RAW_OFF + CONV_DIM
            TIME_OFF: cutlass.Constexpr[int] = BETA_OFF + _M_SUBSTEPS * H
            warp_pack = cute.arch.make_warp_uniform(sb + Int32(OFF_WORK) + warp * Int32(192))

            for rnd in cutlass.range(3, unroll=1):
                rnd_u = cute.arch.make_warp_uniform(Int32(rnd))
                is_v = rnd_u == Int32(2)
                if (not is_v) | (warp < Int32(6)):
                    is_q = (rnd_u == Int32(1)) & (warp >= Int32(4))
                    is_k = (not is_v) & (not is_q)
                    w_loc = cute.arch.make_warp_uniform(_si(is_v, warp & Int32(1), warp & Int32(3)))
                    j_sub = cute.arch.make_warp_uniform(
                        _si(
                            is_v,
                            warp >> Int32(1),
                            _si(rnd_u == Int32(0), warp >> Int32(2), Int32(2)),
                        )
                    )
                    ch_wbase_u = cute.arch.make_warp_uniform(
                        _si(
                            is_v,
                            Int32(V_SEC)
                            + (j_sub * Int32(H) + head) * Int32(_DV)
                            + w_loc * Int32(32),
                            _si(
                                is_q,
                                Int32(Q_SEC) + head * Int32(_DK) + w_loc * Int32(32),
                                Int32(K_SEC)
                                + (j_sub * Int32(H) + head) * Int32(_DK)
                                + w_loc * Int32(32),
                            ),
                        )
                    )
                    if live_seq & (lane < Int32(12)):
                        c0, c1, c2, c3 = _ld_v4_b32(
                            _lds_i64(sb + Int32(OFF_PTRS + 0))
                            + Int64(ch_wbase_u) * Int64(6)
                            + Int64(lane * Int32(16))
                        )
                        _sts_v4_b32(warp_pack + lane * Int32(16), c0, c1, c2, c3)
                    _syncwarp()
                    h0 = Float32(0.0)
                    h1 = Float32(0.0)
                    h2 = Float32(0.0)
                    if live_seq:
                        c_off = warp_pack + lane * Int32(6)
                        h0 = _lds_bf16(c_off)
                        h1 = _lds_bf16(c_off + Int32(2))
                        h2 = _lds_bf16(c_off + Int32(4))

                    cw0, cw1 = _ld_nc_v2_b32(
                        Int64(g_conv_w.iterator.toint())
                        + Int64(ch_wbase_u + lane) * stride_wc * Int64(2)
                    )

                    if cutlass.const_expr(W > 1):
                        for t in cutlass.range(W, unroll=1):
                            t_u = cute.arch.make_warp_uniform(Int32(t))
                            x_val = _ld_bf16(
                                Int64(g_proj.iterator.toint())
                                + (
                                    Int64(seq * Int32(W) + t_u) * stride_pt
                                    + Int64(Int32(RAW_OFF) + ch_wbase_u + lane)
                                )
                                * Int64(2)
                            )
                            w0, w1 = _bf16x2_unpack(cw0)
                            acc = _fma(h1, w1, _mul(h0, w0))
                            w2, w3 = _bf16x2_unpack(cw1)
                            acc = _fma(x_val, w3, _fma(h2, w2, acc))
                            h0 = h1
                            h1 = h2
                            h2 = x_val

                            if conv_dst_live:
                                ph0 = _bfly(h0, 1)
                                ph1 = _bfly(h1, 1)
                                ph2 = _bfly(h2, 1)
                                if (lane & Int32(1)) == Int32(0):
                                    pi3 = (lane >> Int32(1)) * Int32(12)
                                    _sts_u32(warp_pack + pi3, _bf16x2_pack(h0, h1))
                                    _sts_u32(warp_pack + pi3 + Int32(4), _bf16x2_pack(h2, ph0))
                                    _sts_u32(warp_pack + pi3 + Int32(8), _bf16x2_pack(ph1, ph2))
                                _syncwarp()
                                if lane < Int32(12):
                                    o0, o1, o2, o3 = _lds_v4_b32(warp_pack + lane * Int32(16))
                                    dst_conv = (
                                        _lds_i64(sb + Int32(OFF_PTRS + 8))
                                        + Int64(t_u) * stride_ict * Int64(2)
                                        + Int64(ch_wbase_u) * Int64(6)
                                        + Int64(lane * Int32(16))
                                    )
                                    _st_v4_b32_ef(dst_conv, o0, o1, o2, o3)
                                _syncwarp()

                            y_bf16 = _sf(live_seq, _bf16r(_silu_f32(acc)), x_val)
                            y_p1 = _bfly(y_bf16, 1)
                            s_dst = cute.arch.make_warp_uniform(
                                _si(
                                    is_v,
                                    sb
                                    + Int32(OFF_V)
                                    + ((t_u * Int32(3) + j_sub) * Int32(_DV) + w_loc * Int32(32))
                                    * Int32(2),
                                    _si(
                                        is_q,
                                        sb
                                        + Int32(OFF_Q)
                                        + (t_u * Int32(_DK) + w_loc * Int32(32)) * Int32(2),
                                        sb
                                        + Int32(OFF_K)
                                        + (
                                            (t_u * Int32(3) + j_sub) * Int32(_DK)
                                            + w_loc * Int32(32)
                                        )
                                        * Int32(2),
                                    ),
                                )
                            )
                            if (lane & Int32(1)) == Int32(0):
                                _sts_u32(
                                    s_dst + (lane >> Int32(1)) * Int32(4),
                                    _bf16x2_pack(y_bf16, y_p1),
                                )

                            if cutlass.const_expr(COMPACT_VERIFY):
                                if live_inter & (not is_q):
                                    _syncwarp()
                                    if lane < Int32(4):
                                        q0, q1, q2, q3 = _lds_v4_b32(s_dst + lane * Int32(16))
                                        if is_k:
                                            _st_v4_b32_ef(
                                                _lds_i64(sb + Int32(OFF_PTRS + 16))
                                                + (
                                                    Int64(t_u) * stride_ck_t
                                                    + Int64(j_sub * Int32(H) + head) * Int64(_DK)
                                                    + Int64(w_loc * Int32(32))
                                                )
                                                * Int64(2)
                                                + Int64(lane * Int32(16)),
                                                q0,
                                                q1,
                                                q2,
                                                q3,
                                            )
                                        else:
                                            _st_v4_b32_ef(
                                                _lds_i64(sb + Int32(OFF_PTRS + 24))
                                                + (
                                                    Int64(t_u) * stride_cv_t
                                                    + Int64(j_sub * Int32(H) + head) * Int64(_DV)
                                                    + Int64(w_loc * Int32(32))
                                                )
                                                * Int64(2)
                                                + Int64(lane * Int32(16)),
                                                q0,
                                                q1,
                                                q2,
                                                q3,
                                            )

                            if not is_v:
                                ysq = _mul(y_bf16, y_bf16)
                                for msk in cutlass.range_constexpr(5):
                                    ysq = _add(ysq, _bfly(ysq, 1 << msk))
                                if lane == Int32(0):
                                    red_slot = _si(is_q, Int32(3), j_sub)
                                    _sts_f32(
                                        sb
                                        + Int32(OFF_META)
                                        + ((t_u * Int32(4) + red_slot) * Int32(4) + w_loc)
                                        * Int32(4),
                                        ysq,
                                    )
                    else:
                        x_val = _ld_bf16(
                            Int64(g_proj.iterator.toint())
                            + (Int64(seq) * stride_pt + Int64(Int32(RAW_OFF) + ch_wbase_u + lane))
                            * Int64(2)
                        )
                        w0, w1 = _bf16x2_unpack(cw0)
                        acc = _fma(h1, w1, _mul(h0, w0))
                        w2, w3 = _bf16x2_unpack(cw1)
                        acc = _fma(x_val, w3, _fma(h2, w2, acc))
                        if conv_dst_live:
                            ph0 = _bfly(h1, 1)
                            ph1 = _bfly(h2, 1)
                            ph2 = _bfly(x_val, 1)
                            if (lane & Int32(1)) == Int32(0):
                                pi3 = (lane >> Int32(1)) * Int32(12)
                                _sts_u32(warp_pack + pi3, _bf16x2_pack(h1, h2))
                                _sts_u32(warp_pack + pi3 + Int32(4), _bf16x2_pack(x_val, ph0))
                                _sts_u32(warp_pack + pi3 + Int32(8), _bf16x2_pack(ph1, ph2))
                            _syncwarp()
                            if lane < Int32(12):
                                o0, o1, o2, o3 = _lds_v4_b32(warp_pack + lane * Int32(16))
                                dst_conv = (
                                    _lds_i64(sb + Int32(OFF_PTRS + 0))
                                    + Int64(ch_wbase_u) * Int64(6)
                                    + Int64(lane * Int32(16))
                                )
                                _st_v4_b32_ef(dst_conv, o0, o1, o2, o3)
                            _syncwarp()
                        y_bf16 = _sf(live_seq, _bf16r(_silu_f32(acc)), x_val)
                        y_p1 = _bfly(y_bf16, 1)
                        s_dst = cute.arch.make_warp_uniform(
                            _si(
                                is_v,
                                sb
                                + Int32(OFF_V)
                                + (j_sub * Int32(_DV) + w_loc * Int32(32)) * Int32(2),
                                _si(
                                    is_q,
                                    sb + Int32(OFF_Q) + (w_loc * Int32(32)) * Int32(2),
                                    sb
                                    + Int32(OFF_K)
                                    + (j_sub * Int32(_DK) + w_loc * Int32(32)) * Int32(2),
                                ),
                            )
                        )
                        if (lane & Int32(1)) == Int32(0):
                            _sts_u32(
                                s_dst + (lane >> Int32(1)) * Int32(4), _bf16x2_pack(y_bf16, y_p1)
                            )
                        if not is_v:
                            ysq = _mul(y_bf16, y_bf16)
                            for msk in cutlass.range_constexpr(5):
                                ysq = _add(ysq, _bfly(ysq, 1 << msk))
                            if lane == Int32(0):
                                red_slot = _si(is_q, Int32(3), j_sub)
                                _sts_f32(
                                    sb + Int32(OFF_META) + (red_slot * Int32(4) + w_loc) * Int32(4),
                                    ysq,
                                )
                else:
                    if warp == Int32(6):
                        if lane < Int32(W):
                            neg_a = _ld_f32_nc(
                                Int64(g_neg_a.iterator.toint()) + Int64(head) * Int64(4)
                            )
                            dt_b = _ld_f32_nc(
                                Int64(g_dt_bias.iterator.toint()) + Int64(head) * Int64(4)
                            )
                            t_raw = _ld_bf16(
                                Int64(g_proj.iterator.toint())
                                + (
                                    Int64(seq * Int32(W) + lane) * stride_pt
                                    + Int64(TIME_OFF + head)
                                )
                                * Int64(2)
                            )
                            sp_in = _add(t_raw, dt_b)
                            sp = _sf(
                                sp_in > Float32(20.0),
                                sp_in,
                                _mul(
                                    Float32(0.6931471805599453),
                                    _lg2(_add(Float32(1.0), _expf(sp_in))),
                                ),
                            )
                            dec = _expf(_maxf(_mul(neg_a, sp), _sub(Float32(0.0), g_clamp_value)))
                            _sts_f32(sb + Int32(OFF_DEC) + lane * Int32(4), dec)
                            if cutlass.const_expr(COMPACT_VERIFY):
                                if live_inter:
                                    _st_f32(
                                        Int64(g_cd.iterator.toint())
                                        + (
                                            Int64(inter_row) * stride_cd_r
                                            + Int64(lane) * stride_cd_t
                                            + Int64(head)
                                        )
                                        * Int64(4),
                                        dec,
                                    )
                        if lane < Int32(W * _M_SUBSTEPS):
                            tb = lane // Int32(_M_SUBSTEPS)
                            jb = lane - tb * Int32(_M_SUBSTEPS)
                            b_raw = _ld_bf16(
                                Int64(g_proj.iterator.toint())
                                + (
                                    Int64(seq * Int32(W) + tb) * stride_pt
                                    + Int64(Int32(BETA_OFF) + jb * Int32(H) + head)
                                )
                                * Int64(2)
                            )
                            bj = _sigmoid_f32(b_raw)
                            _sts_f32(sb + Int32(OFF_BETA) + lane * Int32(4), bj)
                            if cutlass.const_expr(COMPACT_VERIFY):
                                if live_inter:
                                    _st_f32(
                                        Int64(g_cb.iterator.toint())
                                        + (
                                            Int64(inter_row) * stride_cb_r
                                            + Int64(tb) * stride_cb_t
                                            + Int64(jb * Int32(H) + head)
                                        )
                                        * Int64(4),
                                        bj,
                                    )

            _mbar_wait_cta(sb + Int32(OFF_BARS), Int32(0))
            cute.arch.barrier()

            # Precompute ALL W * 4 inv_norms ONCE in 4*W lanes of warp 0.
            if tid < Int32(W * 4):
                kp0, kp1, kp2, kp3 = _lds_v4_f32(sb + Int32(OFF_META) + tid * Int32(16))
                inv_n = _rsqrt(_add(_add(_add(kp0, kp1), _add(kp2, kp3)), Float32(1e-6)))
                inv_n = _sf((tid & Int32(3)) == Int32(3), _mul(inv_n, Float32(_QSCALE)), inv_n)
                _sts_f32(sb + Int32(OFF_INVN) + tid * Int32(4), inv_n)
            cute.arch.barrier()

            # ================================================================
            # PHASE 2: ROLLED 2-PASS BLOCK_V=32 REUSING ONE 16 KiB STATE BUFFER
            #   - Keep `p0..p7` strictly loop-local inside `vp_i` (zero loop-carried
            #     64-bit phi nodes across `vp`!) AND keep `v_row`/`k_grp` outside `t`
            #     so `ptxas` allocates cleanly with **0 B stack / 0 B spills @ 40 regs**!
            # ================================================================
            v_row = tid >> Int32(3)
            k_grp = tid & Int32(7)
            for vp_i in cutlass.range(2, unroll=1):
                vp = cute.arch.make_warp_uniform(Int32(vp_i))
                if vp == Int32(1):
                    _mbar_wait_cta(sb + Int32(OFF_BARS + 8), Int32(0))

                p0 = Int64(0)
                p1 = Int64(0)
                p2 = Int64(0)
                p3 = Int64(0)
                p4 = Int64(0)
                p5 = Int64(0)
                p6 = Int64(0)
                p7 = Int64(0)
                if live_seq:
                    p0, p1, p2, p3, p4, p5, p6, p7 = _load_state_1way(
                        sb, v_row, k_grp, state_bf16=STATE_BF16
                    )

                # For read-only compact verify: overlap Pass 1 1D TMA load with Pass 0 recurrence!
                if cutlass.const_expr(COMPACT_VERIFY):
                    if vp == Int32(0):
                        cute.arch.barrier()
                        if tid == Int32(0):
                            if live_seq:
                                pol1 = _evict_first()
                                st_g1 = Int64(g_state.iterator.toint()) + (
                                    Int64(slot) * stride_ss
                                    + Int64(head) * stride_sh
                                    + Int64(_BLOCK_V * _DK)
                                ) * Int64(ST_ELEM_B)
                                _mbar_arrive_expect_tx(sb + Int32(OFF_BARS + 8), Int32(ST_BYTES))
                                _tma_1d_load(
                                    sb, st_g1, Int32(ST_BYTES), sb + Int32(OFF_BARS + 8), pol1
                                )
                            else:
                                _mbar_arrive_expect_tx(sb + Int32(OFF_BARS + 8), Int32(0))

                # Runtime-bound upper limit `n_tok_u` (from `n_tok`) keeps `W==1` and `W==4` on the
                # exact same rolled loop structure (0 B spills across ALL 14 variants!).
                n_tok_u = cute.arch.make_warp_uniform(n_tok)
                for t in cutlass.range(0, n_tok_u, 1, unroll=1):
                    t_u = cute.arch.make_warp_uniform(Int32(t))
                    dec = _lds_f32(sb + Int32(OFF_DEC) + t_u * Int32(4))
                    p0, p1, p2, p3, p4, p5, p6, p7 = _scale8_i64(
                        dec, p0, p1, p2, p3, p4, p5, p6, p7
                    )

                    for j in cutlass.range(_M_SUBSTEPS, unroll=1):
                        j_u = cute.arch.make_warp_uniform(Int32(j))
                        kb0 = cute.arch.make_warp_uniform(
                            sb + Int32(OFF_K) + (t_u * Int32(3) + j_u) * Int32(256)
                        ) + k_grp * Int32(16)
                        inv_kn = _lds_f32(sb + Int32(OFF_INVN) + (t_u * Int32(4) + j_u) * Int32(4))
                        bj = _lds_f32(sb + Int32(OFF_BETA) + (t_u * Int32(3) + j_u) * Int32(4))
                        val_v = _lds_bf16(
                            cute.arch.make_warp_uniform(
                                sb
                                + Int32(OFF_V)
                                + ((t_u * Int32(3) + j_u) * Int32(_DV) + vp * Int32(_BLOCK_V))
                                * Int32(2)
                            )
                            + v_row * Int32(2)
                        )
                        p0, p1, p2, p3, p4, p5, p6, p7 = _householder_step16_i64(
                            kb0, inv_kn, bj, val_v, p0, p1, p2, p3, p4, p5, p6, p7
                        )

                    # Optional async 1D TMA state writeback (W==1 or FULLSSM).
                    if cutlass.const_expr((W == 1) or (not COMPACT_VERIFY)):
                        do_wr = live_seq if cutlass.const_expr(W == 1) else live_inter
                        if do_wr:
                            _store_state_1way(
                                sb,
                                v_row,
                                k_grp,
                                p0,
                                p1,
                                p2,
                                p3,
                                p4,
                                p5,
                                p6,
                                p7,
                                state_bf16=STATE_BF16,
                            )
                        _fence_proxy_async_shared()
                        cute.arch.barrier()
                        if do_wr & (tid == Int32(0)):
                            pol_st = _evict_first()
                            if cutlass.const_expr(W == 1):
                                dst_st = Int64(g_state.iterator.toint()) + (
                                    Int64(slot) * stride_ss
                                    + Int64(head) * stride_sh
                                    + Int64(vp * Int32(_BLOCK_V * _DK))
                                ) * Int64(ST_ELEM_B)
                            else:
                                dst_st = Int64(g_inter_ssm.iterator.toint()) + (
                                    Int64(inter_row) * stride_isr
                                    + Int64(t_u) * stride_ist
                                    + Int64(head) * stride_ish
                                    + Int64(vp * Int32(_BLOCK_V * _DK))
                                ) * Int64(ST_ELEM_B)
                            _tma_1d_store(dst_st, sb, Int32(ST_BYTES), pol_st)
                            cute.arch.cp_async_bulk_commit_group()
                            # Drain SMEM read before next token writeback OR before Pass-1 TMA load!
                            if (vp == Int32(0)) | ((t_u + Int32(1)) < n_tok_u):
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                        if (vp == Int32(0)) | ((t_u + Int32(1)) < n_tok_u):
                            cute.arch.barrier()

                    qb0 = cute.arch.make_warp_uniform(
                        sb + Int32(OFF_Q) + t_u * Int32(256)
                    ) + k_grp * Int32(16)
                    yp = _dot16_i64(qb0, p0, p1, p2, p3, p4, p5, p6, p7)
                    if k_grp == Int32(0):
                        v_glob = vp * Int32(_BLOCK_V) + v_row
                        inv_qs = _lds_f32(
                            sb + Int32(OFF_INVN) + (t_u * Int32(4) + Int32(3)) * Int32(4)
                        )
                        yb = _bf16r(_mul(yp, inv_qs))
                        g_val = _ld_bf16(
                            Int64(g_proj.iterator.toint())
                            + (
                                Int64(seq * Int32(W) + t_u) * stride_pt
                                + Int64(head * Int32(_DV) + v_glob)
                            )
                            * Int64(2)
                        )
                        _sts_f32(
                            sb + Int32(OFF_WORK) + (t_u * Int32(_DV) + v_glob) * Int32(4),
                            _mul(yb, _silu_f32(g_val)),
                        )

                # For writeback modes (W==1 or FULLSSM): issue Pass-1 1D TMA after Pass-0 store drained!
                if cutlass.const_expr((W == 1) or (not COMPACT_VERIFY)):
                    if vp == Int32(0):
                        if tid == Int32(0):
                            if live_seq:
                                pol1 = _evict_first()
                                st_g1 = Int64(g_state.iterator.toint()) + (
                                    Int64(slot) * stride_ss
                                    + Int64(head) * stride_sh
                                    + Int64(_BLOCK_V * _DK)
                                ) * Int64(ST_ELEM_B)
                                _mbar_arrive_expect_tx(sb + Int32(OFF_BARS + 8), Int32(ST_BYTES))
                                _tma_1d_load(
                                    sb, st_g1, Int32(ST_BYTES), sb + Int32(OFF_BARS + 8), pol1
                                )
                            else:
                                _mbar_arrive_expect_tx(sb + Int32(OFF_BARS + 8), Int32(0))

            # ================================================================
            # PHASE 3: 100%-ACTIVE PARALLEL LOCAL-SMEM RMSNORM + 128-BIT EPILOGUE
            # ================================================================
            cute.arch.barrier()
            if warp < Int32(W * 2):
                t_out = cute.arch.make_warp_uniform(warp >> Int32(1))
                v_out = (cute.arch.make_warp_uniform(warp & Int32(1)) << Int32(5)) + lane
                gv = _lds_f32(
                    cute.arch.make_warp_uniform(sb + Int32(OFF_WORK) + t_out * Int32(_DV * 4))
                    + v_out * Int32(4)
                )
                gsq = _mul(gv, gv)
                for msk in cutlass.range_constexpr(5):
                    gsq = _add(gsq, _bfly(gsq, 1 << msk))
                if lane == Int32(0):
                    _sts_f32(sb + Int32(OFF_RMS) + warp * Int32(4), gsq)
            cute.arch.barrier()

            if warp < Int32(W * 2):
                t_out = cute.arch.make_warp_uniform(warp >> Int32(1))
                half_w = cute.arch.make_warp_uniform(warp & Int32(1))
                v_out = (half_w << Int32(5)) + lane
                tok_out = cute.arch.make_warp_uniform(seq * Int32(W) + t_out)
                gv = _lds_f32(
                    cute.arch.make_warp_uniform(sb + Int32(OFF_WORK) + t_out * Int32(_DV * 4))
                    + v_out * Int32(4)
                )
                ss0 = _lds_f32(
                    cute.arch.make_warp_uniform(sb + Int32(OFF_RMS) + (t_out * Int32(2)) * Int32(4))
                )
                ss1 = _lds_f32(
                    cute.arch.make_warp_uniform(
                        sb + Int32(OFF_RMS) + (t_out * Int32(2) + Int32(1)) * Int32(4)
                    )
                )
                inv_rms = _rsqrt(_fma(_add(ss0, ss1), Float32(1.0 / _DV), gdp_eps))
                _emit_epilogue_warp(
                    tok_out=tok_out,
                    head=head,
                    v_out=v_out,
                    half_w=half_w,
                    lane=lane,
                    gv=gv,
                    inv_rms=inv_rms,
                    p_norm_w=Int64(g_norm_w.iterator.toint()),
                    p_out_bf16=Int64(g_out_bf16.iterator.toint()),
                    p_out_fp8=Int64(g_out_fp8.iterator.toint()),
                    p_out_sf=Int64(g_out_sf.iterator.toint()),
                    stride_mt=stride_mt,
                    stride_qt=stride_qt,
                    padded_k_blocks=padded_k_blocks,
                    out_mxfp8=OUT_MXFP8,
                )

            if cutlass.const_expr((W == 1) or (not COMPACT_VERIFY)):
                if tid == Int32(0):
                    cute.arch.cp_async_bulk_wait_group(0, read=True)

            if cutlass.const_expr(OUT_MXFP8):
                pad_rows = cute.arch.make_warp_uniform(padded_tokens - total_tokens)
                if pad_rows > Int32(0):
                    pkb_u = cute.arch.make_warp_uniform(padded_k_blocks)
                    tot_u = cute.arch.make_warp_uniform(total_tokens)
                    total_pad_sf = cute.arch.make_warp_uniform(pad_rows * pkb_u)
                    idx = cute.arch.make_warp_uniform(bidx) * Int32(_NTHR) + tid
                    step = cute.arch.make_warp_uniform(n_pairs * Int32(_NTHR))
                    p_sf = Int64(g_out_sf.iterator.toint())
                    while idx < total_pad_sf:
                        pr = tot_u + (idx // pkb_u)
                        pk = idx - (pr - tot_u) * pkb_u
                        _st_u8(
                            p_sf + _r128c4_sf_offset_i64(Int64(pr), Int64(pk), Int64(pkb_u)),
                            Int32(0),
                        )
                        idx = idx + step

        @cute.jit
        def __call__(
            self,
            g_state: cute.Tensor,
            g_inter_ssm: cute.Tensor,
            g_proj: cute.Tensor,
            g_conv_w: cute.Tensor,
            g_neg_a: cute.Tensor,
            g_dt_bias: cute.Tensor,
            g_norm_w: cute.Tensor,
            g_conv_pool: cute.Tensor,
            g_inter_conv: cute.Tensor,
            g_slots: cute.Tensor,
            g_inter_rows: cute.Tensor,
            g_out_bf16: cute.Tensor,
            g_out_fp8: cute.Tensor,
            g_out_sf: cute.Tensor,
            g_ck: cute.Tensor,
            g_cv: cute.Tensor,
            g_cd: cute.Tensor,
            g_cb: cute.Tensor,
            stride_ss: Int64,
            stride_sh: Int64,
            stride_isr: Int64,
            stride_ist: Int64,
            stride_ish: Int64,
            stride_pt: Int64,
            stride_wc: Int64,
            stride_cs: Int64,
            stride_icr: Int64,
            stride_ict: Int64,
            stride_mt: Int64,
            stride_qt: Int64,
            stride_ck_r: Int64,
            stride_ck_t: Int64,
            stride_cv_r: Int64,
            stride_cv_t: Int64,
            stride_cd_r: Int64,
            stride_cd_t: Int64,
            stride_cb_r: Int64,
            stride_cb_t: Int64,
            n_pairs: Int32,
            total_tokens: Int32,
            padded_tokens: Int32,
            padded_k_blocks: Int32,
            n_tok: Int32,
            g_clamp_value: Float32,
            gdp_eps: Float32,
            stream: Any,
        ) -> None:
            self.kernel(
                g_state,
                g_inter_ssm,
                g_proj,
                g_conv_w,
                g_neg_a,
                g_dt_bias,
                g_norm_w,
                g_conv_pool,
                g_inter_conv,
                g_slots,
                g_inter_rows,
                g_out_bf16,
                g_out_fp8,
                g_out_sf,
                g_ck,
                g_cv,
                g_cd,
                g_cb,
                stride_ss,
                stride_sh,
                stride_isr,
                stride_ist,
                stride_ish,
                stride_pt,
                stride_wc,
                stride_cs,
                stride_icr,
                stride_ict,
                stride_mt,
                stride_qt,
                stride_ck_r,
                stride_ck_t,
                stride_cv_r,
                stride_cv_t,
                stride_cd_r,
                stride_cd_t,
                stride_cb_r,
                stride_cb_t,
                n_pairs,
                total_tokens,
                padded_tokens,
                padded_k_blocks,
                n_tok,
                g_clamp_value,
                gdp_eps,
            ).launch(
                grid=(n_pairs, 1, 1),
                block=(_NTHR, 1, 1),
                smem=self.layout["total"],
                stream=stream,
                use_pdl=self.use_pdl,
                min_blocks_per_mp=SM103_DEP_GDP_V4_CTAS_PER_SM,
                max_number_threads=[_NTHR, 1, 1],
                preferred_smem_carveout=100,
            )

    Sm103DepGdpDecodeV4SingleKernel.kernel.set_name_prefix(
        Sm103DepGdpDecodeV4SingleKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    def _v4_fake_compile_args(state_bf16: bool) -> Tuple[Any, ...]:
        st_dt = BFloat16 if state_bf16 else Float32

        def _ft(dt: Any, align: int) -> Any:
            return make_fake_tensor(dt, (cute.sym_int(),), stride=(1,), assumed_align=align)

        return (
            _ft(st_dt, 16),  # g_state
            _ft(st_dt, 16),  # g_inter_ssm
            _ft(BFloat16, 2),  # g_proj
            _ft(BFloat16, 8),  # g_conv_w
            _ft(Float32, 4),  # g_neg_a
            _ft(Float32, 4),  # g_dt_bias
            _ft(BFloat16, 2),  # g_norm_w
            _ft(BFloat16, 16),  # g_conv_pool
            _ft(BFloat16, 16),  # g_inter_conv
            _ft(Int32, 4),  # g_slots
            _ft(Int32, 4),  # g_inter_rows
            _ft(BFloat16, 2),  # g_out_bf16
            _ft(cutlass.Uint8, 1),  # g_out_fp8
            _ft(cutlass.Uint8, 1),  # g_out_sf
            _ft(BFloat16, 2),  # g_ck
            _ft(BFloat16, 2),  # g_cv
            _ft(Float32, 4),  # g_cd
            _ft(Float32, 4),  # g_cb
            Int64(1),  # stride_ss
            Int64(1),  # stride_sh
            Int64(1),  # stride_isr
            Int64(1),  # stride_ist
            Int64(1),  # stride_ish
            Int64(1),  # stride_pt
            Int64(4),  # stride_wc
            Int64(1),  # stride_cs
            Int64(1),  # stride_icr
            Int64(1),  # stride_ict
            Int64(1),  # stride_mt
            Int64(1),  # stride_qt
            Int64(1),  # stride_ck_r
            Int64(1),  # stride_ck_t
            Int64(1),  # stride_cv_r
            Int64(1),  # stride_cv_t
            Int64(1),  # stride_cd_r
            Int64(1),  # stride_cd_t
            Int64(1),  # stride_cb_r
            Int64(1),  # stride_cb_t
            Int32(320),  # n_pairs
            Int32(32),  # total_tokens
            Int32(128),  # padded_tokens
            Int32(80),  # padded_k_blocks
            Int32(4),  # n_tok
            Float32(20.0),  # g_clamp_value
            Float32(1e-5),  # gdp_eps
            make_fake_stream(use_tvm_ffi_env_stream=True),
        )

    _V4_COMPILED_CACHE: dict[Tuple[Any, ...], Any] = {}
    _V4_COMPILE_LOCK = threading.Lock()

    def _get_compiled_v4_kernel(
        *,
        variant: str,
        tokens: int,
        heads: int,
        state_bf16: bool,
        out_mxfp8: bool,
        compact_verify: bool,
        use_pdl: bool,
        capturing: bool = False,
    ) -> Any:
        key = (
            str(variant),
            int(tokens),
            int(heads),
            bool(state_bf16),
            bool(out_mxfp8),
            bool(compact_verify and int(tokens) > 1),
            bool(use_pdl),
        )
        fn = _V4_COMPILED_CACHE.get(key)
        if fn is not None:
            return fn
        if capturing:
            return None
        with _V4_COMPILE_LOCK:
            fn = _V4_COMPILED_CACHE.get(key)
            if fn is not None:
                return fn
            if variant == "vsplit":
                kobj: Any = Sm103DepGdpDecodeV4VsplitKernel(
                    tokens=tokens,
                    heads=heads,
                    state_bf16=state_bf16,
                    out_mxfp8=out_mxfp8,
                    compact_verify=compact_verify,
                    use_pdl=use_pdl,
                )
            else:
                kobj = Sm103DepGdpDecodeV4SingleKernel(
                    tokens=tokens,
                    heads=heads,
                    state_bf16=state_bf16,
                    out_mxfp8=out_mxfp8,
                    compact_verify=compact_verify,
                    use_pdl=use_pdl,
                )
            fn = cute.compile(
                kobj,
                *_v4_fake_compile_args(state_bf16),
                options="--enable-tvm-ffi --opt-level 3",
            )
            _V4_COMPILED_CACHE[key] = fn
            return fn

    def compile_dep_gdp_v4_offline_cubin(
        *,
        dump_dir: str,
        variant: str = "vsplit",
        tokens: int = 4,
        heads: int = 40,
        state_bf16: bool = False,
        out_mxfp8: bool = False,
        compact_verify: bool = True,
        use_pdl: bool = False,
        gpu_arch: str = "sm_103a",
    ) -> Tuple[str, str]:
        """Compile a v4 TVM-FFI kernel offline (zero GPU required) and return ``(ptx_path, cubin_path)``."""
        os.makedirs(dump_dir, exist_ok=True)
        if variant == "vsplit":
            kobj: Any = Sm103DepGdpDecodeV4VsplitKernel(
                tokens=tokens,
                heads=heads,
                state_bf16=state_bf16,
                out_mxfp8=out_mxfp8,
                compact_verify=compact_verify,
                use_pdl=use_pdl,
            )
        elif variant == "single":
            kobj = Sm103DepGdpDecodeV4SingleKernel(
                tokens=tokens,
                heads=heads,
                state_bf16=state_bf16,
                out_mxfp8=out_mxfp8,
                compact_verify=compact_verify,
                use_pdl=use_pdl,
            )
        else:
            raise ValueError(f"Unknown v4 variant: {variant!r}")
        cute.compile(
            kobj,
            *_v4_fake_compile_args(state_bf16),
            options=(
                f"--enable-tvm-ffi --opt-level 3 --gpu-arch {gpu_arch} "
                f"--keep-ptx --keep-cubin --dump-dir {dump_dir}"
            ),
        )
        ptx_files = sorted(
            os.path.join(dump_dir, f) for f in os.listdir(dump_dir) if f.endswith(".ptx")
        )
        cubin_files = sorted(
            os.path.join(dump_dir, f) for f in os.listdir(dump_dir) if f.endswith(".cubin")
        )
        if not ptx_files or not cubin_files:
            raise RuntimeError(f"Expected .ptx and .cubin in {dump_dir}")
        return ptx_files[-1], cubin_files[-1]


# ===========================================================================
# Warmup & Zero-Overhead TVM-FFI Runtime Launcher
# ===========================================================================


def _flat_view(t: torch.Tensor) -> torch.Tensor:
    """Return a 1-D byte-preserving view over the tensor's underlying storage at its data_ptr."""
    return t.reshape(-1) if t.is_contiguous() else torch.as_strided(t, (1,), (1,))


def warmup_sm103_dep_gdp_decode_v4(
    *,
    heads: int = 40,
    widths: Tuple[int, ...] = (1, 4),
    state_dtypes: Tuple[torch.dtype, ...] = (torch.float32,),
    out_mxfp8_modes: Tuple[bool, ...] = (False, True),
    compact_verify: bool = True,
    use_pdl: Optional[bool] = None,
    v4_mode: Optional[str] = None,
) -> bool:
    """Pre-compile SM103 v4 TVM-FFI kernels outside CUDA-graph capture (0 B capture allocs).

    When resolved mode is ``"auto"`` (hybrid ``B * H <= 456 -> vsplit``, ``B * H > 456 -> single``),
    pre-compiles BOTH ``"vsplit"`` and ``"single"`` so CUDA-graph capture across all batch buckets
    (e.g. ``[1, 8, 16, 32]``) allocates ``0 B`` and suffers zero capture-time fallback misses.
    """
    if not _HAS_CUTEDSL or not torch.cuda.is_available():
        return False
    if _is_stream_capturing(torch.device("cuda", torch.cuda.current_device())):
        return False
    pdl = dep_gdp_decode_v4_pdl_enabled() if use_pdl is None else bool(use_pdl)
    resolved_mode = dep_gdp_decode_v4_mode() if v4_mode is None else str(v4_mode).strip().lower()
    if resolved_mode in ("vsplit", "single"):
        variants: Tuple[str, ...] = (resolved_mode,)
    else:
        variants = ("vsplit", "single")
    for w in widths:
        if int(w) not in _SUPPORTED_WIDTHS:
            continue
        cv = bool(compact_verify and int(w) > 1)
        for variant in variants:
            for sd in state_dtypes:
                if sd not in (torch.float32, torch.bfloat16):
                    continue
                s_bf16 = sd == torch.bfloat16
                for mxfp8 in out_mxfp8_modes:
                    if mxfp8 and ((int(heads) * _DV) // 32) % 4 != 0:
                        continue
                    _get_compiled_v4_kernel(
                        variant=variant,
                        tokens=int(w),
                        heads=int(heads),
                        state_bf16=s_bf16,
                        out_mxfp8=bool(mxfp8),
                        compact_verify=cv,
                        use_pdl=pdl,
                        capturing=False,
                    )
    return True


def launch_sm103_dep_gdp_decode_v4(
    projection: torch.Tensor,
    gdp_conv_w: torch.Tensor,
    neg_exp_a_log: torch.Tensor,
    gdp_dt_bias: torch.Tensor,
    gdp_norm: torch.Tensor,
    cache: Any,
    slots: torch.Tensor,
    *,
    width: int,
    heads: int,
    m: int,
    dv: int,
    dk: int,
    g_clamp_value: float,
    gdp_eps: float,
    intermediate_rows: Optional[torch.Tensor] = None,
    mixed_out: Optional[torch.Tensor] = None,
    return_mxfp8: bool = False,
    use_compact_verify: bool = False,
    use_pdl: Optional[bool] = None,
    v4_mode: Optional[str] = None,
) -> Any:
    """Launch SM103 TVM-FFI DEP GDP Decode/Verify v4 on CUDA.

    Returns ``mixed_out [B*W, H*DV]`` BF16 (``return_mxfp8=False``) or
    ``(out_fp8 [B*W, H*DV] E4M3, out_sf [pad_up(B*W,128)*pad_up(H*DV//32,4)] uint8)``
    (``return_mxfp8=True``). Returns ``None`` on any alignment/dtype mismatch or uncompiled
    CUDA-graph capture miss so caller cleanly falls back to SM103 ``v2``!
    """
    if not _HAS_CUTEDSL or not projection.is_cuda:
        return None
    if (
        int(width) not in _SUPPORTED_WIDTHS
        or int(m) != _M_SUBSTEPS
        or int(dk) != _DK
        or int(dv) != _DV
    ):
        return None
    if projection.stride(-1) != 1 or gdp_conv_w.stride(-1) != 1:
        return None
    if (gdp_conv_w.data_ptr() % 8) != 0 or (gdp_conv_w.stride(0) % 4) != 0:
        return None
    if (
        not neg_exp_a_log.is_contiguous()
        or not gdp_dt_bias.is_contiguous()
        or not gdp_norm.is_contiguous()
    ):
        return None
    if neg_exp_a_log.dtype != torch.float32 or gdp_dt_bias.dtype != torch.float32:
        return None
    if gdp_norm.dtype != torch.bfloat16 or slots.dtype != torch.int32:
        return None
    if not _aligned_conv_pool_3d(cache.conv):
        return None

    state = cache.temporal
    if not _tma_1d_compatible_state_4d(state, heads, dv, dk):
        return None
    state_bf16 = state.dtype == torch.bfloat16
    if not state_bf16 and state.dtype != torch.float32:
        return None

    cv_active = bool(use_compact_verify and int(width) > 1)
    inter_conv = cache.intermediate_conv_window if int(width) > 1 else None
    inter_ssm = None if cv_active else (cache.intermediate_ssm if int(width) > 1 else None)
    if int(width) > 1:
        if (
            inter_conv is None
            or intermediate_rows is None
            or intermediate_rows.dtype != torch.int32
            or not _aligned_inter_conv_4d(inter_conv)
        ):
            return None
        if not cv_active:
            if inter_ssm is None or not _tma_1d_compatible_inter_ssm_5d(
                inter_ssm, int(width), heads, dv, dk, state.dtype
            ):
                return None

    ck = cache.compact_verify_k if cv_active else None
    cv = cache.compact_verify_v if cv_active else None
    cd = cache.compact_verify_decay if cv_active else None
    cb = cache.compact_verify_beta if cv_active else None
    if cv_active:
        if ck is None or cv is None or cd is None or cb is None:
            return None
        if (
            not _aligned_compact_kv_5d(ck, heads, dk)
            or not _aligned_compact_kv_5d(cv, heads, dv)
            or cd.dtype != torch.float32
            or cb.dtype != torch.float32
            or cd.stride(-1) != 1
            or cb.stride(-1) != 1
            or cb.stride(-2) != heads
        ):
            return None

    batch = int(slots.shape[0])
    n_pairs = batch * int(heads)
    pdl = dep_gdp_decode_v4_pdl_enabled() if use_pdl is None else bool(use_pdl)
    variant = resolve_dep_gdp_v4_variant(
        width=int(width),
        compact_verify=cv_active,
        v4_mode=v4_mode,
        n_pairs=n_pairs,
    )
    capturing = _is_stream_capturing(projection.device)
    fn = _get_compiled_v4_kernel(
        variant=variant,
        tokens=int(width),
        heads=int(heads),
        state_bf16=state_bf16,
        out_mxfp8=bool(return_mxfp8),
        compact_verify=cv_active,
        use_pdl=pdl,
        capturing=capturing,
    )
    if fn is None:
        return None

    total_tokens = batch * int(width)
    v_dim = int(heads) * int(dv)
    k_blocks = v_dim // 32
    padded_tokens = _pad_up(total_tokens, 128)
    padded_k_blocks = _pad_up(k_blocks, 4)

    slots_c = slots if slots.is_contiguous() else slots.contiguous()
    ir_c = (
        (intermediate_rows if intermediate_rows.is_contiguous() else intermediate_rows.contiguous())
        if intermediate_rows is not None
        else slots_c
    )

    dummy_u8 = projection.view(torch.uint8)
    if return_mxfp8:
        out_fp8 = torch.empty(
            (total_tokens, v_dim), dtype=torch.float8_e4m3fn, device=projection.device
        )
        out_sf = torch.empty(
            (padded_tokens * padded_k_blocks,), dtype=torch.uint8, device=projection.device
        )
        if (out_fp8.data_ptr() % 16) != 0 or (out_fp8.stride(0) % 16) != 0:
            return None
        out_bf16 = projection
        out_fp8_u8 = out_fp8.view(torch.uint8)
    else:
        if mixed_out is None:
            out_bf16 = torch.empty(
                (total_tokens, v_dim), dtype=torch.bfloat16, device=projection.device
            )
        else:
            if (
                mixed_out.stride(-1) != 1
                or mixed_out.dtype != torch.bfloat16
                or (mixed_out.data_ptr() % 16) != 0
                or ((mixed_out.stride(0) * 2) % 16) != 0
            ):
                return None
            out_bf16 = mixed_out
        out_fp8 = projection
        out_fp8_u8 = dummy_u8
        out_sf = dummy_u8

    inter_ssm_arg = inter_ssm if inter_ssm is not None else state
    inter_conv_arg = inter_conv if inter_conv is not None else cache.conv
    ck_arg = ck if ck is not None else projection
    cv_arg = cv if cv is not None else projection
    cd_arg = cd if cd is not None else neg_exp_a_log
    cb_arg = cb if cb is not None else neg_exp_a_log

    fn(
        _flat_view(state),
        _flat_view(inter_ssm_arg),
        _flat_view(projection),
        _flat_view(gdp_conv_w),
        _flat_view(neg_exp_a_log),
        _flat_view(gdp_dt_bias),
        _flat_view(gdp_norm),
        _flat_view(cache.conv),
        _flat_view(inter_conv_arg),
        _flat_view(slots_c),
        _flat_view(ir_c),
        _flat_view(out_bf16),
        _flat_view(out_fp8_u8),
        _flat_view(out_sf),
        _flat_view(ck_arg),
        _flat_view(cv_arg),
        _flat_view(cd_arg),
        _flat_view(cb_arg),
        int(state.stride(0)),
        int(state.stride(1)),
        int(inter_ssm.stride(0)) if inter_ssm is not None else 0,
        int(inter_ssm.stride(1)) if inter_ssm is not None else 0,
        int(inter_ssm.stride(2)) if inter_ssm is not None else 0,
        int(projection.stride(0)),
        int(gdp_conv_w.stride(0)),
        int(cache.conv.stride(0)),
        int(inter_conv.stride(0)) if inter_conv is not None else 0,
        int(inter_conv.stride(1)) if inter_conv is not None else 0,
        int(out_bf16.stride(0)),
        int(out_fp8.stride(0)) if return_mxfp8 else v_dim,
        int(ck.stride(0)) if ck is not None else 0,
        int(ck.stride(1)) if ck is not None else 0,
        int(cv.stride(0)) if cv is not None else 0,
        int(cv.stride(1)) if cv is not None else 0,
        int(cd.stride(0)) if cd is not None else 0,
        int(cd.stride(1)) if cd is not None else 0,
        int(cb.stride(0)) if cb is not None else 0,
        int(cb.stride(1)) if cb is not None else 0,
        batch * int(heads),
        total_tokens,
        padded_tokens,
        padded_k_blocks,
        int(width),
        float(g_clamp_value),
        float(gdp_eps),
    )
    if return_mxfp8:
        return out_fp8, out_sf
    return out_bf16


# ===========================================================================
# Exact CPU Reference Simulator (Mirrors 2-CTA Split Conv + DSMEM RMSNorm + 1-Way State)
# ===========================================================================


def dep_gdp_decode_v4_ref(
    projection: torch.Tensor,
    gdp_conv_w: torch.Tensor,
    neg_exp_a_log: torch.Tensor,
    gdp_dt_bias: torch.Tensor,
    gdp_norm: torch.Tensor,
    cache: Any,
    slots: torch.Tensor,
    *,
    width: int,
    heads: int,
    m: int,
    dv: int,
    dk: int,
    g_clamp_value: float,
    gdp_eps: float,
    intermediate_rows: Optional[torch.Tensor] = None,
    mixed_out: Optional[torch.Tensor] = None,
    return_mxfp8: bool = False,
    variant: str = "vsplit",
) -> Any:
    """Exact CPU simulation of SM103 ``v4`` (both ``vsplit`` 2-CTA cluster & ``single`` modes).

    Mirrors the exact split-conv K01/K2Q ownership + DSMEM swap, single-pass ``v_half in {0, 1}``
    Householder recurrence, and DSMEM ``STAS.128`` partial-sum RMSNorm + BF16 / 128x4 MXFP8
    epilogue, including inactive ``slot == -1`` / ``inter_row == -1`` no-op semantics.
    """
    batch = int(slots.shape[0])
    total_tokens = batch * int(width)
    v_dim = int(heads) * int(dv)
    k_blocks = v_dim // 32
    padded_tokens = _pad_up(total_tokens, 128)
    padded_k_blocks = _pad_up(k_blocks, 4)

    if return_mxfp8:
        out_fp8 = torch.empty(
            (total_tokens, v_dim), dtype=torch.float8_e4m3fn, device=projection.device
        )
        out_sf = torch.zeros(
            (padded_tokens * padded_k_blocks,), dtype=torch.uint8, device=projection.device
        )
    else:
        if mixed_out is None:
            mixed_out = torch.empty(
                (total_tokens, v_dim), dtype=projection.dtype, device=projection.device
            )
    if total_tokens == 0:
        return (out_fp8, out_sf) if return_mxfp8 else mixed_out

    use_compact_verify = (
        int(width) > 1
        and getattr(cache, "compact_verify_k", None) is not None
        and getattr(cache, "compact_verify_v", None) is not None
        and getattr(cache, "compact_verify_decay", None) is not None
        and getattr(cache, "compact_verify_beta", None) is not None
    )
    inter_conv = cache.intermediate_conv_window if int(width) > 1 else None
    inter_ssm = None if use_compact_verify else (cache.intermediate_ssm if int(width) > 1 else None)
    ck = cache.compact_verify_k if use_compact_verify else None
    cv = cache.compact_verify_v if use_compact_verify else None
    cd = cache.compact_verify_decay if use_compact_verify else None
    cb = cache.compact_verify_beta if use_compact_verify else None

    raw_off = int(heads) * int(dv)
    v_sec = 0
    k_sec = int(m) * int(heads) * int(dv)
    q_sec = int(m) * int(heads) * (int(dv) + int(dk))
    conv_dim = q_sec + int(heads) * int(dk)
    beta_off = raw_off + conv_dim
    time_off = beta_off + int(m) * int(heads)
    q_scale = int(dk) ** -0.5

    w_f = gdp_conv_w.float()
    neg_a_f = neg_exp_a_log.float()
    dt_b_f = gdp_dt_bias.float()
    norm_f = gdp_norm.float()

    for pid in range(batch * int(heads)):
        seq = pid // int(heads)
        head = pid % int(heads)
        slot = int(slots[seq].item())
        live_seq = slot >= 0
        inter_row = (
            int(intermediate_rows[seq].item())
            if (int(width) > 1 and intermediate_rows is not None)
            else -1
        )
        live_inter = live_seq and (inter_row >= 0)

        # Phase 1: Split conv (CTA 0 owns K0,K1 + V[0..31]; CTA 1 owns K2,Q + V[32..63]) + DSMEM swap.
        s_k = torch.zeros(
            (int(width), int(m), int(dk)), dtype=torch.bfloat16, device=projection.device
        )
        s_v = torch.zeros(
            (int(width), int(m), int(dv)), dtype=torch.bfloat16, device=projection.device
        )
        s_q = torch.zeros((int(width), int(dk)), dtype=torch.bfloat16, device=projection.device)
        s_decay = torch.zeros((int(width),), dtype=torch.float32, device=projection.device)
        s_beta = torch.zeros((int(width), int(m)), dtype=torch.float32, device=projection.device)

        hist_k = torch.zeros((int(m), 3, int(dk)), dtype=torch.bfloat16, device=projection.device)
        hist_v = torch.zeros((int(m), 3, int(dv)), dtype=torch.bfloat16, device=projection.device)
        hist_q = torch.zeros((3, int(dk)), dtype=torch.bfloat16, device=projection.device)
        if live_seq:
            for j in range(int(m)):
                k0 = k_sec + (j * int(heads) + head) * int(dk)
                hist_k[j] = cache.conv[slot, k0 : k0 + int(dk), :].transpose(0, 1).clone()
                v0 = v_sec + (j * int(heads) + head) * int(dv)
                hist_v[j] = cache.conv[slot, v0 : v0 + int(dv), :].transpose(0, 1).clone()
            q0 = q_sec + head * int(dk)
            hist_q = cache.conv[slot, q0 : q0 + int(dk), :].transpose(0, 1).clone()

        for t in range(int(width)):
            tok = seq * int(width) + t
            proj_row = projection[tok]
            sp_in = proj_row[time_off + head].float() + dt_b_f[head]
            sp = sp_in if float(sp_in.item()) > 20.0 else torch.log1p(torch.exp(sp_in))
            dec = torch.exp(torch.clamp(neg_a_f[head] * sp, min=-float(g_clamp_value)))
            s_decay[t] = dec
            if use_compact_verify and live_inter:
                assert cd is not None
                cd[inter_row, t, head] = dec

            for j in range(int(m)):
                k0 = k_sec + (j * int(heads) + head) * int(dk)
                kx = proj_row[raw_off + k0 : raw_off + k0 + int(dk)]
                kw = w_f[k0 : k0 + int(dk)]
                k_acc = (
                    hist_k[j, 0].float() * kw[:, 0]
                    + hist_k[j, 1].float() * kw[:, 1]
                    + hist_k[j, 2].float() * kw[:, 2]
                    + kx.float() * kw[:, 3]
                )
                new_hk = torch.stack([hist_k[j, 1], hist_k[j, 2], kx], dim=0)
                hist_k[j] = new_hk
                if int(width) > 1:
                    if live_inter and inter_conv is not None:
                        inter_conv[inter_row, t, k0 : k0 + int(dk), :] = new_hk.transpose(0, 1)
                elif live_seq:
                    cache.conv[slot, k0 : k0 + int(dk), :] = new_hk.transpose(0, 1)
                k_bf16 = F.silu(k_acc).to(torch.bfloat16) if live_seq else kx
                s_k[t, j] = k_bf16

                v0 = v_sec + (j * int(heads) + head) * int(dv)
                vx = proj_row[raw_off + v0 : raw_off + v0 + int(dv)]
                vw = w_f[v0 : v0 + int(dv)]
                v_acc = (
                    hist_v[j, 0].float() * vw[:, 0]
                    + hist_v[j, 1].float() * vw[:, 1]
                    + hist_v[j, 2].float() * vw[:, 2]
                    + vx.float() * vw[:, 3]
                )
                new_hv = torch.stack([hist_v[j, 1], hist_v[j, 2], vx], dim=0)
                hist_v[j] = new_hv
                if int(width) > 1:
                    if live_inter and inter_conv is not None:
                        inter_conv[inter_row, t, v0 : v0 + int(dv), :] = new_hv.transpose(0, 1)
                elif live_seq:
                    cache.conv[slot, v0 : v0 + int(dv), :] = new_hv.transpose(0, 1)
                v_bf16 = F.silu(v_acc).to(torch.bfloat16) if live_seq else vx
                s_v[t, j] = v_bf16

                bj = torch.sigmoid(proj_row[beta_off + j * int(heads) + head].float())
                s_beta[t, j] = bj
                if use_compact_verify and live_inter:
                    assert ck is not None and cv is not None and cb is not None
                    ck[inter_row, t, j, head] = k_bf16
                    cv[inter_row, t, j, head] = v_bf16
                    cb[inter_row, t, j, head] = bj

            q0 = q_sec + head * int(dk)
            qx = proj_row[raw_off + q0 : raw_off + q0 + int(dk)]
            qw = w_f[q0 : q0 + int(dk)]
            q_acc = (
                hist_q[0].float() * qw[:, 0]
                + hist_q[1].float() * qw[:, 1]
                + hist_q[2].float() * qw[:, 2]
                + qx.float() * qw[:, 3]
            )
            new_hq = torch.stack([hist_q[1], hist_q[2], qx], dim=0)
            hist_q = new_hq
            if int(width) > 1:
                if live_inter and inter_conv is not None:
                    inter_conv[inter_row, t, q0 : q0 + int(dk), :] = new_hq.transpose(0, 1)
            elif live_seq:
                cache.conv[slot, q0 : q0 + int(dk), :] = new_hq.transpose(0, 1)
            s_q[t] = F.silu(q_acc).to(torch.bfloat16) if live_seq else qx

        # Phase 2: Two independent BLOCK_V=32 halves (2 CTAs in vsplit / 2 passes in single).
        gated_halves = [
            torch.zeros((int(width), _BLOCK_V), dtype=torch.float32, device=projection.device),
            torch.zeros((int(width), _BLOCK_V), dtype=torch.float32, device=projection.device),
        ]
        part_sq = [
            torch.zeros((int(width),), dtype=torch.float32, device=projection.device),
            torch.zeros((int(width),), dtype=torch.float32, device=projection.device),
        ]
        for vh in (0, 1):
            v0 = vh * _BLOCK_V
            v1 = v0 + _BLOCK_V
            st = (
                cache.temporal[slot, head, v0:v1].float().clone()
                if live_seq
                else torch.zeros((_BLOCK_V, int(dk)), dtype=torch.float32, device=projection.device)
            )
            for t in range(int(width)):
                tok = seq * int(width) + t
                st = st * s_decay[t]
                for j in range(int(m)):
                    key = s_k[t, j].float()
                    inv_kn = torch.rsqrt(key.square().sum() + 1e-6)
                    val = s_v[t, j, v0:v1].float()
                    ds = (val - (st * key[None, :]).sum(dim=-1) * inv_kn) * s_beta[t, j] * inv_kn
                    st = st + ds[:, None] * key[None, :]
                if int(width) > 1:
                    if (not use_compact_verify) and live_inter and inter_ssm is not None:
                        inter_ssm[inter_row, t, head, v0:v1] = st.to(inter_ssm.dtype)
                elif live_seq:
                    cache.temporal[slot, head, v0:v1] = st.to(cache.temporal.dtype)
                q = s_q[t].float()
                inv_qs = torch.rsqrt(q.square().sum() + 1e-6) * q_scale
                y_bf16 = ((st * q[None, :]).sum(dim=-1) * inv_qs).to(torch.bfloat16).float()
                g_val = projection[tok, head * int(dv) + v0 : head * int(dv) + v1].float()
                gv_h = y_bf16 * F.silu(g_val)
                gated_halves[vh][t] = gv_h
                part_sq[vh][t] = gv_h.square().sum()

        # Phase 3: DSMEM partial-sum exchange + Gated RMSNorm + BF16/MXFP8 output.
        for t in range(int(width)):
            tok = seq * int(width) + t
            tot_sq = part_sq[0][t] + part_sq[1][t]
            inv_rms = torch.rsqrt(tot_sq * (1.0 / int(dv)) + float(gdp_eps))
            for vh in (0, 1):
                v0 = vh * _BLOCK_V
                v1 = v0 + _BLOCK_V
                nw = norm_f[head * int(dv) + v0 : head * int(dv) + v1]
                mixed_h = (gated_halves[vh][t] * inv_rms * nw).to(torch.bfloat16)
                if return_mxfp8:
                    sl = mixed_h.float()
                    amax = float(sl.abs().max().item())
                    scale_raw = torch.tensor(amax * _E4M3_RCP, dtype=torch.float32)
                    bits = int(scale_raw.view(torch.int32).item())
                    exp_raw = ((bits >> 23) & 0xFF) + (1 if (bits & 0x7FFFFF) != 0 else 0)
                    exp_u8 = 0 if bits <= 0x00400000 else min(exp_raw, 254)
                    if amax == 0.0:
                        recip = 0.0
                    else:
                        rb = 0x00400000 if exp_u8 == 254 else ((254 - exp_u8) << 23)
                        recip = float(
                            torch.tensor(rb, dtype=torch.int32).view(torch.float32).item()
                        )
                    q_blk = (sl * recip).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    c0 = head * int(dv) + v0
                    out_fp8[tok, c0 : c0 + 32] = q_blk
                    sf_off = _r128c4_sf_offset_py(tok, head * (int(dv) // 32) + vh, padded_k_blocks)
                    out_sf[sf_off] = exp_u8
                else:
                    assert mixed_out is not None
                    mixed_out[tok, head * int(dv) + v0 : head * int(dv) + v1] = mixed_h

    if return_mxfp8:
        return out_fp8, out_sf
    return mixed_out


__all__ = [
    "SM103_DEP_GDP_V4_CTAS_PER_SM",
    "SM103_DEP_GDP_V4_MIN_BH",
    "SM103_DEP_GDP_V4_VSPLIT_MAX_BH",
    "can_use_dep_gdp_decode_v4",
    "dep_gdp_decode_v4_enabled",
    "dep_gdp_decode_v4_mode",
    "dep_gdp_decode_v4_pdl_enabled",
    "dep_gdp_decode_v4_ref",
    "launch_sm103_dep_gdp_decode_v4",
    "resolve_dep_gdp_v4_variant",
    "smem_bytes_for_v4_config",
    "warmup_sm103_dep_gdp_decode_v4",
]
if _HAS_CUTEDSL:
    __all__.extend(
        [
            "Sm103DepGdpDecodeV4SingleKernel",
            "Sm103DepGdpDecodeV4VsplitKernel",
            "compile_dep_gdp_v4_offline_cubin",
        ]
    )
