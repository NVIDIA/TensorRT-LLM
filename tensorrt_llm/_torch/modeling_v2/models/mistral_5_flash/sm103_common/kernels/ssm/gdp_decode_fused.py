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
"""Fused SM103 GDP decode/verify + compact zero-snapshot verify replay promotion kernels.

SM103 fused kernels replace the baseline 45-launch/layer (~1,800 launches/step across
40 GDP layers) with 2 CUDA-graph-safe fused Triton launches/layer (or 1 launch/layer when
``sm103_gdp_decode``).

SM103 (``sm103_gdp_decode``, default ON on SM103) eliminates
the redundant 4x intermediate FP32 SSM state writes during MTP verify (``width > 1``):
  - Baseline verify writes ``width`` full FP32 ``[H, DV, DK]`` states per request per layer
    to ``intermediate_ssm`` (for DEP ``H=40, DV=64, DK=128, width=4``: ``5.24 MB/req/layer``,
    or ``10.9–16.3 GB/step`` across 40 layers at ``B=32..48/rk``), and then promotes 1 of
    them (reading + writing ``1.31 MB/req/layer``) onto ``cache.temporal``.
  - Compact verify writes **ZERO** intermediate FP32 SSM states during the 40-layer verify
    forward! Instead, each verify kernel records ONLY the tiny post-conv/post-gate
    recurrence inputs ``(k_bar [M, H, DK] BF16, v_bar [M, H, DV] BF16, decay [H] FP32,
    beta [M, H] FP32)`` per token (~``185 KB/req/layer`` for ``width=4, H=40`` — a **28.3x**
    reduction in verify-forward write bytes and **>=4.0x** reduction in total HBM state
    writes across verify + promotion, while keeping ``cache.temporal[slot]`` untouched in
    place!).
  - Once ``num_accepted_tokens`` is known, ``promote_gdp_compact_verify_states`` runs a
    single CUDA-graph-safe Triton kernel across ALL 40 layers on ``_promotion_stream``
    (overlapped with the 3 pure attention+MoE MTP draft steps), advancing each live slot's
    FP32 ``cache.temporal[slot]`` in place by exactly ``k = clamp(num_accepted, 0, width)``
    steps using the EXACT same FP32 Householder recurrence math (zero approximation;
    ``num_accepted == 0``, ``slot < 0``, or ``is_dummy_request == True`` leave persistent
    state untouched). Conv windows remain exact via ``intermediate_conv_window``.

All kernels use ``int64`` slot/layer arithmetic (coalesced V2 Mamba pools exceed ``2**31``
elements), strictly guard ``slot < 0`` / dummy / ``num_accepted == 0`` rows, allocate no
host-synchronized buffers, and are 100% CUDA-graph safe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F

from ...ops.ssm.gdp_prefill_chunk import gdp_post_gate_rmsnorm
from .gdp_decode_dep_v4_vsplit import (
    can_use_dep_gdp_decode_v4,
    dep_gdp_decode_v4_enabled,
    dep_gdp_decode_v4_mode,
    launch_sm103_dep_gdp_decode_v4,
    resolve_dep_gdp_v4_variant,
    warmup_sm103_dep_gdp_decode_v4,
)
from .gdp_decode_tep_v2 import can_use_sm103_tep_gdp_v2, launch_sm103_tep_gdp_v2
from .gdp_promote_v3_tma import (
    can_use_gdp_promote_v3_tma,
    dep_gdp_promote_v3_enabled,
    launch_sm103_gdp_promote_v3_tma,
    warmup_sm103_gdp_promote_v3_tma,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

#: Minimum ``B * H`` to prefer ``BLOCK_V == DV`` (single-pass inline RMSNorm) over ``BLOCK_V = 8``.
_INLINE_NORM_MIN_BH = 32

#: Environment kill-switch for SM103 compact zero-snapshot verify (default ON).
#: Also respects alias ``sm103_gdp_decode`` if explicitly set.
#: Environment kill-switch for SM103 High-Occupancy V-Split GDP Decode (default ON).
#: Splits ``DV=64`` into ``BLOCK_V=8`` or ``16`` tiles across CTAs while fusing conv1d(W=4) +
#: Householder recurrence + compact verify recording, boosting TP4/TP8 low-B occupancy from
#: 5..10 CTAs (3.3-6.6% of 152 SMs) up to 40..80 CTAs (26-53% of 152 SMs) with 0 B spills.
#: Set ``sm103_gdp_decode`` for instant rollback to the v8f 1launch path.
#: Target SM103 SM count for V-Split tile sizing and SM103 DEP CuTe-DSL routing.
SM103_GDP_DEFAULT_SM_COUNT = 152
#: Maximum ``B * H`` for auto SM103 V-Split routing (live GB300 GB300 validation showed
#: DEP ``B=3, H=40`` [``B*H=120``] took ``44.19 us`` on V-Split vs ``29.86 us`` on ``2launch_splitv``
#: at larger ``B=4``; tightening to ``bh <= 80`` keeps TP8 ``B<=16``, TEP4 ``B<=8``, and DEP ``B<=2``
#: on V-Split while routing DEP ``B=3`` cleanly to ``2launch_splitv``!).
SM103_GDP_VSPLIT_MAX_BH = 80


def gdp_compact_verify_enabled() -> bool:
    """Return True (compact GDP verify buffers are enabled on SM103)."""
    return True


def gdp_decode_vsplit_enabled(*, default: bool = True) -> bool:
    """Return True (V-split GDP decode is enabled on SM103)."""
    return bool(default)


def choose_gdp_decode_vsplit_block_v(
    batch: int,
    heads: int,
    dv: int,
    *,
    sm_count: int = SM103_GDP_DEFAULT_SM_COUNT,
) -> int:
    """Select power-of-two ``BLOCK_V`` in ``{8, 16, 32, dv}`` to saturate ``sm_count`` SMs cleanly.

    Scaling across regimes (152-SM GB300):
      - TP8 ``B=1, H=5``  -> ``BLOCK_V=8``  -> ``40`` CTAs (vs 5 CTAs in 1launch, 8x occupancy!)
      - TP4 ``B=1, H=10`` -> ``BLOCK_V=8``  -> ``80`` CTAs (vs 10 CTAs in 1launch, 8x occupancy!)
      - TP8 ``B=4, H=5``  -> ``BLOCK_V=8``  -> ``160`` CTAs (~1 full wave on 152 SMs)
      - TP4 ``B=4, H=10`` -> ``BLOCK_V=16`` -> ``160`` CTAs (~1 full wave, 2x less K-conv work)
      - DEP ``B=4..256, H=40`` -> ``BLOCK_V=16`` (or ``8`` when ``dv <= 16``), scaling cleanly
        across ``B=1..256`` with 0 B local spills (vs 1launch's 180-reg serial DV=64 loop).
    """
    dv_i = int(dv)
    if dv_i <= 8:
        return dv_i
    bh = max(1, int(batch)) * max(1, int(heads))
    sm_i = max(1, int(sm_count))
    # Prefer BLOCK_V=8 when 4x split (BLOCK_V=16) would still leave SMs under-subscribed.
    if dv_i >= 16 and bh * (dv_i // 16) < sm_i:
        return 8
    return min(16, dv_i)


def _select_decode_use_vsplit(
    mode: str,
    *,
    batch: int,
    heads: int,
    width: int,
    kernel_w: int,
    dk: int,
    dv: int,
    use_compact_verify: bool,
    vsplit_enabled: bool | None = None,
) -> bool:
    """Select whether ``fused_gdp_decode_step`` routes to the SM103 fused V-Split kernel.

    Activates when ``sm103_gdp_decode`` is ON (default) and ``mode == "auto"``
    (or explicit ``mode == "vsplit"``) on eligible ``kernel_w == 4`` power-of-two ``(dk, dv)``
    geometries with ``dv >= 16`` where ``1launch`` would severely under-utilize GB300's 152 SMs
    (``B * H <= SM103_GDP_VSPLIT_MAX_BH == 80``, e.g. TP8 ``H=5, B=1..16``, TEP4 ``H=10, B=1..8``,
    and DEP ``H=40, B=1..2``; DEP ``B=3, H=40 -> B*H=120`` routes to ``2launch_splitv`` per live
    GB300 GB300 validation) — plus high-B compact verify when explicitly requested via ``mode == "vsplit"``.
    Setting ``sm103_gdp_decode`` or explicit
    ``mode in ("1launch", "2launch", "2launch_splitv", "off")`` bypasses cleanly!
    """
    enabled = gdp_decode_vsplit_enabled() if vsplit_enabled is None else bool(vsplit_enabled)
    eligible_geom = (
        kernel_w == 4
        and (dk & (dk - 1)) == 0
        and (dv & (dv - 1)) == 0
        and dv >= 16
        and dv <= 64
        and batch > 0
        and heads > 0
    )
    if not eligible_geom:
        return False
    if mode == "vsplit":
        return True
    if not enabled or mode != "auto":
        return False
    # In auto mode: fire strictly for low-occupancy shapes (B * H <= 80) across both width == 1
    # and MTP verify width > 1 (compact or non-compact). Keeps TP8 B<=16, TEP4 B<=8, and DEP B<=2
    # on V-Split while routing DEP B=3 (B*H=120) to 2launch_splitv (live GB300 GB300 validation
    # measured 44.19 us on V-Split at B=3 vs 29.86 us on 2launch_splitv at B=4!) and B*H >= 152
    # to SM103 CuTe-DSL / 2launch_splitv.
    bh = int(batch) * int(heads)
    if bh <= SM103_GDP_VSPLIT_MAX_BH:
        return True
    return False


@dataclass(frozen=True)
class GdpVerifyTrafficStats:
    """Analytical HBM write/read byte accounting for baseline vs compact GDP verify."""

    num_layers: int
    batch_size: int
    heads: int
    m: int
    dv: int
    dk: int
    width: int
    # Per-step bytes across all layers (verify forward + promotion).
    baseline_verify_write_bytes: int
    baseline_promote_read_bytes: int
    baseline_promote_write_bytes: int
    compact_verify_write_bytes: int
    compact_promote_read_bytes: int
    compact_promote_write_bytes: int
    # External persistent workspace bytes allocated for speculative verify.
    baseline_workspace_bytes: int
    compact_workspace_bytes: int

    @property
    def baseline_total_write_bytes(self) -> int:
        return self.baseline_verify_write_bytes + self.baseline_promote_write_bytes

    @property
    def compact_total_write_bytes(self) -> int:
        return self.compact_verify_write_bytes + self.compact_promote_write_bytes

    @property
    def verify_write_reduction_ratio(self) -> float:
        return self.baseline_verify_write_bytes / max(1, self.compact_verify_write_bytes)

    @property
    def total_write_reduction_ratio(self) -> float:
        return self.baseline_total_write_bytes / max(1, self.compact_total_write_bytes)

    @property
    def workspace_reduction_ratio(self) -> float:
        return self.baseline_workspace_bytes / max(1, self.compact_workspace_bytes)


def compute_gdp_verify_traffic_bytes(
    *,
    num_layers: int = 40,
    batch_size: int = 32,
    heads: int = 40,
    m: int = 3,
    dv: int = 64,
    dk: int = 128,
    width: int = 4,
    max_batch_size: int | None = None,
) -> GdpVerifyTrafficStats:
    """Compute exact HBM byte traffic for FP32 SSM verify writes + promotion (excl. conv).

    Baseline path (``sm103_gdp_decode``):
      - Verify forward writes ``width`` FP32 ``[H, DV, DK]`` states per request per layer.
      - Promotion reads 1 accepted FP32 state and writes 1 FP32 state to ``cache.temporal``.

    Compact path (``sm103_gdp_decode``):
      - Verify forward writes 0 FP32 SSM states; writes only compact replay inputs per token:
        ``k [M, H, DK]`` BF16 + ``v [M, H, DV]`` BF16 + ``decay [H]`` FP32 + ``beta [M, H]`` FP32.
      - Promotion reads ``cache.temporal`` once + compact inputs, advances ``k`` steps in
        registers, and writes ``cache.temporal`` once.
    """
    mbs = batch_size if max_batch_size is None else max_batch_size
    ssm_state_bytes = heads * dv * dk * 4  # FP32
    compact_tok_bytes = (
        m * heads * dk * 2  # k BF16 (post-conv)
        + m * heads * dv * 2  # v BF16 (post-conv)
        + heads * 4  # exp(log_decay) FP32
        + m * heads * 4  # sigmoid(beta) FP32
    )
    scale = num_layers * batch_size
    ws_scale = num_layers * mbs

    return GdpVerifyTrafficStats(
        num_layers=num_layers,
        batch_size=batch_size,
        heads=heads,
        m=m,
        dv=dv,
        dk=dk,
        width=width,
        baseline_verify_write_bytes=scale * width * ssm_state_bytes,
        baseline_promote_read_bytes=scale * ssm_state_bytes,
        baseline_promote_write_bytes=scale * ssm_state_bytes,
        compact_verify_write_bytes=scale * width * compact_tok_bytes,
        compact_promote_read_bytes=scale * (ssm_state_bytes + width * compact_tok_bytes),
        compact_promote_write_bytes=scale * ssm_state_bytes,
        baseline_workspace_bytes=ws_scale * width * ssm_state_bytes,
        compact_workspace_bytes=ws_scale * width * compact_tok_bytes,
    )


def _decode_mode() -> str:
    """Resolve decode kernel mode via ``sm103_gdp_decode``.

    Supported values:
      - ``"auto"`` (default): calibrated on live GB300 (``sm_103``) microbenchmarks —
        uses ``2launch_splitv`` (``BLOCK_V=8``, 40-48 regs, 0 spills, 1.17x-1.58x faster than
        inline ``2launch``) whenever ``width > 1`` (MTP verify), and ``2launch`` (single-pass
        inline RMSNorm ``BLOCK_V == DV`` when ``dv <= 64``) for ``width == 1``.
      - ``"2launch"``: always 2-launch (inline RMSNorm ``BLOCK_V == DV``).
      - ``"2launch_splitv"``: always ``verify_conv`` + ``BLOCK_V=8`` decode + ``gdp_post_gate_rmsnorm``.
      - ``"1launch"``: ultra-fused 1-launch ``conv + decode + gate + rmsnorm`` (``K=128, V=64, M=3, W=4``).
      - ``"off"``: disable fused SM103 GDP decode kernels (fall back to Phase A baseline path).
    """
    return "1".strip().lower()


def _select_decode_use_1launch(
    mode: str,
    *,
    batch: int,
    heads: int,
    width: int,
    kernel_w: int,
    dk: int,
    dv: int,
    use_compact_verify: bool,
) -> bool:
    """Select whether ``fused_gdp_decode_step`` routes to the ultra-fused 1-launch kernel.

    Live GB300 (``sm_103``) calibration (Run ``0ffdc397``):
      - Low-B TEP/TP compact verify (``H <= 10, B <= 4, width > 1``): ``1launch`` cuts 40-layer
        verify time **3.0x** (`4.15 -> 1.38 ms` at `H=10, B=1`; `4.25 -> 1.44 ms` at `H=10, B=4`)
        with `max_mixed_abs = 0.0` and `max_ssm_fp32_abs = 3e-8`!
      - High-B / DEP shapes (`H=40, B=16/32`): ``2launch_splitv`` (`4.33/4.77 ms`) beats
        ``1launch`` (`6.12/11.42 ms`), so ``auto`` keeps ``2launch_splitv`` there.
    """
    eligible_geom = kernel_w == 4 and (dk & (dk - 1)) == 0 and (dv & (dv - 1)) == 0 and dv <= 64
    if not eligible_geom:
        return False
    if mode == "1launch":
        return True
    if mode == "auto" and use_compact_verify and width > 1 and heads <= 10 and batch <= 4:
        return True
    return False


def _select_decode_fuse_post_norm(mode: str, *, width: int, dv: int) -> bool:
    """Select whether ``_fused_gdp_decode_gate_norm_kernel`` uses inline RMSNorm (``2launch``)
    versus V-split ``BLOCK_V=8`` + ``gdp_post_gate_rmsnorm`` (``2launch_splitv``).

    Live GB300 (``sm_103``) calibration (Run ``33d6b5be``):
      - ``width > 1`` (MTP verify, e.g. ``W=4``): ``2launch_splitv`` (40-48 regs, 0 spills)
        outperforms ``2launch`` (180 regs) across every tested ``(H, B)`` shape (1.17x-1.58x).
      - ``width == 1``: ``2launch`` wins when ``dv <= 64``.
    """
    if mode == "2launch":
        return dv <= 64
    if mode == "2launch_splitv":
        return False
    return width == 1 and dv <= 64


def can_use_fused_gdp_decode(
    projection: torch.Tensor,
    *,
    dk: int,
    dv: int,
    kernel_w: int,
) -> bool:
    """Whether this GDP decode/verify call qualifies for fused SM103 Triton kernels."""
    return (
        _HAS_TRITON
        and _decode_mode() != "off"
        and projection.is_cuda
        and projection.dtype == torch.bfloat16
        and dk > 0
        and (dk & (dk - 1)) == 0
        and dv > 0
        and (dv & (dv - 1)) == 0
        and kernel_w in (2, 3, 4)
    )


def _has_compact_verify_buffers(cache: Any) -> bool:
    """Return True when ``cache`` carries SM103 compact verify replay buffers."""
    return (
        getattr(cache, "compact_verify_k", None) is not None
        and getattr(cache, "compact_verify_v", None) is not None
        and getattr(cache, "compact_verify_decay", None) is not None
        and getattr(cache, "compact_verify_beta", None) is not None
    )


if _HAS_TRITON:

    @triton.jit(do_not_specialize_on_alignment=["slots_ptr", "inter_rows_ptr"])
    def _fused_gdp_verify_conv_kernel(
        raw_ptr,
        weight_ptr,
        conv_pool_ptr,
        inter_conv_ptr,
        slots_ptr,
        inter_rows_ptr,
        out_ptr,
        stride_rt,
        stride_wc,
        stride_cs,
        stride_cc,
        stride_cw,
        stride_ir,
        stride_it,
        stride_ic,
        stride_iw,
        stride_ot,
        C: tl.constexpr,
        TOKENS: tl.constexpr,
        KERNEL_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused multi-step depthwise causal conv1d + SiLU for decode (TOKENS=1) or verify (TOKENS>1)."""
        seq = tl.program_id(0).to(tl.int64)
        c_tile = tl.program_id(1)
        ch = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        ch_i64 = ch.to(tl.int64)
        mask = ch < C

        slot = tl.load(slots_ptr + seq).to(tl.int64)
        live = (slot >= 0) & mask

        # Load conv weights [C, KERNEL_W] in FP32.
        w_base = weight_ptr + ch_i64 * tl.cast(stride_wc, tl.int64)
        w0 = tl.load(w_base + 0, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + 1, mask=mask, other=0.0).to(tl.float32)
        if KERNEL_W >= 3:
            w2 = tl.load(w_base + 2, mask=mask, other=0.0).to(tl.float32)
        if KERNEL_W >= 4:
            w3 = tl.load(w_base + 3, mask=mask, other=0.0).to(tl.float32)

        # Load initial history window [KERNEL_W - 1] from conv_pool[slot, ch, :].
        c_base = (
            conv_pool_ptr
            + slot * tl.cast(stride_cs, tl.int64)
            + ch_i64 * tl.cast(stride_cc, tl.int64)
        )
        cw_i64 = tl.cast(stride_cw, tl.int64)
        h0 = tl.load(c_base + 0 * cw_i64, mask=live, other=0.0)
        if KERNEL_W >= 3:
            h1 = tl.load(c_base + 1 * cw_i64, mask=live, other=0.0)
        if KERNEL_W >= 4:
            h2 = tl.load(c_base + 2 * cw_i64, mask=live, other=0.0)

        if TOKENS > 1:
            inter_row = tl.load(inter_rows_ptr + seq).to(tl.int64)
            live_inter = live & (inter_row >= 0)
            ic_base = (
                inter_conv_ptr
                + inter_row * tl.cast(stride_ir, tl.int64)
                + ch_i64 * tl.cast(stride_ic, tl.int64)
            )
            iw_i64 = tl.cast(stride_iw, tl.int64)

        rt_i64 = tl.cast(stride_rt, tl.int64)
        ot_i64 = tl.cast(stride_ot, tl.int64)

        for t in tl.static_range(TOKENS):
            tok = seq * TOKENS + t
            x_bf16 = tl.load(raw_ptr + tok * rt_i64 + ch_i64, mask=mask, other=0.0)
            x_f32 = x_bf16.to(tl.float32)

            if KERNEL_W == 4:
                acc = (
                    h0.to(tl.float32) * w0
                    + h1.to(tl.float32) * w1
                    + h2.to(tl.float32) * w2
                    + x_f32 * w3
                )
                h0, h1, h2 = h1, h2, x_bf16
            elif KERNEL_W == 3:
                acc = h0.to(tl.float32) * w0 + h1.to(tl.float32) * w1 + x_f32 * w2
                h0, h1 = h1, x_bf16
            else:
                acc = h0.to(tl.float32) * w0 + x_f32 * w1
                h0 = x_bf16

            # Match causal_conv_update: inactive slots leave output untouched (or pass raw x).
            silu_out = (acc * tl.sigmoid(acc)).to(tl.bfloat16)
            out_val = tl.where(slot >= 0, silu_out, x_bf16)
            tl.store(out_ptr + tok * ot_i64 + ch_i64, out_val, mask=mask)

            if TOKENS > 1:
                dst = ic_base + t * tl.cast(stride_it, tl.int64)
                tl.store(dst + 0 * iw_i64, h0, mask=live_inter)
                if KERNEL_W >= 3:
                    tl.store(dst + 1 * iw_i64, h1, mask=live_inter)
                if KERNEL_W >= 4:
                    tl.store(dst + 2 * iw_i64, h2, mask=live_inter)
            else:
                tl.store(c_base + 0 * cw_i64, h0, mask=live)
                if KERNEL_W >= 3:
                    tl.store(c_base + 1 * cw_i64, h1, mask=live)
                if KERNEL_W >= 4:
                    tl.store(c_base + 2 * cw_i64, h2, mask=live)

    @triton.jit(
        do_not_specialize_on_alignment=[
            "slots_ptr",
            "inter_rows_ptr",
            "ck_ptr",
            "cv_ptr",
            "cd_ptr",
            "cb_ptr",
        ]
    )
    def _fused_gdp_decode_gate_norm_kernel(
        conv_ptr,
        gate_ptr,
        beta_ptr,
        time_ptr,
        neg_exp_a_log_ptr,
        dt_bias_ptr,
        gdp_norm_ptr,
        pool_ptr,
        slots_ptr,
        out_ptr,
        inter_ptr,
        inter_rows_ptr,
        ck_ptr,
        cv_ptr,
        cd_ptr,
        cb_ptr,
        stride_ct,
        stride_gt,
        stride_bt,
        stride_tt,
        stride_ot,
        stride_ps,
        stride_ph,
        stride_ir,
        stride_it,
        stride_ck_r,
        stride_ck_t,
        stride_cv_r,
        stride_cv_t,
        stride_cd_r,
        stride_cd_t,
        stride_cb_r,
        stride_cb_t,
        g_clamp_value,
        gdp_eps,
        TOKENS: tl.constexpr,
        M: tl.constexpr,
        H: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_V: tl.constexpr,
        FUSE_POST_NORM: tl.constexpr,
        COMPACT_VERIFY: tl.constexpr,
    ):
        """Fused decay/beta + M-step Householder GDP decode/verify (+ inline SiLU/RMSNorm).

        Reads non-contiguous ``gate``, ``beta``, ``time`` directly from ``projection`` and
        reads ``[V | K | Q]`` directly from ``convolved`` with zero ``.contiguous()`` copies.
        When ``TOKENS > 1`` and ``COMPACT_VERIFY=True``, writes ZERO intermediate FP32 SSM
        states and instead records compact per-token recurrence inputs ``(k, v, decay, beta)``
        so ``promote_gdp_compact_verify_states`` can replay ``1..TOKENS`` exact FP32 steps.
        """
        seq = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        tile = tl.program_id(2)

        slot = tl.load(slots_ptr + seq).to(tl.int64)
        k_col = tl.arange(0, DK)
        v_row = tile * BLOCK_V + tl.arange(0, BLOCK_V)
        live = (slot >= 0) & (v_row < DV)

        state_addr = (
            pool_ptr
            + slot * tl.cast(stride_ps, tl.int64)
            + head * tl.cast(stride_ph, tl.int64)
            + v_row[:, None].to(tl.int64) * DK
            + k_col[None, :].to(tl.int64)
        )
        state = tl.load(state_addr, mask=live[:, None], other=0.0).to(tl.float32)

        if TOKENS > 1:
            inter_row = tl.load(inter_rows_ptr + seq).to(tl.int64)
            live_inter_seq = (slot >= 0) & (inter_row >= 0)
            live_inter = live & (inter_row >= 0)
            live_inter_k = tl.full([DK], 1, dtype=tl.int1) & live_inter_seq
            if not COMPACT_VERIFY:
                scratch = (
                    inter_ptr
                    + inter_row * tl.cast(stride_ir, tl.int64)
                    + head * (DV * DK)
                    + v_row[:, None].to(tl.int64) * DK
                    + k_col[None, :].to(tl.int64)
                )

        neg_exp_a = tl.load(neg_exp_a_log_ptr + head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + head).to(tl.float32)
        if FUSE_POST_NORM:
            norm_w = tl.load(gdp_norm_ptr + head * DV + v_row, mask=v_row < DV, other=0.0).to(
                tl.float32
            )

        v_section = 0
        k_section = M * H * DV
        q_section = M * H * (DV + DK)
        q_scale = DK**-0.5

        ct_i64 = tl.cast(stride_ct, tl.int64)
        gt_i64 = tl.cast(stride_gt, tl.int64)
        bt_i64 = tl.cast(stride_bt, tl.int64)
        tt_i64 = tl.cast(stride_tt, tl.int64)
        ot_i64 = tl.cast(stride_ot, tl.int64)

        for t in tl.static_range(TOKENS):
            tok = seq * TOKENS + t
            conv_row = conv_ptr + tok * ct_i64

            # Fused log_decay + exp in registers.
            time_val = tl.load(time_ptr + tok * tt_i64 + head).to(tl.float32)
            sp_in = time_val + dt_bias
            sp = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
            log_g = tl.maximum(neg_exp_a * sp, -g_clamp_value)
            decay_val = tl.exp(log_g)
            state *= decay_val

            if TOKENS > 1 and COMPACT_VERIFY:
                if tile == 0:
                    cd_addr = (
                        cd_ptr
                        + inter_row * tl.cast(stride_cd_r, tl.int64)
                        + t * tl.cast(stride_cd_t, tl.int64)
                        + head
                    )
                    tl.store(cd_addr, decay_val, mask=live_inter_seq)

            # M Householder updates.
            beta_row = beta_ptr + tok * bt_i64
            for j in tl.static_range(M):
                k_src = conv_row + k_section + (j * H + head) * DK
                key_raw = tl.load(k_src + k_col)
                key = key_raw.to(tl.float32)
                key *= tl.rsqrt(tl.sum(key * key, axis=0) + 1e-6)

                v_src = conv_row + v_section + (j * H + head) * DV
                val_raw = tl.load(v_src + v_row, mask=v_row < DV, other=0.0)
                val = val_raw.to(tl.float32)

                beta_j = tl.sigmoid(tl.load(beta_row + j * H + head).to(tl.float32))

                if TOKENS > 1 and COMPACT_VERIFY:
                    # Only tile 0 writes K[DK] and scalar beta_j; each V-tile writes its own V[BLOCK_V].
                    if tile == 0:
                        ck_addr = (
                            ck_ptr
                            + inter_row * tl.cast(stride_ck_r, tl.int64)
                            + t * tl.cast(stride_ck_t, tl.int64)
                            + (j * H + head) * DK
                            + k_col.to(tl.int64)
                        )
                        tl.store(ck_addr, key_raw, mask=live_inter_k)
                        cb_addr = (
                            cb_ptr
                            + inter_row * tl.cast(stride_cb_r, tl.int64)
                            + t * tl.cast(stride_cb_t, tl.int64)
                            + j * H
                            + head
                        )
                        tl.store(cb_addr, beta_j, mask=live_inter_seq)
                    cv_addr = (
                        cv_ptr
                        + inter_row * tl.cast(stride_cv_r, tl.int64)
                        + t * tl.cast(stride_cv_t, tl.int64)
                        + (j * H + head) * DV
                        + v_row.to(tl.int64)
                    )
                    tl.store(cv_addr, val_raw, mask=live_inter)

                delta = (val - tl.sum(state * key[None, :], axis=1)) * beta_j
                state += delta[:, None] * key[None, :]

            # State writeback.
            if TOKENS > 1:
                if not COMPACT_VERIFY:
                    tl.store(
                        scratch + t * tl.cast(stride_it, tl.int64), state, mask=live_inter[:, None]
                    )
            else:
                tl.store(state_addr, state, mask=live[:, None])

            # Query readout.
            q_src = conv_row + q_section + head * DK
            query = tl.load(q_src + k_col).to(tl.float32)
            query *= tl.rsqrt(tl.sum(query * query, axis=0) + 1e-6) * q_scale
            out_v = tl.sum(state * query[None, :], axis=1)

            if FUSE_POST_NORM:
                # Round out_v to BF16 before gating to match baseline out.float() * silu(gate).
                out_f32 = out_v.to(tl.bfloat16).to(tl.float32)
                g_val = tl.load(
                    gate_ptr + tok * gt_i64 + head * DV + v_row, mask=v_row < DV, other=0.0
                ).to(tl.float32)
                gated = out_f32 * (g_val * tl.sigmoid(g_val))
                gated = tl.where(v_row < DV, gated, 0.0)
                inv_rms = tl.rsqrt(tl.sum(gated * gated, axis=0) * (1.0 / DV) + gdp_eps)
                mixed = (gated * inv_rms * norm_w).to(tl.bfloat16)
                tl.store(out_ptr + tok * ot_i64 + head * DV + v_row, mixed, mask=v_row < DV)
            else:
                tl.store(
                    out_ptr + (tok * H + head) * DV + v_row,
                    out_v.to(tl.bfloat16),
                    mask=v_row < DV,
                )

    @triton.jit(
        do_not_specialize_on_alignment=[
            "slots_ptr",
            "inter_rows_ptr",
            "ck_ptr",
            "cv_ptr",
            "cd_ptr",
            "cb_ptr",
        ]
    )
    def _fused_gdp_conv_decode_gate_norm_1launch_kernel(
        proj_ptr,
        conv_w_ptr,
        neg_exp_a_log_ptr,
        dt_bias_ptr,
        gdp_norm_ptr,
        conv_pool_ptr,
        inter_conv_ptr,
        ssm_pool_ptr,
        inter_ssm_ptr,
        slots_ptr,
        inter_rows_ptr,
        mixed_out_ptr,
        ck_ptr,
        cv_ptr,
        cd_ptr,
        cb_ptr,
        stride_pt,
        stride_wc,
        stride_cs,
        stride_cc,
        stride_cw,
        stride_icr,
        stride_ict,
        stride_icc,
        stride_icw,
        stride_ss,
        stride_sh,
        stride_isr,
        stride_ist,
        stride_mt,
        stride_ck_r,
        stride_ck_t,
        stride_cv_r,
        stride_cv_t,
        stride_cd_r,
        stride_cd_t,
        stride_cb_r,
        stride_cb_t,
        g_clamp_value,
        gdp_eps,
        TOKENS: tl.constexpr,
        M: tl.constexpr,
        H: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        COMPACT_VERIFY: tl.constexpr,
    ):
        """Ultra-fused 1-launch conv1d(W=4) + decay/beta + GDP recurrence + SiLU + RMSNorm.

        One CTA owns ``(seq, head)`` with all ``DV = 64`` rows and ``DK = 128`` cols. Streams
        per-channel conv history cleanly from global/L1 to keep register pressure bounded.
        When ``TOKENS > 1`` and ``COMPACT_VERIFY=True``, writes compact recurrence inputs
        ``(k, v, decay, beta)`` instead of full FP32 intermediate SSM snapshots.
        """
        seq = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)

        slot = tl.load(slots_ptr + seq).to(tl.int64)
        live_seq = slot >= 0

        k_col = tl.arange(0, DK)
        v_row = tl.arange(0, DV)
        k_i64 = k_col.to(tl.int64)
        v_i64 = v_row.to(tl.int64)
        live_2d = tl.full([DV, DK], 1, dtype=tl.int1) & live_seq
        live_k = tl.full([DK], 1, dtype=tl.int1) & live_seq
        live_v = tl.full([DV], 1, dtype=tl.int1) & live_seq

        # Load FP32 temporal state [DV, DK].
        ssm_addr = (
            ssm_pool_ptr
            + slot * tl.cast(stride_ss, tl.int64)
            + head * tl.cast(stride_sh, tl.int64)
            + v_i64[:, None] * DK
            + k_i64[None, :]
        )
        state = tl.load(ssm_addr, mask=live_2d, other=0.0).to(tl.float32)

        if TOKENS > 1:
            inter_row = tl.load(inter_rows_ptr + seq).to(tl.int64)
            live_inter_seq = live_seq & (inter_row >= 0)
            live_inter_2d = tl.full([DV, DK], 1, dtype=tl.int1) & live_inter_seq
            live_inter_k = tl.full([DK], 1, dtype=tl.int1) & live_inter_seq
            live_inter_v = tl.full([DV], 1, dtype=tl.int1) & live_inter_seq
            if not COMPACT_VERIFY:
                ssm_scratch = (
                    inter_ssm_ptr
                    + inter_row * tl.cast(stride_isr, tl.int64)
                    + head * (DV * DK)
                    + v_i64[:, None] * DK
                    + k_i64[None, :]
                )
            ic_base = inter_conv_ptr + inter_row * tl.cast(stride_icr, tl.int64)

        conv_slot_base = conv_pool_ptr + slot * tl.cast(stride_cs, tl.int64)

        neg_exp_a = tl.load(neg_exp_a_log_ptr + head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + head).to(tl.float32)
        norm_w = tl.load(gdp_norm_ptr + head * DV + v_i64).to(tl.float32)

        # Projection layout: [gate (H*DV) | raw_conv (M*H*DV + M*H*DK + H*DK) | beta (M*H) | time (H)]
        gate_off = 0
        raw_off = H * DV
        conv_width = M * H * DV + M * H * DK + H * DK
        beta_off = raw_off + conv_width
        time_off = beta_off + M * H

        v_sec = 0
        k_sec = M * H * DV
        q_sec = M * H * (DV + DK)
        q_scale = DK**-0.5

        pt_i64 = tl.cast(stride_pt, tl.int64)
        wc_i64 = tl.cast(stride_wc, tl.int64)
        mt_i64 = tl.cast(stride_mt, tl.int64)

        for t in tl.static_range(TOKENS):
            tok = seq * TOKENS + t
            proj_row = proj_ptr + tok * pt_i64

            # Decay state once per token.
            time_val = tl.load(proj_row + time_off + head).to(tl.float32)
            sp_in = time_val + dt_bias
            sp = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
            log_g = tl.maximum(neg_exp_a * sp, -g_clamp_value)
            decay_val = tl.exp(log_g)
            state *= decay_val

            if TOKENS > 1 and COMPACT_VERIFY:
                cd_addr = (
                    cd_ptr
                    + inter_row * tl.cast(stride_cd_r, tl.int64)
                    + t * tl.cast(stride_cd_t, tl.int64)
                    + head
                )
                tl.store(cd_addr, decay_val, mask=live_inter_seq)

            # Conv history read source: committed conv_pool on t==0, previous intermediate on t>0.
            if TOKENS > 1 and t > 0:
                hist_base = ic_base + (t - 1) * tl.cast(stride_ict, tl.int64)
                hist_cc = tl.cast(stride_icc, tl.int64)
                hist_cw = tl.cast(stride_icw, tl.int64)
                rd_mask_k = live_inter_k
                rd_mask_v = live_inter_v
            else:
                hist_base = conv_slot_base
                hist_cc = tl.cast(stride_cc, tl.int64)
                hist_cw = tl.cast(stride_cw, tl.int64)
                rd_mask_k = live_k
                rd_mask_v = live_v

            if TOKENS > 1:
                dst_base = ic_base + t * tl.cast(stride_ict, tl.int64)
                dst_cc = tl.cast(stride_icc, tl.int64)
                dst_cw = tl.cast(stride_icw, tl.int64)
                wr_mask_k = live_inter_k
                wr_mask_v = live_inter_v
            else:
                dst_base = conv_slot_base
                dst_cc = tl.cast(stride_cc, tl.int64)
                dst_cw = tl.cast(stride_cw, tl.int64)
                wr_mask_k = live_k
                wr_mask_v = live_v

            # M Householder substeps with inline depthwise W=4 conv1d + SiLU.
            for j in tl.static_range(M):
                # K conv [DK]
                k_ch = k_sec + (j * H + head) * DK + k_i64
                kx_bf16 = tl.load(proj_row + raw_off + k_ch)
                kh0 = tl.load(hist_base + k_ch * hist_cc + 0 * hist_cw, mask=rd_mask_k, other=0.0)
                kh1 = tl.load(hist_base + k_ch * hist_cc + 1 * hist_cw, mask=rd_mask_k, other=0.0)
                kh2 = tl.load(hist_base + k_ch * hist_cc + 2 * hist_cw, mask=rd_mask_k, other=0.0)
                kw_ptr = conv_w_ptr + k_ch * wc_i64
                k_acc = (
                    kh0.to(tl.float32) * tl.load(kw_ptr + 0).to(tl.float32)
                    + kh1.to(tl.float32) * tl.load(kw_ptr + 1).to(tl.float32)
                    + kh2.to(tl.float32) * tl.load(kw_ptr + 2).to(tl.float32)
                    + kx_bf16.to(tl.float32) * tl.load(kw_ptr + 3).to(tl.float32)
                )
                # CTA runs with num_warps=8 (256 threads), replicating 1D K[DK=128] / V[DV=64]
                # across warps; sync before overwriting hist_base == dst_base (TOKENS == 1).
                tl.debug_barrier()
                tl.store(dst_base + k_ch * dst_cc + 0 * dst_cw, kh1, mask=wr_mask_k)
                tl.store(dst_base + k_ch * dst_cc + 1 * dst_cw, kh2, mask=wr_mask_k)
                tl.store(dst_base + k_ch * dst_cc + 2 * dst_cw, kx_bf16, mask=wr_mask_k)
                k_silu = (k_acc * tl.sigmoid(k_acc)).to(tl.bfloat16)
                key_bf16 = tl.where(live_k, k_silu, kx_bf16)
                key = key_bf16.to(tl.float32)
                key *= tl.rsqrt(tl.sum(key * key, axis=0) + 1e-6)

                # V conv [DV]
                v_ch = v_sec + (j * H + head) * DV + v_i64
                vx_bf16 = tl.load(proj_row + raw_off + v_ch)
                vh0 = tl.load(hist_base + v_ch * hist_cc + 0 * hist_cw, mask=rd_mask_v, other=0.0)
                vh1 = tl.load(hist_base + v_ch * hist_cc + 1 * hist_cw, mask=rd_mask_v, other=0.0)
                vh2 = tl.load(hist_base + v_ch * hist_cc + 2 * hist_cw, mask=rd_mask_v, other=0.0)
                vw_ptr = conv_w_ptr + v_ch * wc_i64
                v_acc = (
                    vh0.to(tl.float32) * tl.load(vw_ptr + 0).to(tl.float32)
                    + vh1.to(tl.float32) * tl.load(vw_ptr + 1).to(tl.float32)
                    + vh2.to(tl.float32) * tl.load(vw_ptr + 2).to(tl.float32)
                    + vx_bf16.to(tl.float32) * tl.load(vw_ptr + 3).to(tl.float32)
                )
                tl.debug_barrier()
                tl.store(dst_base + v_ch * dst_cc + 0 * dst_cw, vh1, mask=wr_mask_v)
                tl.store(dst_base + v_ch * dst_cc + 1 * dst_cw, vh2, mask=wr_mask_v)
                tl.store(dst_base + v_ch * dst_cc + 2 * dst_cw, vx_bf16, mask=wr_mask_v)
                v_silu = (v_acc * tl.sigmoid(v_acc)).to(tl.bfloat16)
                val_bf16 = tl.where(live_v, v_silu, vx_bf16)
                val = val_bf16.to(tl.float32)

                beta_j = tl.sigmoid(tl.load(proj_row + beta_off + j * H + head).to(tl.float32))

                if TOKENS > 1 and COMPACT_VERIFY:
                    ck_addr = (
                        ck_ptr
                        + inter_row * tl.cast(stride_ck_r, tl.int64)
                        + t * tl.cast(stride_ck_t, tl.int64)
                        + (j * H + head) * DK
                        + k_i64
                    )
                    tl.store(ck_addr, key_bf16, mask=live_inter_k)
                    cv_addr = (
                        cv_ptr
                        + inter_row * tl.cast(stride_cv_r, tl.int64)
                        + t * tl.cast(stride_cv_t, tl.int64)
                        + (j * H + head) * DV
                        + v_i64
                    )
                    tl.store(cv_addr, val_bf16, mask=live_inter_v)
                    cb_addr = (
                        cb_ptr
                        + inter_row * tl.cast(stride_cb_r, tl.int64)
                        + t * tl.cast(stride_cb_t, tl.int64)
                        + j * H
                        + head
                    )
                    tl.store(cb_addr, beta_j, mask=live_inter_seq)

                delta = (val - tl.sum(state * key[None, :], axis=1)) * beta_j
                state += delta[:, None] * key[None, :]

            # SSM state writeback.
            if TOKENS > 1:
                if not COMPACT_VERIFY:
                    tl.store(
                        ssm_scratch + t * tl.cast(stride_ist, tl.int64), state, mask=live_inter_2d
                    )
            else:
                tl.store(ssm_addr, state, mask=live_2d)

            # Q conv [DK] + query readout.
            q_ch = q_sec + head * DK + k_i64
            qx_bf16 = tl.load(proj_row + raw_off + q_ch)
            qh0 = tl.load(hist_base + q_ch * hist_cc + 0 * hist_cw, mask=rd_mask_k, other=0.0)
            qh1 = tl.load(hist_base + q_ch * hist_cc + 1 * hist_cw, mask=rd_mask_k, other=0.0)
            qh2 = tl.load(hist_base + q_ch * hist_cc + 2 * hist_cw, mask=rd_mask_k, other=0.0)
            qw_ptr = conv_w_ptr + q_ch * wc_i64
            q_acc = (
                qh0.to(tl.float32) * tl.load(qw_ptr + 0).to(tl.float32)
                + qh1.to(tl.float32) * tl.load(qw_ptr + 1).to(tl.float32)
                + qh2.to(tl.float32) * tl.load(qw_ptr + 2).to(tl.float32)
                + qx_bf16.to(tl.float32) * tl.load(qw_ptr + 3).to(tl.float32)
            )
            tl.debug_barrier()
            tl.store(dst_base + q_ch * dst_cc + 0 * dst_cw, qh1, mask=wr_mask_k)
            tl.store(dst_base + q_ch * dst_cc + 1 * dst_cw, qh2, mask=wr_mask_k)
            tl.store(dst_base + q_ch * dst_cc + 2 * dst_cw, qx_bf16, mask=wr_mask_k)
            q_silu = (q_acc * tl.sigmoid(q_acc)).to(tl.bfloat16)
            query = tl.where(live_k, q_silu, qx_bf16).to(tl.float32)
            query *= tl.rsqrt(tl.sum(query * query, axis=0) + 1e-6) * q_scale

            out_f32 = tl.sum(state * query[None, :], axis=1).to(tl.bfloat16).to(tl.float32)
            g_val = tl.load(proj_row + gate_off + head * DV + v_i64).to(tl.float32)
            gated = out_f32 * (g_val * tl.sigmoid(g_val))
            inv_rms = tl.rsqrt(tl.sum(gated * gated, axis=0) * (1.0 / DV) + gdp_eps)
            mixed = (gated * inv_rms * norm_w).to(tl.bfloat16)
            tl.store(mixed_out_ptr + tok * mt_i64 + head * DV + v_i64, mixed)
            if TOKENS > 1 and t + 1 < TOKENS:
                # Ensure all warps finish writing inter_conv[t] before any warp reads it at t + 1.
                tl.debug_barrier()

    @triton.jit(
        do_not_specialize_on_alignment=[
            "slots_ptr",
            "inter_rows_ptr",
            "ck_ptr",
            "cv_ptr",
            "cd_ptr",
            "cb_ptr",
        ]
    )
    def _fused_gdp_conv_decode_vsplit_kernel(
        proj_ptr,
        conv_w_ptr,
        neg_exp_a_log_ptr,
        dt_bias_ptr,
        conv_pool_ptr,
        inter_conv_ptr,
        ssm_pool_ptr,
        inter_ssm_ptr,
        slots_ptr,
        inter_rows_ptr,
        raw_out_ptr,
        ck_ptr,
        cv_ptr,
        cd_ptr,
        cb_ptr,
        stride_pt,
        stride_wc,
        stride_cs,
        stride_cc,
        stride_cw,
        stride_icr,
        stride_ict,
        stride_icc,
        stride_icw,
        stride_ss,
        stride_sh,
        stride_isr,
        stride_ist,
        stride_rot,
        stride_roh,
        stride_ck_r,
        stride_ck_t,
        stride_cv_r,
        stride_cv_t,
        stride_cd_r,
        stride_cd_t,
        stride_cb_r,
        stride_cb_t,
        g_clamp_value,
        TOKENS: tl.constexpr,
        M: tl.constexpr,
        H: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_V: tl.constexpr,
        COMPACT_VERIFY: tl.constexpr,
    ):
        """SM103 High-Occupancy Fused V-Split conv1d(W=4) + GDP Verify kernel (``TOKENS > 1``).

        Grid: ``(B, H, cdiv(DV, BLOCK_V))`` -> ``40..80`` CTAs at ``B=1`` on TP8/TP4 (8x the
        occupancy of ``1launch``'s ``5..10`` CTAs!) and ``160..4096+`` CTAs scaling smoothly
        across ``B=1..256`` on TEP/DEP with 4 warps and 0 B local spills on ``sm_103a``.

        Race-free multi-CTA conv history protocol:
          - Invoked strictly for ``TOKENS > 1`` (MTP verify, e.g. ``W=4``) where ``conv_pool``
            is 100% READ-ONLY across all CTAs!
          - Each CTA owns a disjoint ``v_row = tile * BLOCK_V + [0..BLOCK_V)`` slice of the
            ``[DV, DK]`` FP32 SSM state and V conv channels, constructs exact 3-tap conv
            windows strictly from read-only ``conv_pool`` + read-only ``proj_ptr`` (and
            register-shifted Q history), and writes strictly disjoint output slices
            (``tile == 0`` writes K/Q ``inter_conv`` + ``ck/cd/cb``; each ``tile`` writes its
            own V ``inter_conv`` + ``cv`` + ``raw_out[:, head, v_row]`` + optional ``inter_ssm``).
          - ZERO cross-CTA data races and ZERO inter-warp ``tl.debug_barrier()`` overhead!
          - For ``TOKENS == 1``, ``fused_gdp_decode_step`` routes to race-free
            ``_fused_gdp_verify_conv_kernel`` + V-Split ``_fused_gdp_decode_gate_norm_kernel``
            (``BLOCK_V=8/16``, ``FUSE_POST_NORM=False``) + ``gdp_post_gate_rmsnorm``, achieving
            the exact same ``40..80`` CTA occupancy at ``B=1`` with zero WAR hazards on
            ``conv_pool``.
        """
        zero_i64 = tl.zeros((), dtype=tl.int64)
        seq = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        tile = tl.program_id(2)

        slot = tl.load(slots_ptr + seq).to(tl.int64)
        live_seq = slot >= 0

        k_col = tl.arange(0, DK)
        v_row = tile * BLOCK_V + tl.arange(0, BLOCK_V)
        k_i64 = k_col.to(tl.int64)
        v_i64 = v_row.to(tl.int64)
        v_valid = v_row < DV
        live_v = live_seq & v_valid
        live_2d = live_v[:, None] & (k_col[None, :] < DK)
        live_k = tl.full([DK], 1, dtype=tl.int1) & live_seq

        stride_ss_i64 = zero_i64 + stride_ss
        stride_sh_i64 = zero_i64 + stride_sh
        ssm_addr = (
            ssm_pool_ptr
            + slot * stride_ss_i64
            + head * stride_sh_i64
            + v_i64[:, None] * DK
            + k_i64[None, :]
        )
        state = tl.load(ssm_addr, mask=live_2d, other=0.0).to(tl.float32)

        inter_row = tl.load(inter_rows_ptr + seq).to(tl.int64)
        live_inter_seq = live_seq & (inter_row >= 0)
        live_inter_v = live_v & (inter_row >= 0)
        live_inter_2d = live_inter_v[:, None] & (k_col[None, :] < DK)
        live_inter_k = tl.full([DK], 1, dtype=tl.int1) & live_inter_seq
        if not COMPACT_VERIFY:
            ssm_scratch = (
                inter_ssm_ptr
                + inter_row * (zero_i64 + stride_isr)
                + head * (DV * DK)
                + v_i64[:, None] * DK
                + k_i64[None, :]
            )
        ic_base = inter_conv_ptr + inter_row * (zero_i64 + stride_icr)
        conv_slot_base = conv_pool_ptr + slot * (zero_i64 + stride_cs)

        neg_exp_a = tl.load(neg_exp_a_log_ptr + head).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + head).to(tl.float32)

        # Projection layout: [gate (H*DV) | raw_conv (M*H*DV + M*H*DK + H*DK) | beta (M*H) | time (H)]
        raw_off = H * DV
        conv_width = M * H * DV + M * H * DK + H * DK
        beta_off = raw_off + conv_width
        time_off = beta_off + M * H

        v_sec = 0
        k_sec = M * H * DV
        q_sec = M * H * (DV + DK)
        q_scale = DK**-0.5

        pt_i64 = zero_i64 + stride_pt
        wc_i64 = zero_i64 + stride_wc
        cc_i64 = zero_i64 + stride_cc
        cw_i64 = zero_i64 + stride_cw
        ict_i64 = zero_i64 + stride_ict
        icc_i64 = zero_i64 + stride_icc
        icw_i64 = zero_i64 + stride_icw
        rot_i64 = zero_i64 + stride_rot
        roh_i64 = zero_i64 + stride_roh
        ist_i64 = zero_i64 + stride_ist
        ck_r_i64 = zero_i64 + stride_ck_r
        ck_t_i64 = zero_i64 + stride_ck_t
        cv_r_i64 = zero_i64 + stride_cv_r
        cv_t_i64 = zero_i64 + stride_cv_t
        cd_r_i64 = zero_i64 + stride_cd_r
        cd_t_i64 = zero_i64 + stride_cd_t
        cb_r_i64 = zero_i64 + stride_cb_r
        cb_t_i64 = zero_i64 + stride_cb_t

        # Load Q initial conv history + weights once before token loop (0 global re-reads across t!).
        q_ch = q_sec + head * DK + k_i64
        qw_ptr = conv_w_ptr + q_ch * wc_i64
        qw0 = tl.load(qw_ptr + 0).to(tl.float32)
        qw1 = tl.load(qw_ptr + 1).to(tl.float32)
        qw2 = tl.load(qw_ptr + 2).to(tl.float32)
        qw3 = tl.load(qw_ptr + 3).to(tl.float32)
        qh0 = tl.load(conv_slot_base + q_ch * cc_i64 + 0 * cw_i64, mask=live_k, other=0.0)
        qh1 = tl.load(conv_slot_base + q_ch * cc_i64 + 1 * cw_i64, mask=live_k, other=0.0)
        qh2 = tl.load(conv_slot_base + q_ch * cc_i64 + 2 * cw_i64, mask=live_k, other=0.0)

        for t in tl.static_range(TOKENS):
            tok = seq * TOKENS + t
            proj_row = proj_ptr + tok * pt_i64
            dst_base = ic_base + t * ict_i64

            # Decay state once per token.
            time_val = tl.load(proj_row + time_off + head).to(tl.float32)
            sp_in = time_val + dt_bias
            sp = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
            log_g = tl.maximum(neg_exp_a * sp, -g_clamp_value)
            decay_val = tl.exp(log_g)
            state *= decay_val

            if COMPACT_VERIFY and (tile == 0):
                cd_addr = cd_ptr + inter_row * cd_r_i64 + t * cd_t_i64 + head
                tl.store(cd_addr, decay_val, mask=live_inter_seq)

            # M Householder substeps: read K/V history from read-only conv_pool (t==0) or
            # register-shifted / previous inter_conv (t>0) with ZERO cross-CTA hazards.
            # Notice: K history for t>0 is read strictly from raw projection tokens + conv_pool
            # (or conv_pool + prior tokens in proj_row) so NO inter-CTA synchronization is ever
            # needed between tile==0 and tile>0!
            for j in tl.static_range(M):
                k_ch = k_sec + (j * H + head) * DK + k_i64
                kx_bf16 = tl.load(proj_row + raw_off + k_ch)
                # Construct exact 3-tap history window (kh0, kh1, kh2) strictly from read-only
                # conv_pool + read-only proj_ptr[seq*TOKENS + 0..t-1] — 100% race-free across all
                # V-tiles AND L1-resident across all tiles of the same (seq, head)!
                if t == 0:
                    kh0 = tl.load(
                        conv_slot_base + k_ch * cc_i64 + 0 * cw_i64, mask=live_k, other=0.0
                    )
                    kh1 = tl.load(
                        conv_slot_base + k_ch * cc_i64 + 1 * cw_i64, mask=live_k, other=0.0
                    )
                    kh2 = tl.load(
                        conv_slot_base + k_ch * cc_i64 + 2 * cw_i64, mask=live_k, other=0.0
                    )
                elif t == 1:
                    kh0 = tl.load(
                        conv_slot_base + k_ch * cc_i64 + 1 * cw_i64, mask=live_k, other=0.0
                    )
                    kh1 = tl.load(
                        conv_slot_base + k_ch * cc_i64 + 2 * cw_i64, mask=live_k, other=0.0
                    )
                    kh2 = tl.load(proj_ptr + (seq * TOKENS + 0) * pt_i64 + raw_off + k_ch)
                elif t == 2:
                    kh0 = tl.load(
                        conv_slot_base + k_ch * cc_i64 + 2 * cw_i64, mask=live_k, other=0.0
                    )
                    kh1 = tl.load(proj_ptr + (seq * TOKENS + 0) * pt_i64 + raw_off + k_ch)
                    kh2 = tl.load(proj_ptr + (seq * TOKENS + 1) * pt_i64 + raw_off + k_ch)
                else:
                    kh0 = tl.load(proj_ptr + (seq * TOKENS + (t - 3)) * pt_i64 + raw_off + k_ch)
                    kh1 = tl.load(proj_ptr + (seq * TOKENS + (t - 2)) * pt_i64 + raw_off + k_ch)
                    kh2 = tl.load(proj_ptr + (seq * TOKENS + (t - 1)) * pt_i64 + raw_off + k_ch)

                kw_ptr = conv_w_ptr + k_ch * wc_i64
                k_acc = (
                    kh0.to(tl.float32) * tl.load(kw_ptr + 0).to(tl.float32)
                    + kh1.to(tl.float32) * tl.load(kw_ptr + 1).to(tl.float32)
                    + kh2.to(tl.float32) * tl.load(kw_ptr + 2).to(tl.float32)
                    + kx_bf16.to(tl.float32) * tl.load(kw_ptr + 3).to(tl.float32)
                )
                if tile == 0:
                    tl.store(dst_base + k_ch * icc_i64 + 0 * icw_i64, kh1, mask=live_inter_k)
                    tl.store(dst_base + k_ch * icc_i64 + 1 * icw_i64, kh2, mask=live_inter_k)
                    tl.store(dst_base + k_ch * icc_i64 + 2 * icw_i64, kx_bf16, mask=live_inter_k)
                k_silu = (k_acc * tl.sigmoid(k_acc)).to(tl.bfloat16)
                key_bf16 = tl.where(live_k, k_silu, kx_bf16)
                key = key_bf16.to(tl.float32)
                key *= tl.rsqrt(tl.sum(key * key, axis=0) + 1e-6)

                # Disjoint V conv [BLOCK_V] — each tile owns its own v_row channels!
                v_ch = v_sec + (j * H + head) * DV + v_i64
                vx_bf16 = tl.load(proj_row + raw_off + v_ch, mask=v_valid, other=0.0)
                if t == 0:
                    vh0 = tl.load(
                        conv_slot_base + v_ch * cc_i64 + 0 * cw_i64, mask=live_v, other=0.0
                    )
                    vh1 = tl.load(
                        conv_slot_base + v_ch * cc_i64 + 1 * cw_i64, mask=live_v, other=0.0
                    )
                    vh2 = tl.load(
                        conv_slot_base + v_ch * cc_i64 + 2 * cw_i64, mask=live_v, other=0.0
                    )
                elif t == 1:
                    vh0 = tl.load(
                        conv_slot_base + v_ch * cc_i64 + 1 * cw_i64, mask=live_v, other=0.0
                    )
                    vh1 = tl.load(
                        conv_slot_base + v_ch * cc_i64 + 2 * cw_i64, mask=live_v, other=0.0
                    )
                    vh2 = tl.load(
                        proj_ptr + (seq * TOKENS + 0) * pt_i64 + raw_off + v_ch,
                        mask=v_valid,
                        other=0.0,
                    )
                elif t == 2:
                    vh0 = tl.load(
                        conv_slot_base + v_ch * cc_i64 + 2 * cw_i64, mask=live_v, other=0.0
                    )
                    vh1 = tl.load(
                        proj_ptr + (seq * TOKENS + 0) * pt_i64 + raw_off + v_ch,
                        mask=v_valid,
                        other=0.0,
                    )
                    vh2 = tl.load(
                        proj_ptr + (seq * TOKENS + 1) * pt_i64 + raw_off + v_ch,
                        mask=v_valid,
                        other=0.0,
                    )
                else:
                    vh0 = tl.load(
                        proj_ptr + (seq * TOKENS + (t - 3)) * pt_i64 + raw_off + v_ch,
                        mask=v_valid,
                        other=0.0,
                    )
                    vh1 = tl.load(
                        proj_ptr + (seq * TOKENS + (t - 2)) * pt_i64 + raw_off + v_ch,
                        mask=v_valid,
                        other=0.0,
                    )
                    vh2 = tl.load(
                        proj_ptr + (seq * TOKENS + (t - 1)) * pt_i64 + raw_off + v_ch,
                        mask=v_valid,
                        other=0.0,
                    )
                vw_ptr = conv_w_ptr + v_ch * wc_i64
                v_acc = (
                    vh0.to(tl.float32) * tl.load(vw_ptr + 0, mask=v_valid, other=0.0).to(tl.float32)
                    + vh1.to(tl.float32)
                    * tl.load(vw_ptr + 1, mask=v_valid, other=0.0).to(tl.float32)
                    + vh2.to(tl.float32)
                    * tl.load(vw_ptr + 2, mask=v_valid, other=0.0).to(tl.float32)
                    + vx_bf16.to(tl.float32)
                    * tl.load(vw_ptr + 3, mask=v_valid, other=0.0).to(tl.float32)
                )
                tl.store(dst_base + v_ch * icc_i64 + 0 * icw_i64, vh1, mask=live_inter_v)
                tl.store(dst_base + v_ch * icc_i64 + 1 * icw_i64, vh2, mask=live_inter_v)
                tl.store(dst_base + v_ch * icc_i64 + 2 * icw_i64, vx_bf16, mask=live_inter_v)
                v_silu = (v_acc * tl.sigmoid(v_acc)).to(tl.bfloat16)
                val_bf16 = tl.where(live_v, v_silu, vx_bf16)
                val = val_bf16.to(tl.float32)

                beta_j = tl.sigmoid(tl.load(proj_row + beta_off + j * H + head).to(tl.float32))

                if COMPACT_VERIFY:
                    if tile == 0:
                        ck_addr = (
                            ck_ptr
                            + inter_row * ck_r_i64
                            + t * ck_t_i64
                            + (j * H + head) * DK
                            + k_i64
                        )
                        tl.store(ck_addr, key_bf16, mask=live_inter_k)
                        cb_addr = cb_ptr + inter_row * cb_r_i64 + t * cb_t_i64 + j * H + head
                        tl.store(cb_addr, beta_j, mask=live_inter_seq)
                    cv_addr = (
                        cv_ptr + inter_row * cv_r_i64 + t * cv_t_i64 + (j * H + head) * DV + v_i64
                    )
                    tl.store(cv_addr, val_bf16, mask=live_inter_v)

                delta = (val - tl.sum(state * key[None, :], axis=1)) * beta_j
                state += delta[:, None] * key[None, :]

            if not COMPACT_VERIFY:
                tl.store(ssm_scratch + t * ist_i64, state, mask=live_inter_2d)

            # Register-shifted Q conv [DK] + query readout [BLOCK_V].
            qx_bf16 = tl.load(proj_row + raw_off + q_ch)
            q_acc = (
                qh0.to(tl.float32) * qw0
                + qh1.to(tl.float32) * qw1
                + qh2.to(tl.float32) * qw2
                + qx_bf16.to(tl.float32) * qw3
            )
            qh0, qh1, qh2 = qh1, qh2, qx_bf16
            if tile == 0:
                tl.store(dst_base + q_ch * icc_i64 + 0 * icw_i64, qh0, mask=live_inter_k)
                tl.store(dst_base + q_ch * icc_i64 + 1 * icw_i64, qh1, mask=live_inter_k)
                tl.store(dst_base + q_ch * icc_i64 + 2 * icw_i64, qh2, mask=live_inter_k)
            q_silu = (q_acc * tl.sigmoid(q_acc)).to(tl.bfloat16)
            query = tl.where(live_k, q_silu, qx_bf16).to(tl.float32)
            query *= tl.rsqrt(tl.sum(query * query, axis=0) + 1e-6) * q_scale

            out_v = tl.sum(state * query[None, :], axis=1)
            tl.store(
                raw_out_ptr + tok * rot_i64 + head * roh_i64 + v_i64,
                out_v.to(tl.bfloat16),
                mask=v_valid,
            )

    @triton.jit(
        do_not_specialize_on_alignment=[
            "src_idx_ptr",
            "dst_slot_ptr",
            "num_acc_ptr",
            "dummy_mask_ptr",
        ]
    )
    def _promote_gdp_compact_verify_kernel(
        ssm_ptr,
        ck_ptr,
        cv_ptr,
        cd_ptr,
        cb_ptr,
        src_idx_ptr,
        dst_slot_ptr,
        num_acc_ptr,
        dummy_mask_ptr,
        num_gens,
        stride_s_layer,
        stride_s_slot,
        stride_s_head,
        stride_ck_l,
        stride_ck_r,
        stride_ck_t,
        stride_cv_l,
        stride_cv_r,
        stride_cv_t,
        stride_cd_l,
        stride_cd_r,
        stride_cd_t,
        stride_cb_l,
        stride_cb_r,
        stride_cb_t,
        MAX_STEPS: tl.constexpr,
        M: tl.constexpr,
        H: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_V: tl.constexpr,
        HAS_DUMMY_MASK: tl.constexpr,
    ):
        """All-layer exact-FP32 GDP verify state replay promotion kernel.

        Grid: ``(num_layers * num_gens, H, cdiv(DV, BLOCK_V))``.
        Each CTA owns one ``(layer, gen, head, v_tile)`` slice of the persistent FP32
        ``ssm_pool[layer, dst_slot, head, v_tile, :]``, reads it ONCE, replays exactly
        ``k = clamp(num_accepted_tokens[gen], 0, MAX_STEPS)`` Householder transitions from
        the compact verify buffers ``(k, v, decay, beta)``, and writes it back ONCE.
        Skips inactive ``dst_slot < 0``, ``src_row < 0``, ``is_dummy == True``, and
        ``num_accepted <= 0`` without mutating persistent pool state.
        """
        pair = tl.program_id(0)
        head = tl.program_id(1).to(tl.int64)
        tile = tl.program_id(2)

        layer = (pair // num_gens).to(tl.int64)
        g = (pair % num_gens).to(tl.int64)

        dst_slot = tl.load(dst_slot_ptr + g).to(tl.int64)
        src_row = tl.load(src_idx_ptr + g).to(tl.int64)
        n_acc = tl.load(num_acc_ptr + g).to(tl.int32)
        if HAS_DUMMY_MASK:
            is_dummy = tl.load(dummy_mask_ptr + g).to(tl.int1)
        else:
            is_dummy = False

        # Clamp accepted step count to [0, MAX_STEPS]; skip zero/negative/dummy/invalid rows.
        k_steps = tl.minimum(tl.maximum(n_acc, 0), MAX_STEPS)
        if is_dummy or (dst_slot < 0) or (src_row < 0) or (k_steps <= 0):
            return

        k_col = tl.arange(0, DK)
        v_row = tile * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask = v_row < DV

        state_addr = (
            ssm_ptr
            + layer * tl.cast(stride_s_layer, tl.int64)
            + dst_slot * tl.cast(stride_s_slot, tl.int64)
            + head * tl.cast(stride_s_head, tl.int64)
            + v_row[:, None].to(tl.int64) * DK
            + k_col[None, :].to(tl.int64)
        )
        state = tl.load(state_addr, mask=v_mask[:, None], other=0.0).to(tl.float32)

        ck_base = (
            ck_ptr
            + layer * tl.cast(stride_ck_l, tl.int64)
            + src_row * tl.cast(stride_ck_r, tl.int64)
        )
        cv_base = (
            cv_ptr
            + layer * tl.cast(stride_cv_l, tl.int64)
            + src_row * tl.cast(stride_cv_r, tl.int64)
        )
        cd_base = (
            cd_ptr
            + layer * tl.cast(stride_cd_l, tl.int64)
            + src_row * tl.cast(stride_cd_r, tl.int64)
        )
        cb_base = (
            cb_ptr
            + layer * tl.cast(stride_cb_l, tl.int64)
            + src_row * tl.cast(stride_cb_r, tl.int64)
        )

        ck_t_i64 = tl.cast(stride_ck_t, tl.int64)
        cv_t_i64 = tl.cast(stride_cv_t, tl.int64)
        cd_t_i64 = tl.cast(stride_cd_t, tl.int64)
        cb_t_i64 = tl.cast(stride_cb_t, tl.int64)

        for t in tl.static_range(MAX_STEPS):
            if t < k_steps:
                decay_val = tl.load(cd_base + t * cd_t_i64 + head).to(tl.float32)
                state *= decay_val
                for j in tl.static_range(M):
                    key = tl.load(
                        ck_base + t * ck_t_i64 + (j * H + head) * DK + k_col.to(tl.int64)
                    ).to(tl.float32)
                    key *= tl.rsqrt(tl.sum(key * key, axis=0) + 1e-6)
                    val = tl.load(
                        cv_base + t * cv_t_i64 + (j * H + head) * DV + v_row.to(tl.int64),
                        mask=v_mask,
                        other=0.0,
                    ).to(tl.float32)
                    beta_j = tl.load(cb_base + t * cb_t_i64 + j * H + head).to(tl.float32)
                    delta = (val - tl.sum(state * key[None, :], axis=1)) * beta_j
                    state += delta[:, None] * key[None, :]

        tl.store(state_addr, state, mask=v_mask[:, None])


def fused_gdp_verify_conv(
    raw: torch.Tensor,
    weight: torch.Tensor,
    conv_pool: torch.Tensor,
    slots: torch.Tensor,
    *,
    width: int,
    intermediate_conv: torch.Tensor | None = None,
    intermediate_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch multi-step causal conv1d + SiLU for GDP decode (width=1) or verify (width>1)."""
    batch = int(slots.shape[0])
    channels = int(raw.shape[-1])
    kernel_w = int(weight.shape[-1])
    out = torch.empty((batch * width, channels), dtype=raw.dtype, device=raw.device)
    if batch == 0:
        return out

    if width > 1 and (intermediate_conv is None or intermediate_rows is None):
        raise ValueError("width > 1 requires intermediate_conv and intermediate_rows")

    if _HAS_TRITON and raw.is_cuda and raw.dtype == torch.bfloat16 and kernel_w in (2, 3, 4):
        block_c = 128 if channels >= 128 else max(16, triton.next_power_of_2(channels))
        slots_c = slots if slots.is_contiguous() else slots.contiguous()
        inter_c = intermediate_conv if intermediate_conv is not None else conv_pool
        inter_r = (
            (
                intermediate_rows
                if intermediate_rows.is_contiguous()
                else intermediate_rows.contiguous()
            )
            if intermediate_rows is not None
            else slots_c
        )
        _fused_gdp_verify_conv_kernel[(batch, triton.cdiv(channels, block_c))](
            raw,
            weight,
            conv_pool,
            inter_c,
            slots_c,
            inter_r,
            out,
            raw.stride(0),
            weight.stride(0),
            conv_pool.stride(0),
            conv_pool.stride(1),
            conv_pool.stride(2),
            inter_c.stride(0) if intermediate_conv is not None else 0,
            inter_c.stride(1) if intermediate_conv is not None else 0,
            inter_c.stride(2) if intermediate_conv is not None else 0,
            inter_c.stride(3) if intermediate_conv is not None else 0,
            out.stride(0),
            C=channels,
            TOKENS=width,
            KERNEL_W=kernel_w,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return out

    # Exact CPU reference path matching causal_conv_update + _verify_conv.
    candidates = raw.reshape(batch, width, channels)
    w_f = weight.float()
    for req, slot in enumerate(slots.tolist()):
        if slot < 0:
            out[req * width : (req + 1) * width] = candidates[req]
            continue
        hist = conv_pool[slot, :, : kernel_w - 1].float().clone()
        for step in range(width):
            x_cur = candidates[req, step].float().unsqueeze(-1)
            window = torch.cat((hist, x_cur), dim=-1)
            conv_val = (window * w_f).sum(dim=-1)
            out[req * width + step] = F.silu(conv_val).to(raw.dtype)
            hist = window[:, 1:].to(conv_pool.dtype).float()
            if width > 1:
                assert intermediate_conv is not None and intermediate_rows is not None
                row = int(intermediate_rows[req])
                if row >= 0:
                    intermediate_conv[row, step, :, : kernel_w - 1] = hist.to(
                        intermediate_conv.dtype
                    )
            else:
                conv_pool[slot, :, : kernel_w - 1] = hist.to(conv_pool.dtype)
    return out


def promote_gdp_compact_verify_states(
    ssm_states: tuple[torch.Tensor, ...] | list[torch.Tensor],
    compact_k: torch.Tensor,
    compact_v: torch.Tensor,
    compact_decay: torch.Tensor,
    compact_beta: torch.Tensor,
    src_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    dst_state_indices: torch.Tensor,
    *,
    is_dummy_request: torch.Tensor | None = None,
    stacked_ssm: torch.Tensor | None = None,
    max_steps: int | None = None,
    block_v: int = 8,
) -> None:
    """Advance persistent FP32 GDP states in place using compact verify replay inputs.

    Replays exactly ``k = clamp(num_accepted_tokens[g], 0, max_steps)`` exact FP32
    Householder transitions for each live generation request ``g`` across all local GDP
    layers. Leaves persistent state untouched for ``dst_slot < 0``, ``src_row < 0``,
    ``num_accepted <= 0``, or ``is_dummy_request[g] == True``.

    100% CUDA-graph safe (no host synchronization, no ``.item()``, no dynamic allocation).
    When ``stacked_ssm`` is provided on CUDA (standard V2 affine pool view), executes all
    40 GDP layers in a SINGLE Triton launch on the active CUDA stream (e.g.
    ``_promotion_stream`` overlapped with MTP drafting).
    """
    num_gens = int(src_state_indices.shape[0])
    num_layers = len(ssm_states) if stacked_ssm is None else int(stacked_ssm.shape[0])
    if num_gens == 0 or num_layers == 0:
        return

    # Shapes:
    #   compact_k:     [L, max_batch, max_steps, M, H, DK] BF16
    #   compact_v:     [L, max_batch, max_steps, M, H, DV] BF16
    #   compact_decay: [L, max_batch, max_steps, H]        FP32
    #   compact_beta:  [L, max_batch, max_steps, M, H]     FP32
    buf_max_steps = int(compact_k.shape[2])
    steps_cap = buf_max_steps if max_steps is None else min(int(max_steps), buf_max_steps)
    m = int(compact_k.shape[3])
    heads = int(compact_k.shape[4])
    dk = int(compact_k.shape[5])
    dv = int(compact_v.shape[5])
    if steps_cap <= 0:
        return

    ref_ssm = stacked_ssm if stacked_ssm is not None else ssm_states[0]
    if ref_ssm.is_cuda:
        # SM103 Track #3 Part A fast path: Double-buffered 1D TMA (`cp.async.bulk` + `L2::evict_first`)
        # + 3-substep batched (6 producer warps, 1 BAR.SYNC/token) + packed FFMA2/FMUL2 exact-FP32
        # promotion kernel. Gated by `sm103_gdp_decode` (default ON) AND respects
        # `sm103_gdp_decode` master CuTe-DSL kill-switch to roll straight to Triton.
        if dep_gdp_promote_v3_enabled():
            if stacked_ssm is not None:
                if can_use_gdp_promote_v3_tma(
                    stacked_ssm,
                    compact_k,
                    compact_v,
                    compact_decay,
                    compact_beta,
                    src_state_indices,
                    num_accepted_tokens,
                    dst_state_indices,
                    is_dummy_request=is_dummy_request,
                    enabled=True,
                ):
                    launch_sm103_gdp_promote_v3_tma(
                        stacked_ssm,
                        compact_k,
                        compact_v,
                        compact_decay,
                        compact_beta,
                        src_state_indices,
                        num_accepted_tokens,
                        dst_state_indices,
                        is_dummy_request=is_dummy_request,
                        steps_cap=steps_cap,
                    )
                    return
            else:
                all_eligible_v3 = True
                for layer_idx, dst_layer in enumerate(ssm_states):
                    if not can_use_gdp_promote_v3_tma(
                        dst_layer.unsqueeze(0),
                        compact_k[layer_idx : layer_idx + 1],
                        compact_v[layer_idx : layer_idx + 1],
                        compact_decay[layer_idx : layer_idx + 1],
                        compact_beta[layer_idx : layer_idx + 1],
                        src_state_indices,
                        num_accepted_tokens,
                        dst_state_indices,
                        is_dummy_request=is_dummy_request,
                        enabled=True,
                    ):
                        all_eligible_v3 = False
                        break
                if all_eligible_v3:
                    for layer_idx, dst_layer in enumerate(ssm_states):
                        launch_sm103_gdp_promote_v3_tma(
                            dst_layer.unsqueeze(0),
                            compact_k[layer_idx : layer_idx + 1],
                            compact_v[layer_idx : layer_idx + 1],
                            compact_decay[layer_idx : layer_idx + 1],
                            compact_beta[layer_idx : layer_idx + 1],
                            src_state_indices,
                            num_accepted_tokens,
                            dst_state_indices,
                            is_dummy_request=is_dummy_request,
                            steps_cap=steps_cap,
                        )
                    return

    if _HAS_TRITON and ref_ssm.is_cuda and (dk & (dk - 1)) == 0 and (dv & (dv - 1)) == 0:
        src_c = (
            src_state_indices
            if src_state_indices.is_contiguous()
            else src_state_indices.contiguous()
        )
        dst_c = (
            dst_state_indices
            if dst_state_indices.is_contiguous()
            else dst_state_indices.contiguous()
        )
        acc_c = (
            num_accepted_tokens
            if num_accepted_tokens.is_contiguous()
            else num_accepted_tokens.contiguous()
        )
        has_dummy = is_dummy_request is not None
        dummy_c = (
            (
                is_dummy_request
                if is_dummy_request.is_contiguous()
                else is_dummy_request.contiguous()
            )
            if is_dummy_request is not None
            else src_c
        )
        bv = min(block_v, dv)

        def _launch(
            target_4d: torch.Tensor,
            ck_view: torch.Tensor,
            cv_view: torch.Tensor,
            cd_view: torch.Tensor,
            cb_view: torch.Tensor,
        ) -> None:
            nl = int(target_4d.shape[0])
            grid = (nl * num_gens, heads, triton.cdiv(dv, bv))
            _promote_gdp_compact_verify_kernel[grid](
                target_4d,
                ck_view,
                cv_view,
                cd_view,
                cb_view,
                src_c,
                dst_c,
                acc_c,
                dummy_c,
                num_gens,
                target_4d.stride(0),
                target_4d.stride(1),
                target_4d.stride(2),
                ck_view.stride(0),
                ck_view.stride(1),
                ck_view.stride(2),
                cv_view.stride(0),
                cv_view.stride(1),
                cv_view.stride(2),
                cd_view.stride(0),
                cd_view.stride(1),
                cd_view.stride(2),
                cb_view.stride(0),
                cb_view.stride(1),
                cb_view.stride(2),
                MAX_STEPS=steps_cap,
                M=m,
                H=heads,
                DK=dk,
                DV=dv,
                BLOCK_V=bv,
                HAS_DUMMY_MASK=has_dummy,
                num_warps=4,
            )

        if stacked_ssm is not None:
            _launch(stacked_ssm, compact_k, compact_v, compact_decay, compact_beta)
            return

        for layer_idx, dst_layer in enumerate(ssm_states):
            _launch(
                dst_layer.unsqueeze(0),
                compact_k[layer_idx : layer_idx + 1],
                compact_v[layer_idx : layer_idx + 1],
                compact_decay[layer_idx : layer_idx + 1],
                compact_beta[layer_idx : layer_idx + 1],
            )
        return

    # Exact FP32 CPU reference path (matches Triton recurrence bit-for-bit up to FP rounding).
    src_list = src_state_indices.tolist()
    dst_list = dst_state_indices.tolist()
    acc_list = num_accepted_tokens.tolist()
    dummy_list = is_dummy_request.tolist() if is_dummy_request is not None else [False] * num_gens

    for layer_idx in range(num_layers):
        pool = stacked_ssm[layer_idx] if stacked_ssm is not None else ssm_states[layer_idx]
        for g in range(num_gens):
            dst_slot = int(dst_list[g])
            src_row = int(src_list[g])
            k_steps = min(max(int(acc_list[g]), 0), steps_cap)
            if bool(dummy_list[g]) or dst_slot < 0 or src_row < 0 or k_steps <= 0:
                continue
            state = pool[dst_slot].float().clone()
            for t in range(k_steps):
                decay_val = compact_decay[layer_idx, src_row, t].float()
                state = state * decay_val[:, None, None]
                for j in range(m):
                    key = compact_k[layer_idx, src_row, t, j].float()
                    key = key * torch.rsqrt(key.square().sum(dim=-1, keepdim=True) + 1e-6)
                    val = compact_v[layer_idx, src_row, t, j].float()
                    beta_j = compact_beta[layer_idx, src_row, t, j].float()
                    delta = (val - (state * key[:, None, :]).sum(dim=-1)) * beta_j[:, None]
                    state = state + delta[:, :, None] * key[:, None, :]
            pool[dst_slot] = state.to(pool.dtype)


def fused_gdp_decode_step(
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
    intermediate_rows: torch.Tensor | None = None,
    mixed_out: torch.Tensor | None = None,
    return_mxfp8: bool = False,
) -> Any:
    """Run fused GDP decode/verify (conv1d + decay/beta + Householder + SiLU + RMSNorm).

    Consumes the decode slice of ``projection [B*width, H*dv + conv_dim + (M+1)*H]`` BF16
    and returns ``mixed [B*width, H*dv]`` BF16 ready for ``gdp_out`` GEMM.

    When ``width > 1`` and ``cache`` exposes compact verify replay buffers
    (``compact_verify_k/v/decay/beta``), skips all 4x full FP32 intermediate SSM writes
    and records only the compact per-token recurrence inputs for exact FP32 replay during
    promotion. When ``return_mxfp8=True``, returns ``(act_fp8, act_sf)`` via fused post-gate
    RMSNorm + MXFP8 quantization on the 2-launch split-V path (avoiding the standalone
    ``~20 us`` quant launch; composes cleanly with compact verify replay!).
    """
    batch = int(slots.shape[0])
    tokens = batch * width
    v_dim = heads * dv
    conv_dim = m * heads * dv + m * heads * dk + heads * dk
    if return_mxfp8 and tokens == 0:
        return (
            projection.new_empty((0, v_dim), dtype=torch.float8_e4m3fn),
            projection.new_empty((0,), dtype=torch.uint8),
        )
    if mixed_out is None and not return_mxfp8:
        mixed_out = torch.empty((tokens, v_dim), dtype=projection.dtype, device=projection.device)
    if tokens == 0:
        assert mixed_out is not None
        return mixed_out

    kernel_w = int(gdp_conv_w.shape[-1])
    mode = _decode_mode()
    use_compact_verify = width > 1 and _has_compact_verify_buffers(cache)
    inter_ssm = None if use_compact_verify else (cache.intermediate_ssm if width > 1 else None)
    inter_conv = cache.intermediate_conv_window if width > 1 else None
    inter_rows = intermediate_rows if width > 1 else None

    if width > 1 and use_compact_verify and inter_rows is None:
        raise ValueError("width > 1 compact verify requires intermediate_rows")

    ck = cache.compact_verify_k if use_compact_verify else None
    cv = cache.compact_verify_v if use_compact_verify else None
    cd = cache.compact_verify_decay if use_compact_verify else None
    cb = cache.compact_verify_beta if use_compact_verify else None

    # SM103 Ultra-High-Occupancy (6 CTAs/SM, <= 40 regs, 0 B spills) TVM-FFI DEP GDP
    # Decode/Verify v4 (silicon-calibrated hybrid: 2-CTA cluster=(2,1,1) V-Split for B*H <= 456
    # + 6-CTA/SM single-CTA for B*H > 456) strictly for high-occupancy DEP shapes (B * H >= 152)
    # or explicit mode="v4". Breaks both the 608-pair and 1,216-pair wave walls!
    # Setting sm103_gdp_decode rolls back immediately to SM103 v2 below.
    if projection.is_cuda and can_use_dep_gdp_decode_v4(
        mode=mode,
        batch=batch,
        heads=heads,
        width=width,
        m=m,
        dk=dk,
        dv=dv,
        kernel_w=kernel_w,
        state_dtype=cache.temporal.dtype,
        proj_dtype=projection.dtype,
        conv_dtype=gdp_conv_w.dtype,
        return_mxfp8=return_mxfp8,
        is_cuda=True,
        sm_count=SM103_GDP_DEFAULT_SM_COUNT,
    ):
        v4_res = launch_sm103_dep_gdp_decode_v4(
            projection,
            gdp_conv_w,
            neg_exp_a_log,
            gdp_dt_bias,
            gdp_norm,
            cache,
            slots,
            width=width,
            heads=heads,
            m=m,
            dv=dv,
            dk=dk,
            g_clamp_value=g_clamp_value,
            gdp_eps=gdp_eps,
            intermediate_rows=inter_rows,
            mixed_out=mixed_out,
            return_mxfp8=return_mxfp8,
            use_compact_verify=use_compact_verify,
        )
        if v4_res is not None:
            return v4_res

    # Non-cluster single-CTA TVM-FFI low-M TEP GDP decode (deadlock-free _sts_bf16):
    # ``sm103_gdp_decode`` (default ON "1" strictly for verify width > 1 and
    # B * H <= 20: TP4 H=10 B<=2, TP8 H=5 B<=4 — disjoint from DEP v2's >= 152 and strictly
    # excluding W == 1 and B03 c=4 BH=40 per live Runs 52381008/2c421bd1!).
    if projection.is_cuda and can_use_sm103_tep_gdp_v2(
        mode=mode,
        batch=batch,
        heads=heads,
        width=width,
        m=m,
        dk=dk,
        dv=dv,
        kernel_w=kernel_w,
        state_dtype=cache.temporal.dtype,
        proj_dtype=projection.dtype,
        conv_dtype=gdp_conv_w.dtype,
        return_mxfp8=return_mxfp8,
        is_cuda=True,
    ):
        sm_cnt_tep = (
            int(torch.cuda.get_device_properties(projection.device).multi_processor_count)
            if torch.cuda.is_available()
            else SM103_GDP_DEFAULT_SM_COUNT
        )
        tep_v2_res = launch_sm103_tep_gdp_v2(
            projection,
            gdp_conv_w,
            neg_exp_a_log,
            gdp_dt_bias,
            gdp_norm,
            cache,
            slots,
            width=width,
            heads=heads,
            m=m,
            dv=dv,
            dk=dk,
            g_clamp_value=g_clamp_value,
            gdp_eps=gdp_eps,
            intermediate_rows=inter_rows,
            mixed_out=mixed_out,
            use_compact_verify=use_compact_verify,
            sm_count=sm_cnt_tep,
        )
        if tep_v2_res is not None:
            return tep_v2_res

    # SM103: High-Occupancy V-Split Fused conv+GDP decode/verify (width > 1).
    # For width > 1, cache.conv is strictly read-only across all V-tile CTAs (writes go to
    # disjoint slices of inter_conv / ck / cv / cd / cb / raw_out), eliminating all cross-CTA
    # conv WAR hazards while boosting TP8/TP4 low-B occupancy 8x (5..10 -> 40..80 CTAs, scaling
    # smoothly across B=1..256 on DEP) with zero dynamic allocations during CUDA-graph capture
    # when raw_out is reused via mixed_out (or allocated with fixed static capture shape).
    use_vsplit = _select_decode_use_vsplit(
        mode,
        batch=batch,
        heads=heads,
        width=width,
        kernel_w=kernel_w,
        dk=dk,
        dv=dv,
        use_compact_verify=use_compact_verify,
    )
    if (
        use_vsplit
        and width > 1
        and inter_conv is not None
        and inter_rows is not None
        and _HAS_TRITON
        and projection.is_cuda
        and projection.dtype == torch.bfloat16
    ):
        slots_c = slots if slots.is_contiguous() else slots.contiguous()
        is_arg = inter_ssm if inter_ssm is not None else cache.temporal
        ir_arg = inter_rows if inter_rows.is_contiguous() else inter_rows.contiguous()
        ck_arg = ck if ck is not None else projection
        cv_arg = cv if cv is not None else projection
        cd_arg = cd if cd is not None else neg_exp_a_log
        cb_arg = cb if cb is not None else neg_exp_a_log
        sm_cnt = (
            int(torch.cuda.get_device_properties(projection.device).multi_processor_count)
            if torch.cuda.is_available()
            else SM103_GDP_DEFAULT_SM_COUNT
        )
        block_v = choose_gdp_decode_vsplit_block_v(batch, heads, dv, sm_count=sm_cnt)
        # Reuse mixed_out storage as raw_out [tokens, heads, dv] when BF16 (0 extra HBM alloc!)
        # since gdp_post_gate_rmsnorm reads raw_out[tok, head, :] into registers before storing
        # mixed_out[tok, head*dv:(head+1)*dv]. For return_mxfp8, allocate only [tokens, H, dv].
        if not return_mxfp8 and mixed_out is not None and mixed_out.is_contiguous():
            raw_out = mixed_out.view(tokens, heads, dv)
        else:
            raw_out = torch.empty(
                (tokens, heads, dv), dtype=torch.bfloat16, device=projection.device
            )
        _fused_gdp_conv_decode_vsplit_kernel[(batch, heads, triton.cdiv(dv, block_v))](
            projection,
            gdp_conv_w,
            neg_exp_a_log,
            gdp_dt_bias,
            cache.conv,
            inter_conv,
            cache.temporal,
            is_arg,
            slots_c,
            ir_arg,
            raw_out,
            ck_arg,
            cv_arg,
            cd_arg,
            cb_arg,
            projection.stride(0),
            gdp_conv_w.stride(0),
            cache.conv.stride(0),
            cache.conv.stride(1),
            cache.conv.stride(2),
            inter_conv.stride(0),
            inter_conv.stride(1),
            inter_conv.stride(2),
            inter_conv.stride(3),
            cache.temporal.stride(0),
            cache.temporal.stride(1),
            inter_ssm.stride(0) if inter_ssm is not None else 0,
            inter_ssm.stride(1) if inter_ssm is not None else 0,
            raw_out.stride(0),
            raw_out.stride(1),
            ck.stride(0) if ck is not None else 0,
            ck.stride(1) if ck is not None else 0,
            cv.stride(0) if cv is not None else 0,
            cv.stride(1) if cv is not None else 0,
            cd.stride(0) if cd is not None else 0,
            cd.stride(1) if cd is not None else 0,
            cb.stride(0) if cb is not None else 0,
            cb.stride(1) if cb is not None else 0,
            float(g_clamp_value),
            TOKENS=width,
            M=m,
            H=heads,
            DK=dk,
            DV=dv,
            BLOCK_V=block_v,
            COMPACT_VERIFY=use_compact_verify,
            num_warps=4,
        )
        gate_view = projection[:, :v_dim]
        return gdp_post_gate_rmsnorm(
            raw_out,
            gate_view,
            gdp_norm,
            gdp_eps,
            heads=heads,
            dv=dv,
            mixed_out=mixed_out,
        )

    if (
        not return_mxfp8
        and not use_vsplit
        and _select_decode_use_1launch(
            mode,
            batch=batch,
            heads=heads,
            width=width,
            kernel_w=kernel_w,
            dk=dk,
            dv=dv,
            use_compact_verify=use_compact_verify,
        )
        and _HAS_TRITON
        and projection.is_cuda
        and projection.dtype == torch.bfloat16
    ):
        slots_c = slots if slots.is_contiguous() else slots.contiguous()
        ic_arg = inter_conv if inter_conv is not None else cache.conv
        is_arg = inter_ssm if inter_ssm is not None else cache.temporal
        ir_arg = (
            (inter_rows if inter_rows.is_contiguous() else inter_rows.contiguous())
            if inter_rows is not None
            else slots_c
        )
        ck_arg = ck if ck is not None else projection
        cv_arg = cv if cv is not None else projection
        cd_arg = cd if cd is not None else neg_exp_a_log
        cb_arg = cb if cb is not None else neg_exp_a_log
        _fused_gdp_conv_decode_gate_norm_1launch_kernel[(batch, heads)](
            projection,
            gdp_conv_w,
            neg_exp_a_log,
            gdp_dt_bias,
            gdp_norm,
            cache.conv,
            ic_arg,
            cache.temporal,
            is_arg,
            slots_c,
            ir_arg,
            mixed_out,
            ck_arg,
            cv_arg,
            cd_arg,
            cb_arg,
            projection.stride(0),
            gdp_conv_w.stride(0),
            cache.conv.stride(0),
            cache.conv.stride(1),
            cache.conv.stride(2),
            inter_conv.stride(0) if inter_conv is not None else 0,
            inter_conv.stride(1) if inter_conv is not None else 0,
            inter_conv.stride(2) if inter_conv is not None else 0,
            inter_conv.stride(3) if inter_conv is not None else 0,
            cache.temporal.stride(0),
            cache.temporal.stride(1),
            inter_ssm.stride(0) if inter_ssm is not None else 0,
            inter_ssm.stride(1) if inter_ssm is not None else 0,
            mixed_out.stride(0),
            ck.stride(0) if ck is not None else 0,
            ck.stride(1) if ck is not None else 0,
            cv.stride(0) if cv is not None else 0,
            cv.stride(1) if cv is not None else 0,
            cd.stride(0) if cd is not None else 0,
            cd.stride(1) if cd is not None else 0,
            cb.stride(0) if cb is not None else 0,
            cb.stride(1) if cb is not None else 0,
            float(g_clamp_value),
            float(gdp_eps),
            TOKENS=width,
            M=m,
            H=heads,
            DK=dk,
            DV=dv,
            COMPACT_VERIFY=use_compact_verify,
            num_warps=8,
        )
        return mixed_out

    gate, raw, beta_raw, time_raw = projection.split((v_dim, conv_dim, m * heads, heads), dim=-1)
    convolved = fused_gdp_verify_conv(
        raw,
        gdp_conv_w,
        cache.conv,
        slots,
        width=width,
        intermediate_conv=inter_conv,
        intermediate_rows=inter_rows,
    )

    if _HAS_TRITON and projection.is_cuda and projection.dtype == torch.bfloat16:
        # Decide inline RMSNorm (BLOCK_V == DV, 2 launches total) vs V-split (BLOCK_V = 8/16).
        # When return_mxfp8=True, use V-split + fused post-gate RMSNorm + MXFP8 quant so
        # gdp_out receives pre-quantized (act_fp8, act_sf) without a separate quantize launch.
        # Under SM103 V-Split for width == 1 low-B shapes (use_vsplit=True), also route to
        # high-occupancy V-Split (40..80 CTAs at B=1 TP8/TP4 vs 5..10 CTAs in inline 2launch!).
        fuse_post_norm = (
            (not return_mxfp8)
            and (not use_vsplit)
            and _select_decode_fuse_post_norm(mode, width=width, dv=dv)
        )

        slots_c = slots if slots.is_contiguous() else slots.contiguous()
        is_arg = inter_ssm if inter_ssm is not None else cache.temporal
        ir_arg = (
            (inter_rows if inter_rows.is_contiguous() else inter_rows.contiguous())
            if inter_rows is not None
            else slots_c
        )
        ck_arg = ck if ck is not None else convolved
        cv_arg = cv if cv is not None else convolved
        cd_arg = cd if cd is not None else neg_exp_a_log
        cb_arg = cb if cb is not None else neg_exp_a_log

        if fuse_post_norm:
            _fused_gdp_decode_gate_norm_kernel[(batch, heads, 1)](
                convolved,
                gate,
                beta_raw,
                time_raw,
                neg_exp_a_log,
                gdp_dt_bias,
                gdp_norm,
                cache.temporal,
                slots_c,
                mixed_out,
                is_arg,
                ir_arg,
                ck_arg,
                cv_arg,
                cd_arg,
                cb_arg,
                convolved.stride(0),
                gate.stride(0),
                beta_raw.stride(0),
                time_raw.stride(0),
                mixed_out.stride(0),
                cache.temporal.stride(0),
                cache.temporal.stride(1),
                inter_ssm.stride(0) if inter_ssm is not None else 0,
                inter_ssm.stride(1) if inter_ssm is not None else 0,
                ck.stride(0) if ck is not None else 0,
                ck.stride(1) if ck is not None else 0,
                cv.stride(0) if cv is not None else 0,
                cv.stride(1) if cv is not None else 0,
                cd.stride(0) if cd is not None else 0,
                cd.stride(1) if cd is not None else 0,
                cb.stride(0) if cb is not None else 0,
                cb.stride(1) if cb is not None else 0,
                float(g_clamp_value),
                float(gdp_eps),
                TOKENS=width,
                M=m,
                H=heads,
                DK=dk,
                DV=dv,
                BLOCK_V=dv,
                FUSE_POST_NORM=True,
                COMPACT_VERIFY=use_compact_verify,
                num_warps=8 if dv >= 64 else 4,
            )
            return mixed_out

        # Reuse mixed_out storage in-place for raw_out when BF16 contiguous (0 extra alloc!).
        if not return_mxfp8 and mixed_out is not None and mixed_out.is_contiguous():
            raw_out = mixed_out.view(tokens, heads, dv)
        else:
            raw_out = torch.empty(
                (tokens, heads, dv), dtype=torch.bfloat16, device=projection.device
            )
        if use_vsplit:
            sm_cnt = (
                int(torch.cuda.get_device_properties(projection.device).multi_processor_count)
                if torch.cuda.is_available()
                else SM103_GDP_DEFAULT_SM_COUNT
            )
            block_v = choose_gdp_decode_vsplit_block_v(batch, heads, dv, sm_count=sm_cnt)
        else:
            block_v = min(8, dv)
        _fused_gdp_decode_gate_norm_kernel[(batch, heads, triton.cdiv(dv, block_v))](
            convolved,
            gate,
            beta_raw,
            time_raw,
            neg_exp_a_log,
            gdp_dt_bias,
            gdp_norm,
            cache.temporal,
            slots_c,
            raw_out,
            is_arg,
            ir_arg,
            ck_arg,
            cv_arg,
            cd_arg,
            cb_arg,
            convolved.stride(0),
            gate.stride(0),
            beta_raw.stride(0),
            time_raw.stride(0),
            raw_out.stride(0),
            cache.temporal.stride(0),
            cache.temporal.stride(1),
            inter_ssm.stride(0) if inter_ssm is not None else 0,
            inter_ssm.stride(1) if inter_ssm is not None else 0,
            ck.stride(0) if ck is not None else 0,
            ck.stride(1) if ck is not None else 0,
            cv.stride(0) if cv is not None else 0,
            cv.stride(1) if cv is not None else 0,
            cd.stride(0) if cd is not None else 0,
            cd.stride(1) if cd is not None else 0,
            cb.stride(0) if cb is not None else 0,
            cb.stride(1) if cb is not None else 0,
            float(g_clamp_value),
            float(gdp_eps),
            TOKENS=width,
            M=m,
            H=heads,
            DK=dk,
            DV=dv,
            BLOCK_V=block_v,
            FUSE_POST_NORM=False,
            COMPACT_VERIFY=use_compact_verify,
            num_warps=4,
        )
        return gdp_post_gate_rmsnorm(
            raw_out,
            gate,
            gdp_norm,
            gdp_eps,
            heads=heads,
            dv=dv,
            mixed_out=mixed_out,
        )

    # Exact CPU reference path.
    v, k, q = convolved.split((m * heads * dv, m * heads * dk, heads * dk), dim=-1)
    v = v.reshape(tokens, m, heads, dv)
    k = k.reshape(tokens, m, heads, dk)
    q = q.reshape(tokens, heads, dk)
    log_decay = (neg_exp_a_log * F.softplus(time_raw.float() + gdp_dt_bias.float())).clamp_min(
        -float(g_clamp_value)
    )
    decay = log_decay.exp()
    beta = torch.sigmoid(beta_raw.float()).reshape(tokens, m, heads)
    out = torch.empty((tokens, heads, dv), dtype=projection.dtype, device=projection.device)
    scale = dk**-0.5
    for req, slot in enumerate(slots.tolist()):
        state = (
            cache.temporal[slot].float().clone()
            if slot >= 0
            else torch.zeros_like(cache.temporal[0], dtype=torch.float32)
        )
        row = int(inter_rows[req]) if (width > 1 and inter_rows is not None) else -1
        for step in range(width):
            tok = req * width + step
            state = state * decay[tok][:, None, None]
            if slot >= 0 and use_compact_verify and row >= 0:
                assert ck is not None and cv is not None and cd is not None and cb is not None
                cd[row, step] = decay[tok]
                ck[row, step] = k[tok].to(ck.dtype)
                cv[row, step] = v[tok].to(cv.dtype)
                cb[row, step] = beta[tok]
            for j in range(m):
                key = k[tok, j].float()
                key = key * torch.rsqrt(key.square().sum(dim=-1, keepdim=True) + 1e-6)
                upd = (v[tok, j].float() - (state * key[:, None, :]).sum(dim=-1)) * beta[tok, j][
                    :, None
                ]
                state = state + upd[:, :, None] * key[:, None, :]
            if slot >= 0:
                if width > 1:
                    if not use_compact_verify and row >= 0:
                        assert inter_ssm is not None
                        inter_ssm[row, step] = state
                else:
                    cache.temporal[slot] = state
            query = q[tok].float()
            query = query * torch.rsqrt(query.square().sum(dim=-1, keepdim=True) + 1e-6) * scale
            out[tok] = (state * query[:, None, :]).sum(dim=-1).to(out.dtype)
    return gdp_post_gate_rmsnorm(
        out,
        gate,
        gdp_norm,
        gdp_eps,
        heads=heads,
        dv=dv,
        mixed_out=mixed_out,
    )


def gdp_decode_vsplit_ref(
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
    intermediate_rows: torch.Tensor | None = None,
    block_v: int | None = None,
    mixed_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact CPU tile-by-tile simulation of ``_fused_gdp_conv_decode_vsplit_kernel`` + post-norm.

    Exercises the exact disjoint V-tile partitioning (``BLOCK_V=8`` / ``16``), read-only
    ``conv_pool`` + ``proj`` 3-tap window reconstruction, ``tile == 0`` K/Q/decay/beta ownership,
    and per-tile V/SSM/raw_out ownership so CPU unit tests verify exact FP32 numerical parity
    (``max_abs <= 1e-4``) and conv/compact-verify buffer invariants against the baseline oracle.
    """
    batch = int(slots.shape[0])
    tokens = batch * width
    v_dim = heads * dv
    conv_dim = m * heads * dv + m * heads * dk + heads * dk
    if mixed_out is None:
        mixed_out = torch.empty((tokens, v_dim), dtype=projection.dtype, device=projection.device)
    if tokens == 0:
        return mixed_out

    bv = int(block_v) if block_v is not None else choose_gdp_decode_vsplit_block_v(batch, heads, dv)
    use_compact_verify = width > 1 and _has_compact_verify_buffers(cache)
    inter_ssm = None if use_compact_verify else (cache.intermediate_ssm if width > 1 else None)
    inter_conv = cache.intermediate_conv_window if width > 1 else None
    inter_rows = intermediate_rows if width > 1 else None
    ck = cache.compact_verify_k if use_compact_verify else None
    cv = cache.compact_verify_v if use_compact_verify else None
    cd = cache.compact_verify_decay if use_compact_verify else None
    cb = cache.compact_verify_beta if use_compact_verify else None

    gate_view = projection[:, :v_dim]
    raw_all = projection[:, v_dim : v_dim + conv_dim]
    beta_all = projection[:, v_dim + conv_dim : v_dim + conv_dim + m * heads]
    time_all = projection[:, v_dim + conv_dim + m * heads : v_dim + conv_dim + (m + 1) * heads]
    raw_out = torch.empty((tokens, heads, dv), dtype=projection.dtype, device=projection.device)

    v_sec = 0
    k_sec = m * heads * dv
    q_sec = m * heads * (dv + dk)
    q_scale = dk**-0.5
    w_f = gdp_conv_w.float()
    neg_a_f = neg_exp_a_log.float()
    dt_b_f = gdp_dt_bias.float()
    num_v_tiles = (dv + bv - 1) // bv

    # Snapshot initial conv_pool for width == 1 simulation (on CUDA width == 1 uses verify_conv first).
    init_conv_pool = cache.conv.clone()

    for seq in range(batch):
        slot = int(slots[seq].item())
        live_seq = slot >= 0
        inter_row = int(inter_rows[seq].item()) if (width > 1 and inter_rows is not None) else -1
        live_inter_seq = live_seq and inter_row >= 0
        for head in range(heads):
            for tile in range(num_v_tiles):
                v_lo = tile * bv
                v_hi = min(v_lo + bv, dv)
                state = (
                    cache.temporal[slot, head, v_lo:v_hi, :].float().clone()
                    if live_seq
                    else torch.zeros(
                        (v_hi - v_lo, dk), dtype=torch.float32, device=projection.device
                    )
                )
                q_ch_lo = q_sec + head * dk
                q_ch_hi = q_ch_lo + dk
                if live_seq:
                    qh0 = init_conv_pool[slot, q_ch_lo:q_ch_hi, 0].clone()
                    qh1 = init_conv_pool[slot, q_ch_lo:q_ch_hi, 1].clone()
                    qh2 = init_conv_pool[slot, q_ch_lo:q_ch_hi, 2].clone()
                else:
                    qh0 = torch.zeros(dk, dtype=projection.dtype, device=projection.device)
                    qh1 = torch.zeros_like(qh0)
                    qh2 = torch.zeros_like(qh0)

                for t in range(width):
                    tok = seq * width + t
                    sp_in = time_all[tok, head].float() + dt_b_f[head]
                    sp = torch.where(sp_in > 20.0, sp_in, torch.log1p(torch.exp(sp_in)))
                    decay_val = torch.exp(
                        torch.clamp(neg_a_f[head] * sp, min=-float(g_clamp_value))
                    )
                    state = state * decay_val
                    if width > 1 and use_compact_verify and tile == 0 and live_inter_seq:
                        assert cd is not None
                        cd[inter_row, t, head] = decay_val

                    for j in range(m):
                        k_lo = k_sec + (j * heads + head) * dk
                        k_hi = k_lo + dk
                        kx = raw_all[tok, k_lo:k_hi]
                        if t == 0:
                            kh0 = (
                                init_conv_pool[slot, k_lo:k_hi, 0]
                                if live_seq
                                else torch.zeros_like(kx)
                            )
                            kh1 = (
                                init_conv_pool[slot, k_lo:k_hi, 1]
                                if live_seq
                                else torch.zeros_like(kx)
                            )
                            kh2 = (
                                init_conv_pool[slot, k_lo:k_hi, 2]
                                if live_seq
                                else torch.zeros_like(kx)
                            )
                        elif t == 1:
                            kh0 = (
                                init_conv_pool[slot, k_lo:k_hi, 1]
                                if live_seq
                                else torch.zeros_like(kx)
                            )
                            kh1 = (
                                init_conv_pool[slot, k_lo:k_hi, 2]
                                if live_seq
                                else torch.zeros_like(kx)
                            )
                            kh2 = raw_all[seq * width + 0, k_lo:k_hi]
                        elif t == 2:
                            kh0 = (
                                init_conv_pool[slot, k_lo:k_hi, 2]
                                if live_seq
                                else torch.zeros_like(kx)
                            )
                            kh1 = raw_all[seq * width + 0, k_lo:k_hi]
                            kh2 = raw_all[seq * width + 1, k_lo:k_hi]
                        else:
                            kh0 = raw_all[seq * width + t - 3, k_lo:k_hi]
                            kh1 = raw_all[seq * width + t - 2, k_lo:k_hi]
                            kh2 = raw_all[seq * width + t - 1, k_lo:k_hi]
                        k_acc = (
                            kh0.float() * w_f[k_lo:k_hi, 0]
                            + kh1.float() * w_f[k_lo:k_hi, 1]
                            + kh2.float() * w_f[k_lo:k_hi, 2]
                            + kx.float() * w_f[k_lo:k_hi, 3]
                        )
                        if tile == 0:
                            if width > 1 and live_inter_seq and inter_conv is not None:
                                inter_conv[inter_row, t, k_lo:k_hi, 0] = kh1
                                inter_conv[inter_row, t, k_lo:k_hi, 1] = kh2
                                inter_conv[inter_row, t, k_lo:k_hi, 2] = kx
                            elif width == 1 and live_seq:
                                cache.conv[slot, k_lo:k_hi, 0] = kh1
                                cache.conv[slot, k_lo:k_hi, 1] = kh2
                                cache.conv[slot, k_lo:k_hi, 2] = kx
                        key_bf16 = F.silu(k_acc).to(projection.dtype) if live_seq else kx
                        key = key_bf16.float()
                        key = key * torch.rsqrt(key.square().sum() + 1e-6)

                        v_ch_lo = v_sec + (j * heads + head) * dv + v_lo
                        v_ch_hi = v_sec + (j * heads + head) * dv + v_hi
                        vx = raw_all[tok, v_ch_lo:v_ch_hi]
                        if t == 0:
                            vh0 = (
                                init_conv_pool[slot, v_ch_lo:v_ch_hi, 0]
                                if live_seq
                                else torch.zeros_like(vx)
                            )
                            vh1 = (
                                init_conv_pool[slot, v_ch_lo:v_ch_hi, 1]
                                if live_seq
                                else torch.zeros_like(vx)
                            )
                            vh2 = (
                                init_conv_pool[slot, v_ch_lo:v_ch_hi, 2]
                                if live_seq
                                else torch.zeros_like(vx)
                            )
                        elif t == 1:
                            vh0 = (
                                init_conv_pool[slot, v_ch_lo:v_ch_hi, 1]
                                if live_seq
                                else torch.zeros_like(vx)
                            )
                            vh1 = (
                                init_conv_pool[slot, v_ch_lo:v_ch_hi, 2]
                                if live_seq
                                else torch.zeros_like(vx)
                            )
                            vh2 = raw_all[seq * width + 0, v_ch_lo:v_ch_hi]
                        elif t == 2:
                            vh0 = (
                                init_conv_pool[slot, v_ch_lo:v_ch_hi, 2]
                                if live_seq
                                else torch.zeros_like(vx)
                            )
                            vh1 = raw_all[seq * width + 0, v_ch_lo:v_ch_hi]
                            vh2 = raw_all[seq * width + 1, v_ch_lo:v_ch_hi]
                        else:
                            vh0 = raw_all[seq * width + t - 3, v_ch_lo:v_ch_hi]
                            vh1 = raw_all[seq * width + t - 2, v_ch_lo:v_ch_hi]
                            vh2 = raw_all[seq * width + t - 1, v_ch_lo:v_ch_hi]
                        v_acc = (
                            vh0.float() * w_f[v_ch_lo:v_ch_hi, 0]
                            + vh1.float() * w_f[v_ch_lo:v_ch_hi, 1]
                            + vh2.float() * w_f[v_ch_lo:v_ch_hi, 2]
                            + vx.float() * w_f[v_ch_lo:v_ch_hi, 3]
                        )
                        if width > 1 and live_inter_seq and inter_conv is not None:
                            inter_conv[inter_row, t, v_ch_lo:v_ch_hi, 0] = vh1
                            inter_conv[inter_row, t, v_ch_lo:v_ch_hi, 1] = vh2
                            inter_conv[inter_row, t, v_ch_lo:v_ch_hi, 2] = vx
                        elif width == 1 and live_seq:
                            cache.conv[slot, v_ch_lo:v_ch_hi, 0] = vh1
                            cache.conv[slot, v_ch_lo:v_ch_hi, 1] = vh2
                            cache.conv[slot, v_ch_lo:v_ch_hi, 2] = vx
                        val_bf16 = F.silu(v_acc).to(projection.dtype) if live_seq else vx
                        val = val_bf16.float()

                        beta_j = torch.sigmoid(beta_all[tok, j * heads + head].float())
                        if width > 1 and use_compact_verify and live_inter_seq:
                            assert ck is not None and cv is not None and cb is not None
                            if tile == 0:
                                ck[inter_row, t, j, head] = key_bf16.to(ck.dtype)
                                cb[inter_row, t, j, head] = beta_j
                            cv[inter_row, t, j, head, v_lo:v_hi] = val_bf16.to(cv.dtype)

                        delta = (val - (state * key[None, :]).sum(dim=-1)) * beta_j
                        state = state + delta[:, None] * key[None, :]

                    if width > 1:
                        if not use_compact_verify and live_inter_seq:
                            assert inter_ssm is not None
                            inter_ssm[inter_row, t, head, v_lo:v_hi, :] = state
                    elif live_seq:
                        cache.temporal[slot, head, v_lo:v_hi, :] = state

                    qx = raw_all[tok, q_ch_lo:q_ch_hi]
                    q_acc = (
                        qh0.float() * w_f[q_ch_lo:q_ch_hi, 0]
                        + qh1.float() * w_f[q_ch_lo:q_ch_hi, 1]
                        + qh2.float() * w_f[q_ch_lo:q_ch_hi, 2]
                        + qx.float() * w_f[q_ch_lo:q_ch_hi, 3]
                    )
                    qh0, qh1, qh2 = qh1, qh2, qx
                    if tile == 0:
                        if width > 1 and live_inter_seq and inter_conv is not None:
                            inter_conv[inter_row, t, q_ch_lo:q_ch_hi, 0] = qh0
                            inter_conv[inter_row, t, q_ch_lo:q_ch_hi, 1] = qh1
                            inter_conv[inter_row, t, q_ch_lo:q_ch_hi, 2] = qh2
                        elif width == 1 and live_seq:
                            cache.conv[slot, q_ch_lo:q_ch_hi, 0] = qh0
                            cache.conv[slot, q_ch_lo:q_ch_hi, 1] = qh1
                            cache.conv[slot, q_ch_lo:q_ch_hi, 2] = qh2
                    query = (F.silu(q_acc).to(projection.dtype) if live_seq else qx).float()
                    query = query * torch.rsqrt(query.square().sum() + 1e-6) * q_scale
                    raw_out[tok, head, v_lo:v_hi] = (
                        (state * query[None, :]).sum(dim=-1).to(raw_out.dtype)
                    )

    return gdp_post_gate_rmsnorm(
        raw_out,
        gate_view,
        gdp_norm,
        gdp_eps,
        heads=heads,
        dv=dv,
        mixed_out=mixed_out,
    )


__all__ = [
    "SM103_GDP_DEFAULT_SM_COUNT",
    "SM103_GDP_VSPLIT_MAX_BH",
    "GdpVerifyTrafficStats",
    "can_use_dep_gdp_decode_v4",
    "can_use_fused_gdp_decode",
    "can_use_gdp_promote_v3_tma",
    "choose_gdp_decode_vsplit_block_v",
    "compute_gdp_verify_traffic_bytes",
    "dep_gdp_decode_v4_enabled",
    "dep_gdp_decode_v4_mode",
    "dep_gdp_promote_v3_enabled",
    "fused_gdp_decode_step",
    "fused_gdp_verify_conv",
    "gdp_compact_verify_enabled",
    "gdp_decode_vsplit_enabled",
    "gdp_decode_vsplit_ref",
    "launch_sm103_dep_gdp_decode_v4",
    "launch_sm103_gdp_promote_v3_tma",
    "promote_gdp_compact_verify_states",
    "resolve_dep_gdp_v4_variant",
    "warmup_sm103_dep_gdp_decode_v4",
    "warmup_sm103_gdp_promote_v3_tma",
]
