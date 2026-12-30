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
"""SM103 chunkwise FlashInfer GDN prefill for Mistral 5 Flash (M=3, K=128, V=64->128 pad).

Replaces sequential 1-warp ``fused_recurrent`` prefill (~55-75% of prefill chunk time) with:
  1. 1-launch fused Triton ``gdp_prefill_pack_qkvgb_pad128`` (L2-norm Q once before 3x expand,
     L2-norm K across M=3 substeps, zero-pad V from 64->128, linear-domain alpha=[exp(log_g),1,1],
     sigmoid beta — reading non-contiguous slices of ``projection`` directly).
  2. 1-launch ``int64``-strided ``gather_carried_states_pad128`` respecting ``resumed`` mask
     (zeroing fresh slots and V-rows 64..127 without reading stale pool rows).
  3. Public ``flashinfer.chunk_gated_delta_rule`` with ``V=64->128`` zero-padding,
     ``use_cp="auto"``, ``use_qk_l2norm_in_kernel=False``, and step-hoisted ``bounds_3x_i32`` /
     ``max_ctx_seqlen_3x`` / ``cu_seqlens_3x_cpu`` (NEVER calling ``chunk_gated_delta_rule_sm100``
     directly with V=64 and NEVER using Triton ``fla/chunk.py``).
  4. 1-launch ``int64``-strided ``scatter_final_states_unpad64``.
  5. 1-launch fused ``gdp_post_gate_rmsnorm`` reading ``out_pad[3*t + 2, h, 0..63]`` directly
     with ``gate[t, h, 0..63]`` and ``gdp_norm[h, 0..63]`` to produce ``mixed [T, H*64]`` BF16.

CPU and tiny context chunks (``T_ctx <= MIN_CHUNK_PREFILL_TOKENS``, default 4) keep the exact
recurrent path.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import functional as F

try:
    from ...ctx_eager_opt import get_ctx_scratch_buffer as _get_ctx_scratch_buffer
except ImportError:  # pragma: no cover - standalone module unit tests

    def _get_ctx_scratch_buffer(
        slot: str,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        del slot
        return torch.empty(shape, dtype=dtype, device=device)


if TYPE_CHECKING:
    from ...cache_manager import MidchunkSnapshotPlan

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

#: Minimum context token count to dispatch chunkwise FlashInfer GDN prefill.
#: Tiny chunks (<= 4 tokens) keep ``_gdp_prefill_recurrence`` to avoid pad/gather overhead.
MIN_CHUNK_PREFILL_TOKENS = 4

_STATE_IO_BLOCK = 4096
_CONV_SNAPSHOT_BLOCK = 256
_PAD_HEAD_DIM = 128
_L2_EPS = 1e-6


#: Environment toggle for single-pass FlashInfer native checkpointing (default OFF = "0").
#: Live GB300 Run ``1ef05546`` showed single-pass FlashInfer checkpointing regresses +20 ms/40L
#: vs 16-wave on 16K prefill (162.1 vs 141.8 ms H=40, 104.2 vs 83.6 ms H=10). Keep OFF by default
#: (using fast 16-wave + 10x batched state-slot copy + 6-tensor 16B alignment guard) and opt-in =1.

#: SM103 P0 CTX Prefill SOL Track #3 environment toggle for native ``DV=64`` SM103 CuTe-DSL
#: chunked GDP/GDN prefill (zero ``V=64->128`` & state padding, 2-stage ``tcgen05`` + TMA + TMEM
#: WY + V-split recurrence & output with single-pass 1,024-token snapshots). Default ON (``"1"``)
#: on this feature branch; set ``sm103_gdp_prefill`` for instant rollback to
#: padded FlashInfer ``chunk_gated_delta_rule``.

#: SM103 environment toggle for legacy 4-stage Triton native ``DV=64`` chunkwise GDP prefill.
#: Default OFF (``"0"``); superseded by ``sm103_gdp_prefill``.


def _chunk_prefill_enabled() -> bool:
    return True


def sm103_gdp_cutedsl_dv64_enabled() -> bool:
    """Return True (native DV=64 CuTe-DSL GDP prefill is enabled on SM103)."""
    return True


def can_use_flashinfer_chunk_prefill(
    convolved: torch.Tensor,
    *,
    num_tokens: int,
    m: int,
    dk: int,
    dv: int,
) -> bool:
    """Whether this GDP prefill call qualifies for FlashInfer SM103 ``V=64->128`` chunk prefill."""
    return (
        _HAS_TRITON
        and _chunk_prefill_enabled()
        and convolved.is_cuda
        and convolved.dtype == torch.bfloat16
        and num_tokens > MIN_CHUNK_PREFILL_TOKENS
        and m == 3
        and dk == 128
        and dv == 64
    )


if _HAS_TRITON:

    @triton.jit
    def _gdp_prefill_pack_qkvgb_pad128_kernel(
        conv_ptr,
        beta_ptr,
        time_ptr,
        neg_exp_a_log_ptr,
        dt_bias_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        alpha_out_ptr,
        beta_out_ptr,
        stride_ct,
        stride_bt,
        stride_tt,
        g_clamp_value,
        H: tl.constexpr,
    ):
        """Pack one ``(t, h)`` token-head triple into FlashInfer ``[3*T, H, 128]`` layout."""
        t = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)

        k_offs = tl.arange(0, 128)
        v_offs = tl.arange(0, 64)
        zeros_128 = tl.zeros([128], dtype=tl.bfloat16)
        zeros_64 = tl.zeros([64], dtype=tl.bfloat16)

        conv_row = conv_ptr + t * stride_ct
        # convolved channel layout: [V (3*H*64) | K (3*H*128) | Q (H*128)]
        v_section_base = 0
        k_section_base = 3 * H * 64
        q_section_base = 3 * H * (64 + 128)

        # Output base for substeps 3*t + j (contiguous [3*T, H, 128] and [3*T, H]).
        sub0 = t * 3

        # ---- Q: substeps 0, 1 are exact zero; substep 2 is L2-normalized q[t, h, 0..127]. ----
        q_row0 = q_out_ptr + (sub0 * H + h) * 128
        q_row1 = q_out_ptr + ((sub0 + 1) * H + h) * 128
        q_row2 = q_out_ptr + ((sub0 + 2) * H + h) * 128
        tl.store(q_row0 + k_offs, zeros_128)
        tl.store(q_row1 + k_offs, zeros_128)

        q_raw = tl.load(conv_row + q_section_base + h * 128 + k_offs).to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + 1e-6)
        tl.store(q_row2 + k_offs, (q_raw * q_inv).to(tl.bfloat16))

        # ---- K (L2-normalized), V (64->128 zero-padded), and beta (sigmoid) for j = 0, 1, 2. ----
        beta_row = beta_ptr + t * stride_bt
        for j in tl.static_range(3):
            sub_h = (sub0 + j) * H + h

            k_src = conv_row + k_section_base + (j * H + h) * 128
            k_raw = tl.load(k_src + k_offs).to(tl.float32)
            k_inv = tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + 1e-6)
            tl.store(k_out_ptr + sub_h * 128 + k_offs, (k_raw * k_inv).to(tl.bfloat16))

            v_src = conv_row + v_section_base + (j * H + h) * 64
            v_val = tl.load(v_src + v_offs)
            v_dst = v_out_ptr + sub_h * 128
            tl.store(v_dst + v_offs, v_val)
            tl.store(v_dst + 64 + v_offs, zeros_64)

            b_raw = tl.load(beta_row + j * H + h).to(tl.float32)
            tl.store(beta_out_ptr + sub_h, tl.sigmoid(b_raw))

        # ---- Alpha (linear domain): substep 0 = exp(log_g), substeps 1, 2 = 1.0. ----
        time_val = tl.load(time_ptr + t * stride_tt + h).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + h).to(tl.float32)
        neg_exp_a = tl.load(neg_exp_a_log_ptr + h).to(tl.float32)
        sp_in = time_val + dt_bias
        # Match F.softplus default threshold=20.0 to avoid exp overflow.
        sp = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
        log_g = tl.maximum(neg_exp_a * sp, -g_clamp_value)
        one = tl.zeros([], dtype=tl.float32) + 1.0
        tl.store(alpha_out_ptr + (sub0 * H + h), tl.exp(log_g))
        tl.store(alpha_out_ptr + ((sub0 + 1) * H + h), one)
        tl.store(alpha_out_ptr + ((sub0 + 2) * H + h), one)

    @triton.jit(do_not_specialize_on_alignment=["slot_ptr", "resumed_ptr"])
    def _gather_carried_states_pad128_kernel(
        pool_ptr,
        dst_ptr,
        slot_ptr,
        resumed_ptr,
        stride_ps,
        stride_ph,
        stride_pv,
        stride_pk,
        H: tl.constexpr,
        DV: tl.constexpr,
        DK: tl.constexpr,
        PAD_V: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Gather ``pool[slots[n]]`` into ``[N, H, PAD_V=128, DK=128]`` FP32 with ``resumed`` mask.

        Rows with ``v_row >= DV``, ``resumed[n] == 0``, or ``slot < 0`` receive exact ``+0.0``
        without reading stale pool slots. Uses ``int64`` slot arithmetic for coalesced V2 pools.
        """
        n = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        plane = PAD_V * DK
        i = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
        in_plane = i < plane
        v_row = i // DK
        k_col = i % DK
        dst = dst_ptr + (n * H + h) * plane + i

        has_init = tl.load(resumed_ptr + n) != 0
        slot = tl.load(slot_ptr + n).to(tl.int64)
        if has_init & (slot >= 0):
            valid_src = in_plane & (v_row < DV)
            src = (
                pool_ptr
                + slot * stride_ps
                + h * stride_ph
                + v_row.to(tl.int64) * stride_pv
                + k_col.to(tl.int64) * stride_pk
            )
            vals = tl.load(src, mask=valid_src, other=0.0).to(tl.float32)
            tl.store(dst, vals, mask=in_plane)
        else:
            tl.store(dst, tl.zeros([BLOCK], dtype=tl.float32), mask=in_plane)

    @triton.jit(do_not_specialize_on_alignment=["slot_ptr"])
    def _scatter_final_states_unpad64_kernel(
        src_ptr,
        pool_ptr,
        slot_ptr,
        stride_ps,
        stride_ph,
        stride_pv,
        stride_pk,
        H: tl.constexpr,
        DV: tl.constexpr,
        DK: tl.constexpr,
        PAD_V: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Scatter ``src[n, h, 0:DV, 0:DK]`` from ``[N, H, PAD_V, DK]`` into ``pool[slots[n]]``."""
        n = tl.program_id(0).to(tl.int64)
        slot = tl.load(slot_ptr + n).to(tl.int64)
        if slot >= 0:
            h = tl.program_id(1).to(tl.int64)
            i = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
            valid = i < (DV * DK)
            v_row = i // DK
            k_col = i % DK
            src = src_ptr + (n * H + h) * (PAD_V * DK) + v_row * DK + k_col
            dst = (
                pool_ptr
                + slot * stride_ps
                + h * stride_ph
                + v_row.to(tl.int64) * stride_pv
                + k_col.to(tl.int64) * stride_pk
            )
            vals = tl.load(src, mask=valid, other=0.0).to(pool_ptr.dtype.element_ty)
            tl.store(dst, vals, mask=valid)

    @triton.jit
    def _gdp_post_gate_rmsnorm_kernel(
        out_ptr,
        gate_ptr,
        norm_w_ptr,
        mixed_ptr,
        stride_ot,
        stride_oh,
        stride_gt,
        stride_mt,
        substep_offset,
        eps,
        H: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Fused substep-2 extract + V-unpad + ``silu(gate) * out`` + per-head RMSNorm."""
        t = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        v = tl.arange(0, BLOCK_V)
        mask = v < DV

        o = tl.load(
            out_ptr + (substep_offset + t * stride_ot + h * stride_oh + v),
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        g = tl.load(gate_ptr + t * stride_gt + h * DV + v, mask=mask, other=0.0).to(tl.float32)
        gated = o * (g * tl.sigmoid(g))
        gated = tl.where(mask, gated, 0.0)
        inv_rms = tl.rsqrt(tl.sum(gated * gated, axis=0) * (1.0 / DV) + eps)
        w = tl.load(norm_w_ptr + h * DV + v, mask=mask, other=0.0).to(tl.float32)
        res = (gated * inv_rms * w).to(tl.bfloat16)
        tl.store(mixed_ptr + t * stride_mt + h * DV + v, res, mask=mask)

    @triton.jit(
        do_not_specialize_on_alignment=[
            "req_idx_ptr",
            "seq_start_ptr",
            "local_off_ptr",
            "snap_slot_ptr",
            "live_slot_ptr",
            "resumed_ptr",
        ]
    )
    def _save_midchunk_conv_snapshots_kernel(
        raw_ptr,
        conv_pool_ptr,
        req_idx_ptr,
        seq_start_ptr,
        local_off_ptr,
        snap_slot_ptr,
        live_slot_ptr,
        resumed_ptr,
        stride_rt,
        stride_rc,
        stride_ps,
        stride_pc,
        stride_pw,
        C: tl.constexpr,
        W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Copy each interior snapshot's causal-conv history window ``[off - W : off]`` in 1 launch.

        For ``off >= W`` reads ``raw[seq_start + off - W + w, c]`` directly for ``w in 0..W-1``.
        For ``off < W`` (short prefix offset), taps ``w < W - off`` carry from ``conv_pool[live_slot]``
        when ``resumed[req_idx] != 0`` and ``live_slot >= 0``, else exact ``0``.
        Skips any snapshot entry with ``snap_slot < 0``. Uses ``int64`` pool strides for V2 pools.
        """
        s_idx = tl.program_id(0).to(tl.int64)
        snap_slot = tl.load(snap_slot_ptr + s_idx).to(tl.int64)
        if snap_slot >= 0:
            c_offs = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C

            req_idx = tl.load(req_idx_ptr + s_idx).to(tl.int64)
            seq_start = tl.load(seq_start_ptr + s_idx).to(tl.int64)
            local_off = tl.load(local_off_ptr + s_idx).to(tl.int64)
            live_slot = tl.load(live_slot_ptr + req_idx).to(tl.int64)
            has_init = tl.load(resumed_ptr + req_idx) != 0

            # All index multiplicands (`snap_slot`, `live_slot`, `c_offs`, `seq_start`, `local_off`)
            # are int64 tensors, so multiplying by any runtime int32/int64 or constexpr(1) stride
            # promotes cleanly to int64 without calling `.to()` on a Triton-specialized Python int!
            dst_base = conv_pool_ptr + snap_slot * stride_ps + c_offs * stride_pc
            live_base = conv_pool_ptr + live_slot * stride_ps + c_offs * stride_pc

            for w in tl.static_range(W):
                # Rel position inside this request's chunk for history tap w:
                # tap W-1 is raw[seq_start + local_off - 1], tap 0 is raw[seq_start + local_off - W].
                rel_t = local_off - W + w
                if rel_t >= 0:
                    src_ptr = raw_ptr + (seq_start + rel_t) * stride_rt + c_offs * stride_rc
                    val = tl.load(src_ptr, mask=c_mask, other=0.0).to(
                        conv_pool_ptr.dtype.element_ty
                    )
                else:
                    # rel_t in [-W+1, -1]: pull from old history tap (W + rel_t) = local_off + w.
                    if has_init & (live_slot >= 0):
                        old_w = local_off + w
                        val = tl.load(live_base + old_w * stride_pw, mask=c_mask, other=0.0).to(
                            conv_pool_ptr.dtype.element_ty
                        )
                    else:
                        val = tl.zeros([BLOCK_C], dtype=conv_pool_ptr.dtype.element_ty)
                w_i64 = tl.zeros([], dtype=tl.int64) + w
                tl.store(dst_base + w_i64 * stride_pw, val, mask=c_mask)


def gdp_prefill_pack_qkvgb_pad128(
    convolved: torch.Tensor,
    beta_raw: torch.Tensor,
    time_raw: torch.Tensor,
    neg_exp_a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    g_clamp_value: float,
    heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``M=3, K=128, V=64`` GDP prefill inputs into FlashInfer ``V=128`` padded tensors.

    Returns ``(q_pack, k_pack, v_pack, alpha_pack, beta_pack)`` with shapes:
      - ``q_pack``: ``[3*T, H, 128]`` BF16 (L2-normalized at ``j=2``, zeros at ``j=0, 1``)
      - ``k_pack``: ``[3*T, H, 128]`` BF16 (L2-normalized for all ``j=0, 1, 2``)
      - ``v_pack``: ``[3*T, H, 128]`` BF16 (``v`` in ``0..63``, zeros in ``64..127``)
      - ``alpha_pack``: ``[3*T, H]`` FP32 (linear domain: ``exp(log_g)`` at ``j=0``, ``1.0`` at ``j=1, 2``)
      - ``beta_pack``: ``[3*T, H]`` FP32 (``sigmoid(beta_raw)``)
    """
    tokens = convolved.shape[0]
    device = convolved.device
    if _HAS_TRITON and convolved.is_cuda and convolved.dtype == torch.bfloat16:
        q_pack = _get_ctx_scratch_buffer(
            "gdp_q_pack", (3 * tokens, heads, 128), dtype=torch.bfloat16, device=device
        )
        k_pack = _get_ctx_scratch_buffer(
            "gdp_k_pack", (3 * tokens, heads, 128), dtype=torch.bfloat16, device=device
        )
        v_pack = _get_ctx_scratch_buffer(
            "gdp_v_pack", (3 * tokens, heads, 128), dtype=torch.bfloat16, device=device
        )
        alpha_pack = _get_ctx_scratch_buffer(
            "gdp_alpha_pack", (3 * tokens, heads), dtype=torch.float32, device=device
        )
        beta_pack = _get_ctx_scratch_buffer(
            "gdp_beta_pack", (3 * tokens, heads), dtype=torch.float32, device=device
        )
        if tokens > 0:
            _gdp_prefill_pack_qkvgb_pad128_kernel[(tokens, heads)](
                convolved,
                beta_raw,
                time_raw,
                neg_exp_a_log,
                dt_bias,
                q_pack,
                k_pack,
                v_pack,
                alpha_pack,
                beta_pack,
                convolved.stride(0),
                beta_raw.stride(0),
                time_raw.stride(0),
                float(g_clamp_value),
                H=heads,
                num_warps=4,
            )
        return q_pack, k_pack, v_pack, alpha_pack, beta_pack

    # Reference fallback for CPU tests.
    v_raw, k_raw, q_raw = convolved.split((3 * heads * 64, 3 * heads * 128, heads * 128), dim=-1)
    v_raw = v_raw.reshape(tokens, 3, heads, 64)
    k_raw = k_raw.reshape(tokens, 3, heads, 128)
    q_raw = q_raw.reshape(tokens, heads, 128)

    q_f = q_raw.float()
    q_norm = (q_f * torch.rsqrt(q_f.square().sum(dim=-1, keepdim=True) + _L2_EPS)).to(
        convolved.dtype
    )
    q_pack = torch.zeros((tokens, 3, heads, 128), dtype=convolved.dtype, device=device)
    q_pack[:, 2] = q_norm
    q_pack = q_pack.reshape(3 * tokens, heads, 128).contiguous()

    k_f = k_raw.float()
    k_pack = (
        (k_f * torch.rsqrt(k_f.square().sum(dim=-1, keepdim=True) + _L2_EPS))
        .to(convolved.dtype)
        .reshape(3 * tokens, heads, 128)
        .contiguous()
    )

    v_pack = torch.zeros((tokens, 3, heads, 128), dtype=convolved.dtype, device=device)
    v_pack[..., :64] = v_raw
    v_pack = v_pack.reshape(3 * tokens, heads, 128).contiguous()

    log_decay = (neg_exp_a_log * F.softplus(time_raw.float() + dt_bias.float())).clamp_min(
        -float(g_clamp_value)
    )
    alpha_pack = torch.ones((tokens, 3, heads), dtype=torch.float32, device=device)
    alpha_pack[:, 0] = log_decay.exp()
    alpha_pack = alpha_pack.reshape(3 * tokens, heads).contiguous()

    beta_pack = torch.sigmoid(beta_raw.float()).reshape(3 * tokens, heads).contiguous()
    return q_pack, k_pack, v_pack, alpha_pack, beta_pack


def gather_carried_states_pad128(
    pool: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    *,
    pad_v: int = _PAD_HEAD_DIM,
) -> torch.Tensor:
    """Gather carried FP32 states ``[N, H, DV, DK]`` into ``[N, H, pad_v, DK]`` with ``resumed`` mask."""
    num_seqs = int(slots.shape[0])
    _, heads, dv, dk = pool.shape
    out = torch.empty((num_seqs, heads, pad_v, dk), dtype=torch.float32, device=pool.device)
    if num_seqs == 0:
        return out
    if _HAS_TRITON and pool.is_cuda:
        slots_c = slots if slots.is_contiguous() else slots.contiguous()
        resumed_c = resumed if resumed.is_contiguous() else resumed.contiguous()
        grid = (num_seqs, heads, triton.cdiv(pad_v * dk, _STATE_IO_BLOCK))
        _gather_carried_states_pad128_kernel[grid](
            pool,
            out,
            slots_c,
            resumed_c,
            pool.stride(0),
            pool.stride(1),
            pool.stride(2),
            pool.stride(3),
            H=heads,
            DV=dv,
            DK=dk,
            PAD_V=pad_v,
            BLOCK=_STATE_IO_BLOCK,
            num_warps=4,
        )
        return out

    out.zero_()
    for n, (slot, has_init) in enumerate(zip(slots.tolist(), resumed.tolist())):
        if has_init and slot >= 0:
            out[n, :, :dv, :] = pool[slot].float()
    return out


def scatter_final_states_unpad64(
    final_pad: torch.Tensor,
    pool: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Scatter ``final_pad[n, :, :DV, :DK]`` back into ``pool[slots[n]]`` (skipping ``slot < 0``)."""
    num_seqs = int(slots.shape[0])
    if num_seqs == 0:
        return
    _, heads, dv, dk = pool.shape
    pad_v = final_pad.shape[2]
    if _HAS_TRITON and pool.is_cuda and final_pad.is_cuda:
        slots_c = slots if slots.is_contiguous() else slots.contiguous()
        grid = (num_seqs, heads, triton.cdiv(dv * dk, _STATE_IO_BLOCK))
        _scatter_final_states_unpad64_kernel[grid](
            final_pad,
            pool,
            slots_c,
            pool.stride(0),
            pool.stride(1),
            pool.stride(2),
            pool.stride(3),
            H=heads,
            DV=dv,
            DK=dk,
            PAD_V=pad_v,
            BLOCK=_STATE_IO_BLOCK,
            num_warps=4,
        )
        return

    for n, slot in enumerate(slots.tolist()):
        if slot >= 0:
            pool[slot] = final_pad[n, :, :dv, :].to(pool.dtype)


def gdp_post_gate_rmsnorm(
    out_tensor: torch.Tensor,
    gate: torch.Tensor,
    gdp_norm: torch.Tensor,
    eps: float,
    *,
    heads: int,
    dv: int,
    substep_stride_tokens: int = 1,
    substep_offset_tokens: int = 0,
    mixed_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fuse ``silu(gate) * out`` + per-head RMSNorm (+ optional substep-2/V-unpad extract).

    When ``substep_stride_tokens == 3`` and ``substep_offset_tokens == 2``, reads directly from
    FlashInfer's padded output ``[3*T, H, 128]`` at ``out_tensor[3*t + 2, h, 0:dv]`` without an
    intermediate slice or ``.contiguous()`` copy.
    """
    tokens = int(gate.shape[0])
    if mixed_out is None:
        mixed_out = torch.empty((tokens, heads * dv), dtype=gate.dtype, device=gate.device)
    if tokens == 0:
        return mixed_out

    if (
        _HAS_TRITON
        and out_tensor.is_cuda
        and gate.is_cuda
        and gate.dtype == torch.bfloat16
        and out_tensor.stride(-1) == 1
        and gate.stride(-1) == 1
        and gdp_norm.is_contiguous()
    ):
        block_v = max(16, triton.next_power_of_2(dv))
        stride_ot = out_tensor.stride(0) * substep_stride_tokens
        stride_oh = out_tensor.stride(1)
        substep_offset = out_tensor.stride(0) * substep_offset_tokens
        _gdp_post_gate_rmsnorm_kernel[(tokens, heads)](
            out_tensor,
            gate,
            gdp_norm,
            mixed_out,
            stride_ot,
            stride_oh,
            gate.stride(0),
            mixed_out.stride(0),
            substep_offset,
            float(eps),
            H=heads,
            DV=dv,
            BLOCK_V=block_v,
            num_warps=2 if block_v <= 64 else 4,
        )
        return mixed_out

    extracted = out_tensor[substep_offset_tokens::substep_stride_tokens, :, :dv]
    gated = extracted.float() * F.silu(gate.float().reshape(tokens, heads, dv))
    normalized = gated * torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + float(eps))
    res = (normalized.flatten(1) * gdp_norm.float()).to(gate.dtype)
    mixed_out.copy_(res)
    return mixed_out


def save_midchunk_conv_snapshots(
    raw: torch.Tensor,
    conv_pool: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    midchunk_plan: MidchunkSnapshotPlan | None,
) -> None:
    """Capture causal-conv history windows ``raw[off - W : off]`` for all interior snapshots.

    MUST be called BEFORE ``causal_conv_prefill`` overwrites ``conv_pool[live_slot]`` whenever
    any interior snapshot has ``local_tok_offset < W`` (for ``local_tok_offset >= W``, such as
    every 1,024-token periodic snapshot with ``W = 3``, calling before or after produces the
    identical result because ``raw`` is read-only).

    Uses a single Triton launch on CUDA with ``int64`` pool strides (handling coalesced V2
    pools safely) and skips any entry with ``snap_slot < 0``. Falls back cleanly to a pure
    PyTorch reference on CPU.
    """
    if midchunk_plan is None or midchunk_plan.num_snapshots == 0:
        return

    channels = int(conv_pool.shape[1])
    width = int(conv_pool.shape[2])
    num_snaps = midchunk_plan.num_snapshots
    device = raw.device

    if _HAS_TRITON and raw.is_cuda and conv_pool.is_cuda:
        req_idx_i32, seq_start_i32, local_off_i32, snap_slot_i32 = (
            midchunk_plan.get_conv_snapshot_tensors(device)
        )
        live_c = slots if slots.is_contiguous() else slots.contiguous()
        resumed_c = resumed if resumed.is_contiguous() else resumed.contiguous()
        grid = (num_snaps, triton.cdiv(channels, _CONV_SNAPSHOT_BLOCK))
        _save_midchunk_conv_snapshots_kernel[grid](
            raw,
            conv_pool,
            req_idx_i32,
            seq_start_i32,
            local_off_i32,
            snap_slot_i32,
            live_c,
            resumed_c,
            raw.stride(0),
            raw.stride(1),
            conv_pool.stride(0),
            conv_pool.stride(1),
            conv_pool.stride(2),
            C=channels,
            W=width,
            BLOCK_C=_CONV_SNAPSHOT_BLOCK,
            num_warps=4,
        )
        return

    # CPU / non-Triton reference path.
    live_list = slots.tolist()
    resumed_list = resumed.tolist()
    for req_idx, local_off, snap_slot in midchunk_plan.snapshots:
        if snap_slot < 0:
            continue
        seq_start = midchunk_plan.seq_starts[req_idx]
        if local_off >= width:
            window = raw[seq_start + local_off - width : seq_start + local_off, :channels].T
        else:
            live_slot = int(live_list[req_idx])
            has_init = bool(resumed_list[req_idx]) and live_slot >= 0
            prev_len = width - local_off
            if has_init:
                prev = conv_pool[live_slot, :channels, local_off:width]
            else:
                prev = conv_pool.new_zeros((channels, prev_len))
            cur = raw[seq_start : seq_start + local_off, :channels].T.to(conv_pool.dtype)
            window = torch.cat((prev, cur), dim=-1)
        conv_pool[snap_slot, :channels, :width].copy_(window.to(conv_pool.dtype))


def _run_gdn_segment_cpu_ref(
    q_seg: torch.Tensor,
    k_seg: torch.Tensor,
    v_seg: torch.Tensor,
    alpha_seg: torch.Tensor,
    beta_seg: torch.Tensor,
    init_state: torch.Tensor,
    cu_seqlens_3x: Sequence[int],
    *,
    scale: float,
    out_seg: torch.Tensor,
    final_state: torch.Tensor,
    state_checkpoints: torch.Tensor | None = None,
    checkpoint_cu_starts: Sequence[int] | None = None,
    checkpoint_every_n_tokens: int = 0,
) -> None:
    """Exact FP32 delta-rule recurrence matching packed FlashInfer GDN semantics (CPU fallback)."""
    # Inputs are already L2-normalized Q/K, linear-domain alpha, sigmoid beta, V padded to 128.
    num_seqs = len(cu_seqlens_3x) - 1
    for n in range(num_seqs):
        start = int(cu_seqlens_3x[n])
        end = int(cu_seqlens_3x[n + 1])
        state = init_state[n].float().clone()  # [H, PAD_V, DK]
        ckpt_cursor = int(checkpoint_cu_starts[n]) if checkpoint_cu_starts is not None else 0
        for local_idx, t in enumerate(range(start, end), start=1):
            k_t = k_seg[t].float()  # [H, DK]
            v_t = v_seg[t].float()  # [H, PAD_V]
            a_t = alpha_seg[t].float()  # [H]
            b_t = beta_seg[t].float()  # [H]
            q_t = q_seg[t].float() * scale  # [H, DK]
            state = state * a_t[:, None, None]
            proj = (state * k_t[:, None, :]).sum(dim=-1)  # [H, PAD_V]
            delta = (v_t - proj) * b_t[:, None]
            state = state + delta[:, :, None] * k_t[:, None, :]
            out_seg[t] = (state * q_t[:, None, :]).sum(dim=-1).to(out_seg.dtype)
            if (
                checkpoint_every_n_tokens > 0
                and state_checkpoints is not None
                and (local_idx % checkpoint_every_n_tokens) == 0
            ):
                state_checkpoints[ckpt_cursor] = state
                ckpt_cursor += 1
        final_state[n] = state


def _select_gdn_use_cp(heads: int, total_tokens: int) -> bool | str:
    """Choose FlashInfer GDN context-parallel mode for the given head count and max token length."""
    return False if (heads <= 16 and total_tokens <= 2048) else "auto"


def _invoke_gdn_chunk_backend(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    output: torch.Tensor,
    output_state: torch.Tensor,
    max_seqlen: int | None,
    cu_seqlens_cpu: Sequence[int] | None,
    state_checkpoints: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_cu_starts_cpu: Sequence[int] | None = None,
    gdn_fn: Any = None,
) -> None:
    """Invoke FlashInfer ``chunk_gated_delta_rule`` on CUDA or exact reference on CPU."""
    scale = 128**-0.5
    # `q` is packed 3x-expanded `[3 * total_tokens, H, 128]` for M=3 Householder substeps.
    # Evaluate CP threshold on per-sequence length (`max_seqlen // 3`) rather than summed
    # batch tokens so multi-request short-chunk waves (e.g. `[1024, 512, 1024]`) stay non-CP.
    total_tokens = int(q.shape[0]) // 3
    seq_tokens = (int(max_seqlen) // 3) if max_seqlen is not None else total_tokens
    heads = int(q.shape[1])
    # FlashInfer SM100/SM103 non-CP Blackwell kernel natively supports `checkpoint_every_n_tokens`;
    # disable CP when native checkpoints are requested so FlashInfer never emits a CP fallback warning.
    use_cp: bool | str = (
        False
        if checkpoint_every_n_tokens > 0
        else _select_gdn_use_cp(heads=heads, total_tokens=seq_tokens)
    )
    ckpt_kwargs: dict[str, Any] = {}
    if checkpoint_every_n_tokens > 0:
        ckpt_kwargs = {
            "state_checkpoints": state_checkpoints,
            "checkpoint_cu_starts": checkpoint_cu_starts,
            "checkpoint_every_n_tokens": int(checkpoint_every_n_tokens),
        }

    if gdn_fn is not None:
        gdn_fn(
            q=q,
            k=k,
            v=v,
            g=alpha,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=False,
            output=output,
            output_state=output_state,
            use_cp=use_cp,
            backend="auto",
            max_seqlen=max_seqlen,
            cu_seqlens_cpu=cu_seqlens_cpu,
            **ckpt_kwargs,
        )
        return

    if q.is_cuda:
        import flashinfer

        flashinfer.chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=alpha,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=False,
            output=output,
            output_state=output_state,
            use_cp=use_cp,
            backend="auto",
            max_seqlen=max_seqlen,
            cu_seqlens_cpu=cu_seqlens_cpu,
            **ckpt_kwargs,
        )
        return

    cu_list = list(cu_seqlens_cpu) if cu_seqlens_cpu is not None else cu_seqlens.tolist()
    ckpt_cu_list = (
        list(checkpoint_cu_starts_cpu)
        if checkpoint_cu_starts_cpu is not None
        else (checkpoint_cu_starts.tolist() if checkpoint_cu_starts is not None else None)
    )
    _run_gdn_segment_cpu_ref(
        q,
        k,
        v,
        alpha,
        beta,
        initial_state,
        cu_list,
        scale=scale,
        out_seg=output,
        final_state=output_state,
        state_checkpoints=state_checkpoints,
        checkpoint_cu_starts=ckpt_cu_list,
        checkpoint_every_n_tokens=int(checkpoint_every_n_tokens),
    )


def gdp_prefill_flashinfer_chunk(
    convolved: torch.Tensor,
    gate: torch.Tensor,
    beta_raw: torch.Tensor,
    time_raw: torch.Tensor,
    neg_exp_a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    gdp_norm: torch.Tensor,
    pool: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    bounds_3x_i32: torch.Tensor,
    *,
    heads: int,
    g_clamp_value: float,
    gdp_eps: float,
    max_ctx_seqlen_3x: int | None = None,
    cu_seqlens_3x_cpu: Sequence[int] | None = None,
    mixed_out: torch.Tensor | None = None,
    midchunk_plan: MidchunkSnapshotPlan | None = None,
    conv_raw: torch.Tensor | None = None,
    conv_pool: torch.Tensor | None = None,
    cutedsl_chunk_plan: Any = None,
    cutedsl_slots_i32: torch.Tensor | None = None,
    cutedsl_resumed_i32: torch.Tensor | None = None,
    _gdn_fn: Any = None,
) -> torch.Tensor:
    """Run SM103 chunkwise GDN prefill via public ``flashinfer.chunk_gated_delta_rule`` (V=64->128).

    When ``midchunk_plan`` is ``None`` (or has zero snapshots), executes the original single-call
    FlashInfer GDN path with zero extra overhead.

    When ``midchunk_plan`` contains interior snapshot points:
      1. Prefer calling ``save_midchunk_conv_snapshots(...)`` explicitly BEFORE
         ``causal_conv_prefill`` overwrites ``conv_pool[live_slot]`` in place. Passing
         ``conv_raw`` and ``conv_pool`` here is supported ONLY when every interior snapshot has
         ``local_tok_offset >= conv_pool.shape[2]`` (so ``conv_pool[live_slot]`` is never read);
         if any snapshot has ``local_tok_offset < W`` (which needs pre-chunk carried conv
         history), this function raises ``ValueError`` to prevent silently reading post-chunk
         overwritten ``conv_pool[live_slot]``.
      2. Packs ``(q_pack, k_pack, v_pack, alpha_pack, beta_pack)`` ONCE for the entire chunk.
      3. Steps across ``midchunk_plan.segments`` sequentially, feeding each wave's post-segment
         FP32 ``[N_active, H, 128, 128]`` state seamlessly into the next wave while scattering
         every interior snapshot's exact ``[H, 64, 128]`` state into ``pool[snap_slot]`` via
         ``scatter_final_states_unpad64`` and writing each sequence's final chunk state into
         ``pool[live_slot]``.
      4. Runs ``gdp_post_gate_rmsnorm`` ONCE across the full chunk output.

    Returns ``mixed [T_ctx, H * 64]`` BF16 ready for ``gdp_out`` GEMM and updates ``pool[slots]``
    (and every interior ``pool[snap_slot]``) in place. NEVER calls ``chunk_gated_delta_rule_sm100``
    directly with ``V=64``.
    """
    tokens = int(convolved.shape[0])
    num_ctx = int(slots.shape[0])
    device = convolved.device
    if tokens == 0:
        if mixed_out is not None:
            return mixed_out
        return convolved.new_empty((0, heads * 64))

    has_midchunk = midchunk_plan is not None and midchunk_plan.num_snapshots > 0
    if has_midchunk and ((conv_raw is None) != (conv_pool is None)):
        raise ValueError(
            "gdp_prefill_flashinfer_chunk requires both conv_raw and conv_pool when either is "
            "provided; prefer calling save_midchunk_conv_snapshots(...) before causal_conv_prefill."
        )
    if has_midchunk and conv_raw is not None and conv_pool is not None:
        assert midchunk_plan is not None
        conv_width = int(conv_pool.shape[2])
        short_snaps = [
            (r, off, slot)
            for r, off, slot in midchunk_plan.snapshots
            if slot >= 0 and off < conv_width
        ]
        if short_snaps:
            raise ValueError(
                "Unsafe mid-chunk conv snapshot order: gdp_prefill_flashinfer_chunk runs AFTER "
                "in-place causal_conv_prefill has already overwritten conv_pool[live_slot], but "
                f"interior snapshot(s) {short_snaps} have local_tok_offset < W={conv_width} and "
                "require pre-chunk conv_pool[live_slot] history. Call "
                "save_midchunk_conv_snapshots(raw, conv_pool, slots, resumed, midchunk_plan) "
                "BEFORE causal_conv_prefill and omit conv_raw/conv_pool here."
            )
        save_midchunk_conv_snapshots(conv_raw, conv_pool, slots, resumed, midchunk_plan)

    # SM103 P0 Track #3: Native DV=64 SM103 CuTe-DSL 2-stage tcgen05 + TMA + TMEM GDP prefill.
    # Eliminates V=64->128 & state padding and multi-wave 1K snapshot splits on Blackwell CUDA.
    # Precedence: explicit legacy Triton override (`sm103_gdp_prefill`) still wins
    # if requested; otherwise CuTe-DSL dispatches on SM100/SM103 CUDA when enabled (default ON),
    # falling back seamlessly to padded FlashInfer for non-BT-aligned snapshots or `=0` toggle.
    if _gdn_fn is None and sm103_gdp_cutedsl_dv64_enabled() and convolved.is_cuda:
        from .gdp_prefill_cutedsl_dv64 import (
            can_use_sm103_gdp_cutedsl_dv64,
            run_gdp_prefill_cutedsl_dv64,
        )

        if can_use_sm103_gdp_cutedsl_dv64(
            convolved,
            gate,
            gdp_norm,
            pool,
            heads=heads,
            beta_raw=beta_raw,
            time_raw=time_raw,
            midchunk_plan=midchunk_plan,
            require_cuda_hw=True,
        ):
            return run_gdp_prefill_cutedsl_dv64(
                convolved,
                gate,
                beta_raw,
                time_raw,
                neg_exp_a_log,
                dt_bias,
                gdp_norm,
                pool,
                slots,
                resumed,
                bounds_3x_i32,
                heads=heads,
                g_clamp_value=g_clamp_value,
                gdp_eps=gdp_eps,
                cu_seqlens_3x_cpu=cu_seqlens_3x_cpu,
                mixed_out=mixed_out,
                midchunk_plan=midchunk_plan,
                chunk_plan=cutedsl_chunk_plan,
                slots_i32=cutedsl_slots_i32,
                resumed_i32=cutedsl_resumed_i32,
            )

    q_pack, k_pack, v_pack, alpha_pack, beta_pack = gdp_prefill_pack_qkvgb_pad128(
        convolved,
        beta_raw,
        time_raw,
        neg_exp_a_log,
        dt_bias,
        g_clamp_value=g_clamp_value,
        heads=heads,
    )
    carried_pad = gather_carried_states_pad128(pool, slots, resumed, pad_v=_PAD_HEAD_DIM)
    out_pad = _get_ctx_scratch_buffer(
        "gdp_out_pad", (3 * tokens, heads, _PAD_HEAD_DIM), dtype=torch.bfloat16, device=device
    )

    single_pass_spec = None

    if not has_midchunk:
        final_pad = _get_ctx_scratch_buffer(
            "gdp_final_pad",
            (num_ctx, heads, _PAD_HEAD_DIM, _PAD_HEAD_DIM),
            dtype=torch.float32,
            device=device,
        )
        cu_i32 = (
            bounds_3x_i32
            if bounds_3x_i32.dtype == torch.int32 and bounds_3x_i32.is_contiguous()
            else bounds_3x_i32.to(torch.int32).contiguous()
        )
        _invoke_gdn_chunk_backend(
            q=q_pack,
            k=k_pack,
            v=v_pack,
            alpha=alpha_pack,
            beta=beta_pack,
            initial_state=carried_pad,
            cu_seqlens=cu_i32,
            output=out_pad,
            output_state=final_pad,
            max_seqlen=max_ctx_seqlen_3x,
            cu_seqlens_cpu=cu_seqlens_3x_cpu,
            gdn_fn=_gdn_fn,
        )
        scatter_final_states_unpad64(final_pad, pool, slots)
    elif single_pass_spec is not None:
        assert midchunk_plan is not None
        # Single-pass native FlashInfer checkpointing (`checkpoint_every_n_tokens = 3 * interval`):
        # replaces `max_waves` sequential FlashInfer launches (up to 16 waves on 16K prefill) with
        # ONE persistent kernel pass writing both final states and every periodic checkpoint,
        # then scatters both into the SSM pool via two coalesced Triton unpad-scatter launches.
        final_pad = torch.empty(
            (num_ctx, heads, _PAD_HEAD_DIM, _PAD_HEAD_DIM), dtype=torch.float32, device=device
        )
        state_ckpts = torch.empty(
            (single_pass_spec.total_checkpoints, heads, _PAD_HEAD_DIM, _PAD_HEAD_DIM),
            dtype=torch.float32,
            device=device,
        )
        cu_i32 = (
            bounds_3x_i32
            if bounds_3x_i32.dtype == torch.int32 and bounds_3x_i32.is_contiguous()
            else bounds_3x_i32.to(torch.int32).contiguous()
        )
        sp_tensors = midchunk_plan.get_single_pass_tensors(device)
        assert sp_tensors is not None
        ckpt_cu_i64, ckpt_scatter_slots_i32 = sp_tensors
        _invoke_gdn_chunk_backend(
            q=q_pack,
            k=k_pack,
            v=v_pack,
            alpha=alpha_pack,
            beta=beta_pack,
            initial_state=carried_pad,
            cu_seqlens=cu_i32,
            output=out_pad,
            output_state=final_pad,
            max_seqlen=max_ctx_seqlen_3x,
            cu_seqlens_cpu=cu_seqlens_3x_cpu,
            state_checkpoints=state_ckpts,
            checkpoint_cu_starts=ckpt_cu_i64,
            checkpoint_every_n_tokens=single_pass_spec.checkpoint_every_n_substeps,
            checkpoint_cu_starts_cpu=single_pass_spec.checkpoint_cu_starts_cpu,
            gdn_fn=_gdn_fn,
        )
        scatter_final_states_unpad64(state_ckpts, pool, ckpt_scatter_slots_i32)
        scatter_final_states_unpad64(final_pad, pool, slots)
    else:
        assert midchunk_plan is not None
        # Carry one persistent [num_ctx, H, 128, 128] state buffer across sub-segments.
        # At each wave, run FlashInfer GDN on all sequences with a remaining sub-segment,
        # carry their updated states forward in `carried_pad`, and scatter any interior
        # snapshot states immediately into `pool[snap_slot]`. After the final wave,
        # `carried_pad[r]` holds sequence r's exact chunk-end state -> scatter once to `slots`.
        all_reqs_order = tuple(range(num_ctx))
        next_pad = _get_ctx_scratch_buffer(
            "gdp_next_pad", tuple(carried_pad.shape), dtype=carried_pad.dtype, device=device
        )
        for wave_idx, seg in enumerate(midchunk_plan.segments):
            n_active = len(seg.req_indices)
            if n_active == 0:
                continue
            cu_seg_i32, req_idx_i64, snap_slots_i32, substep_gather_i64 = (
                midchunk_plan.get_segment_tensors(wave_idx, device)
            )
            full_batch_order = seg.req_indices == all_reqs_order
            seg_init = carried_pad if full_batch_order else carried_pad.index_select(0, req_idx_i64)
            seg_final = next_pad if full_batch_order else next_pad[:n_active]

            if seg.is_contiguous_slice:
                sub_lo = seg.contiguous_tok_lo * 3
                sub_hi = seg.contiguous_tok_hi * 3
                q_seg = q_pack[sub_lo:sub_hi]
                k_seg = k_pack[sub_lo:sub_hi]
                v_seg = v_pack[sub_lo:sub_hi]
                a_seg = alpha_pack[sub_lo:sub_hi]
                b_seg = beta_pack[sub_lo:sub_hi]
                o_seg = out_pad[sub_lo:sub_hi]
                # FlashInfer SM100/SM103 chunked GDN requires 16-byte pointer alignment
                # (`assumed_align=16`) on q/k/v/gate/beta/o. While `[3*T, H, 128]` BF16 is
                # always 256B-aligned per substep, `[3*T, H]` FP32 `alpha_pack`/`beta_pack`
                # advances `12*H` bytes/token — non-16B-aligned for TEP4 (`H=10`, 120 B/tok)
                # on odd `contiguous_tok_lo` and TEP8 (`H=5`, 60 B/tok) on `tok_lo % 4 != 0`.
                # Materialize a 16B-aligned clone only when misaligned (zero cost when aligned).
                if (q_seg.data_ptr() & 15) != 0:
                    q_seg = q_seg.clone()
                if (k_seg.data_ptr() & 15) != 0:
                    k_seg = k_seg.clone()
                if (v_seg.data_ptr() & 15) != 0:
                    v_seg = v_seg.clone()
                if (a_seg.data_ptr() & 15) != 0:
                    a_seg = a_seg.clone()
                if (b_seg.data_ptr() & 15) != 0:
                    b_seg = b_seg.clone()
                o_seg_cloned = (o_seg.data_ptr() & 15) != 0
                if o_seg_cloned:
                    o_seg = torch.empty_like(o_seg)
            else:
                assert substep_gather_i64 is not None
                q_seg = q_pack.index_select(0, substep_gather_i64)
                k_seg = k_pack.index_select(0, substep_gather_i64)
                v_seg = v_pack.index_select(0, substep_gather_i64)
                a_seg = alpha_pack.index_select(0, substep_gather_i64)
                b_seg = beta_pack.index_select(0, substep_gather_i64)
                o_seg = torch.empty_like(q_seg)
                o_seg_cloned = False

            _invoke_gdn_chunk_backend(
                q=q_seg,
                k=k_seg,
                v=v_seg,
                alpha=a_seg,
                beta=b_seg,
                initial_state=seg_init,
                cu_seqlens=cu_seg_i32,
                output=o_seg,
                output_state=seg_final,
                max_seqlen=seg.max_seqlen_3x,
                cu_seqlens_cpu=seg.cu_seqlens_3x_cpu,
                gdn_fn=_gdn_fn,
            )

            if not seg.is_contiguous_slice:
                assert substep_gather_i64 is not None
                out_pad.index_copy_(0, substep_gather_i64, o_seg)
            elif o_seg_cloned:
                out_pad[sub_lo:sub_hi].copy_(o_seg)

            # Persist any interior snapshot states produced by this wave (entries with -1 skipped).
            if any(seg.is_interior_snapshot):
                scatter_final_states_unpad64(seg_final, pool, snap_slots_i32)

            # Advance carried states for the participating sequences.
            if full_batch_order:
                carried_pad, next_pad = next_pad, carried_pad
            else:
                carried_pad.index_copy_(0, req_idx_i64, seg_final)

        # Scatter every sequence's final chunk-end state into its live pool slot.
        scatter_final_states_unpad64(carried_pad, pool, slots)

    return gdp_post_gate_rmsnorm(
        out_pad,
        gate,
        gdp_norm,
        gdp_eps,
        heads=heads,
        dv=64,
        substep_stride_tokens=3,
        substep_offset_tokens=2,
        mixed_out=mixed_out,
    )


gdp_prefill_chunk = gdp_prefill_flashinfer_chunk
