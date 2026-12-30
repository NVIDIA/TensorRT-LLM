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
"""Fused MNNVL Lamport-Finish + 3-Stream FP32 Wide-Residual Write/Read + RMSNorm (SM103).

Replaces the standalone MNNVL AllReduce finish + HBM round-trip + wide-residual update +
RMSNorm (+ optional shortcut dual read + optional 7168-wide ``fc2_norm`` shard write) with ONE
PDL CuTe-DSL kernel launch (:class:`Ml5LamportWideResFinishKernel`) for decode/verify ``T <= 96``.

Architecture & Exact Vectorization for Mistral 5 Flash (``H = 5632``, ``L = 1536``, ``S = 3``):
  - ``H = 5632`` is **exact** ``704`` 16-byte BF16 vectors (8 BF16 elements per vector):
    * **Cluster mode (``T <= 32``)**: ``cluster = (4, 1, 1)``, ``192`` threads/CTA (6 warps;
      ``176`` active lanes x 1 vector = ``1408`` BF16/CTA x 4 CTAs = ``5632`` exact!). Cross-CTA
      sum-of-squares reduction uses SM100/SM103 DSMEM ``st.async`` + mbarrier (1 round per norm).
    * **Single-CTA mode (``32 < T <= 96``)**: ``cluster = (1, 1, 1)``, ``352`` threads/CTA
      (11 warps; **exact** ``2`` 16-byte vectors/thread x ``352`` = ``704`` vectors = ``5632``,
      zero predication!).
  - **7168-wide shortcut-MoE mixer boundary mode (``wide_7168 = True``)**:
    * Uses portable ``cluster = (1, 1, 1)`` with ``2 * T`` CTAs total (2 independent CTAs per
      token, zero cross-CTA DSMEM dependency between main and tail):
    * Main CTA (``sub_cta == 0``, 352 threads x 2 vecs = 704 vecs exact) finishes columns
      ``[0..5632)`` of the 7168-wide Lamport row -> updates 3 FP32 streams in-place -> computes
      ``x_next_norm`` (+ optional ``x_raw``, ``x_short_norm``).
    * Tail CTA (``sub_cta == 1``, ``192`` active threads = exact ``1536 / 8`` vectors!)
      concurrently finishes columns ``[5632..7168)`` of the SAME Lamport row -> computes
      full-width FP32 ``fc2_norm`` RMSNorm across all 6 warps in SMEM -> writes this rank's
      shard ``[tp_rank * L_shard : (tp_rank + 1) * L_shard]`` directly into
      ``routed_normed_shard`` (e.g. the tail slice ``moe_down_in[:, K_shared:]`` with arbitrary
      16B-aligned row stride!).
  - **PDL Ordering Contract**:
    1. Read Lamport workspace rotation state ``(cur, dirty, nbytes, dstages, c0..c3)`` immediately
       (safe because producer fired ``griddepcontrol.launch_dependents`` after its own wait).
    2. Poll & reduce this token's ``W`` Lamport slots (``poll_reduce_v4`` / ``finish_two_shot_v4``)
       directly into registers (ZERO HBM write of reduced update!).
    3. Re-arm ``dirty`` buffer stages with ``0x80000000`` (``clear_dirty_stages``).
    4. Execute ``griddepcontrol.wait`` BEFORE mutating ``streams``, writing outputs, or advancing
       workspace rotation state via ``arrive_finish``!
    5. **7168-wide Dual-Producer PDL Contract**: When ``wide_7168=True``, Producer 1
       (``Ml5Bf16ArPushGemm`` pushing ``[0..5632)`` with ``col_offset=0, row_stride=7168``) MUST
       launch with ``use_pdl=False`` and Producer 2 (``run_lamport_tail_push`` or a fused MoE
       finalize push for ``[5632..7168)`` with ``col_offset=5632, row_stride=7168``) launches
       with ``use_pdl=True`` (firing ``griddepcontrol.launch_dependents`` strictly after its own
       ``griddepcontrol.wait``) so this consumer never runs concurrently with an earlier
       collective or starts before Producer 1 has retired.

CuTe-DSL 4.8.0 compliance:
  - NO ``from __future__ import annotations`` in this file AND every ``@cute.struct`` is
    declared strictly inside ``@cute.jit def __call__`` (never inside plain ``__init__``).
"""

import functools
from typing import Optional

import torch

from ....sm103_common.layer_views import rms_norm as _ref_rms_norm
from ....sm103_common.layer_views import wide_residual_read_with_factors as _ref_wide_read
from ....sm103_common.layer_views import wide_residual_write_with_factors as _ref_wide_write
from ..comm import lamport_ar as _lam
from ..comm.lamport_ar import (
    ML5_HIDDEN_SIZE,
    ML5_LATENT_SIZE,
    ML5_PACKED_WIDTH,
    Ml5LamportWorkspace,
    _default_pdl,
    lamport_finish_opt_enabled,
    lamport_reduce_slots_ref,
    reduce_chunk,
)

_MXFP8_BLOCK_SIZE = 32
_MXFP8_SF_ROW_TILE = 128
_MXFP8_SF_COL_TILE = 4


def _mxfp8_pad_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _swizzled_sf_numel(rows: int, k: int) -> int:
    return _mxfp8_pad_up(rows, _MXFP8_SF_ROW_TILE) * _mxfp8_pad_up(
        k // _MXFP8_BLOCK_SIZE, _MXFP8_SF_COL_TILE
    )


def _ref_quantize_mxfp8(
    x: torch.Tensor,
    *,
    swizzled_layout: bool = True,
    alignment: int = _MXFP8_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact UE8M0 + E4M3 reference matching ``mxfp8_fused_quant._mxfp8_quant_block_32`` bit-for-bit.

    Uses pure FP32 + int32 bit math (``bits <= 0x00400000`` for subnormal/zero floor,
    ``0x00400000`` reciprocal for ``exp == 254``) matching ``_mxfp8_block32_quant_v8`` and
    hardware ``cvt.rp.satfinite.ue8m0x2.f32`` across all 65,280 finite BF16 values.
    """
    if x.ndim < 2:
        raise ValueError(f"MXFP8 quantization requires >= 2-D input; got shape {tuple(x.shape)}")
    k = int(x.shape[-1])
    if alignment % _MXFP8_BLOCK_SIZE != 0 or k % _MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"K ({k}) and alignment ({alignment}) must be divisible by 32.")
    rows = x.numel() // k
    padded_k = _mxfp8_pad_up(k, alignment)
    x_2d = x.reshape(rows, k)
    if padded_k != k:
        padded = torch.zeros((rows, padded_k), dtype=torch.float32, device=x.device)
        padded[:, :k] = x_2d.float()
    else:
        padded = x_2d.float()
    k_blocks = padded_k // _MXFP8_BLOCK_SIZE
    blocks = padded.view(rows, k_blocks, _MXFP8_BLOCK_SIZE)
    amax = blocks.abs().amax(dim=-1)
    scale_raw = amax * float(torch.tensor(1.0 / 448.0, dtype=torch.float32).item())
    bits = scale_raw.view(torch.int32)
    exp_raw = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exp = torch.where(bits <= 0x00400000, torch.zeros_like(exp_raw), exp_raw.clamp(max=254))
    recip_bits = torch.where(exp == 254, torch.full_like(exp, 0x00400000), (254 - exp) << 23)
    recip = torch.where(amax == 0.0, torch.zeros_like(amax), recip_bits.view(torch.float32))
    data = (blocks * recip.unsqueeze(-1)).view(rows, padded_k).to(torch.float8_e4m3fn).contiguous()
    sf_u8 = exp.to(torch.uint8)
    if not swizzled_layout:
        return data, sf_u8.reshape(-1).contiguous()
    padded_rows = _mxfp8_pad_up(rows, _MXFP8_SF_ROW_TILE)
    padded_cols = _mxfp8_pad_up(k_blocks, _MXFP8_SF_COL_TILE)
    r = torch.arange(rows, device=x.device, dtype=torch.int64).view(-1, 1)
    c = torch.arange(k_blocks, device=x.device, dtype=torch.int64).view(1, -1)
    idx = (
        (c % 4)
        + (c // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (r // 128) * (128 * padded_cols)
    )
    out_sf = torch.zeros(padded_rows * padded_cols, dtype=torch.uint8, device=x.device)
    out_sf[idx.reshape(-1)] = sf_u8.reshape(-1)
    return data, out_sf


try:
    import cuda.bindings.driver as _cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as _cutlass_utils
    from cutlass import Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    _HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - CPU-only environments without cutlass
    _cuda = None
    cutlass = None
    cute = None
    _cutlass_utils = None
    Float32 = None
    Int32 = None
    Int64 = None
    llvm = None
    T = None

    def dsl_user_op(fn):  # type: ignore[misc]
        return fn

    _HAS_CUTEDSL = False


# ---------------------------------------------------------------------------
# Geometry & launch heuristics
# ---------------------------------------------------------------------------

#: Maximum decode/verify tokens served by the fused Lamport wide-residual finish kernel.
MAX_FUSED_FINISH_ROWS = 96

#: Token threshold up to which 4-CTA DSMEM cluster mode is used for ``H = 5632``.
CLUSTER_THRESHOLD_ROWS = 32

#: Exact vector counts (16-byte = 8 BF16 elements per vector).
_HIDDEN_VECS = ML5_HIDDEN_SIZE // 8  # 704
_LATENT_VECS = ML5_LATENT_SIZE // 8  # 192

#: Cluster-mode geometry (cluster = 4 CTAs/token): 176 active threads / 192 launched (6 warps).
_CLUSTER_CTAS = 4
_CLUSTER_VECS_PER_CTA = _HIDDEN_VECS // _CLUSTER_CTAS  # 176
_CLUSTER_THREADS = 192  # 6 warps (exact multiple of 32; 176 active lanes)
_CLUSTER_WARPS = _CLUSTER_THREADS // 32  # 6

#: Single-CTA mode geometry (cluster = 1 CTA/token): 352 threads (11 warps) x 2 vecs = 704 exact!
_SINGLE_THREADS = 352
_SINGLE_VECS_PER_THREAD = _HIDDEN_VECS // _SINGLE_THREADS  # 2
_SINGLE_WARPS = _SINGLE_THREADS // 32  # 11

#: 7168-wide tail CTA geometry: 192 threads (6 warps) x 1 vec = 192 vecs = 1536 BF16 exact!
_TAIL_THREADS = 192
_TAIL_WARPS = _TAIL_THREADS // 32  # 6

#: Exact MXFP8 32-element block geometry for ``H = 5632`` (``5632 = 176 * 32``, ``176 = 44 * 4``).
_MXFP8_K_BLOCKS = ML5_HIDDEN_SIZE // 32  # 176
_MXFP8_K_TILES4 = _MXFP8_K_BLOCKS // 4  # 44 (aligned 32-bit u32 scale words per row!)
_MXFP8_SF_TILE_BYTES = 128 * _MXFP8_K_BLOCKS  # 22528 bytes per 128-row scale tile

_MBAR_WAIT_LABEL = [0]


def select_cluster_size(num_tokens: int, *, wide_7168: bool = False) -> int:
    """Select main-section CTAs per token for :class:`Ml5LamportWideResFinishKernel`.

    - 5632-wide: ``4``-CTA cluster (192 threads, 176 active lanes x 4 CTAs = 704 vecs) for
      ``T <= 32``; single-CTA (352 threads x 2 vecs = 704 vecs exact) for ``33 <= T <= 96``.
    - 7168-wide: ``1`` main CTA + ``1`` tail CTA per token with portable power-of-two
      ``cluster = (1, 1, 1)`` (``2 * T`` CTAs total: main CTA uses 352 threads x 2 vecs = 704
      exact for ``[0..5632)``, tail CTA uses 192 active threads = exact ``1536 / 8`` vectors for
      ``[5632..7168)``).
    """
    if wide_7168:
        return 1
    return _CLUSTER_CTAS if int(num_tokens) <= CLUSTER_THRESHOLD_ROWS else 1


# ---------------------------------------------------------------------------
# Pure PyTorch reference implementation (CPU + CUDA parity baseline)
# ---------------------------------------------------------------------------


def lamport_wide_res_finish_reference(
    streams: torch.Tensor,
    rank_partials: list[torch.Tensor],
    write_w: torch.Tensor,
    retain_w: torch.Tensor,
    next_read_w: torch.Tensor,
    next_norm_w: torch.Tensor,
    eps: float,
    *,
    short_read_w: Optional[torch.Tensor] = None,
    short_norm_w: Optional[torch.Tensor] = None,
    return_raw: bool = False,
    write_streams: bool = True,
    cpp_one_shot: bool = True,
    fc2_norm_w: Optional[torch.Tensor] = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    latent_size: int = ML5_LATENT_SIZE,
    emit_mxfp8: bool = False,
) -> tuple:
    """Exact reference for fused Lamport-finish + 3-stream FP32 wide-residual + RMSNorm (+ 7168 tail).

    Args:
        streams: ``[T, 3, H]`` FP32 tensor (not mutated by this reference; returns updated copy when
            ``write_streams=True``, or original ``streams`` when ``write_streams=False``).
        rank_partials: list of ``W`` rank-local BF16 partial tensors, each ``[T, H]`` (5632-wide)
            or ``[T, H + L]`` (7168-wide when ``fc2_norm_w is not None``).
        write_w, retain_w, next_read_w: length-3 (or ``[1, 3, 1]``) FP32 connection factors.
        next_norm_w: ``[H]`` BF16 RMSNorm weight.
        eps: RMSNorm epsilon.
        short_read_w, short_norm_w: optional shortcut read factors & RMSNorm weight.
        return_raw: if ``True``, also return unnormalized BF16 ``x_next`` (for ATTN_MOE DSA indexer).
        write_streams: if ``False`` (block 55 final readout), leave ``streams`` unmodified while still
            computing ``x_next_norm`` (and optional raw/shortcut) from the updated virtual streams.
        cpp_one_shot: reduction chunking rule matching C++ MNNVL one-shot vs two-shot.
        fc2_norm_w: optional ``[L]`` BF16 weight activating 7168-wide mode (columns ``[H..H+L)``).
        tp_rank, tp_size: shard index and TP world size for ``routed_normed_shard [T, L // tp_size]``.
        latent_size: latent width ``L`` (default ``1536``).
        emit_mxfp8: if ``True``, also quantize ``x_norm`` to ``(out_fp8, out_sf)`` (E4M3 + 128x4
            swizzled UE8M0) and return a 6-tuple appending ``(out_fp8, out_sf)``.

    Returns:
        When ``emit_mxfp8=False`` (default):
        ``(streams_out, x_next_norm, x_raw_or_None, x_short_norm_or_None, routed_normed_shard_or_None)``.
        When ``emit_mxfp8=True``:
        ``(streams_out, x_next_norm, x_raw_or_None, x_short_norm_or_None, routed_normed_shard_or_None, (out_fp8,
        out_sf))``.
    """
    reduced_f32 = lamport_reduce_slots_ref(rank_partials, cpp_one_shot=cpp_one_shot)
    h_dim = int(streams.shape[2])
    wide_tail = fc2_norm_w is not None

    if wide_tail:
        if reduced_f32.shape[1] != h_dim + latent_size:
            raise ValueError(
                f"Expected 7168-wide partials [T, {h_dim + latent_size}], got {tuple(reduced_f32.shape)}"
            )
        update_bf16 = reduced_f32[:, :h_dim].to(torch.bfloat16)
        routed_bf16 = reduced_f32[:, h_dim : h_dim + latent_size].to(torch.bfloat16)
    else:
        if reduced_f32.shape[1] != h_dim:
            raise ValueError(f"Expected [T, {h_dim}] partials, got {tuple(reduced_f32.shape)}")
        update_bf16 = reduced_f32.to(torch.bfloat16)
        routed_bf16 = None

    ww = write_w.float().view(1, 3, 1)
    rw = retain_w.float().view(1, 3, 1)
    nrw = next_read_w.float().view(1, 3, 1)

    updated = _ref_wide_write(streams, update_bf16, ww, rw)
    streams_out = updated if write_streams else streams

    x_raw = _ref_wide_read(updated, nrw, out_dtype=torch.bfloat16)
    x_norm = _ref_rms_norm(x_raw, next_norm_w, eps)

    has_shortcut = short_read_w is not None and short_norm_w is not None
    x_short_norm: Optional[torch.Tensor] = None
    if has_shortcut:
        srw = short_read_w.float().view(1, 3, 1)
        x_short_raw = _ref_wide_read(updated, srw, out_dtype=torch.bfloat16)
        x_short_norm = _ref_rms_norm(x_short_raw, short_norm_w, eps)

    routed_normed_shard: Optional[torch.Tensor] = None
    if wide_tail and routed_bf16 is not None and fc2_norm_w is not None:
        if tp_size <= 0 or latent_size % tp_size != 0:
            raise ValueError(f"latent_size={latent_size} must be divisible by tp_size={tp_size}")
        routed_normed = _ref_rms_norm(routed_bf16, fc2_norm_w, eps)
        l_shard = latent_size // tp_size
        l_start = tp_rank * l_shard
        routed_normed_shard = routed_normed[:, l_start : l_start + l_shard].contiguous()

    if emit_mxfp8:
        out_fp8, out_sf = _ref_quantize_mxfp8(
            x_norm, swizzled_layout=True, alignment=_MXFP8_BLOCK_SIZE
        )
        return (
            streams_out,
            x_norm,
            (x_raw if return_raw else None),
            x_short_norm,
            routed_normed_shard,
            (out_fp8, out_sf),
        )

    return (
        streams_out,
        x_norm,
        (x_raw if return_raw else None),
        x_short_norm,
        routed_normed_shard,
    )


# ---------------------------------------------------------------------------
# CuTe-DSL PTX helpers & Ml5LamportWideResFinishKernel
# ---------------------------------------------------------------------------

if _HAS_CUTEDSL:

    def _asm(res, operands, text, constraints, *, loc=None, ip=None):
        return llvm.inline_asm(
            res,
            operands,
            text,
            constraints,
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _asm_se(res, operands, text, constraints, *, loc=None, ip=None):
        return llvm.inline_asm(
            res,
            operands,
            text,
            constraints,
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _iv(v, *, loc=None, ip=None):
        return Int32(v).ir_value(loc=loc, ip=ip)

    def _lv(v, *, loc=None, ip=None):
        return Int64(v).ir_value(loc=loc, ip=ip)

    def _fv(v, *, loc=None, ip=None):
        return Float32(v).ir_value(loc=loc, ip=ip)

    @dsl_user_op
    def _fma_f32(a, b, c, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip), _fv(c, loc=loc, ip=ip)],
                "fma.rn.f32 $0, $1, $2, $3;",
                "=f,f,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _add_f32(a, b, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
                "add.rn.f32 $0, $1, $2;",
                "=f,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _mul_f32(a, b, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
                "mul.rn.f32 $0, $1, $2;",
                "=f,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _rsqrt_rms(sum_sq, inv_h, eps, *, loc=None, ip=None):
        """Compute ``rsqrt(sum_sq * inv_h + eps)`` matching PyTorch FP32 RMSNorm."""
        return Float32(
            _asm(
                T.f32(),
                [_fv(sum_sq, loc=loc, ip=ip), _fv(inv_h, loc=loc, ip=ip), _fv(eps, loc=loc, ip=ip)],
                "{\n.reg .f32 t;\nfma.rn.f32 t, $1, $2, $3;\nrsqrt.approx.ftz.f32 $0, t;\n}",
                "=f,f,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _is_lt_i32(a, b, *, loc=None, ip=None):
        """Return Int32(1) if ``a < b`` (signed) else Int32(0)."""
        return Int32(
            _asm(
                T.i32(),
                [_iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
                "{\n.reg .pred p;\nsetp.lt.s32 p, $1, $2;\nselp.u32 $0, 1, 0, p;\n}",
                "=r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _in_range_i32(x, lo, hi, *, loc=None, ip=None):
        """Return Int32(1) if ``lo <= x < hi`` (signed) else Int32(0)."""
        return Int32(
            _asm(
                T.i32(),
                [_iv(x, loc=loc, ip=ip), _iv(lo, loc=loc, ip=ip), _iv(hi, loc=loc, ip=ip)],
                "{\n.reg .pred p;\nsetp.ge.s32 p, $1, $2;\nsetp.lt.and.s32 p, $1, $3, p;\n"
                "selp.u32 $0, 1, 0, p;\n}",
                "=r,r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _round_bf16_f32(a, *, loc=None, ip=None):
        """``float(bf16_rn(a))`` matching PyTorch ``.to(torch.bfloat16).float()``."""
        return Float32(
            _asm(
                T.f32(),
                [_fv(a, loc=loc, ip=ip)],
                "{\n.reg .b16 t;\ncvt.rn.bf16.f32 t, $1;\ncvt.f32.bf16 $0, t;\n}",
                "=f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _unpack_bf16x2(word, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [_iv(word, loc=loc, ip=ip)],
            "{\n.reg .b32 t;\nshl.b32 t, $2, 16;\nmov.b32 $0, t;\n"
            "and.b32 t, $2, 0xffff0000;\nmov.b32 $1, t;\n}",
            "=&f,=f,r",
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _shfl_xor_f32(v, mask: int, *, loc=None, ip=None):
        return Float32(
            _asm_se(
                T.f32(),
                [_fv(v, loc=loc, ip=ip)],
                f"shfl.sync.bfly.b32 $0, $1, {mask}, 0x1f, 0xffffffff;",
                "=f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ldg_f32(addr, *, loc=None, ip=None):
        return Float32(
            _asm_se(
                T.f32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.global.nc.f32 $0, [$1];",
                "=f,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ldg_v4_f32_if(valid, addr, *, loc=None, ip=None):
        res = _asm_se(
            llvm.StructType.get_literal([T.f32()] * 4),
            [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $4, 0;\n"
            "mov.f32 $0, 0f00000000;\nmov.f32 $1, 0f00000000;\n"
            "mov.f32 $2, 0f00000000;\nmov.f32 $3, 0f00000000;\n"
            "@p ld.global.v4.f32 {$0, $1, $2, $3}, [$5];\n}",
            "=&f,=&f,=&f,=&f,r,l",
            loc=loc,
            ip=ip,
        )
        return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]

    @dsl_user_op
    def _stg_v4_f32_if(valid, addr, f0, f1, f2, f3, *, loc=None, ip=None):
        _asm_se(
            None,
            [
                _iv(valid, loc=loc, ip=ip),
                _lv(addr, loc=loc, ip=ip),
                _fv(f0, loc=loc, ip=ip),
                _fv(f1, loc=loc, ip=ip),
                _fv(f2, loc=loc, ip=ip),
                _fv(f3, loc=loc, ip=ip),
            ],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $0, 0;\n"
            "@p st.global.v4.f32 [$1], {$2, $3, $4, $5};\n}",
            "r,l,f,f,f,f",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ldg_v4_nc_if(valid, addr, *, loc=None, ip=None):
        res = _asm_se(
            llvm.StructType.get_literal([T.i32()] * 4),
            [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $4, 0;\n"
            "mov.b32 $0, 0;\nmov.b32 $1, 0;\nmov.b32 $2, 0;\nmov.b32 $3, 0;\n"
            "@p ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$5];\n}",
            "=&r,=&r,=&r,=&r,r,l",
            loc=loc,
            ip=ip,
        )
        return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]

    @dsl_user_op
    def _stg_v4_b32_if(valid, addr, w0, w1, w2, w3, *, loc=None, ip=None):
        _asm_se(
            None,
            [
                _iv(valid, loc=loc, ip=ip),
                _lv(addr, loc=loc, ip=ip),
                _iv(w0, loc=loc, ip=ip),
                _iv(w1, loc=loc, ip=ip),
                _iv(w2, loc=loc, ip=ip),
                _iv(w3, loc=loc, ip=ip),
            ],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $0, 0;\n"
            "@p st.global.v4.b32 [$1], {$2, $3, $4, $5};\n}",
            "r,l,r,r,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _stg_v2_b32_if(valid, addr, w0, w1, *, loc=None, ip=None):
        """Predicated 8-byte global store (8 E4M3 FP8 bytes per thread)."""
        _asm_se(
            None,
            [
                _iv(valid, loc=loc, ip=ip),
                _lv(addr, loc=loc, ip=ip),
                _iv(w0, loc=loc, ip=ip),
                _iv(w1, loc=loc, ip=ip),
            ],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $0, 0;\n@p st.global.v2.b32 [$1], {$2, $3};\n}",
            "r,l,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _stg_u32_if(valid, addr, w0, *, loc=None, ip=None):
        """Predicated 4-byte global store (4 contiguous 128x4-swizzled UE8M0 bytes)."""
        _asm_se(
            None,
            [
                _iv(valid, loc=loc, ip=ip),
                _lv(addr, loc=loc, ip=ip),
                _iv(w0, loc=loc, ip=ip),
            ],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $0, 0;\n@p st.global.u32 [$1], $2;\n}",
            "r,l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _stg_u32_zero(addr, *, loc=None, ip=None):
        """Unconditional 4-byte global zero store (padded-row scale zero-fill)."""
        _asm_se(
            None,
            [_lv(addr, loc=loc, ip=ip)],
            "st.global.u32 [$0], 0;",
            "l",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _mxfp8_block32_quant_v8(
        y0,
        y1,
        y2,
        y3,
        y4,
        y5,
        y6,
        y7,
        *,
        loc=None,
        ip=None,
    ):
        """Quantize 8 BF16-rounded FP32 values (1/4 of a 32-element block) into MXFP8.

        Four consecutive warp lanes (``(lane & ~3) + {0, 1, 2, 3}``) cooperate via
        ``shfl.sync.bfly.b32`` (masks 1 and 2) to reduce the exact 32-element ``amax``.
        Computes exact ceiling power-of-two UE8M0 exponent ``exp in [0, 254]`` using pure
        FP32 + integer bit arithmetic (``bits <= 0x00400000`` — ZERO FP64 literals/ops!),
        matching ``mxfp8_fused_quant._mxfp8_quant_block_32`` and ``trtllm::mxfp8_quantize``
        bit-for-bit across all 65,280 finite BF16 values.

        Returns ``(q_w0, q_w1, sf_u32)`` where ``(q_w0, q_w1)`` hold this lane's 8 packed
        ``float8_e4m3fn`` bytes and ``sf_u32`` (valid on half-warp leaders ``lane % 16 == 0``)
        holds 4 packed consecutive UE8M0 scale bytes ready for one aligned 32-bit store into
        the ``128x4`` swizzled scale tile.
        """
        res = _asm_se(
            llvm.StructType.get_literal([T.i32(), T.i32(), T.i32()]),
            [
                _fv(y0, loc=loc, ip=ip),
                _fv(y1, loc=loc, ip=ip),
                _fv(y2, loc=loc, ip=ip),
                _fv(y3, loc=loc, ip=ip),
                _fv(y4, loc=loc, ip=ip),
                _fv(y5, loc=loc, ip=ip),
                _fv(y6, loc=loc, ip=ip),
                _fv(y7, loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .f32 t0, t1, t2, t3, am, peer, sr, rcp;\n"
            ".reg .f32 s0, s1, s2, s3, s4, s5, s6, s7;\n"
            ".reg .b16 h0, h1, h2, h3;\n"
            ".reg .b32 bits, e_hi, mant, exp, rbits, e1, e01, e23;\n"
            ".reg .pred p_mant, p_sub, p_254, p_zero;\n"
            "abs.f32 t0, $3; abs.f32 t1, $4; max.f32 t0, t0, t1;\n"
            "abs.f32 t2, $5; abs.f32 t3, $6; max.f32 t2, t2, t3;\n"
            "max.f32 t0, t0, t2;\n"
            "abs.f32 t1, $7; abs.f32 t2, $8; max.f32 t1, t1, t2;\n"
            "abs.f32 t3, $9; abs.f32 am, $10; max.f32 t3, t3, am;\n"
            "max.f32 t1, t1, t3;\n"
            "max.f32 am, t0, t1;\n"
            "shfl.sync.bfly.b32 peer, am, 1, 0x1f, 0xffffffff;\n"
            "max.f32 am, am, peer;\n"
            "shfl.sync.bfly.b32 peer, am, 2, 0x1f, 0xffffffff;\n"
            "max.f32 am, am, peer;\n"
            "mul.rn.f32 sr, am, 0f3b124925;\n"
            "mov.b32 bits, sr;\n"
            "shr.u32 e_hi, bits, 23;\n"
            "and.b32 e_hi, e_hi, 0xff;\n"
            "and.b32 mant, bits, 0x007fffff;\n"
            "setp.ne.u32 p_mant, mant, 0;\n"
            "selp.u32 exp, 1, 0, p_mant;\n"
            "add.u32 exp, e_hi, exp;\n"
            "min.u32 exp, exp, 254;\n"
            "setp.le.u32 p_sub, bits, 0x00400000;\n"
            "selp.u32 exp, 0, exp, p_sub;\n"
            "sub.u32 rbits, 254, exp;\n"
            "shl.b32 rbits, rbits, 23;\n"
            "setp.eq.u32 p_254, exp, 254;\n"
            "selp.u32 rbits, 0x00400000, rbits, p_254;\n"
            "mov.b32 rcp, rbits;\n"
            "setp.eq.f32 p_zero, am, 0f00000000;\n"
            "selp.f32 rcp, 0f00000000, rcp, p_zero;\n"
            "mul.rn.f32 s0, $3, rcp; mul.rn.f32 s1, $4, rcp;\n"
            "mul.rn.f32 s2, $5, rcp; mul.rn.f32 s3, $6, rcp;\n"
            "mul.rn.f32 s4, $7, rcp; mul.rn.f32 s5, $8, rcp;\n"
            "mul.rn.f32 s6, $9, rcp; mul.rn.f32 s7, $10, rcp;\n"
            "cvt.rn.satfinite.e4m3x2.f32 h0, s1, s0;\n"
            "cvt.rn.satfinite.e4m3x2.f32 h1, s3, s2;\n"
            "cvt.rn.satfinite.e4m3x2.f32 h2, s5, s4;\n"
            "cvt.rn.satfinite.e4m3x2.f32 h3, s7, s6;\n"
            "mov.b32 $0, {h0, h1};\n"
            "mov.b32 $1, {h2, h3};\n"
            "shfl.sync.down.b32 e1, exp, 4, 0x1f, 0xffffffff;\n"
            "shl.b32 e1, e1, 8;\n"
            "or.b32 e01, exp, e1;\n"
            "shfl.sync.down.b32 e23, e01, 8, 0x1f, 0xffffffff;\n"
            "shl.b32 e23, e23, 16;\n"
            "or.b32 $2, e01, e23;\n"
            "}",
            "=&r,=&r,=&r,f,f,f,f,f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return (
            Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _is_halfwarp_leader_and_valid(valid, lane, *, loc=None, ip=None):
        """Return Int32(1) iff ``valid != 0`` and ``(lane & 15) == 0``."""
        return Int32(
            _asm(
                T.i32(),
                [_iv(valid, loc=loc, ip=ip), _iv(lane, loc=loc, ip=ip)],
                "{\n.reg .b32 rem;\n.reg .pred p;\n"
                "and.b32 rem, $2, 15;\n"
                "setp.eq.u32 p, rem, 0;\n"
                "setp.ne.and.u32 p, $1, 0, p;\n"
                "selp.u32 $0, 1, 0, p;\n}",
                "=r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _r128c4_sf_word_byte_off(row, kb4, *, loc=None, ip=None):
        """Exact byte offset of 4-byte aligned ``(row, kb4)`` in ``128x4`` swizzled scale layout.

        For ``H = 5632`` (``K_BLOCKS = 176 = 44 * 4``, ``128 * 176 = 22528`` bytes per 128-row tile):
          ``(row // 128) * 22528 + kb4 * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4``.
        """
        return Int64(
            _asm(
                T.i64(),
                [_iv(row, loc=loc, ip=ip), _iv(kb4, loc=loc, ip=ip)],
                "{\n.reg .b32 r_tile, r_mod128, r_lo32, r_hi32, off32;\n"
                "shr.u32 r_tile, $1, 7;\n"
                "and.b32 r_mod128, $1, 127;\n"
                "and.b32 r_lo32, $1, 31;\n"
                "shr.u32 r_hi32, r_mod128, 5;\n"
                "shl.b32 off32, $2, 9;\n"
                "mad.lo.u32 off32, r_lo32, 16, off32;\n"
                "mad.lo.u32 off32, r_hi32, 4, off32;\n"
                "mad.lo.u32 off32, r_tile, 22528, off32;\n"
                "cvt.u64.u32 $0, off32;\n}",
                "=l,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _lds_f32(addr, *, loc=None, ip=None):
        return Float32(
            _asm_se(
                T.f32(),
                [_iv(addr, loc=loc, ip=ip)],
                "ld.shared.f32 $0, [$1];",
                "=f,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _sts_f32(addr, v, *, loc=None, ip=None):
        _asm_se(
            None,
            [_iv(addr, loc=loc, ip=ip), _fv(v, loc=loc, ip=ip)],
            "st.shared.f32 [$0], $1;",
            "r,f",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _mbar_init(addr, count: int, *, loc=None, ip=None):
        _asm_se(
            None,
            [_iv(addr, loc=loc, ip=ip)],
            f"mbarrier.init.shared::cta.b64 [$0], {count};",
            "r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _fence_mbar_init(*, loc=None, ip=None):
        _asm_se(None, [], "fence.mbarrier_init.release.cluster;", "~{memory}", loc=loc, ip=ip)

    @dsl_user_op
    def _mbar_arrive_expect_tx(addr, nbytes: int, *, loc=None, ip=None):
        _asm_se(
            None,
            [_iv(addr, loc=loc, ip=ip)],
            f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], {nbytes};",
            "r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _mbar_wait_cluster(addr, *, loc=None, ip=None):
        _MBAR_WAIT_LABEL[0] += 1
        lab = f"ML5_WR_MBAR_{_MBAR_WAIT_LABEL[0]}"
        _asm_se(
            None,
            [_iv(addr, loc=loc, ip=ip)],
            "{\n.reg .pred p;\n"
            f"{lab}:\n"
            "mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], 0;\n"
            f"@!p bra {lab};\n}}",
            "r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_async_v2_f32(local_addr, peer_rank, local_mbar, a, b, *, loc=None, ip=None):
        _asm_se(
            None,
            [
                _iv(local_addr, loc=loc, ip=ip),
                _iv(peer_rank, loc=loc, ip=ip),
                _iv(local_mbar, loc=loc, ip=ip),
                _fv(a, loc=loc, ip=ip),
                _fv(b, loc=loc, ip=ip),
            ],
            "{\n.reg .b32 ra, rm;\n"
            "mapa.shared::cluster.u32 ra, $0, $1;\n"
            "mapa.shared::cluster.u32 rm, $2, $1;\n"
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [ra], {$3, $4}, [rm];\n}",
            "r,r,r,f,f,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_async_f32(local_addr, peer_rank, local_mbar, a, *, loc=None, ip=None):
        _asm_se(
            None,
            [
                _iv(local_addr, loc=loc, ip=ip),
                _iv(peer_rank, loc=loc, ip=ip),
                _iv(local_mbar, loc=loc, ip=ip),
                _fv(a, loc=loc, ip=ip),
            ],
            "{\n.reg .b32 ra, rm;\n"
            "mapa.shared::cluster.u32 ra, $0, $1;\n"
            "mapa.shared::cluster.u32 rm, $2, $1;\n"
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [ra], $3, [rm];\n}",
            "r,r,r,f,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _cluster_arrive_relaxed(*, loc=None, ip=None):
        _asm_se(None, [], "barrier.cluster.arrive.relaxed.aligned;", "~{memory}", loc=loc, ip=ip)

    @dsl_user_op
    def _cluster_wait(*, loc=None, ip=None):
        _asm_se(None, [], "barrier.cluster.wait.acquire.aligned;", "~{memory}", loc=loc, ip=ip)

    def _warp_sum_f32(val):
        for mask in (16, 8, 4, 2, 1):
            val = _add_f32(val, _shfl_xor_f32(val, mask))
        return val

    def _unpack_v4_bf16(words):
        out = []
        for w in words:
            lo, hi = _unpack_bf16x2(w)
            out.append(lo)
            out.append(hi)
        return out

    # -----------------------------------------------------------------------
    # Ml5LamportWideResFinishKernel
    # -----------------------------------------------------------------------

    class Ml5LamportWideResFinishKernel:
        """Single-launch PDL CuTe-DSL consumer finishing an MNNVL Lamport AR into 3-stream wide-res.

        Supports:
          - ``cluster = 4`` (for ``T <= 32``, 192 threads/CTA, 176 active lanes x 4 CTAs = 704 vecs)
            and ``cluster = 1`` (for ``33 <= T <= 96``, 352 threads/CTA x 2 vecs = 704 vecs exact);
          - One-shot multicast (``finish_two_shot = False``) and two-shot unicast+broadcast
            (``finish_two_shot = True``), plus ``two_shot_bits`` when running forced one-shot with
            two-shot rounding semantics;
          - ``write_streams = True`` (blocks 0..54) and ``write_streams = False`` (block 55);
          - ``return_raw = True`` (for ``ATTN_MOE`` DSA indexer input) and ``has_shortcut = True``
            (dual read + RMSNorm for shortcut-MoE blocks);
          - ``wide_7168 = True`` (36 shortcut-MoE mixer boundaries): spawns 2 independent CTAs per
            token with portable ``cluster = (1, 1, 1)`` (main CTA ``sub_cta == 0`` handles columns
            ``[0..5632)`` with 352 threads x 2 vecs = 704 exact; tail CTA ``sub_cta == 1`` handles
            columns ``[5632..7168)`` with 192 active threads = exact ``1536 / 8`` vectors!),
            computing ``fc2_norm`` in registers and writing this TP rank's ``[T, 1536 // tp_size]``
            slice directly to ``routed_shard_addr``.

        Note on CuTe-DSL 4.8.0 hygiene: ``@cute.struct`` is declared strictly inside
        ``@cute.jit def __call__`` (never inside ``__init__``).
        """

        def __init__(
            self,
            world: int,
            chunk: int,
            *,
            cluster_main: int = _CLUSTER_CTAS,
            finish_two_shot: bool = False,
            two_shot_bits: bool = False,
            write_streams: bool = True,
            return_raw: bool = False,
            has_shortcut: bool = False,
            wide_7168: bool = False,
            use_pdl: bool = True,
            early_pdl_release: bool = True,
            emit_mxfp8: bool = False,
            emit_bf16_norm: bool = True,
        ) -> None:
            if cluster_main not in (1, _CLUSTER_CTAS):
                raise ValueError(f"cluster_main must be 1 or {_CLUSTER_CTAS}, got {cluster_main}")
            if world < 2:
                raise ValueError(f"world must be >= 2, got {world}")
            if two_shot_bits and finish_two_shot:
                raise ValueError("two_shot_bits only applies to one-shot transport")
            if wide_7168 and ML5_LATENT_SIZE % world != 0:
                raise ValueError(
                    f"wide_7168 requires latent={ML5_LATENT_SIZE} divisible by world={world}"
                )
            if wide_7168 and cluster_main != 1:
                raise ValueError(
                    "wide_7168 mode uses cluster_main=1 (2 independent CTAs/token: 1 main + 1 tail "
                    "with portable power-of-two cluster=(1, 1, 1))"
                )
            if not emit_mxfp8 and not emit_bf16_norm:
                raise ValueError("emit_bf16_norm=False requires emit_mxfp8=True")
            self.world = int(world)
            self.chunk = int(chunk)
            self.cluster_main = int(cluster_main)
            self.finish_two_shot = bool(finish_two_shot)
            self.two_shot_bits = bool(two_shot_bits)
            self.write_streams = bool(write_streams)
            self.return_raw = bool(return_raw)
            self.has_shortcut = bool(has_shortcut)
            self.wide_7168 = bool(wide_7168)
            self.use_pdl = bool(use_pdl)
            # When enabled (default ON by default), fire
            # griddepcontrol.launch_dependents BEFORE dirty-clear & Lamport polling so the
            # downstream GEMM/QKV/GDP grid overlaps its CTA launch + TMA weight preload with our
            # NVLink spin-wait & 3-stream wide-res RMSNorm (its own griddepcontrol.wait still
            # strictly orders its activation reads after our outputs and flag rotation).
            self.early_pdl_release = bool(early_pdl_release) and bool(use_pdl)
            # Compile-time MXFP8 fused epilogue specialization: when False (default), the kernel
            # preserves the exact parameter list and byte-identical PTX/SASS of the BF16 kernel.
            self.emit_mxfp8 = bool(emit_mxfp8)
            self.emit_bf16_norm = bool(emit_bf16_norm)

            self.row_width = ML5_PACKED_WIDTH if self.wide_7168 else ML5_HIDDEN_SIZE
            self.ctas_per_tok = self.cluster_main + (1 if self.wide_7168 else 0)
            # In cluster_main == 4 mode (5632-wide, T <= 32): 192 threads/CTA (176 active lanes x 4 CTAs = 704 vecs).
            # In cluster_main == 1 mode (5632-wide T > 32, or 7168-wide): 352 threads/CTA
            # (main CTA: 352 x 2 vecs = 704 exact; tail CTA: 192 active threads x 1 vec = 192 exact).
            self.threads = (
                _CLUSTER_THREADS if self.cluster_main == _CLUSTER_CTAS else _SINGLE_THREADS
            )
            self.main_warps = (
                _CLUSTER_WARPS if self.cluster_main == _CLUSTER_CTAS else _SINGLE_WARPS
            )
            self.main_parts = (
                self.cluster_main * self.main_warps
            )  # 24 (cluster=4) or 11 (cluster=1)
            self.l_shard = ML5_LATENT_SIZE // self.world
            self.l_shard_vecs = self.l_shard // 8
            # Always a power-of-two portable CUDA cluster size: 4 for 5632-wide cluster mode, 1 otherwise.
            self.launch_cluster = _CLUSTER_CTAS if self.cluster_main == _CLUSTER_CTAS else 1

        @cute.jit
        def __call__(
            self,
            uc_local: Int64,
            mc_base: Int64,
            flags_addr: Int64,
            streams_addr: Int64,
            write_w_addr: Int64,
            retain_w_addr: Int64,
            next_read_w_addr: Int64,
            next_norm_w_addr: Int64,
            out_norm_addr: Int64,
            out_raw_addr: Int64,
            short_read_w_addr: Int64,
            short_norm_w_addr: Int64,
            out_short_addr: Int64,
            fc2_norm_w_addr: Int64,
            routed_shard_addr: Int64,
            stride_st: Int64,
            stride_ss: Int64,
            stride_ot: Int64,
            stride_rt: Int64,
            stride_sht: Int64,
            stride_rsht: Int64,
            m: Int32,
            rank: Int32,
            eps: Float32,
            stream: _cuda.CUstream,
        ):
            # Declare @cute.struct inside @cute.jit __call__ (CuTe-DSL 4.8.0 requirement).
            parts_n = self.main_parts
            smem_floats = max(parts_n * 2, _TAIL_WARPS * 2, 16)

            @cute.struct
            class SharedStorage:
                partials: cute.struct.Align[cute.struct.MemRange[Float32, smem_floats], 16]
                mbar: cute.struct.Align[cute.struct.MemRange[Int64, 2], 16]

            self.shared_storage = SharedStorage
            self.kernel(
                uc_local,
                mc_base,
                flags_addr,
                streams_addr,
                write_w_addr,
                retain_w_addr,
                next_read_w_addr,
                next_norm_w_addr,
                out_norm_addr,
                out_raw_addr,
                short_read_w_addr,
                short_norm_w_addr,
                out_short_addr,
                fc2_norm_w_addr,
                routed_shard_addr,
                stride_st,
                stride_ss,
                stride_ot,
                stride_rt,
                stride_sht,
                stride_rsht,
                m,
                rank,
                eps,
            ).launch(
                grid=(m * self.ctas_per_tok, 1, 1),
                block=(self.threads, 1, 1),
                cluster=(self.launch_cluster, 1, 1),
                smem=self.shared_storage.size_in_bytes(),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.jit
        def call_mxfp8(
            self,
            uc_local: Int64,
            mc_base: Int64,
            flags_addr: Int64,
            streams_addr: Int64,
            write_w_addr: Int64,
            retain_w_addr: Int64,
            next_read_w_addr: Int64,
            next_norm_w_addr: Int64,
            out_norm_addr: Int64,
            out_raw_addr: Int64,
            short_read_w_addr: Int64,
            short_norm_w_addr: Int64,
            out_short_addr: Int64,
            fc2_norm_w_addr: Int64,
            routed_shard_addr: Int64,
            out_fp8_addr: Int64,
            out_sf_addr: Int64,
            stride_st: Int64,
            stride_ss: Int64,
            stride_ot: Int64,
            stride_rt: Int64,
            stride_sht: Int64,
            stride_rsht: Int64,
            stride_qt: Int64,
            m: Int32,
            rank: Int32,
            eps: Float32,
            stream: _cuda.CUstream,
        ):
            """Entry point for ``emit_mxfp8=True`` adding ``(out_fp8_addr, out_sf_addr, stride_qt)``."""
            parts_n = self.main_parts
            smem_floats = max(parts_n * 2, _TAIL_WARPS * 2, 16)

            @cute.struct
            class SharedStorage:
                partials: cute.struct.Align[cute.struct.MemRange[Float32, smem_floats], 16]
                mbar: cute.struct.Align[cute.struct.MemRange[Int64, 2], 16]

            self.shared_storage = SharedStorage
            self.kernel_mxfp8(
                uc_local,
                mc_base,
                flags_addr,
                streams_addr,
                write_w_addr,
                retain_w_addr,
                next_read_w_addr,
                next_norm_w_addr,
                out_norm_addr,
                out_raw_addr,
                short_read_w_addr,
                short_norm_w_addr,
                out_short_addr,
                fc2_norm_w_addr,
                routed_shard_addr,
                out_fp8_addr,
                out_sf_addr,
                stride_st,
                stride_ss,
                stride_ot,
                stride_rt,
                stride_sht,
                stride_rsht,
                stride_qt,
                m,
                rank,
                eps,
            ).launch(
                grid=(m * self.ctas_per_tok, 1, 1),
                block=(self.threads, 1, 1),
                cluster=(self.launch_cluster, 1, 1),
                smem=self.shared_storage.size_in_bytes(),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.jit
        def _poll_one_vec_f32(
            self,
            uc_local: Int64,
            mc_base: Int64,
            cur: Int32,
            nbytes: Int32,
            tok: Int32,
            byte_off: Int32,
            rank: Int32,
        ):
            """Poll & reduce one 16-byte Lamport vector -> 8 BF16-rounded FP32 values."""
            W = self.world
            RW = self.row_width
            if cutlass.const_expr(self.finish_two_shot):
                w0, w1, w2, w3 = _lam.finish_two_shot_v4(
                    uc_local,
                    mc_base,
                    cur,
                    nbytes,
                    tok,
                    byte_off,
                    rank,
                    Int32(1),
                    W,
                    self.chunk,
                    RW,
                )
                return _unpack_v4_bf16([w0, w1, w2, w3])
            acc = _lam.poll_reduce_v4(
                _lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes)
                + Int64(tok * W * RW) * 2
                + Int64(byte_off),
                RW * 2,
                W,
                self.chunk,
            )
            if cutlass.const_expr(self.two_shot_bits):
                words = [
                    _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[2 * i], acc[2 * i + 1]))
                    for i in range(4)
                ]
                return _unpack_v4_bf16(words)
            return [_round_bf16_f32(a) for a in acc]

        @cute.kernel
        def kernel(
            self,
            uc_local: Int64,
            mc_base: Int64,
            flags_addr: Int64,
            streams_addr: Int64,
            write_w_addr: Int64,
            retain_w_addr: Int64,
            next_read_w_addr: Int64,
            next_norm_w_addr: Int64,
            out_norm_addr: Int64,
            out_raw_addr: Int64,
            short_read_w_addr: Int64,
            short_norm_w_addr: Int64,
            out_short_addr: Int64,
            fc2_norm_w_addr: Int64,
            routed_shard_addr: Int64,
            stride_st: Int64,
            stride_ss: Int64,
            stride_ot: Int64,
            stride_rt: Int64,
            stride_sht: Int64,
            stride_rsht: Int64,
            m: Int32,
            rank: Int32,
            eps: Float32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = cute.arch.lane_idx()

            storage = _cutlass_utils.SmemAllocator().allocate(self.shared_storage)
            partials_smem = storage.partials.data_ptr().toint()
            mbar_smem = storage.mbar.data_ptr().toint()

            tok_group = bidx // self.ctas_per_tok
            sub_cta = bidx - tok_group * self.ctas_per_tok
            tok = tok_group
            if cutlass.const_expr(self.finish_two_shot):
                tok = _lam.two_shot_token(tok_group, m, rank, self.world)

            if cutlass.const_expr(self.cluster_main == _CLUSTER_CTAS):
                if tidx == 0:
                    _mbar_init(mbar_smem, 1)
                    _fence_mbar_init()
                _cluster_arrive_relaxed()

            # 1. Read rotation state early (safe: producer triggered after its wait).
            cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lam.lamport_state(flags_addr)

            # 1b. Early PDL release (default ON by default): release downstream
            # GEMM/QKV/GDP grid BEFORE dirty-clear & NVLink polling so it launches its CTAs and
            # starts preloading static read-only weights in parallel with our wait + 3-stream
            # wide-residual RMSNorm. The dependent grid's own griddepcontrol.wait still guarantees
            # it never reads our outputs or workspace flags until this grid finishes.
            if cutlass.const_expr(self.early_pdl_release):
                _lam.griddepcontrol_launch_dependents()

            # 2. Re-arm dirty buffer from previous collective while slots arrive.
            total_ctas = m * self.ctas_per_tok
            _lam.clear_dirty_stages(
                uc_local,
                dirty,
                nbytes,
                dstages,
                c0,
                c1,
                c2,
                c3,
                Int32(bidx * self.threads + tidx),
                total_ctas * self.threads,
            )

            # ------------------------------------------------------------------
            # Branch A: 7168-wide tail CTA (columns [5632..7168) -> fc2_norm shard)
            # Branch B: Main section (columns [0..5632) -> 3-stream wide-res + RMSNorm)
            # ------------------------------------------------------------------
            if cutlass.const_expr(self.wide_7168):
                if sub_cta == self.cluster_main:
                    self._tail_body(
                        uc_local,
                        mc_base,
                        flags_addr,
                        fc2_norm_w_addr,
                        routed_shard_addr,
                        stride_rsht,
                        m,
                        rank,
                        eps,
                        tidx,
                        warp,
                        lane,
                        tok,
                        cur,
                        nbytes,
                        total_ctas,
                        partials_smem,
                    )
                else:
                    self._main_body(
                        uc_local,
                        mc_base,
                        flags_addr,
                        streams_addr,
                        write_w_addr,
                        retain_w_addr,
                        next_read_w_addr,
                        next_norm_w_addr,
                        out_norm_addr,
                        out_raw_addr,
                        short_read_w_addr,
                        short_norm_w_addr,
                        out_short_addr,
                        stride_st,
                        stride_ss,
                        stride_ot,
                        stride_rt,
                        stride_sht,
                        m,
                        rank,
                        eps,
                        tidx,
                        warp,
                        lane,
                        sub_cta,
                        tok,
                        cur,
                        nbytes,
                        total_ctas,
                        partials_smem,
                        mbar_smem,
                    )
            else:
                self._main_body(
                    uc_local,
                    mc_base,
                    flags_addr,
                    streams_addr,
                    write_w_addr,
                    retain_w_addr,
                    next_read_w_addr,
                    next_norm_w_addr,
                    out_norm_addr,
                    out_raw_addr,
                    short_read_w_addr,
                    short_norm_w_addr,
                    out_short_addr,
                    stride_st,
                    stride_ss,
                    stride_ot,
                    stride_rt,
                    stride_sht,
                    m,
                    rank,
                    eps,
                    tidx,
                    warp,
                    lane,
                    sub_cta,
                    tok,
                    cur,
                    nbytes,
                    total_ctas,
                    partials_smem,
                    mbar_smem,
                )

        @cute.kernel
        def kernel_mxfp8(
            self,
            uc_local: Int64,
            mc_base: Int64,
            flags_addr: Int64,
            streams_addr: Int64,
            write_w_addr: Int64,
            retain_w_addr: Int64,
            next_read_w_addr: Int64,
            next_norm_w_addr: Int64,
            out_norm_addr: Int64,
            out_raw_addr: Int64,
            short_read_w_addr: Int64,
            short_norm_w_addr: Int64,
            out_short_addr: Int64,
            fc2_norm_w_addr: Int64,
            routed_shard_addr: Int64,
            out_fp8_addr: Int64,
            out_sf_addr: Int64,
            stride_st: Int64,
            stride_ss: Int64,
            stride_ot: Int64,
            stride_rt: Int64,
            stride_sht: Int64,
            stride_rsht: Int64,
            stride_qt: Int64,
            m: Int32,
            rank: Int32,
            eps: Float32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = cute.arch.lane_idx()

            storage = _cutlass_utils.SmemAllocator().allocate(self.shared_storage)
            partials_smem = storage.partials.data_ptr().toint()
            mbar_smem = storage.mbar.data_ptr().toint()

            tok_group = bidx // self.ctas_per_tok
            sub_cta = bidx - tok_group * self.ctas_per_tok
            tok = tok_group
            if cutlass.const_expr(self.finish_two_shot):
                tok = _lam.two_shot_token(tok_group, m, rank, self.world)

            if cutlass.const_expr(self.cluster_main == _CLUSTER_CTAS):
                if tidx == 0:
                    _mbar_init(mbar_smem, 1)
                    _fence_mbar_init()
                _cluster_arrive_relaxed()

            # 1. Read rotation state early (safe: producer triggered after its wait).
            cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lam.lamport_state(flags_addr)

            # 1b. Early PDL release (default ON by default).
            if cutlass.const_expr(self.early_pdl_release):
                _lam.griddepcontrol_launch_dependents()

            # 2. Re-arm dirty buffer from previous collective while slots arrive.
            total_ctas = m * self.ctas_per_tok
            _lam.clear_dirty_stages(
                uc_local,
                dirty,
                nbytes,
                dstages,
                c0,
                c1,
                c2,
                c3,
                Int32(bidx * self.threads + tidx),
                total_ctas * self.threads,
            )

            # 3. Dispatch main vs tail CTA (main CTA also emits fused MXFP8 fp8 + 128x4 sf).
            if cutlass.const_expr(self.wide_7168):
                if sub_cta == self.cluster_main:
                    self._tail_body(
                        uc_local,
                        mc_base,
                        flags_addr,
                        fc2_norm_w_addr,
                        routed_shard_addr,
                        stride_rsht,
                        m,
                        rank,
                        eps,
                        tidx,
                        warp,
                        lane,
                        tok,
                        cur,
                        nbytes,
                        total_ctas,
                        partials_smem,
                    )
                else:
                    self._main_body(
                        uc_local,
                        mc_base,
                        flags_addr,
                        streams_addr,
                        write_w_addr,
                        retain_w_addr,
                        next_read_w_addr,
                        next_norm_w_addr,
                        out_norm_addr,
                        out_raw_addr,
                        short_read_w_addr,
                        short_norm_w_addr,
                        out_short_addr,
                        stride_st,
                        stride_ss,
                        stride_ot,
                        stride_rt,
                        stride_sht,
                        m,
                        rank,
                        eps,
                        tidx,
                        warp,
                        lane,
                        sub_cta,
                        tok,
                        cur,
                        nbytes,
                        total_ctas,
                        partials_smem,
                        mbar_smem,
                        out_fp8_addr=out_fp8_addr,
                        out_sf_addr=out_sf_addr,
                        stride_qt=stride_qt,
                        tok_group=tok_group,
                    )
            else:
                self._main_body(
                    uc_local,
                    mc_base,
                    flags_addr,
                    streams_addr,
                    write_w_addr,
                    retain_w_addr,
                    next_read_w_addr,
                    next_norm_w_addr,
                    out_norm_addr,
                    out_raw_addr,
                    short_read_w_addr,
                    short_norm_w_addr,
                    out_short_addr,
                    stride_st,
                    stride_ss,
                    stride_ot,
                    stride_rt,
                    stride_sht,
                    m,
                    rank,
                    eps,
                    tidx,
                    warp,
                    lane,
                    sub_cta,
                    tok,
                    cur,
                    nbytes,
                    total_ctas,
                    partials_smem,
                    mbar_smem,
                    out_fp8_addr=out_fp8_addr,
                    out_sf_addr=out_sf_addr,
                    stride_qt=stride_qt,
                    tok_group=tok_group,
                )

        @cute.jit
        def _tail_body(
            self,
            uc_local: Int64,
            mc_base: Int64,
            flags_addr: Int64,
            fc2_norm_w_addr: Int64,
            routed_shard_addr: Int64,
            stride_rsht: Int64,
            m: Int32,
            rank: Int32,
            eps: Float32,
            tidx: Int32,
            warp: Int32,
            lane: Int32,
            tok: Int32,
            cur: Int32,
            nbytes: Int32,
            total_ctas: Int32,
            partials_smem: Int32,
        ):
            tail_active = _is_lt_i32(tidx, Int32(_LATENT_VECS))
            rl0 = Float32(0.0)
            rl1 = Float32(0.0)
            rl2 = Float32(0.0)
            rl3 = Float32(0.0)
            rl4 = Float32(0.0)
            rl5 = Float32(0.0)
            rl6 = Float32(0.0)
            rl7 = Float32(0.0)
            if tail_active != 0:
                byte_off = Int32(ML5_HIDDEN_SIZE * 2 + tidx * 16)
                rl_polled = self._poll_one_vec_f32(
                    uc_local, mc_base, cur, nbytes, tok, byte_off, rank
                )
                rl0, rl1, rl2, rl3 = rl_polled[0], rl_polled[1], rl_polled[2], rl_polled[3]
                rl4, rl5, rl6, rl7 = rl_polled[4], rl_polled[5], rl_polled[6], rl_polled[7]
            rl_f32 = [rl0, rl1, rl2, rl3, rl4, rl5, rl6, rl7]
            # Wait for producer completion BEFORE synchronizing the CTA for reduction / arrival
            # (matches _main_body's exact poll -> griddepcontrol_wait -> barrier -> arrive_count ->
            # stores -> arrive_rotate invariant so every warp in this tail CTA has passed
            # griddepcontrol.wait and finished dirty-clear + polling before tidx == 0 can arrive
            # or rotate workspace flags, and before fc2_norm_w / routed_shard are accessed).
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_wait()

            # Sum of squares across all 192 vectors (6 warps) inside this tail CTA.
            sq = Float32(0.0)
            for e in cutlass.range_constexpr(8):
                sq = _fma_f32(rl_f32[e], rl_f32[e], sq)
            w_sq = _warp_sum_f32(sq)
            if lane == 0 and warp < _TAIL_WARPS:
                _sts_f32(partials_smem + warp * 4, w_sq)
            cute.arch.barrier()

            # Overlap CTA arrival atomic with RMSNorm + output store: all warps in this CTA have
            # already passed `griddepcontrol.wait` and `cute.arch.barrier()` above.
            arr_old = Int32(0)
            if tidx == 0:
                arr_old = _lam.arrive_count(flags_addr)

            tot_sq = Float32(0.0)
            p_t = Float32(0.0)
            if lane < _TAIL_WARPS:
                p_t = _lds_f32(partials_smem + lane * 4)
            tot_sq = _warp_sum_f32(p_t)
            inv_rms = _rsqrt_rms(tot_sq, Float32(1.0 / ML5_LATENT_SIZE), eps)

            # Only threads in [rank * l_shard_vecs, (rank + 1) * l_shard_vecs) store.
            shard_start = rank * Int32(self.l_shard_vecs)
            shard_end = shard_start + Int32(self.l_shard_vecs)
            in_shard = _in_range_i32(tidx, shard_start, shard_end)
            nw_words = _ldg_v4_nc_if(in_shard, fc2_norm_w_addr + Int64(tidx) * 16)
            nw_f32 = _unpack_v4_bf16(nw_words)
            out_vals = [
                _mul_f32(_round_bf16_f32(_mul_f32(rl_f32[e], inv_rms)), nw_f32[e]) for e in range(8)
            ]
            out_words = [_lam.pack_bf16x2(out_vals[2 * i], out_vals[2 * i + 1]) for i in range(4)]

            dst_vec = tidx - shard_start
            _stg_v4_b32_if(
                in_shard,
                routed_shard_addr + Int64(tok) * stride_rsht * 2 + Int64(dst_vec) * 16,
                out_words[0],
                out_words[1],
                out_words[2],
                out_words[3],
            )
            if tidx == 0:
                _lam.arrive_rotate(
                    flags_addr,
                    arr_old,
                    total_ctas,
                    cur,
                    nbytes,
                    m,
                    self.world,
                    self.row_width,
                    not self.finish_two_shot,
                    0,
                )
            if cutlass.const_expr(self.use_pdl and not self.early_pdl_release):
                cute.arch.barrier()
                _lam.griddepcontrol_launch_dependents()

        @cute.jit
        def _main_body(
            self,
            uc_local: Int64,
            mc_base: Int64,
            flags_addr: Int64,
            streams_addr: Int64,
            write_w_addr: Int64,
            retain_w_addr: Int64,
            next_read_w_addr: Int64,
            next_norm_w_addr: Int64,
            out_norm_addr: Int64,
            out_raw_addr: Int64,
            short_read_w_addr: Int64,
            short_norm_w_addr: Int64,
            out_short_addr: Int64,
            stride_st: Int64,
            stride_ss: Int64,
            stride_ot: Int64,
            stride_rt: Int64,
            stride_sht: Int64,
            m: Int32,
            rank: Int32,
            eps: Float32,
            tidx: Int32,
            warp: Int32,
            lane: Int32,
            sub_cta: Int32,
            tok: Int32,
            cur: Int32,
            nbytes: Int32,
            total_ctas: Int32,
            partials_smem: Int32,
            mbar_smem: Int32,
            *,
            out_fp8_addr: Optional[Int64] = None,
            out_sf_addr: Optional[Int64] = None,
            stride_qt: Optional[Int64] = None,
            tok_group: Optional[Int32] = None,
        ):
            w0 = _ldg_f32(write_w_addr + Int64(0))
            w1 = _ldg_f32(write_w_addr + Int64(4))
            w2 = _ldg_f32(write_w_addr + Int64(8))
            ret0 = _ldg_f32(retain_w_addr + Int64(0))
            ret1 = _ldg_f32(retain_w_addr + Int64(4))
            ret2 = _ldg_f32(retain_w_addr + Int64(8))
            nr0 = _ldg_f32(next_read_w_addr + Int64(0))
            nr1 = _ldg_f32(next_read_w_addr + Int64(4))
            nr2 = _ldg_f32(next_read_w_addr + Int64(8))
            sr0, sr1, sr2 = Float32(0.0), Float32(0.0), Float32(0.0)
            if cutlass.const_expr(self.has_shortcut):
                sr0 = _ldg_f32(short_read_w_addr + Int64(0))
                sr1 = _ldg_f32(short_read_w_addr + Int64(4))
                sr2 = _ldg_f32(short_read_w_addr + Int64(8))

            # Number of 16-byte vectors owned per thread: 1 (cluster=4) or 2 (cluster=1).
            n_vecs = 1 if self.cluster_main == _CLUSTER_CTAS else _SINGLE_VECS_PER_THREAD
            valid_list = []
            vec_idx_list = []
            u_vecs = []
            for vi in cutlass.range_constexpr(n_vecs):
                if cutlass.const_expr(self.cluster_main == _CLUSTER_CTAS):
                    v_idx = sub_cta * Int32(_CLUSTER_VECS_PER_CTA) + tidx
                    v_ok = _is_lt_i32(tidx, Int32(_CLUSTER_VECS_PER_CTA))
                else:
                    v_idx = tidx + Int32(vi * _SINGLE_THREADS)
                    v_ok = Int32(1)
                valid_list.append(v_ok)
                vec_idx_list.append(v_idx)
                u0 = Float32(0.0)
                u1 = Float32(0.0)
                u2 = Float32(0.0)
                u3 = Float32(0.0)
                u4 = Float32(0.0)
                u5 = Float32(0.0)
                u6 = Float32(0.0)
                u7 = Float32(0.0)
                if v_ok != 0:
                    polled_u = self._poll_one_vec_f32(
                        uc_local, mc_base, cur, nbytes, tok, v_idx * Int32(16), rank
                    )
                    u0, u1, u2, u3 = polled_u[0], polled_u[1], polled_u[2], polled_u[3]
                    u4, u5, u6, u7 = polled_u[4], polled_u[5], polled_u[6], polled_u[7]
                u_vecs.append([u0, u1, u2, u3, u4, u5, u6, u7])

            # Wait for producer completion BEFORE mutating `streams` or advancing rotation flags.
            # Notice that on two-shot, `_poll_one_vec_f32` already ran BEFORE this wait so owner CTAs
            # reduced and multicast their owned rows while other CTAs polled; waiting here ensures the
            # producer (which read the workspace flags after its own wait) is fully done before
            # `streams` is overwritten or `arrive_finish` rotates `flags`.
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_wait()

            # Re-arm the previous call's dirty buffer AFTER polling (safe & hides nothing from the
            # critical poll path; guaranteed to run before `arrive_finish` rotates `cur -> dirty`).
            # Actually clearing before poll (done above) is safe because `dirty` belongs to the
            # *previous* call whose consumers finished before our producer fired launch_dependents.

            # Load 3 FP32 streams, update in registers (+ store in-place if write_streams),
            # accumulate x_next (and optional x_short), round to BF16, and compute local sum-of-sq.
            x_bf16_f32_vecs = []
            xs_bf16_f32_vecs = []
            x_raw_words_vecs = []
            local_sq_x = Float32(0.0)
            local_sq_xs = Float32(0.0)

            s_tok_base = streams_addr + Int64(tok) * stride_st * 4
            s1_off = stride_ss * 4
            s2_off = stride_ss * 8

            for vi in cutlass.range_constexpr(n_vecs):
                v_ok = valid_list[vi]
                v_idx = vec_idx_list[vi]
                u_f32 = u_vecs[vi]
                col_f32_off = Int64(v_idx) * 32  # 8 floats * 4 B

                # Stream 0 (two 16B float4 loads = 8 floats)
                s0_lo = _ldg_v4_f32_if(v_ok, s_tok_base + col_f32_off)
                s0_hi = _ldg_v4_f32_if(v_ok, s_tok_base + col_f32_off + 16)
                s0 = [
                    _fma_f32(s0_lo[0], ret0, _mul_f32(u_f32[0], w0)),
                    _fma_f32(s0_lo[1], ret0, _mul_f32(u_f32[1], w0)),
                    _fma_f32(s0_lo[2], ret0, _mul_f32(u_f32[2], w0)),
                    _fma_f32(s0_lo[3], ret0, _mul_f32(u_f32[3], w0)),
                    _fma_f32(s0_hi[0], ret0, _mul_f32(u_f32[4], w0)),
                    _fma_f32(s0_hi[1], ret0, _mul_f32(u_f32[5], w0)),
                    _fma_f32(s0_hi[2], ret0, _mul_f32(u_f32[6], w0)),
                    _fma_f32(s0_hi[3], ret0, _mul_f32(u_f32[7], w0)),
                ]
                if cutlass.const_expr(self.write_streams):
                    _stg_v4_f32_if(v_ok, s_tok_base + col_f32_off, s0[0], s0[1], s0[2], s0[3])
                    _stg_v4_f32_if(v_ok, s_tok_base + col_f32_off + 16, s0[4], s0[5], s0[6], s0[7])
                x_sum = [_mul_f32(s0[e], nr0) for e in range(8)]
                xs_sum = [_mul_f32(s0[e], sr0) for e in range(8)]

                # Stream 1
                s1_lo = _ldg_v4_f32_if(v_ok, s_tok_base + s1_off + col_f32_off)
                s1_hi = _ldg_v4_f32_if(v_ok, s_tok_base + s1_off + col_f32_off + 16)
                s1 = [
                    _fma_f32(s1_lo[0], ret1, _mul_f32(u_f32[0], w1)),
                    _fma_f32(s1_lo[1], ret1, _mul_f32(u_f32[1], w1)),
                    _fma_f32(s1_lo[2], ret1, _mul_f32(u_f32[2], w1)),
                    _fma_f32(s1_lo[3], ret1, _mul_f32(u_f32[3], w1)),
                    _fma_f32(s1_hi[0], ret1, _mul_f32(u_f32[4], w1)),
                    _fma_f32(s1_hi[1], ret1, _mul_f32(u_f32[5], w1)),
                    _fma_f32(s1_hi[2], ret1, _mul_f32(u_f32[6], w1)),
                    _fma_f32(s1_hi[3], ret1, _mul_f32(u_f32[7], w1)),
                ]
                if cutlass.const_expr(self.write_streams):
                    _stg_v4_f32_if(
                        v_ok, s_tok_base + s1_off + col_f32_off, s1[0], s1[1], s1[2], s1[3]
                    )
                    _stg_v4_f32_if(
                        v_ok, s_tok_base + s1_off + col_f32_off + 16, s1[4], s1[5], s1[6], s1[7]
                    )
                x_sum = [_fma_f32(s1[e], nr1, x_sum[e]) for e in range(8)]
                if cutlass.const_expr(self.has_shortcut):
                    xs_sum = [_fma_f32(s1[e], sr1, xs_sum[e]) for e in range(8)]

                # Stream 2
                s2_lo = _ldg_v4_f32_if(v_ok, s_tok_base + s2_off + col_f32_off)
                s2_hi = _ldg_v4_f32_if(v_ok, s_tok_base + s2_off + col_f32_off + 16)
                s2 = [
                    _fma_f32(s2_lo[0], ret2, _mul_f32(u_f32[0], w2)),
                    _fma_f32(s2_lo[1], ret2, _mul_f32(u_f32[1], w2)),
                    _fma_f32(s2_lo[2], ret2, _mul_f32(u_f32[2], w2)),
                    _fma_f32(s2_lo[3], ret2, _mul_f32(u_f32[3], w2)),
                    _fma_f32(s2_hi[0], ret2, _mul_f32(u_f32[4], w2)),
                    _fma_f32(s2_hi[1], ret2, _mul_f32(u_f32[5], w2)),
                    _fma_f32(s2_hi[2], ret2, _mul_f32(u_f32[6], w2)),
                    _fma_f32(s2_hi[3], ret2, _mul_f32(u_f32[7], w2)),
                ]
                if cutlass.const_expr(self.write_streams):
                    _stg_v4_f32_if(
                        v_ok, s_tok_base + s2_off + col_f32_off, s2[0], s2[1], s2[2], s2[3]
                    )
                    _stg_v4_f32_if(
                        v_ok, s_tok_base + s2_off + col_f32_off + 16, s2[4], s2[5], s2[6], s2[7]
                    )
                x_sum = [_fma_f32(s2[e], nr2, x_sum[e]) for e in range(8)]
                if cutlass.const_expr(self.has_shortcut):
                    xs_sum = [_fma_f32(s2[e], sr2, xs_sum[e]) for e in range(8)]

                # Round weighted sum to BF16 BEFORE RMSNorm (exact contract matching wide_residual.py).
                x_bf16 = [_round_bf16_f32(x_sum[e]) for e in range(8)]
                x_bf16_f32_vecs.append(x_bf16)
                if cutlass.const_expr(self.return_raw):
                    x_raw_words_vecs.append(
                        [_lam.pack_bf16x2(x_bf16[2 * i], x_bf16[2 * i + 1]) for i in range(4)]
                    )
                if v_ok != 0:
                    for e in cutlass.range_constexpr(8):
                        local_sq_x = _fma_f32(x_bf16[e], x_bf16[e], local_sq_x)

                if cutlass.const_expr(self.has_shortcut):
                    xs_bf16 = [_round_bf16_f32(xs_sum[e]) for e in range(8)]
                    xs_bf16_f32_vecs.append(xs_bf16)
                    if v_ok != 0:
                        for e in cutlass.range_constexpr(8):
                            local_sq_xs = _fma_f32(xs_bf16[e], xs_bf16[e], local_sq_xs)

            # Reduce (sq_x, sq_xs) across warp, then across cluster (4 CTAs) or CTA SMEM (1 CTA).
            warp_sq_x = _warp_sum_f32(local_sq_x)
            warp_sq_xs = Float32(0.0)
            if cutlass.const_expr(self.has_shortcut):
                warp_sq_xs = _warp_sum_f32(local_sq_xs)

            # Issue the CTA arrival atomic as soon as every thread has passed `griddepcontrol.wait`
            # and completed dirty-clear + polling + stream updates. Using the reduction barrier
            # below eliminates BOTH trailing `bar.sync` instructions at the end of the kernel and
            # overlaps the global atomic round-trip with the RMSNorm store phase!
            arr_old = Int32(0)
            tot_sq_x = Float32(0.0)
            tot_sq_xs = Float32(0.0)
            if cutlass.const_expr(self.cluster_main == _CLUSTER_CTAS):
                # Synchronize all threads in this CTA BEFORE issuing `arrive_count` / `st.async`
                # so every thread's `clear_dirty_stages` and polling stores are strictly visible
                # before CTA 0 signals arrival (note: `_cluster_wait()` only synchronizes across
                # the earlier `_cluster_arrive_relaxed()` before `clear_dirty_stages`!).
                cute.arch.barrier()
                _cluster_wait()
                if tidx == 0:
                    if cutlass.const_expr(self.has_shortcut):
                        _mbar_arrive_expect_tx(mbar_smem, self.main_parts * 8)
                    else:
                        _mbar_arrive_expect_tx(mbar_smem, self.main_parts * 4)
                if cutlass.const_expr(self.has_shortcut):
                    slot_off = (sub_cta * Int32(_CLUSTER_WARPS) + warp) * Int32(8)
                    if lane < _CLUSTER_CTAS:
                        _st_async_v2_f32(
                            partials_smem + slot_off, lane, mbar_smem, warp_sq_x, warp_sq_xs
                        )
                else:
                    slot_off = (sub_cta * Int32(_CLUSTER_WARPS) + warp) * Int32(4)
                    if lane < _CLUSTER_CTAS:
                        _st_async_f32(partials_smem + slot_off, lane, mbar_smem, warp_sq_x)
                # Issue the global arrival atomic AFTER `_st_async_*` (never before!) so warp 0
                # sends its DSMEM partial immediately without stalling all 4 cluster CTAs on an
                # L2/HBM atomic round-trip; placing it after `_mbar_wait_cluster` overlaps the
                # atomic latency cleanly with warp-shuffle reduction + RMSNorm + output stores.
                _mbar_wait_cluster(mbar_smem)
                if tidx == 0:
                    arr_old = _lam.arrive_count(flags_addr)
                if cutlass.const_expr(self.has_shortcut):
                    # Parallel warp-shuffle reduction over all 24 partials (24 < 32 lanes):
                    # 1 SMEM load + 5 register shuffles instead of 48 serialized SMEM loads + adds!
                    p_x = Float32(0.0)
                    p_xs = Float32(0.0)
                    if lane < self.main_parts:
                        p_x = _lds_f32(partials_smem + lane * 8)
                        p_xs = _lds_f32(partials_smem + lane * 8 + 4)
                    tot_sq_x = _warp_sum_f32(p_x)
                    tot_sq_xs = _warp_sum_f32(p_xs)
                else:
                    p_x = Float32(0.0)
                    if lane < self.main_parts:
                        p_x = _lds_f32(partials_smem + lane * 4)
                    tot_sq_x = _warp_sum_f32(p_x)
            else:
                if lane == 0:
                    if cutlass.const_expr(self.has_shortcut):
                        _sts_f32(partials_smem + warp * 8, warp_sq_x)
                        _sts_f32(partials_smem + warp * 8 + 4, warp_sq_xs)
                    else:
                        _sts_f32(partials_smem + warp * 4, warp_sq_x)
                cute.arch.barrier()
                if tidx == 0:
                    arr_old = _lam.arrive_count(flags_addr)
                if cutlass.const_expr(self.has_shortcut):
                    p_x = Float32(0.0)
                    p_xs = Float32(0.0)
                    if lane < self.main_parts:
                        p_x = _lds_f32(partials_smem + lane * 8)
                        p_xs = _lds_f32(partials_smem + lane * 8 + 4)
                    tot_sq_x = _warp_sum_f32(p_x)
                    tot_sq_xs = _warp_sum_f32(p_xs)
                else:
                    p_x = Float32(0.0)
                    if lane < self.main_parts:
                        p_x = _lds_f32(partials_smem + lane * 4)
                    tot_sq_x = _warp_sum_f32(p_x)

            inv_rms_x = _rsqrt_rms(tot_sq_x, Float32(1.0 / ML5_HIDDEN_SIZE), eps)
            inv_rms_xs = Float32(0.0)
            if cutlass.const_expr(self.has_shortcut):
                inv_rms_xs = _rsqrt_rms(tot_sq_xs, Float32(1.0 / ML5_HIDDEN_SIZE), eps)

            # Apply RMSNorm weights and write x_norm (+ optional x_raw, x_short_norm).
            for vi in cutlass.range_constexpr(n_vecs):
                v_ok = valid_list[vi]
                v_idx = vec_idx_list[vi]
                col_bf16_off = Int64(v_idx) * 16

                if cutlass.const_expr(self.return_raw):
                    rw_words = x_raw_words_vecs[vi]
                    _stg_v4_b32_if(
                        v_ok,
                        out_raw_addr + Int64(tok) * stride_rt * 2 + col_bf16_off,
                        rw_words[0],
                        rw_words[1],
                        rw_words[2],
                        rw_words[3],
                    )

                nw_f32 = _unpack_v4_bf16(_ldg_v4_nc_if(v_ok, next_norm_w_addr + col_bf16_off))
                x_bf16 = x_bf16_f32_vecs[vi]
                y = [
                    _mul_f32(_round_bf16_f32(_mul_f32(x_bf16[e], inv_rms_x)), nw_f32[e])
                    for e in range(8)
                ]
                if cutlass.const_expr(self.emit_bf16_norm):
                    y_words = [_lam.pack_bf16x2(y[2 * i], y[2 * i + 1]) for i in range(4)]
                    _stg_v4_b32_if(
                        v_ok,
                        out_norm_addr + Int64(tok) * stride_ot * 2 + col_bf16_off,
                        y_words[0],
                        y_words[1],
                        y_words[2],
                        y_words[3],
                    )
                if cutlass.const_expr(self.emit_mxfp8):
                    # Round y to exact BF16-quantized FP32 (matching `out_norm` BF16 ->
                    # `trtllm::mxfp8_quantize` / `_mxfp8_quant_block_32` bit-for-bit!).
                    y_q = (
                        _unpack_v4_bf16(y_words)
                        if cutlass.const_expr(self.emit_bf16_norm)
                        else [_round_bf16_f32(y[e]) for e in range(8)]
                    )
                    q_w0, q_w1, sf_u32 = _mxfp8_block32_quant_v8(
                        y_q[0],
                        y_q[1],
                        y_q[2],
                        y_q[3],
                        y_q[4],
                        y_q[5],
                        y_q[6],
                        y_q[7],
                    )
                    _stg_v2_b32_if(
                        v_ok,
                        out_fp8_addr + Int64(tok) * stride_qt + Int64(v_idx) * 8,
                        q_w0,
                        q_w1,
                    )
                    sf_store_ok = _is_halfwarp_leader_and_valid(v_ok, lane)
                    kb4 = v_idx >> Int32(4)
                    sf_off = _r128c4_sf_word_byte_off(tok, kb4)
                    _stg_u32_if(sf_store_ok, out_sf_addr + sf_off, sf_u32)

                if cutlass.const_expr(self.has_shortcut):
                    snw_f32 = _unpack_v4_bf16(_ldg_v4_nc_if(v_ok, short_norm_w_addr + col_bf16_off))
                    xs_bf16 = xs_bf16_f32_vecs[vi]
                    ys = [
                        _mul_f32(_round_bf16_f32(_mul_f32(xs_bf16[e], inv_rms_xs)), snw_f32[e])
                        for e in range(8)
                    ]
                    ys_words = [_lam.pack_bf16x2(ys[2 * i], ys[2 * i + 1]) for i in range(4)]
                    _stg_v4_b32_if(
                        v_ok,
                        out_short_addr + Int64(tok) * stride_sht * 2 + col_bf16_off,
                        ys_words[0],
                        ys_words[1],
                        ys_words[2],
                        ys_words[3],
                    )

            # Inline zero-fill of trailing padded scale rows [m .. pad_up(m, 128)) in 128x4 layout.
            # Distributed uniformly across all main CTAs (stride = m * cluster_main * threads)
            # with aligned 32-bit stores (44 u32 words per padded row; zero extra kernel launch!).
            if cutlass.const_expr(self.emit_mxfp8):
                padded_m = ((m + Int32(127)) >> Int32(7)) << Int32(7)
                pad_words = (padded_m - m) * Int32(_MXFP8_K_TILES4)
                main_cta_idx = tok_group * Int32(self.cluster_main) + sub_cta
                z_gid = main_cta_idx * Int32(self.threads) + tidx
                z_stride = m * Int32(self.cluster_main * self.threads)
                z_idx = z_gid
                while z_idx < pad_words:
                    p_rel = z_idx // Int32(_MXFP8_K_TILES4)
                    p_kb4 = z_idx - p_rel * Int32(_MXFP8_K_TILES4)
                    p_row = m + p_rel
                    p_off = _r128c4_sf_word_byte_off(p_row, p_kb4)
                    _stg_u32_zero(out_sf_addr + p_off)
                    z_idx = z_idx + z_stride

            # Rotate workspace state on the final CTA using `arr_old` issued before the stores
            # (zero extra bar.sync when early_pdl_release is active!).
            if tidx == 0:
                _lam.arrive_rotate(
                    flags_addr,
                    arr_old,
                    total_ctas,
                    cur,
                    nbytes,
                    m,
                    self.world,
                    self.row_width,
                    not self.finish_two_shot,
                    0,
                )
            if cutlass.const_expr(self.use_pdl and not self.early_pdl_release):
                cute.arch.barrier()
                _lam.griddepcontrol_launch_dependents()

    Ml5LamportWideResFinishKernel.kernel.set_name_prefix(
        Ml5LamportWideResFinishKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )
    Ml5LamportWideResFinishKernel.kernel_mxfp8.set_name_prefix(
        f"{Ml5LamportWideResFinishKernel.__name__}_mxfp8",
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    @functools.cache
    def _compiled_wide_res_finish(
        world: int,
        chunk: int,
        cluster_main: int,
        finish_two_shot: bool,
        two_shot_bits: bool,
        write_streams: bool,
        return_raw: bool,
        has_shortcut: bool,
        wide_7168: bool,
        use_pdl: bool,
        early_pdl_release: bool,
        device_index: int,
    ):
        device = torch.device("cuda", device_index)
        kernel = Ml5LamportWideResFinishKernel(
            world,
            chunk,
            cluster_main=cluster_main,
            finish_two_shot=finish_two_shot,
            two_shot_bits=two_shot_bits,
            write_streams=write_streams,
            return_raw=return_raw,
            has_shortcut=has_shortcut,
            wide_7168=wide_7168,
            use_pdl=use_pdl,
            early_pdl_release=early_pdl_release,
        )
        a = Int64(1 << 20)
        return cute.compile(
            kernel,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            Int64(3 * ML5_HIDDEN_SIZE),
            Int64(ML5_HIDDEN_SIZE),
            Int64(ML5_HIDDEN_SIZE),
            Int64(ML5_HIDDEN_SIZE),
            Int64(ML5_HIDDEN_SIZE),
            Int64(ML5_LATENT_SIZE // world),
            Int32(1),
            Int32(0),
            Float32(1e-6),
            _cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
        )

    @functools.cache
    def _compiled_wide_res_finish_mxfp8(
        world: int,
        chunk: int,
        cluster_main: int,
        finish_two_shot: bool,
        two_shot_bits: bool,
        write_streams: bool,
        return_raw: bool,
        has_shortcut: bool,
        wide_7168: bool,
        use_pdl: bool,
        early_pdl_release: bool,
        emit_bf16_norm: bool,
        device_index: int,
    ):
        device = torch.device("cuda", device_index)
        kernel = Ml5LamportWideResFinishKernel(
            world,
            chunk,
            cluster_main=cluster_main,
            finish_two_shot=finish_two_shot,
            two_shot_bits=two_shot_bits,
            write_streams=write_streams,
            return_raw=return_raw,
            has_shortcut=has_shortcut,
            wide_7168=wide_7168,
            use_pdl=use_pdl,
            early_pdl_release=early_pdl_release,
            emit_mxfp8=True,
            emit_bf16_norm=emit_bf16_norm,
        )
        a = Int64(1 << 20)
        return cute.compile(
            kernel.call_mxfp8,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            a,
            Int64(3 * ML5_HIDDEN_SIZE),
            Int64(ML5_HIDDEN_SIZE),
            Int64(ML5_HIDDEN_SIZE),
            Int64(ML5_HIDDEN_SIZE),
            Int64(ML5_HIDDEN_SIZE),
            Int64(ML5_LATENT_SIZE // world),
            Int64(ML5_HIDDEN_SIZE),
            Int32(1),
            Int32(0),
            Float32(1e-6),
            _cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
        )


# ---------------------------------------------------------------------------
# Host launcher API
# ---------------------------------------------------------------------------


def _ensure_f32_factor3(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy fast path for precomputed FP32 contiguous 3-element connection factors."""
    if t.dtype == torch.float32 and t.is_contiguous() and t.numel() == 3:
        return t
    return t.float().reshape(3).contiguous()


def ml5_lamport_wide_res_finish(
    workspace: Ml5LamportWorkspace,
    streams: torch.Tensor,
    write_w: torch.Tensor,
    retain_w: torch.Tensor,
    next_read_w: torch.Tensor,
    next_norm_w: torch.Tensor,
    eps: float,
    *,
    one_shot: bool = True,
    cpp_one_shot: Optional[bool] = None,
    short_read_w: Optional[torch.Tensor] = None,
    short_norm_w: Optional[torch.Tensor] = None,
    return_raw: bool = False,
    write_streams: bool = True,
    fc2_norm_w: Optional[torch.Tensor] = None,
    routed_normed_shard_out: Optional[torch.Tensor] = None,
    use_pdl: Optional[bool] = None,
    early_pdl_release: Optional[bool] = None,
    emit_mxfp8: bool = False,
    emit_bf16_norm: bool = True,
) -> tuple:
    """Launch :class:`Ml5LamportWideResFinishKernel` on the current CUDA stream.

    Args:
        workspace: :class:`Ml5LamportWorkspace` holding the pushed Lamport slots from
            :func:`run_bf16_gemm_ar_push` (and MoE finalize in 7168-wide mode).
        streams: ``[T, 3, 5632]`` contiguous FP32 wide-residual streams (mutated in-place when
            ``write_streams=True``).
        write_w, retain_w, next_read_w: FP32 connection factors (3 elements).
        next_norm_w: ``[5632]`` contiguous BF16 RMSNorm weight.
        eps: RMSNorm epsilon.
        one_shot: transport used by the producer(s).
        cpp_one_shot: C++ MNNVL reduction chunking rule to match (defaults to ``one_shot``).
        short_read_w, short_norm_w: optional shortcut read factors + ``[5632]`` BF16 weight.
        return_raw: if ``True``, also allocate and return unnormalized BF16 ``x_next [T, 5632]``.
        write_streams: ``False`` on block 55 final readout boundary.
        fc2_norm_w: if provided (``[1536]`` BF16), activates 7168-wide mode finishing columns
            ``[5632..7168)`` and writing ``routed_normed_shard [T, 1536 // world]``.
        routed_normed_shard_out: optional preallocated destination ``[T, 1536 // world]`` BF16
            (may be a row-strided slice such as ``moe_down_in[:, K_shared:]`` with ``stride(1) == 1``
            and 16B-aligned row stride).
        use_pdl: launch with Programmatic Dependent Launch (defaults to ``get_env_enable_pdl()``).
        emit_mxfp8: if ``True``, fuse per-32 E4M3 MXFP8 quantization + 128x4-swizzled UE8M0 scale
            output (with inline padded-row zero-fill) into the epilogue and return a 6-tuple
            appending ``(out_fp8, out_sf)``. When ``False`` (default), invokes the byte-identical
            BF16 specialization and returns the legacy 5-tuple.
        emit_bf16_norm: when ``emit_mxfp8=True``, whether to also materialize BF16 ``x_next_norm``
            (default ``True``; set ``False`` to skip the BF16 ``out_norm`` HBM write when the
            downstream consumer reads only ``(out_fp8, out_sf)``).

    Returns:
        When ``emit_mxfp8=False`` (default):
        ``(streams, x_next_norm, x_raw_or_None, x_short_norm_or_None, routed_normed_shard_or_None)``.
        When ``emit_mxfp8=True``:
        ``(streams, x_next_norm_or_None, x_raw_or_None, x_short_norm_or_None, routed_normed_shard_or_None, (out_fp8,
        out_sf))``.
    """
    if not _HAS_CUTEDSL:
        raise RuntimeError("ml5_lamport_wide_res_finish requires cutlass CuTe-DSL runtime")
    if streams.dim() != 3 or streams.shape[1] != 3 or streams.shape[2] != ML5_HIDDEN_SIZE:
        raise ValueError(
            f"Expected streams [T, 3, {ML5_HIDDEN_SIZE}] FP32, got {tuple(streams.shape)}"
        )
    if not streams.is_cuda or streams.dtype != torch.float32 or streams.stride(2) != 1:
        raise ValueError("streams must be a CUDA FP32 tensor with unit inner stride")
    if not emit_mxfp8 and not emit_bf16_norm:
        raise ValueError("emit_bf16_norm=False requires emit_mxfp8=True")

    rows = int(streams.shape[0])
    has_shortcut = short_read_w is not None and short_norm_w is not None
    wide_7168 = fc2_norm_w is not None
    l_shard = ML5_LATENT_SIZE // workspace.world

    if rows == 0:
        empty_h = streams.new_empty((0, ML5_HIDDEN_SIZE), dtype=torch.bfloat16)
        empty_l = (
            routed_normed_shard_out
            if routed_normed_shard_out is not None
            else streams.new_empty((0, l_shard), dtype=torch.bfloat16)
        )
        if emit_mxfp8:
            empty_fp8 = streams.new_empty((0, ML5_HIDDEN_SIZE), dtype=torch.float8_e4m3fn)
            empty_sf = streams.new_empty((0,), dtype=torch.uint8)
            return (
                streams,
                (empty_h if emit_bf16_norm else None),
                (empty_h if return_raw else None),
                (empty_h if has_shortcut else None),
                (empty_l if wide_7168 else None),
                (empty_fp8, empty_sf),
            )
        return (
            streams,
            empty_h,
            (empty_h if return_raw else None),
            (empty_h if has_shortcut else None),
            (empty_l if wide_7168 else None),
        )
    if rows > MAX_FUSED_FINISH_ROWS:
        raise ValueError(
            f"ml5_lamport_wide_res_finish supports T <= {MAX_FUSED_FINISH_ROWS}, got T={rows}"
        )

    row_width = ML5_PACKED_WIDTH if wide_7168 else ML5_HIDDEN_SIZE
    _lam._check_workspace_bounds(workspace, rows, row_width, one_shot)

    out_norm: Optional[torch.Tensor]
    if emit_bf16_norm:
        out_norm = torch.empty((rows, ML5_HIDDEN_SIZE), dtype=torch.bfloat16, device=streams.device)
    else:
        out_norm = None

    out_fp8: Optional[torch.Tensor] = None
    out_sf: Optional[torch.Tensor] = None
    if emit_mxfp8:
        out_fp8 = torch.empty(
            (rows, ML5_HIDDEN_SIZE), dtype=torch.float8_e4m3fn, device=streams.device
        )
        out_sf = torch.empty(
            (_swizzled_sf_numel(rows, ML5_HIDDEN_SIZE),), dtype=torch.uint8, device=streams.device
        )

    dummy_buf = out_norm if out_norm is not None else out_fp8
    assert dummy_buf is not None
    out_raw = (
        torch.empty((rows, ML5_HIDDEN_SIZE), dtype=torch.bfloat16, device=streams.device)
        if return_raw
        else dummy_buf
    )
    out_short = (
        torch.empty((rows, ML5_HIDDEN_SIZE), dtype=torch.bfloat16, device=streams.device)
        if has_shortcut
        else dummy_buf
    )
    if wide_7168:
        if routed_normed_shard_out is not None:
            if (
                routed_normed_shard_out.shape != (rows, l_shard)
                or routed_normed_shard_out.dtype != torch.bfloat16
                or routed_normed_shard_out.stride(1) != 1
                or (routed_normed_shard_out.data_ptr() % 16) != 0
                or ((routed_normed_shard_out.stride(0) * 2) % 16) != 0
            ):
                raise ValueError(
                    "routed_normed_shard_out must be 16B-aligned BF16 [T, 1536 // world] with unit inner stride"
                )
            out_routed = routed_normed_shard_out
        else:
            out_routed = torch.empty((rows, l_shard), dtype=torch.bfloat16, device=streams.device)
    else:
        out_routed = dummy_buf

    ww = _ensure_f32_factor3(write_w)
    retw = _ensure_f32_factor3(retain_w)
    nrw = _ensure_f32_factor3(next_read_w)
    nw = next_norm_w if next_norm_w.is_contiguous() else next_norm_w.contiguous()
    srw = _ensure_f32_factor3(short_read_w) if has_shortcut else nrw
    snw = (
        (short_norm_w if short_norm_w.is_contiguous() else short_norm_w.contiguous())
        if has_shortcut
        else nw
    )
    fnw = (
        (fc2_norm_w if fc2_norm_w.is_contiguous() else fc2_norm_w.contiguous()) if wide_7168 else nw
    )

    eff_cpp_one_shot = one_shot if cpp_one_shot is None else bool(cpp_one_shot)
    two_shot_bits = bool(one_shot and not eff_cpp_one_shot)
    chunk = reduce_chunk(workspace.world, eff_cpp_one_shot)
    cluster_main = select_cluster_size(rows, wide_7168=wide_7168)
    pdl = _default_pdl() if use_pdl is None else bool(use_pdl)
    early_rel = (
        (lamport_finish_opt_enabled() and pdl)
        if early_pdl_release is None
        else (bool(early_pdl_release) and pdl)
    )
    dev_idx = 0 if streams.device.index is None else int(streams.device.index)

    if emit_mxfp8:
        assert out_fp8 is not None and out_sf is not None
        compiled_mx = _compiled_wide_res_finish_mxfp8(
            workspace.world,
            chunk,
            cluster_main,
            not one_shot,
            two_shot_bits,
            bool(write_streams),
            bool(return_raw),
            bool(has_shortcut),
            bool(wide_7168),
            pdl,
            early_rel,
            bool(emit_bf16_norm),
            dev_idx,
        )
        compiled_mx(
            Int64(workspace.uc_local),
            Int64(workspace.mc_base),
            Int64(workspace.flags.data_ptr()),
            Int64(streams.data_ptr()),
            Int64(ww.data_ptr()),
            Int64(retw.data_ptr()),
            Int64(nrw.data_ptr()),
            Int64(nw.data_ptr()),
            Int64(dummy_buf.data_ptr()),
            Int64(out_raw.data_ptr()),
            Int64(srw.data_ptr()),
            Int64(snw.data_ptr()),
            Int64(out_short.data_ptr()),
            Int64(fnw.data_ptr()),
            Int64(out_routed.data_ptr()),
            Int64(out_fp8.data_ptr()),
            Int64(out_sf.data_ptr()),
            Int64(streams.stride(0)),
            Int64(streams.stride(1)),
            Int64(dummy_buf.stride(0)),
            Int64(out_raw.stride(0)),
            Int64(out_short.stride(0)),
            Int64(out_routed.stride(0)),
            Int64(out_fp8.stride(0)),
            Int32(rows),
            Int32(workspace.rank),
            Float32(float(eps)),
            _cuda.CUstream(torch.cuda.current_stream(streams.device).cuda_stream),
        )
        return (
            streams,
            out_norm,
            (out_raw if return_raw else None),
            (out_short if has_shortcut else None),
            (out_routed if wide_7168 else None),
            (out_fp8, out_sf),
        )

    assert out_norm is not None
    compiled = _compiled_wide_res_finish(
        workspace.world,
        chunk,
        cluster_main,
        not one_shot,
        two_shot_bits,
        bool(write_streams),
        bool(return_raw),
        bool(has_shortcut),
        bool(wide_7168),
        pdl,
        early_rel,
        dev_idx,
    )
    compiled(
        Int64(workspace.uc_local),
        Int64(workspace.mc_base),
        Int64(workspace.flags.data_ptr()),
        Int64(streams.data_ptr()),
        Int64(ww.data_ptr()),
        Int64(retw.data_ptr()),
        Int64(nrw.data_ptr()),
        Int64(nw.data_ptr()),
        Int64(out_norm.data_ptr()),
        Int64(out_raw.data_ptr()),
        Int64(srw.data_ptr()),
        Int64(snw.data_ptr()),
        Int64(out_short.data_ptr()),
        Int64(fnw.data_ptr()),
        Int64(out_routed.data_ptr()),
        Int64(streams.stride(0)),
        Int64(streams.stride(1)),
        Int64(out_norm.stride(0)),
        Int64(out_raw.stride(0)),
        Int64(out_short.stride(0)),
        Int64(out_routed.stride(0)),
        Int32(rows),
        Int32(workspace.rank),
        Float32(float(eps)),
        _cuda.CUstream(torch.cuda.current_stream(streams.device).cuda_stream),
    )
    return (
        streams,
        out_norm,
        (out_raw if return_raw else None),
        (out_short if has_shortcut else None),
        (out_routed if wide_7168 else None),
    )


__all__ = [
    "CLUSTER_THRESHOLD_ROWS",
    "MAX_FUSED_FINISH_ROWS",
    "ML5_HIDDEN_SIZE",
    "ML5_LATENT_SIZE",
    "ML5_PACKED_WIDTH",
    "lamport_wide_res_finish_reference",
    "ml5_lamport_wide_res_finish",
    "select_cluster_size",
]
if _HAS_CUTEDSL:
    __all__.append("Ml5LamportWideResFinishKernel")
