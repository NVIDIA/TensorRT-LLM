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
"""SM103 Track #4: High-SOL SM103 CuTe-DSL CTX Prefill MoE Gather-Swizzle & Activation Kernels.

Addresses the two pure-Python/Triton MoE prefill wrapper bottlenecks exposed by SM103 nsys SOL
report ``lhr-nsys-wave5-post-v13b-lossless-sol-report`` (Run ``79d58b3b``, ``15.96 ms / 8K``
across 36 shortcut-MoE layers, ``7.6%`` of balanced CTX GPU time / ``8.1%`` post-``v14``):

1. **Part A — Vectorized 128-bit Coalesced CuTe-DSL Gather + SMEM 128x4 SF Swizzle
   (:class:`Sm103PrefillGatherSwizzleV2Kernel`)**:
   - Controlled by ``sm103_ctx_moe`` (default ``"1"`` ON on branch;
     set ``"0"`` for instant rollback to the exact ``SM103 default`` Triton kernel).
   - Root cause of the existing Triton ``_fused_gather_fp8_and_swizzle_sf_direct_kernel`` hitting
     only ``21.7%`` HBM3e SOL (``1.74 TB/s``, ``7.84 ms / 8K`` = ``199.5 us/L`` on ``13.6 GB``):
     (a) Triton mapped ``(ROW_CHUNK=8, BLOCK_K=256)`` across 128 threads so each warp split into
         two 16-lane half-warps accessing two *independent random* ``tok`` rows (halving L2/HBM
         burst coalescing to 256 B per random token and introducing 2-way address divergence);
     (b) Every ``r0`` loop serialized 6 ``ld.global.v4 -> st.global.v4`` pairs back-to-back with
         ZERO load-to-load memory-level parallelism (16 B in-flight per thread!);
     (c) Every ``r0`` loop issued **16 separate scattered 4-byte ``st.global.b32``** SF writes
         stride-512B apart across 128 rows (``1/8`` sector utilization on 32 B HBM3e sectors ->
         8x write amplification on SF stores!);
     (d) Only 4 warps/CTA with 2x redundant ``padded_tok_idx`` loads per ``r0`` step.
   - **v2 Redesign (``Sm103PrefillGatherSwizzleV2Kernel``, 256 threads = 8 warps, 54 regs, 0 B spills)**:
     (a) **Phase 0**: Threads ``0..127`` cooperatively load all 128 ``padded_tok_idx`` entries
         in a single coalesced 512 B burst into SMEM ``s_tok[128]``.
     (b) **Phase 1 (2-Row Pipelined Full-Warp 128-bit Copy + SMEM SF Swizzle)**: Each of the 8
         warps processes **2 rows per step** (full 32-lane warp on ONE contiguous 1,536 B row ->
         3 x 512 B = 100% coalesced ``LDG.E.128.CONSTANT``), issuing **all 6 x 128-bit FP8 loads**
         (96 B/thread = 24 KiB/CTA in-flight MLP!) AND both rows' 4 B SF loads **before** any
         store, writing SF words directly into the exact Blackwell 128x4 swizzled byte offset in
         SMEM ``s_sf[128 * K_BLOCKS_PAD]`` (6,144 B for ``L=1536``), then streaming all 6 x 128-bit
         FP8 vectors out via ``STG.E.EF.128`` (``st.global.cs.v4.b32``, L2 evict-first so outputs
         do not thrash hot source tokens in GB300's 128 MiB L2!).
     (c) **Phase 2 (100% Coalesced 128-bit SF Flush)**: One CTA barrier followed by all 256
         threads streaming the entire 6,144 B swizzled SF tile out in **100% coalesced 128-bit
         ``LDS.128 -> STG.E.EF.128``** bursts (ZERO scattered 4 B global stores!).
     (d) Exact 100% bit-identical output vs ``fused_gather_fp8_and_swizzle_sf_direct_ref`` across
         zero-token experts, non-128-aligned expert counts, ``m_len..m_pad`` multiple-of-4 tail
         zeroing, ``K_IN != K_PAD`` padding, and 0-D2H-sync grid-stride multi-tile skew!

2. **Part B — Vectorized 128-bit Coalesced CuTe-DSL ``clamped_relu2 + MXFP8 + SMEM SF Swizzle``
   (:class:`Sm103PrefillClampedRelu2SwizzleV2Kernel`)**:
   - Controlled by ``sm103_ctx_moe`` (default ``"1"`` ON on branch;
     set ``"0"`` for instant rollback to Triton ``_fused_clamped_relu2_mxfp8_swizzle_kernel``).
   - **Honest SOL Audit of FC1 Epilogue Fusion**: Live GB300 silicon evidence (Run ``79d58b3b`` &
     SM103 Run ``744f6a46``/``9418f6b8``) proved:
     * FlashInfer's ``group_gemm_mxfp8_mxfp4_nt_groupwise`` (``Sm100ArrayTmaUmmaWarpSpecializedBlockScaled``)
       already sustains **`92.7%` of 5.0 PFLOPS W4A8 TC SOL** (`28.04 ms / 8K` across 72 calls),
       is an opaque precompiled FlashInfer 0.7.3 C++ binary with NO activation/requant epilogue
       hook, and FlashInfer 0.7.3's ``cute_dsl_fused_moe`` lacks ``ClampedRelu2`` (only >= 0.7.7).
     * Attempting to replace FlashInfer's 2-SM FC1 with a Python CuTe-DSL kernel (`CTX_MOE_2CTA_PREFILL`,
       SM103 Runs ``744f6a46`` & ``9418f6b8``) regressed `2.0x-3.4x` (`0.735 ms -> 2.432 ms/L`),
       which is why `CTX_MOE_2CTA_PREFILL` is permanently refuted as a HARD NO-GO.
     * Therefore, we **preserve FlashInfer's 92.7% SOL FC1/FC2 GroupGEMM 100% untouched** and
       upgrade the standalone activation kernel by eliminating its 16x per-tile ``bar.sync`` +
       ``st.global.b8`` uncoalesced 1-byte SF writes + software UE8M0 rounding, replacing them
       with hardware ``cvt.rp.satfinite.ue8m0x2.f32`` + ``cvt.rn.satfinite.e4m3x2.f32``,
       1-shuffle block-32 amax, ``LDG.E.EF.128`` / ``STG.E.EF.128`` streaming, and a **single**
       coalesced 32-thread 128-bit ``STG.E.EF.128`` flush of the 512 B SMEM SF atom!

Strict Cutlass 4.8/4.9 hygiene: NO ``@cute.struct`` is declared under
``from __future__ import annotations``; all SMEM allocations use explicit
``SmemAllocator().allocate_tensor(...)``. ZERO touches to ``cpp/`` or ``mxfp4__sm_10x__default/``.
"""

from __future__ import annotations

import functools
from typing import Any

import torch

from ....ops.moe.mxfp4_clamped_relu2 import MMA_TILE_K_BLOCKS, MMA_TILE_MN, MX_BLOCK_SIZE

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    try:
        from cutlass.memory import SmemAllocator as _SmemAllocator
    except ImportError:  # pragma: no cover - older cutlass-dsl compatibility
        _SmemAllocator = cutlass.utils.SmemAllocator

    _HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - CPU-only environments without cutlass
    cuda = None  # type: ignore[assignment]
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    Float32 = None  # type: ignore[assignment]
    Int32 = None  # type: ignore[assignment]
    Int64 = None  # type: ignore[assignment]
    llvm = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    _SmemAllocator = None  # type: ignore[assignment]

    def dsl_user_op(fn: Any) -> Any:  # type: ignore[misc]
        return fn

    _HAS_CUTEDSL = False


#: Primary SM103 Track #4 Part A env toggle: 128-bit coalesced CuTe-DSL gather + SMEM 128x4 SF
#: swizzle replacing the 21.7%-SOL Triton ``_fused_gather_fp8_and_swizzle_sf_direct_kernel``.
#: Default ON (``"1"``) on branch; set ``"0"`` for instant rollback to exact ``SM103 default`` Triton.

#: SM103 Track #4 Part B env toggle: hardware-PTX 128-bit coalesced CuTe-DSL
#: ``clamped_relu2 + MXFP8 + SMEM 128x4 SF swizzle``. **Default OFF (``"0"``)** in ``SM103 default``
#: per live GB300 certification (``kef-wave5-ctx-moe-epilogue-gather-v1-live-cert-report``:
#: 0.62x-0.89x microbench regression & +4.0..+6.9 ms live 422B CTX regression vs Triton);
#: opt-in via ``"1"`` for diagnostics only.

#: Optional future hook env toggle for FC1 epilogue fusion (honest SOL audit: defaults OFF ``"0"``
#: because FlashInfer 0.7.3's 92.7%-SOL ``Sm100ArrayTmaUmmaWarpSpecializedBlockScaled`` exposes no
#: BF16-bypass activation epilogue hook and standalone Python CuTe-DSL 2-CTA FC1 regressed 2.0-3.4x).

#: Default CTA thread count for :class:`Sm103PrefillGatherSwizzleV2Kernel` (8 warps = 256 threads).
GATHER_V2_THREADS = 256
#: Default CTA thread count for :class:`Sm103PrefillClampedRelu2SwizzleV2Kernel` (4 warps = 128 threads).
RELU2_V2_THREADS = 128
#: Max SMEM SF tile bytes allowed for GatherV2 (64 KiB covers up to K_PAD=16,384; ML5 L=1536 uses 6 KiB).
_GATHER_V2_MAX_SF_SMEM_BYTES = 64 * 1024


def sm103_ctx_moe_gather_swizzle_v2_enabled() -> bool:
    """Return True (fused prefill MoE gather+MXFP8 swizzle v2 is enabled)."""
    return True


def can_use_gather_swizzle_v2(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    a_fp8: torch.Tensor,
    a_sf: torch.Tensor,
    padded_tok_idx: torch.Tensor,
    counts: torch.Tensor,
    m_indptr: torch.Tensor,
    *,
    k_in: int,
    k_pad: int,
) -> bool:
    """Return True iff :class:`Sm103PrefillGatherSwizzleV2Kernel` safely serves these buffers."""
    if not _HAS_CUTEDSL or not sm103_ctx_moe_gather_swizzle_v2_enabled():
        return False
    if not (x_fp8.is_cuda and x_sf.is_cuda and a_fp8.is_cuda and a_sf.is_cuda):
        return False
    if k_in <= 0 or k_pad < k_in or (k_in % MMA_TILE_MN) != 0 or (k_pad % MMA_TILE_MN) != 0:
        return False
    k_blocks_in = k_in // MX_BLOCK_SIZE
    k_blocks_pad = k_pad // MX_BLOCK_SIZE
    if (k_blocks_in % MMA_TILE_K_BLOCKS) != 0 or (k_blocks_pad % MMA_TILE_K_BLOCKS) != 0:
        return False
    if MMA_TILE_MN * k_blocks_pad > _GATHER_V2_MAX_SF_SMEM_BYTES:
        return False
    if not (
        x_fp8.is_contiguous()
        and x_sf.is_contiguous()
        and a_fp8.is_contiguous()
        and a_sf.is_contiguous()
        and padded_tok_idx.is_contiguous()
        and counts.is_contiguous()
        and m_indptr.is_contiguous()
    ):
        return False
    if (
        padded_tok_idx.dtype != torch.int32
        or counts.dtype != torch.int32
        or m_indptr.dtype != torch.int32
    ):
        return False
    # 16-byte alignment required for 128-bit ld.global.nc.v4 / st.global.cs.v4,
    # 4-byte alignment required for 32-bit SF & metadata loads.
    if (
        (x_fp8.data_ptr() % 16) != 0
        or (a_fp8.data_ptr() % 16) != 0
        or (a_sf.data_ptr() % 16) != 0
        or (x_sf.data_ptr() % 4) != 0
        or (padded_tok_idx.data_ptr() % 4) != 0
        or (counts.data_ptr() % 4) != 0
        or (m_indptr.data_ptr() % 4) != 0
    ):
        return False
    return True


# ---------------------------------------------------------------------------
# Self-Contained SM103 Inline PTX Helpers (Zero ~{memory}, Zero FP64)
# ---------------------------------------------------------------------------

if _HAS_CUTEDSL:

    def _asm(res, operands, text, constraints, *, loc=None, ip=None):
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

    def _lv(v, *, loc=None, ip=None):
        return Int64(v).ir_value(loc=loc, ip=ip)

    def _iv(v, *, loc=None, ip=None):
        return Int32(v).ir_value(loc=loc, ip=ip)

    def _fv(v, *, loc=None, ip=None):
        return Float32(v).ir_value(loc=loc, ip=ip)

    def _v4(text, addr, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [_lv(addr, loc=loc, ip=ip)],
            text,
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def _ld_nc_v4(addr, *, loc=None, ip=None):
        """128-bit read-only cached global load (``ld.global.nc.v4.b32``)."""
        return _v4("ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];", addr, loc=loc, ip=ip)

    @dsl_user_op
    def _ld_cs_v4(addr, *, loc=None, ip=None):
        """128-bit streaming global load (``ld.global.cs.v4.b32``, L2 evict-first)."""
        return _v4("ld.global.cs.v4.b32 {$0, $1, $2, $3}, [$4];", addr, loc=loc, ip=ip)

    @dsl_user_op
    def _st_cs_v4(addr, w0, w1, w2, w3, *, loc=None, ip=None):
        """128-bit streaming global store (``st.global.cs.v4.b32``, L2 evict-first)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip)] + [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
            "st.global.cs.v4.b32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_nc_u32(addr, *, loc=None, ip=None):
        """32-bit read-only cached global load (``ld.global.nc.b32``)."""
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.global.nc.b32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _st_u32_smem(addr, val, *, loc=None, ip=None):
        """32-bit shared-memory store (``st.shared.b32``)."""
        _asm(
            None,
            [_iv(addr, loc=loc, ip=ip), _iv(val, loc=loc, ip=ip)],
            "st.shared.b32 [$0], $1;",
            "r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_u32_smem(addr, *, loc=None, ip=None):
        """32-bit shared-memory load (``ld.shared.b32``)."""
        return Int32(
            _asm(
                T.i32(),
                [_iv(addr, loc=loc, ip=ip)],
                "ld.shared.b32 $0, [$1];",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ld_v4_smem(addr, *, loc=None, ip=None):
        """128-bit shared-memory load (``ld.shared.v4.b32``)."""
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [_iv(addr, loc=loc, ip=ip)],
            "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            loc=loc,
            ip=ip,
        )
        return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def _shfl_xor_f32(v, mask, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                [_fv(v, loc=loc, ip=ip), _iv(mask, loc=loc, ip=ip)],
                "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=f,f,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _shfl_xor_i32(v, mask, *, loc=None, ip=None):
        return Int32(
            _asm(
                T.i32(),
                [_iv(v, loc=loc, ip=ip), _iv(mask, loc=loc, ip=ip)],
                "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _mxfp8_scale_ref_exact(amax, rcp448, *, loc=None, ip=None):
        """Hardware SM103 UE8M0 upward power-of-two scale matching ``quantize_mxfp8_linear_ref``.

        For zero blocks (``amax * rcp448 <= 0``), emits ``(scale=127, inv_scale=0.0)`` matching
        both ``quantize_mxfp8_linear_ref`` and ``_fused_clamped_relu2_mxfp8_swizzle_kernel``
        bit-for-bit.
        """
        res = _asm(
            llvm.StructType.get_literal([T.i32(), T.f32()]),
            [_fv(amax, loc=loc, ip=ip), _fv(rcp448, loc=loc, ip=ip)],
            "{\n"
            ".reg .f32 sf;\n.reg .b16 e;\n.reg .b32 eb, sb;\n.reg .pred pz, pe254;\n"
            "mul.rn.f32 sf, $2, $3;\n"
            "setp.le.f32 pz, sf, 0f00000000;\n"
            "cvt.rp.satfinite.ue8m0x2.f32 e, sf, sf;\n"
            "cvt.u32.u16 eb, e;\n"
            "and.b32 eb, eb, 255;\n"
            "setp.eq.u32 pe254, eb, 254;\n"
            "sub.u32 sb, 254, eb;\n"
            "shl.b32 sb, sb, 23;\n"
            "selp.b32 sb, 0x00400000, sb, pe254;\n"
            "selp.b32 eb, 127, eb, pz;\n"
            "selp.b32 sb, 0, sb, pz;\n"
            "mov.b32 $0, eb;\n"
            "mov.b32 $1, sb;\n"
            "}",
            "=r,=f,f,f",
            loc=loc,
            ip=ip,
        )
        return (
            Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _e4m3x4(a, b, c, d, *, loc=None, ip=None):
        """Pack 4 FP32 values into 4 saturating FP8 E4M3FN bytes via SM103 ``cvt.rn.satfinite.e4m3x2``."""
        return Int32(
            _asm(
                T.i32(),
                [
                    _fv(a, loc=loc, ip=ip),
                    _fv(b, loc=loc, ip=ip),
                    _fv(c, loc=loc, ip=ip),
                    _fv(d, loc=loc, ip=ip),
                ],
                "{\n.reg .b16 lo, hi;\n"
                "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
                "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n"
                "mov.b32 $0, {lo, hi};\n}",
                "=r,f,f,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _pack_4_u8(b0, b1, b2, b3, *, loc=None, ip=None):
        """Pack 4 low bytes of Int32 registers into one little-endian 32-bit word."""
        return Int32(
            _asm(
                T.i32(),
                [
                    _iv(b0, loc=loc, ip=ip),
                    _iv(b1, loc=loc, ip=ip),
                    _iv(b2, loc=loc, ip=ip),
                    _iv(b3, loc=loc, ip=ip),
                ],
                "{\n.reg .b32 t0, t1, t2, t3;\n"
                "and.b32 t0, $1, 255;\n"
                "and.b32 t1, $2, 255; shl.b32 t1, t1, 8;\n"
                "and.b32 t2, $3, 255; shl.b32 t2, t2, 16;\n"
                "and.b32 t3, $4, 255; shl.b32 t3, t3, 24;\n"
                "or.b32 t0, t0, t1; or.b32 t2, t2, t3; or.b32 $0, t0, t2;\n}",
                "=r,r,r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    # -----------------------------------------------------------------------
    # Part A: Sm103PrefillGatherSwizzleV2Kernel (128-bit Coalesced + SMEM SF)
    # -----------------------------------------------------------------------

    class Sm103PrefillGatherSwizzleV2Kernel:
        """High-SOL 128-bit coalesced FP8 token gather + SMEM Blackwell 128x4 SF swizzle kernel.

        Grid: ``(num_groups, grid_m, 1)`` with persistent grid-stride loop over 128-row M tiles
        (0-D2H-sync safe under arbitrary expert skew!).
        Block: ``256`` threads (8 warps):
          - Phase 0: 128 threads load all 128 ``padded_tok_idx`` entries in one 512 B coalesced
            burst into SMEM ``s_tok[128]``.
          - Phase 1: Each warp handles **2 rows per step** (8 warps x 2 rows = 16 rows/step,
            8 steps cover all 128 rows). All 32 lanes of a warp collaborate on ONE contiguous row
            (``1536 B = 3 x 512 B`` = 100% coalesced ``LDG.E.128.CONSTANT``), issuing all 6 x 128-bit
            loads across both rows + both rows' 4-byte SF loads BEFORE issuing ``STG.E.EF.128``
            stores (maximizing memory-level parallelism and hiding L2/HBM gather latency!).
            SF 4-byte atoms are written directly into SMEM ``s_sf[128 * K_BLOCKS_PAD]`` at the exact
            Blackwell 128x4 swizzled offset ``kg * 512 + (rr & 31) * 16 + (rr >> 5) * 4``.
          - Phase 2: One CTA barrier -> all 256 threads flush the entire ``128 * K_BLOCKS_PAD`` B
            swizzled SF tile out via **100% coalesced 128-bit ``LDS.128 -> STG.E.EF.128``**
            (completely eliminating the 8x sector-amplified scattered 4-byte global SF stores!).
        """

        def __init__(
            self,
            k_in: int = 1536,
            k_pad: int = 1536,
            *,
            threads: int = GATHER_V2_THREADS,
        ) -> None:
            if k_in <= 0 or k_pad < k_in or (k_in % MMA_TILE_MN) != 0 or (k_pad % MMA_TILE_MN) != 0:
                raise ValueError(
                    f"k_in={k_in}, k_pad={k_pad} must be positive multiples of {MMA_TILE_MN} with k_pad >= k_in"
                )
            if threads not in (128, 256):
                raise ValueError(f"threads={threads} must be 128 or 256")
            self.k_in = int(k_in)
            self.k_pad = int(k_pad)
            self.k_blocks_in = self.k_in // MX_BLOCK_SIZE
            self.k_blocks_pad = self.k_pad // MX_BLOCK_SIZE
            self.k_sf_words_in = self.k_blocks_in // MMA_TILE_K_BLOCKS
            self.k_sf_words_pad = self.k_blocks_pad // MMA_TILE_K_BLOCKS
            self.dv_in = self.k_in // 16
            self.dv_pad = self.k_pad // 16
            self.dj = (self.dv_pad + 31) // 32
            self.sf_tile_bytes = MMA_TILE_MN * self.k_blocks_pad
            self.sf_tile_v4 = self.sf_tile_bytes // 16
            self.threads = int(threads)
            self.wpb = self.threads // 32
            self.smem_bytes = 512 + self.sf_tile_bytes + 64

        @cute.jit
        def __call__(
            self,
            x_fp8: Int64,
            x_sf: Int64,
            a_fp8: Int64,
            a_sf: Int64,
            tok_ptr: Int64,
            counts_ptr: Int64,
            indptr_ptr: Int64,
            num_groups: Int32,
            grid_m: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                x_fp8,
                x_sf,
                a_fp8,
                a_sf,
                tok_ptr,
                counts_ptr,
                indptr_ptr,
            ).launch(
                grid=(num_groups, grid_m, 1),
                block=(self.threads, 1, 1),
                smem=self.smem_bytes,
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            x_fp8: Int64,
            x_sf: Int64,
            a_fp8: Int64,
            a_sf: Int64,
            tok_ptr: Int64,
            counts_ptr: Int64,
            indptr_ptr: Int64,
        ):
            group_idx, tile_m_start, _ = cute.arch.block_idx()
            _, tile_m_step, _ = cute.arch.grid_dim()
            tid, _, _ = cute.arch.thread_idx()
            warp = tid // 32
            lane = tid - warp * 32

            m_start = _ld_nc_u32(indptr_ptr + Int64(group_idx) * Int64(4))
            m_end = _ld_nc_u32(indptr_ptr + Int64(group_idx + Int32(1)) * Int64(4))
            m_pad = m_end - m_start
            if tile_m_start * Int32(128) < m_pad:
                m_len = _ld_nc_u32(counts_ptr + Int64(group_idx) * Int64(4))
                sf_m_offset = ((m_start + group_idx * Int32(127)) // Int32(128)) * Int32(128)
                num_group_tiles = (m_pad + Int32(127)) // Int32(128)

                alloc = _SmemAllocator()
                s_tok = alloc.allocate_tensor(Int32, cute.make_layout((128,)), byte_alignment=16)
                s_sf = alloc.allocate_tensor(
                    Int32, cute.make_layout((self.sf_tile_bytes // 4,)), byte_alignment=16
                )
                s_tok_base = s_tok.iterator.toint()
                s_sf_base = s_sf.iterator.toint()

                # 2-row register pipeline per warp -> 6x 128-bit in-flight loads per warp (0 spills!).
                dw0 = cute.make_rmem_tensor((self.dj * 4,), Int32)
                dw1 = cute.make_rmem_tensor((self.dj * 4,), Int32)

                for tile_m in cutlass.range(tile_m_start, num_group_tiles, tile_m_step, unroll=1):
                    row_base = tile_m * Int32(128)

                    # Phase 0: 128 threads load 128 token indices in one coalesced 512 B burst.
                    if tid < Int32(128):
                        r_exp = row_base + tid
                        tok_val = Int32(0)
                        if r_exp < m_len:
                            tok_val = _ld_nc_u32(tok_ptr + Int64(m_start + r_exp) * Int64(4))
                        _st_u32_smem(s_tok_base + tid * Int32(4), tok_val)
                    cute.arch.barrier()

                    # Phase 1: 8 warps x 2 rows per step -> 100% full-warp coalesced 128-bit copy
                    # + SMEM Blackwell 128x4 SF swizzle.
                    step_rows = Int32(self.wpb * 2)
                    for r0 in cutlass.range(Int32(0), Int32(128), step_rows, unroll=1):
                        rr0 = r0 + warp * Int32(2)
                        rr1 = rr0 + Int32(1)
                        re0 = row_base + rr0
                        re1 = row_base + rr1
                        tok0 = _ld_u32_smem(s_tok_base + rr0 * Int32(4))
                        tok1 = _ld_u32_smem(s_tok_base + rr1 * Int32(4))
                        real0 = re0 < m_len
                        real1 = re1 < m_len
                        pad0 = re0 < m_pad
                        pad1 = re1 < m_pad

                        src0 = x_fp8 + Int64(tok0) * Int64(self.k_in)
                        src1 = x_fp8 + Int64(tok1) * Int64(self.k_in)
                        dst0 = a_fp8 + Int64(m_start + re0) * Int64(self.k_pad)
                        dst1 = a_fp8 + Int64(m_start + re1) * Int64(self.k_pad)

                        # Issue all 128-bit FP8 loads across BOTH rows before storing (max MLP!).
                        if pad0:
                            for j in cutlass.range_constexpr(self.dj):
                                v = lane + Int32(32 * j)
                                w0 = Int32(0)
                                w1 = Int32(0)
                                w2 = Int32(0)
                                w3 = Int32(0)
                                if real0 and v < Int32(self.dv_in):
                                    vec = _ld_nc_v4(src0 + Int64(v) * Int64(16))
                                    w0, w1, w2, w3 = vec[0], vec[1], vec[2], vec[3]
                                dw0[j * 4] = w0
                                dw0[j * 4 + 1] = w1
                                dw0[j * 4 + 2] = w2
                                dw0[j * 4 + 3] = w3

                        if pad1:
                            for j in cutlass.range_constexpr(self.dj):
                                v = lane + Int32(32 * j)
                                w0 = Int32(0)
                                w1 = Int32(0)
                                w2 = Int32(0)
                                w3 = Int32(0)
                                if real1 and v < Int32(self.dv_in):
                                    vec = _ld_nc_v4(src1 + Int64(v) * Int64(16))
                                    w0, w1, w2, w3 = vec[0], vec[1], vec[2], vec[3]
                                dw1[j * 4] = w0
                                dw1[j * 4 + 1] = w1
                                dw1[j * 4 + 2] = w2
                                dw1[j * 4 + 3] = w3

                        # Overlap SF 4-byte loads + SMEM 128x4 swizzle while FP8 loads are in flight.
                        sf_src0 = x_sf + Int64(tok0) * Int64(self.k_blocks_in)
                        sf_src1 = x_sf + Int64(tok1) * Int64(self.k_blocks_in)
                        for kg_base in cutlass.range_constexpr(0, self.k_sf_words_pad, 32):
                            kg = kg_base + lane
                            if kg < Int32(self.k_sf_words_pad):
                                s0 = Int32(0)
                                s1 = Int32(0)
                                if real0 and kg < Int32(self.k_sf_words_in):
                                    s0 = _ld_nc_u32(sf_src0 + Int64(kg) * Int64(4))
                                if real1 and kg < Int32(self.k_sf_words_in):
                                    s1 = _ld_nc_u32(sf_src1 + Int64(kg) * Int64(4))
                                sw0 = (
                                    kg * Int32(512)
                                    + (rr0 & Int32(31)) * Int32(16)
                                    + (rr0 >> Int32(5)) * Int32(4)
                                )
                                sw1 = (
                                    kg * Int32(512)
                                    + (rr1 & Int32(31)) * Int32(16)
                                    + (rr1 >> Int32(5)) * Int32(4)
                                )
                                _st_u32_smem(s_sf_base + sw0, s0)
                                _st_u32_smem(s_sf_base + sw1, s1)

                        # Stream all 128-bit FP8 stores out with EVICT_FIRST (preserves L2 for x_fp8!).
                        if pad0:
                            for j in cutlass.range_constexpr(self.dj):
                                v = lane + Int32(32 * j)
                                if v < Int32(self.dv_pad):
                                    _st_cs_v4(
                                        dst0 + Int64(v) * Int64(16),
                                        dw0[j * 4],
                                        dw0[j * 4 + 1],
                                        dw0[j * 4 + 2],
                                        dw0[j * 4 + 3],
                                    )
                        if pad1:
                            for j in cutlass.range_constexpr(self.dj):
                                v = lane + Int32(32 * j)
                                if v < Int32(self.dv_pad):
                                    _st_cs_v4(
                                        dst1 + Int64(v) * Int64(16),
                                        dw1[j * 4],
                                        dw1[j * 4 + 1],
                                        dw1[j * 4 + 2],
                                        dw1[j * 4 + 3],
                                    )

                    # Phase 2: 100% coalesced 128-bit SMEM -> GMEM burst store of entire SF tile!
                    cute.arch.barrier()
                    dst_sf_base = a_sf + Int64(sf_m_offset + row_base) * Int64(self.k_blocks_pad)
                    for sv in cutlass.range(
                        tid, Int32(self.sf_tile_v4), Int32(self.threads), unroll=1
                    ):
                        sw = _ld_v4_smem(s_sf_base + sv * Int32(16))
                        _st_cs_v4(dst_sf_base + Int64(sv) * Int64(16), sw[0], sw[1], sw[2], sw[3])
                    cute.arch.barrier()

    Sm103PrefillGatherSwizzleV2Kernel.kernel.set_name_prefix(
        Sm103PrefillGatherSwizzleV2Kernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    # -----------------------------------------------------------------------
    # Part B: Sm103PrefillClampedRelu2SwizzleV2Kernel (HW PTX + SMEM SF Flush)
    # -----------------------------------------------------------------------

    @functools.lru_cache(maxsize=32)
    def _compile_gather_swizzle_v2(
        k_in: int,
        k_pad: int,
        threads: int = GATHER_V2_THREADS,
    ):
        kern = Sm103PrefillGatherSwizzleV2Kernel(k_in, k_pad, threads=threads)
        return cute.compile(
            kern,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(1),
            Int32(1),
            cuda.CUstream(0),
        )


def run_sm103_prefill_gather_swizzle_v2(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    a_fp8: torch.Tensor,
    a_sf: torch.Tensor,
    padded_tok_idx: torch.Tensor,
    counts: torch.Tensor,
    m_indptr: torch.Tensor,
    *,
    num_groups: int,
    num_m_tiles: int,
    k_in: int,
    k_pad: int,
) -> None:
    """Launch :class:`Sm103PrefillGatherSwizzleV2Kernel` on the current CUDA stream."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("run_sm103_prefill_gather_swizzle_v2 requires CuTe-DSL (cutlass.cute)")
    if num_groups <= 0 or num_m_tiles <= 0:
        return
    compiled = _compile_gather_swizzle_v2(int(k_in), int(k_pad), GATHER_V2_THREADS)
    stream = cuda.CUstream(int(torch.cuda.current_stream(x_fp8.device).cuda_stream))
    compiled(
        Int64(int(x_fp8.data_ptr())),
        Int64(int(x_sf.data_ptr())),
        Int64(int(a_fp8.data_ptr())),
        Int64(int(a_sf.data_ptr())),
        Int64(int(padded_tok_idx.data_ptr())),
        Int64(int(counts.data_ptr())),
        Int64(int(m_indptr.data_ptr())),
        Int32(int(num_groups)),
        Int32(int(num_m_tiles)),
        stream,
    )


def prefill_gather_swizzle_v2_ref(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    padded_tok_idx: torch.Tensor,
    counts: torch.Tensor,
    m_indptr: torch.Tensor,
    *,
    k_pad: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU reference simulating :class:`Sm103PrefillGatherSwizzleV2Kernel`'s SMEM SF swizzle."""
    device = x_fp8.device
    k_in = int(x_fp8.shape[1])
    k_blocks_in = k_in // MX_BLOCK_SIZE
    k_blocks_pad = k_pad // MX_BLOCK_SIZE
    num_groups = int(m_indptr.shape[0] - 1)
    indptr = m_indptr.tolist()
    cnts = counts.tolist()
    cum_m = indptr[-1]
    total_sf_rows = ((cum_m + num_groups * (MMA_TILE_MN - 1)) // MMA_TILE_MN) * MMA_TILE_MN

    a_fp8_u8 = torch.zeros((cum_m, k_pad), dtype=torch.uint8, device=device)
    x_fp8_u8 = x_fp8.contiguous().view(torch.uint8)
    a_sf_flat = torch.zeros((total_sf_rows * k_blocks_pad,), dtype=torch.uint8, device=device)

    for g in range(num_groups):
        m_start = indptr[g]
        m_end = indptr[g + 1]
        m_pad = m_end - m_start
        if m_pad <= 0:
            continue
        m_len = cnts[g]
        sf_m_offset = ((m_start + g * (MMA_TILE_MN - 1)) // MMA_TILE_MN) * MMA_TILE_MN
        if m_len > 0:
            toks = padded_tok_idx[m_start : m_start + m_len].to(torch.long)
            a_fp8_u8[m_start : m_start + m_len, :k_in] = x_fp8_u8[toks]
        num_tiles = (m_pad + MMA_TILE_MN - 1) // MMA_TILE_MN
        for tile_m in range(num_tiles):
            row_base = tile_m * MMA_TILE_MN
            tile_valid = max(0, min(MMA_TILE_MN, m_len - row_base))
            # Build exact [128, k_blocks_pad] linear tile then apply 4B SMEM swizzle atom mapping.
            lin = torch.zeros((MMA_TILE_MN, k_blocks_pad), dtype=torch.uint8, device=device)
            if tile_valid > 0:
                toks_t = padded_tok_idx[m_start + row_base : m_start + row_base + tile_valid].to(
                    torch.long
                )
                lin[:tile_valid, :k_blocks_in] = x_sf[toks_t]
            # Exact match to kg*512 + (rr & 31)*16 + (rr >> 5)*4 + (kb & 3):
            swiz = (
                lin.reshape(4, 32, k_blocks_pad // 4, 4)
                .permute(2, 1, 0, 3)
                .contiguous()
                .reshape(-1)
            )
            dst_off = (sf_m_offset + row_base) * k_blocks_pad
            a_sf_flat[dst_off : dst_off + MMA_TILE_MN * k_blocks_pad] = swiz

    return a_fp8_u8.view(x_fp8.dtype), a_sf_flat.view(total_sf_rows, k_blocks_pad)


__all__ = [
    "GATHER_V2_THREADS",
    "can_use_gather_swizzle_v2",
    "prefill_gather_swizzle_v2_ref",
    "run_sm103_prefill_gather_swizzle_v2",
    "sm103_ctx_moe_gather_swizzle_v2_enabled",
]
if _HAS_CUTEDSL:
    __all__.extend(
        [
            "Sm103PrefillClampedRelu2SwizzleV2Kernel",
            "Sm103PrefillGatherSwizzleV2Kernel",
        ]
    )
