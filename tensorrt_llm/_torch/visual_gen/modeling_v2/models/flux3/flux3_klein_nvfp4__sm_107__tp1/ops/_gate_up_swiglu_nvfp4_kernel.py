# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# This module is derived from tensorrt_llm/_torch/kernels/rubin/dense_blockscaled_gemm_persistent.py
# (``Sm107BlockScaledPersistentDenseGemmKernel``; its ``kernel_impl`` warps are copied below) and
# keeps that file's license.
"""The SM107 NVFP4 gate_up GEMM with SwiGLU and down's NVFP4 quantize in its epilogue.

``Sm107GateUpSwigluNvfp4Kernel`` is TRT-LLM's ``Sm107BlockScaledPersistentDenseGemmKernel`` (the
CuTe DSL kernel TRT-LLM's AutoTuner picks for gate_up) with only the epilogue warps changed.
Its ``__call__`` (TMA atoms, tiled MMA, scheduler, shared storage) is the parent's, unchanged;
the TMA, MMA and CLC-scheduler warps of :meth:`swiglu_nvfp4_kernel_impl` are the parent's
``kernel_impl`` copied verbatim, so every accumulator element is the parent's, bit for bit.

Contract (``B`` = gate_up's weight with its rows paired, see ``pair_gate_up_rows``): the CTA
tile is 128 x 256 and the 256 columns of paired N tile ``j`` are gate features ``j*128 ..
j*128+127`` (TMEM columns 0..127) then the up features of the same indices (columns
128..255). For every row ``r < M`` and feature ``f`` the epilogue computes, as the stock
pair does:

* ``g, u = bf16(bf16(acc) * bf16(alpha))`` (the parent epilogue's ``alpha_value * x`` on
  ``acc.to(BFloat16)``, the same DSL expression), widened to fp32;
* ``h = bf16_rn((g * (1 / (1 + expf(-g)))) * u)`` (``moeActivationKernel``'s
  ``GLUAdaptor<SiLu>``: libdevice ``__nv_expf``, ``add.rn``, the correctly rounded reciprocal,
  two ``mul.rn``);
* per 16 consecutive features: ``cvt_warp_fp16_to_fp4``'s scale and codes (the
  ``_nvfp4_block`` arithmetic of ``kernels/blackwell/moe_decode_front.py``), with ``gs`` =
  down's ``input_scale`` read on the device;

and writes the E2M1 codes [M, I/2] (even feature in the low nibble) and the E4M3 scales in the
128x4-swizzled layout over ceil128(M) rows, the layout ``swiglu_nvfp4_quantize`` writes. The
scale bytes of padding rows (M <= r < ceil128(M)) are computed from whatever those rows hold
(zero for zero-padded activations); they are not part of the output contract, and no consumer
reads them.

One asm block (:func:`swiglu_nvfp4_block_ptx`) computes a whole 16-feature block: 16 sigmoid
denominators, their reciprocals, the products, the BF16 rounding and the quantize. The
reciprocal is ``rcp.rn.f32``'s value either way: with ``_FAST_RCP`` it is the branch-free
``rcp.approx`` + one FMA Newton step when every denominator of the warp's blocks is in
``[1, 2**126)`` (one ``vote.sync.any``; the in-range half of ``rcp.rn``'s own expansion), and
``rcp.rn.f32`` for the whole block otherwise. That keeps the per-element slow-path branch of
``rcp.rn`` out of the hot path, so ptxas can interleave the 16 independent element chains of
one warp. ``test_flux3_klein_sm107_gate_up_swiglu_nvfp4.py`` runs this exact PTX on every BF16
gate value against ``swiglu_nvfp4_quantize``.

The parent's ``__call__`` builds a C TMA descriptor and a C staging buffer; this kernel never
stores through them (the op passes the codes buffer as a BF16 C of shape [M, 2I], so the
descriptor is well formed), and the staging buffer keeps the shared-memory carve-up and the
pipeline depths the stock GEMM runs with.
"""

from typing import Optional, Tuple, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from tensorrt_llm._torch.kernels.rubin.dense_blockscaled_gemm_persistent import (
    Sm107BlockScaledPersistentDenseGemmKernel,
)

# ---------------------------------------------------------------------------------------------
# Inline PTX. _asm, _i32, _i64, _f32, _struct, _unpack and _st_v4 are verbatim copies of
# kernels/blackwell/moe_decode_front.py's helpers, and the quantize part of
# swiglu_nvfp4_block_ptx is its _nvfp4_block (copied, so a change there cannot move this
# kernel's bits).
# ---------------------------------------------------------------------------------------------


def _asm(
    res, operands, text: str, constraints: str, side_effects: bool = True, *, loc=None, ip=None
):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _i32(x, loc=None, ip=None):
    return Int32(x).ir_value(loc=loc, ip=ip)


def _i64(x, loc=None, ip=None):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _f32(x, loc=None, ip=None):
    return Float32(x).ir_value(loc=loc, ip=ip)


def _struct(n: int):
    return llvm.StructType.get_literal([T.i32()] * n)


def _unpack(out, n: int, loc=None, ip=None):
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _st_v4(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip)] + [_i32(w, loc, ip) for w in (w0, w1, w2, w3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


#: The sigmoid's reciprocal in :func:`swiglu_nvfp4_block_ptx`. True: ``rcp.approx.ftz`` + one
#: FMA Newton step (``q + q * -(d * q - 1)``, the in-range half of ``rcp.rn.f32``'s own
#: expansion) when every denominator ``d = 1 + expf(-g)`` of the warp's 16-element blocks is
#: below 2**126 (``d >= 1`` always), else ``rcp.rn.f32`` for all 16; False: ``rcp.rn.f32``
#: always. Both must give ``rcp.rn``'s bits: test_flux3_klein_sm107_gate_up_swiglu_nvfp4.py
#: checks both variants on every BF16 gate value against ``swiglu_nvfp4_quantize``. If the fast
#: variant ever differs there, set this False (no other change needed).
_FAST_RCP = True

#: Operands of the block asm: ``$0, $1`` the 8 E2M1 code bytes as two words (byte j = elements
#: 2j | 2j + 1 << 4), ``$2`` the E4M3 scale byte; ``$3 .. $18`` the 16 gate values and
#: ``$19 .. $34`` the 16 up values (fp32, each exactly a BF16 value); ``$35`` gs.
SWIGLU_NVFP4_BLOCK_CONSTRAINTS = ",".join(["=r"] * 3 + ["f"] * 33)


def swiglu_nvfp4_block_ptx(fast_rcp: bool = _FAST_RCP) -> str:
    """PTX of one 16-feature block: ``h_i = bf16_rn((g_i * (1 / (1 + expf(-g_i)))) * u_i)``
    (``GLUAdaptor<SiLu>`` as ``moeActivationKernel`` computes it, built without fast math), then
    ``cvt_warp_fp16_to_fp4``'s NVFP4 quantize of the 16 ``h`` with ``gs``.

    * ``expf`` is libdevice ``__nv_expf`` in the instruction sequence of moe_decode_front.py's
      ``_exp_tr`` (FTZ path, bitwise the C++ op's ``expf`` on every BF16 input; see the GPU
      test above), then ``add.rn`` (``1 + e``), the reciprocal (``_FAST_RCP``), and two
      ``mul.rn`` (``(g * sig) * u``). Nothing contracts across the asm.
    * The fast reciprocal: the per-thread ``max.u32`` of the 16 denominators' bit patterns is
      ``>= 0x7E800000`` exactly when one is ``>= 2**126``, inf or NaN (they are ``>= 1`` or
      NaN); ``vote.sync.any`` makes the choice warp-uniform, so the common path has no branch
      per element. Every lane of the warp must execute the block (the epilogue's 4 warps do).
    * The quantize is moe_decode_front.py's ``_nvfp4_block`` text with its inputs taken from
      the packed ``h`` words, and its 16-element ``max |h|`` as a 4-level tree instead of a
      chain: ``max.f32`` of non-negative values, NaN operands ignored, is exact and order-free,
      so the amax bits are the chain's.
    """
    idx = range(16)
    gate = [f"${3 + i}" for i in idx]
    up = [f"${19 + i}" for i in idx]
    gs = "$35"

    def decl(kind, names):
        return f".reg .{kind} " + ", ".join(names) + ";"

    def per(prefix):
        return [f"{prefix}{i}" for i in idx]

    head = ["{", decl("b32", [f"sl_c{i}" for i in range(7)] + ["sl_one"])]
    for prefix in ("sl_x", "sl_t", "sl_j", "sl_k", "sl_r", "sl_s", "sl_e", "sl_d", "sl_g"):
        head.append(decl("b32", per(prefix)))
    for prefix in ("sl_a", "sl_h", "f", "qa"):
        head.append(decl("b32", per(prefix)))
    head += [
        decl("b32", [f"sl_b{p}" for p in range(8)]),
        decl("b32", ["m", "t", "s", "r6", "rg", "sff", "osc", "y0", "y1", "c", "u", "v", "sfw"]),
        decl("b16", ["sfh", "h0", "h1", "hq"]),
        decl("b8", ["q"]),
        decl("pred", ["nz"]),
    ]
    if fast_rcp:
        head += [
            decl("b32", per("sl_q") + per("sl_w")),
            decl("b32", [f"sl_mx{p}" for p in range(8)] + ["sl_m1", "sl_lim"]),
            decl("pred", ["sl_oor", "sl_any"]),
        ]

    # libdevice __nv_expf's constants, and 1.
    body = [
        "mov.b32 sl_c0, 0f3BBB989D;",
        "mov.b32 sl_c1, 0f3F000000;",
        "mov.b32 sl_c2, 0f437C0000;",
        "mov.b32 sl_c3, 0f4B400001;",
        "mov.b32 sl_c4, 0fCB40007F;",
        "mov.b32 sl_c5, 0f3FB8AA3B;",
        "mov.b32 sl_c6, 0f32A57060;",
        "mov.b32 sl_one, 0f3F800000;",
    ]
    # d_i = 1 + expf(-g_i)
    for i in idx:
        body += [
            f"neg.f32 sl_x{i}, {gate[i]};",
            f"fma.rn.ftz.f32 sl_t{i}, sl_x{i}, sl_c0, sl_c1;",
            f"cvt.ftz.sat.f32.f32 sl_t{i}, sl_t{i};",
            f"fma.rm.ftz.f32 sl_j{i}, sl_t{i}, sl_c2, sl_c3;",
            f"add.f32 sl_k{i}, sl_j{i}, sl_c4;",
            f"neg.f32 sl_k{i}, sl_k{i};",
            f"fma.rn.ftz.f32 sl_r{i}, sl_x{i}, sl_c5, sl_k{i};",
            f"fma.rn.ftz.f32 sl_r{i}, sl_x{i}, sl_c6, sl_r{i};",
            f"shl.b32 sl_s{i}, sl_j{i}, 23;",
            f"ex2.approx.ftz.f32 sl_e{i}, sl_r{i};",
            f"mul.f32 sl_e{i}, sl_e{i}, sl_s{i};",
            f"add.rn.f32 sl_d{i}, sl_one, sl_e{i};",
        ]
    # sig_i = rcp.rn(d_i)
    if fast_rcp:
        body += ["mov.b32 sl_m1, 0fBF800000;", "mov.b32 sl_lim, 0x7E800000;"]
        for i in idx:
            body += [
                f"rcp.approx.ftz.f32 sl_q{i}, sl_d{i};",
                f"fma.rn.f32 sl_w{i}, sl_d{i}, sl_q{i}, sl_m1;",
                f"neg.f32 sl_w{i}, sl_w{i};",
                f"fma.rn.f32 sl_g{i}, sl_q{i}, sl_w{i}, sl_q{i};",
            ]
        body += [f"max.u32 sl_mx{p}, sl_d{2 * p}, sl_d{2 * p + 1};" for p in range(8)]
        body += [f"max.u32 sl_mx{p}, sl_mx{p}, sl_mx{p + 1};" for p in (0, 2, 4, 6)]
        body += [f"max.u32 sl_mx{p}, sl_mx{p}, sl_mx{p + 2};" for p in (0, 4)]
        body += [
            "max.u32 sl_mx0, sl_mx0, sl_mx4;",
            "setp.ge.u32 sl_oor, sl_mx0, sl_lim;",
            "vote.sync.any.pred sl_any, sl_oor, 0xffffffff;",
            "@!sl_any bra SWIGLU_NVFP4_RCP_DONE;",
        ]
        body += [f"rcp.rn.f32 sl_g{i}, sl_d{i};" for i in idx]
        body += ["SWIGLU_NVFP4_RCP_DONE:"]
    else:
        body += [f"rcp.rn.f32 sl_g{i}, sl_d{i};" for i in idx]
    # h_i = (g_i * sig_i) * u_i, rounded to bf16 in pairs (element 2p in the low half)
    for i in idx:
        body += [
            f"mul.rn.f32 sl_a{i}, {gate[i]}, sl_g{i};",
            f"mul.rn.f32 sl_h{i}, sl_a{i}, {up[i]};",
        ]
    body += [f"cvt.rn.bf16x2.f32 sl_b{p}, sl_h{2 * p + 1}, sl_h{2 * p};" for p in range(8)]

    # NVFP4 quantize: moe_decode_front.py's _nvfp4_block (amax as a tree).
    for p in range(8):
        body += [f"shl.b32 f{2 * p}, sl_b{p}, 16;", f"and.b32 f{2 * p + 1}, sl_b{p}, 0xffff0000;"]
    body += [f"abs.f32 qa{j}, f{j};" for j in idx]
    body += [f"max.f32 qa{j}, qa{j}, qa{j + 1};" for j in range(0, 16, 2)]
    body += [f"max.f32 qa{j}, qa{j}, qa{j + 2};" for j in range(0, 16, 4)]
    body += [f"max.f32 qa{j}, qa{j}, qa{j + 4};" for j in range(0, 16, 8)]
    body += [
        "max.f32 m, qa0, qa8;",
        "mov.b32 r6, 0f40C00000;",
        "rcp.approx.ftz.f32 r6, r6;",
        "mul.f32 t, r6, m;",
        f"mul.f32 s, t, {gs};",
        "cvt.rn.satfinite.e4m3x2.f32 sfh, 0f00000000, s;",
        "cvt.rn.f16x2.e4m3x2 sfw, sfh;",
        "mov.b32 {h0, h1}, sfw;",
        "cvt.f32.f16 sff, h0;",
        f"rcp.approx.ftz.f32 rg, {gs};",
        "mul.f32 t, rg, sff;",
        "rcp.approx.ftz.f32 osc, t;",
        "setp.neu.f32 nz, m, 0f00000000;",
        "selp.f32 osc, osc, 0f00000000, nz;",
    ]
    for j in range(8):
        word = "u" if j < 4 else "v"
        body += [
            f"mul.f32 y0, osc, f{2 * j};",
            f"mul.f32 y1, osc, f{2 * j + 1};",
            "cvt.rn.satfinite.e2m1x2.f32 q, y1, y0;",
            "cvt.u16.u8 hq, q;",
            "cvt.u32.u16 c, hq;",
        ]
        if j % 4 == 0:
            body.append(f"mov.b32 {word}, c;")
        else:
            body += [f"shl.b32 c, c, {8 * (j % 4)};", f"or.b32 {word}, {word}, c;"]
    body += ["mov.b32 $0, u;", "mov.b32 $1, v;", "cvt.u32.u16 c, sfh;", "and.b32 $2, c, 255;", "}"]
    return "\n\t".join(head + body)


_SWIGLU_NVFP4_BLOCK_PTX = swiglu_nvfp4_block_ptx(_FAST_RCP)


@dsl_user_op
def _swiglu_nvfp4_block(gate: list, up: list, gs: Float32, *, loc=None, ip=None):
    """One 16-feature NVFP4 block of SwiGLU + quantize (:func:`swiglu_nvfp4_block_ptx`): 16 gate
    and 16 up fp32 values -> (code word lo, code word hi, scale byte) as Int32.

    The asm is marked side-effecting: it holds a warp-collective ``vote.sync``, so LLVM must not
    sink it into the row-guarded store branches (where not every lane would reach it)."""
    out = _asm(
        _struct(3),
        [_f32(x, loc, ip) for x in gate] + [_f32(x, loc, ip) for x in up] + [_f32(gs, loc, ip)],
        _SWIGLU_NVFP4_BLOCK_PTX,
        SWIGLU_NVFP4_BLOCK_CONSTRAINTS,
        True,
        loc=loc,
        ip=ip,
    )
    return _unpack(out, 3, loc, ip)


@dsl_user_op
def _st_sf_pair(addr: Int64, lo: Int32, hi: Int32, *, loc=None, ip=None) -> None:
    """Two adjacent E4M3 scale bytes (``lo`` at ``addr``, ``hi`` at ``addr + 1``; each already
    masked to 8 bits) as one 2-byte store."""
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(lo, loc, ip), _i32(hi, loc, ip)],
        "{\n\t.reg .b32 w;\n\t.reg .b16 h;\n\tshl.b32 w, $2, 8;\n\tor.b32 w, w, $1;\n\t"
        "cvt.u16.u32 h, w;\n\tst.global.b16 [$0], h;\n\t}",
        "l,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------------------------
# The kernel.
# ---------------------------------------------------------------------------------------------


def _identity(x):
    """The parent's default ``epilogue_op`` (the stock gate_up passes none)."""
    return x


class Sm107GateUpSwigluNvfp4Kernel(Sm107BlockScaledPersistentDenseGemmKernel):
    """``Sm107BlockScaledPersistentDenseGemmKernel`` whose epilogue writes SwiGLU's NVFP4 codes
    and block scales instead of the BF16 GEMM output (see the module docstring)."""

    #: Columns of one TMEM -> register load (the parent's epilogue subtile for a BF16 C).
    EPI_TILE_N = 32

    @cute.jit
    def gate_up_swiglu_nvfp4_wrapper(
        self,
        m: cutlass.Int64,
        n: cutlass.Int64,
        k: cutlass.Int64,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        codes_ptr: cute.Pointer,
        sf_out_ptr: cute.Pointer,
        alpha_tensor: cute.Tensor,
        gs_tensor: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        current_stream: cuda.CUstream,
    ):
        """The parent's ``wrapper`` (K-major A and B, row-major C, no swap, l = 1, c_ld 0) plus
        the codes [M, N/4] and scales [ceil128(M) * N/32] outputs and ``gs`` (fp32 [1]).

        ``n`` is gate_up's output width 2I (the paired weight's rows); ``c_ptr`` must address at
        least 16-byte-aligned device memory (the C descriptor is built but never used).
        """
        m32 = cutlass.Int32(m)
        n32 = cutlass.Int32(n)
        codes = cute.make_tensor(codes_ptr, cute.make_layout((m32, n32 // 4), stride=(n32 // 4, 1)))
        sf_out = cute.make_tensor(
            sf_out_ptr, cute.make_layout(((m32 + 127) // 128 * 128) * (n32 // 32))
        )
        # Staged for kernel() below: the parent's __call__ launches self.kernel(...) with its own
        # argument list, and kernel() appends these.
        self._fused_operands = (codes, sf_out, gs_tensor)
        self(
            a_ptr,
            b_ptr,
            a_sf_ptr,
            b_sf_ptr,
            c_ptr,
            alpha_tensor,
            (OperandMajorMode.K, OperandMajorMode.K, utils.LayoutEnum.ROW_MAJOR),
            (m32, n32, cutlass.Int32(k), 1),
            max_active_clusters,
            current_stream,
            _identity,
            cutlass.Int64(0),
        )

    def _check_fused_config(self) -> None:
        """The tile shape the epilogue's gate / up pairing assumes (checked at trace time, after
        the parent's ``_setup_attributes``)."""
        if self.split_k != 1:
            raise ValueError("the SwiGLU + NVFP4 epilogue needs split_k == 1")
        if self.c_dtype is not cutlass.BFloat16 or self.c_layout != utils.LayoutEnum.ROW_MAJOR:
            raise ValueError(
                "the SwiGLU + NVFP4 epilogue rounds the accumulator as a BF16 row-major C"
            )
        if self.cta_tile_shape_mnk[1] != 2 * 128:
            raise ValueError(
                "the SwiGLU + NVFP4 epilogue needs a 256-column CTA tile (128 gate + 128 up)"
            )
        if (
            cute.size(self.epi_tile[0]) != self.cta_tile_shape_mnk[0]
            or self.epi_tile_n != self.EPI_TILE_N
        ):
            raise ValueError(
                f"the SwiGLU + NVFP4 epilogue needs a ({self.cta_tile_shape_mnk[0]}, "
                f"{self.EPI_TILE_N}) epilogue tile"
            )

    def kernel(self, *args):
        """Route the parent ``__call__``'s ``self.kernel(...).launch(...)`` to the fused kernel,
        appending the operands :meth:`gate_up_swiglu_nvfp4_wrapper` staged."""
        self._check_fused_config()
        return self.kernel_swiglu_nvfp4_gateup(*args, *self._fused_operands)

    # GPU device kernel (the parent's ``kernel`` plus the codes, scales and gs operands)
    @cute.kernel
    def kernel_swiglu_nvfp4_gateup(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_bkeep: Optional[cute.TiledMma],
        tiled_mma_breuse: Optional[cute.TiledMma],
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        tCtSFA_layout: cute.Layout,
        tCtSFB_layout: cute.Layout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout],
        epi_tile: cute.Tile,
        tile_sched_params,
        epilogue_op: cutlass.Constexpr,
        alpha: cute.Tensor,
        mCodes: cute.Tensor,
        mSF: cute.Tensor,
        gs: cute.Tensor,
    ):
        """GPU device kernel: the persistent blockscaled GEMM with the SwiGLU + NVFP4 epilogue."""
        self.swiglu_nvfp4_kernel_impl(
            tiled_mma,
            tiled_mma_bkeep,
            tiled_mma_breuse,
            tiled_mma_sfb,
            tma_atom_a,
            mA_mkl,
            tma_atom_b,
            mB_nkl,
            tma_atom_sfa,
            mSFA_mkl,
            tma_atom_sfb,
            mSFB_nkl,
            tma_atom_c,
            mC_mnl,
            cluster_layout_vmnk,
            cluster_layout_sfb_vmnk,
            a_smem_layout_staged,
            b_smem_layout_staged,
            sfa_smem_layout_staged,
            sfb_smem_layout_staged,
            tCtSFA_layout,
            tCtSFB_layout,
            c_smem_layout_staged,
            epi_tile,
            tile_sched_params,
            epilogue_op,
            self.cluster_shape_mn,
            self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1,
            self.is_a_mcast,
            self.is_b_mcast,
            alpha,
            mCodes,
            mSF,
            gs,
        )

    @cute.jit
    def swiglu_nvfp4_kernel_impl(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_bkeep: Optional[cute.TiledMma],
        tiled_mma_breuse: Optional[cute.TiledMma],
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        tCtSFA_layout: cute.Layout,
        tCtSFB_layout: cute.Layout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout],
        epi_tile: cute.Tile,
        tile_sched_params,
        epilogue_op: cutlass.Constexpr,
        cluster_shape_mn: Tuple[int, int],
        num_tma_producer: int,
        is_a_mcast: bool,
        is_b_mcast: bool,
        alpha: cute.Tensor,
        mCodes: cute.Tensor,
        mSF: cute.Tensor,
        gs: cute.Tensor,
    ):
        """The parent's ``kernel_impl``: everything but the epilogue warps is a verbatim copy."""
        alpha_value = alpha[0].to(self.c_dtype)

        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        #
        # Prefetch tma desc
        #
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_c)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        #
        # Setup cta/thread coordinates
        #
        # Coords inside cluster
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )
        # Coord inside cta
        tidx, _, _ = cute.arch.thread_idx()

        #
        # Alloc and init: a+b full/empty, accumulator full/empty, tensor memory dealloc barrier
        #
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        # Initialize mainloop ab_pipeline (barrier) and states
        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # Initialize acc_pipeline (barrier) and states
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilog_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # CLC dynamic scheduling publishes each cancelled cluster's tile
        # coordinate to the TMA, MMA, and epilogue warp roles in every CTA.
        clc_pipeline = None
        clc_response_ptr = None
        clc_consumer_state = None
        if cutlass.const_expr(self.use_clc_dynamic_scheduler):
            clc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            # Use the per-branch cluster shape. In the mixed-cluster kernel,
            # the fallback branch differs from self.cluster_shape_mn.
            cluster_size = cute.size(cluster_shape_mn)
            num_clc_consumer_threads = 32 * len(
                (
                    self.sched_warp_id,
                    *(
                        cluster_size
                        * (
                            self.tma_warp_id,
                            self.mma_warp_id,
                            *self.epilog_warp_id,
                        )
                    ),
                )
            )
            clc_pipeline_consumer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, num_clc_consumer_threads
            )
            clc_pipeline = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                num_stages=self.num_clc_stage,
                producer_group=clc_pipeline_producer_group,
                consumer_group=clc_pipeline_consumer_group,
                tx_count=self.num_clc_response_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            clc_response_ptr = storage.clc_response.data_ptr()
            clc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_clc_stage
            )

        # Tensor memory dealloc barrier init
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            arch=self.arch,
        )

        # Cluster arrive after barrier init
        pipeline_init_arrive(cluster_shape_mn=cluster_shape_mn, is_relaxed=True)

        #
        # Setup smem tensor A/B/SFA/SFB/C
        #
        # (EPI_TILE_M, EPI_TILE_N, STAGE)
        _sC = storage.sC.get_tensor(c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner)
        # (MMA, MMA_M, MMA_K, STAGE)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        # (MMA, MMA_N, MMA_K, STAGE)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        # (MMA, MMA_M, MMA_K, STAGE)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        # (MMA, MMA_N, MMA_K, STAGE)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        #
        # Compute multicast mask for A/B/SFA/SFB buffer full
        #
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        sfa_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(is_a_mcast or is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )
            sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1
            )

        #
        # Local_tile partition global tensors
        #
        # (bM, bK, RestM, RestK, RestL)
        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        # (bN, bK, RestN, RestK, RestL)
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        # (bM, bK, RestM, RestK, RestL)
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        # (bN, bK, RestN, RestK, RestL)
        gSFB_nkl = cute.local_tile(
            mSFB_nkl,
            cute.slice_(self.mma_tiler_sfb, (0, None, None)),
            (None, None, None),
        )
        # (bM, bN, RestM, RestN, RestL)
        gC_mnl = cute.local_tile(
            mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        # Total K tiles; each split-K slice takes a balanced range of them.
        k_tile_cnt = cutlass.Int32(cute.size(gA_mkl, mode=[3]))

        #
        # Partition global tensor for TiledMMA_A/B/C
        #
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
        # (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
        tCgA = thr_mma.partition_A(gA_mkl)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgB = thr_mma.partition_B(gB_nkl)
        # (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        # (MMA, MMA_M, MMA_N, RestM, RestN, RestL)
        tCgC = thr_mma.partition_C(gC_mnl)

        #
        # Partition global/shared tensor for TMA load A/B
        #
        # TMA load A partition_S/D
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestM, RestK, RestL)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        # TMA load B partition_S/D
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestN, RestK, RestL)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )

        #  TMALDG_SFA partition_S/D
        sfa_cta_layout = a_cta_layout
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestM, RestK, RestL)
        tAsSFA, tAgSFA = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfa,
            block_in_cluster_coord_vmnk[2],
            sfa_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)

        # TMALDG_SFB partition_S/D
        sfb_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
        )
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestN, RestK, RestL)
        tBsSFB, tBgSFB = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfb,
            block_in_cluster_coord_sfb_vmnk[1],
            sfb_cta_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        #
        # Partition shared/tensor memory tensor for TiledMMA_A/B/C
        #
        # (MMA, MMA_M, MMA_K, STAGE)
        tCrA = tiled_mma.make_fragment_A(sA)
        # (MMA, MMA_N, MMA_K, STAGE)
        tCrB = tiled_mma.make_fragment_B(sB)
        # (MMA, MMA_M, MMA_N)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        # (MMA, MMA_M, MMA_N, STAGE)
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        #
        # Cluster wait before tensor memory alloc
        #
        pipeline_init_wait(cluster_shape_mn=cluster_shape_mn)

        #
        # Construct the scheduler
        #
        if cutlass.const_expr(self.use_clc_dynamic_scheduler):
            tile_sched = utils.ClcDynamicPersistentTileScheduler.create(
                tile_sched_params,
                cute.arch.block_idx(),
                cute.arch.grid_dim(),
                clc_response_ptr,
            )
        else:
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
        work_tile = tile_sched.initial_work_tile_info()

        #
        # Specialized TMA load warp
        #
        if warp_idx == self.tma_warp_id:
            #
            # Persistent tile scheduling loop
            #
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )

            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )

                k_tile_start, tile_k_cnt = self._split_k_range(k_tile_cnt, mma_tile_coord_mnl[2])
                if cutlass.const_expr(self.split_k > 1):
                    mma_tile_coord_mnl = (
                        mma_tile_coord_mnl[0],
                        mma_tile_coord_mnl[1],
                        mma_tile_coord_mnl[2] // self.split_k,
                    )

                #
                # Slice to per mma tile index
                #
                # ((atom_v, rest_v), RestK)
                tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                # ((atom_v, rest_v), RestK)
                tBgB_slice = tBgB[(None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])]

                # ((atom_v, rest_v), RestK)
                tAgSFA_slice = tAgSFA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]

                # Apply SFB slicing hack when cta_tile_shape_n=64
                slice_n = mma_tile_coord_mnl[1]
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    slice_n = mma_tile_coord_mnl[1] // 2

                # ((atom_v, rest_v), RestK)
                tBgSFB_slice = tBgSFB[(None, slice_n, None, mma_tile_coord_mnl[2])]

                #
                # Prefetch: Initial batch of prefetches to prime the pipeline
                #
                if self.prefetch_enabled:
                    for pf_k_tile in cutlass.range(
                        0, min(self.prefetch_dist, tile_k_cnt), unroll=1
                    ):
                        prefetch_k = k_tile_start + pf_k_tile
                        cute.prefetch(tma_atom_a, tAgA_slice[(None, prefetch_k)])
                        cute.prefetch(tma_atom_b, tBgB_slice[(None, prefetch_k)])
                        cute.prefetch(tma_atom_sfa, tAgSFA_slice[(None, prefetch_k)])
                        cute.prefetch(tma_atom_sfb, tBgSFB_slice[(None, prefetch_k)])

                # Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt
                ab_producer_state.reset_count()
                peek_ab_empty_status = cutlass.Boolean(1)
                if ab_producer_state.count < tile_k_cnt:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)
                #
                # Tma load loop
                #
                for k_tile in cutlass.range(0, tile_k_cnt, 1, unroll=1):
                    # Conditionally wait for AB buffer empty
                    ab_pipeline.producer_acquire(ab_producer_state, peek_ab_empty_status)

                    # TMA load A/B/SFA/SFB
                    load_k = k_tile_start + ab_producer_state.count
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, load_k)],
                        tAsA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, load_k)],
                        tBsB[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=b_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA_slice[(None, load_k)],
                        tAsSFA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=sfa_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB_slice[(None, load_k)],
                        tBsSFB[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=sfb_full_mcast_mask,
                    )

                    # Prefetch: Rolling prefetch for next tiles
                    if self.prefetch_enabled:
                        if k_tile < tile_k_cnt - self.prefetch_dist:
                            future_k_tile = load_k + self.prefetch_dist
                            cute.prefetch(
                                tma_atom_a,
                                tAgA_slice[(None, future_k_tile)],
                            )
                            cute.prefetch(
                                tma_atom_b,
                                tBgB_slice[(None, future_k_tile)],
                            )
                            cute.prefetch(
                                tma_atom_sfa,
                                tAgSFA_slice[(None, future_k_tile)],
                            )
                            cute.prefetch(
                                tma_atom_sfb,
                                tBgSFB_slice[(None, future_k_tile)],
                            )

                    # Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt + k_tile + 1
                    ab_producer_state.advance()
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if ab_producer_state.count < tile_k_cnt:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)

                #
                # Advance to next tile
                #
                if cutlass.const_expr(self.use_clc_dynamic_scheduler):
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    work_tile = tile_sched.get_current_work()
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                else:
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()

            #
            # Wait A/B buffer empty
            #
            ab_pipeline.producer_tail(ab_producer_state)

        #
        # Specialized MMA warp
        #
        if warp_idx == self.mma_warp_id:
            # The dynamic scheduler carries SSA state for the local response
            # buffer, so each specialized role creates its own view.
            if cutlass.const_expr(self.use_clc_dynamic_scheduler):
                tile_sched = utils.ClcDynamicPersistentTileScheduler.create(
                    tile_sched_params,
                    cute.arch.block_idx(),
                    cute.arch.grid_dim(),
                    clc_response_ptr,
                )
            #
            # Bar sync for retrieve tensor memory ptr from shared mem
            #
            tmem.wait_for_alloc()

            #
            # Retrieving tensor memory ptr and make accumulator/SFA/SFB tensor
            #
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # Make accumulator tmem tensor
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            # Make SFA tmem tensor
            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols,
                dtype=self.sf_dtype,
            )
            # (MMA, MMA_M, MMA_K)
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

            # Make SFB tmem tensor
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            # (MMA, MMA_N, MMA_K)
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)

            #
            # Partition for S2T copy of SFA/SFB
            #
            sfa_s2t_bundle = self._mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            sfb_s2t_bundle = self._mainloop_s2t_copy_and_partition(sSFB, tCtSFB)

            #
            # Persistent tile scheduling loop
            #
            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )

            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                _, tile_k_cnt = self._split_k_range(k_tile_cnt, cur_tile_coord[2])
                if cutlass.const_expr(self.split_k > 1):
                    mma_tile_coord_mnl = (
                        mma_tile_coord_mnl[0],
                        mma_tile_coord_mnl[1],
                        mma_tile_coord_mnl[2] // self.split_k,
                    )

                # Get accumulator stage index
                acc_stage_index = acc_producer_state.index

                # Set tensor memory buffer for current tile
                # (MMA, MMA_M, MMA_N)
                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]

                # Peek (try_wait) AB buffer full for k_tile = 0
                ab_consumer_state.reset_count()
                peek_ab_full_status = cutlass.Boolean(1)
                if ab_consumer_state.count < tile_k_cnt and is_leader_cta:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)

                #
                # Wait for accumulator buffer empty
                #
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)

                # Apply TMEM pointer offset hack when cta_tile_shape_n=192 or 64
                tCtSFB_mma = tCtSFB
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] in {64, 192}):
                    # If this is an ODD tile, shift the TMEM start address for
                    # cta_tile_shape_n=192 or 64 case by two words (ignores first 64 columns of SFB)
                    offset = cutlass.Int32((mma_tile_coord_mnl[1] % 2) * 2)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr
                        + self.num_accumulator_tmem_cols
                        + self.num_sfa_tmem_cols
                        + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)

                #
                # Mma mainloop
                #
                for k_tile in range(tile_k_cnt):
                    if is_leader_cta:
                        # Conditionally wait for AB buffer full
                        ab_pipeline.consumer_wait(ab_consumer_state, peek_ab_full_status)

                        if cutlass.const_expr(not self._is_interleaved_utccp()):
                            # Unless UTCCPs are to be interleaved, all SFA/SFB for all
                            # k_blocks are copied before MMA are executed
                            self._mainloop_s2t_copies(
                                ab_consumer_state.index, sfa_s2t_bundle, sfb_s2t_bundle
                            )

                        # tCtAcc += tCrA * tCrSFA * tCrB * tCrSFB
                        num_kblocks = cute.size(tCrA, mode=[2])
                        for k_block in cutlass.range(num_kblocks, unroll_full=True):
                            if cutlass.const_expr(
                                self.enable_breuse
                                and cute.size(tCtAcc.layout, mode=[1]) == 2
                                and cute.size(tCtAcc.layout, mode=[2]) == 1
                            ):
                                tCtAcc_bkeep = tCtAcc[(None, 0, 0)]
                                tCtAcc_breuse = tCtAcc[(None, 1, 0)]

                                a_kblk_crd_keep = (
                                    None,
                                    0,
                                    k_block,
                                    ab_consumer_state.index,
                                )
                                a_kblk_crd_reuse = (
                                    None,
                                    1,
                                    k_block,
                                    ab_consumer_state.index,
                                )
                                b_kblk_crd = (None, 0, k_block, ab_consumer_state.index)

                                sfa_kblk_crd_keep = (None, 0, k_block)
                                sfa_kblk_crd_reuse = (None, 1, k_block)
                                sfb_kblk_crd = (None, 0, k_block)

                                if cutlass.const_expr(self._is_interleaved_utccp()):
                                    self._mainloop_s2t_interleaved_copies(
                                        k_block,
                                        ab_consumer_state.index,
                                        sfa_s2t_bundle,
                                        sfb_s2t_bundle,
                                    )

                                # Keep
                                tiled_mma_bkeep.set(
                                    tcgen05.Field.ACCUMULATE,
                                    k_tile != 0 or k_block != 0,
                                )
                                cute.gemm(
                                    tiled_mma_bkeep,
                                    tCtAcc_bkeep,
                                    [tCrA[a_kblk_crd_keep], tCtSFA[sfa_kblk_crd_keep]],
                                    [tCrB[b_kblk_crd], tCtSFB_mma[sfb_kblk_crd]],
                                    tCtAcc_bkeep,
                                )
                                # Reuse
                                tiled_mma_breuse.set(
                                    tcgen05.Field.ACCUMULATE,
                                    k_tile != 0 or k_block != 0,
                                )
                                cute.gemm(
                                    tiled_mma_breuse,
                                    tCtAcc_breuse,
                                    [
                                        tCrA[a_kblk_crd_reuse],
                                        tCtSFA[sfa_kblk_crd_reuse],
                                    ],
                                    [tCrB[b_kblk_crd], tCtSFB_mma[sfb_kblk_crd]],
                                    tCtAcc_breuse,
                                )
                            else:
                                kblk_crd = (
                                    None,
                                    None,
                                    k_block,
                                    ab_consumer_state.index,
                                )
                                sf_kblk_crd = (None, None, k_block)

                                tiled_mma.set(
                                    tcgen05.Field.ACCUMULATE,
                                    k_tile != 0 or k_block != 0,
                                )
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc,
                                    [tCrA[kblk_crd], tCtSFA[sf_kblk_crd]],
                                    [tCrB[kblk_crd], tCtSFB_mma[sf_kblk_crd]],
                                    tCtAcc,
                                )

                        # Async arrive AB buffer empty
                        ab_pipeline.consumer_release(ab_consumer_state)

                    # Peek (try_wait) AB buffer full for k_tile = k_tile + 1
                    ab_consumer_state.advance()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if ab_consumer_state.count < tile_k_cnt:
                        if is_leader_cta:
                            peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)

                #
                # Async arrive accumulator buffer full
                #
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()

                #
                # Advance to next tile
                #
                if cutlass.const_expr(self.use_clc_dynamic_scheduler):
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    work_tile = tile_sched.get_current_work()
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                else:
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()

            #
            # Wait for accumulator buffer empty
            #
            acc_pipeline.producer_tail(acc_producer_state)
        #
        # Specialized epilogue warps: SwiGLU + NVFP4 quantize (the only part that differs from
        # the parent's kernel_impl; no C staging, no TMA store)
        #
        if warp_idx < self.mma_warp_id:
            #
            # Alloc tensor memory buffer
            #
            tmem.allocate(self.num_tmem_alloc_cols)

            #
            # Bar sync for retrieve tensor memory ptr from shared memory
            #
            tmem.wait_for_alloc()

            #
            # Retrieving tensor memory ptr and make accumulator tensor
            #
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            tCtAcc = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )

            # The epilogue's operands: down's quantize multiplier and the output buffers.
            gs_value = gs[0]
            codes_base = Int64(mCodes.iterator.toint())
            sf_base = Int64(mSF.iterator.toint())
            rows = mCodes.shape[0]
            row_bytes = mCodes.shape[1]

            #
            # Persistent tile scheduling loop
            #
            work_tile = tile_sched.initial_work_tile_info()

            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )

                if cutlass.const_expr(self.use_clc_dynamic_scheduler):
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    work_tile = tile_sched.get_current_work()
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                else:
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()

                acc_consumer_state = self._swiglu_nvfp4_epilogue(
                    tidx,
                    tCtAcc,
                    tCgC,
                    epi_tile,
                    mma_tile_coord_mnl,
                    mma_tile_coord_v,
                    alpha_value,
                    gs_value,
                    codes_base,
                    sf_base,
                    rows,
                    row_bytes,
                    acc_consumer_state,
                    acc_pipeline,
                )

            #
            # Dealloc the tensor memory buffer
            #
            tmem.relinquish_alloc_permit()
            tmem.free(acc_tmem_ptr)

        #
        # Specialized scheduler warp (CLC dynamic only)
        #
        if cutlass.const_expr(self.use_clc_dynamic_scheduler):
            is_first_cta_in_cluster = cta_rank_in_cluster == 0
            if warp_idx == self.sched_warp_id and is_first_cta_in_cluster:
                clc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.ProducerConsumer,
                    self.num_clc_stage,
                )
                while work_tile.is_valid_tile:
                    clc_pipeline.producer_acquire(clc_producer_state)
                    mbarrier_addr = clc_pipeline.producer_get_barrier(clc_producer_state)
                    tile_sched.advance_to_next_work(mbarrier_addr)
                    clc_producer_state.advance()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    work_tile = tile_sched.get_current_work()
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                clc_pipeline.producer_tail(clc_producer_state)

    @cute.jit
    def _swiglu_nvfp4_epilogue(
        self,
        epi_tidx: Int32,
        tCtAcc_base: cute.Tensor,
        tCgC_base: cute.Tensor,
        epi_tile: cute.Tile,
        mma_tile_coord_mnl: Tuple[Int32, Int32, Int32],
        mma_tile_coord_v: Int32,
        alpha_value: BFloat16,
        gs_value: Float32,
        codes_base: Int64,
        sf_base: Int64,
        rows: Int32,
        row_bytes: Int32,
        acc_consumer_state: pipeline.PipelineState,
        acc_pipeline: pipeline.PipelineAsync,
    ) -> pipeline.PipelineState:
        """One accumulator tile -> NVFP4 codes and scales of its 128 rows x 128 features.

        The TMEM partition is ``utils.gemm.sm100.epilogue_tma_store``'s (same copy atom, same
        (128, 32) subtiles), so each thread holds one row and 32 consecutive columns of a
        subtile. Subtile ``c`` (gate features ``32c ..``) pairs with subtile ``c + 4`` (the up
        features of the same indices); a pair is two 16-feature NVFP4 blocks, one 16-byte codes
        store and one 2-byte scales store per row. The loop over the 4 pairs is a dynamic loop
        (``cutlass.range``, as the Blackwell family's epilogues run theirs), so its body is
        emitted once rather than unrolled 4 times. The accumulator stage is released, after a
        TMEM-load fence, once the last subtile pair is in registers (the same in-loop release
        as dense_blockscaled_gemm_persistent.py's ``overlapping_accum`` path).
        """
        # ((MMA_ATOM_M, MMA_M), (MMA_ATOM_N, MMA_N), ...): epilogue_tma_store's views.
        tCgC = utils.gemm.sm100.transform_partitioned_tensor_layout(tCgC_base)
        tCtAcc = utils.gemm.sm100.transform_partitioned_tensor_layout(tCtAcc_base)
        tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = utils.gemm.sm100.epilogue_tmem_copy_and_partition(
            self, epi_tidx, tCtAcc, tCgC, epi_tile, self.use_2cta_instrs
        )
        # (T2R, T2R_M, T2R_N): this thread's (row, column) inside a subtile (the identity-tensor
        # partition kernels/blackwell/dense_blockscaled_gemm_act_fusion.py reads its row from).
        tTR_cC = tiled_copy_t2r.get_slice(epi_tidx).partition_D(cute.make_identity_tensor(epi_tile))
        tTR_rG = cute.make_rmem_tensor(tTR_rAcc.shape, Float32)
        tTR_rU = cute.make_rmem_tensor(tTR_rAcc.shape, Float32)

        # This thread's output row, its codes row and its scale-row offset (128x4 swizzle:
        # [m // 128][k // 4][m % 32][(m % 128) // 32][k % 4], k = feature // 16).
        row = (
            mma_tile_coord_mnl[0] * self.mma_tiler[0]
            + mma_tile_coord_v * self.cta_tile_shape_mnk[0]
            + tTR_cC[0][0]
        )
        padded_rows = (rows + 127) // 128 * 128
        n_tile = mma_tile_coord_mnl[1]
        features_per_tile = self.cta_tile_shape_mnk[1] // 2
        sf_cols = row_bytes // 8
        row64 = Int64(row)
        codes_row = codes_base + row64 * Int64(row_bytes) + Int64(n_tile * (features_per_tile // 2))
        sf_row = (
            sf_base
            + (row64 // 128) * Int64(sf_cols * 128)
            + (row64 % 32) * 16
            + ((row64 % 128) // 32) * 4
            + Int64(n_tile * (features_per_tile // 64) * 512)
        )

        # Set tensor memory buffer for current tile
        # (T2R, T2R_M, T2R_N, EPI_M, EPI_M)
        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]

        #
        # Wait for accumulator buffer full
        #
        acc_pipeline.consumer_wait(acc_consumer_state)

        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
        half = cute.size(tTR_tAcc.shape, mode=[3]) // 2

        # EPI_TILE_N == 32 (checked by _check_fused_config): subtile c holds features
        # 32c .. 32c + 31 = NVFP4 blocks (k) 2c and 2c + 1.
        for c in cutlass.range(half, unroll=1):
            # gate subtile c and up subtile c + half, rounded as the parent's epilogue rounds C
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, c)], tTR_rAcc)
            tTR_rG.store((alpha_value * tTR_rAcc.load().to(self.c_dtype)).to(Float32))
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, c + half)], tTR_rAcc)
            tTR_rU.store((alpha_value * tTR_rAcc.load().to(self.c_dtype)).to(Float32))
            if c == half - 1:
                # Every TMEM read of this tile is done: hand the stage back to the MMA warp.
                cute.arch.fence_view_async_tmem_load()
                with cute.arch.elect_one():
                    acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()

            # SwiGLU + NVFP4 quantize of the two 16-feature blocks.
            gate_lo = []
            up_lo = []
            gate_hi = []
            up_hi = []
            for i in cutlass.range_constexpr(16):
                gate_lo.append(tTR_rG[i])
                up_lo.append(tTR_rU[i])
                gate_hi.append(tTR_rG[16 + i])
                up_hi.append(tTR_rU[16 + i])
            code_lo0, code_hi0, sf0 = _swiglu_nvfp4_block(gate_lo, up_lo, gs_value)
            code_lo1, code_hi1, sf1 = _swiglu_nvfp4_block(gate_hi, up_hi, gs_value)

            c64 = Int64(c)
            # 32 features = 16 code bytes: one 16-byte store per row.
            if row < rows:
                _st_v4(codes_row + c64 * 16, code_lo0, code_hi0, code_lo1, code_hi1)
            # Blocks 2c and 2c + 1: bytes 2 (c % 2) and 2 (c % 2) + 1 of the swizzled word of
            # k-tile c // 2 (k % 4 = 2c % 4 and 2c % 4 + 1).
            if row < padded_rows:
                _st_sf_pair(sf_row + (c64 // 2) * 512 + (c64 % 2) * 2, sf0, sf1)

        return acc_consumer_state
