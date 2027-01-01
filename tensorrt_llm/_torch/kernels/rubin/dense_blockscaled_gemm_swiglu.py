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
"""SM107 MXFP8 gate/up GEMM of a ``[gate; up]`` weight whose epilogue applies SwiGLU and the 1x128 FP8
quantization of ``silu_and_mul_fp8_quantize_1x128_packed_ue8m0`` (R128c4 scales)."""

import struct
from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.rubin_helpers as sm107_utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05.mma import CollectorOp
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout

from .dense_blockscaled_gemm_persistent import (
    Sm107BlockScaledPersistentDenseGemmMixedClustersKernel,
)

# Output columns per tile: one 1x128 quantization block.
_OUT_BLOCK = 128
_TILE_N = 2 * _OUT_BLOCK
# Accumulator columns per TMEM load.
_CHUNK = 16
# BF16 stash of one tile row for the quantization pass.
_STASH_ROW_BYTES = _OUT_BLOCK * 2


def _f32_literal(value: float) -> str:
    return "0f%08X" % struct.unpack("<I", struct.pack("<f", value))[0]


def _asm(result_type, operands, text, constraints, side_effects, loc, ip):
    return llvm.inline_asm(
        result_type,
        [op.ir_value(loc=loc, ip=ip) for op in operands],
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _swiglu_terms(g0, g1, u0, u1, limit: Optional[float], *, loc=None, ip=None):
    """Clamped gate, 1 + __expf(-gate) and clamped up of two BF16-rounded gate/up accumulator pairs, as
    ``silu_and_mul_fp8_quantize_1x128_packed_ue8m0`` computes them."""
    clamp = ""
    if limit is not None:
        lim, neg = _f32_literal(limit), _f32_literal(-limit)
        clamp = (
            f"min.f32 $0, $0, {lim};\n\tmin.f32 $3, $3, {lim};\n\tmax.f32 $2, $2, {neg};\n\t"
            f"min.f32 $2, $2, {lim};\n\tmax.f32 $5, $5, {neg};\n\tmin.f32 $5, $5, {lim};\n\t"
        )
    # Every input is read before the first output is written (outputs may share input registers).
    text = (
        "{\n\t.reg .b32 pg, pu, t;\n\t"
        "cvt.rn.bf16x2.f32 pg, $7, $6;\n\tcvt.rn.bf16x2.f32 pu, $9, $8;\n\t"
        "shl.b32 t, pg, 16;\n\tmov.b32 $0, t;\n\tand.b32 t, pg, 0xffff0000;\n\tmov.b32 $3, t;\n\t"
        "shl.b32 t, pu, 16;\n\tmov.b32 $2, t;\n\tand.b32 t, pu, 0xffff0000;\n\tmov.b32 $5, t;\n\t"
        + clamp
        + "mul.rn.f32 $1, $0, 0fBFB8AA3B;\n\tmul.rn.f32 $4, $3, 0fBFB8AA3B;\n\t"
        # ex2.approx.ftz differs from the silu kernel's ex2.approx only below 2^-126, where 1 + e rounds to 1.
        "ex2.approx.ftz.f32 $1, $1;\n\tex2.approx.ftz.f32 $4, $4;\n\t"
        "add.rn.f32 $1, $1, 0f3F800000;\n\tadd.rn.f32 $4, $4, 0f3F800000;\n\t}"
    )
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 6),
        [cutlass.Float32(g0), cutlass.Float32(g1), cutlass.Float32(u0), cutlass.Float32(u1)],
        text,
        "=f,=f,=f,=f,=f,=f,f,f,f,f",
        False,
        loc,
        ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(6)
    )


@dsl_user_op
def _div_rn(a, b, *, loc=None, ip=None) -> cutlass.Float32:
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _bf16x2_of_products(s0, u0, s1, u1, *, loc=None, ip=None) -> cutlass.Uint32:
    text = (
        "{\n\t.reg .f32 a, b;\n\tmul.rn.f32 a, $1, $2;\n\tmul.rn.f32 b, $3, $4;\n\t"
        "cvt.rn.bf16x2.f32 $0, b, a;\n\t}"
    )
    operands = [cutlass.Float32(s0), cutlass.Float32(u0), cutlass.Float32(s1), cutlass.Float32(u1)]
    return cutlass.Uint32(_asm(T.i32(), operands, text, "=r,f,f,f,f", False, loc, ip))


@dsl_user_op
def _abs_max_bf16x2(running, pair, *, loc=None, ip=None) -> cutlass.Uint32:
    text = "{\n\t.reg .b32 a;\n\tand.b32 a, $2, 0x7fff7fff;\n\tmax.bf16x2 $0, $1, a;\n\t}"
    return cutlass.Uint32(
        _asm(
            T.i32(), [cutlass.Uint32(running), cutlass.Uint32(pair)], text, "=r,r,r", False, loc, ip
        )
    )


@dsl_user_op
def _ue8m0_of_amax(amax_pair, *, loc=None, ip=None) -> cutlass.Uint32:
    """UE8M0 exponent of max(|values|, 1e-10) / 448, rounded up (the silu kernel's scale)."""
    text = (
        "{\n\t.reg .b32 t;\n\t.reg .f32 a, b, r;\n\t.reg .b16 h;\n\t"
        "shl.b32 t, $1, 16;\n\tmov.b32 a, t;\n\tand.b32 t, $1, 0xffff0000;\n\tmov.b32 b, t;\n\t"
        "max.f32 a, a, b;\n\tmax.f32 a, a, 0f2EDBE6FF;\n\tmov.f32 r, 0f43E00000;\n\trcp.approx.ftz.f32 r, r;\n\t"
        "mul.rn.f32 a, a, r;\n\tcvt.rp.satfinite.ue8m0x2.f32 h, 0f00000000, a;\n\tcvt.u32.u16 $0, h;\n\t}"
    )
    return cutlass.Uint32(_asm(T.i32(), [cutlass.Uint32(amax_pair)], text, "=r,r", False, loc, ip))


@dsl_user_op
def _quant_scale(exponent, *, loc=None, ip=None) -> cutlass.Float32:
    """2^(127 - e) as exp2f computes it, 1 for e = 0."""
    text = (
        "{\n\t.reg .f32 f;\n\t.reg .pred p;\n\tcvt.rn.f32.u32 f, $1;\n\tsub.rn.f32 f, 0f42FE0000, f;\n\t"
        "ex2.approx.f32 f, f;\n\tsetp.eq.u32 p, $1, 0;\n\tselp.f32 $0, 0f3F800000, f, p;\n\t}"
    )
    return cutlass.Float32(_asm(T.f32(), [cutlass.Uint32(exponent)], text, "=f,r", False, loc, ip))


@dsl_user_op
def _e4m3x4(w0, w1, scale, *, loc=None, ip=None) -> cutlass.Uint32:
    """Four E4M3 bytes of two bf16x2 words times ``scale``, in element order."""
    text = (
        "{\n\t.reg .b32 t;\n\t.reg .f32 a, b, c, d;\n\t.reg .b16 h0, h1;\n\t"
        "shl.b32 t, $1, 16;\n\tmov.b32 a, t;\n\tand.b32 t, $1, 0xffff0000;\n\tmov.b32 b, t;\n\t"
        "shl.b32 t, $2, 16;\n\tmov.b32 c, t;\n\tand.b32 t, $2, 0xffff0000;\n\tmov.b32 d, t;\n\t"
        "mul.rn.f32 a, a, $3;\n\tmul.rn.f32 b, b, $3;\n\tmul.rn.f32 c, c, $3;\n\tmul.rn.f32 d, d, $3;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 h0, b, a;\n\tcvt.rn.satfinite.e4m3x2.f32 h1, d, c;\n\t"
        "mov.b32 $0, {h0, h1};\n\t}"
    )
    operands = [cutlass.Uint32(w0), cutlass.Uint32(w1), cutlass.Float32(scale)]
    return cutlass.Uint32(_asm(T.i32(), operands, text, "=r,r,r,f", False, loc, ip))


@dsl_user_op
def _st_shared_v4(addr, a, b, c, d, *, loc=None, ip=None):
    operands = [
        cutlass.Int32(addr),
        cutlass.Uint32(a),
        cutlass.Uint32(b),
        cutlass.Uint32(c),
        cutlass.Uint32(d),
    ]
    _asm(None, operands, "st.shared.v4.b32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", True, loc, ip)


@dsl_user_op
def _ld_shared_v4(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [cutlass.Int32(addr)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        True,
        loc,
        ip,
    )
    return tuple(
        cutlass.Uint32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _st_global_v4(addr, a, b, c, d, *, loc=None, ip=None):
    operands = [
        cutlass.Int64(addr),
        cutlass.Uint32(a),
        cutlass.Uint32(b),
        cutlass.Uint32(c),
        cutlass.Uint32(d),
    ]
    _asm(None, operands, "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", True, loc, ip)


@dsl_user_op
def _st_global_b32(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [cutlass.Int64(addr), cutlass.Uint32(value)],
        "st.global.b32 [$0], $1;",
        "l,r",
        True,
        loc,
        ip,
    )


class Sm107BlockScaledSwigluFp8GemmKernel(Sm107BlockScaledPersistentDenseGemmMixedClustersKernel):
    """Mixed-cluster SM107 MXFP8 GEMM ``x @ [gate; up].T`` writing ``fp8 [M, N / 2]`` and R128c4 UE8M0 scales, bit for
    bit ``silu_and_mul_fp8_quantize_1x128_packed_ue8m0(c, limit, True)`` of its BF16 output ``c``."""

    def __init__(
        self,
        mma_inst_shape: Tuple[int, int, int],
        mma_tiler: Tuple[int, int, int],
        preferred_cluster_shape_mn: Tuple[int, int],
        fallback_cluster_shape_mn: Tuple[int, int],
        swiglu_limit: Optional[float] = None,
        raster_order: str = "n",
        scheduler_type=None,
    ):
        if (
            mma_tiler[0] != mma_inst_shape[0]
            or mma_tiler[1] != _TILE_N
            or mma_inst_shape[1] != _TILE_N
        ):
            raise ValueError("The SwiGLU epilogue takes an (inst_m, 256) tiler without B reuse")
        super().__init__(
            32,
            mma_inst_shape,
            mma_tiler,
            preferred_cluster_shape_mn,
            fallback_cluster_shape_mn,
            0,
            raster_order=raster_order,
            scheduler_type=scheduler_type,
        )
        self.swiglu_limit = (
            None if swiglu_limit is None or swiglu_limit <= 0 else float(swiglu_limit)
        )

    def _compute_stages(
        self,
        tiled_mma,
        mma_tiler_mnk,
        a_dtype,
        b_dtype,
        epi_tile,
        c_dtype,
        c_layout,
        sf_dtype,
        sf_vec_size,
        smem_capacity,
        occupancy,
        with_breuse,
    ):
        # Two accumulator stages; shared memory beyond the A/B/SF stages holds the BF16 stash, no C staging.
        a_bytes = cute.size_in_bytes(
            a_dtype, sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler_mnk, a_dtype, 1)
        )
        b_bytes = cute.size_in_bytes(
            b_dtype, sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler_mnk, b_dtype, 1)
        )
        sfa_bytes = cute.size_in_bytes(
            sf_dtype,
            blockscaled_utils.make_smem_layout_sfa(tiled_mma, mma_tiler_mnk, sf_vec_size, 1),
        )
        sfb_bytes = cute.size_in_bytes(
            sf_dtype,
            blockscaled_utils.make_smem_layout_sfb(tiled_mma, mma_tiler_mnk, sf_vec_size, 1),
        )
        stash_bytes = self.cta_tile_shape_mnk[0] * _STASH_ROW_BYTES
        num_ab_stage = (smem_capacity // occupancy - 1024 - stash_bytes) // (
            a_bytes + b_bytes + sfa_bytes + sfb_bytes
        )
        return 2, num_ab_stage, 1

    def _setup_attributes(self):
        super()._setup_attributes()
        if self.cta_tile_shape_mnk[0] != 128:
            raise ValueError("The SwiGLU epilogue takes 128 accumulator rows per CTA")
        # The stash rides in the C staging buffer of the base kernel.
        self.epi_tile = (128, _OUT_BLOCK)
        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            cutlass.BFloat16, utils.LayoutEnum.ROW_MAJOR, self.epi_tile, 1
        )

    @cute.jit
    def wrapper_swiglu(
        self,
        m: cutlass.Int64,
        n: cutlass.Int64,
        k: cutlass.Int64,
        l: cutlass.Constexpr,  # noqa: E741
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        out_sf_ptr: cute.Pointer,
        alpha_tensor: cute.Tensor,
        preferred_max_active_clusters: cutlass.Constexpr,
        fallback_max_active_clusters: cutlass.Constexpr,
        current_stream: cuda.CUstream,
    ):
        """Entry point for raw-pointer callers: ``a`` [m, k], ``b`` [n, k] = [gate; up], ``out`` [m, n / 2]."""
        self(
            a_ptr,
            b_ptr,
            a_sf_ptr,
            b_sf_ptr,
            out_ptr,
            out_sf_ptr,
            (cutlass.Int32(m), cutlass.Int32(n), cutlass.Int32(k), l),
            preferred_max_active_clusters,
            fallback_max_active_clusters,
            current_stream,
            alpha_tensor,
        )

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        sfb_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        out_sf_ptr: cute.Pointer,
        problem_mnkl: Tuple[int, int, int, int],
        preferred_max_active_clusters: cutlass.Constexpr,
        fallback_max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        alpha: cute.Tensor,
    ):
        self.a_dtype = a_ptr.value_type
        self.b_dtype = b_ptr.value_type
        self.sf_dtype = sfa_ptr.value_type
        # The base kernel's C type: the stash's BF16.
        self.c_dtype = cutlass.BFloat16
        self.a_major_mode, self.b_major_mode, self.c_layout = (
            OperandMajorMode.K,
            OperandMajorMode.K,
            utils.LayoutEnum.ROW_MAJOR,
        )
        m, n, k, l = problem_mnkl  # noqa: E741
        half = n // 2

        self._setup_attributes()

        a_tensor = cute.make_tensor(
            a_ptr, cute.make_ordered_layout((cute.assume(m, 32), k, l), order=(1, 0, 2))
        )
        # Logical row 256 j + 128 h + r of B is weight row h * I + 128 j + r.
        b_tensor = cute.make_tensor(
            b_ptr,
            cute.make_layout(
                ((128, 2, half // 128), cute.assume(k, 32), l),
                stride=((k, half * k, 128 * k), 1, n * k),
            ),
        )
        sfa_tensor = cute.make_tensor(
            sfa_ptr, blockscaled_utils.tile_atom_to_shape_SF(a_tensor.shape, self.sf_vec_size)
        )
        # The same remap on the R128c4 scales: 128-row atoms (h, j) at atom h * (I / 128) + j.
        sfb_phys = blockscaled_utils.tile_atom_to_shape_SF((n, k, l), self.sf_vec_size)
        atom_stride = sfb_phys.stride[0][1]
        sfb_tensor = cute.make_tensor(
            sfb_ptr,
            cute.make_layout(
                ((sfb_phys.shape[0][0], (2, half // 128)), sfb_phys.shape[1], sfb_phys.shape[2]),
                stride=(
                    (sfb_phys.stride[0][0], ((half // 128) * atom_stride, atom_stride)),
                    sfb_phys.stride[1],
                    sfb_phys.stride[2],
                ),
            ),
        )
        # Only the base kernel's descriptor prefetch reads C: the FP8 rows viewed as BF16.
        c_tensor = cute.make_tensor(
            cute.recast_ptr(out_ptr, dtype=cutlass.BFloat16),
            cute.make_layout((m, half // 2, l), stride=(half // 2, 1, m * (half // 2))),
        )

        tiled_mma = sm107_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape,
            a_collector_op=CollectorOp.DISCARD,
            b_collector_op=CollectorOp.DISCARD,
            atom_layout_mnk=(1, 1, 1),
            permutation_mnk=self._get_mma_permutation_mnk(),
        )
        tiled_mma.set(tcgen05.Field.NEGATE_A, False)
        tiled_mma.set(tcgen05.Field.NEGATE_B, False)
        tiled_mma_sfb = sm107_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            cute.nvgpu.tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_sfb,
            a_collector_op=CollectorOp.DISCARD,
            b_collector_op=CollectorOp.DISCARD,
        )
        tiled_mma_sfb.set(tcgen05.Field.NEGATE_A, False)
        tiled_mma_sfb.set(tcgen05.Field.NEGATE_B, False)
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        sfb_smem_layout = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))
        atoms = []
        for cluster_mn, layout_vmnk, layout_sfb_vmnk in (
            (
                self.preferred_cluster_shape_mn,
                self.preferred_cluster_layout_vmnk,
                self.preferred_cluster_layout_sfb_vmnk,
            ),
            (
                self.fallback_cluster_shape_mn,
                self.fallback_cluster_layout_vmnk,
                self.fallback_cluster_layout_sfb_vmnk,
            ),
        ):
            atom_a = cute.nvgpu.make_tiled_tma_atom_A(
                sm100_utils.cluster_shape_to_tma_atom_A(cluster_mn, tiled_mma.thr_id),
                a_tensor,
                a_smem_layout,
                self.mma_tiler,
                tiled_mma,
                layout_vmnk.shape,
            )
            atom_b = cute.nvgpu.make_tiled_tma_atom_B(
                sm100_utils.cluster_shape_to_tma_atom_B(cluster_mn, tiled_mma.thr_id),
                b_tensor,
                b_smem_layout,
                self.mma_tiler,
                tiled_mma,
                layout_vmnk.shape,
            )
            atom_sfa = cute.nvgpu.make_tiled_tma_atom_A(
                sm100_utils.cluster_shape_to_tma_atom_A(cluster_mn, tiled_mma.thr_id),
                sfa_tensor,
                sfa_smem_layout,
                self.mma_tiler,
                tiled_mma,
                layout_vmnk.shape,
                internal_type=cutlass.Int16,
            )
            atom_sfb = cute.nvgpu.make_tiled_tma_atom_B(
                sm100_utils.cluster_shape_to_tma_atom_SFB(cluster_mn, tiled_mma.thr_id),
                sfb_tensor,
                sfb_smem_layout,
                self.mma_tiler_sfb,
                tiled_mma_sfb,
                layout_sfb_vmnk.shape,
                internal_type=cutlass.Int16,
            )
            atoms.append((atom_a, atom_b, atom_sfa, atom_sfb))
        (
            (tma_atom_a, tma_tensor_a),
            (tma_atom_b, tma_tensor_b),
            (tma_atom_sfa, tma_tensor_sfa),
            (tma_atom_sfb, tma_tensor_sfb),
        ) = atoms[0]
        (
            (tma_atom_a_fallback, tma_tensor_a_fallback),
            (tma_atom_b_fallback, tma_tensor_b_fallback),
            (tma_atom_sfa_fallback, tma_tensor_sfa_fallback),
            (tma_atom_sfb_fallback, tma_tensor_sfb_fallback),
        ) = atoms[1]

        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        sfa_copy_size = cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        sfb_copy_size = cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        self.num_tma_load_bytes = (
            a_copy_size + b_copy_size + sfa_copy_size + sfb_copy_size
        ) * atom_thr_size

        epi_smem_layout = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), c_tensor, epi_smem_layout, self.epi_tile
        )

        # Tiles cover the GEMM's [m, n] accumulators.
        (
            self.tile_sched_params,
            self.fallback_tile_sched_params,
            grid,
        ) = self._compute_mixed_cluster_grid(
            cute.make_tensor(a_ptr, cute.make_layout((m, n, l))),
            self.cta_tile_shape_mnk,
            self.preferred_cluster_shape_mn,
            self.fallback_cluster_shape_mn,
            preferred_max_active_clusters,
            fallback_max_active_clusters,
        )

        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_clc_stage * 2]
            clc_response: cute.struct.MemRange[cutlass.Int32, self.num_clc_response_bytes // 4]
            sC: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, cute.cosize(self.c_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        self.swiglu_kernel(
            tiled_mma,
            tiled_mma_sfb,
            (tma_atom_a, tma_atom_a_fallback),
            (tma_tensor_a, tma_tensor_a_fallback),
            (tma_atom_b, tma_atom_b_fallback),
            (tma_tensor_b, tma_tensor_b_fallback),
            (tma_atom_sfa, tma_atom_sfa_fallback),
            (tma_tensor_sfa, tma_tensor_sfa_fallback),
            (tma_atom_sfb, tma_atom_sfb_fallback),
            (tma_tensor_sfb, tma_tensor_sfb_fallback),
            tma_atom_c,
            tma_tensor_c,
            (self.preferred_cluster_layout_vmnk, self.fallback_cluster_layout_vmnk),
            (self.preferred_cluster_layout_sfb_vmnk, self.fallback_cluster_layout_sfb_vmnk),
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.tCtSFA_layout,
            self.tCtSFB_layout,
            self.c_smem_layout_staged,
            self.epi_tile,
            self.tile_sched_params,
            self.fallback_tile_sched_params,
            alpha,
            out_ptr,
            out_sf_ptr,
            m,
            half,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.preferred_cluster_shape_mn, 1),
            fallback_cluster=(*self.fallback_cluster_shape_mn, 1),
            stream=stream,
            min_blocks_per_mp=1,
            smem_merge_branch_allocs=True,
        )

    @cute.kernel
    def swiglu_kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: Tuple[cute.CopyAtom, cute.CopyAtom],
        mA_mkl: Tuple[cute.Tensor, cute.Tensor],
        tma_atom_b: Tuple[cute.CopyAtom, cute.CopyAtom],
        mB_nkl: Tuple[cute.Tensor, cute.Tensor],
        tma_atom_sfa: Tuple[cute.CopyAtom, cute.CopyAtom],
        mSFA_mkl: Tuple[cute.Tensor, cute.Tensor],
        tma_atom_sfb: Tuple[cute.CopyAtom, cute.CopyAtom],
        mSFB_nkl: Tuple[cute.Tensor, cute.Tensor],
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: Tuple[cute.Layout, cute.Layout],
        cluster_layout_sfb_vmnk: Tuple[cute.Layout, cute.Layout],
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        tCtSFA_layout: cute.Layout,
        tCtSFB_layout: cute.Layout,
        c_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
        tile_sched_params,
        fallback_tile_sched_params,
        alpha: cute.Tensor,
        out_ptr: cute.Pointer,
        out_sf_ptr: cute.Pointer,
        m_rows: cutlass.Int32,
        n_out: cutlass.Int32,
    ):
        cbdim_x, cbdim_y, cbdim_z = cute.arch.block_in_cluster_dim()
        is_preferred_cluster = (
            cbdim_x == self.preferred_cluster_shape_mn[0]
            and cbdim_y == self.preferred_cluster_shape_mn[1]
            and cbdim_z == 1
        )
        epilogue_args = (out_ptr, out_sf_ptr, m_rows, n_out)
        if is_preferred_cluster:
            self.kernel_impl(
                tiled_mma,
                None,
                None,
                tiled_mma_sfb,
                tma_atom_a[0],
                mA_mkl[0],
                tma_atom_b[0],
                mB_nkl[0],
                tma_atom_sfa[0],
                mSFA_mkl[0],
                tma_atom_sfb[0],
                mSFB_nkl[0],
                tma_atom_c,
                mC_mnl,
                cluster_layout_vmnk[0],
                cluster_layout_sfb_vmnk[0],
                a_smem_layout_staged,
                b_smem_layout_staged,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
                tCtSFA_layout,
                tCtSFB_layout,
                c_smem_layout_staged,
                epi_tile,
                tile_sched_params,
                lambda x: x,
                self.preferred_cluster_shape_mn,
                self.num_preferred_mcast_ctas_a + self.num_preferred_mcast_ctas_b - 1,
                self.is_preferred_a_mcast,
                self.is_preferred_b_mcast,
                alpha,
                epilogue_args,
            )
        else:
            self.kernel_impl(
                tiled_mma,
                None,
                None,
                tiled_mma_sfb,
                tma_atom_a[1],
                mA_mkl[1],
                tma_atom_b[1],
                mB_nkl[1],
                tma_atom_sfa[1],
                mSFA_mkl[1],
                tma_atom_sfb[1],
                mSFB_nkl[1],
                tma_atom_c,
                mC_mnl,
                cluster_layout_vmnk[1],
                cluster_layout_sfb_vmnk[1],
                a_smem_layout_staged,
                b_smem_layout_staged,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
                tCtSFA_layout,
                tCtSFB_layout,
                c_smem_layout_staged,
                epi_tile,
                fallback_tile_sched_params,
                lambda x: x,
                self.fallback_cluster_shape_mn,
                self.num_fallback_mcast_ctas_a + self.num_fallback_mcast_ctas_b - 1,
                self.is_fallback_a_mcast,
                self.is_fallback_b_mcast,
                alpha,
                epilogue_args,
            )

    @cute.jit
    def _epilogue_tile(
        self,
        tidx,
        warp_idx,
        tma_atom_c,
        tCtAcc,
        sC,
        tCgC,
        epi_tile,
        epi_tiles_executed,
        epilogue_op,
        mma_tile_coord_mnl,
        acc_consumer_state,
        acc_pipeline,
        c_pipeline,
        epilogue_args,
    ):
        """One thread per accumulator row: SwiGLU of the gate/up halves into a BF16 stash row with the row's |max|,
        then the scale and the E4M3 row straight to global memory."""
        out_ptr, out_sf_ptr, m_rows, n_out = epilogue_args
        # (128, 256, STAGE) -> (128, CHUNK, 1, 256 / CHUNK, STAGE)
        tAcc_epi = cute.flat_divide(transform_partitioned_tensor_layout(tCtAcc), (128, _CHUNK))
        tiled_copy_t2r = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), cutlass.Float32),
            tAcc_epi[(None, None, 0, 0, 0)],
        )
        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
        frag_shape = thr_copy_t2r.partition_D(cute.make_identity_tensor((128, _CHUNK))).shape
        r_gate = cute.make_rmem_tensor(frag_shape, cutlass.Float32)
        r_up = cute.make_rmem_tensor(frag_shape, cutlass.Float32)

        stage = acc_consumer_state.index
        stash_row = cutlass.Int32(sC.iterator.toint()) + tidx * _STASH_ROW_BYTES
        swizzle = tidx & 7
        num_chunks = _OUT_BLOCK // _CHUNK

        acc_pipeline.consumer_wait(acc_consumer_state)
        amax = cutlass.Uint32(0)
        for c in cutlass.range(num_chunks, unroll=1):
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, c, stage)], r_gate)
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, num_chunks + c, stage)], r_up)
            cute.arch.fence_view_async_tmem_load()
            # Exponentials of the chunk first, then its divisions: each IEEE division ends in a branch.
            terms = [
                _swiglu_terms(
                    r_gate[2 * i],
                    r_gate[2 * i + 1],
                    r_up[2 * i],
                    r_up[2 * i + 1],
                    self.swiglu_limit,
                )
                for i in range(_CHUNK // 2)
            ]
            silu = [(_div_rn(t[0], t[1]), _div_rn(t[3], t[4])) for t in terms]
            pairs = [_bf16x2_of_products(q[0], t[2], q[1], t[5]) for q, t in zip(silu, terms)]
            for p in pairs:
                amax = _abs_max_bf16x2(amax, p)
            _st_shared_v4(
                stash_row + (((2 * c) ^ swizzle) << 4), pairs[0], pairs[1], pairs[2], pairs[3]
            )
            _st_shared_v4(
                stash_row + (((2 * c + 1) ^ swizzle) << 4), pairs[4], pairs[5], pairs[6], pairs[7]
            )
        with cute.arch.elect_one():
            acc_pipeline.consumer_release(acc_consumer_state)

        exponent = _ue8m0_of_amax(amax)
        scale = _quant_scale(exponent)
        bidx, _, _ = cute.arch.block_idx()
        row0 = mma_tile_coord_mnl[0] * self.mma_tiler[0] + (bidx % (self.mma_tiler[0] // 128)) * 128
        row = row0 + tidx
        out_block = mma_tile_coord_mnl[1]
        # The scheduler rounds the tile grid up to whole clusters: tiles past N or M only drain their accumulators.
        if out_block >= n_out // _OUT_BLOCK:
            row = m_rows
            row0 = m_rows
        if row < m_rows:
            out_row = (
                cutlass.Int64(out_ptr.toint())
                + cutlass.Int64(row) * cutlass.Int64(n_out)
                + cutlass.Int64(out_block * _OUT_BLOCK)
            )
            for q in cutlass.range(num_chunks, unroll=1):
                lo = _ld_shared_v4(stash_row + (((2 * q) ^ swizzle) << 4))
                hi = _ld_shared_v4(stash_row + (((2 * q + 1) ^ swizzle) << 4))
                _st_global_v4(
                    out_row + q * _CHUNK,
                    _e4m3x4(lo[0], lo[1], scale),
                    _e4m3x4(lo[2], lo[3], scale),
                    _e4m3x4(hi[0], hi[1], scale),
                    _e4m3x4(hi[2], hi[3], scale),
                )
        if row0 < m_rows:
            # R128c4: 512 bytes per (128 rows, 4 K32 slots) atom; row r of the atom at (r % 32) * 16 + (r // 32) * 4.
            atom = (row0 // 128) * (n_out // _OUT_BLOCK) + out_block
            offset = cutlass.Int64(atom) * 512 + cutlass.Int64((tidx % 32) * 16 + (tidx // 32) * 4)
            sf_addr = cutlass.Int64(out_sf_ptr.toint()) + offset
            # Padding rows of the last 128-row block get zero scales, as the silu kernel writes them.
            if row < m_rows:
                _st_global_b32(sf_addr, exponent * cutlass.Uint32(0x01010101))
            else:
                _st_global_b32(sf_addr, cutlass.Uint32(0))
        acc_consumer_state.advance()
        return acc_consumer_state


Sm107BlockScaledSwigluFp8GemmKernel.swiglu_kernel.set_name_prefix(
    Sm107BlockScaledSwigluFp8GemmKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
