# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM100 Blackwell CuTe-DSL FP16+Bias Fused SwiGLU kernel for MiniMax-H3 Video VAE.

Targets the Video VAE ViT decoder FFN SwiGLU projection (36 layers/request, FP16 + bias,
CUDA-graph captured in ``TiledAutoencoderKLMiniMaxH3._run_decoder_wave``):
  - Geometry: ``K = 2048``, ``I = 8192``, ``N = 2 * I = 16384``, FP16 inputs/weights/bias/output.
  - Native diffusers ``SwiGLU.proj`` ``[up; gate]`` layout (``gate_first=False``): zero weight or
    bias repacking at load time.
  - Tuned Blackwell GB200 configuration (Wave-2 ABBA champion, ``cute_c4x1_nsub2_acol_gn16_h4_tanh``):
      * ``preferred_cluster_mn=(4, 1)`` with ``(2, 1)`` fallback (2x TMA B-multicast + CLC)
      * ``nsub=2``, ``a_collector=True`` (``FILL``/``LASTUSE`` raw ``tcgen05_mma`` halving
        SMEM->TC operand-A reads under sustained ``SwPowerCap``)
      * ``group_n=16`` (33.6 MB W half-panel fitting cleanly inside one 63 MB GB200 L2 partition
        with explicit TMA L2 hints ``a_hint="first"``, ``b_hint="last"``, ``c_hint="first"``)
      * ``epi_groups=2``, ``hold=4`` (hides epilogue drain), ``skip_oob_pair=True``,
        ``act_mode="tanh"`` (optional ``TRTLLM_H3_VAE_SWIGLU_ACT=ex2`` bit-exact override)
  - Compiled once with dynamic row count ``M`` and ``use_tvm_ffi_env_stream=True`` so it captures
    and replays directly inside PyTorch CUDA graphs on any capture/replay stream.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

VAE_SWIGLU_K_DIM = 2048
VAE_SWIGLU_I_DIM = 8192
VAE_SWIGLU_N_DIM = 2 * VAE_SWIGLU_I_DIM

K_DIM = VAE_SWIGLU_K_DIM
I_DIM = VAE_SWIGLU_I_DIM
N_DIM = VAE_SWIGLU_N_DIM

# Tuned Blackwell SM100+ defaults (Wave-2 ABBA winner: 4.120 ms / 148.3 ms @ M=89,850,
# -10.03 ms vs tuned and -14.13 ms vs default across 36 layers).
_DEFAULT_CLUSTER_SHAPE_MN = (2, 1)
_DEFAULT_PREFERRED_CLUSTER_MN = (4, 1)
_DEFAULT_NSUB = 2
_DEFAULT_EPI_GROUPS = 2
_DEFAULT_HOLD = 4
_DEFAULT_A_COLLECTOR = True
_DEFAULT_GROUP_N = 16
_DEFAULT_ACT_MODE = "tanh"

L2_HINTS = {
    "normal": 0x1000000000000000,
    "first": 0x12F0000000000000,
    "last": 0x14F0000000000000,
}

_CUTE_DSL_AVAILABLE = False
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import cutlass.utils as utils
        import tvm_ffi  # noqa: F401
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import cpasync, tcgen05
        from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.experimental import primitives as prims
        from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
        from cutlass.utils.blackwell_helpers import get_smem_store_op, get_tmem_load_op

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False

_vae_swiglu_cute_failed = False
_COMPILED_KERNELS: dict[tuple[int, bool, str], object] = {}
_DUMMY_BIAS_BY_DEV: dict[int, torch.Tensor] = {}


def _resolve_act_mode() -> str:
    """Resolve active SwiGLU epilogue mode (default ``tanh``; override via ``TRTLLM_H3_VAE_SWIGLU_ACT=ex2``)."""
    raw = os.environ.get("TRTLLM_H3_VAE_SWIGLU_ACT", "").strip().lower()
    if raw in ("ex2", "ex2_rcp"):
        return "ex2_rcp"
    if raw in ("", "tanh"):
        return _DEFAULT_ACT_MODE
    raise ValueError(
        f"Unsupported TRTLLM_H3_VAE_SWIGLU_ACT={raw!r}; expected 'tanh' or 'ex2'/'ex2_rcp'."
    )


def vae_swiglu_cute_available() -> bool:
    """Return True when SM100+ CuTe-DSL fused Video VAE SwiGLU is available on this device."""
    return (
        not _vae_swiglu_cute_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() >= 100
    )


def vae_swiglu_cute_shape_ok(in_features: int, out_features: int) -> bool:
    """Return True when ``(in_features, out_features)`` matches the Video VAE FFN geometry."""
    return in_features == VAE_SWIGLU_K_DIM and out_features == VAE_SWIGLU_N_DIM


def _ensure_aligned_32(tensor: torch.Tensor) -> torch.Tensor:
    """Ensure ``tensor`` is contiguous and 32-byte aligned for TMA and vectorized LDG."""
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & 31) != 0:
        tensor = tensor.clone()
    return tensor


if _CUTE_DSL_AVAILABLE:
    F16 = cutlass.Float16
    F32 = cutlass.Float32

    @dsl_user_op
    def _swiglu_tanh_pair_f32(
        g0: cutlass.Float32,
        g1: cutlass.Float32,
        u0: cutlass.Float32,
        u1: cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        """Packed FP32x2 SwiGLU via ``tanh.approx.f32``: ``((0.5*g)*tanh(0.5*g) + 0.5*g) * u``.

        Only 1 MUFU op per element (half the MUFU pressure of ``ex2 + rcp``), full FP32
        precision (no intermediate FP16/BF16 truncation), and naturally NaN-free for all
        finite inputs (``tanh(+-inf) = +-1``).
        """
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                cutlass.Float32(g0).ir_value(loc=loc, ip=ip),
                cutlass.Float32(g1).ir_value(loc=loc, ip=ip),
                cutlass.Float32(u0).ir_value(loc=loc, ip=ip),
                cutlass.Float32(u1).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .f32 h0, h1, t0, t1;
                .reg .b64 g, u, half, h, t, s;
                mov.b64 g, { $2, $3 };
                mov.b64 u, { $4, $5 };
                mov.b64 half, 0x3f0000003f000000;
                mul.rn.f32x2 h, g, half;
                mov.b64 { h0, h1 }, h;
                tanh.approx.f32 t0, h0;
                tanh.approx.f32 t1, h1;
                mov.b64 t, { t0, t1 };
                fma.rn.f32x2 s, h, t, h;
                mul.rn.f32x2 s, s, u;
                mov.b64 { $0, $1 }, s;
            }""",
            "=f,=f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        y0 = cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip))
        y1 = cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip))
        return y0, y1

    @dsl_user_op
    def _swiglu_ex2_pair_f32(
        g0: cutlass.Float32,
        g1: cutlass.Float32,
        u0: cutlass.Float32,
        u1: cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        """Packed FP32x2 SwiGLU via ``ex2.approx + rcp.approx.ftz`` (no BF16 rounding).

        Computes ``(0.25 * g) * rcp(0.25 * exp2(-log2(e) * g) + 0.25) * u`` in full FP32,
        matching QuACK ``swiglu`` numerics directly.
        """
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                cutlass.Float32(g0).ir_value(loc=loc, ip=ip),
                cutlass.Float32(g1).ir_value(loc=loc, ip=ip),
                cutlass.Float32(u0).ir_value(loc=loc, ip=ip),
                cutlass.Float32(u1).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .f32 e0, e1, d0, d1, r0, r1;
                .reg .b64 g, u, e, d, r, quarter, neg_log2e;
                mov.b64 g, { $2, $3 };
                mov.b64 u, { $4, $5 };
                mov.b64 quarter, 0x3e8000003e800000;
                mov.b64 neg_log2e, 0xbfb8aa3bbfb8aa3b;
                mul.rn.f32x2 e, g, neg_log2e;
                mov.b64 { e0, e1 }, e;
                ex2.approx.f32 e0, e0;
                ex2.approx.f32 e1, e1;
                mov.b64 e, { e0, e1 };
                fma.rn.f32x2 d, e, quarter, quarter;
                mov.b64 { d0, d1 }, d;
                rcp.approx.ftz.f32 r0, d0;
                rcp.approx.ftz.f32 r1, d1;
                mov.b64 r, { r0, r1 };
                mul.rn.f32x2 g, g, quarter;
                mul.rn.f32x2 g, g, r;
                mul.rn.f32x2 g, g, u;
                mov.b64 { $0, $1 }, g;
            }""",
            "=f,=f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        y0 = cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip))
        y1 = cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip))
        return y0, y1

    def _regroup_mma_modes(tensor):
        """((ATOM_M, ATOM_N), MMA_M, MMA_N, ...) -> ((ATOM_M, MMA_M), (ATOM_N, MMA_N), ...)."""
        layout = tensor.layout
        shape = layout.shape
        stride = layout.stride
        new_shape = ((shape[0][0], shape[1]), (shape[0][1], shape[2]), *shape[3:])
        new_stride = ((stride[0][0], stride[1]), (stride[0][1], stride[2]), *stride[3:])
        return cute.make_tensor(tensor.iterator, cute.make_layout(new_shape, stride=new_stride))

    class VaeGateUpSwiGLU:
        """SM100 2-CTA FP16+Bias Fused Gate+Up+SwiGLU kernel for Video VAE (K=2048, I=8192).

        Weight ``mW`` has shape ``(16384, 2048)`` FP16 and bias ``mBias`` has shape ``(16384,)``
        FP16. By default ``gate_first=False`` matches diffusers ``SwiGLU.proj`` ``[up; gate]``
        with zero repacking.
        """

        def __init__(
            self,
            *,
            cluster_shape_mn: tuple[int, int] = (2, 1),
            preferred_cluster_mn: tuple[int, int] | None = None,
            nsub: int = 2,
            epi_groups: int = 2,
            hold: int = 2,
            a_collector: bool = True,
            group_n: int = 32,
            group_m: int = 0,
            a_hint: str | None = "first",
            b_hint: str | None = "last",
            c_hint: str | None = "first",
            epi_n: int = 32,
            mma_inst_tile_k: int = 4,
            skip_oob_pair: bool = True,
            has_bias: bool = True,
            act_mode: str = "tanh",
            gate_first: bool = False,
        ):
            assert nsub in (1, 2)
            assert epi_groups in (1, 2, 4)
            assert act_mode in ("tanh", "ex2_rcp")
            assert epi_n == 32, "epi_n=32 guarantees exact 32-col Ld32x32bOp(x32) bias mapping"
            self.acc_dtype = cutlass.Float32
            self.use_2cta_instrs = True
            self.cta_group = tcgen05.CtaGroup.TWO
            self.mma_tiler_mn = (256, 256)
            self.half_n = self.mma_tiler_mn[1] // 2
            self.cluster_shape_mn = cluster_shape_mn
            self.preferred_cluster_mn = preferred_cluster_mn
            slot_mn = preferred_cluster_mn or cluster_shape_mn
            self.slot_m = slot_mn[0]
            self.slot_n = slot_mn[1]
            assert self.slot_m % cluster_shape_mn[0] == 0
            assert self.slot_n % cluster_shape_mn[1] == 0
            self.nsub = nsub
            self.hold = hold
            self.a_collector = a_collector
            self.group_n = group_n
            self.group_m = group_m
            self.a_hint = a_hint
            self.b_hint = b_hint
            self.c_hint = c_hint
            self.epi_n = epi_n
            self.mma_inst_tile_k = mma_inst_tile_k
            self.skip_oob_pair = skip_oob_pair
            self.has_bias = has_bias
            self.act_mode = act_mode
            self.gate_first = gate_first
            self.arch = "sm_100"

            self.occupancy = 1
            self.epi_groups = epi_groups
            self.epilogue_warp_id = (0, 1, 2, 3) + tuple(range(6, 6 + 4 * (epi_groups - 1)))
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sched_warp_id = 6 + 4 * (epi_groups - 1)
            self.threads_per_cta = 32 * (3 + len(self.epilogue_warp_id))
            self.epilog_sync_bar_id = (1, 3, 4, 5)
            self.tmem_alloc_sync_bar_id = 2
            self.smem_capacity = 232448

        def _setup_attributes(self):
            self.tiled_mma = utils.sm100.make_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                self.a_major_mode,
                self.b_major_mode,
                self.acc_dtype,
                self.cta_group,
                self.mma_tiler_mn,
            )
            tiled_mma = self.tiled_mma
            mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
            self.mma_tiler = (
                self.mma_tiler_mn[0],
                self.mma_tiler_mn[1],
                mma_inst_shape_k * self.mma_inst_tile_k,
            )
            self.cta_tile_shape_mnk = (
                self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
                self.mma_tiler[1],
                self.mma_tiler[2],
            )
            self.out_cta_tile = (self.cta_tile_shape_mnk[0], self.half_n)

            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)),
                (tiled_mma.thr_id.shape,),
            )
            self.pref_cluster_layout_vmnk = None
            if cutlass.const_expr(self.preferred_cluster_mn is not None):
                self.pref_cluster_layout_vmnk = cute.tiled_divide(
                    cute.make_layout((*self.preferred_cluster_mn, 1)),
                    (tiled_mma.thr_id.shape,),
                )

            self.epi_tile = (
                cute.make_layout(self.cta_tile_shape_mnk[0]),
                cute.make_layout(self.epi_n),
            )

            self.num_acc_stage = 2 if self.nsub == 1 else 1
            assert self.num_acc_stage * self.nsub * self.mma_tiler_mn[1] <= 512
            a_smem_one = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
            b_smem_one = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, 1)
            ab_bytes = cute.size_in_bytes(
                self.a_dtype, a_smem_one
            ) + self.nsub * cute.size_in_bytes(self.b_dtype, b_smem_one)
            c_smem_one = utils.sm100.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, 1
            )
            c_bytes = cute.size_in_bytes(self.c_dtype, c_smem_one)
            reserved = 1024
            num_c_stage = 2
            self.num_ab_stage = (self.smem_capacity - reserved - num_c_stage * c_bytes) // ab_bytes
            num_c_stage += (
                self.smem_capacity - reserved - num_c_stage * c_bytes - self.num_ab_stage * ab_bytes
            ) // c_bytes
            self.num_c_stage = num_c_stage - num_c_stage % self.epi_groups
            assert self.num_c_stage >= self.epi_groups

            self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
                tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
            )
            self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
                tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
            )
            self.c_smem_layout_staged = utils.sm100.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage
            )

            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, self.num_acc_stage * self.nsub)
            )
            self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(tCtAcc_fake, arch=self.arch)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mBias: cute.Tensor,
            mOut: cute.Tensor,
            stream,
        ):
            S = mX.shape[0]
            K = K_DIM
            inter_dim = I_DIM
            H = self.half_n
            a = cute.make_tensor(mX.iterator, cute.make_layout((S, K, 1), stride=(K, 1, 0)))
            b = cute.make_tensor(
                mW.iterator,
                cute.make_layout(
                    ((H, 2, inter_dim // H), K, 1),
                    stride=((K, inter_dim * K, H * K), 1, 0),
                ),
            )
            c = cute.make_tensor(
                mOut.iterator, cute.make_layout((S, inter_dim, 1), stride=(inter_dim, 1, 0))
            )

            self.a_dtype = a.element_type
            self.b_dtype = b.element_type
            self.c_dtype = c.element_type
            self.a_major_mode = tcgen05.OperandMajorMode.K
            self.b_major_mode = tcgen05.OperandMajorMode.K
            self.c_layout = utils.LayoutEnum.ROW_MAJOR

            self._setup_attributes()
            tiled_mma = self.tiled_mma
            atom_thr_size = cute.size(tiled_mma.thr_id.shape)

            a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
            b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))

            def make_ab_atoms(cluster_mn, cluster_layout_vmnk):
                a_op = utils.sm100.cluster_shape_to_tma_atom_A(cluster_mn, tiled_mma.thr_id)
                atom_a, tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                    a_op,
                    a,
                    a_smem_layout,
                    self.mma_tiler,
                    tiled_mma,
                    cluster_layout_vmnk.shape,
                )
                b_op = utils.sm100.cluster_shape_to_tma_atom_B(cluster_mn, tiled_mma.thr_id)
                atom_b, tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                    b_op,
                    b,
                    b_smem_layout,
                    self.mma_tiler,
                    tiled_mma,
                    cluster_layout_vmnk.shape,
                )
                return atom_a, tensor_a, atom_b, tensor_b

            tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b = make_ab_atoms(
                self.cluster_shape_mn, self.cluster_layout_vmnk
            )
            tma_atom_a_p, tma_tensor_a_p, tma_atom_b_p, tma_tensor_b_p = (
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
            )
            if cutlass.const_expr(self.preferred_cluster_mn is not None):
                tma_atom_a_p, tma_tensor_a_p, tma_atom_b_p, tma_tensor_b_p = make_ab_atoms(
                    self.preferred_cluster_mn, self.pref_cluster_layout_vmnk
                )
            a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
            b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
            self.num_tma_load_bytes = (a_copy_size + self.nsub * b_copy_size) * atom_thr_size

            epi_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), c, epi_smem_layout, self.epi_tile
            )

            slot_tile_m = self.out_cta_tile[0] * self.slot_m
            num_m_clusters = (S + (slot_tile_m - 1)) // slot_tile_m
            num_n_tiles = inter_dim // H // self.nsub
            assert num_n_tiles * H * self.nsub == inter_dim
            assert num_n_tiles % self.slot_n == 0
            num_n_clusters = num_n_tiles // self.slot_n
            num_slot_tiles = num_m_clusters * num_n_clusters
            grid = (self.slot_m, self.slot_n, num_slot_tiles)

            kernel_obj = self._kernel(
                tiled_mma,
                tma_atom_a_p,
                tma_tensor_a_p,
                tma_atom_b_p,
                tma_tensor_b_p,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_c,
                tma_tensor_c,
                mBias,
                self.pref_cluster_layout_vmnk
                if self.preferred_cluster_mn is not None
                else self.cluster_layout_vmnk,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.c_smem_layout_staged,
                self.epi_tile,
                num_m_clusters,
                S,
            )
            if cutlass.const_expr(self.preferred_cluster_mn is not None):
                kernel_obj.launch(
                    grid=grid,
                    block=[self.threads_per_cta, 1, 1],
                    cluster=(*self.preferred_cluster_mn, 1),
                    fallback_cluster=(*self.cluster_shape_mn, 1),
                    stream=stream,
                    smem_merge_branch_allocs=True,
                )
            else:
                kernel_obj.launch(
                    grid=grid,
                    block=[self.threads_per_cta, 1, 1],
                    cluster=(*self.cluster_shape_mn, 1),
                    stream=stream,
                )

        @cute.jit
        def _clc_next(self, clc_pipeline, clc_state, clc_response_ptr, x_in_cl, y_in_cl):
            clc_pipeline.consumer_wait(clc_state)
            rx, ry, rz, vld = cute.arch.clc_response(clc_response_ptr)
            cute.arch.fence_proxy("async.shared", space="cta")
            clc_pipeline.consumer_release(clc_state)
            clc_state.advance()
            return rx + x_in_cl, ry + y_in_cl, rz, vld != 0, clc_state

        def _tile_mn(self, tile_idx, num_m_clusters):
            num_n_clusters = (I_DIM // self.half_n // self.nsub) // self.slot_n
            if cutlass.const_expr(self.group_m > 0):
                gsz = self.group_m * num_n_clusters
                grp = tile_idx // gsz
                r = tile_idx - grp * gsz
                gm = cutlass.min(self.group_m, num_m_clusters - grp * self.group_m)
                n_cl = r // gm
                m_cl = grp * self.group_m + (r - n_cl * gm)
            else:
                gsz = num_m_clusters * self.group_n
                grp = tile_idx // gsz
                r = tile_idx - grp * gsz
                gn = cutlass.min(self.group_n, num_n_clusters - grp * self.group_n)
                m_cl = r // gn
                n_cl = grp * self.group_n + (r - m_cl * gn)
            return m_cl, n_cl

        @cute.kernel
        def _kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a_p: cute.CopyAtom,
            mA_mkl_p: cute.Tensor,
            tma_atom_b_p: cute.CopyAtom,
            mB_nkl_p: cute.Tensor,
            tma_atom_a: cute.CopyAtom,
            mA_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB_nkl: cute.Tensor,
            tma_atom_c: cute.CopyAtom,
            mC_mnl: cute.Tensor,
            mBias: cute.Tensor,
            pref_cluster_layout_vmnk: cute.Layout,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            epi_tile: cute.Tile,
            num_m_clusters: cutlass.Int32,
            S: cutlass.Int32,
        ):
            if cutlass.const_expr(self.preferred_cluster_mn is None):
                self._body(
                    tiled_mma,
                    tma_atom_a,
                    mA_mkl,
                    tma_atom_b,
                    mB_nkl,
                    tma_atom_c,
                    mC_mnl,
                    mBias,
                    cluster_layout_vmnk,
                    a_smem_layout_staged,
                    b_smem_layout_staged,
                    c_smem_layout_staged,
                    epi_tile,
                    num_m_clusters,
                    S,
                    self.cluster_shape_mn,
                )
            else:
                cbdim_x, cbdim_y, _ = cute.arch.block_in_cluster_dim()
                if (
                    cbdim_x == self.preferred_cluster_mn[0]
                    and cbdim_y == self.preferred_cluster_mn[1]
                ):
                    self._body(
                        tiled_mma,
                        tma_atom_a_p,
                        mA_mkl_p,
                        tma_atom_b_p,
                        mB_nkl_p,
                        tma_atom_c,
                        mC_mnl,
                        mBias,
                        pref_cluster_layout_vmnk,
                        a_smem_layout_staged,
                        b_smem_layout_staged,
                        c_smem_layout_staged,
                        epi_tile,
                        num_m_clusters,
                        S,
                        self.preferred_cluster_mn,
                    )
                else:
                    self._body(
                        tiled_mma,
                        tma_atom_a,
                        mA_mkl,
                        tma_atom_b,
                        mB_nkl,
                        tma_atom_c,
                        mC_mnl,
                        mBias,
                        cluster_layout_vmnk,
                        a_smem_layout_staged,
                        b_smem_layout_staged,
                        c_smem_layout_staged,
                        epi_tile,
                        num_m_clusters,
                        S,
                        self.cluster_shape_mn,
                    )

        @cute.jit
        def _body(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB_nkl: cute.Tensor,
            tma_atom_c: cute.CopyAtom,
            mC_mnl: cute.Tensor,
            mBias: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            epi_tile: cute.Tile,
            num_m_clusters: cutlass.Int32,
            S: cutlass.Int32,
            cluster_shape_mn: cutlass.Constexpr,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_c)

            atom_thr_size = cute.size(tiled_mma.thr_id.shape)
            use_2cta_instrs = atom_thr_size == 2

            bidx, bidy, bidz = cute.arch.block_idx()
            mma_tile_coord_v = bidx % atom_thr_size
            is_leader_cta = mma_tile_coord_v == 0
            pairs_per_slot = self.slot_m // atom_thr_size
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
            x_in_cl = (
                block_in_cluster_coord_vmnk[0] + block_in_cluster_coord_vmnk[1] * atom_thr_size
            )
            y_in_cl = block_in_cluster_coord_vmnk[2]

            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, max(self.num_acc_stage, self.nsub) * 2
                ]
                tmem_dealloc_mbar: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
                clc_response: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

            smem = utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
                num_stages=self.num_ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
                tx_count=self.num_tma_load_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                enable_multicast_signaling=True,
                defer_sync=True,
            ).make_participants()

            num_acc_consumer_threads = len(self.epilogue_warp_id) * (2 if use_2cta_instrs else 1)
            acc_pipes = []
            for j in cutlass.range_constexpr(1 if self.nsub == 1 else self.nsub):
                acc_pipes.append(
                    pipeline.PipelineUmmaAsync.create(
                        barrier_storage=storage.acc_full_mbar_ptr.data_ptr() + 2 * j,
                        num_stages=self.num_acc_stage,
                        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                        consumer_group=pipeline.CooperativeGroup(
                            pipeline.Agent.Thread, num_acc_consumer_threads
                        ),
                        cta_layout_vmnk=cluster_layout_vmnk,
                        defer_sync=True,
                    )
                )

            cluster_size = cluster_shape_mn[0] * cluster_shape_mn[1]
            num_role_warps = 2 + len(self.epilogue_warp_id)
            clc_pipeline = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * (1 + cluster_size * num_role_warps)
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            clc_response_ptr = storage.clc_response.data_ptr()
            clc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

            tmem_alloc_barrier = pipeline.NamedBarrier(
                barrier_id=self.tmem_alloc_sync_bar_id,
                num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
            )
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.epilogue_warp_id[0],
                is_two_cta=use_2cta_instrs,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )

            pipeline_init_arrive(cluster_shape_mn=cluster_shape_mn, is_relaxed=True)

            sA = smem.allocate_tensor(
                element_type=self.a_dtype,
                layout=a_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=a_smem_layout_staged.inner,
            )
            sBs = [
                smem.allocate_tensor(
                    element_type=self.b_dtype,
                    layout=b_smem_layout_staged.outer,
                    byte_alignment=128,
                    swizzle=b_smem_layout_staged.inner,
                )
                for _ in range(self.nsub)
            ]
            sC = smem.allocate_tensor(
                element_type=self.c_dtype,
                layout=c_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=c_smem_layout_staged.inner,
            )

            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

            gA_mkl = cute.local_tile(
                mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            gB_nkl = cute.local_tile(
                mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            k_tile_cnt = cute.size(gA_mkl, mode=[3])

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            tCgA = thr_mma.partition_A(gA_mkl)
            tCgB = thr_mma.partition_B(gB_nkl)

            a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                block_in_cluster_coord_vmnk[2],
                a_cta_layout,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
            tBsBs = []
            tBgB = None
            for j in cutlass.range_constexpr(self.nsub):
                tBsB_j, tBgB = cpasync.tma_partition(
                    tma_atom_b,
                    block_in_cluster_coord_vmnk[1],
                    b_cta_layout,
                    cute.group_modes(sBs[j], 0, 3),
                    cute.group_modes(tCgB, 0, 3),
                )
                tBsBs.append(tBsB_j)

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrBs = [tiled_mma.make_fragment_B(sBs[j]) for j in range(self.nsub)]
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, self.num_acc_stage * self.nsub)
            )

            pipeline_init_wait(cluster_shape_mn=cluster_shape_mn)

            tmem.allocate(self.num_tmem_alloc_cols)
            if warp_idx != self.tma_warp_id and warp_idx != self.sched_warp_id:
                tmem.wait_for_alloc()

            # CLC scheduler warp
            if warp_idx == self.sched_warp_id:
                if cta_rank_in_cluster == 0:
                    clc_prod_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.ProducerConsumer, 1
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        clc_pipeline.producer_acquire(clc_prod_state)
                        mbar_addr = clc_pipeline.producer_get_barrier(clc_prod_state)
                        with cute.arch.elect_one():
                            cute.arch.issue_clc_query(mbar_addr, clc_response_ptr)
                        clc_prod_state.advance()
                        _, _, _, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, 0, 0
                        )
                    clc_pipeline.producer_tail(clc_prod_state)

            # TMA load warp
            if warp_idx == self.tma_warp_id:
                tile_idx = bidz
                x_cta = bidx
                y_cta = bidy
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, n_cl = self._tile_mn(tile_idx, num_m_clusters)
                    pair_in_slot = x_cta // atom_thr_size
                    m_tile = m_cl * pairs_per_slot + pair_in_slot
                    n_base = (n_cl * self.slot_n + y_cta) * self.nsub
                    tAgA_slice = tAgA[(None, m_tile, None, 0)]
                    tBgB_slices = [tBgB[(None, n_base + j, None, 0)] for j in range(self.nsub)]

                    ab_producer.reset()
                    peek_ab_empty_status = ab_producer.try_acquire()

                    for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                        if cutlass.const_expr(self.a_hint is None):
                            cute.copy(
                                tma_atom_a,
                                tAgA_slice[(None, handle.count)],
                                tAsA[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=a_full_mcast_mask,
                            )
                        else:
                            cute.copy(
                                tma_atom_a,
                                tAgA_slice[(None, handle.count)],
                                tAsA[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=a_full_mcast_mask,
                                cache_policy=cutlass.Int64(L2_HINTS[self.a_hint]),
                            )
                        for j in cutlass.range_constexpr(self.nsub):
                            if cutlass.const_expr(self.b_hint is None):
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_slices[j][(None, handle.count)],
                                    tBsBs[j][(None, handle.index)],
                                    tma_bar_ptr=handle.barrier,
                                    mcast_mask=b_full_mcast_mask,
                                )
                            else:
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_slices[j][(None, handle.count)],
                                    tBsBs[j][(None, handle.index)],
                                    tma_bar_ptr=handle.barrier,
                                    mcast_mask=b_full_mcast_mask,
                                    cache_policy=cutlass.Int64(L2_HINTS[self.b_hint]),
                                )
                        peek_ab_empty_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_empty_status = ab_producer.try_acquire()

                    x_cta, y_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, x_in_cl, y_in_cl
                    )

                ab_producer.tail()

            # MMA warp
            if warp_idx == self.mma_warp_id:
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                tile_idx = bidz
                x_cta = bidx

                if cutlass.const_expr(self.nsub == 1):
                    acc_producer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_acc_stage
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        m_cl, _ = self._tile_mn(tile_idx, num_m_clusters)
                        pair_row0 = (
                            m_cl * self.slot_m + (x_cta - mma_tile_coord_v)
                        ) * self.out_cta_tile[0]
                        pair_active = cutlass.Boolean(True)
                        if cutlass.const_expr(self.skip_oob_pair):
                            pair_active = pair_row0 < S

                        tCtAcc0 = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                        ab_consumer.reset()
                        peek_ab_full_status = cutlass.Boolean(1)
                        if is_leader_cta:
                            peek_ab_full_status = ab_consumer.try_wait()
                            acc_pipes[0].producer_acquire(acc_producer_state)

                        if pair_active:
                            for k_tile in range(k_tile_cnt):
                                if is_leader_cta:
                                    handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                                    tile_crd = (None, None, None, handle.index)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                                    cute.gemm(
                                        tiled_mma,
                                        tCtAcc0,
                                        tCrA[tile_crd],
                                        tCrBs[0][tile_crd],
                                        tCtAcc0,
                                    )
                                    handle.release()
                                    peek_ab_full_status = cutlass.Boolean(1)
                                    if handle.count + 1 < k_tile_cnt:
                                        peek_ab_full_status = ab_consumer.try_wait()
                        else:
                            for _k_tile in cutlass.range(k_tile_cnt, unroll=1):
                                if is_leader_cta:
                                    handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                                    handle.release()
                                    peek_ab_full_status = cutlass.Boolean(1)
                                    if handle.count + 1 < k_tile_cnt:
                                        peek_ab_full_status = ab_consumer.try_wait()

                        if is_leader_cta:
                            acc_pipes[0].producer_commit(acc_producer_state)
                        acc_producer_state.advance()
                        x_cta, _, tile_idx, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, x_in_cl, y_in_cl
                        )

                    acc_pipes[0].producer_tail(acc_producer_state)

                if cutlass.const_expr(self.nsub == 2):
                    P = self.hold if self.hold > 0 else self.num_ab_stage
                    assert P <= self.num_ab_stage and k_tile_cnt >= 2 * P
                    accs = [tCtAcc_base[(None, None, None, j)] for j in range(2)]
                    if cutlass.const_expr(self.a_collector):
                        stage_bytes = cute.size_in_bytes(
                            self.a_dtype, cute.slice_(a_smem_layout_staged, (None, None, None, 0))
                        )
                        kphase_bytes = cute.size(tiled_mma.shape_mnk, mode=[2]) * (
                            self.a_dtype.width // 8
                        )
                        num_kphase = cute.size(tCrA, mode=[2])
                        idesc = prims.Tcgen05InstrDesc.build(
                            c_dtype=self.acc_dtype,
                            a_dtype=self.a_dtype,
                            b_dtype=self.b_dtype,
                            a_major=0,
                            b_major=0,
                            m_dim=self.mma_tiler[0],
                            n_dim=self.mma_tiler[1],
                        )
                        acc_tmem = [
                            prims.make_tmem_ptr(accs[j].iterator.toint(), self.acc_dtype)
                            for j in range(2)
                        ]
                        desc_a_root = prims.Tcgen05SmemDesc.build(
                            start_address=sA.iterator.toint(),
                            leading_byte_offset=16,
                            stride_byte_offset=1024,
                            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
                        )
                        desc_b_roots = [
                            prims.Tcgen05SmemDesc.build(
                                start_address=sBs[j].iterator.toint(),
                                leading_byte_offset=16,
                                stride_byte_offset=1024,
                                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
                            )
                            for j in range(2)
                        ]
                    acc_s0 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    acc_s1 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    valid = cutlass.Boolean(True)
                    while valid:
                        m_cl, _ = self._tile_mn(tile_idx, num_m_clusters)
                        pair_row0 = (
                            m_cl * self.slot_m + (x_cta - mma_tile_coord_v)
                        ) * self.out_cta_tile[0]
                        pair_active = cutlass.Boolean(True)
                        if cutlass.const_expr(self.skip_oob_pair):
                            pair_active = pair_row0 < S

                        if is_leader_cta:
                            ab_consumer.reset()
                            if pair_active:
                                acc_pipes[0].producer_acquire(acc_s0)
                                held = []
                                for kk in cutlass.range_constexpr(P):
                                    h = ab_consumer.wait_and_advance()
                                    crd = (None, None, None, h.index)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, kk != 0)
                                    cute.gemm(tiled_mma, accs[0], tCrA[crd], tCrBs[0][crd], accs[0])
                                    held.append(h)
                                acc_pipes[1].producer_acquire(acc_s1)
                                for kk in cutlass.range_constexpr(P):
                                    crd = (None, None, None, held[kk].index)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, kk != 0)
                                    cute.gemm(tiled_mma, accs[1], tCrA[crd], tCrBs[1][crd], accs[1])
                                    held[kk].release()
                                for _k_tile in cutlass.range(P, k_tile_cnt - P, 1, unroll=1):
                                    h = ab_consumer.wait_and_advance()
                                    if cutlass.const_expr(self.a_collector):
                                        soff = cutlass.Int32(h.index) * stage_bytes
                                        da = desc_a_root.advance_start_address(soff)
                                        db0 = desc_b_roots[0].advance_start_address(soff)
                                        db1 = desc_b_roots[1].advance_start_address(soff)
                                        if prims.elect_sync():
                                            for kp in cutlass.range_constexpr(num_kphase):
                                                koff = kp * kphase_bytes
                                                dak = da.advance_start_address(koff)
                                                prims.tcgen05_mma(
                                                    prims.Tcgen05MMAKind.F16,
                                                    prims.CTAGroup.CTA_2,
                                                    acc_tmem[0],
                                                    dak,
                                                    db0.advance_start_address(koff),
                                                    idesc,
                                                    True,
                                                    collector_op=prims.Tcgen05MMACollectorOp.FILL,
                                                )
                                                prims.tcgen05_mma(
                                                    prims.Tcgen05MMAKind.F16,
                                                    prims.CTAGroup.CTA_2,
                                                    acc_tmem[1],
                                                    dak,
                                                    db1.advance_start_address(koff),
                                                    idesc,
                                                    True,
                                                    collector_op=prims.Tcgen05MMACollectorOp.LASTUSE,
                                                )
                                    else:
                                        crd = (None, None, None, h.index)
                                        for j in cutlass.range_constexpr(2):
                                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                            cute.gemm(
                                                tiled_mma,
                                                accs[j],
                                                tCrA[crd],
                                                tCrBs[j][crd],
                                                accs[j],
                                            )
                                    h.release()
                                held2 = []
                                for kk in cutlass.range_constexpr(P):
                                    h = ab_consumer.wait_and_advance()
                                    crd = (None, None, None, h.index)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma, accs[0], tCrA[crd], tCrBs[0][crd], accs[0])
                                    held2.append(h)
                                acc_pipes[0].producer_commit(acc_s0)
                                for kk in cutlass.range_constexpr(P):
                                    crd = (None, None, None, held2[kk].index)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma, accs[1], tCrA[crd], tCrBs[1][crd], accs[1])
                                    held2[kk].release()
                                acc_pipes[1].producer_commit(acc_s1)
                            else:
                                acc_pipes[0].producer_acquire(acc_s0)
                                acc_pipes[1].producer_acquire(acc_s1)
                                for _k_tile in cutlass.range(k_tile_cnt, unroll=1):
                                    h = ab_consumer.wait_and_advance()
                                    h.release()
                                acc_pipes[0].producer_commit(acc_s0)
                                acc_pipes[1].producer_commit(acc_s1)
                        acc_s0.advance()
                        acc_s1.advance()
                        x_cta, _, tile_idx, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, x_in_cl, y_in_cl
                        )
                    acc_pipes[0].producer_tail(acc_s0)
                    acc_pipes[1].producer_tail(acc_s1)

            # Epilogue warps: TMEM -> RMEM -> FP16 bias add -> packed FP32x2 SwiGLU -> SMEM -> TMA store
            if warp_idx < self.mma_warp_id or (
                warp_idx > self.tma_warp_id and warp_idx < self.sched_warp_id
            ):
                epi_group = cutlass.Int32(0)
                if warp_idx > self.tma_warp_id:
                    epi_group = (warp_idx - 2) // 4
                epi_tidx = (warp_idx % 4) * 32 + cute.arch.lane_idx()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

                tAcc = _regroup_mma_modes(tCtAcc_base)
                tAcc_epi = cute.flat_divide(tAcc, epi_tile)

                copy_atom_t2r = get_tmem_load_op(
                    self.cta_tile_shape_mnk,
                    self.c_layout,
                    self.c_dtype,
                    self.acc_dtype,
                    epi_tile,
                    use_2cta_instrs,
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
                tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)

                gC_mnl = cute.local_tile(mC_mnl, self.out_cta_tile, (None, None, None))
                gC_epi = cute.flat_divide(gC_mnl, epi_tile)
                tTR_gC = thr_copy_t2r.partition_D(gC_epi)
                tTR_rG = cute.make_rmem_tensor(
                    tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
                )
                tTR_rU = cute.make_rmem_tensor(
                    tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
                )
                tTR_rC = cute.make_rmem_tensor(tTR_rG.shape, self.c_dtype)
                assert cute.size(tTR_rG) == self.epi_n

                if cutlass.const_expr(self.has_bias):
                    bias_sub = cute.make_rmem_tensor(self.epi_n, self.c_dtype)
                    bias_tiles = cute.make_tensor(
                        mBias.iterator,
                        cute.make_layout(
                            (2, I_DIM // self.epi_n, self.epi_n),
                            stride=(I_DIM, self.epi_n, 1),
                        ),
                    )

                copy_atom_r2s = get_smem_store_op(
                    self.c_layout, self.c_dtype, self.acc_dtype, tiled_copy_t2r
                )
                tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
                thr_copy_r2s = tiled_copy_r2s.get_slice(epi_tidx)
                tRS_sC = thr_copy_r2s.partition_D(sC)
                tRS_rC = tiled_copy_r2s.retile(tTR_rC)

                bSG_sC, bSG_gC_partitioned = cpasync.tma_partition(
                    tma_atom_c,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC, 0, 2),
                    cute.group_modes(gC_epi, 0, 2),
                )

                epilog_bar_id = cutlass.Int32(self.epilog_sync_bar_id[0])
                if epi_group > 0:
                    epilog_bar_id = epi_group + 2
                epilog_sync_barrier = pipeline.NamedBarrier(
                    barrier_id=epilog_bar_id, num_threads=128
                )
                is_store_warp = warp_idx == self.epilogue_warp_id[0]
                if epi_group > 0:
                    is_store_warp = warp_idx == epi_group * 4 + 2
                c_stage_per_group = self.num_c_stage // self.epi_groups
                c_buf_base = epi_group * c_stage_per_group

                acc_cs0 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                acc_cs1 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
                c_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=c_stage_per_group, producer_group=c_producer_group
                )

                num_sub = self.half_n // self.epi_n
                n_local = (num_sub * self.nsub) // self.epi_groups

                # Mode p=0 is rows [0..I-1], mode p=1 is rows [I..2*I-1].
                # Diffusers SwiGLU uses [up; gate] (gate_first=False -> p=0 is up, p=1 is gate).
                gate_half_idx = 0 if self.gate_first else 1
                up_half_idx = 1 if self.gate_first else 0

                tile_idx = bidz
                x_cta = bidx
                y_cta = bidy
                num_tiles_executed = cutlass.Int32(0)
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, n_cl = self._tile_mn(tile_idx, num_m_clusters)
                    cta_m = m_cl * self.slot_m + x_cta
                    n_base = (n_cl * self.slot_n + y_cta) * self.nsub
                    cta_active = cutlass.Boolean(True)
                    if cutlass.const_expr(self.skip_oob_pair):
                        cta_active = cta_m * self.out_cta_tile[0] < S

                    if cta_active:
                        num_prev_subtiles = num_tiles_executed * n_local
                        for local in cutlass.range_constexpr(n_local):
                            j = (local * self.epi_groups) // num_sub
                            sub = (local * self.epi_groups) % num_sub + epi_group
                            first_of_j = (local * self.epi_groups) % num_sub == 0
                            last_of_j = ((local + 1) * self.epi_groups) % num_sub == 0
                            pj = 0 if self.nsub == 1 else j
                            if cutlass.const_expr(first_of_j):
                                if cutlass.const_expr(pj == 0):
                                    acc_pipes[0].consumer_wait(acc_cs0)
                                else:
                                    acc_pipes[1].consumer_wait(acc_cs1)
                            acc_buf = j
                            if cutlass.const_expr(self.nsub == 1):
                                acc_buf = acc_cs0.index
                            bSG_gC = bSG_gC_partitioned[(None, None, None, cta_m, n_base + j, 0)]
                            bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
                            tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_buf)]
                            tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                            if cutlass.const_expr(self.gate_first):
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rG)
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, sub + num_sub)],
                                    tTR_rU,
                                )
                            else:
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rU)
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, sub + num_sub)],
                                    tTR_rG,
                                )

                            if cutlass.const_expr(last_of_j):
                                cute.arch.fence_view_async_tmem_load()
                                if cutlass.const_expr(pj == 0):
                                    with cute.arch.elect_one():
                                        acc_pipes[0].consumer_release(acc_cs0)
                                    acc_cs0.advance()
                                else:
                                    with cute.arch.elect_one():
                                        acc_pipes[1].consumer_release(acc_cs1)
                                    acc_cs1.advance()

                            if cutlass.const_expr(self.has_bias):
                                col_grp = (n_base + j) * num_sub + sub
                                cute.autovec_copy(bias_tiles[up_half_idx, col_grp, None], bias_sub)
                                bu_view = cute.make_tensor(bias_sub.iterator, tTR_rU.layout)
                                tTR_rU.store(tTR_rU.load() + bu_view.load().to(self.acc_dtype))
                                cute.autovec_copy(
                                    bias_tiles[gate_half_idx, col_grp, None], bias_sub
                                )
                                bg_view = cute.make_tensor(bias_sub.iterator, tTR_rG.layout)
                                tTR_rG.store(tTR_rG.load() + bg_view.load().to(self.acc_dtype))

                            if cutlass.const_expr(self.act_mode == "tanh"):
                                for i in cutlass.range_constexpr(cute.size(tTR_rG) // 2):
                                    tTR_rG[2 * i], tTR_rG[2 * i + 1] = _swiglu_tanh_pair_f32(
                                        tTR_rG[2 * i],
                                        tTR_rG[2 * i + 1],
                                        tTR_rU[2 * i],
                                        tTR_rU[2 * i + 1],
                                    )
                            else:
                                for i in cutlass.range_constexpr(cute.size(tTR_rG) // 2):
                                    tTR_rG[2 * i], tTR_rG[2 * i + 1] = _swiglu_ex2_pair_f32(
                                        tTR_rG[2 * i],
                                        tTR_rG[2 * i + 1],
                                        tTR_rU[2 * i],
                                        tTR_rU[2 * i + 1],
                                    )
                            tTR_rC.store(tTR_rG.load().to(self.c_dtype))

                            c_buffer = c_buf_base + (num_prev_subtiles + local) % c_stage_per_group
                            cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                            cute.arch.fence_proxy("async.shared", space="cta")
                            epilog_sync_barrier.arrive_and_wait()

                            if is_store_warp:
                                if cutlass.const_expr(self.c_hint is None):
                                    cute.copy(
                                        tma_atom_c,
                                        bSG_sC[(None, c_buffer)],
                                        bSG_gC[(None, sub)],
                                    )
                                else:
                                    cute.copy(
                                        tma_atom_c,
                                        bSG_sC[(None, c_buffer)],
                                        bSG_gC[(None, sub)],
                                        cache_policy=cutlass.Int64(L2_HINTS[self.c_hint]),
                                    )
                                c_pipeline.producer_commit()
                                c_pipeline.producer_acquire()
                            epilog_sync_barrier.arrive_and_wait()

                        num_tiles_executed += 1
                    else:
                        for pj in cutlass.range_constexpr(1 if self.nsub == 1 else self.nsub):
                            if cutlass.const_expr(pj == 0):
                                acc_pipes[0].consumer_wait(acc_cs0)
                                with cute.arch.elect_one():
                                    acc_pipes[0].consumer_release(acc_cs0)
                                acc_cs0.advance()
                            else:
                                acc_pipes[1].consumer_wait(acc_cs1)
                                with cute.arch.elect_one():
                                    acc_pipes[1].consumer_release(acc_cs1)
                                acc_cs1.advance()

                    x_cta, y_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, x_in_cl, y_in_cl
                    )

                c_pipeline.producer_tail()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)


def _get_compiled(device: torch.device, *, has_bias: bool = True):
    """Compile and cache the dynamic-M TVM-FFI kernel binary for ``(device, has_bias, act_mode)``."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    act_mode = _resolve_act_mode()
    key = (dev_idx, bool(has_bias), act_mode)
    fn = _COMPILED_KERNELS.get(key)
    if fn is not None:
        return fn

    if not _CUTE_DSL_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available.")

    with torch.cuda.device(device):
        kernel_obj = VaeGateUpSwiGLU(
            cluster_shape_mn=_DEFAULT_CLUSTER_SHAPE_MN,
            preferred_cluster_mn=_DEFAULT_PREFERRED_CLUSTER_MN,
            nsub=_DEFAULT_NSUB,
            epi_groups=_DEFAULT_EPI_GROUPS,
            hold=_DEFAULT_HOLD,
            a_collector=_DEFAULT_A_COLLECTOR,
            group_n=_DEFAULT_GROUP_N,
            a_hint="first",
            b_hint="last",
            c_hint="first",
            skip_oob_pair=True,
            has_bias=bool(has_bias),
            act_mode=act_mode,
            gate_first=False,
        )
        m_sym = cute.sym_int()
        fake_x = make_fake_tensor(
            F16, (m_sym, VAE_SWIGLU_K_DIM), stride=(VAE_SWIGLU_K_DIM, 1), assumed_align=32
        )
        fake_w = make_fake_tensor(
            F16,
            (VAE_SWIGLU_N_DIM, VAE_SWIGLU_K_DIM),
            stride=(VAE_SWIGLU_K_DIM, 1),
            assumed_align=32,
        )
        fake_b = make_fake_tensor(F16, (VAE_SWIGLU_N_DIM,), stride=(1,), assumed_align=32)
        fake_out = make_fake_tensor(
            F16, (m_sym, VAE_SWIGLU_I_DIM), stride=(VAE_SWIGLU_I_DIM, 1), assumed_align=32
        )
        fn = cute.compile(
            kernel_obj,
            fake_x,
            fake_w,
            fake_b,
            fake_out,
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _COMPILED_KERNELS[key] = fn
    return fn


def _get_dummy_bias(device: torch.device) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _DUMMY_BIAS_BY_DEV.get(dev_idx)
    if buf is None:
        buf = torch.zeros((VAE_SWIGLU_N_DIM,), dtype=torch.float16, device=device)
        _DUMMY_BIAS_BY_DEV[dev_idx] = buf
    return buf


def warmup_vae_swiglu_cute(
    device: Optional[torch.device] = None,
    *,
    has_bias: bool = True,
) -> None:
    """Pre-compile the dynamic-M TVM-FFI binary outside CUDA-graph capture."""
    if not vae_swiglu_cute_available():
        return
    dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    _get_compiled(dev, has_bias=has_bias)
    if not has_bias:
        _get_dummy_bias(dev)


def _unfused_fp16_fallback(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    y = F.linear(x, weight, bias)
    up, gate = y.chunk(2, dim=-1)
    return (up.float() * F.silu(gate.float())).to(torch.float16)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_swiglu_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_swiglu_cute_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Opaque SM100+ CuTe-DSL fused FP16+bias Video VAE SwiGLU (``up * silu(gate)``)."""
    global _vae_swiglu_cute_failed
    if x.ndim < 2 or x.shape[-1] != VAE_SWIGLU_K_DIM:
        raise ValueError(f"Expected x with trailing dim {VAE_SWIGLU_K_DIM}, got {tuple(x.shape)}.")
    if weight.ndim != 2 or tuple(weight.shape) != (VAE_SWIGLU_N_DIM, VAE_SWIGLU_K_DIM):
        raise ValueError(
            f"Expected weight shape {(VAE_SWIGLU_N_DIM, VAE_SWIGLU_K_DIM)}, got {tuple(weight.shape)}."
        )
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != VAE_SWIGLU_N_DIM):
        raise ValueError(f"Expected bias shape {(VAE_SWIGLU_N_DIM,)}, got {tuple(bias.shape)}.")

    orig_shape = x.shape[:-1]
    m = x.numel() // VAE_SWIGLU_K_DIM
    if m == 0:
        return torch.empty((*orig_shape, VAE_SWIGLU_I_DIM), dtype=torch.float16, device=x.device)

    if (
        not _vae_swiglu_cute_failed
        and _CUTE_DSL_AVAILABLE
        and x.is_cuda
        and weight.is_cuda
        and weight.device == x.device
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and (
            bias is None
            or (bias.is_cuda and bias.device == x.device and bias.dtype == torch.float16)
        )
        and torch.cuda.get_device_capability(x.device)[0] >= 10
    ):
        try:
            x_c = _ensure_aligned_32(x.reshape(m, VAE_SWIGLU_K_DIM))
            w_c = _ensure_aligned_32(weight)
            out_2d = torch.empty((m, VAE_SWIGLU_I_DIM), dtype=torch.float16, device=x_c.device)
            has_bias = bias is not None
            b_c = _ensure_aligned_32(bias) if has_bias else _get_dummy_bias(x_c.device)
            with torch.cuda.device(x_c.device):
                fn = _get_compiled(x_c.device, has_bias=has_bias)
                fn(x_c, w_c, b_c, out_2d)
            return out_2d.view(*orig_shape, VAE_SWIGLU_I_DIM)
        except Exception as exc:
            _vae_swiglu_cute_failed = True
            logger.warning(
                f"CuTe-DSL Video VAE SwiGLU failed; falling back to unfused FP16 SwiGLU: {exc}"
            )

    return _unfused_fp16_fallback(x, weight, bias)


@_vae_swiglu_cute_op.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return torch.empty((*x.shape[:-1], weight.shape[0] // 2), dtype=x.dtype, device=x.device)


def vae_swiglu_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute the SM100+ CuTe-DSL fused FP16+bias Video VAE SwiGLU custom op."""
    return _vae_swiglu_cute_op(x, weight, bias)


__all__ = [
    "VAE_SWIGLU_I_DIM",
    "VAE_SWIGLU_K_DIM",
    "VAE_SWIGLU_N_DIM",
    "vae_swiglu_cute",
    "vae_swiglu_cute_available",
    "vae_swiglu_cute_shape_ok",
    "warmup_vae_swiglu_cute",
]
