# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM100 Blackwell CuTe-DSL Fused Projection + Gated-Residual + RMSNorm + AdaLN (R3).

Opt-in experimental SM100 Blackwell CuTe-DSL kernels for MiniMax-H3 ``to_out``
(``K = 7168, N = 5376``) and ``ffn_down`` (``K = 14336, N = 5376``) fused with the
immediately following ``gate_res_norm_mod`` / ``gate_res_norm_mod_ext``.

Key R3 architectural improvements over earlier R1 zero-sC direct-epilogue prototypes:
1. **Coalesced 128-Byte XOR-Swizzled Shared-Memory Epilogue (``sEpi``, 16 KB):**
   - Solves the uncoalesced row-strided memory bottleneck of direct ``tcgen05.Ld32x32bOp``
     epilogues (where 32 lanes wrote 32 distinct rows strided by 10,752 B).
   - Each epilogue warp writes its private ``(32 rows x 64 BF16 cols)`` tile into ``sEpi``
     with 3-bit XOR chunk swizzle ``c_swiz = c ^ (r_in_warp & 7)`` (0-way bank conflicts),
     executes a warp-local ``bar.warp.sync`` (zero CTA barriers), and remaps its 32 lanes
     to ``(4 rows x 8 chunks x 16 B)`` -> **8 consecutive lanes read/write one full
     128-byte cache line** (100% coalesced HBM/L2 transactions, 0-way SMEM bank conflicts).
   - Partial sum-of-squares per row reduces across each 8-lane row group via 3 butterfly
     ``shfl.sync.bfly.b32`` instructions (zero SMEM, zero barriers) into ``partial_ss[M, NT]``.
2. **``nsub = 2`` + ``a_collector = True`` (``two_stage_128x2``):**
   - Applies the ``ffn_swiglu_cute`` 2-subtile ``tcgen05`` A-operand tensor-core collector
     pattern (``FILL`` on ``acc0``, ``LASTUSE`` on ``acc1``) to ``N = 5376 = 21 * (2 * 128)``
     (exact divisor, 0% N-waste, 256 TMEM cols, 6 AB stages + 16 KB ``sEpi`` = 210 KB <= 227 KB).
   - Accumulates both 128-col subtiles into one 256-col ``partial_ss`` entry so
     ``num_n_tiles = 21 <= 32`` (single-warp Stage-2 reduction with zero loops).
3. **Persistent Register-Pinned Stage 2 (``AdalnModFromSqPersist``) + ``AdalnModFromSqW4``:**
   - Zero-SMEM, zero-barrier 3-warp (96-thread/CTA) persistent Stage-2 RMSNorm + AdaLN that
     pins ``w`` once per CTA in registers (85.7% 256-bit ``v8`` loads/stores) and consumes
     L2-warm ``x1`` + ``partial_ss``.
4. **Opt-In Only & Strict ``torch.compile(fullgraph=True)`` Safety:**
   - Disabled by default (``TRTLLM_H3_PROJ_ADALN_MODE=off``).
   - Registered as opaque ``torch.library.custom_op`` entries with ``@register_fake``.
"""

# Intentionally omit ``from __future__ import annotations`` so CuTe-DSL resolves
# ``cute.Tensor``, ``cutlass.Constexpr``, ``Int32``, and ``cuda.CUstream`` annotations.

from dataclasses import dataclass
from typing import Optional

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

D_MODEL = 5376
ROW_BYTES = D_MODEL * 2  # 10,752 B
KT = 64
SM100_SMEM_CAPACITY_BYTES = 232448  # 227 KB per SM on GB200 SM100
SM100_TMEM_MAX_COLS = 512

# 128-byte coalesced sEpi tile: 4 epilogue warps * 32 rows/warp * 64 BF16 cols * 2 B = 16,384 B
SEPI_ROWS = 128
SEPI_COLS = 64
SEPI_CHUNKS_PER_ROW = SEPI_COLS // 8  # 8 x 16-byte (v4.u32) chunks = 128 B/row
SEPI_ROW_BYTES = SEPI_CHUNKS_PER_ROW * 16  # 128 B
SEPI_BYTES = SEPI_ROWS * SEPI_ROW_BYTES  # 16,384 B
SEPI_U32_WORDS = SEPI_BYTES // 4  # 4,096 u32 words

# Stage-2 persistent 96-thread geometry: 3x v8 (9,216 B) + 1x v4 (1,536 B) = 10,752 B
P96_THREADS = 96
P96_V8_STRIDE_B = P96_THREADS * 32  # 3,072 B
P96_TAIL_OFF_B = 3 * P96_V8_STRIDE_B  # 9,216 B
P96_DEFAULT_CTAS = 152 * 8  # 1,216 CTAs on 152-SM GB200

L2_HINTS = {
    "normal": 0x1000000000000000,
    "first": 0x12F0000000000000,
    "last": 0x14F0000000000000,
}

_CUTE_DSL_AVAILABLE = False
_HAS_TCGEN05_PRIMS = False
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import cutlass.utils as utils
        import cutlass.utils.blackwell_helpers as sm100_utils
        import tvm_ffi  # noqa: F401
        from cutlass import Float32, Int32, Int64, Uint32
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import cpasync, tcgen05
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

        _CUTE_DSL_AVAILABLE = True
        try:
            from cutlass.experimental import primitives as prims

            _HAS_TCGEN05_PRIMS = True
        except ImportError:
            prims = None
            _HAS_TCGEN05_PRIMS = False
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


def sepi_swizzle_chunk(row_in_warp: int, chunk: int) -> int:
    """3-bit XOR swizzle mapping 16-byte chunk index ``0..7`` for 0-way SMEM bank conflicts.

    - TMEM->sEpi write (fixed ``chunk``, ``row_in_warp = 0..31``): each quarter-warp of 8 lanes
      sweeps ``row_in_warp & 7`` bijectively across all 8 chunks (32 banks, 0 conflicts).
    - sEpi->global read (fixed ``row_in_warp``, ``chunk = 0..7``): each 8-lane row group sweeps
      ``chunk`` bijectively across all 8 chunks (32 banks, 0 conflicts) while issuing a single
      128-byte coalesced cache-line transaction to global memory.
    """
    return (int(chunk) & 7) ^ (int(row_in_warp) & 7)


def sepi_byte_offset(warp_id: int, row_in_warp: int, chunk: int) -> int:
    """Byte offset inside the 16 KB ``sEpi`` buffer for ``(warp_id, row_in_warp, chunk)``."""
    r = int(warp_id) * 32 + int(row_in_warp)
    c_swiz = sepi_swizzle_chunk(row_in_warp, chunk)
    return r * SEPI_ROW_BYTES + c_swiz * 16


@dataclass(frozen=True)
class ProjAdalnConfig:
    """Compile-time configuration for R3 ``FusedProjGateResSumSq``."""

    tile_n: int = 224  # 128 (with nsub=2), 192, 224, or 256
    nsub: int = 1  # 1 (tile_n in 192/224/256) or 2 (tile_n=128 -> 256 cols/tile)
    a_collector: bool = False  # True with nsub=2 for tcgen05 A-operand collector reuse
    hold: int = 0  # nsub=2 stagger k-blocks (0 -> num_ab_stage)
    cluster_m: int = 4  # 2 or 4
    cluster_n: int = 1  # 1 or 2
    num_ab_stage: int = 6  # staged SMEM buffers (verified <= 227 KB with 16 KB sEpi)
    raster_mode: str = "m_band"  # "m_band" or "n_band"
    group_size: int = 8
    a_hint: str = "last"
    b_hint: str = "first"
    x1_hint: str = "normal"  # L2-warm for Stage 2
    m_hint: str = "normal"  # L2-warm for next GEMM
    round_a_bf16: bool = True  # exact stock BF16 rounding of GEMM output before gate*a + x
    skip_oob_pair: bool = True  # deadlock-safe OOB CTA-pair skip on tail (4,1) cluster
    single_kernel: bool = False  # True = inline last-N-tile counter-triggered Stage 2
    stage2_variant: str = "persist_w"  # "persist_w" (96-thread pinned w) or "w4" (128-thread)

    @property
    def output_tile_n(self) -> int:
        return self.tile_n * self.nsub

    @property
    def num_n_tiles(self) -> int:
        return D_MODEL // self.output_tile_n


def compute_tmem_cols(cfg: ProjAdalnConfig) -> int:
    """Exact power-of-2 TMEM column allocation required by ``cfg``."""
    num_acc_stage = 1 if cfg.nsub == 2 else 2
    raw_cols = num_acc_stage * cfg.nsub * cfg.tile_n
    return 1 << (raw_cols - 1).bit_length()


def compute_smem_footprint_bytes(cfg: ProjAdalnConfig) -> dict[str, int]:
    """Exact shared-memory byte budget breakdown for ``cfg`` (must fit in 232,448 B on SM100)."""
    # 2-CTA tcgen05 MMA: each CTA holds 128 A rows (128*64*2 = 16 KB) and (tile_n/2) B rows.
    s_a_stage = 128 * KT * 2
    s_b_stage = (cfg.tile_n // 2) * KT * 2 * cfg.nsub
    s_a_total = s_a_stage * cfg.num_ab_stage
    s_b_total = s_b_stage * cfg.num_ab_stage
    s_epi = SEPI_BYTES
    # SharedStorage mbarriers, CLC response, TMEM handle, flag_buf + 128B alignment padding.
    meta = 1024
    total = s_a_total + s_b_total + s_epi + meta
    return {
        "sA": s_a_total,
        "sB": s_b_total,
        "sEpi": s_epi,
        "meta": meta,
        "total": total,
        "capacity": SM100_SMEM_CAPACITY_BYTES,
        "fits": int(total <= SM100_SMEM_CAPACITY_BYTES),
    }


def validate_proj_adaln_config(cfg: ProjAdalnConfig) -> None:
    """Validate geometry, SMEM, TMEM, and cluster divisibility invariants for ``cfg``."""
    if cfg.nsub not in (1, 2):
        raise ValueError(f"nsub must be 1 or 2, got {cfg.nsub}")
    if cfg.nsub == 2 and cfg.tile_n != 128:
        raise ValueError(f"nsub=2 requires tile_n=128 (output 256), got tile_n={cfg.tile_n}")
    if cfg.nsub == 1 and cfg.tile_n not in (192, 224, 256):
        raise ValueError(f"nsub=1 requires tile_n in (192, 224, 256), got {cfg.tile_n}")
    if D_MODEL % cfg.output_tile_n != 0:
        raise ValueError(f"D={D_MODEL} not divisible by output_tile_n={cfg.output_tile_n}")
    if cfg.num_n_tiles > 32:
        raise ValueError(f"num_n_tiles={cfg.num_n_tiles} exceeds 32-lane Stage-2 warp reduction")
    if cfg.cluster_m not in (2, 4) or cfg.cluster_n not in (1, 2):
        raise ValueError(f"Unsupported cluster=({cfg.cluster_m}, {cfg.cluster_n})")
    if cfg.num_n_tiles % cfg.cluster_n != 0:
        raise ValueError(
            f"num_n_tiles={cfg.num_n_tiles} not divisible by cluster_n={cfg.cluster_n}"
        )
    if cfg.nsub == 2 and cfg.cluster_n != 1:
        raise ValueError("nsub=2 requires cluster_n=1")
    if cfg.a_collector and cfg.nsub != 2:
        raise ValueError("a_collector=True requires nsub=2")
    tmem_cols = compute_tmem_cols(cfg)
    if tmem_cols > SM100_TMEM_MAX_COLS:
        raise ValueError(f"TMEM cols {tmem_cols} > SM100 max {SM100_TMEM_MAX_COLS}")
    smem = compute_smem_footprint_bytes(cfg)
    if smem["total"] > SM100_SMEM_CAPACITY_BYTES:
        raise ValueError(
            f"SMEM footprint {smem['total']} B > SM100 capacity {SM100_SMEM_CAPACITY_BYTES} B"
        )


PROJ_ADALN_PRESETS: dict[str, ProjAdalnConfig] = {
    "two_stage_256": ProjAdalnConfig(
        tile_n=256,
        nsub=1,
        a_collector=False,
        cluster_m=4,
        cluster_n=1,
        num_ab_stage=6,
        single_kernel=False,
        stage2_variant="persist_w",
    ),
    "two_stage_224": ProjAdalnConfig(
        tile_n=224,
        nsub=1,
        a_collector=False,
        cluster_m=4,
        cluster_n=1,
        num_ab_stage=6,
        single_kernel=False,
        stage2_variant="persist_w",
    ),
    "two_stage_192": ProjAdalnConfig(
        tile_n=192,
        nsub=1,
        a_collector=False,
        cluster_m=4,
        cluster_n=1,
        num_ab_stage=7,
        single_kernel=False,
        stage2_variant="persist_w",
    ),
    "two_stage_128x2": ProjAdalnConfig(
        tile_n=128,
        nsub=2,
        a_collector=True,
        hold=4,
        cluster_m=4,
        cluster_n=1,
        num_ab_stage=6,
        single_kernel=False,
        stage2_variant="persist_w",
    ),
    "single_kernel_256": ProjAdalnConfig(
        tile_n=256,
        nsub=1,
        a_collector=False,
        cluster_m=4,
        cluster_n=1,
        num_ab_stage=6,
        single_kernel=True,
    ),
    "single_kernel_224": ProjAdalnConfig(
        tile_n=224,
        nsub=1,
        a_collector=False,
        cluster_m=4,
        cluster_n=1,
        num_ab_stage=6,
        single_kernel=True,
    ),
    "single_kernel_192": ProjAdalnConfig(
        tile_n=192,
        nsub=1,
        a_collector=False,
        cluster_m=4,
        cluster_n=1,
        num_ab_stage=7,
        single_kernel=True,
    ),
}


def proj_adaln_cute_available(device: Optional[torch.device] = None) -> bool:
    """Return True when SM100+ CuTe-DSL fused Projection+AdaLN kernels can run on ``device``."""
    if not _CUTE_DSL_AVAILABLE or not torch.cuda.is_available():
        return False
    dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    return dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 10


def _ensure_aligned_32(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & 31) != 0:
        tensor = tensor.clone()
    return tensor


def _ensure_gate_aligned_32(tensor: torch.Tensor) -> torch.Tensor:
    if (
        tensor.ndim == 2
        and tensor.stride(1) == 1
        and (tensor.data_ptr() & 31) == 0
        and ((tensor.stride(0) * tensor.element_size()) & 31) == 0
    ):
        return tensor
    return _ensure_aligned_32(tensor)


def _ensure_idx_i32(idx: torch.Tensor) -> torch.Tensor:
    idx1 = idx if idx.dtype == torch.int32 else idx.to(torch.int32)
    return idx1 if idx1.is_contiguous() else idx1.contiguous()


if _CUTE_DSL_AVAILABLE:
    BF16 = cutlass.BFloat16
    F32 = Float32

    def _asm(ret, args, s, cons, side=False, loc=None, ip=None):
        return llvm.inline_asm(
            ret,
            args,
            s,
            cons,
            has_side_effects=side,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _ext(res, ty, n, cls, loc=None, ip=None):
        return [cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n)]

    @dsl_user_op
    def syncwarp(*, loc=None, ip=None):
        _asm(None, [], "bar.warp.sync 0xffffffff;", "", side=True, loc=loc, ip=ip)

    @dsl_user_op
    def shfl_bfly_f32(val: Float32, offset: Int32, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [Float32(val).ir_value(loc=loc, ip=ip), Int32(offset).ir_value(loc=loc, ip=ip)],
                "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=f,f,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_shared_v4(addr: Int32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def st_shared_v4(addr: Int32, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
            "r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_v8_nc_ef(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32 "
            "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_v8_nc_stream(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_v8_nc_keep(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::evict_last.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_v8_coh(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.L1::no_allocate.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_v4_nc_ef(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], pol;\n}",
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_v4_nc_stream(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_v4_nc_keep(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::evict_last.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_v4_coh(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def st_v8_ef(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.L1::no_allocate.L2::evict_first.v8.u32 "
            "[$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
            "l,r,r,r,r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_v8_normal(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.L1::no_allocate.v8.u32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
            "l,r,r,r,r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_v4_ef(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "st.global.L1::no_allocate.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, pol;\n}",
            "l,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_v4_normal(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.L1::no_allocate.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_f32_cg(addr: Int64, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.cg.f32 $0, [$1];",
                "=f,l",
                side=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_f32_cg(addr: Int64, v: Float32, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
            "st.global.cg.f32 [$0], $1;",
            "l,f",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s32_cg(addr: Int64, v: Int32, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
            "st.global.cg.s32 [$0], $1;",
            "l,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def fence_acq_rel_gpu(*, loc=None, ip=None):
        _asm(None, [], "fence.acq_rel.gpu;", "", side=True, loc=loc, ip=ip)

    @dsl_user_op
    def atom_add_acq_rel_gpu_s32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
                "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
                "=r,l,r",
                side=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def fma_bf16x2(a: Uint32, b: Uint32, c: Uint32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [
                    Uint32(a).ir_value(loc=loc, ip=ip),
                    Uint32(b).ir_value(loc=loc, ip=ip),
                    Uint32(c).ir_value(loc=loc, ip=ip),
                ],
                "fma.rn.bf16x2 $0, $1, $2, $3;",
                "=r,r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def mul2(a, b, *, loc=None, ip=None):
        args = [Float32(v).ir_value(loc=loc, ip=ip) for v in (a[0], a[1], b[0], b[1])]
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            args,
            "{\n.reg .b64 ra, rb, rd;\nmov.b64 ra, {$2, $3};\nmov.b64 rb, {$4, $5};\n"
            "mul.rn.f32x2 rd, ra, rb;\nmov.b64 {$0, $1}, rd;\n}",
            "=f,=f,f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def sumsq_bf16x2(v: Uint32, acc0: Float32, acc1: Float32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                Uint32(v).ir_value(loc=loc, ip=ip),
                Float32(acc0).ir_value(loc=loc, ip=ip),
                Float32(acc1).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b16 l, h;\nmov.b32 {l, h}, $2;\n"
            "fma.rn.f32.bf16 $0, l, l, $3;\nfma.rn.f32.bf16 $1, h, h, $4;\n}",
            "=f,=f,r,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def fhmul2(a: Uint32, b: Uint32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b16 al, ah, bl, bh;\nmov.b32 {al, ah}, $2;\nmov.b32 {bl, bh}, $3;\n"
            "fma.rn.f32.bf16 $0, al, bl, 0f80000000;\nfma.rn.f32.bf16 $1, ah, bh, 0f80000000;\n}",
            "=f,=f,r,r",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def fhadd2(a: Uint32, c0, c1, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Float32(c0).ir_value(loc=loc, ip=ip),
                Float32(c1).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b16 al, ah;\nmov.b32 {al, ah}, $2;\n"
            "add.rn.f32.bf16 $0, al, $3;\nadd.rn.f32.bf16 $1, ah, $4;\n}",
            "=f,=f,r,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    def _regroup_mma_modes(tensor):
        """((ATOM_M, ATOM_N), MMA_M, MMA_N, ...) -> ((ATOM_M, MMA_M), (ATOM_N, MMA_N), ...)."""
        layout = tensor.layout
        shape = layout.shape
        stride = layout.stride
        new_shape = ((shape[0][0], shape[1]), (shape[0][1], shape[2]), *shape[3:])
        new_stride = ((stride[0][0], stride[1]), (stride[0][1], stride[2]), *stride[3:])
        return cute.make_tensor(tensor.iterator, cute.make_layout(new_shape, stride=new_stride))

    @cute.jit
    def _mod_words(x1v, wv, sv, hv, rs2, count: cutlass.Constexpr):
        out = []
        for q in cutlass.range_constexpr(count):
            t = mul2(fhmul2(x1v[q], wv[q]), rs2)
            nb = pack_bf16x2(t[0], t[1])
            u = fhmul2(nb, sv[q])
            v = fhadd2(nb, u[0], u[1])
            mm = fhadd2(hv[q], v[0], v[1])
            out.append(pack_bf16x2(mm[0], mm[1]))
        return tuple(out)

    # ==================================================================
    # Stage 1: Persistent 2-CTA tcgen05 GEMM + Coalesced 128B sEpi Fusion
    # ==================================================================

    class FusedProjGateResSumSq:
        """SM100 2-CTA tcgen05 GEMM with 128-byte coalesced XOR-swizzled ``sEpi`` epilogue.

        Supports:
        - ``nsub = 1`` with ``tile_n in (192, 224, 256)`` (double-buffered TMEM, 6-7 AB stages).
        - ``nsub = 2`` with ``tile_n = 128`` and optional ``a_collector = True`` (``FILL``/``LASTUSE``
          tcgen05 A-operand collector reuse, 256 TMEM cols, 6 AB stages).
        - Optional ``single_kernel = True`` inline counter-triggered Stage-2 RMSNorm + AdaLN.
        """

        def __init__(self, k_dim: int, cfg: ProjAdalnConfig):
            validate_proj_adaln_config(cfg)
            assert k_dim % KT == 0, f"k_dim={k_dim} must be divisible by KT={KT}"
            self.k_dim = k_dim
            self.cfg = cfg
            self.tile_m = 256
            self.tile_n = cfg.tile_n
            self.nsub = cfg.nsub
            self.output_tile_n = cfg.output_tile_n
            self.num_n_tiles = cfg.num_n_tiles
            self.num_n_clusters = self.num_n_tiles // cfg.cluster_n
            self.pages_per_subtile = cfg.tile_n // 32  # 4, 6, 7, or 8
            self.full_64_blocks = self.pages_per_subtile // 2  # 2, 3, 3, or 4
            self.has_tail_32 = (self.pages_per_subtile % 2) == 1  # True only for tile_n=224
            self.cluster_m = cfg.cluster_m
            self.cluster_n = cfg.cluster_n
            self.cluster_shape_mn = (cfg.cluster_m, cfg.cluster_n)
            self.cluster_size = cfg.cluster_m * cfg.cluster_n
            self.pairs_per_cluster_m = cfg.cluster_m // 2
            self.cluster_tile_m = 128 * cfg.cluster_m
            self.mma_tiler = (self.tile_m, self.tile_n, KT)
            self.epi_tile = (128, 32)
            self.acc_dtype = F32
            self.num_ab_stage = cfg.num_ab_stage
            self.num_acc_stage = 1 if cfg.nsub == 2 else 2
            self.num_tmem_alloc_cols = compute_tmem_cols(cfg)
            self.a_collector = bool(cfg.a_collector and _HAS_TCGEN05_PRIMS)
            self.hold = cfg.hold if cfg.hold > 0 else cfg.num_ab_stage
            self.a_policy = L2_HINTS[cfg.a_hint]
            self.b_policy = L2_HINTS[cfg.b_hint]
            self.raster_mode = cfg.raster_mode
            self.group_size = cfg.group_size
            self.x1_hint = cfg.x1_hint
            self.m_hint = cfg.m_hint
            self.skip_oob_pair = cfg.skip_oob_pair
            self.single_kernel = cfg.single_kernel

            self.epilogue_warp_id = (0, 1, 2, 3)
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sched_warp_id = 6
            self.threads_per_cta = 32 * 7  # 224 threads -> full 255-reg/thread SM100 budget
            self.epilog_sync_bar_id = 1
            self.tmem_alloc_sync_bar_id = 2

        @cute.jit
        def _decode_cluster_tile(self, tile: Int32, num_m_clusters: Int32):
            if cutlass.const_expr(self.raster_mode == "m_band"):
                gsz = Int32(self.group_size * self.num_n_clusters)
                grp = tile // gsz
                rem = tile - grp * gsz
                gm = cutlass.min(
                    Int32(self.group_size), num_m_clusters - grp * Int32(self.group_size)
                )
                n_cl = rem // gm
                m_cl = grp * Int32(self.group_size) + (rem - n_cl * gm)
            else:
                gsz = num_m_clusters * Int32(self.group_size)
                grp = tile // gsz
                rem = tile - grp * gsz
                gn = cutlass.min(
                    Int32(self.group_size),
                    Int32(self.num_n_clusters) - grp * Int32(self.group_size),
                )
                m_cl = rem // gn
                n_cl = grp * Int32(self.group_size) + (rem - m_cl * gn)
            return m_cl, n_cl

        @cute.jit
        def _run_coalesced_64col_block(
            self,
            sepi_warp_base: Int32,
            col_b: Int64,
            cta_m: Int32,
            warp_idx: Int32,
            sub_row: Int32,
            chunk_c: Int32,
            rows: Int32,
            g_rows: Int32,
            x_base: Int64,
            g_base: Int64,
            x1_base: Int64,
            gate_row_bytes: Int64,
            mIdx: cute.Tensor,
            ss_vals,
            half_32_only: cutlass.Constexpr,
        ):
            """Consume 64 (or 32) columns from warp-private swizzled ``sEpi`` in 128B coalesced bursts."""
            chunk_off_b = Int64(chunk_c) * Int64(16)
            out_ss = []
            for it in cutlass.range_constexpr(8):
                r_in_warp = Int32(it * 4) + sub_row
                row = cta_m * Int32(128) + warp_idx * Int32(32) + r_in_warp
                row_ok = row < rows
                if cutlass.const_expr(half_32_only):
                    active = row_ok & (chunk_c < Int32(4))
                else:
                    active = row_ok
                acc_v = ss_vals[it]
                if active:
                    c_swiz = chunk_c ^ (r_in_warp & Int32(7))
                    sepi_addr = (
                        sepi_warp_base + r_in_warp * Int32(SEPI_ROW_BYTES) + c_swiz * Int32(16)
                    )
                    av = ld_shared_v4(sepi_addr)

                    k_g = mIdx[row] % g_rows
                    if k_g < 0:
                        k_g = k_g + g_rows
                    row_off_b = Int64(row) * Int64(ROW_BYTES)
                    col_addr_off = col_b + chunk_off_b
                    xv = ld_v4_nc_ef(x_base + row_off_b + col_addr_off)
                    gv = ld_v4_nc_keep(g_base + Int64(k_g) * gate_row_bytes + col_addr_off)

                    w0 = fma_bf16x2(gv[0], av[0], xv[0])
                    w1 = fma_bf16x2(gv[1], av[1], xv[1])
                    w2 = fma_bf16x2(gv[2], av[2], xv[2])
                    w3 = fma_bf16x2(gv[3], av[3], xv[3])

                    if cutlass.const_expr(self.x1_hint == "first" and not self.single_kernel):
                        st_v4_ef(x1_base + row_off_b + col_addr_off, [w0, w1, w2, w3])
                    else:
                        st_v4_normal(x1_base + row_off_b + col_addr_off, [w0, w1, w2, w3])

                    a0 = acc_v
                    a1 = Float32(0.0)
                    a0, a1 = sumsq_bf16x2(w0, a0, a1)
                    a0, a1 = sumsq_bf16x2(w1, a0, a1)
                    a0, a1 = sumsq_bf16x2(w2, a0, a1)
                    a0, a1 = sumsq_bf16x2(w3, a0, a1)
                    acc_v = a0 + a1
                out_ss.append(acc_v)
            return tuple(out_ss)

        @cute.jit
        def _drain_subtile_to_sepi(
            self,
            tiled_copy_t2r,
            tTR_tAcc,
            rOwn,
            acc_slot: Int32,
            acc_pipe,
            acc_state,
            sepi_warp_base: Int32,
            lane_id: Int32,
            sub_row: Int32,
            chunk_c: Int32,
            cta_m: Int32,
            warp_idx: Int32,
            n_col_start: Int32,
            rows: Int32,
            g_rows: Int32,
            x_base: Int64,
            g_base: Int64,
            x1_base: Int64,
            gate_row_bytes: Int64,
            mIdx: cute.Tensor,
            ss_vals,
        ):
            """Drain one ``tile_n`` TMEM accumulator through swizzled 128B ``sEpi`` into HBM/L2."""
            r_w = lane_id  # Ld32x32bOp maps lane 0..31 to row_in_warp 0..31
            cur_ss = ss_vals
            for blk in cutlass.range_constexpr(self.full_64_blocks):
                pg0 = blk * 2
                pg1 = pg0 + 1
                # First 32 cols -> sEpi chunks 0..3
                cute.copy(
                    tiled_copy_t2r,
                    tTR_tAcc[(None, None, None, 0, pg0, acc_slot)],
                    rOwn,
                )
                cute.arch.fence_view_async_tmem_load()
                for c in cutlass.range_constexpr(4):
                    w0 = pack_bf16x2(rOwn[8 * c + 0], rOwn[8 * c + 1])
                    w1 = pack_bf16x2(rOwn[8 * c + 2], rOwn[8 * c + 3])
                    w2 = pack_bf16x2(rOwn[8 * c + 4], rOwn[8 * c + 5])
                    w3 = pack_bf16x2(rOwn[8 * c + 6], rOwn[8 * c + 7])
                    c_swiz = Int32(c) ^ (r_w & Int32(7))
                    st_shared_v4(
                        sepi_warp_base + r_w * Int32(SEPI_ROW_BYTES) + c_swiz * Int32(16),
                        [w0, w1, w2, w3],
                    )

                # Second 32 cols -> sEpi chunks 4..7
                cute.copy(
                    tiled_copy_t2r,
                    tTR_tAcc[(None, None, None, 0, pg1, acc_slot)],
                    rOwn,
                )
                cute.arch.fence_view_async_tmem_load()
                if cutlass.const_expr(not self.has_tail_32 and pg1 == self.pages_per_subtile - 1):
                    with cute.arch.elect_one():
                        acc_pipe.consumer_release(acc_state)

                for c in cutlass.range_constexpr(4):
                    w0 = pack_bf16x2(rOwn[8 * c + 0], rOwn[8 * c + 1])
                    w1 = pack_bf16x2(rOwn[8 * c + 2], rOwn[8 * c + 3])
                    w2 = pack_bf16x2(rOwn[8 * c + 4], rOwn[8 * c + 5])
                    w3 = pack_bf16x2(rOwn[8 * c + 6], rOwn[8 * c + 7])
                    c_swiz = Int32(4 + c) ^ (r_w & Int32(7))
                    st_shared_v4(
                        sepi_warp_base + r_w * Int32(SEPI_ROW_BYTES) + c_swiz * Int32(16),
                        [w0, w1, w2, w3],
                    )

                syncwarp()
                col_b = Int64(n_col_start + Int32(blk * 64)) * Int64(2)
                cur_ss = self._run_coalesced_64col_block(
                    sepi_warp_base,
                    col_b,
                    cta_m,
                    warp_idx,
                    sub_row,
                    chunk_c,
                    rows,
                    g_rows,
                    x_base,
                    g_base,
                    x1_base,
                    gate_row_bytes,
                    mIdx,
                    cur_ss,
                    False,
                )
                syncwarp()

            if cutlass.const_expr(self.has_tail_32):
                pg_tail = self.pages_per_subtile - 1
                cute.copy(
                    tiled_copy_t2r,
                    tTR_tAcc[(None, None, None, 0, pg_tail, acc_slot)],
                    rOwn,
                )
                cute.arch.fence_view_async_tmem_load()
                with cute.arch.elect_one():
                    acc_pipe.consumer_release(acc_state)

                for c in cutlass.range_constexpr(4):
                    w0 = pack_bf16x2(rOwn[8 * c + 0], rOwn[8 * c + 1])
                    w1 = pack_bf16x2(rOwn[8 * c + 2], rOwn[8 * c + 3])
                    w2 = pack_bf16x2(rOwn[8 * c + 4], rOwn[8 * c + 5])
                    w3 = pack_bf16x2(rOwn[8 * c + 6], rOwn[8 * c + 7])
                    c_swiz = Int32(c) ^ (r_w & Int32(7))
                    st_shared_v4(
                        sepi_warp_base + r_w * Int32(SEPI_ROW_BYTES) + c_swiz * Int32(16),
                        [w0, w1, w2, w3],
                    )

                syncwarp()
                col_b = Int64(n_col_start + Int32(self.full_64_blocks * 64)) * Int64(2)
                cur_ss = self._run_coalesced_64col_block(
                    sepi_warp_base,
                    col_b,
                    cta_m,
                    warp_idx,
                    sub_row,
                    chunk_c,
                    rows,
                    g_rows,
                    x_base,
                    g_base,
                    x1_base,
                    gate_row_bytes,
                    mIdx,
                    cur_ss,
                    True,
                )
                syncwarp()
            return cur_ss

        @cute.jit
        def __call__(
            self,
            mA: cute.Tensor,
            mB: cute.Tensor,
            mX: cute.Tensor,
            mGate: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mX1: cute.Tensor,
            mPartialSS: cute.Tensor,
            mM: cute.Tensor,
            mRowDone: cute.Tensor,
            scale_col: Int32,
            shift_col: Int32,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            a_major = utils.LayoutEnum.from_tensor(mA).mma_major_mode()
            b_major = utils.LayoutEnum.from_tensor(mB).mma_major_mode()
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                BF16,
                BF16,
                a_major,
                b_major,
                self.acc_dtype,
                tcgen05.CtaGroup.TWO,
                self.mma_tiler[:2],
            )
            cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
            )
            a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, BF16, self.num_ab_stage
            )
            b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, BF16, self.num_ab_stage
            )

            a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, mA, a_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, mB, b_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            a_copy_size = cute.size_in_bytes(BF16, a_smem_layout)
            b_copy_size = cute.size_in_bytes(BF16, b_smem_layout)
            self.num_tma_load_bytes = (a_copy_size + b_copy_size * self.nsub) * 2

            rows = mA.shape[0]
            num_m_clusters = (rows + self.cluster_tile_m - 1) // self.cluster_tile_m
            total_cluster_tiles = num_m_clusters * self.num_n_clusters
            gate_row_bytes = Int64(mGate.stride[0]) * Int64(2)
            mod_row_bytes = Int64(mMod.shape[1]) * Int64(2)
            scale_off_bytes = Int64(scale_col) * Int64(ROW_BYTES)
            shift_off_bytes = Int64(shift_col) * Int64(ROW_BYTES)

            self._kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                mX,
                mGate,
                mW,
                mMod,
                mIdx,
                mX1,
                mPartialSS,
                mM,
                mRowDone,
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                rows,
                num_m_clusters,
                gate_row_bytes,
                mod_row_bytes,
                scale_off_bytes,
                shift_off_bytes,
                eps,
            ).launch(
                grid=(self.cluster_m, self.cluster_n, total_cluster_tiles),
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB: cute.Tensor,
            mX: cute.Tensor,
            mGate: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mX1: cute.Tensor,
            mPartialSS: cute.Tensor,
            mM: cute.Tensor,
            mRowDone: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            rows: Int32,
            num_m_clusters: Int32,
            gate_row_bytes: Int64,
            mod_row_bytes: Int64,
            scale_off_bytes: Int64,
            shift_off_bytes: Int64,
            eps: Float32,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)

            _bidx, _bidy, bidz = cute.arch.block_idx()
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
            mma_tile_coord_v = block_in_cluster_coord_vmnk[0]
            pair_m = block_in_cluster_coord_vmnk[1]
            pair_n = block_in_cluster_coord_vmnk[2]
            is_leader_cta = mma_tile_coord_v == 0
            tidx, _, _ = cute.arch.thread_idx()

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
            flag_buf = smem.allocate_tensor(Int32, cute.make_layout((1,)), byte_alignment=16)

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

            acc_pipes = []
            for j in cutlass.range_constexpr(1 if self.nsub == 1 else self.nsub):
                acc_pipes.append(
                    pipeline.PipelineUmmaAsync.create(
                        barrier_storage=storage.acc_full_mbar_ptr.data_ptr() + 2 * j,
                        num_stages=self.num_acc_stage,
                        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                        consumer_group=pipeline.CooperativeGroup(
                            pipeline.Agent.Thread, len(self.epilogue_warp_id) * 2
                        ),
                        cta_layout_vmnk=cluster_layout_vmnk,
                        defer_sync=True,
                    )
                )

            num_role_warps = 2 + len(self.epilogue_warp_id)
            clc_pipeline = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    32 * (1 + self.cluster_size * num_role_warps),
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            clc_response_ptr = storage.clc_response.data_ptr()

            tmem_alloc_barrier = pipeline.NamedBarrier(
                barrier_id=self.tmem_alloc_sync_bar_id,
                num_threads=self.threads_per_cta,
            )
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.epilogue_warp_id[0],
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )

            pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

            sA = smem.allocate_tensor(
                element_type=BF16,
                layout=a_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=a_smem_layout_staged.inner,
            )
            sBs = [
                smem.allocate_tensor(
                    element_type=BF16,
                    layout=b_smem_layout_staged.outer,
                    byte_alignment=128,
                    swizzle=b_smem_layout_staged.inner,
                )
                for _ in range(self.nsub)
            ]
            # 16 KB XOR-swizzled coalesced epilogue staging buffer (4 KB per epilogue warp).
            sEpi = smem.allocate_tensor(
                Uint32, cute.make_layout((SEPI_U32_WORDS,)), byte_alignment=128
            )
            sepi_base = sEpi.iterator.toint()

            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

            gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
            gB = cute.local_tile(mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None))
            k_tile_cnt = cute.size(gA, mode=[3])

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            tCgA = thr_mma.partition_A(gA)
            tCgB = thr_mma.partition_B(gB)

            a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                pair_n,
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
                    pair_m,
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

            pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            # ----------------------------------------------------------
            # CLC Scheduler warp (CTA 0 of cluster)
            # ----------------------------------------------------------
            if warp_idx == self.sched_warp_id:
                if cta_rank_in_cluster == 0:
                    clc_prod_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.ProducerConsumer, 1
                    )
                    clc_sched_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, 1
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        clc_pipeline.producer_acquire(clc_prod_state)
                        mbar = clc_pipeline.producer_get_barrier(clc_prod_state)
                        with cute.arch.elect_one():
                            cute.arch.issue_clc_query(mbar, clc_response_ptr)
                        clc_prod_state.advance()
                        clc_pipeline.consumer_wait(clc_sched_state)
                        _rx, _ry, _rz, vld = cute.arch.clc_response(clc_response_ptr)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        clc_pipeline.consumer_release(clc_sched_state)
                        clc_sched_state.advance()
                        valid = vld != 0
                    clc_pipeline.producer_tail(clc_prod_state)

            # ----------------------------------------------------------
            # TMA Producer warp
            # ----------------------------------------------------------
            if warp_idx == self.tma_warp_id:
                clc_tma_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                tile = bidz
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, n_cl = self._decode_cluster_tile(tile, num_m_clusters)
                    m_tile = m_cl * Int32(self.pairs_per_cluster_m) + pair_m
                    n_tile = n_cl * Int32(self.cluster_n) + pair_n
                    tAgA_slice = tAgA[(None, m_tile, None)]
                    tBgB_slices = [
                        tBgB[(None, n_tile * Int32(self.nsub) + Int32(j), None)]
                        for j in range(self.nsub)
                    ]

                    ab_producer.reset()
                    peek_ab_empty = ab_producer.try_acquire()
                    for _k in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        handle = ab_producer.acquire_and_advance(peek_ab_empty)
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, handle.count)],
                            tAsA[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                            mcast_mask=a_full_mcast_mask,
                            cache_policy=Int64(self.a_policy),
                        )
                        for j in cutlass.range_constexpr(self.nsub):
                            cute.copy(
                                tma_atom_b,
                                tBgB_slices[j][(None, handle.count)],
                                tBsBs[j][(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=b_full_mcast_mask,
                                cache_policy=Int64(self.b_policy),
                            )
                        peek_ab_empty = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_empty = ab_producer.try_acquire()

                    clc_pipeline.consumer_wait(clc_tma_state)
                    _rx, _ry, rz, vld = cute.arch.clc_response(clc_response_ptr)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    clc_pipeline.consumer_release(clc_tma_state)
                    clc_tma_state.advance()
                    tile = rz
                    valid = vld != 0
                ab_producer.tail()

            # ----------------------------------------------------------
            # MMA warp (2-CTA tcgen05 on leader CTA; nsub=1 or nsub=2 + a_collector)
            # ----------------------------------------------------------
            if warp_idx == self.mma_warp_id:
                clc_mma_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                if cutlass.const_expr(self.nsub == 1):
                    acc_prod_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_acc_stage
                    )
                    tile = bidz
                    valid = cutlass.Boolean(True)
                    while valid:
                        m_cl, _n_cl = self._decode_cluster_tile(tile, num_m_clusters)
                        m_tile = m_cl * Int32(self.pairs_per_cluster_m) + pair_m
                        pair_active = cutlass.Boolean(True)
                        if cutlass.const_expr(self.skip_oob_pair and self.pairs_per_cluster_m > 1):
                            pair_active = (m_tile * Int32(256)) < rows

                        tCtAcc = tCtAcc_base[(None, None, None, acc_prod_state.index)]
                        ab_consumer.reset()
                        peek_ab_full = cutlass.Boolean(1)
                        if is_leader_cta:
                            peek_ab_full = ab_consumer.try_wait()
                            acc_pipes[0].producer_acquire(acc_prod_state)

                        if pair_active:
                            for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                                if is_leader_cta:
                                    handle = ab_consumer.wait_and_advance(peek_ab_full)
                                    crd = (None, None, None, handle.index)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                                    cute.gemm(
                                        tiled_mma,
                                        tCtAcc,
                                        tCrA[crd],
                                        tCrBs[0][crd],
                                        tCtAcc,
                                    )
                                    handle.release()
                                    peek_ab_full = cutlass.Boolean(1)
                                    if handle.count + 1 < k_tile_cnt:
                                        peek_ab_full = ab_consumer.try_wait()
                        else:
                            for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                                if is_leader_cta:
                                    handle = ab_consumer.wait_and_advance(peek_ab_full)
                                    handle.release()
                                    peek_ab_full = cutlass.Boolean(1)
                                    if handle.count + 1 < k_tile_cnt:
                                        peek_ab_full = ab_consumer.try_wait()

                        if is_leader_cta:
                            acc_pipes[0].producer_commit(acc_prod_state)
                        acc_prod_state.advance()
                        clc_pipeline.consumer_wait(clc_mma_state)
                        _rx, _ry, rz, vld = cute.arch.clc_response(clc_response_ptr)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        clc_pipeline.consumer_release(clc_mma_state)
                        clc_mma_state.advance()
                        tile = rz
                        valid = vld != 0

                    if is_leader_cta:
                        acc_pipes[0].producer_tail(acc_prod_state)

                else:
                    # nsub == 2 with optional SM100 tcgen05 A-operand collector reuse (FILL/LASTUSE)
                    P = self.hold
                    accs = [tCtAcc_base[(None, None, None, j)] for j in range(2)]
                    if cutlass.const_expr(self.a_collector):
                        a_stage_bytes = cute.size_in_bytes(
                            BF16, cute.slice_(a_smem_layout_staged, (None, None, None, 0))
                        )
                        b_stage_bytes = cute.size_in_bytes(
                            BF16, cute.slice_(b_smem_layout_staged, (None, None, None, 0))
                        )
                        kphase_bytes = cute.size(tiled_mma.shape_mnk, mode=[2]) * 2
                        num_kphase = cute.size(tCrA, mode=[2])
                        idesc = prims.Tcgen05InstrDesc.build(
                            c_dtype=self.acc_dtype,
                            a_dtype=BF16,
                            b_dtype=BF16,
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
                    tile = bidz
                    valid = cutlass.Boolean(True)
                    while valid:
                        m_cl, _n_cl = self._decode_cluster_tile(tile, num_m_clusters)
                        m_tile = m_cl * Int32(self.pairs_per_cluster_m) + pair_m
                        pair_active = cutlass.Boolean(True)
                        if cutlass.const_expr(self.skip_oob_pair and self.pairs_per_cluster_m > 1):
                            pair_active = (m_tile * Int32(256)) < rows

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
                                        da = desc_a_root.advance_start_address(
                                            Int32(h.index) * a_stage_bytes
                                        )
                                        b_off = Int32(h.index) * b_stage_bytes
                                        db0 = desc_b_roots[0].advance_start_address(b_off)
                                        db1 = desc_b_roots[1].advance_start_address(b_off)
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
                                for _kk in cutlass.range_constexpr(P):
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
                                for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                                    h = ab_consumer.wait_and_advance()
                                    h.release()
                                acc_pipes[0].producer_commit(acc_s0)
                                acc_pipes[1].producer_commit(acc_s1)
                        acc_s0.advance()
                        acc_s1.advance()
                        clc_pipeline.consumer_wait(clc_mma_state)
                        _rx, _ry, rz, vld = cute.arch.clc_response(clc_response_ptr)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        clc_pipeline.consumer_release(clc_mma_state)
                        clc_mma_state.advance()
                        tile = rz
                        valid = vld != 0

                    if is_leader_cta:
                        acc_pipes[0].producer_tail(acc_s0)
                        acc_pipes[1].producer_tail(acc_s1)

            # ----------------------------------------------------------
            # Epilogue warps (0..3): Coalesced 128B XOR-Swizzled sEpi + SumSq
            # ----------------------------------------------------------
            if warp_idx < self.mma_warp_id:
                tAcc = _regroup_mma_modes(tCtAcc_base)
                tAcc_epi = cute.flat_divide(tAcc, self.epi_tile)
                copy_atom_t2r = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
                tTR_cEpi = thr_copy_t2r.partition_D(cute.make_identity_tensor(self.epi_tile))
                rOwn = cute.make_rmem_tensor(tTR_cEpi.shape, F32)

                epi_barrier = pipeline.NamedBarrier(
                    barrier_id=self.epilog_sync_bar_id,
                    num_threads=32 * len(self.epilogue_warp_id),
                )
                acc_cs0 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                acc_cs1 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                clc_epi_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

                g_rows = mGate.shape[0]
                m_rows = mMod.shape[0]
                x_base = mX.iterator.toint()
                g_base = mGate.iterator.toint()
                x1_base = mX1.iterator.toint()
                ss_base = mPartialSS.iterator.toint()
                w_base = mW.iterator.toint()
                mod_base = mMod.iterator.toint()
                m_base = mM.iterator.toint()
                cnt_base = mRowDone.iterator.toint()

                lane_id = cute.arch.lane_idx()
                sub_row = lane_id >> Int32(3)  # 0..3 (4 rows per coalesced iter)
                chunk_c = lane_id & Int32(7)  # 0..7 (8 x 16B = 128B full cache line)
                sepi_warp_base = sepi_base + warp_idx * Int32(32 * SEPI_ROW_BYTES)

                tile = bidz
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, n_cl = self._decode_cluster_tile(tile, num_m_clusters)
                    m_tile = m_cl * Int32(self.pairs_per_cluster_m) + pair_m
                    n_tile = n_cl * Int32(self.cluster_n) + pair_n
                    cta_m = m_tile * Int32(2) + mma_tile_coord_v
                    pair_active = cutlass.Boolean(True)
                    if cutlass.const_expr(self.skip_oob_pair and self.pairs_per_cluster_m > 1):
                        pair_active = (m_tile * Int32(256)) < rows

                    if pair_active:
                        ss_vals = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        if cutlass.const_expr(self.nsub == 1):
                            acc_stage = acc_cs0.index
                            acc_pipes[0].consumer_wait(acc_cs0)
                            ss_vals = self._drain_subtile_to_sepi(
                                tiled_copy_t2r,
                                tTR_tAcc,
                                rOwn,
                                acc_stage,
                                acc_pipes[0],
                                acc_cs0,
                                sepi_warp_base,
                                lane_id,
                                sub_row,
                                chunk_c,
                                cta_m,
                                warp_idx,
                                n_tile * Int32(self.tile_n),
                                rows,
                                g_rows,
                                x_base,
                                g_base,
                                x1_base,
                                gate_row_bytes,
                                mIdx,
                                ss_vals,
                            )
                        else:
                            acc_pipes[0].consumer_wait(acc_cs0)
                            ss_vals = self._drain_subtile_to_sepi(
                                tiled_copy_t2r,
                                tTR_tAcc,
                                rOwn,
                                Int32(0),
                                acc_pipes[0],
                                acc_cs0,
                                sepi_warp_base,
                                lane_id,
                                sub_row,
                                chunk_c,
                                cta_m,
                                warp_idx,
                                (n_tile * Int32(2)) * Int32(self.tile_n),
                                rows,
                                g_rows,
                                x_base,
                                g_base,
                                x1_base,
                                gate_row_bytes,
                                mIdx,
                                ss_vals,
                            )
                            acc_pipes[1].consumer_wait(acc_cs1)
                            ss_vals = self._drain_subtile_to_sepi(
                                tiled_copy_t2r,
                                tTR_tAcc,
                                rOwn,
                                Int32(1),
                                acc_pipes[1],
                                acc_cs1,
                                sepi_warp_base,
                                lane_id,
                                sub_row,
                                chunk_c,
                                cta_m,
                                warp_idx,
                                (n_tile * Int32(2) + Int32(1)) * Int32(self.tile_n),
                                rows,
                                g_rows,
                                x_base,
                                g_base,
                                x1_base,
                                gate_row_bytes,
                                mIdx,
                                ss_vals,
                            )

                        # 8-lane butterfly reduction per row (3 instructions, zero SMEM/barriers)
                        for it in cutlass.range_constexpr(8):
                            v = ss_vals[it]
                            v = v + shfl_bfly_f32(v, Int32(4))
                            v = v + shfl_bfly_f32(v, Int32(2))
                            v = v + shfl_bfly_f32(v, Int32(1))
                            if chunk_c == Int32(0):
                                r_in_warp = Int32(it * 4) + sub_row
                                row = cta_m * Int32(128) + warp_idx * Int32(32) + r_in_warp
                                if row < rows:
                                    ss_addr = ss_base + Int64(
                                        row * Int32(self.num_n_tiles) + n_tile
                                    ) * Int64(4)
                                    st_f32_cg(ss_addr, v)

                        # Optional single-kernel inline counter-triggered Stage-2 RMSNorm + AdaLN
                        if cutlass.const_expr(self.single_kernel):
                            epi_barrier.arrive_and_wait()
                            if tidx == 0:
                                fence_acq_rel_gpu()
                                old_cnt = atom_add_acq_rel_gpu_s32(
                                    cnt_base + Int64(cta_m) * Int64(4), Int32(1)
                                )
                                is_last_v = Int32(0)
                                if old_cnt == Int32(self.num_n_tiles - 1):
                                    is_last_v = Int32(1)
                                flag_buf[0] = is_last_v
                            epi_barrier.arrive_and_wait()
                            if flag_buf[0] != Int32(0):
                                fence_acq_rel_gpu()
                                for ri in cutlass.range(32, unroll=1):
                                    r = cta_m * Int32(128) + warp_idx * Int32(32) + ri
                                    if r < rows:
                                        ss_v = Float32(0.0)
                                        if lane_id < Int32(self.num_n_tiles):
                                            ss_v = ld_f32_cg(
                                                ss_base
                                                + Int64(r * Int32(self.num_n_tiles) + lane_id)
                                                * Int64(4)
                                            )
                                        tot = cute.arch.warp_reduction_sum(ss_v)
                                        rstd = cute.math.rsqrt(
                                            tot * Float32(1.0 / D_MODEL) + eps, fastmath=True
                                        )
                                        rs2 = (rstd, rstd)

                                        k_m = mIdx[r] % m_rows
                                        if k_m < 0:
                                            k_m = k_m + m_rows
                                        r_off = Int64(r) * Int64(ROW_BYTES)
                                        x1_p = x1_base + r_off
                                        m_p = m_base + r_off
                                        mod_p = mod_base + Int64(k_m) * mod_row_bytes
                                        s_p = mod_p + scale_off_bytes
                                        h_p = mod_p + shift_off_bytes

                                        for c in cutlass.range_constexpr(10):
                                            off = Int64(c * 1024 + lane_id * 32)
                                            x1v = ld_v8_coh(x1_p + off)
                                            wv = ld_v8_nc_keep(w_base + off)
                                            sv = ld_v8_nc_keep(s_p + off)
                                            hv = ld_v8_nc_keep(h_p + off)
                                            mv = _mod_words(x1v, wv, sv, hv, rs2, 8)
                                            if cutlass.const_expr(self.m_hint == "first"):
                                                st_v8_ef(m_p + off, mv)
                                            else:
                                                st_v8_normal(m_p + off, mv)

                                        off4 = Int64(10240 + lane_id * 16)
                                        x1v4 = ld_v4_coh(x1_p + off4)
                                        wv4 = ld_v4_nc_keep(w_base + off4)
                                        sv4 = ld_v4_nc_keep(s_p + off4)
                                        hv4 = ld_v4_nc_keep(h_p + off4)
                                        mv4 = _mod_words(x1v4, wv4, sv4, hv4, rs2, 4)
                                        if cutlass.const_expr(self.m_hint == "first"):
                                            st_v4_ef(m_p + off4, mv4)
                                        else:
                                            st_v4_normal(m_p + off4, mv4)

                                epi_barrier.arrive_and_wait()
                                if tidx == 0:
                                    st_s32_cg(cnt_base + Int64(cta_m) * Int64(4), Int32(0))
                    else:
                        if cutlass.const_expr(self.nsub == 1):
                            acc_pipes[0].consumer_wait(acc_cs0)
                            with cute.arch.elect_one():
                                acc_pipes[0].consumer_release(acc_cs0)
                        else:
                            acc_pipes[0].consumer_wait(acc_cs0)
                            with cute.arch.elect_one():
                                acc_pipes[0].consumer_release(acc_cs0)
                            acc_pipes[1].consumer_wait(acc_cs1)
                            with cute.arch.elect_one():
                                acc_pipes[1].consumer_release(acc_cs1)

                    acc_cs0.advance()
                    if cutlass.const_expr(self.nsub == 2):
                        acc_cs1.advance()

                    clc_pipeline.consumer_wait(clc_epi_state)
                    _rx, _ry, rz, vld = cute.arch.clc_response(clc_response_ptr)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    clc_pipeline.consumer_release(clc_epi_state)
                    clc_epi_state.advance()
                    tile = rz
                    valid = vld != 0

                epi_barrier.arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    # ==================================================================
    # Stage 2: Persistent Register-Pinned & W4 Streaming ModFromSq
    # ==================================================================

    class AdalnModFromSqPersist:
        """3-warp (96-thread/CTA) persistent Stage-2 RMSNorm + AdaLN:
        pins ``w`` in registers once per CTA, 0 B SMEM, 0 CTA barriers, 85.7% 256-bit v8."""

        def __init__(
            self,
            num_n_tiles: int,
            x1_evict_first: bool = True,
            m_hint: str = "normal",
            num_ctas: int = P96_DEFAULT_CTAS,
        ):
            assert 1 <= num_n_tiles <= 32
            self.num_n_tiles = num_n_tiles
            self.x1_evict_first = x1_evict_first
            self.m_hint = m_hint
            self.num_ctas = num_ctas

        @cute.jit
        def __call__(
            self,
            mX1: cute.Tensor,
            mPartialSS: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mM: cute.Tensor,
            scale_col: Int32,
            shift_col: Int32,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            rows = mX1.shape[0]
            mod_row_bytes = Int64(mMod.shape[1]) * Int64(2)
            scale_off_bytes = Int64(scale_col) * Int64(ROW_BYTES)
            shift_off_bytes = Int64(shift_col) * Int64(ROW_BYTES)
            grid_x = cutlass.min(rows, Int32(self.num_ctas))
            self._kernel(
                mX1,
                mPartialSS,
                mW,
                mMod,
                mIdx,
                mM,
                rows,
                grid_x,
                mod_row_bytes,
                scale_off_bytes,
                shift_off_bytes,
                eps,
            ).launch(
                grid=[grid_x, 1, 1],
                block=[P96_THREADS, 1, 1],
                min_blocks_per_mp=8,
                preferred_smem_carveout=0,
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mX1: cute.Tensor,
            mPartialSS: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mM: cute.Tensor,
            rows: Int32,
            grid_x: Int32,
            mod_row_bytes: Int64,
            scale_off_bytes: Int64,
            shift_off_bytes: Int64,
            eps: Float32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            cta, _, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()

            off32 = Int64(tidx * 32)
            off16 = Int64(tidx * 16)
            w_p = mW.iterator.toint()
            wv0 = ld_v8_nc_keep(w_p + off32)
            wv1 = ld_v8_nc_keep(w_p + Int64(P96_V8_STRIDE_B) + off32)
            wv2 = ld_v8_nc_keep(w_p + Int64(2 * P96_V8_STRIDE_B) + off32)
            wv3 = ld_v4_nc_keep(w_p + Int64(P96_TAIL_OFF_B) + off16)

            x1_base = mX1.iterator.toint()
            m_base = mM.iterator.toint()
            ss_base = mPartialSS.iterator.toint()
            mod_base = mMod.iterator.toint()
            m_rows = mMod.shape[0]

            row = Int32(cta)
            while row < rows:
                # Every warp independently reduces L2-hot partial_ss[row] -> 0 barriers, 0 SMEM.
                ss_v = Float32(0.0)
                if lane < Int32(self.num_n_tiles):
                    ss_v = ld_f32_cg(
                        ss_base + Int64(row * Int32(self.num_n_tiles) + lane) * Int64(4)
                    )
                tot = cute.arch.warp_reduction_sum(ss_v)
                rstd = cute.math.rsqrt(tot * Float32(1.0 / D_MODEL) + eps, fastmath=True)
                rs2 = (rstd, rstd)

                k = mIdx[row] % m_rows
                if k < 0:
                    k = k + m_rows
                row_off = Int64(row) * Int64(ROW_BYTES)
                x1_p = x1_base + row_off
                m_p = m_base + row_off
                mod_p = mod_base + Int64(k) * mod_row_bytes
                s_p = mod_p + scale_off_bytes
                h_p = mod_p + shift_off_bytes

                # 3x 256-bit v8 stripes (9,216 B) + 1x 128-bit v4 stripe (1,536 B) = 10,752 B
                for stripe in cutlass.range_constexpr(3):
                    s_off = Int64(stripe * P96_V8_STRIDE_B) + off32
                    if cutlass.const_expr(self.x1_evict_first):
                        x1v = ld_v8_nc_ef(x1_p + s_off)
                    else:
                        x1v = ld_v8_nc_stream(x1_p + s_off)
                    sv = ld_v8_nc_keep(s_p + s_off)
                    hv = ld_v8_nc_keep(h_p + s_off)
                    if cutlass.const_expr(stripe == 0):
                        wv = wv0
                    elif cutlass.const_expr(stripe == 1):
                        wv = wv1
                    else:
                        wv = wv2
                    mv = _mod_words(x1v, wv, sv, hv, rs2, 8)
                    if cutlass.const_expr(self.m_hint == "first"):
                        st_v8_ef(m_p + s_off, mv)
                    else:
                        st_v8_normal(m_p + s_off, mv)

                t_off = Int64(P96_TAIL_OFF_B) + off16
                if cutlass.const_expr(self.x1_evict_first):
                    x1v4 = ld_v4_nc_ef(x1_p + t_off)
                else:
                    x1v4 = ld_v4_nc_stream(x1_p + t_off)
                sv4 = ld_v4_nc_keep(s_p + t_off)
                hv4 = ld_v4_nc_keep(h_p + t_off)
                mv4 = _mod_words(x1v4, wv3, sv4, hv4, rs2, 4)
                if cutlass.const_expr(self.m_hint == "first"):
                    st_v4_ef(m_p + t_off, mv4)
                else:
                    st_v4_normal(m_p + t_off, mv4)

                row = row + grid_x

    class AdalnModFromSqW4:
        """4 warps/CTA (1 warp/row, 4 rows/CTA), zero SMEM, zero barriers, 90.5% 256-bit."""

        def __init__(self, num_n_tiles: int, x1_evict_first: bool = True, m_hint: str = "normal"):
            assert 1 <= num_n_tiles <= 32
            self.num_n_tiles = num_n_tiles
            self.x1_evict_first = x1_evict_first
            self.m_hint = m_hint

        @cute.jit
        def __call__(
            self,
            mX1: cute.Tensor,
            mPartialSS: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mM: cute.Tensor,
            scale_col: Int32,
            shift_col: Int32,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            rows = mX1.shape[0]
            mod_row_bytes = Int64(mMod.shape[1]) * Int64(2)
            scale_off_bytes = Int64(scale_col) * Int64(ROW_BYTES)
            shift_off_bytes = Int64(shift_col) * Int64(ROW_BYTES)
            grid_x = (rows + 3) // 4
            self._kernel(
                mX1,
                mPartialSS,
                mW,
                mMod,
                mIdx,
                mM,
                rows,
                mod_row_bytes,
                scale_off_bytes,
                shift_off_bytes,
                eps,
            ).launch(
                grid=[grid_x, 1, 1],
                block=[128, 1, 1],
                min_blocks_per_mp=8,
                preferred_smem_carveout=0,
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mX1: cute.Tensor,
            mPartialSS: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mM: cute.Tensor,
            rows: Int32,
            mod_row_bytes: Int64,
            scale_off_bytes: Int64,
            shift_off_bytes: Int64,
            eps: Float32,
        ):
            bidx, _, _ = cute.arch.block_idx()
            warp = cute.arch.warp_idx()
            lane = cute.arch.lane_idx()
            row = bidx * Int32(4) + warp
            if row < rows:
                ss_base = mPartialSS.iterator.toint()
                ss_v = Float32(0.0)
                if lane < Int32(self.num_n_tiles):
                    ss_v = ld_f32_cg(
                        ss_base + Int64(row * Int32(self.num_n_tiles) + lane) * Int64(4)
                    )
                tot = cute.arch.warp_reduction_sum(ss_v)
                rstd = cute.math.rsqrt(tot * Float32(1.0 / D_MODEL) + eps, fastmath=True)
                rs2 = (rstd, rstd)

                m_rows = mMod.shape[0]
                k = mIdx[row] % m_rows
                if k < 0:
                    k = k + m_rows

                row_off = Int64(row) * Int64(ROW_BYTES)
                x1_p = mX1.iterator.toint() + row_off
                m_p = mM.iterator.toint() + row_off
                w_p = mW.iterator.toint()
                mod_p = mMod.iterator.toint() + Int64(k) * mod_row_bytes
                s_p = mod_p + scale_off_bytes
                h_p = mod_p + shift_off_bytes

                for c in cutlass.range_constexpr(10):
                    off = Int64(c * 1024 + lane * 32)
                    if cutlass.const_expr(self.x1_evict_first):
                        x1v = ld_v8_nc_ef(x1_p + off)
                    else:
                        x1v = ld_v8_nc_stream(x1_p + off)
                    wv = ld_v8_nc_keep(w_p + off)
                    sv = ld_v8_nc_keep(s_p + off)
                    hv = ld_v8_nc_keep(h_p + off)
                    mv = _mod_words(x1v, wv, sv, hv, rs2, 8)
                    if cutlass.const_expr(self.m_hint == "first"):
                        st_v8_ef(m_p + off, mv)
                    else:
                        st_v8_normal(m_p + off, mv)

                off4 = Int64(10240 + lane * 16)
                if cutlass.const_expr(self.x1_evict_first):
                    x1v4 = ld_v4_nc_ef(x1_p + off4)
                else:
                    x1v4 = ld_v4_nc_stream(x1_p + off4)
                wv4 = ld_v4_nc_keep(w_p + off4)
                sv4 = ld_v4_nc_keep(s_p + off4)
                hv4 = ld_v4_nc_keep(h_p + off4)
                mv4 = _mod_words(x1v4, wv4, sv4, hv4, rs2, 4)
                if cutlass.const_expr(self.m_hint == "first"):
                    st_v4_ef(m_p + off4, mv4)
                else:
                    st_v4_normal(m_p + off4, mv4)

    _COMPILED_STAGE1: dict[tuple[int, int, ProjAdalnConfig], object] = {}
    _COMPILED_STAGE2: dict[tuple[int, int, str, str], object] = {}
    _ROW_DONE_BUFS: dict[tuple[int, int], torch.Tensor] = {}

    def _get_row_done_buf(device: torch.device, max_cta_m: int) -> torch.Tensor:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        cap = max(max_cta_m, 1024)
        key = (dev_idx, cap)
        buf = _ROW_DONE_BUFS.get(key)
        if buf is None or buf.shape[0] < max_cta_m:
            buf = torch.zeros((cap,), dtype=torch.int32, device=device)
            _ROW_DONE_BUFS[key] = buf
        return buf

    def _get_compiled_stage1(device_idx: int, k_dim: int, cfg: ProjAdalnConfig):
        key = (device_idx, k_dim, cfg)
        fn = _COMPILED_STAGE1.get(key)
        if fn is None:
            s = cute.sym_int()
            g_rows = cute.sym_int()
            g_stride = cute.sym_int(divisibility=16)
            m_rows = cute.sym_int()
            m_cols = cute.sym_int(divisibility=16)
            cnt_n = cute.sym_int()

            fa = make_fake_compact_tensor(BF16, (s, k_dim), stride_order=(1, 0), assumed_align=32)
            fb = make_fake_compact_tensor(
                BF16, (D_MODEL, k_dim), stride_order=(1, 0), assumed_align=32
            )
            fx = make_fake_compact_tensor(BF16, (s, D_MODEL), stride_order=(1, 0), assumed_align=32)
            fg = cute.runtime.make_fake_tensor(
                BF16, (g_rows, D_MODEL), stride=(g_stride, 1), assumed_align=32
            )
            fw = make_fake_compact_tensor(BF16, (D_MODEL,), stride_order=(0,), assumed_align=32)
            fmod = make_fake_compact_tensor(
                BF16, (m_rows, m_cols), stride_order=(1, 0), assumed_align=32
            )
            fidx = make_fake_compact_tensor(Int32, (s,), stride_order=(0,), assumed_align=4)
            fx1 = make_fake_compact_tensor(
                BF16, (s, D_MODEL), stride_order=(1, 0), assumed_align=32
            )
            fss = make_fake_compact_tensor(
                F32, (s, cfg.num_n_tiles), stride_order=(1, 0), assumed_align=16
            )
            fm = make_fake_compact_tensor(BF16, (s, D_MODEL), stride_order=(1, 0), assumed_align=32)
            fcnt = make_fake_compact_tensor(Int32, (cnt_n,), stride_order=(0,), assumed_align=4)

            kern = FusedProjGateResSumSq(k_dim, cfg)
            fn = cute.compile(
                kern,
                fa,
                fb,
                fx,
                fg,
                fw,
                fmod,
                fidx,
                fx1,
                fss,
                fm,
                fcnt,
                Int32(0),
                Int32(0),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _COMPILED_STAGE1[key] = fn
        return fn

    def _get_compiled_stage2(device_idx: int, num_n_tiles: int, variant: str, m_hint: str):
        key = (device_idx, num_n_tiles, variant, m_hint)
        fn = _COMPILED_STAGE2.get(key)
        if fn is None:
            s = cute.sym_int()
            m_rows = cute.sym_int()
            m_cols = cute.sym_int(divisibility=16)

            fx1 = make_fake_compact_tensor(
                BF16, (s, D_MODEL), stride_order=(1, 0), assumed_align=32
            )
            fss = make_fake_compact_tensor(
                F32, (s, num_n_tiles), stride_order=(1, 0), assumed_align=16
            )
            fw = make_fake_compact_tensor(BF16, (D_MODEL,), stride_order=(0,), assumed_align=32)
            fmod = make_fake_compact_tensor(
                BF16, (m_rows, m_cols), stride_order=(1, 0), assumed_align=32
            )
            fidx = make_fake_compact_tensor(Int32, (s,), stride_order=(0,), assumed_align=4)
            fm = make_fake_compact_tensor(BF16, (s, D_MODEL), stride_order=(1, 0), assumed_align=32)

            if variant == "w4":
                kern = AdalnModFromSqW4(num_n_tiles, x1_evict_first=True, m_hint=m_hint)
            else:
                kern = AdalnModFromSqPersist(num_n_tiles, x1_evict_first=True, m_hint=m_hint)
            fn = cute.compile(
                kern,
                fx1,
                fss,
                fw,
                fmod,
                fidx,
                fm,
                Int32(0),
                Int32(0),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _COMPILED_STAGE2[key] = fn
        return fn


def _run_proj_adaln_impl(
    act: torch.Tensor,
    weight: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    w_norm: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
    preset: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not _CUTE_DSL_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if preset not in PROJ_ADALN_PRESETS:
        raise ValueError(
            f"Unknown proj_adaln preset {preset!r}; expected {list(PROJ_ADALN_PRESETS)}"
        )
    cfg = PROJ_ADALN_PRESETS[preset]

    act2 = _ensure_aligned_32(act.reshape(-1, act.shape[-1]))
    rows, k_dim = act2.shape
    if weight.shape != (D_MODEL, k_dim):
        raise ValueError(f"Expected weight shape ({D_MODEL}, {k_dim}), got {tuple(weight.shape)}")
    x2 = _ensure_aligned_32(x.reshape(-1, D_MODEL))
    if x2.shape[0] != rows:
        raise ValueError(f"M mismatch: act has {rows} rows, x has {x2.shape[0]}")

    x1 = torch.empty((rows, D_MODEL), dtype=torch.bfloat16, device=act2.device)
    m_out = torch.empty((rows, D_MODEL), dtype=torch.bfloat16, device=act2.device)
    if rows == 0:
        return x1.view(x.shape), m_out.view(x.shape)

    w_proj = _ensure_aligned_32(weight)
    g2 = _ensure_gate_aligned_32(gate)
    w_n = _ensure_aligned_32(w_norm)
    mod2 = _ensure_aligned_32(mod.reshape(mod.shape[0], -1) if mod.ndim == 3 else mod)
    idx1 = _ensure_idx_i32(idx)

    partial_ss = torch.empty((rows, cfg.num_n_tiles), dtype=torch.float32, device=act2.device)
    num_cta_m = (rows + 127) // 128
    row_done = _get_row_done_buf(act2.device, num_cta_m)

    device_idx = act2.device.index if act2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(act2.device):
        _get_compiled_stage1(device_idx, k_dim, cfg)(
            act2,
            w_proj,
            x2,
            g2,
            w_n,
            mod2,
            idx1,
            x1,
            partial_ss,
            m_out,
            row_done,
            int(scale_col),
            int(shift_col),
            float(eps),
        )
        if not cfg.single_kernel:
            _get_compiled_stage2(device_idx, cfg.num_n_tiles, cfg.stage2_variant, cfg.m_hint)(
                x1,
                partial_ss,
                w_n,
                mod2,
                idx1,
                m_out,
                int(scale_col),
                int(shift_col),
                float(eps),
            )
    return x1.view(x.shape), m_out.view(x.shape)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_proj_gate_res_norm_mod_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _proj_gate_res_norm_mod_cute_op(
    act: torch.Tensor,
    weight: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    w_norm: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
    preset: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque SM100 CuTe-DSL fused Projection + Gated-Residual + RMSNorm + AdaLN custom op."""
    return _run_proj_adaln_impl(
        act, weight, x, gate, w_norm, mod, idx, eps, scale_col, shift_col, preset
    )


@_proj_gate_res_norm_mod_cute_op.register_fake
def _(act, weight, x, gate, w_norm, mod, idx, eps, scale_col, shift_col, preset):
    del act, weight, gate, w_norm, mod, idx, eps, scale_col, shift_col, preset
    return x.new_empty(x.shape), x.new_empty(x.shape)


def proj_gate_res_norm_mod_cute(
    act: torch.Tensor,
    weight: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    w_norm: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
    preset: str = "two_stage_128x2",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL fused Projection + Gated-Residual + RMSNorm + AdaLN."""
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (act, weight, x, gate, w_norm, mod)
    ):
        raise ValueError("MiniMax-H3 CuTe-DSL proj_gate_res_norm_mod does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_proj_gate_res_norm_mod_cute_u4(
        act, weight, x, gate, w_norm, mod, idx, eps, scale_col, shift_col, preset
    )
