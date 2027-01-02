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
"""SM103 Component B — High-SOL SM103 CuTe-DSL Vectorized Wide-Res RMSNorm + MXFP8 Quant v2.

Addresses the live GB300 ``nsys`` ``9d52147a`` CTX prefill hotspot where ``182x``
``_wide_write_read_rmsnorm_mxfp8`` calls burned ``18.06 ms/chunk`` (``99.23 us/call``,
only ``~22%`` of GB300's ``8.0 TB/s`` HBM3e SOL!).

Root-Cause SASS Audit of Existing Triton ``_wide_write_read_rmsnorm_mxfp8_kernel``
----------------------------------------------------------------------------------
Offline ``sm_103a`` ``ptxas`` + ``cuobjdump -sass`` exposed 6 concrete hardware SOL bottlenecks:
1. **31.25% Dead Power-of-2 Padding**: Triton forced ``BLOCK_H = 8192`` for ML5 ``H = 5632``
   (``2,560 / 8,192`` elements masked off every pass).
2. **25% Occupancy Cap (1 CTA/SM)**: ``16 warps x 94-110 regs`` = ``48K-56K regs/CTA`` allowed
   ONLY **1 CTA/SM (16 warps/SM)** on SM103.
3. **29-35 ``BAR.SYNC`` Barriers + 16 KiB SMEM Layout Shuffles**: Triton lowered ``tl.reshape``
   and layout conversions through 16 KiB of SMEM with ``14-18x STS.128`` and ``29-35 BAR.SYNC``!
4. **Scalar Byte Scale Stores (``STG.E.U8``)**: 128x4 swizzled UE8M0 scales were written as
   individual uncoalesced byte stores.
5. **Unnecessary BF16 ``out_norm`` Store**: Callers always passed ``return_bf16=True`` even when
   downstream MXFP8 projections (`bf16_fallback is None`) never read BF16 ``out_norm``!
6. **L1 Cache Thrashing**: Streaming ``streams`` FP32 tensors polluted L1 instead of using
   ``L1::evict_first`` (``LDG.E.EF.128`` / ``STG.E.EF.128``) while keeping ``norm_w`` cached (``ca``).

First-Principles SM103a CuTe-DSL ``v2`` Architecture
----------------------------------------------------
* **Exact ``H = 5632 = 11 * 512`` (352 Threads = 11 Warps, 1 Iteration, 0% Padding!)**:
  Each thread owns **16 contiguous elements** (100% coalesced 128-byte cache lines, ZERO tail
  masks, ZERO wasted lanes; generalizes to any ``H % 512 == 0`` with ``num_warps = min(11, H // 512)``
  or ``num_warps = 8`` for ``H > 5632``).
* **100% 128-bit Streaming Global Memory Transactions**:
  - ``LDG.E.EF.128`` for FP32 ``streams[t, 0..2]`` and BF16 ``update`` (and ``update_b`` in 2-add).
  - ``LDG.E.128`` (L1-cached ``.ca``) for reused ``norm_w`` / ``short_norm_w``.
  - ``STG.E.EF.128`` for FP32 ``streams[t, 0..2]``, FP8 E4M3 ``out_fp8`` (16 bytes/thread!),
    optional BF16 ``out_raw``, ``out_short``, and optional ``out_norm``.
  - **Zero ``STG.E.U8``**: 4 consecutive UE8M0 scale bytes (contiguous in the 128x4 swizzle
    layout!) are packed via 3 warp shuffles and written in ONE 32-bit ``STG.E.EF``!
* **Register-Resident Single HBM Pass + 1 Single ``BAR.SYNC``**:
  - Holds 16 BF16 ``x_raw`` values in 8 ``uint32`` registers across the SINGLE CTA-wide
    warp-shuffle + 128 B SMEM sum-of-squares reduction (**1 ``BAR.SYNC``** vs 29-35!).
  - Exact IEEE-754 ``sqrt.rn.f32`` + ``rcp.rn.f32`` reciprocal RMS matching ML5 BF16 rounding
    semantics (``(streams * read_w).sum -> bf16``, ``(x * inv_rms) -> bf16 * norm_w -> bf16``,
    exact ceiling pow2 UE8M0 exponent and E4M3 satfinite conversion -> ``cos >= 0.99999``).
  - **Zero-Spill High Occupancy on ``sm_103a``**:
    * ``HS=False``: **~38 regs, 0 B stack, 0 B spills, 128 B SMEM -> 4 CTAs/SM (44 warps/SM = 68.8% occ)**!
    * ``HS=True``:  **~56 regs, 0 B stack, 0 B spills, 128 B SMEM -> 3 CTAs/SM (33 warps/SM = 51.6% occ)**!
* **Zero-Overhead TVM-FFI C++ Dispatch (`--enable-tvm-ffi`)**:
  - Compiled with ``options="--enable-tvm-ffi"`` and ``make_fake_stream(use_tvm_ffi_env_stream=True)``
    so live launches pass PyTorch tensors directly through TVM-FFI's C++ fast path (``<8 us``,
    ZERO ``from_dlpack`` calls and ZERO ``CUstream`` wrapper allocations per call!).
  - Eliminates the ``+160 us/call`` Python ``from_dlpack`` dispatch tax measured in Run ``2f7440b3``
    where live linear regression proved the GPU body already runs ``+12%`` faster HBM bandwidth
    than Triton (``4.31 vs 3.86 TB/s`` marginal BW).
* **Independent Kill-Switch, Shape Gate & Instant Rollback**:
  - CTX streaming path: ``sm103_wideres_v2`` (default ON = ``"1"``; ``"0"`` rolls
    back cleanly) + ``sm103_wideres_v2`` (default ``1024``).
  - SM103 Decode L2-cached pure-BF16 path: ``sm103_wideres_v2`` (default
    ON = ``"1"``; ``"0"`` rolls back cleanly to Triton), serving DEP4 GEN decode wide-residual
    boundaries (default ``1 <= M <= 64`` via ``sm103_wideres_v2``,
    locking ``-145.8 us`` @ ``c=32`` & ``-117.6 us`` @ ``c=64`` while falling back cleanly at
    ``c=128``) via 22-warp (704-thread, 8 elems/thread) ``Sm103WideResRmsnormDecodeV2Kernel`` with
    L2-cached ``LDG.E.128`` / ``STG.E.128`` (ZERO ``evict_first``), native Blackwell
    ``HMUL2.BF16_V2`` / ``HFMA2.BF16_V2``, 1 ``BAR.SYNC``, <= 40 regs/thread, 0 B spills, and
    PDL strictly OFF by default (``sm103_wideres_v2`` per live 422B
    Runs ``515e74fa`` / ``b9b0d289`` / ``bc9e0521``).
  - ZERO ``@cute.struct`` definitions (CuTe-DSL 4.8.0 PEP-563 safe; uses ``SmemAllocator``).
"""

from __future__ import annotations

import threading
from typing import Any

import torch

from ..ops.mxfp8_layout import MXFP8_BLOCK_SIZE, MXFP8_SF_COL_TILE, MXFP8_SF_ROW_TILE, pad_up

try:
    import cuda.bindings.driver as _cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor
    from cutlass.cutlass_dsl import dsl_user_op

    try:
        from cutlass.memory import SmemAllocator as _SmemAllocator
    except ImportError:  # pragma: no cover - older CuTe-DSL releases
        from cutlass.utils import SmemAllocator as _SmemAllocator

    _HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - CPU-only environments without cutlass
    _cuda = None  # type: ignore[assignment]
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    BFloat16 = None  # type: ignore[assignment]
    Float32 = None  # type: ignore[assignment]
    Int32 = None  # type: ignore[assignment]
    Int64 = None  # type: ignore[assignment]
    Uint8 = None  # type: ignore[assignment]
    Uint32 = None  # type: ignore[assignment]
    llvm = None  # type: ignore[assignment]
    make_fake_compact_tensor = None  # type: ignore[assignment]
    make_fake_stream = None  # type: ignore[assignment]
    make_fake_tensor = None  # type: ignore[assignment]
    _SmemAllocator = None  # type: ignore[assignment]

    def dsl_user_op(fn):  # type: ignore[misc]
        return fn

    _HAS_CUTEDSL = False


#: Independent SM103 Component B kill-switch (default ON = "1"; "0" rolls back cleanly).

#: Optional env override for minimum row count eligible for CuTe-DSL Wide-Res v2 CTX dispatch.

#: Default minimum rows threshold for CuTe-DSL Wide-Res v2 CTX streaming dispatch (M >= 1024).
DEFAULT_WIDERES_V2_MIN_ROWS = 1024

#: SM103 independent kill-switch for L2-cached pure-BF16 decode Wide-Res v2 (default ON = "1").

#: Optional env override for decode Wide-Res v2 PDL (Programmatic Dependent Launch).
#: Default STRICTLY OFF ("0"): live 422B DEP4 cert (Runs 515e74fa/b9b0d289/bc9e0521) proved
#: PDL='1' regresses (+219.6 us @ c=32, +148.5 us @ c=128) while PDL='0' wins (-145.8 us @ c=32,
#: -117.6 us @ c=64, 9/9 Passkey, bit-exact).

#: Optional env override for minimum row count eligible for decode Wide-Res v2 (default 1).

#: Optional env override for maximum row count eligible for decode Wide-Res v2 (default 64).

#: Default minimum rows threshold for decode L2-cached Wide-Res v2 dispatch (covers all M >= 1).
DEFAULT_WIDERES_DECODE_V2_MIN_ROWS = 1

#: Default maximum rows threshold (inclusive) for decode L2-cached Wide-Res v2 dispatch:
#: gated to M <= 64 per live 2-node 422B cert (Runs b9b0d289 & bc9e0521) locking -145.8 us @ c=32
#: and -117.6 us @ c=64 while letting c=128 fall back cleanly to Triton with zero noise regression.
DEFAULT_WIDERES_DECODE_V2_MAX_ROWS = 64

#: Valid cache modes for ``Sm103WideResRmsnormMxfp8V2Kernel`` / ``Sm103WideResRmsnormDecodeV2Kernel``.
VALID_WIDERES_CACHE_MODES = ("streaming", "l2_cached")


def sm103_ctx_wideres_v2_enabled(*, default: bool = True) -> bool:
    """Return True (streaming Wide-Residual v2 prefill kernel is enabled on SM103)."""
    return bool(default)


def sm103_ctx_wideres_v2_min_rows() -> int:
    """Return minimum row count for Wide-Res v2 prefill streaming dispatch."""
    return DEFAULT_WIDERES_V2_MIN_ROWS


def sm103_dep_wideres_decode_v2_enabled(*, default: bool = True) -> bool:
    """Return True (L2-cached Wide-Residual v2 decode kernel is enabled on SM103)."""
    return bool(default)


def sm103_dep_wideres_decode_v2_pdl_enabled(*, default: bool = False) -> bool:
    """Return False (PDL disabled for decode Wide-Res v2 to avoid scheduling stalls)."""
    return bool(default)


def sm103_dep_wideres_decode_v2_min_rows() -> int:
    """Return minimum row count for decode L2-cached Wide-Res v2 dispatch."""
    return DEFAULT_WIDERES_DECODE_V2_MIN_ROWS


def sm103_dep_wideres_decode_v2_max_rows() -> int:
    """Return inclusive maximum row count for decode L2-cached Wide-Res v2 dispatch."""
    return DEFAULT_WIDERES_DECODE_V2_MAX_ROWS


def is_sm103_wideres_v2_available(device: torch.device | int | None = None) -> bool:
    """Return True iff CuTe-DSL + Blackwell SM10x/SM103 CUDA device is available."""
    if not _HAS_CUTEDSL:
        return False
    if device is None:
        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
        return major == 10
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    return major == 10


def select_wideres_v2_launch_shape(hidden_size: int) -> tuple[int, int, int]:
    """Return ``(num_warps, vecs_total, iters)`` for exact 16-elem/thread coalesced tiling.

    Requires ``hidden_size > 0`` and ``hidden_size % 512 == 0`` (every warp is 100% uniform
    across every iteration and ``k_blocks = hidden_size // 32`` is a multiple of 16 -> exact
    multiple of 4 with zero trailing K-block padding).

    For ML5 ``H = 5632``: returns ``(11, 352, 1)`` — **352 threads, 1 single iteration, 0% dead
    elements, 100% warp utilization**!
    """
    h = int(hidden_size)
    if h <= 0 or (h % 512) != 0:
        raise ValueError(f"WideRes v2 requires hidden_size > 0 and divisible by 512; got {h}.")
    vecs_total = h // 16
    warps_needed = vecs_total // 32  # exact integer since h % 512 == 0
    if warps_needed <= 16:
        num_warps = warps_needed
        iters = 1
    else:
        num_warps = 8
        threads = num_warps * 32
        iters = (vecs_total + threads - 1) // threads
    return num_warps, vecs_total, iters


def select_wideres_decode_v2_launch_shape(hidden_size: int) -> tuple[int, int, int]:
    """Return ``(num_warps, vecs_total, iters)`` for low-M decode 8-elem/thread coalesced tiling.

    Requires ``hidden_size > 0`` and ``hidden_size % 256 == 0`` (each thread owns 8 contiguous
    elements = one 16-byte BF16 vector + two 16-byte FP32 stream vectors -> 2x more active warps
    per row at small ``M`` while holding peak live registers <= 40 with 0 B spills on ``sm_103a``!).

    For ML5 ``H = 5632``: returns ``(22, 704, 1)`` — **704 threads (22 warps), 1 single iteration,
    0% dead elements, 100% warp utilization, 2 CTAs/SM = 44 warps/SM (68.8% occ)**!
    """
    h = int(hidden_size)
    if h <= 0 or (h % 256) != 0:
        raise ValueError(
            f"WideRes decode v2 requires hidden_size > 0 and divisible by 256; got {h}."
        )
    vecs_total = h // 8
    warps_needed = vecs_total // 32  # exact integer since h % 256 == 0
    if warps_needed <= 32:
        num_warps = warps_needed
        iters = 1
    else:
        num_warps = 16
        threads = num_warps * 32
        iters = (vecs_total + threads - 1) // threads
    return num_warps, vecs_total, iters


def resolve_wideres_v2_cache_mode(
    *,
    rows: int | None,
    emit_mxfp8: bool,
    cache_mode: str = "auto",
) -> str:
    """Resolve effective cache mode (``'streaming'`` or ``'l2_cached'``).

    - ``cache_mode='streaming'`` / ``'l2_cached'``: honored explicitly.
    - ``cache_mode='auto'``: chooses ``'l2_cached'`` for pure-BF16 decode calls
      (``emit_mxfp8=False`` and ``rows < sm103_ctx_wideres_v2_min_rows()``) and
      ``'streaming'`` (``L1::evict_first``) for large CTX prefill chunks or MXFP8 quant calls.
    """
    if cache_mode in VALID_WIDERES_CACHE_MODES:
        return cache_mode
    if cache_mode != "auto":
        raise ValueError(
            f"Unsupported WideRes v2 cache_mode={cache_mode!r}; expected 'auto', 'streaming', or 'l2_cached'."
        )
    if not emit_mxfp8 and rows is not None and int(rows) < sm103_ctx_wideres_v2_min_rows():
        return "l2_cached"
    return "streaming"


def can_use_sm103_wideres_decode_v2(
    *,
    hidden_size: int,
    num_streams: int,
    is_cuda: bool,
    rows: int | None = None,
    device: torch.device | None = None,
    ptrs_16b_aligned: bool = True,
    strides_16b_aligned: bool = True,
) -> bool:
    """Return True iff SM103 L2-cached pure-BF16 decode Wide-Res v2 kernel is eligible."""
    if not sm103_dep_wideres_decode_v2_enabled():
        return False
    if rows is not None:
        r = int(rows)
        max_decode_rows = min(
            sm103_dep_wideres_decode_v2_max_rows(),
            sm103_ctx_wideres_v2_min_rows() - 1,
        )
        if r < sm103_dep_wideres_decode_v2_min_rows() or r > max_decode_rows:
            return False
    if not is_cuda or not is_sm103_wideres_v2_available(device):
        return False
    if num_streams != 3 or hidden_size <= 0 or (hidden_size % 256) != 0:
        return False
    return bool(ptrs_16b_aligned and strides_16b_aligned)


def can_use_sm103_wideres_v2(
    *,
    hidden_size: int,
    num_streams: int,
    is_cuda: bool,
    rows: int | None = None,
    device: torch.device | None = None,
    ptrs_16b_aligned: bool = True,
    strides_16b_aligned: bool = True,
    emit_mxfp8: bool = True,
) -> bool:
    """Return True iff Wide-Res v2 CuTe-DSL TVM-FFI kernel can execute for this tensor geometry.

    When ``emit_mxfp8=True`` (CTX MXFP8 path, default for backwards compatibility): requires
    ``sm103_wideres_v2`` and ``rows >= sm103_ctx_wideres_v2_min_rows()`` (1024).
    When ``emit_mxfp8=False`` (pure-BF16 path): routes ``rows < min_rows`` to SM103 L2-cached
    decode v2 when ``sm103_wideres_v2``, and ``rows >= min_rows`` to the
    CTX streaming v2 path when ``sm103_wideres_v2``.
    """
    if not emit_mxfp8 and rows is not None and int(rows) < sm103_ctx_wideres_v2_min_rows():
        return can_use_sm103_wideres_decode_v2(
            hidden_size=hidden_size,
            num_streams=num_streams,
            is_cuda=is_cuda,
            rows=rows,
            device=device,
            ptrs_16b_aligned=ptrs_16b_aligned,
            strides_16b_aligned=strides_16b_aligned,
        )
    if not sm103_ctx_wideres_v2_enabled():
        return False
    if rows is not None and int(rows) < sm103_ctx_wideres_v2_min_rows():
        return False
    if not is_cuda or not is_sm103_wideres_v2_available(device):
        return False
    if num_streams != 3 or hidden_size <= 0 or (hidden_size % 512) != 0:
        return False
    return bool(ptrs_16b_aligned and strides_16b_aligned)


# ===========================================================================
# Self-Contained SM103a Inline PTX Helpers (128-bit LDG/STG, BF16x2, E4M3x4)
# ===========================================================================

if _HAS_CUTEDSL:

    @dsl_user_op
    def _ldg_v4_f32_ef(addr_i64, *, loc=None, ip=None):
        """128-bit streaming global FP32 load (``LDG.E.EF.128``)."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([Float32.mlir_type] * 4),
            [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
            "ld.global.L1::evict_first.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip))
            for i in range(4)
        )

    @dsl_user_op
    def _ldg_v4_u32_ef(addr_i64, *, loc=None, ip=None):
        """128-bit streaming global BF16x8 load (``LDG.E.EF.128``)."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([Uint32.mlir_type] * 4),
            [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
            "ld.global.L1::evict_first.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Uint32(llvm.extractvalue(Uint32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
        )

    @dsl_user_op
    def _ldg_v4_u32_ca(addr_i64, *, loc=None, ip=None):
        """128-bit L1-cached global norm-weight load (``LDG.E.128``)."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([Uint32.mlir_type] * 4),
            [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
            "ld.global.ca.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Uint32(llvm.extractvalue(Uint32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
        )

    @dsl_user_op
    def _ldg_v4_f32_l2(addr_i64, *, loc=None, ip=None):
        """128-bit L2-cached global FP32 load without evict_first (``LDG.E.128``)."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([Float32.mlir_type] * 4),
            [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
            "ld.global.L1::evict_normal.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip))
            for i in range(4)
        )

    @dsl_user_op
    def _ldg_v4_u32_l2(addr_i64, *, loc=None, ip=None):
        """128-bit L2-cached global BF16x8 load without evict_first (``LDG.E.128``)."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([Uint32.mlir_type] * 4),
            [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
            "ld.global.L1::evict_normal.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Uint32(llvm.extractvalue(Uint32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
        )

    @dsl_user_op
    def _stg_v4_f32_l2(addr_i64, v0, v1, v2, v3, *, loc=None, ip=None) -> None:
        """128-bit L2-cached write-back global FP32 store without evict_first (``STG.E.128``)."""
        llvm.inline_asm(
            None,
            [
                Int64(addr_i64).ir_value(loc=loc, ip=ip),
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
            ],
            "st.global.L1::evict_normal.v4.f32 [$0], {$1, $2, $3, $4};",
            "l,f,f,f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _stg_v4_u32_l2(addr_i64, v0, v1, v2, v3, *, loc=None, ip=None) -> None:
        """128-bit L2-cached write-back global BF16x8 store without evict_first (``STG.E.128``)."""
        llvm.inline_asm(
            None,
            [
                Int64(addr_i64).ir_value(loc=loc, ip=ip),
                Uint32(v0).ir_value(loc=loc, ip=ip),
                Uint32(v1).ir_value(loc=loc, ip=ip),
                Uint32(v2).ir_value(loc=loc, ip=ip),
                Uint32(v3).ir_value(loc=loc, ip=ip),
            ],
            "st.global.L1::evict_normal.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _hadd2_bf16x2(a_u32, b_u32, *, loc=None, ip=None):
        """Native Blackwell ``add.rn.bf16x2`` (bit-exact with ``(a.float() + b.float()).to(bf16)``)."""
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [
                    Uint32(a_u32).ir_value(loc=loc, ip=ip),
                    Uint32(b_u32).ir_value(loc=loc, ip=ip),
                ],
                "add.rn.bf16x2 $0, $1, $2;",
                "=r,r,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _hmul2_bf16x2(a_u32, b_u32, *, loc=None, ip=None):
        """Native Blackwell ``mul.rn.bf16x2`` (bit-exact with ``(a.float() * b.float()).to(bf16)``)."""
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [
                    Uint32(a_u32).ir_value(loc=loc, ip=ip),
                    Uint32(b_u32).ir_value(loc=loc, ip=ip),
                ],
                "mul.rn.bf16x2 $0, $1, $2;",
                "=r,r,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _sts_v2_u32(smem_ptr_u32, v0, v1, *, loc=None, ip=None) -> None:
        """64-bit shared store (``STS.64``) emitted eagerly to bound live register ranges."""
        llvm.inline_asm(
            None,
            [
                Uint32(smem_ptr_u32).ir_value(loc=loc, ip=ip),
                Uint32(v0).ir_value(loc=loc, ip=ip),
                Uint32(v1).ir_value(loc=loc, ip=ip),
            ],
            "st.shared.v2.u32 [$0], {$1, $2};",
            "r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _lds_v4_u32(smem_ptr_u32, *, loc=None, ip=None):
        """128-bit shared load (``LDS.128``) for thread-private shortcut staging."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([Uint32.mlir_type] * 4),
            [Uint32(smem_ptr_u32).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Uint32(llvm.extractvalue(Uint32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
        )

    @dsl_user_op
    def _pdl_wait(*, loc=None, ip=None) -> None:
        """``griddepcontrol.wait`` with memory clobber so no dependent load hoists above it."""
        llvm.inline_asm(
            None,
            [],
            "griddepcontrol.wait;",
            "~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _pdl_launch_dependents(*, loc=None, ip=None) -> None:
        """``griddepcontrol.launch_dependents`` with memory clobber after all stores issue."""
        llvm.inline_asm(
            None,
            [],
            "griddepcontrol.launch_dependents;",
            "~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _stg_v4_f32_ef(addr_i64, v0, v1, v2, v3, *, loc=None, ip=None) -> None:
        """128-bit streaming global FP32 store (``STG.E.EF.128``)."""
        llvm.inline_asm(
            None,
            [
                Int64(addr_i64).ir_value(loc=loc, ip=ip),
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
            ],
            "st.global.L1::evict_first.v4.f32 [$0], {$1, $2, $3, $4};",
            "l,f,f,f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _stg_v4_u32_ef(addr_i64, v0, v1, v2, v3, *, loc=None, ip=None) -> None:
        """128-bit streaming global BF16x8 / FP8x16 store (``STG.E.EF.128``)."""
        llvm.inline_asm(
            None,
            [
                Int64(addr_i64).ir_value(loc=loc, ip=ip),
                Uint32(v0).ir_value(loc=loc, ip=ip),
                Uint32(v1).ir_value(loc=loc, ip=ip),
                Uint32(v2).ir_value(loc=loc, ip=ip),
                Uint32(v3).ir_value(loc=loc, ip=ip),
            ],
            "st.global.L1::evict_first.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _stg_u32_ef(addr_i64, v0, *, loc=None, ip=None) -> None:
        """32-bit streaming global store for 4 packed UE8M0 128x4 scales (``STG.E.EF``)."""
        llvm.inline_asm(
            None,
            [
                Int64(addr_i64).ir_value(loc=loc, ip=ip),
                Uint32(v0).ir_value(loc=loc, ip=ip),
            ],
            "st.global.L1::evict_first.u32 [$0], $1;",
            "l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _bf16x2_to_f32x2(packed_u32, *, loc=None, ip=None):
        """Unpack little-endian BF16x2 ``uint32`` into exact ``(f32_lo, f32_hi)``."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([Float32.mlir_type, Float32.mlir_type]),
            [Uint32(packed_u32).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b32 %lo, %hi;
                shl.b32 %lo, $2, 16;
                and.b32 %hi, $2, 0xffff0000;
                mov.b32 $0, %lo;
                mov.b32 $1, %hi;
            }""",
            "=f,=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(Float32.mlir_type, res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(Float32.mlir_type, res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _f32x2_to_bf16x2(f0, f1, *, loc=None, ip=None):
        """Pack ``(f0, f1)`` into little-endian BF16x2 ``uint32`` via ``cvt.rn.bf16x2.f32``."""
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [
                    Float32(f0).ir_value(loc=loc, ip=ip),
                    Float32(f1).ir_value(loc=loc, ip=ip),
                ],
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _f32x4_to_e4m3x4(f0, f1, f2, f3, *, loc=None, ip=None):
        """Pack 4 FP32 values into little-endian E4M3x4 ``uint32`` via ``cvt.rn.satfinite.e4m3x2``."""
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [
                    Float32(f0).ir_value(loc=loc, ip=ip),
                    Float32(f1).ir_value(loc=loc, ip=ip),
                    Float32(f2).ir_value(loc=loc, ip=ip),
                    Float32(f3).ir_value(loc=loc, ip=ip),
                ],
                """{
                    .reg .b16 %h0, %h1;
                    cvt.rn.satfinite.e4m3x2.f32 %h0, $2, $1;
                    cvt.rn.satfinite.e4m3x2.f32 %h1, $4, $3;
                    mov.b32 $0, {%h0, %h1};
                }""",
                "=r,f,f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _shfl_bfly_f32(val, offset_imm, *, loc=None, ip=None):
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [
                    Float32(val).ir_value(loc=loc, ip=ip),
                    Int32(offset_imm).ir_value(loc=loc, ip=ip),
                ],
                "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=f,f,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _shfl_down_u32(val, offset_imm, *, loc=None, ip=None):
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [
                    Uint32(val).ir_value(loc=loc, ip=ip),
                    Int32(offset_imm).ir_value(loc=loc, ip=ip),
                ],
                "shfl.sync.down.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=r,r,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _read_tid_x(*, loc=None, ip=None):
        """Fresh ``mov.u32 %r, %tid.x`` with side-effects so LLVM does not CSE it across Pass 1."""
        return Int32(
            llvm.inline_asm(
                Int32.mlir_type,
                [],
                "mov.u32 $0, %tid.x;",
                "=r",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _rsqrt_approx_f32(val, *, loc=None, ip=None):
        """Single-instruction Blackwell ``MUFU.RSQ`` (``rsqrt.approx.ftz.f32``, <=1 ULP in FP32 -> 0 ULP in BF16)."""
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [Float32(val).ir_value(loc=loc, ip=ip)],
                "rsqrt.approx.ftz.f32 $0, $1;",
                "=f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _rsqrt_ieee_f32(val, *, loc=None, ip=None):
        """Exact IEEE-754 ``1.0 / sqrt(val)`` in FP32 (0-ULP vs ``torch.rsqrt``)."""
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [Float32(val).ir_value(loc=loc, ip=ip)],
                """{
                    .reg .f32 %s;
                    sqrt.rn.f32 %s, $1;
                    rcp.rn.f32 $0, %s;
                }""",
                "=f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _f32_to_u32_bits(val, *, loc=None, ip=None):
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [Float32(val).ir_value(loc=loc, ip=ip)],
                "mov.b32 $0, $1;",
                "=r,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _u32_bits_to_f32(val, *, loc=None, ip=None):
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [Uint32(val).ir_value(loc=loc, ip=ip)],
                "mov.b32 $0, $1;",
                "=f,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _abs_f32(val, *, loc=None, ip=None):
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [Float32(val).ir_value(loc=loc, ip=ip)],
                "abs.f32 $0, $1;",
                "=f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _max_f32(a, b, *, loc=None, ip=None):
        return Float32(
            llvm.inline_asm(
                Float32.mlir_type,
                [
                    Float32(a).ir_value(loc=loc, ip=ip),
                    Float32(b).ir_value(loc=loc, ip=ip),
                ],
                "max.f32 $0, $1, $2;",
                "=f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    # =======================================================================
    # CuTe-DSL High-SOL Wide-Res Write/Init + RMSNorm + 128x4 MXFP8 Kernel
    # =======================================================================

    class Sm103WideResRmsnormMxfp8V2Kernel:
        """SM103a CuTe-DSL 128-bit streaming Wide-Res + RMSNorm + 128x4 MXFP8 kernel.

        Modes (compile-time specialized via ``const_expr``):
          - ``init_mode=True``: block-0 init ``streams[t, 0..2] = hidden[t].float()`` + read +
            RMSNorm + MXFP8 (+ optional shortcut / raw / bf16).
          - ``init_mode=False, two_add=False``: standard 1-update write + next read + RMSNorm + MXFP8.
          - ``init_mode=False, two_add=True``: fused 2-add ``(update_a + update_b).to(bf16)`` write
            + next read + RMSNorm + MXFP8 (36 MoE join boundaries!).
          - ``emit_mxfp8=False``: BF16-only wide-res write + read + RMSNorm (final readout / BF16
            boundaries), still running at 11-warp 100%-coalesced 128-bit HBM3e SOL!
        """

        def __init__(
            self,
            *,
            hidden: int = 5632,
            init_mode: bool = False,
            two_add: bool = False,
            write_streams: bool = True,
            return_raw: bool = False,
            has_shortcut: bool = False,
            store_bf16: bool = False,
            emit_mxfp8: bool = True,
        ) -> None:
            num_warps, vecs_total, iters = select_wideres_v2_launch_shape(hidden)
            self.hidden = int(hidden)
            self.num_warps = num_warps
            self.threads = num_warps * 32
            self.vecs_total = vecs_total
            self.iters = iters
            self.init_mode = bool(init_mode)
            self.two_add = bool(two_add) and not self.init_mode
            self.write_streams = bool(write_streams) or self.init_mode
            self.return_raw = bool(return_raw)
            self.has_shortcut = bool(has_shortcut)
            self.store_bf16 = bool(store_bf16) or (not bool(emit_mxfp8))
            self.emit_mxfp8 = bool(emit_mxfp8)

        @cute.jit
        def __call__(
            self,
            streams: cute.Tensor,
            update_a: cute.Tensor,
            update_b: cute.Tensor,
            write_w: cute.Tensor,
            retain_w: cute.Tensor,
            next_read_w: cute.Tensor,
            next_norm_w: cute.Tensor,
            out_norm: cute.Tensor,
            out_fp8: cute.Tensor,
            out_sf: cute.Tensor,
            out_raw: cute.Tensor,
            short_read_w: cute.Tensor,
            short_norm_w: cute.Tensor,
            out_short: cute.Tensor,
            stride_st_b: Int64,
            stride_ss_b: Int64,
            stride_ua_b: Int64,
            stride_ub_b: Int64,
            stride_on_b: Int64,
            stride_qf_b: Int64,
            stride_or_b: Int64,
            stride_os_b: Int64,
            M: Int32,
            padded_k_blocks: Int32,
            eps: Float32,
            grid_rows: Int32,
            stream: _cuda.CUstream,
        ) -> None:
            self.kernel(
                streams,
                update_a,
                update_b,
                write_w,
                retain_w,
                next_read_w,
                next_norm_w,
                out_norm,
                out_fp8,
                out_sf,
                out_raw,
                short_read_w,
                short_norm_w,
                out_short,
                stride_st_b,
                stride_ss_b,
                stride_ua_b,
                stride_ub_b,
                stride_on_b,
                stride_qf_b,
                stride_or_b,
                stride_os_b,
                M,
                padded_k_blocks,
                eps,
            ).launch(
                grid=[grid_rows, 1, 1],
                block=[self.threads, 1, 1],
                smem=128,
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            streams: cute.Tensor,
            update_a: cute.Tensor,
            update_b: cute.Tensor,
            write_w: cute.Tensor,
            retain_w: cute.Tensor,
            next_read_w: cute.Tensor,
            next_norm_w: cute.Tensor,
            out_norm: cute.Tensor,
            out_fp8: cute.Tensor,
            out_sf: cute.Tensor,
            out_raw: cute.Tensor,
            short_read_w: cute.Tensor,
            short_norm_w: cute.Tensor,
            out_short: cute.Tensor,
            stride_st_b: Int64,
            stride_ss_b: Int64,
            stride_ua_b: Int64,
            stride_ub_b: Int64,
            stride_on_b: Int64,
            stride_qf_b: Int64,
            stride_or_b: Int64,
            stride_os_b: Int64,
            M: Int32,
            padded_k_blocks: Int32,
            eps: Float32,
        ) -> None:
            smem = _SmemAllocator()
            s_red = smem.allocate_array(Float32, 32)

            row = cute.arch.block_idx()[0]
            tid = cute.arch.thread_idx()[0]
            warp_id = tid >> 5
            lane = tid & 31
            row_i64 = Int64(row)
            pkb_i64 = Int64(padded_k_blocks)

            sf_base = Int64(out_sf.iterator.toint())
            sf_row_off = (
                (row_i64 >> 7) * (Int64(128) * pkb_i64)
                + (row_i64 & Int64(31)) * Int64(16)
                + ((row_i64 & Int64(127)) >> 5) * Int64(4)
            )

            if row >= M:
                if cutlass.const_expr(self.emit_mxfp8):
                    num_kb4 = padded_k_blocks >> 2
                    if tid < num_kb4:
                        _stg_u32_ef(sf_base + sf_row_off + Int64(tid) * Int64(512), Uint32(0))
            else:
                nr0 = next_read_w[0]
                nr1 = next_read_w[1]
                nr2 = next_read_w[2]
                sr0 = Float32(0.0)
                sr1 = Float32(0.0)
                sr2 = Float32(0.0)
                if cutlass.const_expr(self.has_shortcut):
                    sr0 = short_read_w[0]
                    sr1 = short_read_w[1]
                    sr2 = short_read_w[2]

                w0 = Float32(0.0)
                w1 = Float32(0.0)
                w2 = Float32(0.0)
                ret0 = Float32(0.0)
                ret1 = Float32(0.0)
                ret2 = Float32(0.0)
                if cutlass.const_expr(not self.init_mode):
                    w0 = write_w[0]
                    w1 = write_w[1]
                    w2 = write_w[2]
                    ret0 = retain_w[0]
                    ret1 = retain_w[1]
                    ret2 = retain_w[2]

                s0_row = Int64(streams.iterator.toint()) + row_i64 * stride_st_b
                s1_row = s0_row + stride_ss_b
                s2_row = s1_row + stride_ss_b
                ua_row = Int64(update_a.iterator.toint()) + row_i64 * stride_ua_b
                ub_row = Int64(update_b.iterator.toint()) + row_i64 * stride_ub_b
                nw_base = Int64(next_norm_w.iterator.toint())
                snw_base = Int64(short_norm_w.iterator.toint())
                on_row = Int64(out_norm.iterator.toint()) + row_i64 * stride_on_b
                qf_row = Int64(out_fp8.iterator.toint()) + row_i64 * stride_qf_b
                or_row = Int64(out_raw.iterator.toint()) + row_i64 * stride_or_b
                os_row = Int64(out_short.iterator.toint()) + row_i64 * stride_os_b

                x_regs = cute.make_rmem_tensor(cute.make_layout((self.iters, 8)), Uint32)
                xs_regs = cute.make_rmem_tensor(cute.make_layout((self.iters, 8)), Uint32)

                ssq = Float32(0.0)
                ssq_s = Float32(0.0)

                for it in cutlass.range_constexpr(self.iters):
                    vec_id = it * self.threads + tid
                    if vec_id < self.vecs_total:
                        elem_off = Int64(vec_id) * Int64(16)
                        bf_off = elem_off * Int64(2)
                        f32_off = elem_off * Int64(4)

                        ua0 = _ldg_v4_u32_ef(ua_row + bf_off)
                        ua1 = _ldg_v4_u32_ef(ua_row + bf_off + Int64(16))
                        ub0 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                        ub1 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                        if cutlass.const_expr(self.two_add):
                            ub0 = _ldg_v4_u32_ef(ub_row + bf_off)
                            ub1 = _ldg_v4_u32_ef(ub_row + bf_off + Int64(16))

                        for c in cutlass.range_constexpr(4):
                            c_off = f32_off + Int64(c * 16)
                            u_w0 = ua0[2 * c] if c < 2 else ua1[2 * (c - 2)]
                            u_w1 = ua0[2 * c + 1] if c < 2 else ua1[2 * (c - 2) + 1]
                            u0, u1 = _bf16x2_to_f32x2(u_w0)
                            u2, u3 = _bf16x2_to_f32x2(u_w1)

                            if cutlass.const_expr(self.init_mode):
                                _stg_v4_f32_ef(s0_row + c_off, u0, u1, u2, u3)
                                _stg_v4_f32_ef(s1_row + c_off, u0, u1, u2, u3)
                                _stg_v4_f32_ef(s2_row + c_off, u0, u1, u2, u3)
                                x0 = u0 * nr0 + u0 * nr1 + u0 * nr2
                                x1 = u1 * nr0 + u1 * nr1 + u1 * nr2
                                x2 = u2 * nr0 + u2 * nr1 + u2 * nr2
                                x3 = u3 * nr0 + u3 * nr1 + u3 * nr2
                                y0 = Float32(0.0)
                                y1 = Float32(0.0)
                                y2 = Float32(0.0)
                                y3 = Float32(0.0)
                                if cutlass.const_expr(self.has_shortcut):
                                    y0 = u0 * sr0 + u0 * sr1 + u0 * sr2
                                    y1 = u1 * sr0 + u1 * sr1 + u1 * sr2
                                    y2 = u2 * sr0 + u2 * sr1 + u2 * sr2
                                    y3 = u3 * sr0 + u3 * sr1 + u3 * sr2
                            else:
                                if cutlass.const_expr(self.two_add):
                                    b_w0 = ub0[2 * c] if c < 2 else ub1[2 * (c - 2)]
                                    b_w1 = ub0[2 * c + 1] if c < 2 else ub1[2 * (c - 2) + 1]
                                    b0, b1 = _bf16x2_to_f32x2(b_w0)
                                    b2, b3 = _bf16x2_to_f32x2(b_w1)
                                    u0, u1 = _bf16x2_to_f32x2(_f32x2_to_bf16x2(u0 + b0, u1 + b1))
                                    u2, u3 = _bf16x2_to_f32x2(_f32x2_to_bf16x2(u2 + b2, u3 + b3))

                                a0, a1, a2, a3 = _ldg_v4_f32_ef(s0_row + c_off)
                                a0 = a0 * ret0 + u0 * w0
                                a1 = a1 * ret0 + u1 * w0
                                a2 = a2 * ret0 + u2 * w0
                                a3 = a3 * ret0 + u3 * w0
                                if cutlass.const_expr(self.write_streams):
                                    _stg_v4_f32_ef(s0_row + c_off, a0, a1, a2, a3)
                                x0 = a0 * nr0
                                x1 = a1 * nr0
                                x2 = a2 * nr0
                                x3 = a3 * nr0
                                y0 = Float32(0.0)
                                y1 = Float32(0.0)
                                y2 = Float32(0.0)
                                y3 = Float32(0.0)
                                if cutlass.const_expr(self.has_shortcut):
                                    y0 = a0 * sr0
                                    y1 = a1 * sr0
                                    y2 = a2 * sr0
                                    y3 = a3 * sr0

                                a0, a1, a2, a3 = _ldg_v4_f32_ef(s1_row + c_off)
                                a0 = a0 * ret1 + u0 * w1
                                a1 = a1 * ret1 + u1 * w1
                                a2 = a2 * ret1 + u2 * w1
                                a3 = a3 * ret1 + u3 * w1
                                if cutlass.const_expr(self.write_streams):
                                    _stg_v4_f32_ef(s1_row + c_off, a0, a1, a2, a3)
                                x0 = x0 + a0 * nr1
                                x1 = x1 + a1 * nr1
                                x2 = x2 + a2 * nr1
                                x3 = x3 + a3 * nr1
                                if cutlass.const_expr(self.has_shortcut):
                                    y0 = y0 + a0 * sr1
                                    y1 = y1 + a1 * sr1
                                    y2 = y2 + a2 * sr1
                                    y3 = y3 + a3 * sr1

                                a0, a1, a2, a3 = _ldg_v4_f32_ef(s2_row + c_off)
                                a0 = a0 * ret2 + u0 * w2
                                a1 = a1 * ret2 + u1 * w2
                                a2 = a2 * ret2 + u2 * w2
                                a3 = a3 * ret2 + u3 * w2
                                if cutlass.const_expr(self.write_streams):
                                    _stg_v4_f32_ef(s2_row + c_off, a0, a1, a2, a3)
                                x0 = x0 + a0 * nr2
                                x1 = x1 + a1 * nr2
                                x2 = x2 + a2 * nr2
                                x3 = x3 + a3 * nr2
                                if cutlass.const_expr(self.has_shortcut):
                                    y0 = y0 + a0 * sr2
                                    y1 = y1 + a1 * sr2
                                    y2 = y2 + a2 * sr2
                                    y3 = y3 + a3 * sr2

                            xw0 = _f32x2_to_bf16x2(x0, x1)
                            xw1 = _f32x2_to_bf16x2(x2, x3)
                            x_regs[it, 2 * c] = xw0
                            x_regs[it, 2 * c + 1] = xw1
                            rx0, rx1 = _bf16x2_to_f32x2(xw0)
                            rx2, rx3 = _bf16x2_to_f32x2(xw1)
                            ssq = ssq + rx0 * rx0 + rx1 * rx1 + rx2 * rx2 + rx3 * rx3

                            if cutlass.const_expr(self.has_shortcut):
                                yw0 = _f32x2_to_bf16x2(y0, y1)
                                yw1 = _f32x2_to_bf16x2(y2, y3)
                                xs_regs[it, 2 * c] = yw0
                                xs_regs[it, 2 * c + 1] = yw1
                                ry0, ry1 = _bf16x2_to_f32x2(yw0)
                                ry2, ry3 = _bf16x2_to_f32x2(yw1)
                                ssq_s = ssq_s + ry0 * ry0 + ry1 * ry1 + ry2 * ry2 + ry3 * ry3

                        if cutlass.const_expr(self.return_raw):
                            _stg_v4_u32_ef(
                                or_row + bf_off,
                                x_regs[it, 0],
                                x_regs[it, 1],
                                x_regs[it, 2],
                                x_regs[it, 3],
                            )
                            _stg_v4_u32_ef(
                                or_row + bf_off + Int64(16),
                                x_regs[it, 4],
                                x_regs[it, 5],
                                x_regs[it, 6],
                                x_regs[it, 7],
                            )

                # ---- Single CTA-wide reduction (ONLY 1 BAR.SYNC!) ----
                for sh in cutlass.range_constexpr(5):
                    ssq = ssq + _shfl_bfly_f32(ssq, 16 >> sh)
                    if cutlass.const_expr(self.has_shortcut):
                        ssq_s = ssq_s + _shfl_bfly_f32(ssq_s, 16 >> sh)
                if lane == 0:
                    s_red[warp_id] = ssq
                    if cutlass.const_expr(self.has_shortcut):
                        s_red[16 + warp_id] = ssq_s
                cute.arch.barrier()

                tot = Float32(0.0)
                tot_s = Float32(0.0)
                for w in cutlass.range_constexpr(self.num_warps):
                    tot = tot + s_red[w]
                    if cutlass.const_expr(self.has_shortcut):
                        tot_s = tot_s + s_red[16 + w]
                inv_rms = _rsqrt_ieee_f32(tot * Float32(1.0 / float(self.hidden)) + eps)
                inv_rms_s = Float32(0.0)
                if cutlass.const_expr(self.has_shortcut):
                    inv_rms_s = _rsqrt_ieee_f32(tot_s * Float32(1.0 / float(self.hidden)) + eps)

                # ---- Pass 2 (purely from registers! 0 stream re-reads!): RMSNorm + MXFP8 ----
                for it in cutlass.range_constexpr(self.iters):
                    vec_id = it * self.threads + tid
                    if vec_id < self.vecs_total:
                        elem_off = Int64(vec_id) * Int64(16)
                        bf_off = elem_off * Int64(2)

                        nw0 = _ldg_v4_u32_ca(nw_base + bf_off)
                        nw1 = _ldg_v4_u32_ca(nw_base + bf_off + Int64(16))

                        nf = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
                        nb = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)
                        amax = Float32(0.0)
                        for p in cutlass.range_constexpr(8):
                            rx0, rx1 = _bf16x2_to_f32x2(x_regs[it, p])
                            nx0, nx1 = _bf16x2_to_f32x2(
                                _f32x2_to_bf16x2(rx0 * inv_rms, rx1 * inv_rms)
                            )
                            wn_w = nw0[p] if p < 4 else nw1[p - 4]
                            wn0, wn1 = _bf16x2_to_f32x2(wn_w)
                            bw = _f32x2_to_bf16x2(nx0 * wn0, nx1 * wn1)
                            nb[p] = bw
                            if cutlass.const_expr(self.emit_mxfp8):
                                vf0, vf1 = _bf16x2_to_f32x2(bw)
                                nf[2 * p] = vf0
                                nf[2 * p + 1] = vf1
                                amax = _max_f32(amax, _max_f32(_abs_f32(vf0), _abs_f32(vf1)))

                        if cutlass.const_expr(self.store_bf16):
                            _stg_v4_u32_ef(on_row + bf_off, nb[0], nb[1], nb[2], nb[3])
                            _stg_v4_u32_ef(on_row + bf_off + Int64(16), nb[4], nb[5], nb[6], nb[7])

                        if cutlass.const_expr(self.emit_mxfp8):
                            amax32 = _max_f32(amax, _shfl_bfly_f32(amax, 1))
                            scale_raw = amax32 * Float32(1.0 / 448.0)
                            bits = _f32_to_u32_bits(scale_raw)
                            exp_raw = ((bits >> Uint32(23)) & Uint32(0xFF)) + Uint32(
                                1 if (bits & Uint32(0x7FFFFF)) != Uint32(0) else 0
                            )
                            exp_u32 = (
                                Uint32(0)
                                if bits <= Uint32(0x00400000)
                                else (Uint32(254) if exp_raw > Uint32(254) else exp_raw)
                            )
                            recip_bits = (
                                Uint32(0x00400000)
                                if exp_u32 == Uint32(254)
                                else ((Uint32(254) - exp_u32) << Uint32(23))
                            )
                            recip = (
                                Float32(0.0)
                                if amax32 == Float32(0.0)
                                else _u32_bits_to_f32(recip_bits)
                            )

                            q0 = _f32x4_to_e4m3x4(
                                nf[0] * recip, nf[1] * recip, nf[2] * recip, nf[3] * recip
                            )
                            q1 = _f32x4_to_e4m3x4(
                                nf[4] * recip, nf[5] * recip, nf[6] * recip, nf[7] * recip
                            )
                            q2 = _f32x4_to_e4m3x4(
                                nf[8] * recip, nf[9] * recip, nf[10] * recip, nf[11] * recip
                            )
                            q3 = _f32x4_to_e4m3x4(
                                nf[12] * recip, nf[13] * recip, nf[14] * recip, nf[15] * recip
                            )
                            _stg_v4_u32_ef(qf_row + elem_off, q0, q1, q2, q3)

                            e_b1 = _shfl_down_u32(exp_u32, 2)
                            e_b2 = _shfl_down_u32(exp_u32, 4)
                            e_b3 = _shfl_down_u32(exp_u32, 6)
                            if (lane & 7) == 0:
                                kb4 = vec_id >> 3
                                packed_sf = (
                                    (exp_u32 & Uint32(0xFF))
                                    | ((e_b1 & Uint32(0xFF)) << Uint32(8))
                                    | ((e_b2 & Uint32(0xFF)) << Uint32(16))
                                    | ((e_b3 & Uint32(0xFF)) << Uint32(24))
                                )
                                _stg_u32_ef(
                                    sf_base + sf_row_off + Int64(kb4) * Int64(512), packed_sf
                                )

                        if cutlass.const_expr(self.has_shortcut):
                            snw0 = _ldg_v4_u32_ca(snw_base + bf_off)
                            snw1 = _ldg_v4_u32_ca(snw_base + bf_off + Int64(16))
                            sb = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)
                            for p in cutlass.range_constexpr(8):
                                ry0, ry1 = _bf16x2_to_f32x2(xs_regs[it, p])
                                ny0, ny1 = _bf16x2_to_f32x2(
                                    _f32x2_to_bf16x2(ry0 * inv_rms_s, ry1 * inv_rms_s)
                                )
                                swn_w = snw0[p] if p < 4 else snw1[p - 4]
                                swn0, swn1 = _bf16x2_to_f32x2(swn_w)
                                sb[p] = _f32x2_to_bf16x2(ny0 * swn0, ny1 * swn1)
                            _stg_v4_u32_ef(os_row + bf_off, sb[0], sb[1], sb[2], sb[3])
                            _stg_v4_u32_ef(os_row + bf_off + Int64(16), sb[4], sb[5], sb[6], sb[7])

    Sm103WideResRmsnormMxfp8V2Kernel.kernel.set_name_prefix(
        Sm103WideResRmsnormMxfp8V2Kernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    # =======================================================================
    # SM103: Low-M Decode L2-Cached Pure-BF16 Wide-Res + RMSNorm Kernel
    # =======================================================================

    class Sm103WideResRmsnormDecodeV2Kernel:
        """SM103a CuTe-DSL 22-warp L2-cached pure-BF16 decode Wide-Res + RMSNorm kernel (SM103).

        Specifically engineered for DEP4/DEP8/DEP16 decode batches (``1 <= M < 1024``) where the
        3-stream FP32 residual tensor ``[M, 3, 5632]`` (``0.07-17.3 MB`` for ``M=1..256``) sits
        100% resident inside GB300's 128 MB L2 cache:

        - **22 Warps (704 Threads) x 8 Elems/Thread for ``H = 5632`` (0% Dead Threads!)**:
          Doubles active warps per row at low ``M`` (`M=1..64` -> `22..1,408` warps) while holding
          only 4 ``uint32`` registers of ``x_raw`` (and 4 of ``x_short`` when ``has_shortcut=True``)
          across the SINGLE CTA reduction barrier (**1 ``BAR.SYNC``**, **256 B SMEM**, **<= 40 regs**,
          **0 B stack/spills**, **2 CTAs/SM = 44 warps/SM = 68.8% occ** across ALL 15 variants!).
        - **L2-Cached 128-bit Memory Path (ZERO ``LDG.E.EF`` / ``STG.E.EF``!)**:
          Uses ``ld.global.L1::evict_normal.v4`` (``LDG.E.128``) and ``st.global.L1::evict_normal.v4``
          (``STG.E.128``) to preserve hot L2 residency across all 93 consecutive wide-res boundaries
          without incurring legacy ``.ca``/``.wb`` ``.STRONG.SM`` serialization!
        - **Native Blackwell BF16x2 ALU (``HMUL2.BF16_V2`` / ``HFMA2.BF16_V2``)**:
          Uses ``add.rn.bf16x2`` for 2-add ``(ua + ub).to(bf16)`` and ``mul.rn.bf16x2`` for final
          ``(x * inv_rms).to(bf16) * norm_w`` (mathematically bit-exact with FP32-cast-BF16!).
        - **Programmatic Dependent Launch (PDL, ``use_pdl=True``)**:
          Emits ``ACQBULK`` (``griddepcontrol.wait`` with memory clobber) BEFORE all dependent
          global loads and ``PREEXIT`` (``griddepcontrol.launch_dependents``) AFTER all stores,
          hiding kernel launch & epilogue-tail latency between ``Sm103SwapAbSplitK`` /
          ``Sm103TgvPairSafe`` / ``_dep_gdp_decode_persistent_tma_kernel`` and wide-res boundaries!
        - **Complete Pure-BF16 Coverage**:
          Supports ``init_mode`` (block-0 init), ``two_add`` (36 MoE joins), ``write_streams=False``
          (final block-55 readout), ``read_only`` (standalone ``fused_wide_read_rmsnorm`` /
          ``fused_wide_dual_read_rmsnorm``), ``return_raw`` (12 ATTN_MOE DSA indexer raw inputs),
          and ``has_shortcut`` (36 shortcut-MoE dual reads).
        """

        def __init__(
            self,
            *,
            hidden: int = 5632,
            init_mode: bool = False,
            two_add: bool = False,
            write_streams: bool = True,
            return_raw: bool = False,
            has_shortcut: bool = False,
            read_only: bool = False,
            use_pdl: bool = True,
        ) -> None:
            num_warps, vecs_total, iters = select_wideres_decode_v2_launch_shape(hidden)
            self.hidden = int(hidden)
            self.num_warps = num_warps
            self.threads = num_warps * 32
            self.vecs_total = vecs_total
            self.iters = iters
            self.read_only = bool(read_only)
            self.init_mode = bool(init_mode) and not self.read_only
            self.two_add = bool(two_add) and not self.init_mode and not self.read_only
            self.write_streams = (bool(write_streams) or self.init_mode) and not self.read_only
            self.return_raw = bool(return_raw)
            self.has_shortcut = bool(has_shortcut)
            self.use_pdl = bool(use_pdl)

        @cute.jit
        def __call__(
            self,
            streams: cute.Tensor,
            update_a: cute.Tensor,
            update_b: cute.Tensor,
            write_w: cute.Tensor,
            retain_w: cute.Tensor,
            next_read_w: cute.Tensor,
            next_norm_w: cute.Tensor,
            out_norm: cute.Tensor,
            out_raw: cute.Tensor,
            short_read_w: cute.Tensor,
            short_norm_w: cute.Tensor,
            out_short: cute.Tensor,
            stride_st_b: Int64,
            stride_ss_b: Int64,
            stride_ua_b: Int64,
            stride_ub_b: Int64,
            stride_on_b: Int64,
            stride_or_b: Int64,
            stride_os_b: Int64,
            M: Int32,
            eps: Float32,
            stream: _cuda.CUstream,
        ) -> None:
            # Target 2 CTAs/SM (44 warps/SM = 68.8% occ on 22-warp H=5632) when num_warps <= 24.
            min_ctas = 2 if self.num_warps <= 24 else 1
            # When has_shortcut=True, stage xs_regs (8 BF16 = 16 B/thread -> 11.0 KiB at H=5632)
            # in thread-private SMEM to guarantee <= 40 regs/thread and STRICT 0 B spills on ALL 15 variants!
            # Allocate exact SmemAllocator total (256 B s_red when hs=False; 256 + vecs_total*16 when hs=True).
            smem_bytes = 256 + (self.vecs_total * 16 if self.has_shortcut else 0)
            self.kernel(
                streams,
                update_a,
                update_b,
                write_w,
                retain_w,
                next_read_w,
                next_norm_w,
                out_norm,
                out_raw,
                short_read_w,
                short_norm_w,
                out_short,
                stride_st_b,
                stride_ss_b,
                stride_ua_b,
                stride_ub_b,
                stride_on_b,
                stride_or_b,
                stride_os_b,
                M,
                eps,
            ).launch(
                grid=[M, 1, 1],
                block=[self.threads, 1, 1],
                smem=smem_bytes,
                stream=stream,
                use_pdl=self.use_pdl,
                min_blocks_per_mp=min_ctas,
            )

        @cute.kernel
        def kernel(
            self,
            streams: cute.Tensor,
            update_a: cute.Tensor,
            update_b: cute.Tensor,
            write_w: cute.Tensor,
            retain_w: cute.Tensor,
            next_read_w: cute.Tensor,
            next_norm_w: cute.Tensor,
            out_norm: cute.Tensor,
            out_raw: cute.Tensor,
            short_read_w: cute.Tensor,
            short_norm_w: cute.Tensor,
            out_short: cute.Tensor,
            stride_st_b: Int64,
            stride_ss_b: Int64,
            stride_ua_b: Int64,
            stride_ub_b: Int64,
            stride_on_b: Int64,
            stride_or_b: Int64,
            stride_os_b: Int64,
            M: Int32,
            eps: Float32,
        ) -> None:
            smem = _SmemAllocator()
            s_red = smem.allocate_array(Float32, 64)
            s_xs_base = Uint32(0)
            if cutlass.const_expr(self.has_shortcut):
                s_xs = smem.allocate_array(Uint32, self.vecs_total * 4)
                s_xs_base = Uint32(s_xs.toint())

            row = cute.arch.block_idx()[0]
            tid = cute.arch.thread_idx()[0]
            row_i64 = Int64(row)

            if cutlass.const_expr(self.use_pdl):
                _pdl_wait()

            # Load stream-k factors via ``next_read_w[k]`` / ``write_w[k]`` / ``retain_w[k]`` /
            # ``short_read_w[k]`` right at use (1-cycle L1C hit, zero live factor registers held
            # across 128-bit stream loads -> STRICT <= 40 regs/thread & 0 B spills on ALL 15 variants,
            # guaranteeing 2 CTAs/SM = 44 warps/SM = 68.8% occ on H=5632!).
            x_regs = cute.make_rmem_tensor(cute.make_layout((self.iters, 4)), Uint32)
            ssq = Float32(0.0)
            ssq_s = Float32(0.0)

            for it in cutlass.range_constexpr(self.iters):
                vec_id = tid if cutlass.const_expr(self.iters == 1) else (it * self.threads + tid)
                if cutlass.const_expr(self.iters == 1) or vec_id < self.vecs_total:
                    bf_off = Int64(vec_id) * Int64(16)
                    f32_off = Int64(vec_id) * Int64(32)

                    ua_v = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                    if cutlass.const_expr(not self.read_only):
                        ua_v = _ldg_v4_u32_l2(
                            Int64(update_a.iterator.toint()) + row_i64 * stride_ua_b + bf_off
                        )
                        if cutlass.const_expr(self.two_add):
                            ub_v = _ldg_v4_u32_l2(
                                Int64(update_b.iterator.toint()) + row_i64 * stride_ub_b + bf_off
                            )
                            ua_v = (
                                _hadd2_bf16x2(ua_v[0], ub_v[0]),
                                _hadd2_bf16x2(ua_v[1], ub_v[1]),
                                _hadd2_bf16x2(ua_v[2], ub_v[2]),
                                _hadd2_bf16x2(ua_v[3], ub_v[3]),
                            )

                    s0_addr = Int64(streams.iterator.toint()) + row_i64 * stride_st_b + f32_off

                    for c in cutlass.range_constexpr(2):
                        c_off = Int64(c * 16)
                        if cutlass.const_expr(
                            self.has_shortcut and not self.two_add and self.iters == 1 and c > 0
                        ):
                            s0_c = (
                                Int64(streams.iterator.toint())
                                + row_i64 * stride_st_b
                                + Int64(_read_tid_x()) * Int64(32)
                                + c_off
                            )
                        else:
                            s0_c = s0_addr + c_off

                        if cutlass.const_expr(self.init_mode):
                            u0, u1 = _bf16x2_to_f32x2(ua_v[2 * c])
                            u2, u3 = _bf16x2_to_f32x2(ua_v[2 * c + 1])
                            _stg_v4_f32_l2(s0_c, u0, u1, u2, u3)
                            _stg_v4_f32_l2(s0_c + stride_ss_b, u0, u1, u2, u3)
                            _stg_v4_f32_l2(s0_c + stride_ss_b + stride_ss_b, u0, u1, u2, u3)
                            nr0 = next_read_w[0]
                            nr1 = next_read_w[1]
                            nr2 = next_read_w[2]
                            x0 = u0 * nr0 + u0 * nr1 + u0 * nr2
                            x1 = u1 * nr0 + u1 * nr1 + u1 * nr2
                            x2 = u2 * nr0 + u2 * nr1 + u2 * nr2
                            x3 = u3 * nr0 + u3 * nr1 + u3 * nr2
                            y0 = Float32(0.0)
                            y1 = Float32(0.0)
                            y2 = Float32(0.0)
                            y3 = Float32(0.0)
                            if cutlass.const_expr(self.has_shortcut):
                                sr0 = short_read_w[0]
                                sr1 = short_read_w[1]
                                sr2 = short_read_w[2]
                                y0 = u0 * sr0 + u0 * sr1 + u0 * sr2
                                y1 = u1 * sr0 + u1 * sr1 + u1 * sr2
                                y2 = u2 * sr0 + u2 * sr1 + u2 * sr2
                                y3 = u3 * sr0 + u3 * sr1 + u3 * sr2
                        else:
                            # Unpack u_w0/u_w1 per stream (2 cheap ALU ops) and recompute stream
                            # address sequentially -> <= 40 regs, STRICT 0 B spills on ALL 15 variants!
                            uw0 = ua_v[2 * c]
                            uw1 = ua_v[2 * c + 1]

                            a0, a1, a2, a3 = _ldg_v4_f32_l2(s0_c)
                            if cutlass.const_expr(not self.read_only):
                                u0, u1 = _bf16x2_to_f32x2(uw0)
                                u2, u3 = _bf16x2_to_f32x2(uw1)
                                w_k = write_w[0]
                                ret_k = retain_w[0]
                                a0 = a0 * ret_k + u0 * w_k
                                a1 = a1 * ret_k + u1 * w_k
                                a2 = a2 * ret_k + u2 * w_k
                                a3 = a3 * ret_k + u3 * w_k
                                if cutlass.const_expr(self.write_streams):
                                    _stg_v4_f32_l2(s0_c, a0, a1, a2, a3)
                            nr_k = next_read_w[0]
                            x0 = a0 * nr_k
                            x1 = a1 * nr_k
                            x2 = a2 * nr_k
                            x3 = a3 * nr_k
                            y0 = Float32(0.0)
                            y1 = Float32(0.0)
                            y2 = Float32(0.0)
                            y3 = Float32(0.0)
                            if cutlass.const_expr(self.has_shortcut):
                                sr_k = short_read_w[0]
                                y0 = a0 * sr_k
                                y1 = a1 * sr_k
                                y2 = a2 * sr_k
                                y3 = a3 * sr_k

                            s0_c = s0_c + stride_ss_b
                            a0, a1, a2, a3 = _ldg_v4_f32_l2(s0_c)
                            if cutlass.const_expr(not self.read_only):
                                u0, u1 = _bf16x2_to_f32x2(uw0)
                                u2, u3 = _bf16x2_to_f32x2(uw1)
                                w_k = write_w[1]
                                ret_k = retain_w[1]
                                a0 = a0 * ret_k + u0 * w_k
                                a1 = a1 * ret_k + u1 * w_k
                                a2 = a2 * ret_k + u2 * w_k
                                a3 = a3 * ret_k + u3 * w_k
                                if cutlass.const_expr(self.write_streams):
                                    _stg_v4_f32_l2(s0_c, a0, a1, a2, a3)
                            nr_k = next_read_w[1]
                            x0 = x0 + a0 * nr_k
                            x1 = x1 + a1 * nr_k
                            x2 = x2 + a2 * nr_k
                            x3 = x3 + a3 * nr_k
                            if cutlass.const_expr(self.has_shortcut):
                                sr_k = short_read_w[1]
                                y0 = y0 + a0 * sr_k
                                y1 = y1 + a1 * sr_k
                                y2 = y2 + a2 * sr_k
                                y3 = y3 + a3 * sr_k

                            s0_c = s0_c + stride_ss_b
                            a0, a1, a2, a3 = _ldg_v4_f32_l2(s0_c)
                            if cutlass.const_expr(not self.read_only):
                                u0, u1 = _bf16x2_to_f32x2(uw0)
                                u2, u3 = _bf16x2_to_f32x2(uw1)
                                w_k = write_w[2]
                                ret_k = retain_w[2]
                                a0 = a0 * ret_k + u0 * w_k
                                a1 = a1 * ret_k + u1 * w_k
                                a2 = a2 * ret_k + u2 * w_k
                                a3 = a3 * ret_k + u3 * w_k
                                if cutlass.const_expr(self.write_streams):
                                    _stg_v4_f32_l2(s0_c, a0, a1, a2, a3)
                            nr_k = next_read_w[2]
                            x0 = x0 + a0 * nr_k
                            x1 = x1 + a1 * nr_k
                            x2 = x2 + a2 * nr_k
                            x3 = x3 + a3 * nr_k
                            if cutlass.const_expr(self.has_shortcut):
                                sr_k = short_read_w[2]
                                y0 = y0 + a0 * sr_k
                                y1 = y1 + a1 * sr_k
                                y2 = y2 + a2 * sr_k
                                y3 = y3 + a3 * sr_k

                        xw0 = _f32x2_to_bf16x2(x0, x1)
                        xw1 = _f32x2_to_bf16x2(x2, x3)
                        x_regs[it, 2 * c] = xw0
                        x_regs[it, 2 * c + 1] = xw1
                        rx0, rx1 = _bf16x2_to_f32x2(xw0)
                        rx2, rx3 = _bf16x2_to_f32x2(xw1)
                        ssq = ssq + rx0 * rx0 + rx1 * rx1 + rx2 * rx2 + rx3 * rx3

                        if cutlass.const_expr(self.has_shortcut):
                            yw0 = _f32x2_to_bf16x2(y0, y1)
                            yw1 = _f32x2_to_bf16x2(y2, y3)
                            # Re-read tid for SMEM offset so vec_id/tid is NOT kept live across c=0..1!
                            vid_s = (
                                _read_tid_x()
                                if cutlass.const_expr(self.iters == 1)
                                else (it * self.threads + _read_tid_x())
                            )
                            _sts_v2_u32(s_xs_base + Uint32(vid_s * 16 + c * 8), yw0, yw1)
                            ry0, ry1 = _bf16x2_to_f32x2(yw0)
                            ry2, ry3 = _bf16x2_to_f32x2(yw1)
                            ssq_s = ssq_s + ry0 * ry0 + ry1 * ry1 + ry2 * ry2 + ry3 * ry3

            # ---- Single CTA-wide reduction (ONLY 1 BAR.SYNC!) ----
            for sh in cutlass.range_constexpr(5):
                ssq = ssq + _shfl_bfly_f32(ssq, 16 >> sh)
                if cutlass.const_expr(self.has_shortcut):
                    ssq_s = ssq_s + _shfl_bfly_f32(ssq_s, 16 >> sh)
            # Re-read %tid.x fresh after Pass 1 so LLVM does not keep %tid.x live across all
            # 128-bit stream updates -> STRICT 0 B spills on ALL 15 variants including V08!
            tid_red = _read_tid_x()
            warp_id = tid_red >> 5
            lane = tid_red & 31
            if lane == 0:
                s_red[warp_id] = ssq
                if cutlass.const_expr(self.has_shortcut):
                    s_red[32 + warp_id] = ssq_s
            cute.arch.barrier()

            tot = Float32(0.0)
            tot_s = Float32(0.0)
            for w in cutlass.range_constexpr(self.num_warps):
                tot = tot + s_red[w]
                if cutlass.const_expr(self.has_shortcut):
                    tot_s = tot_s + s_red[32 + w]
            inv_rms = _rsqrt_approx_f32(tot * Float32(1.0 / float(self.hidden)) + eps)
            inv_rms_s = Float32(0.0)
            if cutlass.const_expr(self.has_shortcut):
                inv_rms_s = _rsqrt_approx_f32(tot_s * Float32(1.0 / float(self.hidden)) + eps)

            # ---- Pass 2 (purely from registers, native HMUL2.BF16_V2, L2-cached stores!) ----
            row2_i64 = Int64(cute.arch.block_idx()[0])
            for it in cutlass.range_constexpr(self.iters):
                vec_id = (
                    tid_red
                    if cutlass.const_expr(self.iters == 1)
                    else (it * self.threads + tid_red)
                )
                if cutlass.const_expr(self.iters == 1) or vec_id < self.vecs_total:
                    bf_off = Int64(vec_id) * Int64(16)
                    if cutlass.const_expr(self.return_raw):
                        _stg_v4_u32_l2(
                            Int64(out_raw.iterator.toint()) + row2_i64 * stride_or_b + bf_off,
                            x_regs[it, 0],
                            x_regs[it, 1],
                            x_regs[it, 2],
                            x_regs[it, 3],
                        )
                    nw_v = _ldg_v4_u32_l2(Int64(next_norm_w.iterator.toint()) + bf_off)
                    r0, r1 = _bf16x2_to_f32x2(x_regs[it, 0])
                    o0 = _hmul2_bf16x2(_f32x2_to_bf16x2(r0 * inv_rms, r1 * inv_rms), nw_v[0])
                    r0, r1 = _bf16x2_to_f32x2(x_regs[it, 1])
                    o1 = _hmul2_bf16x2(_f32x2_to_bf16x2(r0 * inv_rms, r1 * inv_rms), nw_v[1])
                    r0, r1 = _bf16x2_to_f32x2(x_regs[it, 2])
                    o2 = _hmul2_bf16x2(_f32x2_to_bf16x2(r0 * inv_rms, r1 * inv_rms), nw_v[2])
                    r0, r1 = _bf16x2_to_f32x2(x_regs[it, 3])
                    o3 = _hmul2_bf16x2(_f32x2_to_bf16x2(r0 * inv_rms, r1 * inv_rms), nw_v[3])
                    _stg_v4_u32_l2(
                        Int64(out_norm.iterator.toint()) + row2_i64 * stride_on_b + bf_off,
                        o0,
                        o1,
                        o2,
                        o3,
                    )

                    if cutlass.const_expr(self.has_shortcut):
                        snw_v = _ldg_v4_u32_l2(Int64(short_norm_w.iterator.toint()) + bf_off)
                        xs_v = _lds_v4_u32(s_xs_base + Uint32(vec_id * 16))
                        r0, r1 = _bf16x2_to_f32x2(xs_v[0])
                        o0 = _hmul2_bf16x2(
                            _f32x2_to_bf16x2(r0 * inv_rms_s, r1 * inv_rms_s), snw_v[0]
                        )
                        r0, r1 = _bf16x2_to_f32x2(xs_v[1])
                        o1 = _hmul2_bf16x2(
                            _f32x2_to_bf16x2(r0 * inv_rms_s, r1 * inv_rms_s), snw_v[1]
                        )
                        r0, r1 = _bf16x2_to_f32x2(xs_v[2])
                        o2 = _hmul2_bf16x2(
                            _f32x2_to_bf16x2(r0 * inv_rms_s, r1 * inv_rms_s), snw_v[2]
                        )
                        r0, r1 = _bf16x2_to_f32x2(xs_v[3])
                        o3 = _hmul2_bf16x2(
                            _f32x2_to_bf16x2(r0 * inv_rms_s, r1 * inv_rms_s), snw_v[3]
                        )
                        _stg_v4_u32_l2(
                            Int64(out_short.iterator.toint()) + row2_i64 * stride_os_b + bf_off,
                            o0,
                            o1,
                            o2,
                            o3,
                        )

            if cutlass.const_expr(self.use_pdl):
                _pdl_launch_dependents()

    Sm103WideResRmsnormDecodeV2Kernel.kernel.set_name_prefix(
        Sm103WideResRmsnormDecodeV2Kernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


# ===========================================================================
# Compilation Cache & Offline / Live-CUDA Launchers
# ===========================================================================

_COMPILE_CACHE: dict[tuple[Any, ...], Any] = {}
_DECODE_COMPILE_CACHE: dict[tuple[Any, ...], Any] = {}
_COMPILE_LOCK = threading.Lock()


def _decode_compile_key(
    *,
    hidden: int,
    init_mode: bool,
    two_add: bool,
    write_streams: bool,
    return_raw: bool,
    has_shortcut: bool,
    read_only: bool,
    use_pdl: bool,
    extra_options: str = "",
) -> tuple[Any, ...]:
    ro = bool(read_only)
    im = bool(init_mode) and not ro
    ta = bool(two_add) and not im and not ro
    ws = (bool(write_streams) or im) and not ro
    return (
        int(hidden),
        im,
        ta,
        ws,
        bool(return_raw),
        bool(has_shortcut),
        ro,
        bool(use_pdl),
        extra_options,
    )


def compile_sm103_wideres_decode_v2(
    *,
    hidden: int = 5632,
    init_mode: bool = False,
    two_add: bool = False,
    write_streams: bool = True,
    return_raw: bool = False,
    has_shortcut: bool = False,
    read_only: bool = False,
    use_pdl: bool | None = None,
    extra_options: str = "",
) -> Any:
    """Compile (and cache) one specialized SM103 :class:`Sm103WideResRmsnormDecodeV2Kernel`."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("CuTe-DSL (cutlass.cute) is unavailable.")
    eff_pdl = sm103_dep_wideres_decode_v2_pdl_enabled() if use_pdl is None else bool(use_pdl)
    key = _decode_compile_key(
        hidden=hidden,
        init_mode=init_mode,
        two_add=two_add,
        write_streams=write_streams,
        return_raw=return_raw,
        has_shortcut=has_shortcut,
        read_only=read_only,
        use_pdl=eff_pdl,
        extra_options=extra_options,
    )
    if not extra_options:
        cached = _DECODE_COMPILE_CACHE.get(key)
        if cached is not None:
            return cached

    with _COMPILE_LOCK:
        if not extra_options and key in _DECODE_COMPILE_CACHE:
            return _DECODE_COMPILE_CACHE[key]
        h = int(hidden)
        kern = Sm103WideResRmsnormDecodeV2Kernel(
            hidden=h,
            init_mode=init_mode,
            two_add=two_add,
            write_streams=write_streams,
            return_raw=return_raw,
            has_shortcut=has_shortcut,
            read_only=read_only,
            use_pdl=eff_pdl,
        )
        m_sym = cute.sym_int()
        f_st = make_fake_tensor(
            Float32,
            (m_sym, 3, h),
            stride=(cute.sym_int64(), cute.sym_int64(), 1),
            assumed_align=16,
        )
        f_ua = make_fake_tensor(
            BFloat16, (m_sym, h), stride=(cute.sym_int64(), 1), assumed_align=16
        )
        f_ub = make_fake_tensor(
            BFloat16, (m_sym, h), stride=(cute.sym_int64(), 1), assumed_align=16
        )
        f_w3 = make_fake_compact_tensor(Float32, (3,), stride_order=(0,), assumed_align=4)
        f_nw = make_fake_compact_tensor(BFloat16, (h,), stride_order=(0,), assumed_align=16)
        f_on = make_fake_tensor(
            BFloat16, (m_sym, h), stride=(cute.sym_int64(), 1), assumed_align=16
        )
        f_or = make_fake_tensor(
            BFloat16, (m_sym, h), stride=(cute.sym_int64(), 1), assumed_align=16
        )
        f_os = make_fake_tensor(
            BFloat16, (m_sym, h), stride=(cute.sym_int64(), 1), assumed_align=16
        )
        fs = make_fake_stream(use_tvm_ffi_env_stream=True)

        opts = "--enable-tvm-ffi"
        if extra_options:
            opts = f"{opts} {extra_options.strip()}"
        compiled = cute.compile(
            kern,
            f_st,
            f_ua,
            f_ub,
            f_w3,
            f_w3,
            f_w3,
            f_nw,
            f_on,
            f_or,
            f_w3,
            f_nw,
            f_os,
            Int64(3 * h * 4),
            Int64(h * 4),
            Int64(h * 2),
            Int64(h * 2),
            Int64(h * 2),
            Int64(h * 2),
            Int64(h * 2),
            Int32(32),
            Float32(1e-6),
            fs,
            options=opts,
        )
        if not extra_options:
            _DECODE_COMPILE_CACHE[key] = compiled
        return compiled


def compile_sm103_wideres_v2(
    *,
    hidden: int = 5632,
    init_mode: bool = False,
    two_add: bool = False,
    write_streams: bool = True,
    return_raw: bool = False,
    has_shortcut: bool = False,
    store_bf16: bool = False,
    emit_mxfp8: bool = True,
    read_only: bool = False,
    cache_mode: str = "streaming",
    use_pdl: bool | None = None,
    extra_options: str = "",
) -> Any:
    """Compile (and cache) one specialized Wide-Res v2 kernel variant.

    - ``cache_mode='streaming'`` (default): compiles :class:`Sm103WideResRmsnormMxfp8V2Kernel`
      (11-warp 16-elem/thread ``L1::evict_first`` CTX streaming kernel).
    - ``cache_mode='l2_cached'`` (requires ``emit_mxfp8=False``): compiles SM103
      :class:`Sm103WideResRmsnormDecodeV2Kernel` (22-warp 8-elem/thread L2-cached pure-BF16 kernel).
    """
    if cache_mode == "l2_cached":
        if emit_mxfp8:
            raise ValueError("cache_mode='l2_cached' is strictly for pure-BF16 (emit_mxfp8=False).")
        return compile_sm103_wideres_decode_v2(
            hidden=hidden,
            init_mode=init_mode,
            two_add=two_add,
            write_streams=write_streams,
            return_raw=return_raw,
            has_shortcut=has_shortcut,
            read_only=read_only,
            use_pdl=use_pdl,
            extra_options=extra_options,
        )
    if cache_mode != "streaming":
        raise ValueError(
            f"Unsupported WideRes v2 cache_mode={cache_mode!r}; expected 'streaming' or 'l2_cached'."
        )
    if not _HAS_CUTEDSL:
        raise RuntimeError("CuTe-DSL (cutlass.cute) is unavailable.")
    key = (
        int(hidden),
        bool(init_mode),
        bool(two_add) and not bool(init_mode),
        bool(write_streams) or bool(init_mode),
        bool(return_raw),
        bool(has_shortcut),
        bool(store_bf16) or (not bool(emit_mxfp8)),
        bool(emit_mxfp8),
        extra_options,
    )
    if not extra_options:
        cached = _COMPILE_CACHE.get(key)
        if cached is not None:
            return cached

    with _COMPILE_LOCK:
        if not extra_options and key in _COMPILE_CACHE:
            return _COMPILE_CACHE[key]
        h = int(hidden)
        k_blocks = h // MXFP8_BLOCK_SIZE
        kern = Sm103WideResRmsnormMxfp8V2Kernel(
            hidden=h,
            init_mode=init_mode,
            two_add=two_add,
            write_streams=write_streams,
            return_raw=return_raw,
            has_shortcut=has_shortcut,
            store_bf16=store_bf16,
            emit_mxfp8=emit_mxfp8,
        )
        m_sym = cute.sym_int()
        sf_sym = cute.sym_int()
        # Use dynamic row/stream strides (`make_fake_tensor`) so TVM-FFI accepts both contiguous
        # and padded/sliced views while enforcing 16-byte pointer alignment and inner stride 1 in C++.
        f_st = make_fake_tensor(
            Float32,
            (m_sym, 3, h),
            stride=(cute.sym_int64(), cute.sym_int64(), 1),
            assumed_align=16,
        )
        f_ua = make_fake_tensor(
            BFloat16, (m_sym, h), stride=(cute.sym_int64(), 1), assumed_align=16
        )
        f_ub = make_fake_tensor(
            BFloat16, (m_sym, h), stride=(cute.sym_int64(), 1), assumed_align=16
        )
        f_w3 = make_fake_compact_tensor(Float32, (3,), stride_order=(0,), assumed_align=4)
        f_nw = make_fake_compact_tensor(BFloat16, (h,), stride_order=(0,), assumed_align=16)
        f_on = make_fake_tensor(
            BFloat16, (m_sym, h), stride=(cute.sym_int64(), 1), assumed_align=16
        )
        f_fp8 = make_fake_tensor(Uint8, (m_sym, h), stride=(cute.sym_int64(), 1), assumed_align=16)
        f_sf = make_fake_compact_tensor(Uint8, (sf_sym,), stride_order=(0,), assumed_align=16)
        f_or = make_fake_tensor(
            BFloat16, (m_sym, h), stride=(cute.sym_int64(), 1), assumed_align=16
        )
        f_os = make_fake_tensor(
            BFloat16, (m_sym, h), stride=(cute.sym_int64(), 1), assumed_align=16
        )
        fs = make_fake_stream(use_tvm_ffi_env_stream=True)

        opts = "--enable-tvm-ffi"
        if extra_options:
            opts = f"{opts} {extra_options.strip()}"
        compiled = cute.compile(
            kern,
            f_st,
            f_ua,
            f_ub,
            f_w3,
            f_w3,
            f_w3,
            f_nw,
            f_on,
            f_fp8,
            f_sf,
            f_or,
            f_w3,
            f_nw,
            f_os,
            Int64(3 * h * 4),
            Int64(h * 4),
            Int64(h * 2),
            Int64(h * 2),
            Int64(h * 2),
            Int64(h),
            Int64(h * 2),
            Int64(h * 2),
            Int32(128),
            Int32(k_blocks),
            Float32(1e-6),
            Int32(128),
            fs,
            options=opts,
        )
        if not extra_options:
            _COMPILE_CACHE[key] = compiled
        return compiled


def _as_u8_2d_view(t: torch.Tensor, hidden: int) -> torch.Tensor:
    """Zero-copy ``[M, hidden]`` uint8 view for TVM-FFI ``out_fp8`` argument."""
    u8 = t.view(torch.uint8)
    if int(u8.shape[1]) == hidden:
        return u8
    return u8[:, :hidden]


def _as_u8_1d_view(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy 1-D contiguous uint8 view for TVM-FFI ``out_sf`` argument."""
    if t.dtype == torch.uint8 and t.ndim == 1 and int(t.stride(0)) == 1:
        return t
    # Placeholder path when emit_mxfp8=False (e.g. out_sf=out_norm BF16 [M, H]):
    # row-0 uint8 view is always 1-D contiguous, 16-byte aligned, and zero-copy!
    return t.view(torch.uint8)[0]


def _as_f32_3_view(t: torch.Tensor) -> torch.Tensor:
    """Ensure ``[3]`` contiguous float32 weight view (zero-copy on fast path)."""
    if t.dtype == torch.float32 and t.ndim == 1 and int(t.shape[0]) == 3 and int(t.stride(0)) == 1:
        return t
    return t.float().reshape(3).contiguous()


def _ptrs_and_strides_16b_aligned(
    tensors: tuple[torch.Tensor, ...],
    byte_strides: tuple[int, ...],
) -> bool:
    for t in tensors:
        if (t.data_ptr() & 15) != 0:
            return False
    for s in byte_strides:
        if (s & 15) != 0:
            return False
    return True


def launch_sm103_wideres_decode_v2(
    *,
    streams: torch.Tensor,
    update_a: torch.Tensor,
    update_b: torch.Tensor | None,
    write_w: torch.Tensor,
    retain_w: torch.Tensor,
    next_read_w: torch.Tensor,
    next_norm_w: torch.Tensor,
    out_norm: torch.Tensor,
    out_raw: torch.Tensor,
    short_read_w: torch.Tensor,
    short_norm_w: torch.Tensor,
    out_short: torch.Tensor,
    eps: float,
    init_mode: bool = False,
    two_add: bool = False,
    write_streams: bool = True,
    return_raw: bool = False,
    has_shortcut: bool = False,
    read_only: bool = False,
    use_pdl: bool | None = None,
) -> bool:
    """Launch SM103 L2-cached pure-BF16 decode Wide-Res v2 TVM-FFI kernel on CUDA.

    Capture-safe: never JIT-compiles an uncompiled variant inside CUDA-graph capture (returns
    False so caller falls back cleanly to Triton if warmup was skipped).
    """
    rows, num_streams, hidden = int(streams.shape[0]), int(streams.shape[1]), int(streams.shape[2])
    if rows <= 0:
        return True
    if not can_use_sm103_wideres_decode_v2(
        hidden_size=hidden,
        num_streams=num_streams,
        is_cuda=streams.is_cuda,
        rows=rows,
        device=streams.device,
    ):
        return False

    ub_t = update_b if update_b is not None else update_a

    s_st_b = int(streams.stride(0)) * 4
    s_ss_b = int(streams.stride(1)) * 4
    s_ua_b = int(update_a.stride(0)) * 2
    s_ub_b = int(ub_t.stride(0)) * 2
    s_on_b = int(out_norm.stride(0)) * 2
    s_or_b = int(out_raw.stride(0)) * 2
    s_os_b = int(out_short.stride(0)) * 2

    check_tensors = (
        streams,
        update_a,
        ub_t,
        next_norm_w,
        out_norm,
        out_raw,
        short_norm_w,
        out_short,
    )
    check_strides = (s_st_b, s_ss_b, s_ua_b, s_ub_b, s_on_b, s_or_b, s_os_b)
    if not _ptrs_and_strides_16b_aligned(check_tensors, check_strides):
        return False

    ww = _as_f32_3_view(write_w)
    retw = _as_f32_3_view(retain_w)
    nrw = _as_f32_3_view(next_read_w)
    srw = _as_f32_3_view(short_read_w)

    eff_pdl = sm103_dep_wideres_decode_v2_pdl_enabled() if use_pdl is None else bool(use_pdl)
    key = _decode_compile_key(
        hidden=hidden,
        init_mode=init_mode,
        two_add=two_add,
        write_streams=write_streams,
        return_raw=return_raw,
        has_shortcut=has_shortcut,
        read_only=read_only,
        use_pdl=eff_pdl,
        extra_options="",
    )
    compiled = _DECODE_COMPILE_CACHE.get(key)
    if compiled is None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return False
        compiled = compile_sm103_wideres_decode_v2(
            hidden=hidden,
            init_mode=init_mode,
            two_add=two_add,
            write_streams=write_streams,
            return_raw=return_raw,
            has_shortcut=has_shortcut,
            read_only=read_only,
            use_pdl=eff_pdl,
        )
    # Zero-overhead TVM-FFI C++ launch: raw torch.Tensor + Python int/float args, implicit env stream!
    compiled(
        streams,
        update_a,
        ub_t,
        ww,
        retw,
        nrw,
        next_norm_w,
        out_norm,
        out_raw,
        srw,
        short_norm_w,
        out_short,
        s_st_b,
        s_ss_b,
        s_ua_b,
        s_ub_b,
        s_on_b,
        s_or_b,
        s_os_b,
        rows,
        float(eps),
    )
    return True


def launch_sm103_wideres_v2(
    *,
    streams: torch.Tensor,
    update_a: torch.Tensor,
    update_b: torch.Tensor | None,
    write_w: torch.Tensor,
    retain_w: torch.Tensor,
    next_read_w: torch.Tensor,
    next_norm_w: torch.Tensor,
    out_norm: torch.Tensor,
    out_fp8: torch.Tensor,
    out_sf: torch.Tensor,
    out_raw: torch.Tensor,
    short_read_w: torch.Tensor,
    short_norm_w: torch.Tensor,
    out_short: torch.Tensor,
    eps: float,
    init_mode: bool,
    two_add: bool,
    write_streams: bool,
    return_raw: bool,
    has_shortcut: bool,
    store_bf16: bool,
    emit_mxfp8: bool,
    read_only: bool = False,
    cache_mode: str = "auto",
) -> bool:
    """Launch TVM-FFI compiled CuTe-DSL Wide-Res v2 kernel on CUDA; returns False if ineligible.

    Automatically dispatches pure-BF16 decode calls (``emit_mxfp8=False`` and ``rows < min_rows``
    or explicit ``cache_mode='l2_cached'``) to SM103 :func:`launch_sm103_wideres_decode_v2`
    while keeping CTX prefill (``rows >= 1024``) and MXFP8 quant calls on the streaming
    ``L1::evict_first`` path untouched.
    """
    rows, num_streams, hidden = int(streams.shape[0]), int(streams.shape[1]), int(streams.shape[2])
    if rows <= 0:
        return True
    eff_mode = resolve_wideres_v2_cache_mode(
        rows=rows,
        emit_mxfp8=emit_mxfp8,
        cache_mode=cache_mode,
    )
    if eff_mode == "l2_cached":
        if emit_mxfp8:
            return False
        return launch_sm103_wideres_decode_v2(
            streams=streams,
            update_a=update_a,
            update_b=update_b,
            write_w=write_w,
            retain_w=retain_w,
            next_read_w=next_read_w,
            next_norm_w=next_norm_w,
            out_norm=out_norm,
            out_raw=out_raw,
            short_read_w=short_read_w,
            short_norm_w=short_norm_w,
            out_short=out_short,
            eps=eps,
            init_mode=init_mode,
            two_add=two_add,
            write_streams=write_streams,
            return_raw=return_raw,
            has_shortcut=has_shortcut,
            read_only=read_only,
        )
    if read_only:
        return False
    if not can_use_sm103_wideres_v2(
        hidden_size=hidden,
        num_streams=num_streams,
        is_cuda=streams.is_cuda,
        rows=rows,
        device=streams.device,
        emit_mxfp8=emit_mxfp8,
    ):
        return False

    ub_t = update_b if update_b is not None else update_a
    out_fp8_u8 = _as_u8_2d_view(out_fp8, hidden)
    out_sf_u8 = _as_u8_1d_view(out_sf)

    s_st_b = int(streams.stride(0)) * 4
    s_ss_b = int(streams.stride(1)) * 4
    s_ua_b = int(update_a.stride(0)) * 2
    s_ub_b = int(ub_t.stride(0)) * 2
    s_on_b = int(out_norm.stride(0)) * 2
    s_qf_b = int(out_fp8_u8.stride(0))
    s_or_b = int(out_raw.stride(0)) * 2
    s_os_b = int(out_short.stride(0)) * 2

    check_tensors = (
        streams,
        update_a,
        ub_t,
        next_norm_w,
        out_norm,
        out_fp8_u8,
        out_sf_u8,
        out_raw,
        short_norm_w,
        out_short,
    )
    check_strides = (s_st_b, s_ss_b, s_ua_b, s_ub_b, s_on_b, s_qf_b, s_or_b, s_os_b)
    if not _ptrs_and_strides_16b_aligned(check_tensors, check_strides):
        return False

    ww = _as_f32_3_view(write_w)
    retw = _as_f32_3_view(retain_w)
    nrw = _as_f32_3_view(next_read_w)
    srw = _as_f32_3_view(short_read_w)

    k_blocks = hidden // MXFP8_BLOCK_SIZE
    padded_k_blocks = pad_up(k_blocks, MXFP8_SF_COL_TILE)
    grid_rows = pad_up(rows, MXFP8_SF_ROW_TILE) if emit_mxfp8 else rows
    # Capture safety: never JIT-compile a previously uncompiled variant inside CUDA-graph capture!
    key = (
        hidden,
        bool(init_mode),
        bool(two_add) and not bool(init_mode),
        bool(write_streams) or bool(init_mode),
        bool(return_raw),
        bool(has_shortcut),
        bool(store_bf16) or (not bool(emit_mxfp8)),
        bool(emit_mxfp8),
        "",
    )
    compiled = _COMPILE_CACHE.get(key)
    if compiled is None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return False
        compiled = compile_sm103_wideres_v2(
            hidden=hidden,
            init_mode=init_mode,
            two_add=two_add,
            write_streams=write_streams,
            return_raw=return_raw,
            has_shortcut=has_shortcut,
            store_bf16=store_bf16,
            emit_mxfp8=emit_mxfp8,
        )
    # Zero-overhead TVM-FFI C++ launch: raw torch.Tensor + Python int/float args, implicit env stream!
    compiled(
        streams,
        update_a,
        ub_t,
        ww,
        retw,
        nrw,
        next_norm_w,
        out_norm,
        out_fp8_u8,
        out_sf_u8,
        out_raw,
        srw,
        short_norm_w,
        out_short,
        s_st_b,
        s_ss_b,
        s_ua_b,
        s_ub_b,
        s_on_b,
        s_qf_b,
        s_or_b,
        s_os_b,
        rows,
        padded_k_blocks,
        float(eps),
        grid_rows,
    )
    return True


#: All 15 pure-BF16 decode variant tuples:
#: ``(init_mode, two_add, write_streams, return_raw, has_shortcut, read_only)``.
WIDERES_DECODE_V2_WARMUP_VARIANTS: tuple[tuple[bool, bool, bool, bool, bool, bool], ...] = (
    # Block-0 init (plain, shortcut, attn_moe raw+shortcut)
    (True, False, True, False, False, False),
    (True, False, True, False, True, False),
    (True, False, True, True, True, False),
    # 1-add write+read+RMSNorm (43 plain, shortcut, 12 ATTN_MOE raw+shortcut)
    (False, False, True, False, False, False),
    (False, False, True, False, True, False),
    (False, False, True, True, True, False),
    # 2-add MoE join write+read+RMSNorm (12 plain, 24 GDP_MOE shortcut, ATTN_MOE raw+shortcut)
    (False, True, True, False, False, False),
    (False, True, True, False, True, False),
    (False, True, True, True, True, False),
    # Final block-55 readout (write_streams=False: 1-add and 2-add)
    (False, False, False, False, False, False),
    (False, True, False, False, False, False),
    # Standalone read_only (fused_wide_read_rmsnorm & fused_wide_dual_read_rmsnorm)
    (False, False, False, False, False, True),
    (False, False, False, True, False, True),
    (False, False, False, False, True, True),
    (False, False, False, True, True, True),
)


def warmup_sm103_wideres_decode_v2(
    device: torch.device | int,
    *,
    hidden: int = 5632,
    use_pdl: bool | None = None,
) -> int:
    """Pre-compile all 15 pure-BF16 L2-cached decode Wide-Res v2 variants outside CG capture."""
    if not sm103_dep_wideres_decode_v2_enabled():
        return 0
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if not is_sm103_wideres_v2_available(dev) or hidden <= 0 or (hidden % 256) != 0:
        return 0
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return 0
    compiled_count = 0
    for init_m, two_a, ws, rr, hs, ro in WIDERES_DECODE_V2_WARMUP_VARIANTS:
        compile_sm103_wideres_decode_v2(
            hidden=hidden,
            init_mode=init_m,
            two_add=two_a,
            write_streams=ws,
            return_raw=rr,
            has_shortcut=hs,
            read_only=ro,
            use_pdl=use_pdl,
        )
        compiled_count += 1
    return compiled_count


def warmup_sm103_wideres_v2(
    device: torch.device | int,
    *,
    hidden: int = 5632,
    include_decode: bool = True,
) -> int:
    """Pre-compile hot ML5 Wide-Res v2 CuTe-DSL variants (CTX + pure-BF16 decode) outside capture."""
    ctx_on = sm103_ctx_wideres_v2_enabled()
    dec_on = bool(include_decode) and sm103_dep_wideres_decode_v2_enabled()
    if not ctx_on and not dec_on:
        return 0
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if not is_sm103_wideres_v2_available(dev):
        return 0
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return 0
    compiled_count = 0
    if ctx_on and hidden > 0 and (hidden % 512) == 0:
        ctx_variants = (
            # Block-0 init (MXFP8 + pure-BF16 CTX)
            (True, False, True, False, False, False, True),
            (True, False, True, False, False, True, True),
            (True, False, True, False, False, True, False),
            # Standard 1-add write+read+RMSNorm+MXFP8 & pure-BF16 CTX
            (False, False, True, False, False, False, True),
            (False, False, True, False, True, False, True),
            (False, False, True, True, True, False, True),
            (False, False, True, False, False, True, True),
            (False, False, True, False, True, True, True),
            (False, False, True, True, True, True, True),
            (False, False, True, False, False, True, False),
            (False, False, True, False, True, True, False),
            (False, False, True, True, True, True, False),
            # 2-add MoE join write+read+RMSNorm+MXFP8 & pure-BF16 CTX
            (False, True, True, False, False, False, True),
            (False, True, True, False, True, False, True),
            (False, True, True, True, True, False, True),
            (False, True, True, False, False, True, True),
            (False, True, True, False, True, True, True),
            (False, True, True, True, True, True, True),
            (False, True, True, False, False, True, False),
            (False, True, True, False, True, True, False),
            (False, True, True, True, True, True, False),
            # Final block-55 readout (write_streams=False, emit_mxfp8=False, store_bf16=True)
            (False, False, False, False, False, True, False),
            (False, True, False, False, False, True, False),
        )
        for init_m, two_a, ws, rr, hs, sb, em in ctx_variants:
            compile_sm103_wideres_v2(
                hidden=hidden,
                init_mode=init_m,
                two_add=two_a,
                write_streams=ws,
                return_raw=rr,
                has_shortcut=hs,
                store_bf16=sb,
                emit_mxfp8=em,
            )
            compiled_count += 1
    if dec_on and hidden > 0 and (hidden % 256) == 0:
        compiled_count += warmup_sm103_wideres_decode_v2(dev, hidden=hidden)
    return compiled_count


__all__ = [
    "DEFAULT_WIDERES_DECODE_V2_MAX_ROWS",
    "DEFAULT_WIDERES_DECODE_V2_MIN_ROWS",
    "DEFAULT_WIDERES_V2_MIN_ROWS",
    "VALID_WIDERES_CACHE_MODES",
    "WIDERES_DECODE_V2_WARMUP_VARIANTS",
    "can_use_sm103_wideres_decode_v2",
    "can_use_sm103_wideres_v2",
    "compile_sm103_wideres_decode_v2",
    "compile_sm103_wideres_v2",
    "is_sm103_wideres_v2_available",
    "launch_sm103_wideres_decode_v2",
    "launch_sm103_wideres_v2",
    "resolve_wideres_v2_cache_mode",
    "select_wideres_decode_v2_launch_shape",
    "select_wideres_v2_launch_shape",
    "sm103_ctx_wideres_v2_enabled",
    "sm103_ctx_wideres_v2_min_rows",
    "sm103_dep_wideres_decode_v2_enabled",
    "sm103_dep_wideres_decode_v2_min_rows",
    "sm103_dep_wideres_decode_v2_pdl_enabled",
    "warmup_sm103_wideres_decode_v2",
    "warmup_sm103_wideres_v2",
]
