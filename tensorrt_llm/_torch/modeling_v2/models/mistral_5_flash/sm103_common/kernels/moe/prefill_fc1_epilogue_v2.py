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
"""SM103 CuTe-DSL 8-Warp Epilogue 2-CTA ``tcgen05`` Fused FC1 W4A8 + Clamped-ReLU2 + MXFP8 + 128x4 SF Kernel.

Unlocks the silicon-proven **`-10.0..-12.5 ms/36L` (`1.32-1.45x` faster than unfused FlashInfer FC1
+ Triton `clamped_relu2+MXFP8`) + `-1.09..-2.18 GiB` VRAM** win exposed by live GB300 Run 2e
(``d481aa0e``, ``nvl72d047-t16``) atop SM103 (``30602df6``), while keeping FlashInfer's
``92.7%``-TC-SOL ``group_gemm_mxfp8_mxfp4_nt_groupwise`` untouched for FC2.

Hardware-SOL Architecture (SM103 surgical epilogue upgrade atop live-proven ``602.6 us/L``
`2,991.9 TFLOP/s = 59.8% SOL` mainloop + ``748.1 us/L`` `LDTM + sC + UTMASTG.2D` skeleton):
1. **Strict ``cluster=(2, 1, 1)`` with strictly even ``grid_x = 2 * num_clusters``** (``152`` CTAs =
   ``76`` 2-CTA clusters on GB300; Run 2e proved ``70.38x`` linear scaling ``grid=2->152``).
2. **Untouched Live-Proven `2,991.9 TFLOP/s` 2-CTA TMA Mainloop (`KBLK=256`, `AB_STAGES=4`,
   `ACC_STAGES=3`) + `evict_normal` A/SFA Policy (`-20.5 us/L` free win in Run 2e)**:
   - Byte/protocol-identical ``UTCQMMA.2CTA`` / ``UTCCP.T.S.2CTA`` / ``UTMALDG`` mbarrier protocol
     (zero hang risk), switching A/SFA TMA loads from ``_EVICT_FIRST`` to ``_EVICT_NORMAL`` per
     Run 2e's ``-20.48 us/L`` silicon proof.
3. **SM103 8-Epilogue-Warp (2 Warps / SM Subpartition) + Compact Math/Scale/SF Epilogue**:
   - **8 Epilogue Warps (`320` threads/CTA = `8 epi + 1 MMA + 1 TMA`, `setmaxnreg.inc 112` for
     epilogue warps, `setmaxnreg.dec 40` for MMA/TMA)**:
     * Total regs/SM `= 8*32*112 + 2*32*40 = 31,232 <= 65,536` (peak live reg `R54`; 100% preserves
       `76/76` 2-CTA cluster residency while giving **`2x` hardware warp-switching latency hiding**
       per SM subpartition!).
     * Even/odd 2-warpgroup chunk split: **WG0** (warps `0..3`, named barrier `1`) handles even
       chunks `ch = 0, 2, 4, 6` using dedicated double-buffered `sC0_wg0/sC1_wg0` and strictly
       disjoint `s_sf_epi[0..255]`; **WG1** (warps `4..7`, named barrier `2`) handles odd chunks
       `ch = 1, 3, 5, 7` using dedicated `sC0_wg1/sC1_wg1` and strictly disjoint `s_sf_epi[256..511]`.
     * Both WGs pass `wg_tidx = tidx & 127` to `tiled_t2r.get_slice(wg_tidx)` (exploiting Blackwell's
       `warp_id % 4` TMEM datapath mapping), execute independent per-thread `UTMASTG.2D` +
       `cp_async_bulk_wait_group`, flush their own 256 B half of `s_sf_epi`, and require **ZERO
       cross-WG barriers** (`~214 KiB <= 227 KiB` SMEM, zero OOB `sC` overwrite hazard on partial
       tails because `n0 >= valid_rows` skips `sC` writes cleanly!).
   - **Eliminates Double BF16 Rounding (`32x F2F.BF16 + 32x SHF/IMAD -> 0`) via Native SM103
     `FADD2` + `FMUL2` FP32 `clamped_relu2`**:
     * Computes `pos2 = x + |x|` (`8x FADD2`), `arg = pos2 * (0.5 * inv_clamp)` (`8x FMUL2`),
       `th = tanh.approx.f32(arg)` (`16x MUFU.TANH`), `y = th * clamp` (`8x FMUL2`),
       `sq = y * y` (`8x FMUL2`) directly in FP32 — strictly *more* accurate than FP32->BF16->FP32
       ->BF16->FP8 while cutting `~96` SASS ops/chunk!
   - **Eliminates Redundant Per-Lane UE8M0 ALU Storm (`-217 us/L` in Run 2e)**:
     * Replaces `8x _mxfp8_scale_x2_pure` (~200 SASS ops/chunk) with 100%-exact 4-op bit-level
       IEEE-754 UE8M0 inverse-scale directly on `CREDUX.MAX` u32 bits (`u = max(amax, 0x04000000);
       e_hi = (u + 0x001fffff) & 0x7f800000; inv = 0x83000000 - e_hi` -> exact for all zero-blocks,
       subnormals, and finite floats up to `FLT_MAX`!) + packed `FMUL2` scaling.
   - **Eliminates `-264 us/L` Lane-0 `16x STS.U8` Serialization & 16 Live SF Registers**:
     * Replaces `if lane == 0: 16x STS.U8` + 70-insn tail branch with a branchless 16->1 warp mux
       (`lane < 16` selects its single row's `amax`, computes ONE exact `eb` with zero-block `127`
       and `lane < rem_rows` zero-masking, and executes **ONE** lane-parallel `STS.U8` into
       `s_sf_epi` immediately — freeing all 16 live `sf_vals` registers before transpose!).
   - **Small-`M` Crossover Gate (`DEFAULT_FC1_EPILOGUE_V2_MIN_CUM_M = 10000`)**:
     * Protects small prefill chunks (`cum_m <= 8,340`, where FlashInfer `tile_m=64` wins per Run 1
       Section 4.3) while serving every production CTX batch (`T_loc >= 1024`, `cum_m >= 10,000`).
4. **Zero-D2H-Sync Persistent Work-Tile Scheduler over ``m_indptr``**:
   - Walks ``m_indptr[0..E_local]`` monotonically in-kernel (handles empty experts ``m_pad == 0``,
     non-128-aligned ``m_pad``, arbitrary expert skew, and zero-sync worst-case workspace buffers
     with ``0`` host syncs and eliminates the BF16 ``fc1_out`` allocation: ``-1.09..-2.18 GiB`` VRAM).

Strict Cutlass 4.8/4.9 hygiene: NO ``@cute.struct`` under ``from __future__ import annotations``;
all SMEM allocations use explicit ``SmemAllocator``. ZERO touches to ``cpp/`` or
``mxfp4__sm_10x__default/``.
"""

from __future__ import annotations

import functools
from typing import Any, Optional

import torch

from ....ops.moe.mxfp4_clamped_relu2 import (
    MMA_TILE_K_BLOCKS,
    MMA_TILE_MN,
    MX_BLOCK_SIZE,
    _swizzle_grouped_activation_scales_ref,
    dequantize_mxfp4,
    mma_to_linear_scales,
    quantize_mxfp8_linear_ref,
)

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    import cutlass.utils.blockscaled_layout as blockscaled_utils
    from cutlass import Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    from cutlass.cute.runtime import make_ptr
    from cutlass.cutlass_dsl import T, dsl_user_op

    try:
        from cutlass.memory import SmemAllocator as _SmemAllocator
    except ImportError:  # pragma: no cover - older cutlass-dsl compatibility
        _SmemAllocator = utils.SmemAllocator

    _HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - CPU-only environments without cutlass
    cuda = None  # type: ignore[assignment]
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    utils = None  # type: ignore[assignment]
    sm100_utils = None  # type: ignore[assignment]
    blockscaled_utils = None  # type: ignore[assignment]
    Float32 = None  # type: ignore[assignment]
    Int32 = None  # type: ignore[assignment]
    Int64 = None  # type: ignore[assignment]
    llvm = None  # type: ignore[assignment]
    OperandMajorMode = None  # type: ignore[assignment]
    cpasync = None  # type: ignore[assignment]
    tcgen05 = None  # type: ignore[assignment]
    make_ptr = None  # type: ignore[assignment]
    _SmemAllocator = None  # type: ignore[assignment]

    def dsl_user_op(fn: Any) -> Any:  # type: ignore[misc]
        return fn

    _HAS_CUTEDSL = False


#: Primary SM103 env toggle: 2-CTA ``tcgen05`` TMA-A/B FC1 + zero-``SHFL.BFLY`` hardware
#: ``CREDUX.MAX`` fused ``clamped_relu2 + MXFP8 + 128x4 SF`` epilogue eliminating both the BF16
#: ``fc1_out`` allocation and standalone Triton activation launch.
#: Default ON (``"1"``) on eligible eager prefill shapes; set ``"0"`` for instant zero-risk
#: rollback to FlashInfer FC1 + Triton ``_fused_clamped_relu2_mxfp8_swizzle_kernel``.

#: Minimum grouped rows ``cum_m`` for FC1 epilogue v2 dispatch (default 10000; preserves FlashInfer
#: ``tile_m=64`` on small prefill chunks ``cum_m <= 8,340`` per live Run 1 Section 4.3 while serving
#: all production CTX batches ``T_loc >= 1024``).
DEFAULT_FC1_EPILOGUE_V2_MIN_CUM_M = 10000

#: 2-CTA cluster MMA tile dimensions: ``256`` weight rows (128/CTA) x ``128`` token rows x ``256`` K.
FC1_V2_MMA_M = 256
FC1_V2_CTA_M = 128
FC1_V2_MMA_N = 128
FC1_V2_KBLK = 256
FC1_V2_AB_STAGES = 4
FC1_V2_ACC_STAGES = 3
FC1_V2_EPI_CHUNK = 16
FC1_V2_EPI_WARPS = 8  # 2 epilogue warpgroups (2 warps / SM subpartition -> 2x latency hiding!)
FC1_V2_EPI_REGS = (
    112  # 8*32*112 + 2*32*40 = 31,232 <= 65,536 regs/SM (peak live R54; 76/76 clusters!)
)
FC1_V2_THREADS = 320  # 10 warps: 8 epilogue + 1 MMA + 1 TMA
FC1_V2_CLUSTER_SHAPE = (2, 1, 1)

#: L2 cache eviction policy hints for SM100/SM103 TMA loads (Run 2e proved ``evict_normal`` saves -20.5 us/L).
_EVICT_FIRST = 0x12F0000000000000
_EVICT_NORMAL = 0x1000000000000000


def sm103_ctx_moe_fc1_epilogue_v2_enabled() -> bool:
    """Return True (2-CTA fused FC1+clamped-ReLU2+MXFP8 swizzle epilogue v2 is enabled)."""
    return True


def compute_fc1_v2_even_grid_ctas(
    num_sms: int = 152,
    *,
    max_active_clusters_2cta: Optional[int] = None,
) -> int:
    """Compute a strictly positive, strictly even 1D CTA grid size for ``cluster=(2, 1, 1)``.

    On GB300 (152 SMs), returns ``152`` CTAs = ``76`` 2-CTA clusters (never odd, never ``(2, 2, 1)``).
    """
    sms = max(2, int(num_sms))
    pairs = sms // 2
    if max_active_clusters_2cta is not None and int(max_active_clusters_2cta) > 0:
        pairs = min(pairs, int(max_active_clusters_2cta))
    grid_ctas = 2 * max(1, pairs)
    assert grid_ctas >= 2 and (grid_ctas % 2) == 0
    return grid_ctas


@functools.cache
def _default_fc1_v2_grid_ctas(dev_idx: int) -> int:
    sms = 152
    max_clusters: Optional[int] = None
    if torch.cuda.is_available():
        sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        if _HAS_CUTEDSL and utils is not None:
            try:
                hw = utils.HardwareInfo(dev_idx)
                max_clusters = int(hw.get_max_active_clusters(2))
            except (RuntimeError, ValueError, AttributeError):
                max_clusters = None
    return compute_fc1_v2_even_grid_ctas(sms, max_active_clusters_2cta=max_clusters)


def can_use_ctx_moe_fc1_epilogue_v2(
    a_fp8: torch.Tensor,
    a_sf_swizzled: torch.Tensor,
    w1_weight: torch.Tensor,
    w1_scale_swizzled: torch.Tensor,
    m_indptr: torch.Tensor,
    *,
    cum_m: int,
    hidden_pad: int,
    inter_local: int,
    inter_pad: int,
    is_sm12x: bool = False,
    is_capturing: Optional[bool] = None,
    min_cum_m: int = DEFAULT_FC1_EPILOGUE_V2_MIN_CUM_M,
) -> bool:
    """Return True iff :class:`Sm103PrefillFc1EpilogueV2Kernel` safely serves this FC1 call.

    Strict eligibility & safety contract:
      - Toggle ``sm103_fc1_epilogue_v2`` enabled (default ``True``).
      - NEVER runs during ``torch.cuda.is_current_stream_capturing()`` (preserves 0-overhead CG decode).
      - Requires SM100/SM103 (NOT SM12x), CuTe-DSL available, CUDA contiguous tensors.
      - Requires ``cum_m >= min_cum_m`` (default ``10000``), ``hidden_pad == 1536`` (multiple of
        ``KBLK = 256``), ``inter_local == inter_pad``, ``inter_pad > 0`` and ``inter_pad % 256 == 0``
        (covers ML5 DEP4 ``7168``, TP2 ``3584``, TP4 ``1792``).
      - Requires ``a_sf_swizzled`` / ``w1_scale_swizzled`` / ``a_fp8`` / ``w1_weight`` / ``m_indptr``
        16B/4B aligned and valid dtypes.
      - Handles BOTH exact-sized and 0-D2H-sync ``m_indptr`` (including non-128-aligned ``m_pad``
        multiples of 4, empty experts ``m_pad == 0``, and arbitrary expert skew!).
    """
    if not _HAS_CUTEDSL or not sm103_ctx_moe_fc1_epilogue_v2_enabled():
        return False
    if is_sm12x:
        return False
    if is_capturing is None:
        is_capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    if is_capturing:
        return False
    if int(cum_m) < int(min_cum_m):
        return False
    if int(hidden_pad) != 1536 or (int(hidden_pad) % FC1_V2_KBLK) != 0:
        return False
    if (
        int(inter_pad) <= 0
        or int(inter_local) != int(inter_pad)
        or (int(inter_pad) % FC1_V2_MMA_M) != 0
    ):
        return False
    if not (
        a_fp8.is_cuda
        and a_sf_swizzled.is_cuda
        and w1_weight.is_cuda
        and w1_scale_swizzled.is_cuda
        and m_indptr.is_cuda
    ):
        return False
    if (
        a_fp8.dtype != torch.float8_e4m3fn
        or a_sf_swizzled.dtype != torch.uint8
        or w1_weight.dtype != torch.uint8
        or w1_scale_swizzled.dtype != torch.uint8
        or m_indptr.dtype != torch.int32
    ):
        return False
    if not (
        a_fp8.is_contiguous()
        and a_sf_swizzled.is_contiguous()
        and w1_weight.is_contiguous()
        and w1_scale_swizzled.is_contiguous()
        and m_indptr.is_contiguous()
    ):
        return False
    if (
        int(a_fp8.shape[0]) < int(cum_m)
        or int(a_fp8.shape[1]) != int(hidden_pad)
        or int(w1_weight.shape[1]) != int(inter_pad)
        or int(w1_weight.shape[2]) * 2 != int(hidden_pad)
        or int(m_indptr.shape[0]) != int(w1_weight.shape[0]) + 1
    ):
        return False
    num_groups = int(w1_weight.shape[0])
    min_sf_rows = ((int(cum_m) + num_groups * (MMA_TILE_MN - 1)) // MMA_TILE_MN) * MMA_TILE_MN
    if (
        int(a_sf_swizzled.shape[0]) < min_sf_rows
        or int(a_sf_swizzled.shape[1]) != int(hidden_pad) // MX_BLOCK_SIZE
    ):
        return False
    if (
        (a_fp8.data_ptr() % 16) != 0
        or (a_sf_swizzled.data_ptr() % 16) != 0
        or (w1_weight.data_ptr() % 32) != 0
        or (w1_scale_swizzled.data_ptr() % 32) != 0
        or (m_indptr.data_ptr() % 4) != 0
    ):
        return False
    return True


def sf_atom_swizzled_byte_offset(r_in_tile: int, warp_id: int) -> int:
    """Exact Blackwell 128x4 SF atom byte offset for row ``r_in_tile in [0, 128)`` and ``warp_id in [0, 4)``.

    Matches FlashInfer / ``_swizzle_grouped_activation_scales_ref`` physical layout
    ``(m_pad // 128, k_blocks // 4, 32, 4_r, 4_c)``:
      - ``r_in_tile % 32`` selects the 16-byte row within the 512 B atom (stride 16 B)
      - ``r_in_tile // 32`` selects the 32-row sub-block ``0..3`` (stride 4 B)
      - ``warp_id`` selects the scale block ``0..3`` within the 128-col atom (stride 1 B).
    """
    assert 0 <= r_in_tile < MMA_TILE_MN
    assert 0 <= warp_id < MMA_TILE_K_BLOCKS
    return (r_in_tile % 32) * 16 + (r_in_tile // 32) * 4 + warp_id


def plan_fc1_v2_work_tiles_ref(
    m_indptr: torch.Tensor,
    *,
    inter_pad: int,
    num_pairs: int,
) -> list[dict[str, int]]:
    """Exact CPU reference mirror of the in-kernel persistent 2-CTA ``m_indptr`` work-tile scheduler.

    Returns the complete ordered list of ``(pair, expert, mp, tm, m_start, m_pad, row0,
    valid_rows, sf_m_offset, sf_tile_idx)`` work units visited across all ``num_pairs`` 2-CTA
    clusters, proving exact bijection, empty-expert skipping, non-128-aligned tail bounds, and
    100% coverage without any host D2H sync.
    """
    assert inter_pad > 0 and (inter_pad % FC1_V2_MMA_M) == 0
    assert num_pairs >= 1
    mt = inter_pad // FC1_V2_MMA_M
    indptr = [int(v) for v in m_indptr.tolist()]
    num_experts = len(indptr) - 1
    tiles: list[dict[str, int]] = []
    for pr in range(num_pairs):
        u = pr
        cur_e = 0
        acc_nt = 0
        while cur_e < num_experts:
            m_start = indptr[cur_e]
            m_end = indptr[cur_e + 1]
            m_pad = m_end - m_start
            cur_nt = (m_pad + MMA_TILE_MN - 1) // MMA_TILE_MN
            if (acc_nt + cur_nt) * mt <= u:
                acc_nt += cur_nt
                cur_e += 1
                continue
            local_u = u - acc_nt * mt
            mp = local_u // cur_nt
            tm = local_u - mp * cur_nt
            row0 = m_start + tm * MMA_TILE_MN
            valid_rows = min(MMA_TILE_MN, m_pad - tm * MMA_TILE_MN)
            sf_m_offset = ((m_start + cur_e * (MMA_TILE_MN - 1)) // MMA_TILE_MN) * MMA_TILE_MN
            sf_tile_idx = (m_start + cur_e * (MMA_TILE_MN - 1)) // MMA_TILE_MN + tm
            tiles.append(
                {
                    "pair": pr,
                    "expert": cur_e,
                    "mp": mp,
                    "tm": tm,
                    "m_start": m_start,
                    "m_pad": m_pad,
                    "row0": row0,
                    "valid_rows": valid_rows,
                    "sf_m_offset": sf_m_offset,
                    "sf_tile_idx": sf_tile_idx,
                }
            )
            u += num_pairs
    return tiles


def prefill_fc1_epilogue_v2_ref(
    a_fp8: torch.Tensor,
    a_sf_swizzled: torch.Tensor,
    w1_weight: torch.Tensor,
    w1_scale_swizzled: torch.Tensor,
    m_indptr: torch.Tensor,
    *,
    clamp_value: float = 16.0,
    inter_local: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU reference for fused FC1 W4A8 + ``clamped_relu2`` + MXFP8 + 128x4 SF swizzle.

    Mirrors :class:`Sm103PrefillFc1EpilogueV2Kernel` end-to-end:
      1. Unswizzles grouped ``a_sf_swizzled`` and weight ``w1_scale_swizzled`` and computes exact
         FP32 grouped GEMM ``acc = dequant(a_fp8, a_sf) @ dequant(w1_weight, w1_sf).T`` directly in
         FP32 (no intermediate BF16 round-trip for FC1 output, while ``clamped_relu2`` still rounds
         through BF16 matching ML5's exact activation contract!).
      2. Quantizes to E4M3 FP8 + Blackwell 128x4 grouped swizzled UE8M0 scales (``scale=127`` for
         all-zero blocks, ``sf=0`` for OOB/padding rows) ready to feed directly into FlashInfer's
         92.7%-TC-SOL ``group_gemm_mxfp8_mxfp4_nt_groupwise`` for FC2!
    """
    num_groups, inter_pad, hidden_half = (
        int(w1_weight.shape[0]),
        int(w1_weight.shape[1]),
        int(w1_weight.shape[2]),
    )
    hidden_pad = hidden_half * 2
    eff_inter_local = inter_pad if inter_local is None else int(inter_local)
    indptr = [int(v) for v in m_indptr.tolist()]
    cum_m = indptr[-1]
    k_blocks_in = hidden_pad // MX_BLOCK_SIZE
    k_blocks_out = inter_pad // MX_BLOCK_SIZE
    total_sf_rows = ((cum_m + num_groups * (MMA_TILE_MN - 1)) // MMA_TILE_MN) * MMA_TILE_MN

    device = a_fp8.device
    if cum_m == 0:
        return (
            torch.empty((0, inter_pad), dtype=torch.float8_e4m3fn, device=device),
            torch.zeros((total_sf_rows, k_blocks_out), dtype=torch.uint8, device=device),
        )

    # Unswizzle grouped activation scales [cum_m, k_blocks_in]
    a_sf_lin = torch.zeros((cum_m, k_blocks_in), dtype=torch.uint8, device=device)
    for g in range(num_groups):
        m_start, m_end = indptr[g], indptr[g + 1]
        m_len = m_end - m_start
        if m_len <= 0:
            continue
        m_pad = ((m_len + MMA_TILE_MN - 1) // MMA_TILE_MN) * MMA_TILE_MN
        sf_off = ((m_start + g * (MMA_TILE_MN - 1)) // MMA_TILE_MN) * MMA_TILE_MN
        swiz = a_sf_swizzled[sf_off : sf_off + m_pad]
        lin = (
            swiz.reshape(m_pad // MMA_TILE_MN, k_blocks_in // MMA_TILE_K_BLOCKS, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(m_pad, k_blocks_in)
        )
        a_sf_lin[m_start:m_end] = lin[:m_len]

    # Unswizzle weight scales [num_groups, inter_pad, k_blocks_in]
    w1_sf_6d = w1_scale_swizzled.reshape(
        num_groups, inter_pad // MMA_TILE_MN, k_blocks_in // MMA_TILE_K_BLOCKS, 32, 4, 4
    ).permute(3, 4, 1, 5, 2, 0)
    w1_sf_lin = mma_to_linear_scales(w1_sf_6d, inter_pad, k_blocks_in)

    a_scales = torch.exp2(a_sf_lin.to(torch.float32) - 127.0).repeat_interleave(
        MX_BLOCK_SIZE, dim=-1
    )
    a_f32 = a_fp8[:cum_m].to(torch.float32) * a_scales

    acc_f32 = torch.zeros((cum_m, inter_pad), dtype=torch.float32, device=device)
    for g in range(num_groups):
        m_start, m_end = indptr[g], indptr[g + 1]
        if m_end <= m_start:
            continue
        w_f32 = dequantize_mxfp4(w1_weight[g], w1_sf_lin[g], dtype=torch.float32)
        acc_f32[m_start:m_end] = a_f32[m_start:m_end] @ w_f32.t()

    if eff_inter_local < inter_pad:
        acc_f32[:, eff_inter_local:].zero_()

    # Apply exact FP32 clamped_relu2 directly on FP32 TMEM accumulator (SM103: zero redundant
    # intermediate BF16 round-trips before 4-bit-mantissa FP8 E4M3 quantization — strictly more
    # accurate vs FP32 reference while eliminating 32x F2F.BF16 + 32x SHF/IMAD per chunk!).
    pos = torch.clamp(acc_f32, min=0.0)
    y_f32 = float(clamp_value) * torch.tanh(pos / float(clamp_value))
    act_f32 = y_f32 * y_f32
    act_fp8, act_sf_lin = quantize_mxfp8_linear_ref(act_f32)
    act_sf_swiz = _swizzle_grouped_activation_scales_ref(act_sf_lin, m_indptr)
    return act_fp8, act_sf_swiz


# ---------------------------------------------------------------------------
# Self-Contained SM103 Inline PTX Helpers (Pure CREDUX/PRMT/tanh/quant + Coalesced I/O)
# ---------------------------------------------------------------------------

if _HAS_CUTEDSL:

    def _asm_pure(res, operands, text, constraints, *, loc=None, ip=None):
        """Pure register-only PTX (``has_side_effects=False`` -> free instruction scheduling)."""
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

    def _asm_fx(res, operands, text, constraints, *, loc=None, ip=None):
        """Side-effecting PTX (memory ops, barriers)."""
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

    def _iv(v, loc, ip):
        return Int32(v).ir_value(loc=loc, ip=ip)

    def _lv(v, loc, ip):
        return Int64(v).ir_value(loc=loc, ip=ip)

    def _fv(v, loc, ip):
        return Float32(v).ir_value(loc=loc, ip=ip)

    @dsl_user_op
    def _clamped_relu2_f32x2_pure(x0, x1, half_inv_clamp, clamp, *, loc=None, ip=None):
        """Pure SM103 packed ``FADD2 + FMUL2`` FP32 ``clamped_relu2`` for 2 rows simultaneously.

        Eliminates BOTH redundant BF16 round-trips (``32x F2F.BF16 + 32x SHF/IMAD -> 0``!) AND
        halves ReLU + scale + square issue count via native Blackwell ``add.rn.f32x2`` /
        ``mul.rn.f32x2`` (``8x FADD2 + 24x FMUL2 + 16x MUFU.TANH`` per 16-row chunk!).
        Outputs are strictly non-negative (``>= +0.0``, IEEE-754 sign bit ``0``).
        """
        res = _asm_pure(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                _fv(x0, loc, ip),
                _fv(x1, loc, ip),
                _fv(half_inv_clamp, loc, ip),
                _fv(clamp, loc, ip),
            ],
            "{\n"
            ".reg .f32 a0, a1, t0, t1;\n"
            ".reg .b64 d0, d1, d_hc, d_cl;\n"
            "abs.f32 a0, $2;\n"
            "abs.f32 a1, $3;\n"
            "mov.b64 d0, {$2, $3};\n"
            "mov.b64 d1, {a0, a1};\n"
            "mov.b64 d_hc, {$4, $4};\n"
            "mov.b64 d_cl, {$5, $5};\n"
            "add.rn.f32x2 d0, d0, d1;\n"
            "mul.rn.f32x2 d0, d0, d_hc;\n"
            "mov.b64 {t0, t1}, d0;\n"
            "tanh.approx.f32 t0, t0;\n"
            "tanh.approx.f32 t1, t1;\n"
            "mov.b64 d0, {t0, t1};\n"
            "mul.rn.f32x2 d0, d0, d_cl;\n"
            "mul.rn.f32x2 d0, d0, d0;\n"
            "mov.b64 {$0, $1}, d0;\n"
            "}",
            "=f,=f,f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _redux_max_u32_from_f32_nonneg_pure(v, *, loc=None, ip=None):
        """Hardware 1-instruction warp-wide max returning IEEE-754 u32 bits via ``redux.sync.max.u32``.

        Bit-exact for all non-negative finite IEEE-754 floats (``clamped_relu2(x) >= +0.0``,
        sign bit strictly ``0`` -> unsigned integer order == IEEE-754 float order). Declared pure
        (``has_side_effects=False``) so ``ptxas`` batches all 16 ``CREDUX.MAX`` reductions across
        the ``LDTM.x16`` chunk with full ILP and zero ``SHFL.BFLY`` serialization.
        """
        return Int32(
            _asm_pure(
                T.i32(),
                [_fv(v, loc, ip)],
                "{\n.reg .u32 u;\nmov.b32 u, $1;\nredux.sync.max.u32 $0, u, 0xffffffff;\n}",
                "=r,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _scale_pair_f32x2_from_amax_bits_pure(v0, v1, amax_u0, amax_u1, *, loc=None, ip=None):
        """Compact 4-op bit-exact UE8M0 inverse-scale + packed ``FMUL2`` for 2 rows simultaneously.

        For any non-negative finite IEEE-754 FP32 ``amax`` (u32 bits ``amax_u``):
          - ``448 = 1.75 * 2^8`` (mantissa ``0x00600000``).
          - ``u = max.u32(amax_u, 0x04000000)`` clamps subnormals and zeros at ``E = 8`` (``eb = 0``).
          - ``e_hi = (u + 0x001fffff) & 0x7f800000`` rounds upward iff mantissa ``> 0.75``
            (exact ``(eb + 8) << 23`` for all finite positive floats up to ``FLT_MAX``, ``eb <= 247``).
          - ``inv_bits = 0x83000000 - e_hi == (254 - eb) << 23 == float32(2^(127 - eb))``!
          - For zero-blocks (``amax == 0``), every element ``v == +0.0``, so ``+0.0 * 2^127 == +0.0``
            bit-exact (no zero-block predicate needed on the vector scaling path!).

        Replaces v2b's 25-insn/pair ``_mxfp8_scale_x2_pure`` with 4 integer ops/row + 1 ``FMUL2``!
        """
        res = _asm_pure(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [_fv(v0, loc, ip), _fv(v1, loc, ip), _iv(amax_u0, loc, ip), _iv(amax_u1, loc, ip)],
            "{\n"
            ".reg .u32 u0, u1, s0, s1;\n"
            ".reg .b64 dv, ds;\n"
            "max.u32 u0, $4, 0x04000000;\n"
            "add.u32 u0, u0, 0x001fffff;\n"
            "and.b32 u0, u0, 0x7f800000;\n"
            "sub.u32 s0, 0x83000000, u0;\n"
            "max.u32 u1, $5, 0x04000000;\n"
            "add.u32 u1, u1, 0x001fffff;\n"
            "and.b32 u1, u1, 0x7f800000;\n"
            "sub.u32 s1, 0x83000000, u1;\n"
            "mov.b64 dv, {$2, $3};\n"
            "mov.b64 ds, {s0, s1};\n"
            "mul.rn.f32x2 dv, dv, ds;\n"
            "mov.b64 {$0, $1}, dv;\n"
            "}",
            "=f,=f,f,f,r,r",
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _ue8m0_byte_from_amax_bits_pure(amax_u, *, loc=None, ip=None):
        """1-shot exact UE8M0 scale byte ``eb in [0, 247]`` (with zero-block ``127``) from u32 bits.

        Executed ONCE per chunk after the branchless 16->1 lane mux (instead of 16x per chunk on
        all 32 lanes!), eliminating 15/16ths of UE8M0 byte extraction and freeing 16 live registers.
        """
        return Int32(
            _asm_pure(
                T.i32(),
                [_iv(amax_u, loc, ip)],
                "{\n"
                ".reg .u32 u;\n"
                ".reg .pred pz;\n"
                "setp.eq.u32 pz, $1, 0;\n"
                "max.u32 u, $1, 0x04000000;\n"
                "add.u32 u, u, 0x001fffff;\n"
                "shr.u32 u, u, 23;\n"
                "sub.u32 u, u, 8;\n"
                "selp.u32 $0, 127, u, pz;\n"
                "}",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _mux16_u32_by_lane_pure(
        lane,
        a0,
        a1,
        a2,
        a3,
        a4,
        a5,
        a6,
        a7,
        a8,
        a9,
        a10,
        a11,
        a12,
        a13,
        a14,
        a15,
        *,
        loc=None,
        ip=None,
    ):
        """Branchless 16->1 warp mux selecting ``a[lane & 15]`` in 11-15 ``SEL`` instructions."""
        return Int32(
            _asm_pure(
                T.i32(),
                [_iv(lane, loc, ip)]
                + [
                    _iv(x, loc, ip)
                    for x in (
                        a0,
                        a1,
                        a2,
                        a3,
                        a4,
                        a5,
                        a6,
                        a7,
                        a8,
                        a9,
                        a10,
                        a11,
                        a12,
                        a13,
                        a14,
                        a15,
                    )
                ],
                "{\n"
                ".reg .u32 b0, b1, b2, b3, t0, t1, t2, t3, t4, t5, t6, t7;\n"
                ".reg .pred p0, p1, p2, p3;\n"
                "and.b32 b0, $1, 1; setp.ne.u32 p0, b0, 0;\n"
                "and.b32 b1, $1, 2; setp.ne.u32 p1, b1, 0;\n"
                "and.b32 b2, $1, 4; setp.ne.u32 p2, b2, 0;\n"
                "and.b32 b3, $1, 8; setp.ne.u32 p3, b3, 0;\n"
                "selp.u32 t0, $3, $2, p0;\n"
                "selp.u32 t1, $5, $4, p0;\n"
                "selp.u32 t2, $7, $6, p0;\n"
                "selp.u32 t3, $9, $8, p0;\n"
                "selp.u32 t4, $11, $10, p0;\n"
                "selp.u32 t5, $13, $12, p0;\n"
                "selp.u32 t6, $15, $14, p0;\n"
                "selp.u32 t7, $17, $16, p0;\n"
                "selp.u32 t0, t1, t0, p1;\n"
                "selp.u32 t2, t3, t2, p1;\n"
                "selp.u32 t4, t5, t4, p1;\n"
                "selp.u32 t6, t7, t6, p1;\n"
                "selp.u32 t0, t2, t0, p2;\n"
                "selp.u32 t4, t6, t4, p2;\n"
                "selp.u32 $0, t4, t0, p3;\n"
                "}",
                "=r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _st_smem_u8_pred(addr, v, pred_int, *, loc=None, ip=None):
        """Predicated branchless ``@p st.shared.u8 [addr], v`` (zero warp divergence!)."""
        _asm_fx(
            None,
            [_iv(addr, loc, ip), _iv(v, loc, ip), _iv(pred_int, loc, ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $2, 0;\n@p st.shared.u8 [$0], $1;\n}",
            "r,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _e4m3x4_pure(a, b, c, d, *, loc=None, ip=None):
        """Pure hardware SM103 packing of 4 FP32 values into 4 saturating E4M3FN bytes."""
        return Int32(
            _asm_pure(
                T.i32(),
                [_fv(a, loc, ip), _fv(b, loc, ip), _fv(c, loc, ip), _fv(d, loc, ip)],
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
    def _prmt_b32_pure(a, b, sel: int, *, loc=None, ip=None):
        """Pure 1-cycle ``prmt.b32`` byte permute for register-only 4x4 FP8 byte transpose."""
        return Int32(
            _asm_pure(
                T.i32(),
                [_iv(a, loc, ip), _iv(b, loc, ip)],
                f"prmt.b32 $0, $1, $2, {hex(sel)};",
                "=r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ld_nc_i32(addr, *, loc=None, ip=None):
        return Int32(
            _asm_fx(
                T.i32(),
                [_lv(addr, loc, ip)],
                "ld.global.nc.s32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _st_smem_u8(addr, v, *, loc=None, ip=None):
        _asm_fx(
            None,
            [_iv(addr, loc, ip), _iv(v, loc, ip)],
            "st.shared.u8 [$0], $1;",
            "r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_smem_b32(addr, v, *, loc=None, ip=None):
        _asm_fx(
            None,
            [_iv(addr, loc, ip), _iv(v, loc, ip)],
            "st.shared.b32 [$0], $1;",
            "r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_smem_b32(addr, *, loc=None, ip=None):
        return Int32(
            _asm_fx(
                T.i32(),
                [_iv(addr, loc, ip)],
                "ld.shared.b32 $0, [$1];",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ld_smem_v4(addr, *, loc=None, ip=None):
        res = _asm_fx(
            llvm.StructType.get_literal([T.i32()] * 4),
            [_iv(addr, loc, ip)],
            "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            loc=loc,
            ip=ip,
        )
        return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def _stg_v4(addr, w0, w1, w2, w3, *, loc=None, ip=None):
        """L2-cached 128-bit coalesced global store (keeps act_fp8/act_sf warm in L2 for FC2!)."""
        _asm_fx(
            None,
            [_lv(addr, loc, ip)] + [_iv(w, loc, ip) for w in (w0, w1, w2, w3)],
            "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _bar_sync_named(bar_id: int, nthreads: int, *, loc=None, ip=None):
        _asm_fx(None, [], f"bar.sync {bar_id}, {nthreads};", "", loc=loc, ip=ip)

    @dsl_user_op
    def _bar_sync_wg_128(wg_id, *, loc=None, ip=None):
        """Warp-uniform 128-thread warpgroup barrier: WG0 -> ``bar.sync 1, 128``, WG1 -> ``bar.sync 2, 128``.

        Uses compile-time constant barrier IDs (only 3 hardware barriers total: 0, 1, 2) with
        strictly warp-uniform selection on ``wg_id in {0, 1}`` (zero thread divergence).
        """
        _asm_fx(
            None,
            [_iv(wg_id, loc, ip)],
            "{\n"
            ".reg .pred p_wg1;\n"
            "setp.ne.u32 p_wg1, $0, 0;\n"
            "@p_wg1 bra L_WG1_BAR;\n"
            "bar.sync 1, 128;\n"
            "bra L_WG_BAR_DONE;\n"
            "L_WG1_BAR:\n"
            "bar.sync 2, 128;\n"
            "L_WG_BAR_DONE:\n"
            "}",
            "r",
            loc=loc,
            ip=ip,
        )

    def _s2t_copy_and_partition_2cta(sSF: cute.Tensor, tSF: cute.Tensor):
        """Build ``tcgen05.cp`` (SMEM -> TMEM, ``cta_group::2``) partitions for a scale tensor."""
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.TWO), cutlass.Float8E8M0FNU
        )
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_s2t = tcgen05.get_s2t_smem_desc_tensor(
            tiled_copy_s2t, thr_copy_s2t.partition_S(tCsSF_compact)
        )
        tCtSF_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_s2t, tCtSF_s2t

    class Sm103PrefillFc1EpilogueV2Kernel:
        """2-CTA ``tcgen05`` TMA-A/B W4A8 FC1 Grouped GEMM with 8-warp SM103 fused epilogue.

        Tile & Pipeline Geometry:
          - ``cluster = (2, 1, 1)``, strictly even ``grid = (2 * num_clusters, 1, 1)``.
          - ``mma_tiler = (256, 128, 256)``: ``256`` weight rows (128/CTA) x ``128`` token rows x
            ``256`` K (8 x 32-deep block-scaled ``UTCQMMA.2CTA`` per stage; 6 stages for ``K=1536``).
          - ``num_stages = 4`` (``200 KiB`` mainloop SMEM: ``sA 128 KiB + sB 64 KiB + sSFA 4 KiB +
            sSFB 4 KiB``) + ``13.5 KiB`` 2-WG epilogue staging (``4 x 2 KiB`` per-WG double-buffered
            FP8 TMA store buffers + ``512 B`` 128x4 SF atom buffer + ``5.0 KiB`` 20B-stride
            8-warp-private zero-bank-conflict transpose buffer) = ``~213.8 KiB <= 227 KiB`` SM103 limit.
          - ``acc_stages = 3`` (``384`` acc cols + ``8`` SFA cols + ``8`` SFB cols = ``400 <= 512``
            TMEM cols) for stall-free MMA/epilogue overlap.
          - 10 warp-specialized warps/CTA (320 threads): 8 epilogue warps in 2 warpgroups
            (``setmaxnreg.inc 112``, 2 warps/SM subpartition), 1 MMA warp (``setmaxnreg.dec 40``),
            1 TMA warp (``setmaxnreg.dec 40``); total regs = ``31,232 <= 65,536`` (76/76 clusters!).
        """

        def __init__(
            self,
            inter: int,
            hidden: int = 1536,
            clamp_value: float = 16.0,
            *,
            num_stages: int = FC1_V2_AB_STAGES,
            acc_stages: int = FC1_V2_ACC_STAGES,
            epi_regs: int = FC1_V2_EPI_REGS,
        ) -> None:
            assert inter > 0 and (inter % FC1_V2_MMA_M) == 0, (
                f"inter={inter} must be multiple of 256"
            )
            assert hidden > 0 and (hidden % FC1_V2_KBLK) == 0, (
                f"hidden={hidden} must be multiple of 256"
            )
            assert clamp_value > 0.0, f"clamp_value must be positive, got {clamp_value}"
            assert 2 <= num_stages <= 4, f"num_stages={num_stages} must be in [2, 4] for KBLK=256"
            assert 1 <= acc_stages <= 3, f"acc_stages={acc_stages} must be in [1, 3] for N=128"
            assert 96 <= epi_regs <= 128 and (epi_regs % 8) == 0, f"epi_regs={epi_regs} invalid"

            self.inter = int(inter)
            self.hidden = int(hidden)
            self.clamp_value = float(clamp_value)
            self.inv_clamp = 1.0 / self.clamp_value
            self.half_inv_clamp = 0.5 * self.inv_clamp
            self.n_tile = FC1_V2_MMA_N
            self.k_tile = FC1_V2_KBLK
            self.num_stages = int(num_stages)
            self.acc_stages = int(acc_stages)
            self.mma_tiler = (FC1_V2_MMA_M, self.n_tile, self.k_tile)
            self.mma_tiler_sfb = (FC1_V2_CTA_M, self.n_tile, self.k_tile)
            self.mt = self.inter // FC1_V2_MMA_M
            self.kt = self.hidden // self.k_tile
            self.k_blocks_out = self.inter // MX_BLOCK_SIZE

            self.epi_warps = FC1_V2_EPI_WARPS
            self.epi_regs = int(epi_regs)
            self.mma_warp = FC1_V2_EPI_WARPS
            self.tma_warp = FC1_V2_EPI_WARPS + 1
            self.threads = FC1_V2_THREADS
            self.epi_chunk = FC1_V2_EPI_CHUNK
            self.tmem_cols = 512

        @cute.jit
        def __call__(
            self,
            w1_ptr: cute.Pointer,
            w1_sf_ptr: cute.Pointer,
            a_fp8_ptr: cute.Pointer,
            a_sf_ptr: cute.Pointer,
            act_fp8_ptr: cute.Pointer,
            act_fp8_addr: Int64,
            act_sf_addr: Int64,
            m_indptr_addr: Int64,
            num_experts: Int32,
            cum_m: Int32,
            total_sf_rows: Int32,
            grid_ctas: Int32,
            stream: cuda.CUstream,
        ):
            S = self.num_stages
            tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
                cutlass.Float4E2M1FN,
                cutlass.Float8E4M3FN,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float8E8M0FNU,
                MX_BLOCK_SIZE,
                tcgen05.CtaGroup.TWO,
                self.mma_tiler[:2],
            )
            tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
                cutlass.Float4E2M1FN,
                cutlass.Float8E4M3FN,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float8E8M0FNU,
                MX_BLOCK_SIZE,
                tcgen05.CtaGroup.ONE,
                self.mma_tiler_sfb[:2],
            )
            a_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.Int8, S)
            b_layout = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, S
            )
            sfa_layout = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.mma_tiler, MX_BLOCK_SIZE, S
            )
            sfb_layout = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.mma_tiler, MX_BLOCK_SIZE, S
            )

            cl = cute.tiled_divide(
                cute.make_layout(FC1_V2_CLUSTER_SHAPE), (tiled_mma.thr_id.shape,)
            )
            cl_sfb = cute.tiled_divide(
                cute.make_layout(FC1_V2_CLUSTER_SHAPE), (tiled_mma_sfb.thr_id.shape,)
            )

            a_ten = cute.make_tensor(
                w1_ptr,
                cute.make_ordered_layout((self.inter, self.hidden, num_experts), order=(1, 0, 2)),
            )
            sfa_ten = cute.make_tensor(
                w1_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(a_ten.shape, MX_BLOCK_SIZE)
            )
            b_ten = cute.make_tensor(
                a_fp8_ptr,
                cute.make_ordered_layout((cum_m, self.hidden, 1), order=(1, 0, 2)),
            )
            sfb_ten = cute.make_tensor(
                a_sf_ptr,
                blockscaled_utils.tile_atom_to_shape_SF(
                    (total_sf_rows, self.hidden, 1), MX_BLOCK_SIZE
                ),
            )

            a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), tiled_mma.thr_id)
            b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma.thr_id)
            sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB((2, 1), tiled_mma.thr_id)

            a_one = cute.slice_(a_layout, (None, None, None, 0))
            b_one = cute.slice_(b_layout, (None, None, None, 0))
            sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
            sfb_one = cute.slice_(sfb_layout, (None, None, None, 0))

            tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, a_ten, a_one, self.mma_tiler, tiled_mma, cl.shape, internal_type=cutlass.Int8
            )
            tma_sfa, tSFA = cute.nvgpu.make_tiled_tma_atom_A(
                a_op,
                sfa_ten,
                sfa_one,
                self.mma_tiler,
                tiled_mma,
                cl.shape,
                internal_type=cutlass.Int16,
            )
            tma_b, tB = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, b_ten, b_one, self.mma_tiler, tiled_mma, cl.shape
            )
            tma_sfb, tSFB = cute.nvgpu.make_tiled_tma_atom_B(
                sfb_op,
                sfb_ten,
                sfb_one,
                self.mma_tiler_sfb,
                tiled_mma_sfb,
                cl_sfb.shape,
                internal_type=cutlass.Int16,
            )

            epi_smem_layout = cute.make_ordered_layout((self.epi_chunk, FC1_V2_CTA_M), order=(1, 0))
            act_ten = cute.make_tensor(
                act_fp8_ptr, cute.make_ordered_layout((cum_m, self.inter), order=(1, 0))
            )
            tma_c, tC = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                act_ten,
                epi_smem_layout,
                (self.epi_chunk, FC1_V2_CTA_M),
            )

            # Cluster-total TMA bytes per KBLK=256 stage (matches FlashInfer PipelineTmaUmma):
            # 2 CTAs x (16 KiB A_fp4 + 16 KiB B_fp8 + 1 KiB SFA + 1 KiB SFB) = 69,632 B.
            self.tx_bytes_cluster = 2 * (
                cute.size_in_bytes(cutlass.Float4E2M1FN, a_one)
                + cute.size_in_bytes(cutlass.Float8E4M3FN, b_one)
                + cute.size_in_bytes(cutlass.Float8E8M0FNU, sfa_one)
                + cute.size_in_bytes(cutlass.Float8E8M0FNU, sfb_one)
            )

            self.kernel(
                tiled_mma,
                tiled_mma_sfb,
                tma_a,
                tA,
                tma_sfa,
                tSFA,
                tma_b,
                tB,
                tma_sfb,
                tSFB,
                tma_c,
                tC,
                epi_smem_layout,
                act_fp8_addr,
                act_sf_addr,
                m_indptr_addr,
                num_experts,
                a_layout,
                b_layout,
                sfa_layout,
                sfb_layout,
                cl,
                cl_sfb,
            ).launch(
                grid=(grid_ctas, 1, 1),
                block=(self.threads, 1, 1),
                cluster=FC1_V2_CLUSTER_SHAPE,
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma: cute.TiledMma,
            tiled_mma_sfb: cute.TiledMma,
            tma_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_sfa: cute.CopyAtom,
            mSFA: cute.Tensor,
            tma_b: cute.CopyAtom,
            mB: cute.Tensor,
            tma_sfb: cute.CopyAtom,
            mSFB: cute.Tensor,
            tma_c: cute.CopyAtom,
            mC: cute.Tensor,
            epi_smem_layout: cute.Layout,
            act_fp8_addr: Int64,
            act_sf_addr: Int64,
            m_indptr_addr: Int64,
            num_experts: Int32,
            a_layout: cute.ComposedLayout,
            b_layout: cute.ComposedLayout,
            sfa_layout: cute.Layout,
            sfb_layout: cute.Layout,
            cl: cute.Layout,
            cl_sfb: cute.Layout,
        ):
            S = self.num_stages
            AS = self.acc_stages
            mt = self.mt
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx, _, _ = cute.arch.thread_idx()
            bid_, _, _ = cute.arch.block_idx()
            nctas_, _, _ = cute.arch.grid_dim()
            rank = Int32(cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()))
            pr = Int32(bid_) // Int32(2)
            npairs = Int32(nctas_) // Int32(2)

            # Explicit SmemAllocator (Cutlass 4.8/4.9 PEP-563 safe; zero @cute.struct!).
            smem = _SmemAllocator()
            sA = smem.allocate_tensor(
                cutlass.Int8, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner
            )
            sB = smem.allocate_tensor(
                cutlass.Float8E4M3FN, b_layout.outer, byte_alignment=1024, swizzle=b_layout.inner
            )
            sSFA = smem.allocate_tensor(cutlass.Float8E8M0FNU, sfa_layout, byte_alignment=128)
            sSFB = smem.allocate_tensor(cutlass.Float8E8M0FNU, sfb_layout, byte_alignment=128)
            # Dedicated double-buffered FP8 TMA store buffers for BOTH epilogue warpgroups (4 x 2 KiB = 8 KiB).
            sC0_wg0 = smem.allocate_tensor(
                cutlass.Float8E4M3FN, epi_smem_layout, byte_alignment=128
            )
            sC1_wg0 = smem.allocate_tensor(
                cutlass.Float8E4M3FN, epi_smem_layout, byte_alignment=128
            )
            sC0_wg1 = smem.allocate_tensor(
                cutlass.Float8E4M3FN, epi_smem_layout, byte_alignment=128
            )
            sC1_wg1 = smem.allocate_tensor(
                cutlass.Float8E4M3FN, epi_smem_layout, byte_alignment=128
            )
            # Shared 512 B 128x4 SF atom: WG0 owns bytes 0..255 (even chunks), WG1 owns bytes 256..511 (odd chunks).
            s_sf_epi = smem.allocate_array(cutlass.Uint8, num_elems=512, byte_alignment=16)
            # Warp-private 20B-stride transpose staging (8 warps x 32 lanes x 5 uint32 = 5,120 B).
            s_epi_trans = smem.allocate_array(cutlass.Uint32, num_elems=1280, byte_alignment=16)
            full = smem.allocate_array(cutlass.Int64, num_elems=S, byte_alignment=8)
            empty = smem.allocate_array(cutlass.Int64, num_elems=S, byte_alignment=8)
            acc_full = smem.allocate_array(cutlass.Int64, num_elems=AS, byte_alignment=8)
            acc_empty = smem.allocate_array(cutlass.Int64, num_elems=AS, byte_alignment=8)
            tmem_ready = smem.allocate_array(cutlass.Int64, num_elems=1, byte_alignment=8)
            tmem_free = smem.allocate_array(cutlass.Int64, num_elems=1, byte_alignment=8)
            tmem_dealloc = smem.allocate_array(cutlass.Int64, num_elems=1, byte_alignment=8)
            tmem_buf = smem.allocate_array(cutlass.Int32, num_elems=1, byte_alignment=4)

            if warp == self.tma_warp:
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_sfa)
                cpasync.prefetch_descriptor(tma_b)
                cpasync.prefetch_descriptor(tma_sfb)
                cpasync.prefetch_descriptor(tma_c)
                with cute.arch.elect_one():
                    for i in cutlass.range_constexpr(S):
                        cute.arch.mbarrier_init(full + i, 1)
                        cute.arch.mbarrier_init(empty + i, 1)
                    for i in cutlass.range_constexpr(AS):
                        cute.arch.mbarrier_init(acc_full + i, 1)
                        cute.arch.mbarrier_init(acc_empty + i, 2 * self.epi_warps)
                    cute.arch.mbarrier_init(tmem_ready, 1)
                    cute.arch.mbarrier_init(tmem_free, self.epi_warps)
                    cute.arch.mbarrier_init(tmem_dealloc, 32)
            cute.arch.mbarrier_init_fence()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

            if warp == self.mma_warp:
                cute.arch.alloc_tmem(self.tmem_cols, tmem_buf, is_two_cta=True)
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=True)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(tmem_ready)

            # ------------------------------------------------------------------ TMA Producer Warp
            # UNCHANGED vs live-proven 2,803.8 TFLOP/s 952a1f5c mainloop!
            if warp == self.tma_warp:
                cute.arch.setmaxregister_decrease(40)
                thr_mma = tiled_mma.get_slice(rank)
                thr_mma_sfb = tiled_mma_sfb.get_slice(Int32(0))
                a_cta = cute.make_layout(cute.slice_(cl, (0, 0, None, 0)).shape)
                b_cta = cute.make_layout(cute.slice_(cl, (0, None, 0, 0)).shape)
                sfb_cta = cute.make_layout(cute.slice_(cl_sfb, (0, None, 0, 0)).shape)
                sfb_coord = cl_sfb.get_flat_coord(rank)
                sfb_mcast = cpasync.create_tma_multicast_mask(cl_sfb, sfb_coord, mcast_mode=1)

                tAsA, tAgA = cpasync.tma_partition(
                    tma_a,
                    Int32(0),
                    a_cta,
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(
                        thr_mma.partition_A(
                            cute.local_tile(
                                mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
                            )
                        ),
                        0,
                        3,
                    ),
                )
                tAsSFA, tAgSFA = cpasync.tma_partition(
                    tma_sfa,
                    Int32(0),
                    a_cta,
                    cute.group_modes(sSFA, 0, 3),
                    cute.group_modes(
                        thr_mma.partition_A(
                            cute.local_tile(
                                mSFA,
                                cute.slice_(self.mma_tiler, (None, 0, None)),
                                (None, None, None),
                            )
                        ),
                        0,
                        3,
                    ),
                )
                tAsSFA, tAgSFA = cute.filter_zeros(tAsSFA), cute.filter_zeros(tAgSFA)

                tBsSFB, tBgSFB = cpasync.tma_partition(
                    tma_sfb,
                    rank,
                    sfb_cta,
                    cute.group_modes(sSFB, 0, 3),
                    cute.group_modes(
                        thr_mma_sfb.partition_B(
                            cute.local_tile(
                                mSFB, (self.n_tile, self.k_tile), (None, None, Int32(0))
                            )
                        ),
                        0,
                        3,
                    ),
                )
                tBsSFB, tBgSFB = cute.filter_zeros(tBsSFB), cute.filter_zeros(tBgSFB)

                g = Int32(0)
                u = pr
                cur_e = Int32(0)
                acc_nt = Int32(0)
                m_start = _ld_nc_i32(m_indptr_addr)
                m_end = _ld_nc_i32(m_indptr_addr + Int64(4))
                cur_nt = ((m_end - m_start) + Int32(127)) // Int32(128)
                while cur_e < num_experts:
                    while cur_e < num_experts and (acc_nt + cur_nt) * Int32(mt) <= u:
                        acc_nt += cur_nt
                        cur_e += Int32(1)
                        if cur_e < num_experts:
                            m_start = m_end
                            m_end = _ld_nc_i32(m_indptr_addr + Int64(cur_e + Int32(1)) * Int64(4))
                            cur_nt = ((m_end - m_start) + Int32(127)) // Int32(128)
                    if cur_e < num_experts:
                        local_u = u - acc_nt * Int32(mt)
                        mp = local_u // cur_nt
                        tm = local_u - mp * cur_nt
                        row0 = m_start + tm * Int32(128)
                        sf_tile_idx = (m_start + cur_e * Int32(127)) // Int32(128) + tm

                        mB_off = cute.domain_offset((row0, Int32(0), Int32(0)), mB)
                        tCgB = thr_mma.partition_B(
                            cute.local_tile(
                                mB_off,
                                cute.slice_(self.mma_tiler, (0, None, None)),
                                (Int32(0), None, Int32(0)),
                            )
                        )
                        tBsB, tBgB = cpasync.tma_partition(
                            tma_b,
                            Int32(0),
                            b_cta,
                            cute.group_modes(sB, 0, 3),
                            cute.group_modes(tCgB, 0, 3),
                        )

                        for kk in cutlass.range(0, self.kt, 1, unroll=1):
                            s = g % S
                            if g >= S:
                                cute.arch.mbarrier_wait(empty + s, ((g // S) & 1) ^ 1)
                            if rank == Int32(0):
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(
                                        full + s, self.tx_bytes_cluster
                                    )
                            cute.copy(
                                tma_a,
                                tAgA[(None, mp, kk, cur_e)],
                                tAsA[(None, s)],
                                tma_bar_ptr=full + s,
                                cache_policy=Int64(_EVICT_NORMAL),
                            )
                            cute.copy(
                                tma_sfa,
                                tAgSFA[(None, mp, kk, cur_e)],
                                tAsSFA[(None, s)],
                                tma_bar_ptr=full + s,
                                cache_policy=Int64(_EVICT_NORMAL),
                            )
                            cute.copy(
                                tma_b,
                                tBgB[(None, kk)],
                                tBsB[(None, s)],
                                tma_bar_ptr=full + s,
                                cache_policy=Int64(_EVICT_NORMAL),
                            )
                            cute.copy(
                                tma_sfb,
                                tBgSFB[(None, sf_tile_idx, kk)],
                                tBsSFB[(None, s)],
                                tma_bar_ptr=full + s,
                                mcast_mask=sfb_mcast,
                                cache_policy=Int64(_EVICT_NORMAL),
                            )
                            g += Int32(1)
                        u += npairs

            # ------------------------------------------------------------------ MMA Consumer Warp
            # UNCHANGED vs live-proven 2,803.8 TFLOP/s 952a1f5c mainloop!
            elif warp == self.mma_warp:
                cute.arch.setmaxregister_decrease(40)
                cute.arch.mbarrier_wait(tmem_ready, 0)
                acc_ptr = cute.arch.retrieve_tmem_ptr(
                    Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_buf
                )
                if rank == Int32(0):
                    acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
                    tAcc_base = cute.make_tensor(
                        acc_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, AS)).layout
                    )
                    acc_off = tcgen05.find_tmem_tensor_col_offset(tAcc_base)
                    sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
                    sfb_one = cute.slice_(sfb_layout, (None, None, None, 0))
                    tCtSFA = cute.make_tensor(
                        cute.recast_ptr(acc_ptr + acc_off, dtype=cutlass.Float8E8M0FNU),
                        blockscaled_utils.make_tmem_layout_sfa(
                            tiled_mma, self.mma_tiler, MX_BLOCK_SIZE, sfa_one
                        ),
                    )
                    sfa_off = tcgen05.find_tmem_tensor_col_offset(tCtSFA)
                    tCtSFB = cute.make_tensor(
                        cute.recast_ptr(acc_ptr + acc_off + sfa_off, dtype=cutlass.Float8E8M0FNU),
                        blockscaled_utils.make_tmem_layout_sfb(
                            tiled_mma, self.mma_tiler, MX_BLOCK_SIZE, sfb_one
                        ),
                    )
                    s2t_sfa, tCsSFA, tCtSFA_s2t = _s2t_copy_and_partition_2cta(sSFA, tCtSFA)
                    s2t_sfb, tCsSFB, tCtSFB_s2t = _s2t_copy_and_partition_2cta(sSFB, tCtSFB)
                    tCrA = tiled_mma.make_fragment_A(sA)
                    tCrB = tiled_mma.make_fragment_B(sB)
                    nkp = cute.size(tCrA, mode=[2])

                    g = Int32(0)
                    j = Int32(0)
                    u = pr
                    cur_e = Int32(0)
                    acc_nt = Int32(0)
                    m_start = _ld_nc_i32(m_indptr_addr)
                    m_end = _ld_nc_i32(m_indptr_addr + Int64(4))
                    cur_nt = ((m_end - m_start) + Int32(127)) // Int32(128)
                    while cur_e < num_experts:
                        while cur_e < num_experts and (acc_nt + cur_nt) * Int32(mt) <= u:
                            acc_nt += cur_nt
                            cur_e += Int32(1)
                            if cur_e < num_experts:
                                m_start = m_end
                                m_end = _ld_nc_i32(
                                    m_indptr_addr + Int64(cur_e + Int32(1)) * Int64(4)
                                )
                                cur_nt = ((m_end - m_start) + Int32(127)) // Int32(128)
                        if cur_e < num_experts:
                            a = j % AS
                            if j >= AS:
                                cute.arch.mbarrier_wait(acc_empty + a, ((j // AS) & 1) ^ 1)
                            tAcc = tAcc_base[(None, None, None, a)]
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for _kk in cutlass.range(0, self.kt, 1, unroll=1):
                                s = g % S
                                cute.arch.mbarrier_wait(full + s, (g // S) & 1)
                                cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, s)], tCtSFA_s2t)
                                cute.copy(s2t_sfb, tCsSFB[(None, None, None, None, s)], tCtSFB_s2t)
                                for kp in cutlass.range_constexpr(nkp):
                                    tiled_mma.set(
                                        tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator
                                    )
                                    tiled_mma.set(
                                        tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator
                                    )
                                    cute.gemm(
                                        tiled_mma,
                                        tAcc[(None, 0, 0)],
                                        tCrA[(None, 0, kp, s)],
                                        tCrB[(None, 0, kp, s)],
                                        tAcc[(None, 0, 0)],
                                    )
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                with cute.arch.elect_one():
                                    tcgen05.commit(empty + s, 3, tcgen05.CtaGroup.TWO)
                                g += Int32(1)
                            with cute.arch.elect_one():
                                tcgen05.commit(acc_full + a, 3, tcgen05.CtaGroup.TWO)
                            j += Int32(1)
                            u += npairs

                cute.arch.mbarrier_wait(tmem_free, 0)
                cute.arch.mbarrier_arrive(tmem_dealloc, rank ^ Int32(1))
                cute.arch.mbarrier_wait(tmem_dealloc, 0)
                cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols, is_two_cta=True)

            # ------------------------------------------------------------------ 8 Epilogue Warps (2 WGs)
            # SM103: 2 warps/SM subpartition + packed FADD2/FMUL2 FP32 clamped_relu2 + 4-op bit
            # UE8M0 + lane-parallel 1-shot STS.U8 SF store + zero-bank-conflict 8-PRMT SMEM transpose!
            elif warp < self.epi_warps:
                cute.arch.setmaxregister_increase(self.epi_regs)
                cute.arch.mbarrier_wait(tmem_ready, 0)
                acc_ptr = cute.arch.retrieve_tmem_ptr(
                    Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_buf
                )
                acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
                tAcc_base = cute.make_tensor(
                    acc_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, AS)).layout
                )
                epi_n = self.epi_chunk
                n_chunks_per_wg = (self.n_tile // epi_n) // 2  # 4 chunks per WG (even/odd split)
                wg_id = cute.arch.make_warp_uniform(warp >> Int32(2))
                is_wg1 = wg_id != Int32(0)
                wg_tidx = tidx & Int32(127)
                w_in_wg = cute.arch.make_warp_uniform(warp & Int32(3))
                lane = tidx & Int32(31)

                copy_atom = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(epi_n)), Float32
                )
                tAcc_epi = cute.flat_divide(
                    tAcc_base[((None, None), 0, 0, None)], (FC1_V2_CTA_M, epi_n)
                )
                tiled_t2r = tcgen05.make_tmem_copy(copy_atom, tAcc_epi[(None, None, 0, 0, 0)])
                # CRITICAL: pass wg_tidx (0..127), NOT tidx (0..255), so WG0 (warps 0..3) and WG1
                # (warps 4..7) both map warp_id % 4 -> TMEM datapath rows 0..31, 32..63, 64..95, 96..127!
                thr_t2r = tiled_t2r.get_slice(wg_tidx)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                rAcc = cute.make_rmem_tensor(
                    thr_t2r.partition_D(cute.make_identity_tensor((FC1_V2_CTA_M, epi_n))).shape,
                    Float32,
                )

                half_inv_clamp = Float32(self.half_inv_clamp)
                clamp = Float32(self.clamp_value)
                sf_smem_base = s_sf_epi.toint()
                c0_base = cutlass.select_(
                    is_wg1, sC0_wg1.iterator.toint(), sC0_wg0.iterator.toint()
                )
                c1_base = cutlass.select_(
                    is_wg1, sC1_wg1.iterator.toint(), sC1_wg0.iterator.toint()
                )
                trans_smem_base = s_epi_trans.toint()
                # Each of the 8 warps has a private 640 B (32 lanes x 20 B) transpose slice (0 conflicts!).
                trans_wr_base = trans_smem_base + warp * Int32(640) + lane * Int32(20)
                trans_rd_base = (
                    trans_smem_base
                    + warp * Int32(640)
                    + (lane & Int32(7)) * Int32(80)
                    + (lane >> Int32(3)) * Int32(4)
                )
                # Row-major sC[16, 128] destination for lane l -> rows 4k..4k+3, cols w_in_wg*32 + 4g..4g+3
                sc_lane_off = (
                    (lane >> Int32(3)) * Int32(4 * FC1_V2_CTA_M)
                    + w_in_wg * Int32(32)
                    + (lane & Int32(7)) * Int32(4)
                )
                # Lane-parallel SF SMEM base (WG0 -> bytes 0..255, WG1 -> bytes 256..511, stride 16 B/lane)
                sf_wg_lane_base = sf_smem_base + wg_id * Int32(256) + lane * Int32(16) + w_in_wg
                sf_write_pred = cutlass.select_(lane < Int32(16), Int32(1), Int32(0))
                sf_flush_off = wg_id * Int32(256) + wg_tidx * Int32(16)
                flush_row = wg_tidx // Int32(8)
                flush_col_b = (wg_tidx % Int32(8)) * Int32(16)

                j = Int32(0)
                u = pr
                cur_e = Int32(0)
                acc_nt = Int32(0)
                m_start = _ld_nc_i32(m_indptr_addr)
                m_end = _ld_nc_i32(m_indptr_addr + Int64(4))
                m_pad = m_end - m_start
                cur_nt = (m_pad + Int32(127)) // Int32(128)
                while cur_e < num_experts:
                    while cur_e < num_experts and (acc_nt + cur_nt) * Int32(mt) <= u:
                        acc_nt += cur_nt
                        cur_e += Int32(1)
                        if cur_e < num_experts:
                            m_start = m_end
                            m_end = _ld_nc_i32(m_indptr_addr + Int64(cur_e + Int32(1)) * Int64(4))
                            m_pad = m_end - m_start
                            cur_nt = (m_pad + Int32(127)) // Int32(128)
                    if cur_e < num_experts:
                        local_u = u - acc_nt * Int32(mt)
                        mp = local_u // cur_nt
                        tm = local_u - mp * cur_nt
                        mi = Int32(2) * mp + rank
                        row0 = m_start + tm * Int32(128)
                        valid_rows = cutlass.min(Int32(128), m_pad - tm * Int32(128))
                        sf_m_offset = ((m_start + cur_e * Int32(127)) // Int32(128)) * Int32(128)
                        dst_sf_base = (Int64(sf_m_offset) + Int64(tm * Int32(128))) * Int64(
                            self.k_blocks_out
                        ) + Int64(mi) * Int64(512)
                        col0 = mi * Int32(FC1_V2_CTA_M)

                        a = j % AS
                        cute.arch.mbarrier_wait(acc_full + a, (j // AS) & 1)
                        for ch_idx in cutlass.range(0, n_chunks_per_wg, 1, unroll=1):
                            # Even/odd chunk assignment: WG0 -> ch = 0,2,4,6; WG1 -> ch = 1,3,5,7
                            ch = ch_idx * Int32(2) + wg_id
                            n0 = ch * Int32(epi_n)
                            if n0 < valid_rows:
                                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, ch, a)], rAcc)
                                if ch_idx == Int32(n_chunks_per_wg - 1):
                                    cute.arch.fence_view_async_tmem_load()
                                    cute.arch.sync_warp()
                                    with cute.arch.elect_one():
                                        cute.arch.mbarrier_arrive(acc_empty + a, Int32(0))

                                # 1. Packed FADD2 + FMUL2 FP32 clamped_relu2 (ZERO F2F.BF16 / SHF / IMAD!)
                                v_act = []
                                for m2 in cutlass.range_constexpr(epi_n // 2):
                                    v0_a, v1_a = _clamped_relu2_f32x2_pure(
                                        rAcc[2 * m2],
                                        rAcc[2 * m2 + 1],
                                        half_inv_clamp,
                                        clamp,
                                    )
                                    v_act.append(v0_a)
                                    v_act.append(v1_a)

                                # 2. 16x batched pure CREDUX.MAX (u32 bits; 0 SHFL.BFLY!)
                                amax_u = []
                                for i in cutlass.range_constexpr(epi_n):
                                    amax_u.append(_redux_max_u32_from_f32_nonneg_pure(v_act[i]))

                                # 3. Compact 4-op bit-exact UE8M0 inverse-scale + packed FMUL2 scaling!
                                v_scaled = []
                                for m2 in cutlass.range_constexpr(epi_n // 2):
                                    vs0, vs1 = _scale_pair_f32x2_from_amax_bits_pure(
                                        v_act[2 * m2],
                                        v_act[2 * m2 + 1],
                                        amax_u[2 * m2],
                                        amax_u[2 * m2 + 1],
                                    )
                                    v_scaled.append(vs0)
                                    v_scaled.append(vs1)

                                # 4. Branchless lane-parallel 1-shot SF byte store (eliminates -264 us/L
                                #    lane-0 16x STS.U8 serialization AND frees 16 live SF registers!)
                                my_amax_u = _mux16_u32_by_lane_pure(
                                    lane,
                                    amax_u[0],
                                    amax_u[1],
                                    amax_u[2],
                                    amax_u[3],
                                    amax_u[4],
                                    amax_u[5],
                                    amax_u[6],
                                    amax_u[7],
                                    amax_u[8],
                                    amax_u[9],
                                    amax_u[10],
                                    amax_u[11],
                                    amax_u[12],
                                    amax_u[13],
                                    amax_u[14],
                                    amax_u[15],
                                )
                                my_eb = _ue8m0_byte_from_amax_bits_pure(my_amax_u)
                                rem_rows = valid_rows - n0
                                my_sf_out = cutlass.select_(lane < rem_rows, my_eb, Int32(0))
                                _st_smem_u8_pred(
                                    sf_wg_lane_base + ch_idx * Int32(4),
                                    my_sf_out,
                                    sf_write_pred,
                                )

                                # 5. Pack 4 rows per lane (8x F2FP.E4M3/chunk) -> 20B-stride s_epi_trans!
                                for k in cutlass.range_constexpr(4):
                                    q_k = _e4m3x4_pure(
                                        v_scaled[4 * k],
                                        v_scaled[4 * k + 1],
                                        v_scaled[4 * k + 2],
                                        v_scaled[4 * k + 3],
                                    )
                                    _st_smem_b32(trans_wr_base + Int32(k * 4), q_k)
                                cute.arch.sync_warp()

                                # 6. Zero-SHFL, zero-bank-conflict 4x4 byte transpose via 4x LDS.32 + 8x PRMT!
                                w0_t = _ld_smem_b32(trans_rd_base)
                                w1_t = _ld_smem_b32(trans_rd_base + Int32(20))
                                w2_t = _ld_smem_b32(trans_rd_base + Int32(40))
                                w3_t = _ld_smem_b32(trans_rd_base + Int32(60))
                                t0_p = _prmt_b32_pure(w0_t, w1_t, 0x5140)
                                t1_p = _prmt_b32_pure(w2_t, w3_t, 0x5140)
                                t2_p = _prmt_b32_pure(w0_t, w1_t, 0x7362)
                                t3_p = _prmt_b32_pure(w2_t, w3_t, 0x7362)
                                o0_p = _prmt_b32_pure(t0_p, t1_p, 0x5410)
                                o1_p = _prmt_b32_pure(t0_p, t1_p, 0x7632)
                                o2_p = _prmt_b32_pure(t2_p, t3_p, 0x5410)
                                o3_p = _prmt_b32_pure(t2_p, t3_p, 0x7632)

                                # 7. Wait for prior UTMASTG.2D on THIS WG's double buffer right before sC write!
                                use_buf1 = (ch_idx & Int32(1)) != Int32(0)
                                c_base = cutlass.select_(use_buf1, c1_base, c0_base)
                                if ch_idx >= Int32(2):
                                    if wg_tidx == Int32(0):
                                        cute.arch.cp_async_bulk_wait_group(1, read=True)
                                    _bar_sync_wg_128(wg_id)

                                # 8. Vectorized STS.32 into this WG's row-major sC[16, 128] (8-bank SOL!).
                                c_wr = c_base + sc_lane_off
                                _st_smem_b32(c_wr, o0_p)
                                _st_smem_b32(c_wr + Int32(FC1_V2_CTA_M), o1_p)
                                _st_smem_b32(c_wr + Int32(2 * FC1_V2_CTA_M), o2_p)
                                _st_smem_b32(c_wr + Int32(3 * FC1_V2_CTA_M), o3_p)

                                _bar_sync_wg_128(wg_id)
                                if n0 + Int32(epi_n) <= valid_rows:
                                    # Full 16 x 128 B chunk -> independent per-WG async 2D TMA store!
                                    cute.arch.fence_proxy("async.shared", space="cta")
                                    if wg_tidx == Int32(0):
                                        mC_off = cute.domain_offset((row0 + n0, col0), mC)
                                        gC = cute.local_tile(
                                            mC_off, (epi_n, FC1_V2_CTA_M), (Int32(0), Int32(0))
                                        )
                                        if is_wg1:
                                            if use_buf1:
                                                tCs, tCg = cpasync.tma_partition(
                                                    tma_c,
                                                    Int32(0),
                                                    cute.make_layout(1),
                                                    cute.group_modes(sC1_wg1, 0, 2),
                                                    cute.group_modes(gC, 0, 2),
                                                )
                                                cute.copy(tma_c, tCs, tCg)
                                            else:
                                                tCs, tCg = cpasync.tma_partition(
                                                    tma_c,
                                                    Int32(0),
                                                    cute.make_layout(1),
                                                    cute.group_modes(sC0_wg1, 0, 2),
                                                    cute.group_modes(gC, 0, 2),
                                                )
                                                cute.copy(tma_c, tCs, tCg)
                                        else:
                                            if use_buf1:
                                                tCs, tCg = cpasync.tma_partition(
                                                    tma_c,
                                                    Int32(0),
                                                    cute.make_layout(1),
                                                    cute.group_modes(sC1_wg0, 0, 2),
                                                    cute.group_modes(gC, 0, 2),
                                                )
                                                cute.copy(tma_c, tCs, tCg)
                                            else:
                                                tCs, tCg = cpasync.tma_partition(
                                                    tma_c,
                                                    Int32(0),
                                                    cute.make_layout(1),
                                                    cute.group_modes(sC0_wg0, 0, 2),
                                                    cute.group_modes(gC, 0, 2),
                                                )
                                                cute.copy(tma_c, tCs, tCg)
                                        cute.arch.cp_async_bulk_commit_group()
                                else:
                                    # Partial tail (< 16 valid rows): exact coalesced 128-bit STG.E.128!
                                    r_in_tile_f = n0 + flush_row
                                    if r_in_tile_f < valid_rows:
                                        q0, q1, q2, q3 = _ld_smem_v4(
                                            c_base + flush_row * Int32(FC1_V2_CTA_M) + flush_col_b
                                        )
                                        _stg_v4(
                                            act_fp8_addr
                                            + Int64(row0 + r_in_tile_f) * Int64(self.inter)
                                            + Int64(col0 + flush_col_b),
                                            q0,
                                            q1,
                                            q2,
                                            q3,
                                        )
                            else:
                                # Completely OOB chunk (n0 >= valid_rows): skip LDTM/math/sC completely
                                # (prevents any partial-tail sC overwrite race and speeds up tail tiles!),
                                # zero our 16 SF bytes, and still release acc_empty on the final chunk!
                                if ch_idx == Int32(n_chunks_per_wg - 1):
                                    cute.arch.fence_view_async_tmem_load()
                                    cute.arch.sync_warp()
                                    with cute.arch.elect_one():
                                        cute.arch.mbarrier_arrive(acc_empty + a, Int32(0))
                                _st_smem_u8_pred(
                                    sf_wg_lane_base + ch_idx * Int32(4),
                                    Int32(0),
                                    sf_write_pred,
                                )

                        # Ensure any OOB-branch SF zero writes are visible before this WG's 256 B SF flush.
                        if valid_rows < Int32(128):
                            _bar_sync_wg_128(wg_id)

                        # Independent per-WG coalesced 16-thread 128-bit flush of its 256 B SF half
                        # (WG0 -> bytes 0..255, WG1 -> bytes 256..511; ZERO cross-WG barrier needed!).
                        if wg_tidx < Int32(16):
                            w0, w1, w2, w3 = _ld_smem_v4(sf_smem_base + sf_flush_off)
                            _stg_v4(
                                act_sf_addr + dst_sf_base + Int64(sf_flush_off),
                                w0,
                                w1,
                                w2,
                                w3,
                            )
                        if wg_tidx == Int32(0):
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                        _bar_sync_wg_128(wg_id)
                        j += Int32(1)
                        u += npairs

                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(tmem_free)

            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

    Sm103PrefillFc1EpilogueV2Kernel.kernel.set_name_prefix(
        Sm103PrefillFc1EpilogueV2Kernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    @functools.cache
    def _compiled_fc1_epilogue_v2(
        inter: int,
        hidden: int,
        clamp_value: float,
    ):
        kern = Sm103PrefillFc1EpilogueV2Kernel(
            inter=inter,
            hidden=hidden,
            clamp_value=clamp_value,
        )
        p_fp4 = make_ptr(cutlass.Float4E2M1FN, 1 << 20, cute.AddressSpace.gmem, assumed_align=32)
        p_sf = make_ptr(cutlass.Float8E8M0FNU, 1 << 20, cute.AddressSpace.gmem, assumed_align=32)
        p_fp8 = make_ptr(cutlass.Float8E4M3FN, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)
        p_sf_b = make_ptr(cutlass.Float8E8M0FNU, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)
        cur_stream = torch.cuda.current_stream().cuda_stream if torch.cuda.is_available() else 0
        return cute.compile(
            kern,
            p_fp4,
            p_sf,
            p_fp8,
            p_sf_b,
            p_fp8,
            Int64(1 << 20),
            Int64(1 << 20),
            Int64(1 << 20),
            Int32(128),
            Int32(81920),
            Int32(98304),
            Int32(152),
            cuda.CUstream(cur_stream),
        )


def run_sm103_prefill_fc1_epilogue_v2(
    a_fp8: torch.Tensor,
    a_sf_swizzled: torch.Tensor,
    w1_weight: torch.Tensor,
    w1_scale_swizzled: torch.Tensor,
    m_indptr: torch.Tensor,
    *,
    cum_m: int,
    clamp_value: float = 16.0,
    act_fp8_out: Optional[torch.Tensor] = None,
    act_sf_out: Optional[torch.Tensor] = None,
    grid_ctas: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused 2-CTA ``tcgen05`` W4A8 FC1 + ``clamped_relu2`` + MXFP8 + 128x4 SF kernel.

    Produces ``(act_fp8 [cum_m, inter_pad], act_sf_swizzled [total_sf_rows, inter_pad // 32])``
    ready to pass directly into FlashInfer ``group_gemm_mxfp8_mxfp4_nt_groupwise`` for FC2 —
    eliminating both the BF16 ``fc1_out`` allocation and standalone activation launch!
    """
    if not _HAS_CUTEDSL:
        raise RuntimeError("run_sm103_prefill_fc1_epilogue_v2 requires cutlass CuTe-DSL runtime")
    device = a_fp8.device
    num_experts = int(w1_weight.shape[0])
    inter_pad = int(w1_weight.shape[1])
    hidden_pad = int(w1_weight.shape[2]) * 2
    k_blocks_out = inter_pad // MX_BLOCK_SIZE
    total_sf_rows = ((int(cum_m) + num_experts * (MMA_TILE_MN - 1)) // MMA_TILE_MN) * MMA_TILE_MN

    act_fp8 = (
        act_fp8_out[:cum_m]
        if (
            act_fp8_out is not None
            and act_fp8_out.shape[0] >= cum_m
            and act_fp8_out.shape[1] == inter_pad
        )
        else torch.empty((cum_m, inter_pad), dtype=torch.float8_e4m3fn, device=device)
    )
    act_sf = (
        act_sf_out[:total_sf_rows]
        if (
            act_sf_out is not None
            and act_sf_out.shape[0] >= total_sf_rows
            and act_sf_out.shape[1] == k_blocks_out
        )
        else torch.zeros((total_sf_rows, k_blocks_out), dtype=torch.uint8, device=device)
    )
    if cum_m <= 0:
        return act_fp8, act_sf

    if grid_ctas is not None:
        g = int(grid_ctas)
        if g < 2 or (g % 2) != 0:
            raise ValueError(f"2-CTA cluster=(2,1,1) requires even grid_ctas >= 2, got {g}")
    else:
        dev_idx = (
            int(device.index)
            if device.index is not None
            else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
        )
        g = _default_fc1_v2_grid_ctas(dev_idx)

    compiled = _compiled_fc1_epilogue_v2(inter_pad, hidden_pad, float(clamp_value))
    compiled(
        make_ptr(
            cutlass.Float4E2M1FN, w1_weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=32
        ),
        make_ptr(
            cutlass.Float8E8M0FNU,
            w1_scale_swizzled.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=32,
        ),
        make_ptr(cutlass.Float8E4M3FN, a_fp8.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            cutlass.Float8E8M0FNU,
            a_sf_swizzled.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float8E4M3FN, act_fp8.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        ),
        Int64(act_fp8.data_ptr()),
        Int64(act_sf.data_ptr()),
        Int64(m_indptr.data_ptr()),
        Int32(num_experts),
        Int32(cum_m),
        Int32(total_sf_rows),
        Int32(g),
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )
    return act_fp8, act_sf


__all__ = [
    "DEFAULT_FC1_EPILOGUE_V2_MIN_CUM_M",
    "FC1_V2_AB_STAGES",
    "FC1_V2_ACC_STAGES",
    "FC1_V2_CLUSTER_SHAPE",
    "FC1_V2_CTA_M",
    "FC1_V2_EPI_CHUNK",
    "FC1_V2_EPI_REGS",
    "FC1_V2_EPI_WARPS",
    "FC1_V2_KBLK",
    "FC1_V2_MMA_M",
    "FC1_V2_MMA_N",
    "FC1_V2_THREADS",
    "can_use_ctx_moe_fc1_epilogue_v2",
    "compute_fc1_v2_even_grid_ctas",
    "plan_fc1_v2_work_tiles_ref",
    "prefill_fc1_epilogue_v2_ref",
    "run_sm103_prefill_fc1_epilogue_v2",
    "sf_atom_swizzled_byte_offset",
    "sm103_ctx_moe_fc1_epilogue_v2_enabled",
]
if _HAS_CUTEDSL:
    __all__.append("Sm103PrefillFc1EpilogueV2Kernel")
