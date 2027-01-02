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
"""SM103 DEP one-sided MXFP8 A2A dispatch, zero-SMEM FC2-epilogue push, & FP32 combine kernels.

Implements the four SM103 CuTe-DSL kernels for Mistral 5 Flash strictly inside
``mxfp4__sm_103__dep/`` (zero cross-family imports, zero host syncs, 100% CUDA-graph capturable,
full PDL overlap):

1. :class:`Ml5EpDispatchKernel` (512 threads/CTA, PDL):
   Pushes each token's MXFP8 activation (``1536 B = 96 x 16B``), linear UE8M0 scales
   (``48 B = 3 x 16B``), and padded expert IDs (``48 B = 3 x 16B``) ONLY to destination ranks
   owning at least one of its experts (computed branchlessly via ``s >> epr_log2``). Non-selected
   ranks and padding tail rows (``t >= min(ntok, real_rows[0])``) receive ``-1`` IDs (48 B).
   Ships **ZERO routing weight bytes** over NVLink because FP32 weights stay local on the owner
   rank.

2. :class:`Ml5EpFc2Push1CtaKernel` (subclass of ``W4A8ClampedRelu2Kernel1Cta``, ``n_tile in
   (8, 16, 32, 64)``):
   Zero-SMEM, zero-barrier unshuffled FC2 epilogue that pushes each 16-byte packed 8-BF16 vector
   directly into the token owner rank's combine slot buffer over NVLink unicast:
   ``peer + slot_off + ((t * TOP_K_ACTUAL + k) * hidden + col_lane) * 2``
   decoding expanded ``p2x[p] = (g << 4) | k`` with zero integer division for ``g, k``, then
   executes ``fence.acq_rel.sys``, CTA arrival atomic on ``CTA_COUNT_WORD``, and publishes
   ``DONE_FLAGS[my_rank * FLAG_STRIDE] = epoch`` to every peer + ``griddepcontrol.launch_dependents``.

3. :class:`Ml5EpFc2Push2CtaKernel` (subclass of ``W4A8ClampedRelu2Kernel2Cta``, power-of-two
   ``n_tile in (64, 128, 256)`` ONLY):
   2-CTA cluster variant with identical zero-SMEM register push epilogue, ``fence.acq_rel.sys``
   per pushing thread, cluster barrier, CTA arrival atomic, and ``DONE_FLAGS`` publish.

4. :class:`Ml5EpCombineReduceKernel` (192 threads = 6 warps/CTA = ``1536 / 8``, ZERO SMEM, PDL):
   Waits on every rank's ``DONE_FLAGS[r * FLAG_STRIDE] == epoch`` with timeout guard, reads local
   FP32 ``topk_weights_pad [T_rank, 12]`` (3 x ``ld.global.nc.v4``), loops ``k = 0..9`` loading
   slot rows via ``ld.global.cg.v4`` and accumulating ``acc[0..7] += w[k] * y[k]`` in deterministic
   FP32 slot order -> packs 8 BF16 via ``pack_bf16x2`` -> writes ``out[t, col:col+8]`` via one
   ``st_v4``. Matches single-GPU FP32 ``moe_finalize_fp32_ref`` bit-for-bit across all EP sizes!

Cutlass 4.8.0 hygiene: every ``@cute.struct`` is declared inside ``@cute.jit def __call__`` (never
inside plain Python ``__init__`` under ``from __future__ import annotations``).
"""

from __future__ import annotations

import functools
from typing import Optional

import torch

from ....sm103_common.kernels.moe.w4a8_clamped_relu2_1cta import (
    DEFAULT_HIDDEN,
    MMA_M,
    SF_VEC,
    SUPPORTED_1CTA_N_TILES,
    num_sms,
)
from ....sm103_common.kernels.moe.w4a8_clamped_relu2_2cta import (
    SUPPORTED_2CTA_N_TILES,
    max_pair_ctas,
)
from ....sm103_common.ops.mxfp8_layout import quantize_mxfp8_reference as _quantize_mxfp8_ref
from ....sm103_common.ops.mxfp8_layout import swizzled_sf_numel as _swizzled_sf_numel
from ..comm.moe_a2a import (
    CALL_WORD,
    CTA_COUNT_WORD,
    DCOUNT,
    DEFAULT_DEP_EP_A2A_V2_MAX_EP,
    DEPOCH,
    DFLAGS,
    DONE_FLAGS,
    FLAG_STRIDE,
    MAX_WORLD,
    ML5_LATENT_HIDDEN,
    ML5_MX_BLOCK_SIZE,
    ML5_NUM_EXPERTS,
    ML5_TOP_K_ACTUAL,
    ML5_TOP_K_PAD,
    dep_ep_a2a_v2_enabled,
    dep_ep_a2a_v2_max_ep,
)

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    import cutlass.utils.blockscaled_layout as blockscaled_utils
    from cutlass import Float32, Int32, Int64
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    from cutlass.cute.runtime import from_dlpack, make_ptr

    from ....sm103_common.kernels.moe.ptx_helpers import (
        bf16x2,
        bits_to_f32,
        e4m3x4,
        griddepcontrol_launch_dependents,
        griddepcontrol_wait,
        hi_bf16_to_f32,
        lo_bf16_to_f32,
        mxfp8_scale,
        rcp_approx,
        shfl_xor_f32,
        shfl_xor_i32,
    )
    from ....sm103_common.kernels.moe.w4a8_clamped_relu2_1cta import _EPI_WARPS as _EPI_WARPS_1CTA
    from ....sm103_common.kernels.moe.w4a8_clamped_relu2_1cta import (
        _GATHER_WARP as _GATHER_WARP_1CTA,
    )
    from ....sm103_common.kernels.moe.w4a8_clamped_relu2_1cta import _MMA_WARP as _MMA_WARP_1CTA
    from ....sm103_common.kernels.moe.w4a8_clamped_relu2_1cta import _TMA_WARP as _TMA_WARP_1CTA
    from ....sm103_common.kernels.moe.w4a8_clamped_relu2_1cta import W4A8ClampedRelu2Kernel1Cta
    from ....sm103_common.kernels.moe.w4a8_clamped_relu2_2cta import W4A8ClampedRelu2Kernel2Cta
    from ..comm.moe_a2a import (
        abs_f32,
        arrive_and_publish,
        arrive_and_publish_v2,
        atom_add_acq_rel_gpu,
        fence_acq_rel_sys,
        ld_b32,
        ld_cg_u8,
        ld_cg_v2,
        ld_cg_v4,
        ld_cs_v4,
        ld_nc_u64,
        ld_nc_v4,
        ld_relaxed_u32,
        ld_v4,
        mxfp8_block32_quant_v8,
        pack_bf16x2,
        r128c4_sf_word_byte_off,
        rank_mask_pow2,
        rank_mask_pow2_warp_coop,
        round_bf16_f32,
        rsqrt_rms_f32,
        shfl_down_b32,
        st_cs_v4,
        st_relaxed_gpu_u32,
        st_relaxed_u32,
        st_release_sys_u32,
        st_u8,
        st_u32,
        st_v2,
        st_v4,
        ue8m0_to_f32,
        unpack_e4m3x4_to_f32,
        wait_for_peer_epoch,
        wait_for_peer_epoch_v2,
        wait_peer_flags,
        wait_peer_flags_v2,
        warp_sum_f32,
    )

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
    OperandMajorMode = None  # type: ignore[assignment]
    cpasync = None  # type: ignore[assignment]
    tcgen05 = None  # type: ignore[assignment]
    from_dlpack = None  # type: ignore[assignment]
    make_ptr = None  # type: ignore[assignment]
    _HAS_CUTEDSL = False


#: Slot bit-width used for expanded ``p2x = (t_global << 4) | k`` encoding (supports ``k < 16``).
EXPANDED_SLOT_SHIFT = 4
EXPANDED_SLOT_MASK = (1 << EXPANDED_SLOT_SHIFT) - 1  # 15

#: Default threads per CTA for ``Ml5EpDispatchKernel``.
DISPATCH_THREADS = 512


def default_dispatch_groups(world: int) -> int:
    """Choose warp peer-group partitioning ``G`` dividing ``world`` for dispatch fan-out."""
    if world >= 8:
        return 4
    if world >= 4:
        return 2
    return 1


def ep_combine_reduce_fp32_ref(
    slot_rows: torch.Tensor,
    topk_weights_pad: torch.Tensor,
    *,
    top_k_actual: int = ML5_TOP_K_ACTUAL,
    real_rows: int | None = None,
) -> torch.Tensor:
    """Exact CPU/PyTorch FP32-accumulation reference for :class:`Ml5EpCombineReduceKernel`.

    Args:
        slot_rows: ``[ntok, top_k_actual, hidden]`` BF16 expert outputs pushed by EP ranks.
        topk_weights_pad: ``[ntok, top_k_pad]`` FP32 routing weights on the owner rank.
        top_k_actual: Number of active slots (10 for ML5).
        real_rows: Optional real token cap; rows ``>= real_rows`` are zeroed.

    Returns:
        ``[ntok, hidden]`` BF16 tensor matching single-GPU ``moe_finalize_fp32_ref`` bit-for-bit
        when every active slot ``0..top_k_actual-1`` has a valid expert output.
    """
    ntok = int(slot_rows.shape[0])
    hidden = int(slot_rows.shape[2])
    if ntok == 0:
        return slot_rows.new_empty((0, hidden), dtype=torch.bfloat16)
    nreal = ntok if real_rows is None else max(0, min(ntok, int(real_rows)))
    out = torch.zeros((ntok, hidden), dtype=torch.bfloat16, device=slot_rows.device)
    if nreal == 0:
        return out
    acc = torch.zeros((nreal, hidden), dtype=torch.float32, device=slot_rows.device)
    for k in range(top_k_actual):
        w_k = topk_weights_pad[:nreal, k : k + 1].float()
        active = w_k != 0.0
        if bool(active.any()):
            slot_f = torch.where(active, slot_rows[:nreal, k, :].float(), 0.0)
            acc = acc + w_k * slot_f
    out[:nreal] = acc.to(torch.bfloat16)
    return out


def ep_fc2_mxfp8_pack_ref(fc2_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference for SM103 FC2-push per-32 E4M3 + linear UE8M0 packing.

    Matches :class:`Ml5EpFc2Push1CtaKernel` / :class:`Ml5EpFc2Push2CtaKernel` (``combine_mxfp8=True``):
    quantizes each 32-element block along the last dimension using upward power-of-two UE8M0 scales
    (``exp in [0, 254]``; ``amax == 0 -> (0, 0.0)``) and saturating ``float8_e4m3fn`` values.

    Args:
        fc2_out: ``[..., hidden]`` FP32 or BF16 tensor with ``hidden % 32 == 0``.

    Returns:
        ``(slot_fp8 [..., hidden] float8_e4m3fn, slot_sf [..., hidden // 32] uint8)``.
    """
    hidden = int(fc2_out.shape[-1])
    if hidden % ML5_MX_BLOCK_SIZE != 0:
        raise ValueError(f"hidden={hidden} must be divisible by {ML5_MX_BLOCK_SIZE}")
    lead_shape = tuple(fc2_out.shape[:-1])
    flat = fc2_out.reshape(-1, hidden).float()
    if flat.shape[0] == 0:
        return (
            fc2_out.new_empty((*lead_shape, hidden), dtype=torch.float8_e4m3fn),
            fc2_out.new_empty((*lead_shape, hidden // ML5_MX_BLOCK_SIZE), dtype=torch.uint8),
        )
    sf_blocks = hidden // ML5_MX_BLOCK_SIZE
    blocks = flat.view(-1, sf_blocks, ML5_MX_BLOCK_SIZE)
    amax = blocks.abs().amax(dim=-1)
    bits = (amax / 448.0).view(torch.int32)
    sf_u8 = (
        (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) > 0).to(torch.int32))
        .clamp(0, 254)
        .to(torch.uint8)
    )
    sf_u8 = torch.where(bits <= 0x00400000, torch.zeros_like(sf_u8), sf_u8)
    scale = torch.exp2(sf_u8.to(torch.float32) - 127.0).unsqueeze(-1)
    inv_scale = torch.where(amax.unsqueeze(-1) == 0.0, torch.zeros_like(scale), 1.0 / scale)
    q_fp8 = (blocks * inv_scale).to(torch.float8_e4m3fn).reshape(*lead_shape, hidden).contiguous()
    return q_fp8, sf_u8.reshape(*lead_shape, sf_blocks).contiguous()


def ep_fc2_mxfp8_unpack_ref(
    slot_fp8: torch.Tensor,
    slot_sf: torch.Tensor,
) -> torch.Tensor:
    """Exact CPU/PyTorch reference unpacking ``(slot_fp8, slot_sf)`` back to FP32."""
    hidden = int(slot_fp8.shape[-1])
    sf_blocks = hidden // ML5_MX_BLOCK_SIZE
    lead_shape = tuple(slot_fp8.shape[:-1])
    if slot_fp8.numel() == 0:
        return slot_fp8.new_empty((*lead_shape, hidden), dtype=torch.float32)
    q = slot_fp8.reshape(-1, sf_blocks, ML5_MX_BLOCK_SIZE).float()
    sc = torch.exp2(slot_sf.reshape(-1, sf_blocks).to(torch.float32) - 127.0).unsqueeze(-1)
    return (q * sc).reshape(*lead_shape, hidden)


def ep_combine_reduce_mxfp8_fp32_ref(
    slot_fp8: torch.Tensor,
    slot_sf: torch.Tensor,
    topk_weights_pad: torch.Tensor,
    *,
    top_k_actual: int = ML5_TOP_K_ACTUAL,
    real_rows: int | None = None,
) -> torch.Tensor:
    """Exact CPU/PyTorch reference for SM103 MXFP8-slot combine reduce -> BF16 ``[ntok, L]``.

    Guards ``wk != 0.0`` strictly before reading ``slot_fp8`` / ``slot_sf`` so uninitialized
    zero-weight slots can never poison the FP32 accumulator (preserving DEP-M2).
    """
    ntok = int(slot_fp8.shape[0])
    hidden = int(slot_fp8.shape[2])
    if ntok == 0:
        return slot_fp8.new_empty((0, hidden), dtype=torch.bfloat16)
    nreal = ntok if real_rows is None else max(0, min(ntok, int(real_rows)))
    out = torch.zeros((ntok, hidden), dtype=torch.bfloat16, device=slot_fp8.device)
    if nreal == 0:
        return out
    acc = torch.zeros((nreal, hidden), dtype=torch.float32, device=slot_fp8.device)
    for k in range(top_k_actual):
        w_k = topk_weights_pad[:nreal, k : k + 1].float()
        active = w_k != 0.0
        if bool(active.any()):
            deq = ep_fc2_mxfp8_unpack_ref(slot_fp8[:nreal, k, :], slot_sf[:nreal, k, :])
            deq = torch.where(active, deq, 0.0)
            acc = acc + w_k * deq
    out[:nreal] = acc.to(torch.bfloat16)
    return out


def ep_combine_reduce_fc2_norm_mxfp8_ref(
    topk_weights_pad: torch.Tensor,
    fc2_norm_w: torch.Tensor,
    eps: float,
    *,
    slot_rows: torch.Tensor | None = None,
    slot_fp8: torch.Tensor | None = None,
    slot_sf: torch.Tensor | None = None,
    top_k_actual: int = ML5_TOP_K_ACTUAL,
    real_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference for fused ``Combine + fc2_norm + 128x4 MXFP8 quant`` epilogue.

    Accepts EITHER BF16 ``slot_rows [ntok, K, L]`` OR MXFP8 ``(slot_fp8 [ntok, K, L],
    slot_sf [ntok, K, L // 32])``. Rounds the combined row to BF16 before RMSNorm and rounds the
    normalized vector to BF16 before multiplying ``fc2_norm_w`` (matching ``fast_rmsnorm`` +
    ``mxfp8_quantize(..., swizzled_layout=True)`` bit-for-bit!).

    Returns:
        ``(out_fp8 [ntok, L] float8_e4m3fn, out_sf [pad_up(ntok, 128) * pad_up(L // 32, 4)] uint8)``
        (with ``out_sf`` empty when ``ntok == 0``, and padded rows ``[ntok, pad_up(ntok, 128))``
        strictly zero-filled in ``128x4`` swizzled order).
    """
    if slot_fp8 is not None and slot_sf is not None:
        combined = ep_combine_reduce_mxfp8_fp32_ref(
            slot_fp8,
            slot_sf,
            topk_weights_pad,
            top_k_actual=top_k_actual,
            real_rows=real_rows,
        )
    elif slot_rows is not None:
        combined = ep_combine_reduce_fp32_ref(
            slot_rows,
            topk_weights_pad,
            top_k_actual=top_k_actual,
            real_rows=real_rows,
        )
    else:
        raise ValueError("Must supply either slot_rows or (slot_fp8, slot_sf)")
    ntok, hidden = int(combined.shape[0]), int(combined.shape[1])
    if ntok == 0:
        return (
            combined.new_empty((0, hidden), dtype=torch.float8_e4m3fn),
            combined.new_empty((0,), dtype=torch.uint8),
        )
    wide = combined.float()
    normed = wide * torch.rsqrt(wide.square().mean(dim=-1, keepdim=True) + float(eps))
    norm_bf16 = normed.to(torch.bfloat16) * fc2_norm_w.to(torch.bfloat16)
    return _quantize_mxfp8_ref(norm_bf16, swizzled_layout=True, alignment=ML5_MX_BLOCK_SIZE)


if _HAS_CUTEDSL:

    def _i32_arg(t: torch.Tensor):
        return from_dlpack(t.detach(), assumed_align=4).mark_layout_dynamic()

    def _fp4_ptr(t: torch.Tensor):
        return make_ptr(
            cutlass.Float4E2M1FN, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=32
        )

    def _sf_ptr(t: torch.Tensor):
        return make_ptr(
            cutlass.Float8E8M0FNU, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=32
        )

    # -----------------------------------------------------------------------
    # 1. Ml5EpDispatchKernel (512 threads/CTA, PDL, zero dispatch weight bytes)
    # -----------------------------------------------------------------------

    class Ml5EpDispatchKernel:
        """One-sided NVLink/MNNVL MXFP8 push dispatch for Mistral 5 Flash DEP.

        Ships ONLY ``xq`` (``hidden`` E4M3 bytes), ``xsf`` (``hidden // 32`` UE8M0 bytes), and
        ``topk_ids_pad`` (``top_k_pad * 4`` int32 bytes) to destination ranks owning at least one
        routed expert for token ``t`` (checked via power-of-two shift ``s >> epr_log2``).
        Non-selected ranks and tail rows ``t >= min(ntok, real_rows[0])`` receive ``-1`` IDs so
        downstream ``RunnerSort512`` skips them cleanly. Zero routing weight bytes are shipped!
        """

        def __init__(
            self,
            world: int,
            *,
            num_experts: int = ML5_NUM_EXPERTS,
            hidden_bytes: int = ML5_LATENT_HIDDEN,
            sf_bytes: int = ML5_LATENT_HIDDEN // ML5_MX_BLOCK_SIZE,
            top_k_pad: int = ML5_TOP_K_PAD,
            groups: Optional[int] = None,
            threads: int = DISPATCH_THREADS,
            v2: bool = False,
        ):
            if not (2 <= world <= MAX_WORLD) or num_experts % world != 0:
                raise ValueError(f"Unsupported world={world}, num_experts={num_experts}")
            epr = num_experts // world
            if epr & (epr - 1) != 0:
                raise ValueError(f"experts_per_rank={epr} must be a power of two")
            g = default_dispatch_groups(world) if groups is None else int(groups)
            if g <= 0 or world % g != 0:
                raise ValueError(f"groups={g} must divide world={world}")
            ids_bytes = top_k_pad * 4
            for name, b in (
                ("hidden_bytes", hidden_bytes),
                ("sf_bytes", sf_bytes),
                ("ids_bytes", ids_bytes),
            ):
                if b <= 0 or b % 16 != 0:
                    raise ValueError(f"{name}={b} must be a positive multiple of 16")
            if threads <= 0 or threads % 32 != 0:
                raise ValueError(f"threads={threads} must be a positive multiple of 32")

            self.W = int(world)
            self.G = int(g)
            self.threads = int(threads)
            self.NE = int(num_experts)
            self.EPR = int(epr)
            self.epr_log2 = self.EPR.bit_length() - 1
            self.HB = int(hidden_bytes)
            self.SB = int(sf_bytes)
            self.IB = int(ids_bytes)
            self.HV = self.HB // 16  # 96 for L=1536
            self.SV = self.SB // 16  # 3 for L=1536
            self.IV = self.IB // 16  # 3 for TOP_K_PAD=12
            if self.SV + self.IV > 32:
                raise ValueError("scale + id vectors must fit in one 32-lane warp")
            self.HJ = (self.HV + 31) // 32  # 3 for L=1536
            self.v2 = bool(v2)

        @cute.jit
        def __call__(
            self,
            hid: Int64,
            sf: Int64,
            ids: Int64,
            peers: Int64,
            base: Int64,
            offs: Int64,
            ntok: Int32,
            tmax: Int32,
            rank: Int32,
            real_rows: Int64,
            ctas: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(hid, sf, ids, peers, base, offs, ntok, tmax, rank, real_rows).launch(
                grid=(ctas, 1, 1),
                block=(self.threads, 1, 1),
                smem=128,
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            hid: Int64,
            sf: Int64,
            ids: Int64,
            peers: Int64,
            base: Int64,
            offs: Int64,
            ntok_max: Int32,
            tmax: Int32,
            rank: Int32,
            real_rows: Int64,
        ):
            W, G = self.W, self.G
            tid, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            nblk, _, _ = cute.arch.grid_dim()
            warp = tid // 32
            lane = tid - warp * 32
            wpb = self.threads // 32
            sitem = cutlass.utils.SmemAllocator().allocate_tensor(
                Int32, cute.make_layout((1,)), byte_alignment=16
            )

            griddepcontrol_wait()

            ntok = ntok_max
            if real_rows != 0:
                ntok = cutlass.min(ntok_max, ld_b32(real_rows))
            epoch = ld_relaxed_u32(base + Int64(DEPOCH * 4)) + 1
            off_h = ld_nc_u64(offs)
            off_s = ld_nc_u64(offs + 8)
            off_i = ld_nc_u64(offs + 16)

            hw = cute.make_rmem_tensor((self.HJ * 4,), Int32)
            xw = cute.make_rmem_tensor((4,), Int32)

            if cutlass.const_expr(self.v2):
                # SM103 Component C High-SOL MNNVL Dispatch v2:
                #   1. Warp-cooperative rank-mask (3 coalesced LDG.128 vs 96!), reusing loaded IDs!
                #   2. Single-pass G=1 per-token load -> stream to ALL selected peers via LDG.E.EF.128 /
                #      STG.E.EF.128 (eliminating 2x..4x duplicate HBM token reads when G=2..4!).
                #   3. Peer base pointers read via L1-cached ld.global.nc.u64 (0 stack / 0 LDL / 0 STL!)
                #      + st.release.sys + nanosleep spin backoff!
                for it in cutlass.range(bidx * wpb + warp, tmax * G, nblk * wpb, unroll=1):
                    t = it // G
                    g = it - t * G
                    row = Int64(rank) * Int64(tmax) + Int64(t)
                    mask = Int32(0)
                    id0 = Int32(-1)
                    id1 = Int32(-1)
                    id2 = Int32(-1)
                    id3 = Int32(-1)
                    if t < ntok:
                        mask, id0, id1, id2, id3 = rank_mask_pow2_warp_coop(
                            ids + Int64(t) * self.IB, lane, self.IV, self.NE, self.epr_log2
                        )
                    want = Int32(0)
                    for k in cutlass.range_constexpr(W // G):
                        want = want | ((mask >> ((rank + 1 + g + k * G) % W)) & 1)
                    if want != 0:
                        for j in cutlass.range_constexpr(self.HJ):
                            v = lane + 32 * j
                            if v < self.HV:
                                wh = ld_cs_v4(hid + Int64(t) * self.HB + Int64(v) * 16)
                                for e in cutlass.range_constexpr(4):
                                    hw[j * 4 + e] = wh[e]
                        if lane < self.SV:
                            ws = ld_cs_v4(sf + Int64(t) * self.SB + Int64(lane) * 16)
                            for e in cutlass.range_constexpr(4):
                                xw[e] = ws[e]
                    for k in cutlass.range_constexpr(W // G):
                        d = (rank + 1 + g + k * G) % W
                        peer = ld_nc_u64(peers + Int64(d) * 8)
                        if ((mask >> d) & 1) != 0:
                            for j in cutlass.range_constexpr(self.HJ):
                                v = lane + 32 * j
                                if v < self.HV:
                                    st_cs_v4(
                                        peer + off_h + row * self.HB + Int64(v) * 16,
                                        hw[j * 4],
                                        hw[j * 4 + 1],
                                        hw[j * 4 + 2],
                                        hw[j * 4 + 3],
                                    )
                            if lane < self.SV:
                                st_cs_v4(
                                    peer + off_s + row * self.SB + Int64(lane) * 16,
                                    xw[0],
                                    xw[1],
                                    xw[2],
                                    xw[3],
                                )
                            if lane < self.IV:
                                st_cs_v4(
                                    peer + off_i + row * self.IB + Int64(lane) * 16,
                                    id0,
                                    id1,
                                    id2,
                                    id3,
                                )
                        else:
                            if lane < self.IV:
                                m1 = Int32(-1)
                                st_cs_v4(
                                    peer + off_i + row * self.IB + Int64(lane) * 16,
                                    m1,
                                    m1,
                                    m1,
                                    m1,
                                )

                ticket = arrive_and_publish_v2(
                    base, peers, rank, epoch, nblk, tid, sitem, DCOUNT, DFLAGS, W
                )
                if ticket == nblk - 1:
                    wait_peer_flags_v2(base, epoch, tid, DFLAGS, W)
                    if tid == 0:
                        st_relaxed_gpu_u32(base + Int64(DEPOCH * 4), epoch)
                griddepcontrol_launch_dependents()
                return

            for it in cutlass.range(bidx * wpb + warp, tmax * G, nblk * wpb, unroll=1):
                t = it // G
                g = it - t * G
                row = Int64(rank) * Int64(tmax) + Int64(t)
                mask = Int32(0)
                if t < ntok:
                    mask = rank_mask_pow2(ids + Int64(t) * self.IB, self.IV, self.NE, self.epr_log2)
                want = Int32(0)
                for k in cutlass.range_constexpr(W // G):
                    want = want | ((mask >> ((rank + 1 + g + k * G) % W)) & 1)
                if want != 0:
                    for j in cutlass.range_constexpr(self.HJ):
                        v = lane + 32 * j
                        if v < self.HV:
                            wh = ld_v4(hid + Int64(t) * self.HB + Int64(v) * 16)
                            for e in cutlass.range_constexpr(4):
                                hw[j * 4 + e] = wh[e]
                    if lane < self.SV:
                        ws = ld_v4(sf + Int64(t) * self.SB + Int64(lane) * 16)
                        for e in cutlass.range_constexpr(4):
                            xw[e] = ws[e]
                    elif lane < self.SV + self.IV:
                        wi = ld_v4(ids + Int64(t) * self.IB + Int64(lane - self.SV) * 16)
                        for e in cutlass.range_constexpr(4):
                            xw[e] = wi[e]
                for k in cutlass.range_constexpr(W // G):
                    d = (rank + 1 + g + k * G) % W
                    peer = ld_nc_u64(peers + Int64(d) * 8)
                    if ((mask >> d) & 1) != 0:
                        for j in cutlass.range_constexpr(self.HJ):
                            v = lane + 32 * j
                            if v < self.HV:
                                st_v4(
                                    peer + off_h + row * self.HB + Int64(v) * 16,
                                    hw[j * 4],
                                    hw[j * 4 + 1],
                                    hw[j * 4 + 2],
                                    hw[j * 4 + 3],
                                )
                        if lane < self.SV:
                            st_v4(
                                peer + off_s + row * self.SB + Int64(lane) * 16,
                                xw[0],
                                xw[1],
                                xw[2],
                                xw[3],
                            )
                        elif lane < self.SV + self.IV:
                            st_v4(
                                peer + off_i + row * self.IB + Int64(lane - self.SV) * 16,
                                xw[0],
                                xw[1],
                                xw[2],
                                xw[3],
                            )
                    else:
                        if lane < self.IV:
                            m1 = Int32(-1)
                            st_v4(
                                peer + off_i + row * self.IB + Int64(lane) * 16,
                                m1,
                                m1,
                                m1,
                                m1,
                            )

            ticket = arrive_and_publish(
                base, peers, rank, epoch, nblk, tid, sitem, DCOUNT, DFLAGS, W
            )
            if ticket == nblk - 1:
                wait_peer_flags(base, epoch, tid, DFLAGS, W)
                if tid == 0:
                    st_relaxed_u32(base + Int64(DEPOCH * 4), epoch)
            griddepcontrol_launch_dependents()

    Ml5EpDispatchKernel.kernel.set_name_prefix(
        Ml5EpDispatchKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    # -----------------------------------------------------------------------
    # 2. Ml5EpFc2Push1CtaKernel (Zero-SMEM FC2 Push Epilogue, 1-CTA)
    # -----------------------------------------------------------------------

    class Ml5EpFc2Push1CtaKernel(W4A8ClampedRelu2Kernel1Cta):
        """1-CTA FC2 subclass replacing ONLY the store in ``_epi_fc2_unshuffled_shfl``.

        Supports both BF16 slots (``combine_mxfp8=False``: 8-BF16 ``st_v4`` stores = 3,072 B/slot)
        and SM103 MXFP8 slots (``combine_mxfp8=True``: in-register warp-32 E4M3 + UE8M0
        quantization pushing 16-byte E4M3 ``st_v4`` + 1-byte UE8M0 ``st_u8`` = 1,584 B/slot,
        1.94x less Combine NVLink traffic!) with ZERO SMEM and ZERO barriers in the epilogue,
        then fences at system scope and publishes ``DONE_FLAGS[my_rank * FLAG_STRIDE] = epoch``
        to every peer.
        """

        def __init__(
            self,
            n_tile: int,
            inter: int,
            world: int,
            *,
            top_k_actual: int = ML5_TOP_K_ACTUAL,
            hidden: int = DEFAULT_HIDDEN,
            max_stages: int = 16,
            const_grid: int = 0,
            smem_capacity: Optional[int] = None,
            combine_mxfp8: bool = False,
            v2: bool = False,
        ):
            super().__init__(
                n_tile=n_tile,
                inter=inter,
                hidden=hidden,
                fc1=False,
                clamp_value=16.0,
                early_weights=True,
                early_release=False,
                streamk_fc1=False,
                max_stages=max_stages,
                const_grid=const_grid,
                smem_capacity=smem_capacity,
            )
            assert 2 <= world <= MAX_WORLD, f"world={world} out of [2, {MAX_WORLD}]"
            assert 1 <= top_k_actual <= 15, f"top_k_actual={top_k_actual} must fit 4-bit slot"
            self.world = int(world)
            self.top_k_actual = int(top_k_actual)
            self.combine_mxfp8 = bool(combine_mxfp8)
            self.sf_blocks = self.hidden // ML5_MX_BLOCK_SIZE
            self.v2 = bool(v2)

        @cute.jit
        def __call__(
            self,
            w_ptr: cute.Pointer,
            w_sf_ptr: cute.Pointer,
            num_experts: Int32,
            h_addr: Int64,
            h_sf_addr: Int64,
            tile_expert: cute.Tensor,
            tile_limit: cute.Tensor,
            p2x: cute.Tensor,
            num_tiles: cute.Tensor,
            peers: Int64,
            base: Int64,
            slot_off: Int64,
            slot_sf_off: Int64,
            tmax: Int32,
            my_rank: Int32,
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
                SF_VEC,
                tcgen05.CtaGroup.ONE,
                self.mma_tiler[:2],
            )
            a_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.Int8, S)
            b_layout = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, S
            )
            sfa_layout = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.sf_mma_tiler, SF_VEC, S
            )
            sfb_layout = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.sf_mma_tiler, SF_VEC, S
            )
            cl = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
            a = cute.make_tensor(
                w_ptr,
                cute.make_ordered_layout((self.m_dim, self.k_dim, num_experts), order=(1, 0, 2)),
            )
            sfa = cute.make_tensor(
                w_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(a.shape, SF_VEC)
            )
            a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
            a_one = cute.slice_(a_layout, (None, None, None, 0))
            sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
            tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, a, a_one, self.mma_tiler, tiled_mma, cl.shape, internal_type=cutlass.Int8
            )
            tma_sfa, tSFA = cute.nvgpu.make_tiled_tma_atom_A(
                a_op,
                sfa,
                sfa_one,
                self.sf_mma_tiler,
                tiled_mma,
                cl.shape,
                internal_type=cutlass.Int16,
            )
            self.tx_bytes = cute.size_in_bytes(cutlass.Float4E2M1FN, a_one) + cute.size_in_bytes(
                cutlass.Float8E8M0FNU, sfa_one
            )

            # Declared inside @cute.jit __call__ (cutlass 4.8.0 requirement).
            @cute.struct
            class SharedStorage:
                sA: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Int8, cute.cosize(a_layout.outer)], 1024
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(b_layout.outer)], 1024
                ]
                sSFA: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfa_layout)], 128
                ]
                sSFB: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfb_layout)], 128
                ]
                full: cute.struct.MemRange[cutlass.Int64, S]
                empty: cute.struct.MemRange[cutlass.Int64, S]
                acc_full: cute.struct.MemRange[cutlass.Int64, 2]
                acc_empty: cute.struct.MemRange[cutlass.Int64, 2]
                tmem_ready: cutlass.Int64
                tmem_free: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                ticket: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

            self.shared_storage = SharedStorage
            self.kernel(
                tiled_mma,
                tma_a,
                tA,
                tma_sfa,
                tSFA,
                h_addr,
                h_sf_addr,
                tile_expert,
                tile_limit,
                p2x,
                num_tiles,
                peers,
                base,
                slot_off,
                slot_sf_off,
                tmax,
                my_rank,
                a_layout,
                b_layout,
                sfa_layout,
                sfb_layout,
                cl,
            ).launch(
                grid=(grid_ctas, 1, 1),
                block=[self.threads, 1, 1],
                cluster=(1, 1, 1),
                smem=self.shared_storage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_sfa: cute.CopyAtom,
            mSFA: cute.Tensor,
            h_addr: Int64,
            h_sf_addr: Int64,
            tile_expert: cute.Tensor,
            tile_limit: cute.Tensor,
            p2x: cute.Tensor,
            num_tiles: cute.Tensor,
            peers: Int64,
            base: Int64,
            slot_off: Int64,
            slot_sf_off: Int64,
            tmax: Int32,
            my_rank: Int32,
            a_layout: cute.ComposedLayout,
            b_layout: cute.ComposedLayout,
            sfa_layout: cute.Layout,
            sfb_layout: cute.Layout,
            cl: cute.Layout,
        ):
            S = self.num_stages
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx, _, _ = cute.arch.thread_idx()
            bid_, _, _ = cute.arch.block_idx()
            nctas_, _, _ = cute.arch.grid_dim()
            bid = Int32(bid_)
            nctas = Int32(nctas_)
            self._push = (p2x, peers, slot_off, slot_sf_off, tmax)

            st = utils.SmemAllocator().allocate(self.shared_storage)
            if warp == _TMA_WARP_1CTA:
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_sfa)
                with cute.arch.elect_one():
                    for i in cutlass.range_constexpr(S):
                        cute.arch.mbarrier_init(st.full.data_ptr() + i, 1 + 32 * self.gather_warps)
                        cute.arch.mbarrier_init(st.empty.data_ptr() + i, 1)
                    for i in cutlass.range_constexpr(2):
                        cute.arch.mbarrier_init(st.acc_full.data_ptr() + i, 1)
                        cute.arch.mbarrier_init(st.acc_empty.data_ptr() + i, _EPI_WARPS_1CTA)
                    cute.arch.mbarrier_init(st.tmem_ready, 1)
                    cute.arch.mbarrier_init(st.tmem_free, _EPI_WARPS_1CTA)
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()

            if warp == _MMA_WARP_1CTA:
                cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holding_buf)
                cute.arch.relinquish_tmem_alloc_permit()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(st.tmem_ready)

            nt = Int32(num_tiles[0])
            epoch = ld_relaxed_u32(base + Int64(CALL_WORD * 4)) + 1
            zero = Int64(0)
            if warp == _TMA_WARP_1CTA:
                self._produce_weights(
                    st,
                    tiled_mma,
                    tma_a,
                    mA,
                    tma_sfa,
                    mSFA,
                    a_layout,
                    sfa_layout,
                    cl,
                    tile_expert,
                    nt,
                    bid,
                    nctas,
                )
            elif warp >= _GATHER_WARP_1CTA:
                self._produce_tokens(
                    st,
                    zero,
                    zero,
                    h_addr,
                    h_sf_addr,
                    tile_limit,
                    p2x,
                    nt,
                    bid,
                    nctas,
                    warp - _GATHER_WARP_1CTA,
                )
            elif warp == _MMA_WARP_1CTA:
                self._mma(st, tiled_mma, a_layout, b_layout, sfa_layout, sfb_layout, nt, bid, nctas)
            elif warp < _EPI_WARPS_1CTA:
                griddepcontrol_wait()
                self._epilogue(
                    st,
                    tiled_mma,
                    tile_limit,
                    h_addr,
                    h_sf_addr,
                    zero,
                    zero,
                    zero,
                    nt,
                    bid,
                    nctas,
                    tidx,
                )
                # Every pushing thread orders its peer stores at system scope before CTA arrival.
                fence_acq_rel_sys()

            tk = st.ticket.get_tensor(cute.make_layout((4,)))
            cute.arch.barrier()
            if tidx == 0:
                tk[0] = atom_add_acq_rel_gpu(base + Int64(CTA_COUNT_WORD * 4), Int32(1))
            cute.arch.barrier()
            if tk[0] == nctas - 1:
                if tidx < self.world:
                    apeer = ld_nc_u64(peers + Int64(tidx) * 8)
                    if cutlass.const_expr(self.v2):
                        st_release_sys_u32(
                            apeer + Int64((DONE_FLAGS + my_rank * FLAG_STRIDE) * 4), epoch
                        )
                    else:
                        fence_acq_rel_sys()
                        st_relaxed_u32(
                            apeer + Int64((DONE_FLAGS + my_rank * FLAG_STRIDE) * 4), epoch
                        )
                if tidx == 0:
                    if cutlass.const_expr(self.v2):
                        st_relaxed_gpu_u32(base + Int64(CTA_COUNT_WORD * 4), Int32(0))
                        st_relaxed_gpu_u32(base + Int64(CALL_WORD * 4), epoch)
                    else:
                        st_relaxed_u32(base + Int64(CTA_COUNT_WORD * 4), Int32(0))
                        st_relaxed_u32(base + Int64(CALL_WORD * 4), epoch)
            griddepcontrol_launch_dependents()

        @cute.jit
        def _epi_fc2_unshuffled_shfl(
            self,
            rAcc,
            tTR_cAcc,
            y_addr: Int64,
            row0: Int32,
            lim: Int32,
            mi: Int32,
            warp: Int32,
            lane: Int32,
        ):
            """Zero-SMEM FC2 epilogue pushing BF16 or MXFP8 (E4M3 + UE8M0) slots into owner rank."""
            del y_addr
            p2x, peers, slot_off, slot_sf_off, tmax = self._push
            if cutlass.const_expr(self.combine_mxfp8):
                rcp448 = rcp_approx(Float32(448.0))
                col_warp = Int64(mi * MMA_M + warp * 32)
                sf_col = Int64(mi * 4 + warp)
                for i in cutlass.range_constexpr(cute.size(rAcc)):
                    _r, n = tTR_cAcc[i]
                    p = row0 + n
                    if p < lim:
                        val = rAcc[i]
                        amax = abs_f32(val)
                        amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(1)))
                        amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(2)))
                        amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(4)))
                        amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(8)))
                        amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(16)))
                        sf, sc = mxfp8_scale(amax, rcp448)
                        v0 = val * sc
                        v1 = shfl_xor_f32(v0, Int32(1))
                        v2 = shfl_xor_f32(v0, Int32(2))
                        v3 = shfl_xor_f32(v1, Int32(2))
                        p0 = e4m3x4(v0, v1, v2, v3)
                        p1 = shfl_xor_i32(p0, Int32(4))
                        p2 = shfl_xor_i32(p0, Int32(8))
                        p3 = shfl_xor_i32(p1, Int32(8))
                        if (lane & Int32(15)) == Int32(0):
                            x = Int32(p2x[p])
                            g = x >> EXPANDED_SLOT_SHIFT
                            k = x & EXPANDED_SLOT_MASK
                            s = g // tmax
                            t = g - s * tmax
                            slot_idx = Int64(t) * self.top_k_actual + Int64(k)
                            peer_base = ld_nc_u64(peers + Int64(s) * 8)
                            st_v4(
                                peer_base
                                + slot_off
                                + slot_idx * self.hidden
                                + col_warp
                                + Int64(lane),
                                p0,
                                p1,
                                p2,
                                p3,
                            )
                            if lane == Int32(0):
                                st_u8(
                                    peer_base + slot_sf_off + slot_idx * self.sf_blocks + sf_col,
                                    sf,
                                )
            else:
                col_lane = Int64(mi * MMA_M + warp * 32) + Int64(lane)
                for i in cutlass.range_constexpr(cute.size(rAcc)):
                    _r, n = tTR_cAcc[i]
                    p = row0 + n
                    if p < lim:
                        v0 = rAcc[i]
                        v1 = shfl_xor_f32(v0, Int32(1))
                        b0 = bf16x2(v0, v1)
                        b1 = shfl_xor_i32(b0, Int32(2))
                        b2 = shfl_xor_i32(b0, Int32(4))
                        b3 = shfl_xor_i32(b1, Int32(4))
                        if (lane & Int32(7)) == Int32(0):
                            x = Int32(p2x[p])
                            g = x >> EXPANDED_SLOT_SHIFT
                            k = x & EXPANDED_SLOT_MASK
                            s = g // tmax
                            t = g - s * tmax
                            dst = ld_nc_u64(peers + Int64(s) * 8) + slot_off
                            slot_addr = (
                                dst
                                + (
                                    (Int64(t) * self.top_k_actual + Int64(k)) * self.hidden
                                    + col_lane
                                )
                                * 2
                            )
                            if cutlass.const_expr(self.v2):
                                st_cs_v4(slot_addr, b0, b1, b2, b3)
                            else:
                                st_v4(slot_addr, b0, b1, b2, b3)

    Ml5EpFc2Push1CtaKernel.kernel.set_name_prefix(
        Ml5EpFc2Push1CtaKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    # -----------------------------------------------------------------------
    # 3. Ml5EpFc2Push2CtaKernel (Zero-SMEM FC2 Push Epilogue, 2-CTA Cluster)
    # -----------------------------------------------------------------------

    class Ml5EpFc2Push2CtaKernel(W4A8ClampedRelu2Kernel2Cta):
        """2-CTA cluster FC2 subclass replacing ONLY the store in ``_epi_fc2_unshuffled_shfl``.

        Power-of-two ``n_tile in (64, 128, 256)`` ONLY (never 192). Supports both BF16 slots
        (``combine_mxfp8=False``) and SM103 MXFP8 slots (``combine_mxfp8=True``: 1,584 B/slot
        E4M3 + UE8M0) with ZERO SMEM and ZERO barriers in the epilogue, then fences at system
        scope, syncs the 2-CTA cluster, counts CTA arrival, and publishes
        ``DONE_FLAGS[my_rank * FLAG_STRIDE] = epoch`` to every peer.
        """

        def __init__(
            self,
            n_tile: int,
            inter: int,
            world: int,
            *,
            top_k_actual: int = ML5_TOP_K_ACTUAL,
            hidden: int = DEFAULT_HIDDEN,
            max_stages: int = 16,
            max_acc_stages: int = 3,
            smem_capacity: Optional[int] = None,
            combine_mxfp8: bool = False,
            v2: bool = False,
        ):
            super().__init__(
                n_tile=n_tile,
                inter=inter,
                hidden=hidden,
                fc1=False,
                clamp_value=16.0,
                max_stages=max_stages,
                max_acc_stages=max_acc_stages,
                early_weights=True,
                smem_capacity=smem_capacity,
            )
            assert 2 <= world <= MAX_WORLD, f"world={world} out of [2, {MAX_WORLD}]"
            assert 1 <= top_k_actual <= 15, f"top_k_actual={top_k_actual} must fit 4-bit slot"
            self.world = int(world)
            self.top_k_actual = int(top_k_actual)
            self.combine_mxfp8 = bool(combine_mxfp8)
            self.sf_blocks = self.hidden // ML5_MX_BLOCK_SIZE
            self.v2 = bool(v2)

        @cute.jit
        def __call__(
            self,
            w_ptr: cute.Pointer,
            w_sf_ptr: cute.Pointer,
            num_experts: Int32,
            h_addr: Int64,
            h_sf_addr: Int64,
            tile_expert: cute.Tensor,
            tile_limit: cute.Tensor,
            p2x: cute.Tensor,
            num_tiles: cute.Tensor,
            peers: Int64,
            base: Int64,
            slot_off: Int64,
            slot_sf_off: Int64,
            tmax: Int32,
            my_rank: Int32,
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
                SF_VEC,
                tcgen05.CtaGroup.TWO,
                self.mma_tiler[:2],
            )
            a_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.Int8, S)
            b_layout = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, S
            )
            sfa_layout = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.mma_tiler, SF_VEC, S
            )
            sfb_layout = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.mma_tiler, SF_VEC, S
            )
            cl = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
            a = cute.make_tensor(
                w_ptr,
                cute.make_ordered_layout((self.m_dim, self.k_dim, num_experts), order=(1, 0, 2)),
            )
            sfa = cute.make_tensor(
                w_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(a.shape, SF_VEC)
            )
            a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), tiled_mma.thr_id)
            a_one = cute.slice_(a_layout, (None, None, None, 0))
            sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
            tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, a, a_one, self.mma_tiler, tiled_mma, cl.shape, internal_type=cutlass.Int8
            )
            tma_sfa, tSFA = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, sfa, sfa_one, self.mma_tiler, tiled_mma, cl.shape, internal_type=cutlass.Int16
            )
            self.tx_bytes = cute.size_in_bytes(cutlass.Float4E2M1FN, a_one) + cute.size_in_bytes(
                cutlass.Float8E8M0FNU, sfa_one
            )

            # Declared inside @cute.jit __call__ (cutlass 4.8.0 requirement).
            @cute.struct
            class SharedStorage:
                sA: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Int8, cute.cosize(a_layout.outer)], 1024
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(b_layout.outer)], 1024
                ]
                sSFA: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfa_layout)], 128
                ]
                sSFB: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfb_layout)], 128
                ]
                full: cute.struct.MemRange[cutlass.Int64, S]
                empty: cute.struct.MemRange[cutlass.Int64, S]
                bfull: cute.struct.MemRange[cutlass.Int64, S]
                acc_full: cute.struct.MemRange[cutlass.Int64, self.acc_stages]
                acc_empty: cute.struct.MemRange[cutlass.Int64, self.acc_stages]
                tmem_ready: cutlass.Int64
                tmem_free: cutlass.Int64
                tmem_dealloc: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                ticket: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

            self.shared_storage = SharedStorage
            self.kernel(
                tiled_mma,
                tma_a,
                tA,
                tma_sfa,
                tSFA,
                h_addr,
                h_sf_addr,
                tile_expert,
                tile_limit,
                p2x,
                num_tiles,
                peers,
                base,
                slot_off,
                slot_sf_off,
                tmax,
                my_rank,
                a_layout,
                b_layout,
                sfa_layout,
                sfb_layout,
                cl,
            ).launch(
                grid=(grid_ctas, 1, 1),
                block=[self.threads, 1, 1],
                cluster=(2, 1, 1),
                smem=self.shared_storage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_sfa: cute.CopyAtom,
            mSFA: cute.Tensor,
            h_addr: Int64,
            h_sf_addr: Int64,
            tile_expert: cute.Tensor,
            tile_limit: cute.Tensor,
            p2x: cute.Tensor,
            num_tiles: cute.Tensor,
            peers: Int64,
            base: Int64,
            slot_off: Int64,
            slot_sf_off: Int64,
            tmax: Int32,
            my_rank: Int32,
            a_layout: cute.ComposedLayout,
            b_layout: cute.ComposedLayout,
            sfa_layout: cute.Layout,
            sfb_layout: cute.Layout,
            cl: cute.Layout,
        ):
            S = self.num_stages
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx, _, _ = cute.arch.thread_idx()
            bid_, _, _ = cute.arch.block_idx()
            nctas_, _, _ = cute.arch.grid_dim()
            rank = Int32(cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()))
            pr = Int32(bid_) // 2
            npairs = Int32(nctas_) // 2
            self._push = (p2x, peers, slot_off, slot_sf_off, tmax)

            st = utils.SmemAllocator().allocate(self.shared_storage)
            if warp == self.tma_warp:
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_sfa)
                with cute.arch.elect_one():
                    for i in cutlass.range_constexpr(S):
                        cute.arch.mbarrier_init(st.full.data_ptr() + i, 3)
                        cute.arch.mbarrier_init(st.empty.data_ptr() + i, 1)
                        cute.arch.mbarrier_init(st.bfull.data_ptr() + i, 32 * self.gather_warps)
                    for i in cutlass.range_constexpr(self.acc_stages):
                        cute.arch.mbarrier_init(st.acc_full.data_ptr() + i, 1)
                        cute.arch.mbarrier_init(st.acc_empty.data_ptr() + i, 2 * self.epi_warps)
                    cute.arch.mbarrier_init(st.tmem_ready, 1)
                    cute.arch.mbarrier_init(st.tmem_free, self.epi_warps)
                    cute.arch.mbarrier_init(st.tmem_dealloc, 32)
            cute.arch.mbarrier_init_fence()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

            if warp == self.mma_warp:
                cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holding_buf, is_two_cta=True)
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=True)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(st.tmem_ready)

            nt = Int32(num_tiles[0])
            epoch = ld_relaxed_u32(base + Int64(CALL_WORD * 4)) + 1
            zero = Int64(0)
            if warp == self.tma_warp:
                self._produce_weights2(
                    st,
                    tiled_mma,
                    tma_a,
                    mA,
                    tma_sfa,
                    mSFA,
                    a_layout,
                    sfa_layout,
                    cl,
                    tile_expert,
                    nt,
                    pr,
                    npairs,
                    rank,
                )
            elif warp >= self.gather_warp:
                griddepcontrol_wait()
                self._produce_tokens2(
                    st,
                    zero,
                    zero,
                    h_addr,
                    h_sf_addr,
                    tile_limit,
                    p2x,
                    nt,
                    pr,
                    npairs,
                    rank,
                    warp - self.gather_warp,
                )
            elif warp == self.xfer_warp:
                self._forward(st, nt, pr, npairs)
            elif warp == self.mma_warp:
                self._mma2(
                    st,
                    tiled_mma,
                    a_layout,
                    b_layout,
                    sfa_layout,
                    sfb_layout,
                    tile_limit,
                    nt,
                    pr,
                    npairs,
                    rank,
                )
            elif warp < self.epi_warps:
                griddepcontrol_wait()
                self._epilogue2(
                    st,
                    tiled_mma,
                    tile_limit,
                    h_addr,
                    h_sf_addr,
                    zero,
                    nt,
                    pr,
                    npairs,
                    rank,
                    tidx,
                )
                fence_acq_rel_sys()

            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            tk = st.ticket.get_tensor(cute.make_layout((4,)))
            cute.arch.barrier()
            if tidx == 0:
                tk[0] = atom_add_acq_rel_gpu(base + Int64(CTA_COUNT_WORD * 4), Int32(1))
            cute.arch.barrier()
            if tk[0] == Int32(nctas_) - 1:
                if tidx < self.world:
                    apeer = ld_nc_u64(peers + Int64(tidx) * 8)
                    if cutlass.const_expr(self.v2):
                        st_release_sys_u32(
                            apeer + Int64((DONE_FLAGS + my_rank * FLAG_STRIDE) * 4), epoch
                        )
                    else:
                        fence_acq_rel_sys()
                        st_relaxed_u32(
                            apeer + Int64((DONE_FLAGS + my_rank * FLAG_STRIDE) * 4), epoch
                        )
                if tidx == 0:
                    if cutlass.const_expr(self.v2):
                        st_relaxed_gpu_u32(base + Int64(CTA_COUNT_WORD * 4), Int32(0))
                        st_relaxed_gpu_u32(base + Int64(CALL_WORD * 4), epoch)
                    else:
                        st_relaxed_u32(base + Int64(CTA_COUNT_WORD * 4), Int32(0))
                        st_relaxed_u32(base + Int64(CALL_WORD * 4), epoch)
            griddepcontrol_launch_dependents()

        @cute.jit
        def _epi_fc2_unshuffled_shfl(
            self,
            rAcc,
            tTR_cAcc,
            y_addr: Int64,
            row0: Int32,
            lim: Int32,
            mi: Int32,
            warp: Int32,
            lane: Int32,
        ):
            """Zero-SMEM FC2 epilogue pushing BF16 or MXFP8 (E4M3 + UE8M0) slots into owner rank."""
            del y_addr
            p2x, peers, slot_off, slot_sf_off, tmax = self._push
            if cutlass.const_expr(self.combine_mxfp8):
                rcp448 = rcp_approx(Float32(448.0))
                col_warp = Int64(mi * MMA_M + warp * 32)
                sf_col = Int64(mi * 4 + warp)
                for i in cutlass.range_constexpr(cute.size(rAcc)):
                    _r, n = tTR_cAcc[i]
                    p = row0 + n
                    if p < lim:
                        val = rAcc[i]
                        amax = abs_f32(val)
                        amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(1)))
                        amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(2)))
                        amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(4)))
                        amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(8)))
                        amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(16)))
                        sf, sc = mxfp8_scale(amax, rcp448)
                        v0 = val * sc
                        v1 = shfl_xor_f32(v0, Int32(1))
                        v2 = shfl_xor_f32(v0, Int32(2))
                        v3 = shfl_xor_f32(v1, Int32(2))
                        p0 = e4m3x4(v0, v1, v2, v3)
                        p1 = shfl_xor_i32(p0, Int32(4))
                        p2 = shfl_xor_i32(p0, Int32(8))
                        p3 = shfl_xor_i32(p1, Int32(8))
                        if (lane & Int32(15)) == Int32(0):
                            x = Int32(p2x[p])
                            g = x >> EXPANDED_SLOT_SHIFT
                            k = x & EXPANDED_SLOT_MASK
                            s = g // tmax
                            t = g - s * tmax
                            slot_idx = Int64(t) * self.top_k_actual + Int64(k)
                            peer_base = ld_nc_u64(peers + Int64(s) * 8)
                            st_v4(
                                peer_base
                                + slot_off
                                + slot_idx * self.hidden
                                + col_warp
                                + Int64(lane),
                                p0,
                                p1,
                                p2,
                                p3,
                            )
                            if lane == Int32(0):
                                st_u8(
                                    peer_base + slot_sf_off + slot_idx * self.sf_blocks + sf_col,
                                    sf,
                                )
            else:
                col_lane = Int64(mi * MMA_M + warp * 32) + Int64(lane)
                for i in cutlass.range_constexpr(cute.size(rAcc)):
                    _r, n = tTR_cAcc[i]
                    p = row0 + n
                    if p < lim:
                        v0 = rAcc[i]
                        v1 = shfl_xor_f32(v0, Int32(1))
                        b0 = bf16x2(v0, v1)
                        b1 = shfl_xor_i32(b0, Int32(2))
                        b2 = shfl_xor_i32(b0, Int32(4))
                        b3 = shfl_xor_i32(b1, Int32(4))
                        if (lane & Int32(7)) == Int32(0):
                            x = Int32(p2x[p])
                            g = x >> EXPANDED_SLOT_SHIFT
                            k = x & EXPANDED_SLOT_MASK
                            s = g // tmax
                            t = g - s * tmax
                            dst = ld_nc_u64(peers + Int64(s) * 8) + slot_off
                            slot_addr = (
                                dst
                                + (
                                    (Int64(t) * self.top_k_actual + Int64(k)) * self.hidden
                                    + col_lane
                                )
                                * 2
                            )
                            if cutlass.const_expr(self.v2):
                                st_cs_v4(slot_addr, b0, b1, b2, b3)
                            else:
                                st_v4(slot_addr, b0, b1, b2, b3)

    Ml5EpFc2Push2CtaKernel.kernel.set_name_prefix(
        Ml5EpFc2Push2CtaKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    # -----------------------------------------------------------------------
    # 4. Ml5EpCombineReduceKernel (192 threads = 6 warps/CTA, ZERO SMEM, PDL)
    # -----------------------------------------------------------------------

    class Ml5EpCombineReduceKernel:
        """Deterministic FP32 slot combine (+ optional fused ``fc2_norm + MXFP8 quant``) on owner rank.

        Each CTA uses ``hidden // 8`` threads (``192 = 6 warps`` for ML5 ``L = 1536``), so every
        thread ``tid`` owns 8 contiguous columns ``col = tid * 8`` (16 B in BF16 / 8 B in E4M3).

        Supports four compile-time specializations (zero runtime overhead):
          1. ``combine_mxfp8=False, fuse_norm_mxfp8=False`` (legacy BF16 combine, 0 SMEM):
             Reads BF16 slots via ``ld_cg_v4`` -> writes BF16 ``out [ntok, L]``.
          2. ``combine_mxfp8=True, fuse_norm_mxfp8=False`` (SM103 MXFP8 slots -> BF16 out, 0 SMEM):
             Reads 8 E4M3 bytes via ``ld_cg_v2`` + 1 UE8M0 scale byte via ``ld_cg_u8`` (shared by
             4 consecutive lanes owning the same 32-element MX block) -> unpacks & scales in FP32 ->
             writes BF16 ``out [ntok, L]``.
          3. ``combine_mxfp8={False,True}, fuse_norm_mxfp8=True`` (SM103 fused
             ``Combine + fc2_norm + 128x4 MXFP8 quant`` row epilogue, 32 B SMEM):
             After accumulating the weighted sum in FP32, rounds to BF16 in registers, performs
             warp + 6-warp SMEM RMSNorm reduction directly in registers, applies ``fc2_norm_w``,
             quantizes per-32 blocks to E4M3 + 128x4-swizzled UE8M0 via ``mxfp8_block32_quant_v8``
             (0 FP64 ops, 0 spills), writes ``out_fp8 [ntok, L]`` via ``st_v2`` + aligned 4B
             ``out_sf`` via ``st_u32``, AND inline zero-fills padded scale rows
             ``[ntok, pad_up(ntok, 128))`` — eliminating 78 standalone kernel launches/step and
             the intermediate BF16 HBM round-trip before ``fc2_latent``!
        """

        def __init__(
            self,
            world: int,
            *,
            top_k_actual: int = ML5_TOP_K_ACTUAL,
            top_k_pad: int = ML5_TOP_K_PAD,
            hidden: int = ML5_LATENT_HIDDEN,
            combine_mxfp8: bool = False,
            fuse_norm_mxfp8: bool = False,
            v2: bool = False,
        ):
            if not (2 <= world <= MAX_WORLD):
                raise ValueError(f"world={world} out of [2, {MAX_WORLD}]")
            if hidden <= 0 or hidden % 256 != 0:
                raise ValueError(f"hidden={hidden} must be a positive multiple of 256")
            if top_k_pad <= 0 or top_k_pad % 4 != 0 or not (1 <= top_k_actual <= top_k_pad):
                raise ValueError(f"Invalid top_k_actual={top_k_actual}, top_k_pad={top_k_pad}")
            self.W = int(world)
            self.K = int(top_k_actual)
            self.K_PAD = int(top_k_pad)
            self.K_VECS = self.K_PAD // 4  # 3 for TOP_K_PAD=12
            self.H = int(hidden)
            self.threads = self.H // 8  # 192 = 6 warps for L=1536
            self.num_warps = self.threads // 32  # 6 warps for L=1536
            self.row_bytes = self.H * 2  # 3072 B (BF16 row)
            self.tok_slot_bytes = self.K * self.row_bytes  # 30720 B (BF16)
            self.sf_blocks = self.H // ML5_MX_BLOCK_SIZE  # 48 for L=1536
            self.k_tiles4 = self.sf_blocks // 4  # 12 for L=1536
            self.sf_tile_row_stride = 128 * self.sf_blocks  # 6144 B for L=1536
            self.tok_fp8_slot_bytes = self.K * self.H  # 15360 B (MXFP8 data)
            self.tok_sf_slot_bytes = self.K * self.sf_blocks  # 480 B (MXFP8 scales)
            self.w_row_bytes = self.K_PAD * 4  # 48 B
            self.combine_mxfp8 = bool(combine_mxfp8)
            self.fuse_norm_mxfp8 = bool(fuse_norm_mxfp8)
            self.v2 = bool(v2)

        @cute.jit
        def __call__(
            self,
            wts: Int64,
            out: Int64,
            out_sf: Int64,
            fc2_norm_w: Int64,
            base: Int64,
            slot_off: Int64,
            slot_sf_off: Int64,
            ntok: Int32,
            real_rows: Int64,
            eps: Float32,
            ctas: Int32,
            stream: cuda.CUstream,
        ):
            if cutlass.const_expr(self.fuse_norm_mxfp8):
                # Declared inside @cute.jit __call__ (cutlass 4.8.0 requirement).
                @cute.struct
                class SharedStorage:
                    warp_sq: cute.struct.Align[cute.struct.MemRange[Float32, 32], 16]

                self.shared_storage = SharedStorage
                smem_bytes = self.shared_storage.size_in_bytes()
            else:
                smem_bytes = 0
            self.kernel(
                wts,
                out,
                out_sf,
                fc2_norm_w,
                base,
                slot_off,
                slot_sf_off,
                ntok,
                real_rows,
                eps,
            ).launch(
                grid=(ctas, 1, 1),
                block=(self.threads, 1, 1),
                smem=smem_bytes,
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            wts: Int64,
            out: Int64,
            out_sf: Int64,
            fc2_norm_w: Int64,
            base: Int64,
            slot_off: Int64,
            slot_sf_off: Int64,
            ntok: Int32,
            real_rows: Int64,
            eps: Float32,
        ):
            W, K = self.W, self.K
            tid, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            nblk, _, _ = cute.arch.grid_dim()
            warp = tid // 32
            lane = tid - warp * 32

            griddepcontrol_wait()

            # Wait for every EP rank to finish FC2 slot pushes for this call epoch.
            epoch = ld_relaxed_u32(base + Int64(CALL_WORD * 4))
            if tid < W:
                wflag = base + Int64((DONE_FLAGS + tid * FLAG_STRIDE) * 4)
                if cutlass.const_expr(self.v2):
                    wait_for_peer_epoch_v2(base, wflag, epoch)
                else:
                    wait_for_peer_epoch(base, wflag, epoch)
            cute.arch.barrier()

            nreal = ntok
            if real_rows != 0:
                nreal = cutlass.min(ntok, ld_b32(real_rows))

            col_bf16_off = Int64(tid) * 16
            col_fp8_off = Int64(tid) * 8
            sf_block_col = Int64(tid >> 2)  # 4 consecutive threads share one 32-element block
            slots = base + slot_off
            slots_sf = base + slot_sf_off
            acc = cute.make_rmem_tensor((8,), Float32)
            w_reg = cute.make_rmem_tensor((self.K_PAD,), Float32)

            if cutlass.const_expr(self.fuse_norm_mxfp8):
                st = utils.SmemAllocator().allocate(self.shared_storage)
                warp_sq_smem = st.warp_sq.get_tensor(cute.make_layout((32,)))
                nw_f = cute.make_rmem_tensor((8,), Float32)
                if nreal > Int32(0):
                    nw_v = ld_nc_v4(fc2_norm_w + col_bf16_off)
                    for e in cutlass.range_constexpr(4):
                        nw_f[2 * e] = lo_bf16_to_f32(nw_v[e])
                        nw_f[2 * e + 1] = hi_bf16_to_f32(nw_v[e])

            # Real tokens: deterministic FP32 accumulation across k = 0..K-1.
            for t in cutlass.range(bidx, nreal, nblk, unroll=1):
                w_base = wts + Int64(t) * self.w_row_bytes
                for q in cutlass.range_constexpr(self.K_VECS):
                    wv = ld_nc_v4(w_base + Int64(q * 16))
                    for e in cutlass.range_constexpr(4):
                        w_reg[q * 4 + e] = bits_to_f32(wv[e])
                for i in cutlass.range_constexpr(8):
                    acc[i] = Float32(0.0)
                if cutlass.const_expr(self.combine_mxfp8):
                    tok_fp8 = slots + Int64(t) * self.tok_fp8_slot_bytes + col_fp8_off
                    tok_sf = slots_sf + Int64(t) * self.tok_sf_slot_bytes + sf_block_col
                    for k in cutlass.range(0, K, 1, unroll=1):
                        wk = w_reg[k]
                        if wk != Float32(0.0):
                            qv0, qv1 = ld_cg_v2(tok_fp8 + Int64(k) * self.H)
                            eb = ld_cg_u8(tok_sf + Int64(k) * self.sf_blocks)
                            w_sc = wk * ue8m0_to_f32(eb)
                            f0, f1, f2, f3 = unpack_e4m3x4_to_f32(qv0)
                            acc[0] = acc[0] + w_sc * f0
                            acc[1] = acc[1] + w_sc * f1
                            acc[2] = acc[2] + w_sc * f2
                            acc[3] = acc[3] + w_sc * f3
                            f4, f5, f6, f7 = unpack_e4m3x4_to_f32(qv1)
                            acc[4] = acc[4] + w_sc * f4
                            acc[5] = acc[5] + w_sc * f5
                            acc[6] = acc[6] + w_sc * f6
                            acc[7] = acc[7] + w_sc * f7
                else:
                    tok_slots = slots + Int64(t) * self.tok_slot_bytes + col_bf16_off
                    for k in cutlass.range_constexpr(K):
                        wk = w_reg[k]
                        if wk != Float32(0.0):
                            yv = ld_cg_v4(tok_slots + Int64(k) * self.row_bytes)
                            for e in cutlass.range_constexpr(4):
                                acc[2 * e] = acc[2 * e] + wk * lo_bf16_to_f32(yv[e])
                                acc[2 * e + 1] = acc[2 * e + 1] + wk * hi_bf16_to_f32(yv[e])

                if cutlass.const_expr(self.fuse_norm_mxfp8):
                    # Round combined row to BF16 (matches fast_rmsnorm(combined_bf16, fc2_norm))
                    # then perform single-pass row RMSNorm + 128x4 MXFP8 quant in registers!
                    local_sq = Float32(0.0)
                    for i in cutlass.range_constexpr(8):
                        xb = round_bf16_f32(acc[i])
                        acc[i] = xb
                        local_sq = local_sq + xb * xb
                    wsq = warp_sum_f32(local_sq)
                    if lane == Int32(0):
                        warp_sq_smem[warp] = wsq
                    cute.arch.barrier()
                    p_sq = Float32(0.0)
                    if lane < self.num_warps:
                        p_sq = warp_sq_smem[lane]
                    tot_sq = warp_sum_f32(p_sq)
                    inv_rms = rsqrt_rms_f32(tot_sq, Float32(1.0 / self.H), eps)
                    # Match ML5 rms_norm rounding: round normalized value to BF16 before weight mul,
                    # and round final product to BF16 before MXFP8 quantization.
                    y0 = round_bf16_f32(round_bf16_f32(acc[0] * inv_rms) * nw_f[0])
                    y1 = round_bf16_f32(round_bf16_f32(acc[1] * inv_rms) * nw_f[1])
                    y2 = round_bf16_f32(round_bf16_f32(acc[2] * inv_rms) * nw_f[2])
                    y3 = round_bf16_f32(round_bf16_f32(acc[3] * inv_rms) * nw_f[3])
                    y4 = round_bf16_f32(round_bf16_f32(acc[4] * inv_rms) * nw_f[4])
                    y5 = round_bf16_f32(round_bf16_f32(acc[5] * inv_rms) * nw_f[5])
                    y6 = round_bf16_f32(round_bf16_f32(acc[6] * inv_rms) * nw_f[6])
                    y7 = round_bf16_f32(round_bf16_f32(acc[7] * inv_rms) * nw_f[7])
                    q_w0, q_w1, sf_u32 = mxfp8_block32_quant_v8(y0, y1, y2, y3, y4, y5, y6, y7)
                    if cutlass.const_expr(self.v2):
                        # Pair adjacent even/odd lanes into a single 128-bit STG.E.128 (0 STG.E.64!).
                        q_w2 = shfl_down_b32(q_w0, Int32(1))
                        q_w3 = shfl_down_b32(q_w1, Int32(1))
                        if (lane & Int32(1)) == Int32(0):
                            st_v4(out + Int64(t) * self.H + col_fp8_off, q_w0, q_w1, q_w2, q_w3)
                    else:
                        st_v2(out + Int64(t) * self.H + col_fp8_off, q_w0, q_w1)
                    if (lane & Int32(15)) == Int32(0):
                        kb4 = tid >> Int32(4)
                        sf_off = r128c4_sf_word_byte_off(t, kb4, Int32(self.sf_tile_row_stride))
                        st_u32(out_sf + sf_off, sf_u32)
                else:
                    st_v4(
                        out + Int64(t) * self.row_bytes + col_bf16_off,
                        pack_bf16x2(acc[0], acc[1]),
                        pack_bf16x2(acc[2], acc[3]),
                        pack_bf16x2(acc[4], acc[5]),
                        pack_bf16x2(acc[6], acc[7]),
                    )

            # Padding tail tokens (skipped at dispatch): deterministic zero output.
            z = Int32(0)
            if cutlass.const_expr(self.fuse_norm_mxfp8):
                for t in cutlass.range(nreal + bidx, ntok, nblk, unroll=1):
                    if cutlass.const_expr(self.v2):
                        if (lane & Int32(1)) == Int32(0):
                            st_v4(out + Int64(t) * self.H + col_fp8_off, z, z, z, z)
                    else:
                        st_v2(out + Int64(t) * self.H + col_fp8_off, z, z)
                    if (lane & Int32(15)) == Int32(0):
                        kb4 = tid >> Int32(4)
                        sf_off = r128c4_sf_word_byte_off(t, kb4, Int32(self.sf_tile_row_stride))
                        st_u32(out_sf + sf_off, z)
                # Inline zero-fill of trailing 128-row-padded scale rows [ntok, pad_up(ntok, 128)).
                if ntok > Int32(0):
                    padded_m = ((ntok + Int32(127)) >> Int32(7)) << Int32(7)
                    pad_words = (padded_m - ntok) * Int32(self.k_tiles4)
                    z_gid = bidx * Int32(self.threads) + tid
                    z_stride = nblk * Int32(self.threads)
                    z_idx = z_gid
                    while z_idx < pad_words:
                        p_rel = z_idx // Int32(self.k_tiles4)
                        p_kb4 = z_idx - p_rel * Int32(self.k_tiles4)
                        p_row = ntok + p_rel
                        p_off = r128c4_sf_word_byte_off(
                            p_row, p_kb4, Int32(self.sf_tile_row_stride)
                        )
                        st_u32(out_sf + p_off, z)
                        z_idx = z_idx + z_stride
            else:
                for t in cutlass.range(nreal + bidx, ntok, nblk, unroll=1):
                    st_v4(out + Int64(t) * self.row_bytes + col_bf16_off, z, z, z, z)

            griddepcontrol_launch_dependents()

    Ml5EpCombineReduceKernel.kernel.set_name_prefix(
        Ml5EpCombineReduceKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    # -----------------------------------------------------------------------
    # Compiled Kernel Caches
    # -----------------------------------------------------------------------

    @functools.cache
    def _compiled_dispatch(
        world: int,
        num_experts: int,
        hidden_bytes: int,
        sf_bytes: int,
        top_k_pad: int,
        groups: int,
        threads: int,
        v2: bool = False,
    ):
        kernel = Ml5EpDispatchKernel(
            world,
            num_experts=num_experts,
            hidden_bytes=hidden_bytes,
            sf_bytes=sf_bytes,
            top_k_pad=top_k_pad,
            groups=groups,
            threads=threads,
            v2=v2,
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
            Int32(1),
            Int32(1),
            Int32(0),
            a,
            Int32(1),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )

    @functools.cache
    def _compiled_fc2_push_1cta(
        n_tile: int,
        inter: int,
        world: int,
        top_k_actual: int,
        hidden: int,
        max_stages: int,
        const_grid: int,
        combine_mxfp8: bool = False,
        v2: bool = False,
    ):
        kernel = Ml5EpFc2Push1CtaKernel(
            n_tile=n_tile,
            inter=inter,
            world=world,
            top_k_actual=top_k_actual,
            hidden=hidden,
            max_stages=max_stages,
            const_grid=const_grid,
            combine_mxfp8=combine_mxfp8,
            v2=v2,
        )
        dev = torch.device("cuda")
        i32 = torch.zeros(64, dtype=torch.int32, device=dev)
        dummy = make_ptr(cutlass.Float4E2M1FN, 1 << 20, cute.AddressSpace.gmem, assumed_align=32)
        dummy_sf = make_ptr(
            cutlass.Float8E8M0FNU, 1 << 20, cute.AddressSpace.gmem, assumed_align=32
        )
        a = Int64(1 << 20)
        return cute.compile(
            kernel,
            dummy,
            dummy_sf,
            Int32(1),
            a,
            a,
            _i32_arg(i32),
            _i32_arg(i32),
            _i32_arg(i32),
            _i32_arg(i32[:1]),
            a,
            a,
            a,
            a,
            Int32(1),
            Int32(0),
            Int32(const_grid or 1),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )

    @functools.cache
    def _compiled_fc2_push_2cta(
        n_tile: int,
        inter: int,
        world: int,
        top_k_actual: int,
        hidden: int,
        max_stages: int,
        max_acc_stages: int,
        combine_mxfp8: bool = False,
        v2: bool = False,
    ):
        kernel = Ml5EpFc2Push2CtaKernel(
            n_tile=n_tile,
            inter=inter,
            world=world,
            top_k_actual=top_k_actual,
            hidden=hidden,
            max_stages=max_stages,
            max_acc_stages=max_acc_stages,
            combine_mxfp8=combine_mxfp8,
            v2=v2,
        )
        dev = torch.device("cuda")
        i32 = torch.zeros(64, dtype=torch.int32, device=dev)
        dummy = make_ptr(cutlass.Float4E2M1FN, 1 << 20, cute.AddressSpace.gmem, assumed_align=32)
        dummy_sf = make_ptr(
            cutlass.Float8E8M0FNU, 1 << 20, cute.AddressSpace.gmem, assumed_align=32
        )
        a = Int64(1 << 20)
        return cute.compile(
            kernel,
            dummy,
            dummy_sf,
            Int32(1),
            a,
            a,
            _i32_arg(i32),
            _i32_arg(i32),
            _i32_arg(i32),
            _i32_arg(i32[:1]),
            a,
            a,
            a,
            a,
            Int32(1),
            Int32(0),
            Int32(2),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )

    @functools.cache
    def _compiled_combine_reduce(
        world: int,
        top_k_actual: int,
        top_k_pad: int,
        hidden: int,
        combine_mxfp8: bool = False,
        fuse_norm_mxfp8: bool = False,
        v2: bool = False,
    ):
        kernel = Ml5EpCombineReduceKernel(
            world,
            top_k_actual=top_k_actual,
            top_k_pad=top_k_pad,
            hidden=hidden,
            combine_mxfp8=combine_mxfp8,
            fuse_norm_mxfp8=fuse_norm_mxfp8,
            v2=v2,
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
            Int32(1),
            a,
            Float32(1e-6),
            Int32(1),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


# ---------------------------------------------------------------------------
# Public Launch Entry Points
# ---------------------------------------------------------------------------


def choose_dispatch_launch_v2(
    world: int,
    tmax: int,
    sm_count: int = 152,
    *,
    v2: bool | None = None,
) -> tuple[int, int, int]:
    """Return ``(groups, threads, grid_ctas)`` for :func:`run_ml5_ep_dispatch`.

    In SM103 v2 (``sm103_dep_ep_a2a_v2``):
      - Selects ``G = 1`` (1 warp per token reads HBM ONCE and pushes to all selected peers!)
        whenever ``tmax >= 16``, eliminating 2x-4x redundant HBM reads of ``xq/xsf`` vs ``G=2..4``.
      - For tiny ``tmax < 16`` and ``world >= 4``, keeps ``G = 2`` so enough warps stay active.
      - Uses ``256`` threads (8 warps/CTA) and sizes ``grid = min(sm_count, max(1, ceil(tmax*G / 8)))``
        so idle CTAs NEVER sit waiting on ``DCOUNT`` atomics or starve ``main_stream`` during SM103
        2-stream Shortcut-MoE overlap!
    """
    use_v2 = dep_ep_a2a_v2_enabled(ep_size=int(world)) if v2 is None else bool(v2)
    if not use_v2:
        return default_dispatch_groups(world), DISPATCH_THREADS, int(sm_count)
    g = 1 if (tmax >= 16 or world < 4) else 2
    threads = 256
    wpb = threads // 32
    work_warps = max(1, int(tmax) * g)
    ctas = max(1, min(int(sm_count), (work_warps + wpb - 1) // wpb))
    return g, threads, ctas


def run_ml5_ep_dispatch(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    topk_ids_pad: torch.Tensor,
    peers: torch.Tensor,
    base: int,
    offs: torch.Tensor,
    tmax: int,
    rank: int,
    world: int,
    *,
    num_experts: int = ML5_NUM_EXPERTS,
    real_rows: Optional[torch.Tensor] = None,
    groups: Optional[int] = None,
    threads: Optional[int] = None,
    use_v2: Optional[bool] = None,
) -> None:
    """Launch :class:`Ml5EpDispatchKernel` on the current stream (ZERO dispatch weight bytes)."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("run_ml5_ep_dispatch requires cutlass CuTe-DSL runtime")
    ntok, top_k_pad = topk_ids_pad.shape
    hidden_bytes = int(xq.shape[1]) * xq.element_size()
    sf_bytes = int(xsf.shape[1]) * xsf.element_size()
    sms = num_sms(xq.device)
    eff_v2 = dep_ep_a2a_v2_enabled(ep_size=int(world)) if use_v2 is None else bool(use_v2)
    auto_g, auto_threads, auto_ctas = choose_dispatch_launch_v2(
        int(world), int(tmax), sms, v2=eff_v2
    )
    g = auto_g if groups is None else int(groups)
    eff_threads = auto_threads if threads is None else int(threads)
    eff_ctas = auto_ctas if (groups is None and threads is None) else sms
    fn = _compiled_dispatch(
        int(world),
        int(num_experts),
        hidden_bytes,
        sf_bytes,
        int(top_k_pad),
        g,
        eff_threads,
        eff_v2,
    )
    fn(
        Int64(xq.data_ptr() if ntok > 0 else 0),
        Int64(xsf.data_ptr() if ntok > 0 else 0),
        Int64(topk_ids_pad.data_ptr() if ntok > 0 else 0),
        Int64(peers.data_ptr()),
        Int64(base),
        Int64(offs.data_ptr()),
        Int32(ntok),
        Int32(tmax),
        Int32(rank),
        Int64(real_rows.data_ptr() if real_rows is not None else 0),
        Int32(eff_ctas),
        cuda.CUstream(torch.cuda.current_stream(xq.device).cuda_stream),
    )


def run_ml5_ep_fc2_push_1cta(
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    h: torch.Tensor,
    h_sf: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_limit: torch.Tensor,
    p2x: torch.Tensor,
    num_tiles: torch.Tensor,
    peers: torch.Tensor,
    base: int,
    slot_off: int,
    tmax: int,
    rank: int,
    world: int,
    *,
    n_tile: int = 32,
    top_k_actual: int = ML5_TOP_K_ACTUAL,
    max_stages: int = 16,
    grid: Optional[int] = None,
    combine_mxfp8: bool = False,
    slot_sf_off: int = 0,
    use_v2: Optional[bool] = None,
) -> None:
    """Launch 1-CTA zero-SMEM FC2 push epilogue (BF16 or MXFP8) + ``DONE_FLAGS`` publish."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("run_ml5_ep_fc2_push_1cta requires cutlass CuTe-DSL runtime")
    if n_tile not in SUPPORTED_1CTA_N_TILES:
        raise ValueError(f"1-CTA FC2 push n_tile={n_tile} must be one of {SUPPORTED_1CTA_N_TILES}")
    hidden, inter = int(w2.shape[1]), int(w2.shape[2]) * 2
    g = int(grid) if grid is not None else num_sms(w2.device)
    # Live 4x GB300 validation (-33 us/39L polish): keep FC2Push on v1 unless explicitly opted in.
    eff_v2 = False if use_v2 is None else bool(use_v2)
    fn = _compiled_fc2_push_1cta(
        int(n_tile),
        inter,
        int(world),
        int(top_k_actual),
        hidden,
        int(max_stages),
        g,
        bool(combine_mxfp8),
        eff_v2,
    )
    fn(
        _fp4_ptr(w2),
        _sf_ptr(w2_sf),
        Int32(w2.shape[0]),
        Int64(h.data_ptr()),
        Int64(h_sf.data_ptr()),
        _i32_arg(tile_expert),
        _i32_arg(tile_limit),
        _i32_arg(p2x),
        _i32_arg(num_tiles),
        Int64(peers.data_ptr()),
        Int64(base),
        Int64(slot_off),
        Int64(slot_sf_off),
        Int32(tmax),
        Int32(rank),
        Int32(g),
        cuda.CUstream(torch.cuda.current_stream(w2.device).cuda_stream),
    )


def run_ml5_ep_fc2_push_2cta(
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    h: torch.Tensor,
    h_sf: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_limit: torch.Tensor,
    p2x: torch.Tensor,
    num_tiles: torch.Tensor,
    peers: torch.Tensor,
    base: int,
    slot_off: int,
    tmax: int,
    rank: int,
    world: int,
    *,
    n_tile: int = 128,
    top_k_actual: int = ML5_TOP_K_ACTUAL,
    max_stages: int = 16,
    max_acc_stages: int = 3,
    grid: Optional[int] = None,
    combine_mxfp8: bool = False,
    slot_sf_off: int = 0,
    use_v2: Optional[bool] = None,
) -> None:
    """Launch 2-CTA zero-SMEM FC2 push epilogue (BF16 or MXFP8) + ``DONE_FLAGS`` publish."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("run_ml5_ep_fc2_push_2cta requires cutlass CuTe-DSL runtime")
    if n_tile not in SUPPORTED_2CTA_N_TILES:
        raise ValueError(
            f"2-CTA FC2 push n_tile={n_tile} must be power-of-two in {SUPPORTED_2CTA_N_TILES}"
        )
    hidden, inter = int(w2.shape[1]), int(w2.shape[2]) * 2
    g = int(grid) if grid is not None else max_pair_ctas()
    if g % 2 != 0:
        raise ValueError(f"2-CTA FC2 push grid must be even, got {g}")
    # Live 4x GB300 validation (-33 us/39L polish): keep FC2Push on v1 unless explicitly opted in.
    eff_v2 = False if use_v2 is None else bool(use_v2)
    fn = _compiled_fc2_push_2cta(
        int(n_tile),
        inter,
        int(world),
        int(top_k_actual),
        hidden,
        int(max_stages),
        int(max_acc_stages),
        bool(combine_mxfp8),
        eff_v2,
    )
    fn(
        _fp4_ptr(w2),
        _sf_ptr(w2_sf),
        Int32(w2.shape[0]),
        Int64(h.data_ptr()),
        Int64(h_sf.data_ptr()),
        _i32_arg(tile_expert),
        _i32_arg(tile_limit),
        _i32_arg(p2x),
        _i32_arg(num_tiles),
        Int64(peers.data_ptr()),
        Int64(base),
        Int64(slot_off),
        Int64(slot_sf_off),
        Int32(tmax),
        Int32(rank),
        Int32(g),
        cuda.CUstream(torch.cuda.current_stream(w2.device).cuda_stream),
    )


def run_ml5_ep_combine_reduce(
    topk_weights_pad: torch.Tensor,
    out: torch.Tensor,
    base: int,
    slot_off: int,
    world: int,
    *,
    top_k_actual: int = ML5_TOP_K_ACTUAL,
    real_rows: Optional[torch.Tensor] = None,
    combine_mxfp8: bool = False,
    slot_sf_off: int = 0,
    out_sf: Optional[torch.Tensor] = None,
    fc2_norm_w: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    use_v2: Optional[bool] = None,
) -> None:
    """Launch :class:`Ml5EpCombineReduceKernel` (192 threads/CTA, deterministic FP32).

    When ``fc2_norm_w`` and ``out_sf`` are provided (``fuse_norm_mxfp8=True``), executes the
    SM103 fused ``Combine + fc2_norm + 128x4 MXFP8 quant`` epilogue directly in registers,
    writing ``out`` (``[ntok, L]`` E4M3) and ``out_sf`` (``[pad_up(ntok,128)*(L//32)]`` uint8
    128x4-swizzled UE8M0, with padded rows zero-filled inline!).

    Note: Even when ``ntok == 0`` (idle ADP rank), we STILL launch 1 CTA so this rank waits on
    all peers' ``DONE_FLAGS`` before proceeding to the next MoE layer's dispatch! That guarantees
    strict epoch ordering across active and idle ranks with zero race risk.
    """
    if not _HAS_CUTEDSL:
        raise RuntimeError("run_ml5_ep_combine_reduce requires cutlass CuTe-DSL runtime")
    ntok, top_k_pad = topk_weights_pad.shape
    hidden = int(out.shape[1])
    fuse_norm_mxfp8 = fc2_norm_w is not None and out_sf is not None
    if (fc2_norm_w is None) != (out_sf is None):
        raise ValueError("fc2_norm_w and out_sf must either both be supplied or both be None")
    if topk_weights_pad.dtype != torch.float32 or not topk_weights_pad.is_contiguous():
        raise ValueError(
            f"topk_weights_pad must be contiguous float32, got {topk_weights_pad.dtype}"
        )
    if fuse_norm_mxfp8:
        assert fc2_norm_w is not None and out_sf is not None
        if out.dtype != torch.float8_e4m3fn or not out.is_contiguous():
            raise ValueError(f"fused out must be contiguous float8_e4m3fn, got {out.dtype}")
        if out_sf.dtype != torch.uint8 or not out_sf.is_contiguous():
            raise ValueError(f"fused out_sf must be contiguous uint8, got {out_sf.dtype}")
        if fc2_norm_w.dtype != torch.bfloat16 or not fc2_norm_w.is_contiguous():
            raise ValueError(f"fc2_norm_w must be contiguous bfloat16, got {fc2_norm_w.dtype}")
        if int(fc2_norm_w.numel()) != hidden:
            raise ValueError(f"fc2_norm_w numel ({fc2_norm_w.numel()}) != hidden ({hidden})")
        if ntok > 0:
            expected_sf = _swizzled_sf_numel(ntok, hidden)
            if int(out_sf.numel()) < expected_sf:
                raise ValueError(
                    f"out_sf too small: got {out_sf.numel()}, expected >= {expected_sf}"
                )
            if (
                topk_weights_pad.data_ptr() % 16 != 0
                or out.data_ptr() % 8 != 0
                or out_sf.data_ptr() % 4 != 0
                or fc2_norm_w.data_ptr() % 16 != 0
            ):
                raise ValueError(
                    "Fused combine inputs/outputs must satisfy vector pointer alignment"
                )
    else:
        if out.dtype != torch.bfloat16 or not out.is_contiguous():
            raise ValueError(f"out must be contiguous bfloat16, got {out.dtype}")
        if ntok > 0 and (topk_weights_pad.data_ptr() % 16 != 0 or out.data_ptr() % 16 != 0):
            raise ValueError("topk_weights_pad and out base pointers must be 16-byte aligned")

    # Live 4x GB300 validation (-33 us/39L polish): keep Combine on v1 unless explicitly opted in.
    eff_v2 = False if use_v2 is None else bool(use_v2)
    if eff_v2 and fuse_norm_mxfp8 and ntok > 0 and out.data_ptr() % 16 != 0:
        eff_v2 = False
    fn = _compiled_combine_reduce(
        int(world),
        int(top_k_actual),
        int(top_k_pad),
        hidden,
        bool(combine_mxfp8),
        bool(fuse_norm_mxfp8),
        eff_v2,
    )
    sms = num_sms(out.device)
    grid = max(1, min(4 * sms, ntok)) if ntok > 0 else 1
    fn(
        Int64(topk_weights_pad.data_ptr() if ntok > 0 else 0),
        Int64(out.data_ptr() if ntok > 0 else 0),
        Int64(out_sf.data_ptr() if (fuse_norm_mxfp8 and ntok > 0 and out_sf is not None) else 0),
        Int64(fc2_norm_w.data_ptr() if (fuse_norm_mxfp8 and fc2_norm_w is not None) else 0),
        Int64(base),
        Int64(slot_off),
        Int64(slot_sf_off),
        Int32(ntok),
        Int64(real_rows.data_ptr() if real_rows is not None else 0),
        Float32(eps),
        Int32(grid),
        cuda.CUstream(torch.cuda.current_stream(out.device).cuda_stream),
    )


__all__ = [
    "DEFAULT_DEP_EP_A2A_V2_MAX_EP",
    "DISPATCH_THREADS",
    "EXPANDED_SLOT_MASK",
    "EXPANDED_SLOT_SHIFT",
    "choose_dispatch_launch_v2",
    "default_dispatch_groups",
    "dep_ep_a2a_v2_enabled",
    "dep_ep_a2a_v2_max_ep",
    "ep_combine_reduce_fc2_norm_mxfp8_ref",
    "ep_combine_reduce_fp32_ref",
    "ep_combine_reduce_mxfp8_fp32_ref",
    "ep_fc2_mxfp8_pack_ref",
    "ep_fc2_mxfp8_unpack_ref",
    "run_ml5_ep_combine_reduce",
    "run_ml5_ep_dispatch",
    "run_ml5_ep_fc2_push_1cta",
    "run_ml5_ep_fc2_push_2cta",
]
if _HAS_CUTEDSL:
    __all__.extend(
        [
            "Ml5EpCombineReduceKernel",
            "Ml5EpDispatchKernel",
            "Ml5EpFc2Push1CtaKernel",
            "Ml5EpFc2Push2CtaKernel",
        ]
    )
