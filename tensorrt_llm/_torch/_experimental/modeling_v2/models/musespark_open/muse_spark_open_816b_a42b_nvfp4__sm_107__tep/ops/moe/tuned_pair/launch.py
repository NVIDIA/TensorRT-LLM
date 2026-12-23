# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Launcher of the tuned Rubin NVFP4 MoE expert pair (``MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_KF01C71``).

FC1 / FC2 are the vendored kernels in ``./rmoe``: the Rubin contiguous grouped block-scaled gather GEMM + SwiGLU and
finalize kernels with the tuning hooks set below (FC1: a 256-column N tile with a capped persistent grid, paired B
k-tiles, L2 EVICT_FIRST weight loads; FC2: the 128-column tile with an atomic dynamic tile scheduler, valid-row A boxes
and a B prefill before the hand-off acquire). In-server: pad rows are not stored (KF_ZERO_PAD False); FC1's persistent
CTA cap is passed by the caller (static per step: ``fc1_ctas_for(step_rows)``); the caller
(``shared_ep_cute_experts.SharedEpCuteExpertsSm107Chain``) owns the counters buffer, with ``SCHED_WORDS`` words in front
of the hand-off counters: FC2's dynamic tile counter lives KF_SCHED_BYTES below ``handoff_addr`` and is reset by FC2's
last CTA. Same arithmetic as the stock Rubin pair (bitwise)."""

import cuda.bindings.driver as cuda  # noqa: E402
import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
import torch  # noqa: E402
from cutlass.cute.runtime import make_ptr  # noqa: E402

from tensorrt_llm._torch.utils import ActivationType  # noqa: E402

from .rmoe.rubin_contiguous_gather_grouped_blockscaled_gemm_act_fusion import (
    Sm107BlockScaledContiguousGatherGroupedGemmActFusionKernel as FC1Kernel,  # noqa: E402
)
from .rmoe.rubin_contiguous_grouped_blockscaled_gemm_finalize_fusion import (
    Sm107BlockScaledContiguousGroupedGemmFinalizeFusionKernel as FC2Kernel,  # noqa: E402
)

TOP_K, TILE, SF_VEC = 1, 128, 16
FC1_TACTIC = ((128, 256, 256), (128, 256, 128), (1, 1), False, "cpasync")
FC2_TACTIC = ((128, 256, 256), (128, 256, 128), (1, 1), False)
FC1_CTAS_SMALL, FC1_CTAS_LARGE = 160, 184  # FC1 persistent CTAs for <= 13 / more M tiles
FC2_DYN_SCHED = True  # FC2 hands out its tiles (N-fast) from a global atomic counter instead of a static CTA stride
SCHED_WORDS = 64  # = KF_SCHED_BYTES / 4
FC2_TACTIC_NARROW = ((128, 128, 256), (128, 128, 128), (1, 1), False)
FC2_NARROW_MIN_TILES = (
    0  # calls with at least this many M tiles run FC2 at N=128 (twice the CTAs per M tile)
)


def _fc2_tactic(m_tiles):
    return FC2_TACTIC_NARROW if m_tiles >= FC2_NARROW_MIN_TILES else FC2_TACTIC


PF_FC2 = False  # FC1 L2-prefetches its share of the expert's FC2 weights after each tile's B loads
W_CACHE_POLICY = 0x12F0000000000000  # weight (B / SFB) TMA loads: L2 EVICT_FIRST (streamed once)
FC1_B_PAIR = 2  # FC1 issues B k-tiles in groups of this many adjacent k-tiles
FC2_B_PAIR = 0  # FC2 issues k-tiles in groups of this many adjacent k-tiles
FC1_B_PF_DIST = (
    0  # FC1's B producer L2-prefetches the B / SFB k-tile this many k-tiles ahead of each load
)
PF_SELF = False  # FC1 L2-prefetches each tile's whole B / SFB slice at the tile start


def _fc1_ctas(m_tiles):
    """FC1 persistent CTAs by the call's M tile count (host shape): the SMs FC1 leaves free host FC2 CTAs from FC1's
    start, which then pick up each M tile as soon as the hand-off publishes it."""
    return FC1_CTAS_SMALL if m_tiles <= 13 else FC1_CTAS_LARGE


FC2_A_ROWS_BLK = (
    32  # FC2 loads A (h) in 32-row TMA boxes, only those covering each tile's valid rows
)
FC2_PREFILL = 4  # FC2 loads up to this many B / SFB k-tiles (capped by its stages) before each hand-off acquire
KF_HALF_C = (
    True  # FC2 stages each epilogue row in two N halves: half the sC smem, one more A/B stage
)
KF_ZERO_PAD = False  # in-server: pad rows are not stored (the KF package stored them as 0 for its replay check)
_CACHE = {}
_MAC = {}
_CNT = {}


def _max_active_clusters(cluster_size):
    dev = torch.cuda.current_device()
    if (dev, cluster_size) not in _MAC:
        _MAC[(dev, cluster_size)] = cutlass.utils.HardwareInfo(
            device_id=dev
        ).get_max_active_clusters(cluster_size)
    return _MAC[(dev, cluster_size)]


# (the candidate's _counters() is not used in-server: SharedEpCuteExperts owns the buffer)


def _fc1(
    a, b, a_sf, b_sf, alpha, tile_e, tile_lim, p2e, live, global_sf, handoff, w2, s2, fc1_ctas
):
    orig_m, k = a.size(0), a.size(1) * 2
    m = p2e.size(0)
    n = b.size(1)
    interm = n // 2  # codespell:ignore
    c = torch.empty(m, interm // 2, dtype=a.dtype, device=a.device)  # codespell:ignore
    c_sf = torch.empty(
        m * interm // SF_VEC,  # codespell:ignore
        dtype=a_sf.dtype,
        device=a_sf.device,
    )
    l = b.size(0)  # noqa: E741
    ptrs = (
        make_ptr(cutlass.Float4E2M1FN, a.data_ptr(), cute.AddressSpace.gmem, assumed_align=32),
        make_ptr(cutlass.Float4E2M1FN, b.data_ptr(), cute.AddressSpace.gmem, assumed_align=32),
        make_ptr(cutlass.Float8E4M3FN, a_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, b_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float4E2M1FN, c.data_ptr(), cute.AddressSpace.gmem, assumed_align=32),
        make_ptr(cutlass.Float8E4M3FN, c_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, alpha.data_ptr(), cute.AddressSpace.gmem),
        make_ptr(cutlass.Int32, tile_e.data_ptr(), cute.AddressSpace.gmem),
        make_ptr(cutlass.Int32, tile_lim.data_ptr(), cute.AddressSpace.gmem),
        make_ptr(cutlass.Int32, p2e.data_ptr(), cute.AddressSpace.gmem),
        make_ptr(cutlass.Int32, live.data_ptr(), cute.AddressSpace.gmem),
        make_ptr(cutlass.Float32, global_sf.data_ptr(), cute.AddressSpace.gmem),
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    mma_tiler, mma_inst, cluster, raster_m, a_path = FC1_TACTIC
    mac = min(
        _max_active_clusters(cluster[0] * cluster[1]), int(fc1_ctas)
    )  # static per step (rows), see fc1_ctas_for
    c_stride_m, c_sf_off = cutlass.Int64(0), cutlass.Int64(0)
    handoff_addr = cutlass.Int64(handoff.data_ptr())
    pf = dict(
        pf_w2_addr=cutlass.Int64(w2.data_ptr()),
        pf_s2_addr=cutlass.Int64(s2.data_ptr()),
        pf_w1_addr=cutlass.Int64(b.data_ptr()),
        pf_s1_addr=cutlass.Int64(b_sf.data_ptr()),
    )
    key = (
        "fc1",
        PF_FC2,
        PF_SELF,
        FC1_B_PF_DIST,
        FC1_B_PAIR,
        W_CACHE_POLICY,
        SF_VEC,
        TILE,
        TOP_K,
        mma_tiler,
        mma_inst,
        cluster,
        raster_m,
        False,
        a_path,
        int(ActivationType.Swiglu),
        None,
        None,
        mac,
        True,
        True,
        True,
    )
    if key not in _CACHE:
        gemm = FC1Kernel(
            sf_vec_size=SF_VEC,
            mma_inst_shape=mma_inst,
            mma_tiler=mma_tiler,
            cluster_shape_mn=cluster,
            vectorized_f32=True,
            topk=TOP_K,
            raster_along_m=raster_m,
            locality_domain_half_gemm=False,
            a_path=a_path,
            activation_type=ActivationType.Swiglu,
            situ_beta=None,
            situ_linear_beta=None,
            trtllm_gen_gated_layout=True,
            early_launch_dependents=True,
            mtile_handoff=True,
        )
        gemm.pf_fc2 = PF_FC2
        gemm.pf_fc2_chunks = n // mma_tiler[1]
        gemm.pf_w2_expert_bytes = w2.stride(0) * w2.element_size()
        gemm.pf_s2_expert_bytes = s2.stride(0) * s2.element_size()
        gemm.pf_self = PF_SELF
        gemm.kf_b_pf_dist = FC1_B_PF_DIST
        gemm.kf_b_pair = FC1_B_PAIR
        gemm.kf_b_cache_policy = W_CACHE_POLICY
        gemm.pf_w1_row_bytes = b.stride(1) * b.element_size()
        gemm.pf_s1_row_bytes = b_sf.size(2) if b_sf.dim() == 3 else b_sf.stride(1)
        gemm.pf_w1_expert_bytes = b.stride(0) * b.element_size()
        gemm.pf_s1_expert_bytes = b_sf.stride(0) * b_sf.element_size()
        _CACHE[key] = cute.compile(
            gemm.wrapper,
            *ptrs,
            orig_m,
            m,
            n,
            k,
            l,
            tile_size=TILE,
            scaling_vector_size=SF_VEC,
            max_active_clusters=mac,
            stream=stream,
            c_stride_m=c_stride_m,
            c_sf_n_tile_offset=c_sf_off,
            handoff_addr=handoff_addr,
            **pf,
        )
    _CACHE[key](
        *ptrs,
        orig_m,
        m,
        n,
        k,
        l,
        stream=stream,
        c_stride_m=c_stride_m,
        c_sf_n_tile_offset=c_sf_off,
        handoff_addr=handoff_addr,
        **pf,
    )
    return c, c_sf


def _fc2(
    a,
    b,
    a_sf,
    b_sf,
    alpha,
    c,
    tile_e,
    tile_lim,
    p2e,
    live,
    token_final_scales,
    handoff,
    fc1_n_tiles,
):
    m, k = a.size(0), a.size(1) * 2
    l, n = b.size(0), b.size(1)  # noqa: E741
    num_tokens = c.size(0)
    ptrs = (
        make_ptr(cutlass.Float4E2M1FN, a.data_ptr(), cute.AddressSpace.gmem, assumed_align=32),
        make_ptr(cutlass.Float4E2M1FN, b.data_ptr(), cute.AddressSpace.gmem, assumed_align=32),
        make_ptr(cutlass.Float8E4M3FN, a_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, b_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, c.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, alpha.data_ptr(), cute.AddressSpace.gmem),
        make_ptr(cutlass.Int32, tile_e.data_ptr(), cute.AddressSpace.gmem),
        make_ptr(cutlass.Int32, tile_lim.data_ptr(), cute.AddressSpace.gmem),
        make_ptr(cutlass.Int32, p2e.data_ptr(), cute.AddressSpace.gmem),
        make_ptr(cutlass.Int32, live.data_ptr(), cute.AddressSpace.gmem),
        make_ptr(cutlass.Float32, token_final_scales.data_ptr(), cute.AddressSpace.gmem),
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    mma_tiler, mma_inst, cluster, raster_m = _fc2_tactic(m // TILE)
    c_stride_row = cutlass.Int64(0)
    mac = _max_active_clusters(cluster[0] * cluster[1])
    handoff_addr = cutlass.Int64(handoff.data_ptr())
    handoff_ready = cutlass.Int32(fc1_n_tiles)
    handoff_fc2_n_tiles = cutlass.Int32((n + mma_tiler[1] - 1) // mma_tiler[1])
    key = (
        "fc2",
        SF_VEC,
        TILE,
        TOP_K,
        mma_tiler,
        mma_inst,
        cluster,
        raster_m,
        False,
        mac,
        True,
        True,
        True,
        True,
        0,
        True,
        KF_ZERO_PAD,
        KF_HALF_C,
        FC2_PREFILL,
        FC2_A_ROWS_BLK,
        W_CACHE_POLICY,
        FC2_B_PAIR,
        FC2_DYN_SCHED,
    )
    if key not in _CACHE:
        gemm = FC2Kernel(
            sf_vec_size=SF_VEC,
            mma_inst_shape=mma_inst,
            mma_tiler=mma_tiler,
            cluster_shape_mn=cluster,
            raster_along_m=raster_m,
            topK=TOP_K,
            store_permuted=True,
            trtllm_gen_n_shuffle=True,
            mma_k64=True,
            use_pdl=True,
            pdl_prefetch_k_tiles=0,
            mtile_handoff=True,
        )
        gemm.kf_zero_pad_rows = KF_ZERO_PAD
        gemm.kf_half_c = KF_HALF_C and mma_tiler[1] == 256
        gemm.handoff_prefill = FC2_PREFILL
        gemm.kf_a_rows_blk = FC2_A_ROWS_BLK
        gemm.kf_b_pair = FC2_B_PAIR
        gemm.kf_dyn_sched = FC2_DYN_SCHED
        gemm.kf_b_cache_policy = W_CACHE_POLICY
        _CACHE[key] = cute.compile(
            gemm.wrapper,
            *ptrs,
            m,
            n,
            k,
            l,
            num_tokens,
            TOP_K,
            tile_size=TILE,
            scaling_vector_size=SF_VEC,
            max_active_clusters=mac,
            stream=stream,
            c_stride_row=c_stride_row,
            handoff_addr=handoff_addr,
            handoff_ready=handoff_ready,
            handoff_fc2_n_tiles=handoff_fc2_n_tiles,
        )
    _CACHE[key](
        *ptrs,
        m,
        n,
        k,
        l,
        num_tokens,
        TOP_K,
        stream=stream,
        c_stride_row=c_stride_row,
        handoff_addr=handoff_addr,
        handoff_ready=handoff_ready,
        handoff_fc2_n_tiles=handoff_fc2_n_tiles,
    )
    return c


def fc1_ctas_for(step_rows):
    """FC1's persistent CTA cap of a step of ``step_rows`` rows per group: the KF rule (160 for <= 13 live M tiles, else 184)
    mapped on rows: <= 128 rows (b <= 16) -> 160, else 184 (None: 184)."""
    return FC1_CTAS_SMALL if (step_rows is not None and int(step_rows) <= 128) else FC1_CTAS_LARGE


def fc1_n_tiles(n_fc1):
    return (int(n_fc1) + FC1_TACTIC[0][1] - 1) // FC1_TACTIC[0][1]
