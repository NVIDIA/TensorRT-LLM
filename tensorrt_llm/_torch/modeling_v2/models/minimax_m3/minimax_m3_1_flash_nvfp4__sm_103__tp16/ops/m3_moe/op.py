# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1 TP8 implementation."""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Dict, Optional, Tuple

import torch

HIDDEN = 6144
INTER = 384
NUM_EXPERTS = 128
SHARED_INTER = 384
# The other routed intermediate a state may be built for (``inter``): 768, a TP4 rank's slice of the same experts. The
# shared expert's slice per rank scales with it (SHARED_INTER * inter // INTER); the kernel takes both (i_tp, sh_i).
WIDE_INTER = 768
SHARED_CTAS = 24
TOP_K = 4
U1 = 2 * INTER // 32
MIN_CTAS = 64
_UNIT_BYTES = 32 * (HIDDEN // 2 + HIDDEN // 16)
_ROW2_BYTES = INTER // 2 + INTER // 16
_S1 = 6
_ITEM_BYTES = _UNIT_BYTES // _S1
_modules: Dict[tuple, object] = {}
_compiled: Dict[tuple, object] = {}
SFA_CP_BY_M: Tuple[int, ...] = (1, 1, 1, 1, 1, 1, 1, 1)
B2IMG_BY_M: Tuple[int, ...] = (0, 0, 0, 0, 0, 0, 1, 1)
AR_PRE_BY_M: Tuple[int, ...] = (1, 0, 1, 1, 1, 1, 1, 1)
STAGES_BY_M: Tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 6)
HB_REPL_BY_M: Tuple[int, ...] = (32, 32, 8, 8, 1, 1, 1, 1)
M8_CFG_BY_M: Dict[int, Dict[str, int]] = {8: {"b2img": 0}}
B1WIDE_TOKENS = frozenset({8})
LG_REPL = 32
LG_REPL_MAX_TOKENS = 4
LG_REPL_BY_M: Dict[int, int] = {8: 16}
# MOE_XCHG_FAST: the FC1 -> FC2 exchange records are written to XCHG_FAST_REPL_BY_M[tokens] copies (kernel config
# "hb_repl") and each CTA polls copy bx % copies, so the routed CTAs' polls spread over more L2 lines and the last
# producer's records reach every consumer sooner. The bytes staged are the same: outputs unchanged. Tuned for 8 tokens
# only.
MOE_XCHG_FAST = False
XCHG_FAST_REPL_BY_M: Dict[int, int] = {8: 2}
_XCHG_FAST_LOGGED = []
FINE_PLAN = True
PLAN_FC2_W = 2.0
M3_MOE_LAG = 2
_ENGINE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "m3_moe_kernel.py")
# MOE_READER_FAST: a split FC1 unit's second CTA loads its partner's partial before waiting for its own accumulator
# (kernel config "reader_fast"), taking the L2 round trips off its epilogue. Same values, same summation order: outputs
# unchanged.
MOE_READER_FAST = True
_READER_FAST_LOGGED = []
# MOE_WIDE_PHASE (8 tokens): FC1 runs in phases of 8 experts instead of 4 (kernel config "wide_phase", plan
# make_wide_phase_plan): each CTA streams one byte-balanced item range per phase and the phase-locked FC1 -> FC2
# hand-offs come half as often; FC2, its cross-CTA exchange and the combine stay per 4 experts. Every FC1 unit keeps the
# 4-expert plan's split stage and summation order (a whole unit that plan splits is accumulated in the same two parts in
# one CTA): outputs unchanged. MOE_WIDE_PHASE_RESPLIT (on top of MOE_WIDE_PHASE): units split where the 8-expert ranges
# fall instead, about half the FC1 accumulations (epilogue rounds) per CTA; a split unit's two fp32 partial sums can
# then differ from the 4-expert plan's, so outputs may change in the last bit.
MOE_WIDE_PHASE = True
MOE_WIDE_PHASE_RESPLIT = True
WIDE_PHASE_TOKENS = frozenset({8})
_WIDE_PHASE_LOGGED = []
# MOE_EPI_STRAIGHT (8 tokens, no B2 image): each FC1 epilogue warp finishes its two rows in one straight-line block
# (kernel config "epi_straight": piece-uniform flags taken once, both rows' sums, SwiGLU + quant, packs and record
# stores issued together, a split reader's poll after both rows' sums). Per row the same operations in the same order:
# outputs unchanged.
MOE_EPI_STRAIGHT = True
EPI_STRAIGHT_TOKENS = frozenset({8})
_EPI_STRAIGHT_LOGGED = []
# MOE_L2_WARM: each call prefetches into L2, during its router head, the top MOE_L2_WARM_EXPERTS experts of the same
# layer's previous routed set (kernel config "l2warm"), the regions in the MOE_L2_WARM_PARTS mask (bit 0 FC1 weights, 1
# FC1 scales, 2 FC2 weights, 3 FC2 scales). Default 4 experts, all regions: 16 MB. Warms beyond about 20 MB spill past
# the router head and slow the routed stream. A cache hint only: outputs are unchanged.
MOE_L2_WARM = False
MOE_L2_WARM_EXPERTS = 4
MOE_L2_WARM_PARTS = 15
_L2_WARM_LOGGED = []
# AR1_EMIT_B1: at the b1wide token counts the state also builds the ``b1img`` kernel, which copies its NVFP4 activation
# (B1 and scales) from an image the attention boundary all-reduce wrote (``run(..., b1=state.b1_image)``) instead of
# quantizing the hidden rows on every routed CTA. A call without ``b1`` runs the unchanged kernel. Bit-identical.
MOE_B1_IMAGE = True

# MOE_AR2_FUSE (8 tokens, shared expert): the engine launches at cluster 2 (kernel config "cluster2") and, for a call
# given a boundary descriptor (``ar_push_desc(..., boundary=BOUNDARY_NORM[ |
# BOUNDARY_QUANT])``,:meth:`M3MoeState.run_ar2`), its first 16 shared-expert CTAs run the MoE boundary all-reduce of its
# own push once the shared expert is done ("ar2_fuse"): the all-reduce, residual add, next RMSNorm and MXFP8 copy that
# m3_mc_allreduce_norm(prepushed 2, quant) computes, bit for bit, in the same launch. Same exchange words, call parities
# and rotation rule as the ordered all-reduce, so ranks may differ in whether they take it. Declined (logged) when 76
# clusters of 2 cannot all be resident.
MOE_AR2_FUSE = False
AR2_FUSE_TOKENS = frozenset({8})
# MOE_CLUSTER2 (8 tokens, shared expert): the engine alone launches as clusters of 2 CTAs (kernel config "cluster2"); no
# CTA's work changes, so outputs are unchanged. Declined (logged) when 76 clusters of 2 cannot all be resident.
# MOE_AR2_FUSE implies it.
MOE_CLUSTER2 = True
_CLUSTER2_LOGGED = []
# arp word 6 bits: 1 the engine also runs the boundary all-reduce of its push (an ar2_fuse state); 2 and its MXFP8 copy.
BOUNDARY_NORM = 1
BOUNDARY_QUANT = 2
# Element count of the fused-boundary tensor arguments: the kernel reads only their base addresses, so every call
# passes views of this size (one compiled signature).
_AR2_ARG_ELEMS = 16
_AR2_FUSE_LOGGED = []
_CLUSTER2_FITS: Dict[str, Tuple[bool, str]] = {}


def cluster2_fits(device: torch.device, ctas: int, threads: int) -> Tuple[bool, str]:
    """Whether ``ctas`` CTAs of ``threads`` threads, one per SM (the engine's shared memory), launched as clusters of 2
    can all be resident on ``device`` at once (the engine's CTAs wait on each other): cuOccupancyMaxActiveClusters of a
    stand-in kernel with the per-block shared-memory maximum. (fits, detail); an error answers False."""
    key = f"{device}:{ctas}:{threads}"
    hit = _CLUSTER2_FITS.get(key)
    if hit is not None:
        return hit
    try:
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        major, minor = torch.cuda.get_device_capability(device)
        with torch.cuda.device(device):
            torch.cuda.synchronize()
            err, prog = nvrtc.nvrtcCreateProgram(
                b'extern "C" __global__ void m3_moe_cluster_probe() {}',
                b"m3_moe_cluster_probe.cu",
                0,
                [],
                [],
            )
            assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
            opts = [f"--gpu-architecture=sm_{major}{minor}".encode()]
            (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
            assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
            err, size = nvrtc.nvrtcGetCUBINSize(prog)
            assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
            cubin = b" " * size
            (err,) = nvrtc.nvrtcGetCUBIN(prog, cubin)
            assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
            nvrtc.nvrtcDestroyProgram(prog)
            err, mod = cu.cuModuleLoadData(cubin)
            assert err == cu.CUresult.CUDA_SUCCESS, err
            try:
                err, fn = cu.cuModuleGetFunction(mod, b"m3_moe_cluster_probe")
                assert err == cu.CUresult.CUDA_SUCCESS, err
                smem = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
                (err,) = cu.cuFuncSetAttribute(
                    fn,
                    cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem,
                )
                assert err == cu.CUresult.CUDA_SUCCESS, err
                cfg = cu.CUlaunchConfig()
                cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = ctas, 1, 1
                cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = threads, 1, 1
                cfg.sharedMemBytes = smem
                attr = cu.CUlaunchAttribute()
                attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
                attr.value.clusterDim.x, attr.value.clusterDim.y, attr.value.clusterDim.z = 2, 1, 1
                cfg.attrs = [attr]
                cfg.numAttrs = 1
                err, n = cu.cuOccupancyMaxActiveClusters(fn, cfg)
                assert err == cu.CUresult.CUDA_SUCCESS, err
            finally:
                cu.cuModuleUnload(mod)
        res = (
            2 * int(n) >= ctas,
            f"{int(n)} clusters of 2 resident at {smem} B shared memory, {ctas} CTAs",
        )
    except Exception as exc:  # noqa: BLE001 - any failure: do not launch clusters the device may not hold
        res = (False, f"cluster occupancy query failed: {exc!r}")
    _CLUSTER2_FITS[key] = res
    return res


def b1_image_mode(config: dict) -> int:
    """The kernel's ``b1img`` mode for a state's config: 2 (x still staged for the router GEMV) when the MoE L2
    warm runs, whose prefetches would otherwise race the GEMV's reads of x; else 1 (x not staged)."""
    return 2 if config.get("l2warm") else 1


_B1_IMAGE_LOGGED = []
# MOE_POLL_TUNE: for the b1img states (AR1_EMIT_B1 at the b1wide token counts), whose router head no longer hides the
# router-logit exchange behind a B1 build, the logits are published to MOE_POLL_TUNE_LG_REPL replicas of ``lgbuf``
# (kernel config "lg_repl"; default 8, against 16 at 8 rows) and the routing warps back off MOE_POLL_TUNE_NS ns between
# empty reads ("poll_ns"; the kernel's own 150 otherwise). Timing only: the same logits reach the same top-k.
MOE_POLL_TUNE = True
MOE_POLL_TUNE_LG_REPL = 8
MOE_POLL_TUNE_NS = "300"
_POLL_TUNE_LOGGED = []
# MOE_EARLY_TRIM: the early FC1 issue before the plan walks only the stages it issues (kernel config "e0_trim") instead
# of every stage of the CTA's phase-0 range, so the plan and the producer start sooner. The same copies in the same
# order: outputs unchanged.
MOE_EARLY_TRIM = True
_EARLY_TRIM_LOGGED = []
# MOE_LAST_FC1_EARLY (with MOE_WIDE_PHASE): a call with a third FC1 phase (more than 16 distinct experts) runs that last
# FC1 phase right after the previous one, ahead of the FC2 groups scheduled between them (kernel config
# "last_fc1_early"), so the last groups' FC1 -> FC2 exchange overlaps more FC2 work instead of draining after it. The
# same operations per unit, block and output in the same order: outputs unchanged.
MOE_LAST_FC1_EARLY = True
_LAST_FC1_EARLY_LOGGED = []
_EXPERT_SPLIT_LOGGED = []
# MOE_ROUTER_PAIR (the b1img 1 build at 8 tokens with one routed CTA per expert): the routed CTA pair (2 m, 2 m + 1)
# computes the router logits of experts 2 m and 2 m + 1 for rows 0..3 and 4..7 (kernel config "gemv_pair") instead of
# one expert for all 8 rows, halving the x bytes each CTA reads after its grid wait. Every logit keeps its FMA chains,
# butterfly and CTA sum order: the same logit bits, so outputs are unchanged.
MOE_ROUTER_PAIR = True
ROUTER_PAIR_TOKENS = frozenset({8})
_ROUTER_PAIR_LOGGED = []
# MOE_TOPK_SORTED (8 tokens): the router top-k first sorts each lane's four candidates (kernel config "topk_fast"), so
# every round reduces the lanes' heads only and the winner pops its head instead of re-scanning a taken mask. The same
# order (key, then the smaller expert): the same experts and routing weights, so outputs are unchanged.
MOE_TOPK_SORTED = True
TOPK_SORTED_TOKENS = frozenset({8})
_TOPK_SORTED_LOGGED = []
# MOE_LOGIT_POLL_LATE (with MOE_ROUTER_PAIR's build): the routing warps that run no router GEMV start polling the logit
# exchange only after their own CTA has published its logits (kernel config "lg_late"), so the exchange lines take no
# reads while the router GEMVs run. The same words accepted: outputs unchanged.
MOE_LOGIT_POLL_LATE = True
_LOGIT_POLL_LATE_LOGGED = []


def _kernel_module(config: dict, path: str):
    key = (os.path.basename(path),) + tuple(sorted(config.items()))
    mod = _modules.get(key)
    if mod is None:
        name = (
            f"{__name__}_"
            + os.path.splitext(os.path.basename(path))[0]
            + "_"
            + "_".join((f"{k}{v}" for k, v in key[1:]))
        )
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        mod.M3_CONFIG = dict(config)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        _modules[key] = mod
    return mod


def _view(t: torch.Tensor, align: int):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(t.detach(), assumed_align=align)


def is_supported(device: Optional[torch.device] = None) -> tuple:
    if not torch.cuda.is_available():
        return (False, "no CUDA")
    major, _ = torch.cuda.get_device_capability(device)
    if major != 10:
        return (False, "needs the sm_100 family (tcgen05 block-scaled NVFP4 MMA)")
    try:
        import cutlass  # noqa: F401 - dependency availability check
    except ImportError:
        return (False, "CuTe DSL (nvidia-cutlass-dsl) is not installed")
    return (True, "")


def ar_push_desc(
    mc_ptr: int, flags_ptr: int, rank: int, world: int, max_tokens: int, device, boundary: int = 0
) -> torch.Tensor:
    """The ``arp`` descriptor that makes a call also push its bf16 output into a multicast all-reduce exchange (set A
    of m3_mc_allreduce's workspace at ``mc_ptr``, slot half = the all-reduce CTA's call parity in ``flags_ptr``).
    With it the kernel releases its PDL dependents only after every push; the default (enable 0) keeps the old
    behaviour. ``boundary`` (BOUNDARY_* bits; an ar2_fuse state, :meth:`M3MoeState.run_ar2`): the engine also runs
    that all-reduce itself."""
    return torch.tensor(
        [1, mc_ptr, flags_ptr, rank, world, max_tokens, boundary, 0],
        dtype=torch.int64,
        device=device,
    )


def _shared_views(shared_weights, who, sh_i: int = SHARED_INTER):
    """(gate_up, its scales, down, its scales) of the shared expert (intermediate ``sh_i`` per rank) as flat uint8
    views, checked."""
    if shared_weights is None:
        raise ValueError(f"{who} (shared): shared_weights are required")
    gu_w, gu_sf, dn_w, dn_sf = shared_weights
    want = {"gate_up": (gu_w, (2 * sh_i, HIDDEN)), "down": (dn_w, (HIDDEN, sh_i))}
    for name, (t, shape) in want.items():
        if t.dtype != torch.float8_e4m3fn or tuple(t.shape) != shape or (not t.is_contiguous()):
            raise ValueError(f"{who} (shared): {name} weight must be contiguous e4m3 {shape}")
    if gu_sf.numel() != 2 * sh_i * HIDDEN // 32 or dn_sf.numel() != HIDDEN * sh_i // 32:
        raise ValueError(
            f"{who} (shared): the UE8M0 scales must be the swizzled [N, K / 32] buffers"
        )
    return (
        gu_w.view(torch.uint8).view(-1),
        gu_sf.view(torch.uint8).reshape(-1),
        dn_w.view(torch.uint8).view(-1),
        dn_sf.view(torch.uint8).reshape(-1),
    )


def _pretile_shared(
    gu8, gusf8, dn8, dnsf8, n_cta: int = 24, sh_i: int = SHARED_INTER
) -> torch.Tensor:
    """The shared expert's weights as m3_moe's shared CTAs stream them (SH_PRETILE): per CTA s, per stage g, the 16 KB
    shared-memory image (128-byte swizzle: 16-byte chunk j of row r at j ^ (r % 8)) of the stage's 128-row MMA tile and
    its 512-byte instruction scale atom (row R's 4 codes at word 4 (R % 32) + R / 32). CTA s owns P = SHARED_INTER / 24
    = 16 positions in SPLIT = 128 / (2 P) = 4 K slices of GT = 48 / SPLIT = 12 k-tiles. Stages 0..GT-1: MMA row
    R = P O + i (O = 2 q + u: slice q, u 0 gate / 1 up) = weight row u SHARED_INTER + P s + i at k-tile GT q + g; then
    down tile j (rows 256 s + 128 j ..) at k-tile kt, j-major (SHARED_INTER / 128 k-tiles each). Built once per
    layer. ``sh_i``: the shared intermediate per rank (SHARED_INTER: P 16, SPLIT 4; 768: P 32, SPLIT 2)."""
    dev = gu8.device
    H_, I_ = (HIDDEN, sh_i)
    P = I_ // n_cta
    split = 128 // (2 * P)
    gt = H_ // 128 // split
    dkt = I_ // 128
    gu = gu8.view(2 * I_, H_)
    dn = dn8.view(H_, I_)
    gkb, dkb = (H_ // 32, I_ // 32)

    def sf_bytes(sf, n, b, kbn):
        return sf[
            ((n >> 7) * (kbn // 4) + (b >> 2)) * 512 + (n & 31) * 16 + (n >> 5 & 3) * 4 + (b & 3)
        ]

    r = torch.arange(128, device=dev)
    q = r >> 5
    ri = r & 31
    octant = r // P
    chunk = torch.arange(8, device=dev)
    swz = chunk[None, :] ^ r[:, None] & 7
    out = torch.empty(n_cta, gt + 2 * dkt, 16384 + 512, dtype=torch.uint8, device=dev)
    for s in range(n_cta):
        nrow = (octant & 1) * I_ + P * s + r % P
        sl = octant >> 1
        for g in range(gt):
            kt = sl * gt + g
            tile = gu[nrow[:, None], kt[:, None] * 128 + torch.arange(128, device=dev)[None, :]]
            img = tile.view(128, 8, 16)[r[:, None], swz]
            out[s, g, :16384] = img.reshape(-1)
            kb = torch.arange(4, device=dev)
            codes = sf_bytes(gusf8, nrow[:, None], kt[:, None] * 4 + kb[None, :], gkb)
            atom = torch.empty(512, dtype=torch.uint8, device=dev)
            atom[(ri[:, None] * 16 + q[:, None] * 4 + kb[None, :]).reshape(-1)] = codes.reshape(-1)
            out[s, g, 16384:] = atom
        for gd in range(2 * dkt):
            jt, kt = (gd // dkt, gd % dkt)
            row0 = 256 * s + 128 * jt
            tile = dn[row0 : row0 + 128, kt * 128 : (kt + 1) * 128]
            img = tile.reshape(128, 8, 16)[r[:, None], swz]
            out[s, gt + gd, :16384] = img.reshape(-1)
            out[s, gt + gd, 16384:] = dnsf8[
                ((row0 >> 7) * (dkb // 4) + kt) * 512 : ((row0 >> 7) * (dkb // 4) + kt) * 512 + 512
            ]
    return out.view(-1)


_PRETILED: Dict[tuple, tuple] = {}


def _pretiled(gu8, gusf8, dn8, dnsf8, sh_i: int = SHARED_INTER) -> torch.Tensor:
    key = (gu8.device, gu8.data_ptr(), gusf8.data_ptr(), dn8.data_ptr(), dnsf8.data_ptr(), sh_i)
    hit = _PRETILED.get(key)
    if hit is None:
        hit = _PRETILED[key] = (
            (gu8, gusf8, dn8, dnsf8),
            _pretile_shared(gu8, gusf8, dn8, dnsf8, sh_i=sh_i),
        )
    return hit[1]


def _fine_ranges(weights, total: int):
    """Contiguous FC1 item ranges [s_c, e_c) over the CTAs, sized as close to ``weights`` (ideal real-valued item
    counts summing to ``total``) as the split-unit protocol allows: every unit (S1 items) has at most one CTA boundary
    strictly inside it (its head and tail parts, summed by the tail's holder), so a range that starts inside a unit
    runs at least to that unit's end. Returns the item counts."""
    n = len(weights)
    items = [0] * n
    s = 0
    acc = 0.0
    for c in range(n):
        acc += weights[c]
        e = total if c == n - 1 else min(total, max(s, int(acc + 0.5)))
        if s % _S1 and e < total:
            e = max(e, min(total, (s // _S1 + 1) * _S1))
        items[c] = e - s
        s = e
    assert s == total
    return items


def make_phase_plan(
    num_ctas: int,
    m_max: int,
    lag: int = 2,
    tail_w: float = 1.0,
    early0: bool = False,
    fine: bool = True,
    fc2_w: float = 1.0,
    group: int = 4,
    inter: int = INTER,
):
    """The work split of ``m3_moe`` for each distinct-expert count G (4 .. 4 m_max): FC2 32-row output blocks in
    contiguous per-CTA ranges (the same for every group), and per group p (slots 4 p ..) a range of its unit-major FC1
    stages per CTA, balancing the bytes each CTA streams in phase p (FC1 of group p plus FC2 of group p - lag, and the
    trailing FC2s with the last group). Ranges are empty or >= 6 stages (a unit is split over at most two CTAs); a
    group too small for every CTA gets whole units on the CTAs with the least FC2 work, or (``fine``) byte-balanced
    ranges of any length with at most one CTA boundary inside a unit (:func:`_fine_ranges`). Returns int32
    [4 m_max + 1, num_ctas, m_max + 1] (per group i0 | i1 << 16, then b0 | nb << 16) and the largest block count.
    ``group``: experts per FC1 phase (8: the ``wide_phase`` phases, FC2 of a phase's 8 experts ``lag`` phases behind).
    ``inter``: the routed intermediate per rank the state is built for."""
    u1 = 2 * inter // 32
    row2_bytes = inter // 2 + inter // 16
    gcap = TOP_K * m_max
    nb2 = HIDDEN // 32
    plan = torch.zeros(gcap + 1, num_ctas, m_max + 1, dtype=torch.int32)
    nbs = [nb2 // num_ctas + (1 if c < nb2 % num_ctas else 0) for c in range(num_ctas)]
    b0s = [sum(nbs[:c]) for c in range(num_ctas)]
    blk_bytes = int(round(32 * row2_bytes * fc2_w))
    for g in range(TOP_K, gcap + 1):
        ng = (g + group - 1) // group
        for c in range(num_ctas):
            plan[g, c, m_max] = b0s[c] | nbs[c] << 16
        for p in range(ng):
            n_p = min(group, g - group * p)
            total = n_p * u1 * _S1
            fc2 = [0] * num_ctas
            for c in range(num_ctas):
                if p >= lag:
                    fc2[c] += nbs[c] * min(group, g - group * (p - lag)) * blk_bytes
                if p == ng - 1 and (not (early0 and p == 0 and (m_max >= 2))):
                    for q in range(max(0, ng - lag), ng):
                        fc2[c] += int(tail_w * nbs[c] * min(group, g - group * q) * blk_bytes)
            items = [0] * num_ctas
            if total >= _S1 * num_ctas:

                def counts_for(limit):
                    return [max(_S1, (limit - f) // _ITEM_BYTES) for f in fc2]

                lo, hi = (0, max(fc2) + total * _ITEM_BYTES)
                while lo < hi:
                    mid = (lo + hi) // 2
                    if sum(counts_for(mid)) >= total:
                        hi = mid
                    else:
                        lo = mid + 1
                items = counts_for(lo)
                extra = sum(items) - total
                while extra > 0:
                    c = min(
                        (c for c in range(num_ctas) if items[c] > _S1),
                        key=lambda c: (-(fc2[c] + items[c] * _ITEM_BYTES), c),
                    )
                    items[c] -= 1
                    extra -= 1
            elif fine:
                lo_f, hi_f = (0.0, float(max(fc2) + total * _ITEM_BYTES))
                for _ in range(100):
                    mid = 0.5 * (lo_f + hi_f)
                    if sum((max(0.0, (mid - f) / _ITEM_BYTES) for f in fc2)) >= total:
                        hi_f = mid
                    else:
                        lo_f = mid
                wts = [max(0.0, (hi_f - f) / _ITEM_BYTES) for f in fc2]
                sw = sum(wts)
                items = _fine_ranges([w * total / sw for w in wts], total)
            else:
                chosen = sorted(sorted(range(num_ctas), key=lambda c: (fc2[c], c))[: total // _S1])
                for c in chosen:
                    items[c] = _S1
            i0 = 0
            for c in range(num_ctas):
                if items[c]:
                    plan[g, c, p] = i0 | i0 + items[c] << 16
                i0 += items[c]
            assert i0 == total
    return (plan, max(nbs))


def _snap_ranges(counts, total: int, cuts: Dict[int, int]):
    """Item counts whose CTA boundaries are ``counts``' cumulative boundaries moved to the nearest allowed cut (ties
    to the lower one): a unit boundary, or unit u's split stage ``cuts[u]``. Empty ranges are allowed."""
    import bisect

    allowed = sorted(
        set(range(0, total + 1, _S1)) | {u * _S1 + j for u, j in cuts.items() if u * _S1 < total}
    )
    out, prev, acc = [], 0, 0
    for c in range(len(counts) - 1):
        acc += counts[c]
        k = bisect.bisect_left(allowed, acc)
        lo, hi = allowed[max(0, k - 1)], allowed[min(k, len(allowed) - 1)]
        b = max(prev, hi if hi - acc < acc - lo else lo)
        out.append(b - prev)
        prev = b
    out.append(total - prev)
    return out


def make_wide_phase_plan(
    num_ctas: int,
    m_max: int,
    lag: int = 2,
    tail_w: float = 1.0,
    early0: bool = False,
    fine: bool = True,
    fc2_w: float = 1.0,
    keep_splits: bool = True,
    inter: int = INTER,
):
    """The ``wide_phase`` work split: per G, FC1 in phases of 8 experts (row entries p < ceil(G / 8), i0 | i1 << 16
    over the phase's unit-major items), byte-balanced as :func:`make_phase_plan` with ``group`` 8 and FC2 one phase
    behind; a unit is split over at most two CTAs, where the ranges fall. Phase 0 gives experts 0..3 to the first half
    of the CTAs and the rest to the second half at every G, so the early FC1 issue (made before G is known, from row
    4 m_max) streams the same items at every G. Same FC2 blocks as the 4-expert plan. ``keep_splits``: every CTA
    boundary moved to a unit boundary or to the split stage the 4-expert plan (same arguments) gives that unit, and
    entry m_max // 2 + p holds the split stages of phase p's units (4 bits per unit from the CTA's first unit, 0: not
    split; the top byte the range's accumulation count), so each unit is accumulated in exactly the 4-expert plan's
    parts (kernel wide_phase 1, bitwise)."""
    assert m_max % 2 == 0, m_max
    base, nb_cap = make_phase_plan(num_ctas, m_max, lag, tail_w, early0, fine, fc2_w, inter=inter)
    wide, nb_w = make_phase_plan(
        num_ctas, m_max, 1, tail_w, early0, fine, fc2_w, group=8, inter=inter
    )
    assert nb_w == nb_cap and torch.equal(wide[:, :, m_max], base[:, :, m_max])
    u1 = 2 * inter // 32
    per_e = u1 * _S1
    half = num_ctas // 2
    plan = torch.zeros_like(base)
    snap = _snap_ranges if keep_splits else (lambda counts, total, cuts: list(counts))
    for g in range(TOP_K, TOP_K * m_max + 1):
        plan[g, :, m_max] = base[g, :, m_max]
        cuts = {}  # unit (expert slot * U1 + unit of the slot) -> its split stage in the 4-expert plan
        for q in range((g + 3) // 4):
            for c in range(num_ctas):
                w = int(base[g, c, q])
                i0, i1 = w & 65535, w >> 16
                if i1 > i0 and i0 % _S1 and keep_splits:
                    cuts[q * 4 * u1 + i0 // _S1] = i0 % _S1
        for p in range((g + 7) // 8):
            total = min(8, g - 8 * p) * per_e
            pc = {u - p * 8 * u1: j for u, j in cuts.items() if 0 <= u - p * 8 * u1 < total // _S1}
            if p == 0:
                n1 = total - 4 * per_e
                items = snap(_fine_ranges([4.0 * per_e / half] * half, 4 * per_e), 4 * per_e, pc)
                if n1:
                    pc1 = {u - 4 * u1: j for u, j in pc.items() if u >= 4 * u1}
                    w1 = [n1 / (num_ctas - half)] * (num_ctas - half)
                    items += snap(_fine_ranges(w1, n1), n1, pc1)
                else:
                    items += [0] * (num_ctas - half)
            else:
                counts = [
                    (int(wide[g, c, p]) >> 16) - (int(wide[g, c, p]) & 65535)
                    for c in range(num_ctas)
                ]
                items = snap(counts, total, pc)
            i0 = 0
            for c in range(num_ctas):
                if items[c]:
                    i1 = i0 + items[c]
                    uf, ul = i0 // _S1, (i1 - 1) // _S1
                    assert ul - uf < 6, (g, p, c, i0, i1)
                    plan[g, c, p] = i0 | i1 << 16
                    if keep_splits:
                        whole = [
                            u for u in range(uf, ul + 1) if u * _S1 >= i0 and u * _S1 + _S1 <= i1
                        ]
                        n_acc = ul - uf + 1 + sum(1 for u in whole if pc.get(u, 0))
                        plan[g, c, m_max // 2 + p] = n_acc << 24 | sum(
                            pc.get(u, 0) << 4 * (u - uf) for u in range(uf, ul + 1)
                        )
                i0 += items[c]
            assert i0 == total
    return (plan, nb_cap)


class M3MoeState:
    """Workspace + compiled kernel of ``m3_moe`` (1..8 tokens per call) on one device, shared by the layers that run
    on it in one stream order. The call takes the bf16 hidden states and computes the router logits (bit-exact with
    m3_router_gemv_fp4) and the NVFP4 activation itself. ``shared``: the shared expert runs on SHARED_CTAS dedicated
    CTAs beside the ``num_ctas`` routed ones and the call returns bf16(shared + routed). Build before CUDA-graph
    capture; the first call compiles."""

    fused_router = True

    def __init__(
        self,
        device: torch.device,
        num_tokens: int,
        num_ctas: Optional[int] = None,
        shared: bool = False,
        inter: int = INTER,
        b1_image: Optional[bool] = None,
        ar2_fuse: Optional[bool] = None,
        ar2_eps: Optional[float] = None,
        expert_split: int = 0,
    ):
        """``inter``: the routed intermediate per rank, INTER (384, TP8) or WIDE_INTER (768, a TP4 rank's slice; the
        shared expert's slice scales with it). The switches below were tuned at INTER. ``b1_image``
        (default: the AR1_EMIT_B1 switch): also build the kernel that takes its NVFP4 activation from
        ``self.b1_image`` (b1wide token counts only; None there otherwise). ``ar2_fuse`` (default: the MOE_AR2_FUSE
        switch) with ``ar2_eps`` (the next RMSNorm's epsilon): build the engine that can run its MoE boundary
        all-reduce itself (:meth:`run_ar2`; 8 tokens with the shared expert only). ``expert_split`` (8 tokens; 0 off):
        this rank's replica group, 1 or 2, of an expert-split layout: the call computes only the group's share of the
        distinct routed experts (kernel config ``esr``) and returns the group's partial sum, which the boundary
        all-reduce over both groups completes; give the shared expert to one group only (``shared``), group 1 (the
        group that keeps the early FC1 issue) is the one to give it to."""
        if inter not in (INTER, WIDE_INTER):
            raise ValueError(
                f"m3_moe (TP8): routed intermediate {inter} per rank is not supported (only {INTER}, {WIDE_INTER})"
            )
        self.inter = inter
        self.shared_inter = SHARED_INTER * inter // INTER
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "M3MoeState allocates and compiles: build it before CUDA-graph capture"
            )
        sms_all = torch.cuda.get_device_properties(device).multi_processor_count
        if shared and (num_ctas or sms_all) + SHARED_CTAS > sms_all:
            raise ValueError(
                (
                    "m3_moe (shared): num_ctas + "
                    f"{SHARED_CTAS}"
                    " shared-expert CTAs must fit the "
                    f"{sms_all}"
                    " SMs (all resident at once)"
                )
            )
        if not 1 <= num_tokens <= 8:
            raise ValueError(f"m3_moe takes 1..8 tokens per call, not {num_tokens}")
        if expert_split not in (0, 1, 2) or (expert_split and num_tokens != 8):
            raise ValueError(
                f"m3_moe expert split: group 1 or 2 at 8 tokens, not {expert_split} at {num_tokens}"
            )
        self.device = torch.device(device)
        ok, why = is_supported(self.device)
        if not ok:
            raise RuntimeError(f"m3_moe: {why}")
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.num_ctas = num_ctas or sms
        if not MIN_CTAS <= self.num_ctas <= sms:
            raise ValueError(
                f"m3_moe runs {MIN_CTAS} .. {sms} CTAs (all resident at once), not {self.num_ctas}"
            )
        self.m = num_tokens
        plan, nb_cap = make_phase_plan(
            self.num_ctas,
            num_tokens,
            M3_MOE_LAG,
            0.0 if num_tokens == 1 else 1.0,
            True,
            fc2_w=PLAN_FC2_W,
            inter=inter,
        )
        if PLAN_FC2_W != 1.0:
            from tensorrt_llm.logger import logger as _planw_log

            _planw_log.info(
                (
                    "MiniMax-M3.1 MoE engine PLAN-W: FC2 bytes weighted "
                    f"{PLAN_FC2_W}"
                    " in the phase plan (tokens="
                    f"{num_tokens}"
                    ")"
                )
            )
        self.config = {
            "m_max": num_tokens,
            "num_ctas": self.num_ctas,
            "nb2_cap": nb_cap,
            "fused_router": 1,
            "timing": 0,
            "i_tp": inter,
        }
        if HB_REPL_BY_M[num_tokens - 1] > 1:
            self.config["hb_repl"] = HB_REPL_BY_M[num_tokens - 1]
        if num_tokens <= LG_REPL_MAX_TOKENS:
            self.config["lg_repl"] = LG_REPL
        elif num_tokens in LG_REPL_BY_M:
            self.config["lg_repl"] = LG_REPL_BY_M[num_tokens]
            from tensorrt_llm.logger import logger as _lg_log

            _lg_log.info(
                (
                    "MiniMax-M3.1 MoE engine MOE_LGREPL16: "
                    f"{LG_REPL_BY_M[num_tokens]}"
                    " router-logit exchange replicas (tokens="
                    f"{num_tokens}"
                    ")"
                )
            )
        if shared:
            self.config["sh_i"] = self.shared_inter
            self.config["shared"] = 1
        self.shared = shared
        self.config["sfa_cp"] = SFA_CP_BY_M[num_tokens - 1]
        self.config["b2img"] = B2IMG_BY_M[num_tokens - 1]
        self.config["ar_pre"] = AR_PRE_BY_M[num_tokens - 1]
        if STAGES_BY_M[num_tokens - 1] > 0:
            self.config["stages"] = STAGES_BY_M[num_tokens - 1]
        if num_tokens in M8_CFG_BY_M:
            self.config.update(M8_CFG_BY_M[num_tokens])
        if num_tokens in B1WIDE_TOKENS and self.config.get("fused_router"):
            self.config["b1wide"] = 1
            from tensorrt_llm.logger import logger as _b1w_log

            _b1w_log.info(
                f"MiniMax-M3.1 MoE engine B1WIDE: B1 quantize on every warp (tokens={num_tokens})"
            )
        self.config["tail_trigger"] = 1
        if self.config.get("b1wide") and (True if b1_image is None else b1_image):
            if MOE_POLL_TUNE_LG_REPL > 0:
                self.config["lg_repl"] = MOE_POLL_TUNE_LG_REPL
            if MOE_POLL_TUNE_NS:
                self.config["poll_ns"] = int(MOE_POLL_TUNE_NS)
            if not _POLL_TUNE_LOGGED:
                _POLL_TUNE_LOGGED.append(True)
                from tensorrt_llm.logger import logger as _pt_log

                _pt_log.info(
                    "MiniMax-M3.1 MoE engine MOE_POLL_TUNE: "
                    f"{self.config.get('lg_repl')} router-logit replicas, poll back-off "
                    f"{self.config.get('poll_ns', 150)} ns (tokens={num_tokens})"
                )
        if num_tokens in TOPK_SORTED_TOKENS:
            self.config["topk_fast"] = 1
            if not _TOPK_SORTED_LOGGED:
                _TOPK_SORTED_LOGGED.append(True)
                from tensorrt_llm.logger import logger as _ts_log

                _ts_log.info(
                    "MiniMax-M3.1 MoE engine MOE_TOPK_SORTED: router top-k over lane-sorted candidates "
                    f"(tokens={num_tokens})"
                )
        self.config["e0_trim"] = 1
        if not _EARLY_TRIM_LOGGED:
            _EARLY_TRIM_LOGGED.append(True)
            from tensorrt_llm.logger import logger as _et_log

            _et_log.info(
                "MiniMax-M3.1 MoE engine MOE_EARLY_TRIM: the early FC1 issue walks only the stages it issues "
                f"(tokens={num_tokens})"
            )
        self.config["reader_fast"] = 1
        if not _READER_FAST_LOGGED:
            _READER_FAST_LOGGED.append(True)
            from tensorrt_llm.logger import logger as _rf_log

            _rf_log.info(
                "MiniMax-M3.1 MoE engine MOE_READER_FAST: split FC1 units' second CTA prefetches the partner "
                f"partial before its accumulator wait (tokens={num_tokens})"
            )
        if num_tokens in WIDE_PHASE_TOKENS and self.config["sfa_cp"] and not self.config["b2img"]:
            plan, _ = make_wide_phase_plan(
                self.num_ctas,
                num_tokens,
                M3_MOE_LAG,
                0.0 if num_tokens == 1 else 1.0,
                True,
                fc2_w=PLAN_FC2_W,
                keep_splits=False,
                inter=inter,
            )
            self.config["wide_phase"] = 2
            if not _WIDE_PHASE_LOGGED:
                _WIDE_PHASE_LOGGED.append(True)
                from tensorrt_llm.logger import logger as _wp_log

                _wp_log.info(
                    "MiniMax-M3.1 MoE engine MOE_WIDE_PHASE: FC1 in phases of 8 experts, FC2 and its exchange per 4 "
                    f"(tokens={num_tokens}, {self.num_ctas} CTAs, "
                    f"{'units re-split by the 8-expert plan'})"
                )
        if num_tokens in EPI_STRAIGHT_TOKENS and not self.config["b2img"]:
            self.config["epi_straight"] = 1
            if not _EPI_STRAIGHT_LOGGED:
                _EPI_STRAIGHT_LOGGED.append(True)
                from tensorrt_llm.logger import logger as _es_log

                _es_log.info(
                    "MiniMax-M3.1 MoE engine MOE_EPI_STRAIGHT: FC1 epilogue finishes both rows of a warp in one "
                    f"straight-line block (tokens={num_tokens})"
                )
        if self.config.get("wide_phase") and self.config.get("lag", M3_MOE_LAG) == 2:
            self.config["last_fc1_early"] = 1
            if not _LAST_FC1_EARLY_LOGGED:
                _LAST_FC1_EARLY_LOGGED.append(True)
                from tensorrt_llm.logger import logger as _lfe_log

                _lfe_log.info(
                    "MiniMax-M3.1 MoE engine MOE_LAST_FC1_EARLY: with a third FC1 phase, the last FC1 phase runs right "
                    f"after the previous one, ahead of the FC2 groups between them (tokens={num_tokens}, "
                    f"{self.num_ctas} CTAs)"
                )
        if expert_split:
            self.config["esr"] = expert_split
            if expert_split == 2:
                self.config["early0"] = 0
            if not _EXPERT_SPLIT_LOGGED:
                _EXPERT_SPLIT_LOGGED.append(True)
                from tensorrt_llm.logger import logger as _esr_log

                _esr_log.info(
                    f"MiniMax-M3.1 MoE engine EXPERT_SPLIT: group {expert_split} of 2 computes "
                    f"{'the first half' if expert_split == 1 else 'the second half'} of each call's distinct routed "
                    f"experts (shared expert {'on' if shared else 'off'}, tokens={num_tokens})"
                )
        for key in ("tail_trigger",):
            if self.config.get(key):
                from tensorrt_llm.logger import logger as _rel_log

                _rel_log.info(
                    f"MiniMax-M3.1 MoE engine dependent release: {key} (tokens={num_tokens}, epoch stored early)"
                )
        self.ar2_fuse = False
        self.ar2_eps = None
        if (False if ar2_fuse is None else ar2_fuse) and type(self) is M3MoeState:
            from tensorrt_llm.logger import logger as _a2_log

            why = ""
            if not shared or num_tokens not in AR2_FUSE_TOKENS:
                why = f"needs the shared-expert engine at {sorted(AR2_FUSE_TOKENS)} tokens"
            elif ar2_eps is None:
                why = "no RMSNorm epsilon given"
            elif self.num_ctas % 2 or SHARED_CTAS % 2:
                why = f"odd CTA counts ({self.num_ctas} + {SHARED_CTAS})"
            else:
                fits, detail = cluster2_fits(self.device, self.num_ctas + SHARED_CTAS, 384)
                why = "" if fits else detail
            if why:
                _a2_log.warning(
                    f"MiniMax-M3.1 MoE engine MOE_AR2_FUSE declined (tokens={num_tokens}): {why}"
                )
            else:
                import struct

                bits = struct.unpack("<I", struct.pack("<f", float(ar2_eps)))[0]
                self.config["cluster2"] = 1
                self.config["ar2_fuse"] = 1
                self.config["ar2_eps_bits"] = bits
                self.ar2_fuse = True
                self.ar2_eps = struct.unpack("<f", struct.pack("<I", bits))[0]
                if not _AR2_FUSE_LOGGED:
                    _AR2_FUSE_LOGGED.append(True)
                    _a2_log.info(
                        "MiniMax-M3.1 MoE engine MOE_AR2_FUSE: the MoE boundary all-reduce runs on 16 shared-expert "
                        f"CTAs of the engine, launched at cluster 2 (tokens={num_tokens}, "
                        f"{self.num_ctas + SHARED_CTAS} CTAs)"
                    )
        if not self.ar2_fuse and type(self) is M3MoeState:
            from tensorrt_llm.logger import logger as _c2_log

            if (
                shared
                and num_tokens in AR2_FUSE_TOKENS
                and not (self.num_ctas % 2 or SHARED_CTAS % 2)
            ):
                fits, detail = cluster2_fits(self.device, self.num_ctas + SHARED_CTAS, 384)
                if fits:
                    self.config["cluster2"] = 1
                    if not _CLUSTER2_LOGGED:
                        _CLUSTER2_LOGGED.append(True)
                        _c2_log.info(
                            "MiniMax-M3.1 MoE engine MOE_CLUSTER2: launched as clusters of 2 CTAs "
                            f"(tokens={num_tokens}, {self.num_ctas + SHARED_CTAS} CTAs)"
                        )
                else:
                    _c2_log.warning(
                        f"MiniMax-M3.1 MoE engine MOE_CLUSTER2 declined (tokens={num_tokens}): {detail}"
                    )
        self.engine_path = _ENGINE_PATH
        try:
            self.mod = mod = _kernel_module(self.config, self.engine_path)
        except AssertionError as err:
            raise ValueError(
                (
                    "m3_moe: num_tokens="
                    f"{num_tokens}"
                    ", num_ctas="
                    f"{self.num_ctas}"
                    " does not fit the shared memory / TMEM budget (fewer CTAs means "
                    "more FC2 blocks per CTA): "
                    f"{err}"
                )
            ) from err
        kw = dict(device=self.device)
        self.plan = plan.to(self.device)
        self.partials = torch.full(
            (mod.G_CAP * mod.U1 * num_tokens * 32,), -1, dtype=torch.int32, **kw
        )
        hb_words = mod.G_CAP * num_tokens * mod.U1 * 4
        if mod.HB_REPL > 1:
            hb_words = mod.HB_REPL * mod.HB_STRIDE
        self.hbuf32 = torch.zeros(hb_words, dtype=torch.int32, **kw)
        self.epochs = torch.zeros(self.num_ctas + mod.NSH, dtype=torch.int32, **kw)
        self.route_dbg = torch.zeros(num_tokens, 8, dtype=torch.int32, **kw)
        self.tdbg = torch.zeros(self.num_ctas + mod.NSH, 64, dtype=torch.int64, **kw)
        self.lgbuf = torch.zeros(mod.LG_REPL * mod.LG_STRIDE, dtype=torch.int64, **kw)
        self._dummy = torch.zeros(4, dtype=torch.int32, **kw)
        self._ar_off = torch.zeros(8, dtype=torch.int64, **kw)
        self.img32 = torch.zeros(max(1, mod.NG_CAP * mod.IMG_BYTES // 4), dtype=torch.int32, **kw)
        self.cnt = torch.zeros(mod.NG_CAP * 8 + 8, dtype=torch.int32, **kw)
        # AR1_EMIT_B1: the image the attention boundary all-reduce writes (m3_mc_allreduce_b1.image_words words)
        # and the b1img build reads; one per state, rewritten by every layer's boundary before its MoE call.
        self.b1_image = None
        self.b1_image_mode = 0
        self._img_keys: Dict[str, int] = {}
        self._mod_img = None
        self._fn_img = None
        if (True if b1_image is None else b1_image) and self.config.get("b1wide"):
            self.b1_image_mode = b1_image_mode(self.config)
            self._img_keys = {"b1img": self.b1_image_mode}
            if (
                num_tokens in ROUTER_PAIR_TOKENS
                and self.b1_image_mode == 1
                and self.num_ctas == mod.E_LOCAL
                and mod.NGEMV == 1
            ):
                self._img_keys["gemv_pair"] = 1
                if mod.RW_EXTRA > 0:
                    self._img_keys["lg_late"] = 1
                    if not _LOGIT_POLL_LATE_LOGGED:
                        _LOGIT_POLL_LATE_LOGGED.append(True)
                        from tensorrt_llm.logger import logger as _lpl_log

                        _lpl_log.info(
                            "MiniMax-M3.1 MoE engine MOE_LOGIT_POLL_LATE: routing warps without a router GEMV poll the "
                            f"logit exchange after their CTA's publish (tokens={num_tokens}, "
                            f"{self.num_ctas} routed CTAs)"
                        )
                if not _ROUTER_PAIR_LOGGED:
                    _ROUTER_PAIR_LOGGED.append(True)
                    from tensorrt_llm.logger import logger as _rp_log

                    _rp_log.info(
                        "MiniMax-M3.1 MoE engine MOE_ROUTER_PAIR: router logits of 2 experts x 4 rows per routed CTA "
                        f"in the b1img build (tokens={num_tokens}, {self.num_ctas} routed CTAs)"
                    )
            img_config = dict(self.config, **self._img_keys)
            self._mod_img = _kernel_module(img_config, self.engine_path)
            nb = mod.S1 * mod.NUM_BYTES_B1 + num_tokens * (HIDDEN // 16)
            self.b1_image = torch.zeros(nb // 4, dtype=torch.int32, **kw)
            if not _B1_IMAGE_LOGGED:
                _B1_IMAGE_LOGGED.append(True)
                from tensorrt_llm.logger import logger as _b1i_log

                _b1i_log.info(
                    "MiniMax-M3.1 MoE engine AR1_EMIT_B1: the NVFP4 activation is taken from the attention "
                    f"boundary all-reduce's image (tokens={num_tokens}, {nb} bytes, b1img mode {self.b1_image_mode}: "
                    f"x {'staged' if self.b1_image_mode == 2 else 'not staged'})"
                )
        self.hx = torch.zeros(num_tokens * self.shared_inter, dtype=torch.int32, **kw)
        self.dnx = torch.zeros(num_tokens * HIDDEN, dtype=torch.int32, **kw)
        self._fz_ar2 = torch.zeros(_AR2_ARG_ELEMS, dtype=torch.int32, **kw)
        self._fn = None

    def layer(
        self,
        w3_w1_weight,
        w3_w1_weight_scale,
        w2_weight,
        w2_weight_scale,
        fc31_alpha,
        fc31_scale_c,
        act_alpha,
        act_beta,
        act_clamp,
        fc2_alpha,
        e_score_correction_bias,
        router_weight=None,
        fc31_input_scale=None,
        shared_weights=None,
    ) -> "M3MoeLayer":
        """One MoE layer's operands (the TRTLLM-Gen NVFP4 expert buffers, read in place, never copied).
        ``shared_weights`` (a ``shared`` state): the shared expert's (gate_up e4m3 [768, 6144], its swizzled UE8M0
        scales, down e4m3 [6144, 384], its swizzled UE8M0 scales; 1536 / 768 at ``inter`` WIDE_INTER)."""
        layer = M3MoeLayer(
            self,
            w3_w1_weight,
            w3_w1_weight_scale,
            w2_weight,
            w2_weight_scale,
            fc31_alpha,
            fc31_scale_c,
            act_alpha,
            act_beta,
            act_clamp,
            fc2_alpha,
            e_score_correction_bias,
            router_weight,
            fc31_input_scale,
        )
        if self.shared:
            layer.shared_weights = _shared_views(shared_weights, "m3_moe", self.shared_inter)
            layer.shared_mxfp8 = tuple(shared_weights)
            if self.mod.SH_PRETILE:
                gu8, _, dn8, _ = layer.shared_weights
                layer.shared_weights = (
                    gu8,
                    _pretiled(*layer.shared_weights, sh_i=self.shared_inter),
                    dn8,
                    self._dummy.view(torch.uint8),
                )
        return layer

    def run_ar2(self, layer, hidden, residual, norm_weight, workspace, desc, quant: bool, b1=None):
        """``run`` with the MoE boundary all-reduce in the same launch (an ``ar2_fuse`` state): the engine pushes its
        bf16 output into set A of ``workspace`` (the m3_mc_allreduce bucket of 8 tokens) and returns what
        ``m3_mc_allreduce_norm(out, residual, norm_weight, eps, workspace, quant=quant, prepushed=2)`` returns, bit for
        bit: (normed, updated residual, MXFP8 rows, swizzled UE8M0 scales), the last two None without ``quant``.
        ``desc``: ``ar_push_desc(..., boundary=BOUNDARY_NORM | (BOUNDARY_QUANT if quant else 0))`` of that bucket and
        its 8-CTA call counters. None (nothing ran) for operands it does not take."""
        m = self.m
        if (
            not self.ar2_fuse
            or residual.dtype != torch.bfloat16
            or tuple(residual.shape) != (m, HIDDEN)
            or not residual.is_contiguous()
            or norm_weight.dtype != torch.bfloat16
            or norm_weight.numel() != HIDDEN
            or not norm_weight.is_contiguous()
            or workspace.max_tokens != m
            or workspace.world_size > 8
            or workspace.uc.dtype != torch.int32
            or any(t.data_ptr() % 16 for t in (residual, norm_weight, workspace.uc))
        ):
            return None
        normed = torch.empty_like(residual)
        res_out = torch.empty_like(residual)
        q = sf = None
        if quant:
            q = torch.empty(m, HIDDEN, dtype=torch.float8_e4m3fn, device=self.device)
            sf = torch.empty(
                (m + 127) // 128 * 128 * (HIDDEN // 32), dtype=torch.uint8, device=self.device
            )
        n = _AR2_ARG_ELEMS
        fused = (
            workspace.uc.view(-1)[:n],
            residual.view(-1).view(torch.int32)[:n],
            norm_weight.view(-1).view(torch.int32)[:n],
            normed.view(-1).view(torch.int32)[:n],
            res_out.view(-1).view(torch.int32)[:n],
            q.view(torch.uint8).view(-1).view(torch.int32)[:n] if quant else self._fz_ar2,
            sf.view(torch.int32)[:n] if quant else self._fz_ar2,
        )
        self.run(layer, hidden, None, arp=desc, b1=b1, fused=fused)
        return normed, res_out, q, sf

    def run(self, layer, hidden, out=None, arp=None, b1=None, fused=None) -> torch.Tensor:
        """``b1``: ``self.b1_image`` after the attention boundary wrote this call's NVFP4 activation into it (the
        b1img build runs), or None (the kernel quantizes ``hidden`` itself). ``fused``: :meth:`run_ar2`'s operands."""
        m = self.m
        if b1 is not None and (self._mod_img is None or b1 is not self.b1_image):
            raise ValueError("m3_moe: b1 must be this state's b1_image (built with b1_image)")
        if (
            hidden is None
            or hidden.dtype != torch.bfloat16
            or tuple(hidden.shape) != (m, HIDDEN)
            or (not hidden.is_contiguous())
        ):
            raise ValueError(
                f"m3_moe (fused router): expects contiguous bf16 hidden states [{m}, {HIDDEN}]"
            )
        fz = (
            hidden.view(-1).view(torch.int32),
            layer.router_weight.view(-1),
            layer.fc31_input_scale.view(-1),
            self.lgbuf,
        )
        lgv, xq, xs = (
            self._dummy.view(torch.float32),
            self._dummy,
            self._dummy if b1 is None else b1,
        )
        if out is None:
            out = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=self.device)
        sh = layer.shared_weights if self.shared else (self._dummy.view(torch.uint8),) * 4
        args = (
            layer.w3_w1_weight,
            layer.w3_w1_weight_scale.view(-1),
            layer.w2_weight,
            layer.w2_weight_scale.view(-1),
            lgv,
            layer.bias,
            xq,
            xs,
            layer.escal,
            self.plan.view(-1),
            self.partials,
            self.hbuf32,
            self.epochs,
            out.view(-1),
            self.route_dbg.view(-1),
            self.tdbg.view(-1),
            *fz,
            *sh,
            self.hx,
            self.dnx,
            self._ar_off if arp is None else arp,
            layer.w3_w1_weight_scale.view(torch.uint8).reshape(-1).view(torch.int32),
            layer.w2_weight_scale.view(torch.uint8).reshape(-1).view(torch.int32),
            self.img32,
            self.cnt,
        )
        if self.config.get("l2warm"):
            args += (layer.w3_w1_weight.view(-1), layer.w2_weight.view(-1), layer.l2w)
        else:
            args += (self._dummy.view(torch.uint8), self._dummy.view(torch.uint8), self._dummy)
        args += fused if fused is not None else (self._fz_ar2,) * 7
        if (self._fn if b1 is None else self._fn_img) is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("m3_moe compiles on its first call: call it once before capture")
            import cutlass.cute as cute

            aligns = [
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                4,
                16,
                16,
                16,
                16,
                16,
                4,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
            ] + [16] * 7
            assert len(aligns) == len(args), (len(aligns), len(args))
            sig = [_view(t, a) for t, a in zip(args, aligns)]
            config = self.config if b1 is None else dict(self.config, **self._img_keys)
            key = (self.engine_path,) + tuple(sorted(config.items()))
            fn = _compiled.get(key)
            if fn is None:
                fn = _compiled[key] = cute.compile(
                    (self.mod if b1 is None else self._mod_img).m3_moe,
                    *sig,
                    cute.runtime.make_fake_stream(),
                    options="--enable-tvm-ffi",
                )
            if b1 is None:
                self._fn = fn
            else:
                self._fn_img = fn
        (self._fn if b1 is None else self._fn_img)(
            *args, torch.cuda.current_stream(self.device).cuda_stream
        )
        return out


class M3MoeLayer:
    """One MoE layer on a:class:`M3MoeState`: ``layer(hidden)``. The expert buffers are read in
    place, never copied; the per-expert scalars are packed once (layer constants: rebuild the layer after reloading
    weights)."""

    shared_weights = None
    shared_mxfp8 = None

    def __init__(
        self,
        state,
        w3_w1_weight,
        w3_w1_weight_scale,
        w2_weight,
        w2_weight_scale,
        fc31_alpha,
        fc31_scale_c,
        act_alpha,
        act_beta,
        act_clamp,
        fc2_alpha,
        bias,
        router_weight=None,
        fc31_input_scale=None,
    ):
        e = NUM_EXPERTS
        inter = state.inter
        expected = {
            "w3_w1_weight": (w3_w1_weight, (e, 2 * inter, HIDDEN // 2)),
            "w3_w1_weight_scale": (w3_w1_weight_scale, (e, 2 * inter, HIDDEN // 16)),
            "w2_weight": (w2_weight, (e, HIDDEN, inter // 2)),
            "w2_weight_scale": (w2_weight_scale, (e, HIDDEN, inter // 16)),
        }
        for name, (t, shape) in expected.items():
            if t.element_size() != 1 or tuple(t.shape) != shape or (not t.is_contiguous()):
                raise ValueError(
                    f"m3_moe: {name} is {t.dtype} {tuple(t.shape)}, expected contiguous 1-byte {shape}"
                )
        self.state = state
        self.w3_w1_weight = w3_w1_weight.view(torch.uint8)
        self.w3_w1_weight_scale = w3_w1_weight_scale.view(torch.uint8)
        self.w2_weight = w2_weight.view(torch.uint8)
        self.w2_weight_scale = w2_weight_scale.view(torch.uint8)
        self.escal = torch.stack(
            [fc31_alpha, fc31_scale_c, act_alpha, act_beta, act_clamp, fc2_alpha]
        ).float()
        self.escal = self.escal.reshape(6, e).contiguous()
        self.bias = bias.float().contiguous()
        if (
            router_weight is None
            or fc31_input_scale is None
            or router_weight.dtype != torch.float32
            or (tuple(router_weight.shape) != (e, HIDDEN))
            or (not router_weight.is_contiguous())
            or (fc31_input_scale.dtype != torch.float32)
            or (fc31_input_scale.numel() != 1)
        ):
            raise ValueError(
                "m3_moe (fused router): needs router_weight f32 [128, 6144] and fc31_input_scale f32 [1]"
            )
        self.router_weight = router_weight
        self.fc31_input_scale = fc31_input_scale
        # MOE_L2_WARM: this layer's previous routed expert ids (32 words, -1 = none), written by the kernel.
        self.l2w = (
            torch.full((32,), -1, dtype=torch.int32, device=self.bias.device)
            if state.config.get("l2warm")
            else None
        )

    def __call__(
        self,
        hidden: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        arp: Optional[torch.Tensor] = None,
        b1: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``hidden``: contiguous bf16 [M, 6144]. ``arp`` (int64 [8], see:func:`ar_push_desc`): also push the output
        into an all-reduce exchange. ``b1``: the state's ``b1_image``, written for this ``hidden`` (AR1_EMIT_B1)."""
        return self.state.run(self, hidden, out, arp=arp, b1=b1)
