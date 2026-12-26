# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1 TP8 implementation."""

from __future__ import annotations

import importlib.util
import os
import sys
import weakref
from typing import Dict, Optional, Tuple

import torch

HIDDEN = 6144
INTER = 384
NUM_EXPERTS = 128
SHARED_INTER = 384
# The other routed intermediate a state may be built for (`inter`): 768, a TP4 rank's slice of the same experts. The
# shared expert's slice per rank scales with it (SHARED_INTER * inter // INTER); the kernel takes both (i_tp, sh_i).
WIDE_INTER = 768
SHARED_CTAS = 24
TOP_K = 4
U1 = 2 * INTER // 32
MIN_CTAS = 64
_UNIT_BYTES = 32 * (HIDDEN // 2 + HIDDEN // 16)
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
PLAN_FC2_W = 2.0
M3_MOE_LAG = 2
_ENGINE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "m3_moe_kernel.py")
# A split FC1 unit's second CTA loads its partner's partial before waiting for its own accumulator (kernel config
# "reader_fast"), taking the L2 round trips off its epilogue. Same values, same summation order.
_READER_FAST_LOGGED = []
# At these token counts FC1 runs in phases of 8 experts (kernel config "wide_phase", plan make_wide_phase_plan): each
# CTA streams one byte-balanced item range per phase and the phase-locked FC1 -> FC2 hand-offs come half as often; FC2,
# its cross-CTA exchange and the combine stay per 4 experts. The units are re-split by the 8-expert plan, so a split
# unit's two fp32 partial sums can differ from the 4-expert plan's in the last bit.
WIDE_PHASE_TOKENS = frozenset({8})
_WIDE_PHASE_LOGGED = []
# At these token counts each FC1 epilogue warp finishes its two rows in one straight-line block (kernel config
# "epi_straight": piece-uniform flags taken once, both rows' sums, SwiGLU + quant, packs and record stores issued
# together, a split reader's poll after both rows' sums). Per row the same operations in the same order.
EPI_STRAIGHT_TOKENS = frozenset({8})
_EPI_STRAIGHT_LOGGED = []

# A shared-expert state at these token counts launches as clusters of 2 CTAs (kernel config "cluster2"); no CTA's work
# changes. Declined (logged) when 76 clusters of 2 cannot all be resident.
CLUSTER2_TOKENS = frozenset({8})
_CLUSTER2_LOGGED = []
# Element count of the kernel's fused-boundary tensor arguments, which this engine leaves unused (kernel config
# "ar2_fuse" 0): the kernel reads only their base addresses, so every call passes one dummy of this size.
_AR2_ARG_ELEMS = 16
_CLUSTER2_FITS: Dict[str, Tuple[bool, str]] = {}


def cluster2_fits(device: torch.device, ctas: int, threads: int) -> Tuple[bool, str]:
    """Whether `ctas` CTAs of `threads` threads, one per SM (the engine's shared memory), launched as clusters of 2
    can all be resident on `device` at once (the engine's CTAs wait on each other): cuOccupancyMaxActiveClusters of a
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


_B1_IMAGE_LOGGED = []
# The b1img states (b1wide token counts), whose router head does not hide the router-logit exchange behind a B1 build,
# publish the logits to B1IMG_LG_REPL replicas of `lgbuf` (kernel config "lg_repl") and poll with a back-off of
# B1IMG_POLL_NS (kernel config "poll_ns"). Timing only: the same logits reach the same top-k.
B1IMG_LG_REPL = 8
B1IMG_POLL_NS = 300
_POLL_TUNE_LOGGED = []
# The early FC1 issue before the plan walks only the stages it issues (kernel config "e0_trim"), so the plan and the
# producer start sooner. The same copies in the same order.
_EARLY_TRIM_LOGGED = []
_EXPERT_SPLIT_LOGGED = []
# At these token counts, in the b1img build, the routed CTA pair (2 m, 2 m + 1) computes the router logits of experts
# 2 m and 2 m + 1 for rows 0..3 and 4..7 (kernel config "gemv_pair"), halving the x bytes each CTA reads after its grid
# wait. Every logit keeps its FMA chains, butterfly and CTA sum order: the same logit bits. With routing warps beside
# the router GEMV warps, those start polling the logit exchange only after their own CTA has published its logits
# (kernel config "lg_late"), so the exchange lines take no reads while the router GEMVs run.
ROUTER_PAIR_TOKENS = frozenset({8})
_ROUTER_PAIR_LOGGED = []
# At these token counts the router top-k first sorts each lane's four candidates (kernel config "topk_fast"), so every
# round reduces the lanes' heads only and the winner pops its head. The same order (key, then the smaller expert): the
# same experts and routing weights.
TOPK_SORTED_TOKENS = frozenset({8})
_TOPK_SORTED_LOGGED = []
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
    mc_ptr: int, flags_ptr: int, rank: int, world: int, max_tokens: int, device
) -> torch.Tensor:
    """The `arp` descriptor that makes a call also push its bf16 output into a multicast all-reduce exchange (set A
    of m3_mc_allreduce's workspace at `mc_ptr`, slot half = the all-reduce CTA's call parity in `flags_ptr`).
    With it the kernel releases its PDL dependents only after every push; without it (enable 0) the kernel pushes
    nothing. Word 6 (the fused-boundary bits) is 0: the all-reduce runs as its own kernel."""
    return torch.tensor(
        [1, mc_ptr, flags_ptr, rank, world, max_tokens, 0, 0],
        dtype=torch.int64,
        device=device,
    )


def _shared_views(shared_weights, who, sh_i: int = SHARED_INTER):
    """(gate_up, its scales, down, its scales) of the shared expert (intermediate `sh_i` per rank) as flat uint8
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
    layer. `sh_i`: the shared intermediate per rank (SHARED_INTER: P 16, SPLIT 4; 768: P 32, SPLIT 2)."""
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


# Packed images shared by the row-count states of one layer. An entry lives as long as a layer holds its image; the
# layer also holds the source weights, so their addresses cannot be reused while the entry exists.
_PRETILED: "weakref.WeakValueDictionary[tuple, torch.Tensor]" = weakref.WeakValueDictionary()


def _pretiled(gu8, gusf8, dn8, dnsf8, sh_i: int = SHARED_INTER) -> torch.Tensor:
    key = (gu8.device, gu8.data_ptr(), gusf8.data_ptr(), dn8.data_ptr(), dnsf8.data_ptr(), sh_i)
    hit = _PRETILED.get(key)
    if hit is None:
        hit = _pretile_shared(gu8, gusf8, dn8, dnsf8, sh_i=sh_i)
        _PRETILED[key] = hit
    return hit


def _fine_ranges(weights, total: int):
    """Contiguous FC1 item ranges [s_c, e_c) over the CTAs, sized as close to `weights` (ideal real-valued item
    counts summing to `total`) as the split-unit protocol allows: every unit (S1 items) has at most one CTA boundary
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
    fc2_w: float = 1.0,
    group: int = 4,
    inter: int = INTER,
):
    """The work split of `m3_moe` for each distinct-expert count G (4 .. 4 m_max): FC2 32-row output blocks in
    contiguous per-CTA ranges (the same for every group), and per group p (slots 4 p ..) a range of its unit-major FC1
    stages per CTA, balancing the bytes each CTA streams in phase p (FC1 of group p plus FC2 of group p - lag, and the
    trailing FC2s with the last group). Ranges are empty or >= 6 stages (a unit is split over at most two CTAs); a
    group too small for every CTA gets byte-balanced ranges of any length with at most one CTA boundary inside a unit
    (:func:`_fine_ranges`). Returns int32
    [4 m_max + 1, num_ctas, m_max + 1] (per group i0 | i1 << 16, then b0 | nb << 16) and the largest block count.
    `group`: experts per FC1 phase (8: the `wide_phase` phases, FC2 of a phase's 8 experts `lag` phases behind).
    `inter`: the routed intermediate per rank the state is built for."""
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
            else:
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
            i0 = 0
            for c in range(num_ctas):
                if items[c]:
                    plan[g, c, p] = i0 | i0 + items[c] << 16
                i0 += items[c]
            assert i0 == total
    return (plan, max(nbs))


def make_wide_phase_plan(
    num_ctas: int,
    m_max: int,
    lag: int = 2,
    tail_w: float = 1.0,
    early0: bool = False,
    fc2_w: float = 1.0,
    inter: int = INTER,
):
    """The `wide_phase` work split: per G, FC1 in phases of 8 experts (row entries p < ceil(G / 8), i0 | i1 << 16
    over the phase's unit-major items), byte-balanced as :func:`make_phase_plan` with `group` 8 and FC2 one phase
    behind; a unit is split over at most two CTAs, where the ranges fall. Phase 0 gives experts 0..3 to the first half
    of the CTAs and the rest to the second half at every G, so the early FC1 issue (made before G is known, from row
    4 m_max) streams the same items at every G. Same FC2 blocks as the 4-expert plan (kernel wide_phase 2)."""
    assert m_max % 2 == 0, m_max
    base, nb_cap = make_phase_plan(num_ctas, m_max, lag, tail_w, early0, fc2_w, inter=inter)
    wide, nb_w = make_phase_plan(num_ctas, m_max, 1, tail_w, early0, fc2_w, group=8, inter=inter)
    assert nb_w == nb_cap and torch.equal(wide[:, :, m_max], base[:, :, m_max])
    u1 = 2 * inter // 32
    per_e = u1 * _S1
    half = num_ctas // 2
    plan = torch.zeros_like(base)
    for g in range(TOP_K, TOP_K * m_max + 1):
        plan[g, :, m_max] = base[g, :, m_max]
        for p in range((g + 7) // 8):
            total = min(8, g - 8 * p) * per_e
            if p == 0:
                n1 = total - 4 * per_e
                items = _fine_ranges([4.0 * per_e / half] * half, 4 * per_e)
                if n1:
                    w1 = [n1 / (num_ctas - half)] * (num_ctas - half)
                    items += _fine_ranges(w1, n1)
                else:
                    items += [0] * (num_ctas - half)
            else:
                items = [
                    (int(wide[g, c, p]) >> 16) - (int(wide[g, c, p]) & 65535)
                    for c in range(num_ctas)
                ]
            i0 = 0
            for c in range(num_ctas):
                if items[c]:
                    i1 = i0 + items[c]
                    uf, ul = i0 // _S1, (i1 - 1) // _S1
                    assert ul - uf < 6, (g, p, c, i0, i1)
                    plan[g, c, p] = i0 | i1 << 16
                i0 += items[c]
            assert i0 == total
    return (plan, nb_cap)


# ---------------------------------------------------------------------------------------------------------------------
# Hand-off items: FC1 -> FC2 hand-off scheduling options for this engine's 8-token state (one request with 7 DSpark
# draft tokens; the tagged-record hand-off, b2img 0), in their bitwise form, as config keys of m3_moe_kernel.py. They
# act at HANDOFF_TOKENS on the shared-expert, fused-router state with the tagged-record hand-off at the TP8 routed
# width; every other state builds without them.
#
# "handoff_lag": the kernel's phase lag (pipeline step p streams FC2 of group p - lag) becomes HANDOFF_LAG, on one
# fc1_done barrier per group (8 barriers: with wide_phase an FC1 phase arrives two groups at once, so the 4-barrier ring
# orders lag <= 2 only). The plan is the one built for lag 2 (not rebuilt): every FC1 unit is accumulated in the same
# parts by the same CTAs and every FC2 output lands in its own (block, token, top-k) slot before the fixed-order
# finalize, so the lag changes when work runs, never what is computed (bit-identical outputs). Lags above 4 are not
# accepted. "vpoll": the FC2 B builders poll and assemble only the records of the (slot, token) rows the routing uses
# (the call's 32 (token, top-k) pairs of its G x 8 rows); the other B rows keep stale bytes, which feed only FC2
# accumulator columns the FC2 epilogue never reads (MMA columns are independent): bit-identical outputs. Every record is
# still written (same tag protocol).
HANDOFF_TOKENS = frozenset({8})
HANDOFF_IDS: Tuple[str, ...] = ("handoff_lag", "vpoll")
HANDOFF_LAG = 4
HANDOFF_LAG_RANGE = (
    3,
    4,
)  # capacity: fixed: the per-group fc1_done ring (8 barriers, 8 groups max)
_HANDOFF_LOGGED: Dict[tuple, bool] = {}
# The only routed width per rank the hand-off items are validated at (a literal, independent of INTER).
_TP8_I_TP = 384


def _handoff_log(key: tuple, msg: str, warn: bool = False) -> None:
    if key in _HANDOFF_LOGGED:
        return
    _HANDOFF_LOGGED[key] = True
    from tensorrt_llm.logger import logger as _handoff_logger

    (_handoff_logger.warning if warn else _handoff_logger.info)(msg)


def _handoff_config(num_tokens: int, shared: bool, config: dict, items, other_keys, inter: int):
    """The hand-off items `items` asks for that act on this state beside its other kernel config keys
    `other_keys`: (taken item ids, config keys to add), or None when none acts (the state then builds without them).
    Logs what it takes and declines, once per process."""
    if (
        not items
        or num_tokens not in HANDOFF_TOKENS
        or not shared
        or not config.get("fused_router")
    ):
        return None
    items = frozenset(items) & frozenset(HANDOFF_IDS)
    if not items:
        return None
    asked = ", ".join(sorted(items))
    why = ""
    if config.get("b2img"):
        why = "they act on the tagged-record FC1 -> FC2 hand-off and this state runs the B image"
    elif config.get("esr") or inter != _TP8_I_TP or int(config.get("i_tp", inter)) != _TP8_I_TP:
        why = (
            f"expert split or a routed width other than the TP8 slice {_TP8_I_TP} (i_tp "
            f"{config.get('i_tp', inter)}; carries {', '.join(sorted(other_keys))})"
        )
    if why:
        _handoff_log(
            ("declined", num_tokens),
            f"MiniMax-M3.1 TP8 MoE engine hand-off items (tokens={num_tokens}): {asked} declined: {why}",
            warn=True,
        )
        return None
    taken, cfg = [], {}
    if "handoff_lag" in items:
        lo, hi = HANDOFF_LAG_RANGE
        if not lo <= HANDOFF_LAG <= hi:
            _handoff_log(
                ("lag_declined", num_tokens),
                f"MiniMax-M3.1 TP8 MoE engine hand-off items (tokens={num_tokens}) declined: handoff_lag "
                f"(lag {HANDOFF_LAG} is outside {lo}..{hi})",
                warn=True,
            )
        else:
            taken.append("handoff_lag")
            cfg["lag"] = HANDOFF_LAG  # the kernel's ring follows: one fc1_done barrier per group
    if "vpoll" in items:
        taken.append("vpoll")
        cfg["vpoll"] = 1
    if not taken:
        return None
    _handoff_log(
        ("taken", num_tokens, tuple(sorted(taken))),
        f"MiniMax-M3.1 TP8 MoE engine hand-off items (tokens={num_tokens}): {', '.join(sorted(taken))} beside "
        f"{', '.join(sorted(other_keys))}; config "
        + ", ".join(f"{k}={v}" for k, v in sorted(cfg.items()))
        + f" (plan lag {M3_MOE_LAG})",
    )
    return tuple(sorted(taken)), cfg


class M3MoeState:
    """Workspace + compiled kernel of `m3_moe` (1..8 tokens per call) on one device, shared by the layers that run
    on it in one stream order. The call takes the bf16 hidden states and computes the router logits (bit-exact with
    m3_router_gemv_fp4) and the NVFP4 activation itself. `shared`: the shared expert runs on SHARED_CTAS dedicated
    CTAs beside the `num_ctas` routed ones and the call returns bf16(shared + routed). Build before CUDA-graph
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
        k8_items: Optional[frozenset] = None,
        expert_split: int = 0,
    ):
        """`inter`: the routed intermediate per rank, INTER (384, TP8) or WIDE_INTER (768, a TP4 rank's slice; the
        shared expert's slice scales with it). The kernel options below were tuned at INTER. `b1_image` (None:
        True): also build the kernel that takes its NVFP4 activation from `self.b1_image` (b1wide token counts
        only; None there otherwise). `k8_items`: the hand-off item ids this state may take (default: all of
        HANDOFF_IDS); an empty set builds without them. `expert_split` (8 tokens; 0 off): this rank's replica
        group, 1 or 2, of an expert-split layout: the call computes only the group's share of the distinct routed
        experts (kernel config `esr`) and returns the group's partial sum, which the boundary all-reduce over both
        groups completes; give the shared expert to one group only (`shared`), group 1 (the group that keeps the
        early FC1 issue) is the one to give it to."""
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
                f"MiniMax-M3.1 MoE engine: FC2 bytes weighted {PLAN_FC2_W} in the phase plan (tokens={num_tokens})"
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
                f"MiniMax-M3.1 MoE engine: {LG_REPL_BY_M[num_tokens]} router-logit exchange replicas "
                f"(tokens={num_tokens})"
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
                f"MiniMax-M3.1 MoE engine: B1 quantize on every warp (tokens={num_tokens})"
            )
        self.config["tail_trigger"] = 1
        if self.config.get("b1wide") and (b1_image is None or b1_image):
            self.config["lg_repl"] = B1IMG_LG_REPL
            self.config["poll_ns"] = B1IMG_POLL_NS
            if not _POLL_TUNE_LOGGED:
                _POLL_TUNE_LOGGED.append(True)
                from tensorrt_llm.logger import logger as _pt_log

                _pt_log.info(
                    "MiniMax-M3.1 MoE engine: "
                    f"{self.config['lg_repl']} router-logit replicas, poll back-off "
                    f"{self.config['poll_ns']} ns (tokens={num_tokens})"
                )
        if num_tokens in TOPK_SORTED_TOKENS:
            self.config["topk_fast"] = 1
            if not _TOPK_SORTED_LOGGED:
                _TOPK_SORTED_LOGGED.append(True)
                from tensorrt_llm.logger import logger as _ts_log

                _ts_log.info(
                    "MiniMax-M3.1 MoE engine: router top-k over lane-sorted candidates "
                    f"(tokens={num_tokens})"
                )
        self.config["e0_trim"] = 1
        if not _EARLY_TRIM_LOGGED:
            _EARLY_TRIM_LOGGED.append(True)
            from tensorrt_llm.logger import logger as _et_log

            _et_log.info(
                "MiniMax-M3.1 MoE engine: the early FC1 issue walks only the stages it issues "
                f"(tokens={num_tokens})"
            )
        self.config["reader_fast"] = 1
        if not _READER_FAST_LOGGED:
            _READER_FAST_LOGGED.append(True)
            from tensorrt_llm.logger import logger as _rf_log

            _rf_log.info(
                "MiniMax-M3.1 MoE engine: split FC1 units' second CTA prefetches the partner "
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
                inter=inter,
            )
            self.config["wide_phase"] = 2
            if not _WIDE_PHASE_LOGGED:
                _WIDE_PHASE_LOGGED.append(True)
                from tensorrt_llm.logger import logger as _wp_log

                _wp_log.info(
                    "MiniMax-M3.1 MoE engine: FC1 in phases of 8 experts, FC2 and its exchange per 4 "
                    f"(tokens={num_tokens}, {self.num_ctas} CTAs, units re-split by the 8-expert plan)"
                )
        if num_tokens in EPI_STRAIGHT_TOKENS and not self.config["b2img"]:
            self.config["epi_straight"] = 1
            if not _EPI_STRAIGHT_LOGGED:
                _EPI_STRAIGHT_LOGGED.append(True)
                from tensorrt_llm.logger import logger as _es_log

                _es_log.info(
                    "MiniMax-M3.1 MoE engine: FC1 epilogue finishes both rows of a warp in one "
                    f"straight-line block (tokens={num_tokens})"
                )
        if expert_split:
            self.config["esr"] = expert_split
            if expert_split == 2:
                self.config["early0"] = 0
            if not _EXPERT_SPLIT_LOGGED:
                _EXPERT_SPLIT_LOGGED.append(True)
                from tensorrt_llm.logger import logger as _esr_log

                _esr_log.info(
                    f"MiniMax-M3.1 MoE engine expert split: group {expert_split} of 2 computes "
                    f"{'the first half' if expert_split == 1 else 'the second half'} of each call's distinct routed "
                    f"experts (shared expert {'on' if shared else 'off'}, tokens={num_tokens})"
                )
        from tensorrt_llm.logger import logger as _rel_log

        _rel_log.info(
            f"MiniMax-M3.1 MoE engine dependent release: tail_trigger (tokens={num_tokens}, epoch stored early)"
        )
        if type(self) is M3MoeState:
            from tensorrt_llm.logger import logger as _c2_log

            if (
                shared
                and num_tokens in CLUSTER2_TOKENS
                and not (self.num_ctas % 2 or SHARED_CTAS % 2)
            ):
                fits, detail = cluster2_fits(self.device, self.num_ctas + SHARED_CTAS, 384)
                if fits:
                    self.config["cluster2"] = 1
                    if not _CLUSTER2_LOGGED:
                        _CLUSTER2_LOGGED.append(True)
                        _c2_log.info(
                            "MiniMax-M3.1 MoE engine: launched as clusters of 2 CTAs "
                            f"(tokens={num_tokens}, {self.num_ctas + SHARED_CTAS} CTAs)"
                        )
                else:
                    _c2_log.warning(
                        f"MiniMax-M3.1 MoE engine clusters of 2 declined (tokens={num_tokens}): {detail}"
                    )
        # The hand-off items that act at this token count add their config keys; the plan stays the one built above.
        self.k8 = ()
        self.engine_path = _ENGINE_PATH
        other_keys = [k for k in ("esr", "topk_fast", "e0_trim") if self.config.get(k)]
        if num_tokens in ROUTER_PAIR_TOKENS:
            other_keys.append("gemv_pair")
        if inter != INTER:
            other_keys.append("wide_inter")
        k8 = _handoff_config(
            num_tokens,
            shared,
            self.config,
            HANDOFF_IDS if k8_items is None else k8_items,
            other_keys,
            inter,
        )
        if k8 is not None:
            self.k8, k8_cfg = k8
            self.config.update(k8_cfg)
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
        # The image the attention boundary all-reduce writes (m3_mc_allreduce_b1.image_words words)
        # and the b1img build reads; one per state, rewritten by every layer's boundary before its MoE call.
        self.b1_image = None
        self.b1_image_mode = 0
        self._img_keys: Dict[str, int] = {}
        self._mod_img = None
        self._fn_img = None
        if (b1_image is None or b1_image) and self.config.get("b1wide"):
            # Mode 1: x is not staged for the router GEMV (the b1img build reads the image instead).
            self.b1_image_mode = 1
            self._img_keys = {"b1img": self.b1_image_mode}
            if num_tokens in ROUTER_PAIR_TOKENS and self.num_ctas == mod.E_LOCAL and mod.NGEMV == 1:
                self._img_keys["gemv_pair"] = 1
                if mod.RW_EXTRA > 0:
                    self._img_keys["lg_late"] = 1
                    if not _LOGIT_POLL_LATE_LOGGED:
                        _LOGIT_POLL_LATE_LOGGED.append(True)
                        from tensorrt_llm.logger import logger as _lpl_log

                        _lpl_log.info(
                            "MiniMax-M3.1 MoE engine: routing warps without a router GEMV poll the "
                            f"logit exchange after their CTA's publish (tokens={num_tokens}, "
                            f"{self.num_ctas} routed CTAs)"
                        )
                if not _ROUTER_PAIR_LOGGED:
                    _ROUTER_PAIR_LOGGED.append(True)
                    from tensorrt_llm.logger import logger as _rp_log

                    _rp_log.info(
                        "MiniMax-M3.1 MoE engine: router logits of 2 experts x 4 rows per routed CTA "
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
                    "MiniMax-M3.1 MoE engine: the NVFP4 activation is taken from the attention "
                    f"boundary all-reduce's image (tokens={num_tokens}, {nb} bytes, b1img mode {self.b1_image_mode}: "
                    "x not staged)"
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
        `shared_weights` (a `shared` state): the shared expert's (gate_up e4m3 [768, 6144], its swizzled UE8M0
        scales, down e4m3 [6144, 384], its swizzled UE8M0 scales; 1536 / 768 at `inter` WIDE_INTER)."""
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

    def run(self, layer, hidden, out=None, arp=None, b1=None) -> torch.Tensor:
        """`b1`: `self.b1_image` after the attention boundary wrote this call's NVFP4 activation into it (the
        b1img build runs), or None (the kernel quantizes `hidden` itself)."""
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
        # The kernel's L2-warm operands (unused: this state builds without the L2 warm).
        args += (self._dummy.view(torch.uint8), self._dummy.view(torch.uint8), self._dummy)
        args += (self._fz_ar2,) * 7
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
    """One MoE layer on a:class:`M3MoeState`: `layer(hidden)`. The expert buffers are read in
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

    def __call__(
        self,
        hidden: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        arp: Optional[torch.Tensor] = None,
        b1: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """`hidden`: contiguous bf16 [M, 6144]. `arp` (int64 [8], see:func:`ar_push_desc`): also push the output
        into an all-reduce exchange. `b1`: the state's `b1_image`, written for this `hidden` by the attention
        boundary all-reduce."""
        return self.state.run(self, hidden, out, arp=arp, b1=b1)
