# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""SWA_OTC: the concurrent cluster-free bddf tail of the TEP8 OT band (O2 on 46 requests + bddf on the rest). (codespell:ignore)

OT (``MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5_O2__TAIL=1``) runs the bddf tail AFTER O2: bddf's 4-CTA clusters cannot be placed (codespell:ignore)
on the SMs O2's co-resident 4-clusters leave free, so the tail runs serially after O2.
``swa_t5_otc`` is the served bddf source (``swa_t5_kernel.SRC``) with anchored edits that remove
the cluster, so the tail grid lands on those free SMs while O2 runs:

- 1-CTA launch, grid (4, 2, tail requests); each CTA preps the q rows of all 8 tokens itself (the same prep8c / E4M3 statements per
  row) instead of 2 tokens + a DSMEM multicast;
- the partitions' row maxima and the pre-weighted merge shares go through a global workspace (release adds on per-(request, head)
  counters that grow by a fixed amount per launch; acquire loads before use) instead of st.async / bulk copies into peer SMEM; the
  owner adds the 4 CTAs' shares in CTA order 0..3 as bddf does: every rounding point is bddf's, so the result is BITWISE vs bddf;
- v2 (early tail): O2 runs as the o2otc build (served O2 SRC + 2 non-arithmetic edits: ``launch_dependents`` at entry, and a
  release store of a workspace flag once its ``griddepcontrol.wait`` returned). The tail is placed as soon as every O2 CTA runs
  (all 46 clusters are placed first), runs its prologue (block table, cached K / V, masks) under the QKV tail, and its prep warps
  acquire the flag instead of a dependency wait (the last tail CTA resets it). The q / k / v / gate reads are ld.global.cg (L2).
  A ``griddepcontrol.wait`` before exit makes the tail complete only after O2, so the next kernel's PDL wait covers both.
  (v1 = O2 unchanged, the tail launched after O2's wait: the prologue stays exposed.)

Knob (swa_block): ``MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5_O2__OTC=1`` with ``..._O2__TAIL=1``; band max ``..._O2__OTC_MAX`` (default 49).
"""

from __future__ import annotations

import hashlib
import math
import os

import torch

from .. import spin_timeout as _spin_timeout
from . import swa_t5_kernel as _t5k

KNOB = "MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5_O2__OTC"
ENABLED = os.environ.get(KNOB, "") == "1"
OTC_MAX = int(os.environ.get(KNOB + "_MAX", "49") or 49)
KERNEL = "swa_t5_otc"
GMAX = 64  # (tail request, KV head) groups the workspace holds: 32 tail requests

_HELPERS = r"""// ---- SWA_OTC: global-memory exchange helpers (the cluster-free tail)
#define OTC_GMAX 64
#define OTC_CNT 32                                   // u32 counters per group (one 128-B line): [0] maxima, [8 + o] shares of owner o
#define OTC_FLAG (OTC_GMAX * OTC_CNT)                // u32: O2 (o2otc build) stores 1 once its dependency wait returned (QKV done)
#define OTC_DONE ((OTC_GMAX + 1) * OTC_CNT)         // u32: tail CTAs past the flag (the last one resets flag and count)
#define OTC_NCNT ((OTC_GMAX + 2) * OTC_CNT)
__device__ __forceinline__ void otc_red(unsigned* p, unsigned v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned otc_acq(const unsigned* p) {
  unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
// wait for the end of this launch's epoch of `per` arrivals (per | 2^32; every launch adds exactly `per`; the caller's CTA has
// arrived before this call, so the first read lies in (base, base + per])
__device__ __forceinline__ void otc_wait(const unsigned* p, unsigned per) {
  unsigned v = otc_acq(p);
  const unsigned target = ((v - 1u) / per) * per + per;
  while ((int)(v - target) < 0) v = otc_acq(p);
}
__device__ __forceinline__ uint4 ldcg_u4(const void* p) {
  uint4 r; asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ float ldcg_f(const float* p) { float r; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p) : "memory"); return r; }
__device__ __forceinline__ float2 ldcg_f2(const float* p) {
  float2 r; asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(r.x), "=f"(r.y) : "l"(p) : "memory"); return r;
}
__device__ __forceinline__ void stcg_f4(float* p, float a, float b, float c, float d) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

"""

EDITS = (
    # header
    (
        "// swa_t5: the TEP8 sliding-window decode block",
        "// swa_t5_otc (SWA_OTC): swa_t5 bddf without the cluster (global-memory maxima / share exchange), the concurrent OT tail.\n"  # codespell:ignore
        "// swa_t5: the TEP8 sliding-window decode block",
    ),
    # helpers before the kernel
    (
        "// The QKV projection's output (q, k, v and the gate view) is written by the PDL predecessor",
        _HELPERS
        + "// The QKV projection's output (q, k, v and the gate view) is written by the PDL predecessor",
    ),
    ("swa_t5(const u16* qkv,", "swa_t5_otc(const u16* qkv,"),
    # workspace views (tbuf carries the workspace)
    (
        "  (void)tbuf;\n",
        "  const int grp = req * 2 + h;  // (tail request, KV head) group: req < OTC_GMAX / 2 (host-checked)\n"
        "  unsigned* const xcnt = reinterpret_cast<unsigned*>(tbuf) + grp * OTC_CNT;\n"
        "  float* const xmx = reinterpret_cast<float*>(tbuf) + OTC_NCNT;                            // [grp][8 partitions][64 rows]\n"
        "  float* const xsh = xmx + OTC_GMAX * NPART * 64;                                          // [grp][owner][src][16][ROWF]\n",
    ),
    # attention warps: no dependency wait (nothing they read comes from the predecessors)
    (
        '    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");\n    asm volatile("barrier.cluster.wait.acquire.aligned;"',
        '    asm volatile("barrier.cluster.wait.acquire.aligned;"',
    ),
    # maxima: to the global workspace, one release add per writing thread (32 per CTA, 128 per group and launch)
    (
        "#pragma unroll\n        for (int d = 1; d < CL; ++d) {\n          const u32 dc = (rank + d) & (CL - 1);\n"
        "          st_async_u4(mapa(off, dc), mrow, m1, m2, m3, mapa(sm32(smem + MAXBAR_OFF), dc));\n        }\n",
        "        (void)off;\n"
        "        stcg_f4(xmx + ((long long)grp * NPART + 2 * rank + pp) * 64 + 16 * sp + lane, mrow, m1, m2, m3);\n"
        "        otc_red(xcnt, 1u);\n",
    ),
    (
        "      mbar_wait0(sm32(smem + MAXBAR_OFF));\n      const float* mb8 = reinterpret_cast<const float*>(smem + MAXB_OFF) + row;\n",
        "      otc_wait(xcnt, 4u * 32u);  // (after quadbar: this row block's writers have arrived)\n"
        "      const float* mb8 = xmx + (long long)grp * NPART * 64 + row;\n",
    ),
    (
        "        if ((s >> 1) != rank) mmax = fmaxf(mmax, mb8[s * 64]);",
        "        if ((s >> 1) != rank) mmax = fmaxf(mmax, ldcg_f(mb8 + s * 64));",
    ),
    # merge shares: remote row blocks to the global workspace, one release add per (block, owner); the owner adds its own
    (
        "    if (sp != rank && 2 * sp < M) {  // warp-uniform\n"
        '      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the staged rows are read by the bulk copy\n'
        '      asm volatile("bar.sync %0, 128;" :: "r"(quadbar) : "memory");  // row block sp is staged\n'
        "      if (pp == 0 && cg == 0 && lane == 0) {\n"
        "        mbar_wait0(sm32(smem + KFREE_OFF));  // the peers' K regions are free\n"
        "        const u32 src = sm32(smem + SV_OFF + 16 * sp * ROWF * 4);\n"
        "        const u32 dst = mapa(sm32(smem + RECV_OFF + rank * 16 * ROWF * 4), sp), mb = mapa(sm32(smem + BAR_OFF), sp);\n"
        '        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n'
        '                     :: "r"(dst), "r"(src), "r"(16 * ROWF * 4), "r"(mb) : "memory");\n'
        '        asm volatile("cp.async.bulk.commit_group;" ::: "memory");\n'
        "      }\n"
        "    }\n",
        "    if (sp != rank && 2 * sp < M) {  // warp-uniform\n"
        "      {\n"
        "        float* gs = xsh + (((long long)grp * CL + sp) * CL + rank) * 16 * ROWF + (row & 15) * ROWF;\n"
        "        stcg_f4(gs + cb, o[0], o[1], o[2], o[3]);\n"
        "        stcg_f4(gs + cb + 4, o[4], o[5], o[6], o[7]);\n"
        "        if (pp == 0 && cg == 0 && hh == 0) stcg_f4(gs + 64, den, 0.f, 0.f, 0.f);\n"
        "      }\n"
        '      asm volatile("bar.sync %0, 128;" :: "r"(quadbar) : "memory");  // row block sp is written\n'
        "      if (pp == 0 && cg == 0 && lane == 0) {\n"
        "        __threadfence();\n"
        "        otc_red(xcnt + 8 + sp, 1u);\n"
        "      }\n"
        "    } else if (sp == rank && pp == 0 && cg == 0 && lane == 0) {\n"
        "      otc_red(xcnt + 8 + rank, 1u);  // the owner's own arrival (4 per owner and launch)\n"
        "    }\n",
    ),
    (
        "      mbar_wait0(sm32(smem + BAR_OFF));\n\n      const float* recv = reinterpret_cast<const float*>(smem + RECV_OFF);\n",
        "      otc_wait(xcnt + 8 + rank, 4u);  // (after bar 6: this CTA's own arrival is in)\n\n"
        "      const float* recv = xsh + ((long long)grp * CL + rank) * CL * 16 * ROWF;\n",
    ),
    (
        "        const float* part = c == rank ? reinterpret_cast<const float*>(smem + SV_OFF) + (rank * 16 + rr) * ROWF\n"
        "                                      : recv + (c * 16 + rr) * ROWF;\n"
        "        den = f_add(den, part[64]);\n"
        "        const float2 o2 = *reinterpret_cast<const float2*>(part + 2 * lane);\n",
        "        float pd; float2 o2;\n"
        "        if (c == rank) {\n"
        "          const float* part = reinterpret_cast<const float*>(smem + SV_OFF) + (rank * 16 + rr) * ROWF;\n"
        "          pd = part[64];\n"
        "          o2 = *reinterpret_cast<const float2*>(part + 2 * lane);\n"
        "        } else {\n"
        "          const float* part = recv + (c * 16 + rr) * ROWF;\n"
        "          pd = ldcg_f(part + 64);\n"
        "          o2 = ldcg_f2(part + 2 * lane);\n"
        "        }\n"
        "        den = f_add(den, pd);\n",
    ),
    # prep warps: q of all 8 tokens per CTA (4 passes of the same statements), no dependency wait, L2 reads of the projection
    (
        "    const int qtok = 2 * rank + (r >> 3), head = r & 7, t = u >> 3;\n",
        "    const int head = r & 7, t = u >> 3;\n",
    ),
    (
        "    const int pos_q = qtok < M ? (int)LDP(positions + req * M + qtok) : 0;\n",
        "    int pos_qa[4];\n#pragma unroll\n    for (int tp = 0; tp < 4; ++tp) pos_qa[tp] = (int)LDP(positions + req * M + 2 * tp + (r >> 3));\n",
    ),
    (
        "    float4 cq = make_float4(0.f, 0.f, 0.f, 0.f), sq = cq, ck = cq, sk4 = cq;\n    if (rope) {\n"
        "      const float* rq = cos_sin + (long long)pos_q * 64 + qt * 8 + 4 * j;\n"
        "      cq = LDP(reinterpret_cast<const float4*>(rq)); sq = LDP(reinterpret_cast<const float4*>(rq + 32));\n",
        "    float4 ck = make_float4(0.f, 0.f, 0.f, 0.f), sk4 = ck, cqa[4], sqa[4];\n"
        "#pragma unroll\n    for (int tp = 0; tp < 4; ++tp) cqa[tp] = sqa[tp] = ck;\n    if (rope) {\n"
        "#pragma unroll\n      for (int tp = 0; tp < 4; ++tp) {\n"
        "        const float* rq = cos_sin + (long long)pos_qa[tp] * 64 + qt * 8 + 4 * j;\n"
        "        cqa[tp] = LDP(reinterpret_cast<const float4*>(rq)); sqa[tp] = LDP(reinterpret_cast<const float4*>(rq + 32));\n"
        "      }\n",
    ),
    (
        '    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");\n    // the merge rows\' gate',
        "    // OTC: no dependency wait; O2 (o2otc build, triggered at entry) stores the flag once its own wait returned\n"
        "    if (u == 0) {\n"
        "      unsigned* const fl = reinterpret_cast<unsigned*>(tbuf) + OTC_FLAG;\n"
        "      while (otc_acq(fl) == 0u) { }\n"
        "      const unsigned nct = gridDim.x * gridDim.y * gridDim.z;\n"
        "      if (atomicAdd(reinterpret_cast<unsigned*>(tbuf) + OTC_DONE, 1u) == nct - 1u) {\n"
        "        reinterpret_cast<volatile unsigned*>(tbuf)[OTC_DONE] = 0u;\n"
        "        reinterpret_cast<volatile unsigned*>(tbuf)[OTC_FLAG] = 0u;\n"
        "      }\n"
        "    }\n"
        '    asm volatile("bar.sync 12, 128;" ::: "memory");  // the projection is complete for every prep thread (.cg reads)\n'
        "    // the merge rows' gate",
    ),
    (
        "      gv4 = *reinterpret_cast<const uint4*>(gate + (long long)(req * M + gmt) * gate_tok_stride +\n"
        "                                            (long long)(h * GQ + ((u >> 3) & 7)) * gate_head_stride + 8 * (u & 7));\n",
        "      gv4 = ldcg_u4(gate + (long long)(req * M + gmt) * gate_tok_stride +\n"
        "                    (long long)(h * GQ + ((u >> 3) & 7)) * gate_head_stride + 8 * (u & 7));\n",
    ),
    (
        "    uint4 qv = make_uint4(0u, 0u, 0u, 0u), kv4 = qv, vv4 = qv;\n"
        "    if (qtok < M) qv = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + qtok) * qkv_stride + (long long)(h * GQ + head) * q_stride + qt * 16 + 8 * j);\n",
        "    uint4 qva[4], kv4 = make_uint4(0u, 0u, 0u, 0u), vv4 = kv4;\n"
        "#pragma unroll\n    for (int tp = 0; tp < 4; ++tp)\n"
        "      qva[tp] = ldcg_u4(qkv + (long long)(req * M + 2 * tp + (r >> 3)) * qkv_stride + (long long)(h * GQ + head) * q_stride + qt * 16 + 8 * j);\n",
    ),
    (
        "      kv4 = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + t) * qkv_stride + k_col0 + h * D + qt * 16 + 8 * j);\n"
        "      vv4 = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + t) * qkv_stride + v_col0 + h * D + qt * 16 + 8 * j);\n",
        "      kv4 = ldcg_u4(qkv + (long long)(req * M + t) * qkv_stride + k_col0 + h * D + qt * 16 + 8 * j);\n"
        "      vv4 = ldcg_u4(qkv + (long long)(req * M + t) * qkv_stride + v_col0 + h * D + qt * 16 + 8 * j);\n",
    ),
    (
        "    if (qtok < M) {\n      float x[8], y[8];\n      unpack8(qv, x);\n      prep8c(x, y, prep_eps, q_scale, cq, sq, rope);\n",
        "#pragma unroll\n    for (int tp = 0; tp < 4; ++tp) {\n      const int qtok = 2 * tp + (r >> 3);\n      float x[8], y[8];\n"
        "      unpack8(qva[tp], x);\n      prep8c(x, y, prep_eps, q_scale, cqa[tp], sqa[tp], rope);\n",
    ),
    (
        "#pragma unroll\n        for (int c = 0; c < CL; ++c) st_async_q4(mapa(dst, c), q8[0], q8[1], p0, p1, mapa(qbar, c));\n",
        "        st_async_q4(mapa(dst, 0), q8[0], q8[1], p0, p1, mapa(qbar, 0));  // own CTA (cluster of 1)\n",
    ),
    # no peer K regions to free
    (
        "    if (u == 64) {\n"
        "      // (an idle prep thread) both QKs have read K: the K region may now receive the peers' partials\n"
        "      mbar_wait0(sm32(smem + MMABAR_OFF));\n"
        "      mbar_wait0(sm32(smem + MMABAR_OFF + 8));\n"
        "#pragma unroll\n"
        "      for (int d = 1; d < CL; ++d)\n"
        '        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"\n'
        '                     :: "r"(mapa(sm32(smem + KFREE_OFF), (rank + d) & (CL - 1))) : "memory");\n'
        "    }\n",
        "",
    ),
    # complete only after O2 (the PDL primary): the next kernel's dependency wait then covers both
    (
        "      umma_commit(sm32(smem + PVBAR_OFF + 8 * pipp));\n    }\n  }\n}\n",
        "      umma_commit(sm32(smem + PVBAR_OFF + 8 * pipp));\n    }\n  }\n"
        '  if (tid == 0) asm volatile("griddepcontrol.wait;" ::: "memory");  // OTC: exit after O2 completes\n}\n',
    ),
)


O2_EDITS = (
    ("swa_t5(const u16* qkv,", "swa_t5_o2otc(const u16* qkv,"),
    (
        "  (void)tbuf;\n#ifdef TSTAMP\n",
        "  (void)tbuf;\n"
        '  if (pdl && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // OTC: the tail launches now\n'
        "#ifdef TSTAMP\n",
    ),
    (
        '        if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");\n        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n',
        '        if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "        if (tid == 0 && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && tbuf)  // OTC: QKV is complete\n"
        '          asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(tbuf), "r"(1u) : "memory");\n'
        '        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n',
    ),
)


def derive_o2otc_source(o2_src: str) -> str:
    t = o2_src
    for old, new in O2_EDITS:
        if t.count(old) != 1:
            raise RuntimeError(
                f"swa_t5_otc O2: edit anchor not found exactly once ({t.count(old)}): {old[:80]!r}"
            )
        t = t.replace(old, new)
    return t


def derive_otc_source(orig: str) -> str:
    t = orig
    for old, new in EDITS:
        if t.count(old) != 1:
            raise RuntimeError(
                f"swa_t5_otc: edit anchor not found exactly once ({t.count(old)}): {old[:80]!r}"
            )
        t = t.replace(old, new)
    for bad in (
        "mapa(off, dc)",
        "KFREE_OFF), (rank",
        'griddepcontrol.wait;" ::: "memory");\n    asm volatile("barrier.cluster',
    ):
        if bad in t:
            raise RuntimeError(f"swa_t5_otc: leftover cluster statement {bad!r}")
    return t


SRC_OTC = derive_otc_source(_t5k.SRC)
SRC_OTC_MD5 = hashlib.md5(SRC_OTC.encode(), usedforsecurity=False).hexdigest()

_GT = 'unsigned long long otc_t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(otc_t));'
#: The tail's two flag waits and their bounded forms (ops/spin_timeout.py): the timer is read only once a wait has
#: polled without success; a wait longer than the bound traps.
_WAITS = (
    (
        "  while ((int)(v - target) < 0) v = otc_acq(p);\n",
        "  if ((int)(v - target) < 0) {\n    "
        + _GT
        + "\n    const unsigned long long otc_t0 = otc_t;\n"
        "    while ((int)(v - target) < 0) {\n      v = otc_acq(p);\n      " + _GT + "\n"
        "      if (otc_t - otc_t0 > OTC_SPIN_TIMEOUT_NS) __trap();\n    }\n  }\n",
    ),
    (
        "      while (otc_acq(fl) == 0u) { }\n",
        "      if (otc_acq(fl) == 0u) {\n        "
        + _GT
        + "\n        const unsigned long long otc_t0 = otc_t;\n"
        "        while (otc_acq(fl) == 0u) {\n          " + _GT + "\n"
        "          if (otc_t - otc_t0 > OTC_SPIN_TIMEOUT_NS) __trap();\n        }\n      }\n",
    ),
)


def bounded_source(src: str, timeout_ns: int) -> str:
    """``src`` with its flag waits bounded by ``timeout_ns`` (> 0); ``src`` itself when 0 (the served text)."""
    if timeout_ns <= 0:
        return src
    t = src
    for old, new in _WAITS:
        if t.count(old) != 1:
            raise RuntimeError(
                f"swa_t5_otc: wait anchor not found exactly once ({t.count(old)}): {old!r}"
            )
        t = t.replace(old, new.replace("OTC_SPIN_TIMEOUT_NS", f"{int(timeout_ns)}ull"))
    return t


FLAG_U32 = GMAX * 32  # = OTC_FLAG
#: (index, spin bound) -> (function, module, regs, local bytes, workspace tensor, cubin md5 prefix, ...); the bound
#: (ops/spin_timeout.py) is read when the tail is built, so it keys the build.
_FN = {}


def otc_function(device: torch.device):
    """The compiled tail + its workspace on ``device`` (compiled on the first eager call); None inside a capture before that."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    spin_ns = _spin_timeout.SPIN_TIMEOUT_NS
    fn = _FN.get((index, spin_ns))
    if fn is not None:
        return fn
    if torch.cuda.is_current_stream_capturing():
        return None
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    if tuple(torch.cuda.get_device_capability(index)) != (10, 7):
        raise RuntimeError("swa_t5_otc is built for sm_107a only")
    check = _t5k._check
    src = bounded_source(SRC_OTC, spin_ns)
    prog = check(nvrtc.nvrtcCreateProgram(src.encode(), b"swa_t5_otc.cu", 0, [], []))
    opts = [f"--gpu-architecture={_t5k.ARCH}".encode(), b"-std=c++17", b"-default-device"]
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    n = check(nvrtc.nvrtcGetProgramLogSize(prog))
    lg = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, lg)
    if int(r[0]) != 0:
        raise RuntimeError("swa_t5_otc NVRTC compile failed:\n" + lg.decode(errors="replace"))
    n = check(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * n
    check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    md5 = hashlib.md5(cubin, usedforsecurity=False).hexdigest()[:8]
    with torch.cuda.device(index):
        mod = check(cu.cuModuleLoadData(cubin))
        f = check(cu.cuModuleGetFunction(mod, KERNEL.encode()))
        check(
            cu.cuFuncSetAttribute(
                f,
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                _t5k.SMEM_BYTES,
            )
        )
        nfl = (GMAX + 2) * 32 + GMAX * 8 * 64 + GMAX * 4 * 4 * 16 * 68
        ws = torch.zeros(nfl, dtype=torch.float32, device=torch.device("cuda", index))
    regs = int(check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f)))
    lmem = int(
        check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f))
    )
    bps = int(check(cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(f, _t5k.NTHR, _t5k.SMEM_BYTES)))
    if bps != 1:
        raise RuntimeError(
            f"swa_t5_otc: {bps} CTAs per SM at {_t5k.SMEM_BYTES} B SMEM (needs exactly 1)"
        )
    from . import swa_t5_o2 as _o2

    src2 = derive_o2otc_source(_o2.SRC_O2)
    prog = check(nvrtc.nvrtcCreateProgram(src2.encode(), b"swa_t5_o2otc.cu", 0, [], []))
    opts = [
        f"--gpu-architecture={_t5k.ARCH}".encode(),
        b"-std=c++17",
        b"-default-device",
        b"-DHKV=2",
    ]
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    n = check(nvrtc.nvrtcGetProgramLogSize(prog))
    lg = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, lg)
    if int(r[0]) != 0:
        raise RuntimeError("swa_t5_o2otc NVRTC compile failed:\n" + lg.decode(errors="replace"))
    n = check(nvrtc.nvrtcGetCUBINSize(prog))
    cub2 = b" " * n
    check(nvrtc.nvrtcGetCUBIN(prog, cub2))
    md52 = hashlib.md5(cub2, usedforsecurity=False).hexdigest()[:8]
    with torch.cuda.device(index):
        mod2 = check(cu.cuModuleLoadData(cub2))
        f2 = check(cu.cuModuleGetFunction(mod2, b"swa_t5_o2otc"))
        check(
            cu.cuFuncSetAttribute(
                f2,
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                _o2.SMEM_BYTES,
            )
        )
    regs2 = int(
        check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f2))
    )
    _FN[(index, spin_ns)] = (f, mod, regs, lmem, ws, md5, f2, mod2, regs2, md52)
    _t5k._log(
        f"[musespark_open] swa_block OTC: swa_t5_otc compiled for {_t5k.ARCH} on device {index} (regs {regs}, local "
        f"{lmem} B, smem {_t5k.SMEM_BYTES} B, 1-CTA clusters, src {SRC_OTC_MD5[:8]}, cubin {md5}; O2 o2otc build regs {regs2} "
        f"cubin {md52}; band 47-{OTC_MAX}){f'; spin bound {spin_ns} ns' if spin_ns else ''}"
    )
    return _FN[(index, spin_ns)]


def launch(
    fn,
    qkv,
    kv_pool,
    bt,
    seq_lens,
    kv_scale,
    cos_sin,
    positions,
    prep_eps,
    q_scale,
    gate,
    gate_eps,
    out,
    enable_pdl,
):
    """The tail on the current stream right after O2 (graph capturable): bddf's argument list, grid (4, 2, tail requests), no
    cluster; ``enable_pdl`` must be the O2 launch's (with it the tail overlaps O2, without it it runs after O2: same bits)."""
    from cuda.bindings import driver as cu

    reqs = seq_lens.numel()
    if not 0 < reqs <= GMAX // 2:
        raise ValueError(f"swa_t5_otc: {reqs} tail requests (1..{GMAX // 2})")
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = _t5k.CLUSTER, _t5k.GRID_Y, reqs
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = _t5k.NTHR, 1, 1
    cfg.sharedMemBytes = _t5k.SMEM_BYTES
    cfg.hStream = cu.CUstream(torch.cuda.current_stream(qkv.device).cuda_stream)
    # an explicit 1 x 1 x 1 cluster: the bddf statements kept on the own CTA (st.async / mapa / barrier.cluster) need a cluster
    # launch; a 1-CTA cluster places like a plain CTA (any free SM)
    a1 = cu.CUlaunchAttribute()
    a1.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    a1.value.clusterDim.x, a1.value.clusterDim.y, a1.value.clusterDim.z = 1, 1, 1
    attrs = [a1]
    if enable_pdl:
        a2 = cu.CUlaunchAttribute()
        a2.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        a2.value.programmaticStreamSerializationAllowed = 1
        attrs.append(a2)
    cfg.attrs = attrs
    cfg.numAttrs = len(attrs)
    H = _t5k.HEAD_DIM
    args = (
        qkv.data_ptr(),
        qkv.stride(0),
        kv_pool.data_ptr(),
        bt.data_ptr(),
        bt.stride(0),
        bt.stride(1),
        seq_lens.data_ptr(),
        kv_scale.data_ptr(),
        cos_sin.data_ptr(),
        positions.data_ptr(),
        float(prep_eps),
        float(q_scale),
        math.log2(math.e) / 8.0,
        out.data_ptr(),
        out.stride(0),
        gate.data_ptr(),
        gate.stride(0),
        gate.stride(1),
        float(gate_eps),
        _t5k.ROWS,
        2 * H,
        2 * _t5k.Q_HEADS * H,
        2 * _t5k.Q_HEADS * H + _t5k.KV_HEADS * H,
        1,
        int(bool(enable_pdl)),
        fn[4].data_ptr(),
    )
    _t5k._check(cu.cuLaunchKernelEx(cfg, fn[0], (args, _t5k._TYPES), 0))
    return out


def launch_o2(
    fn,
    qkv,
    kv_pool,
    bt,
    seq_lens,
    kv_scale,
    cos_sin,
    positions,
    prep_eps,
    q_scale,
    gate,
    gate_eps,
    out,
    enable_pdl,
):
    """O2 HKV 2 for an OTC step (the o2otc build: triggers its dependents at entry and stores the tail's QKV-done flag): swa_t5_o2
    ``launch``'s argument list, grid (4, 1, requests), 4-CTA clusters; BITWISE to the served O2 (no arithmetic edit)."""
    from cuda.bindings import driver as cu

    from . import swa_t5_o2 as _o2

    H = _t5k.HEAD_DIM
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = _o2.CLUSTER, 1, seq_lens.numel()
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = _o2.NTHR, 1, 1
    cfg.sharedMemBytes = _o2.SMEM_BYTES
    cfg.hStream = cu.CUstream(torch.cuda.current_stream(qkv.device).cuda_stream)
    a1 = cu.CUlaunchAttribute()
    a1.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    a1.value.clusterDim.x, a1.value.clusterDim.y, a1.value.clusterDim.z = _o2.CLUSTER, 1, 1
    attrs = [a1]
    if enable_pdl:
        a2 = cu.CUlaunchAttribute()
        a2.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        a2.value.programmaticStreamSerializationAllowed = 1
        attrs.append(a2)
    cfg.attrs = attrs
    cfg.numAttrs = len(attrs)
    hq = _t5k.Q_HEADS
    flag = fn[4].data_ptr() + 4 * FLAG_U32
    args = (
        qkv.data_ptr(),
        qkv.stride(0),
        kv_pool.data_ptr(),
        bt.data_ptr(),
        bt.stride(0),
        bt.stride(1),
        seq_lens.data_ptr(),
        kv_scale.data_ptr(),
        cos_sin.data_ptr(),
        positions.data_ptr(),
        float(prep_eps),
        float(q_scale),
        math.log2(math.e) / 8.0,
        out.data_ptr(),
        out.stride(0),
        gate.data_ptr(),
        gate.stride(0),
        gate.stride(1),
        float(gate_eps),
        _t5k.ROWS,
        2 * H,
        2 * hq * H,
        2 * hq * H + _t5k.KV_HEADS * H,
        1,
        int(bool(enable_pdl)),
        flag,
    )
    _t5k._check(cu.cuLaunchKernelEx(cfg, fn[6], (args, _t5k._TYPES), 0))
    return out


__all__ = [
    "launch_o2",
    "ENABLED",
    "KNOB",
    "OTC_MAX",
    "SRC_OTC",
    "SRC_OTC_MD5",
    "derive_otc_source",
    "launch",
    "otc_function",
]
