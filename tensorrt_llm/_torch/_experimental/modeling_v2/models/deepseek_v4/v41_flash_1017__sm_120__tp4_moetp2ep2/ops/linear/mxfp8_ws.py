# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persistent warp-specialized dense MXFP8 GEMM at prefill M (native op czie_mxfp8_ws_mm, csrc/czieMxfp8Ws*).

Port of cz-inference-engine landing 430 (idea 761; main 217fcdc4): kernels/mxfp8_ws.py (mm / mm_multi) and the
fast_ops.py dispatch (MXFP8_WS_ARMS, _ws_arm, _mm_ws) at the shipped setting DSV41_MXFP8_WS=1 (a constant here).

out[M, N] BF16 = xq[M, K] E4M3 (flat 128x4-swizzled 1x32 UE8M0 scales: TRT-LLM's mxfp8_quantize(x, True)) @ w[N, K]^T
E4M3 with its RAW [N/32, K/32] UE8M0 block scales (weights.raw32_from_swizzled). BM 128 x BN 128 x BK 128, 3-stage TMA
ring, persistent grid of one CTA per SM, m16 sub-tiles past M skipped. Per element one FP32 chain in ascending K = 32
block-scaled MMAs, then BF16 RNE: the chain of FlashInfer mm_mxfp8's CUTLASS / b12x arms (czie job 5171: torch.equal
the CUTLASS arm at every row below; job 5224: on == off at M 2047..2113, 1024, 128, 32 for every site). Numerics
class: exact against those arms (an autotuned cuDNN pick is the same products in another K order: reordered).

Where it wins (czie S0 job 5171, real TP4-rank weights L2-cold, us served CUTLASS arm -> ws, M 2048 | 2079):
  full wq_b (32768, 1280)  266.2 -> 269.0 | 279.9 -> 263.9     sh w1 / w3 (2304, 5120)  88.1 -> 85.3 | 89.4 -> 85.3
  wq_a (1280, 5120)         47.8 -> 44.7  |  48.5 -> 45.1      engram wkv (25600, 6144) 897 -> 893  |  963 -> 935
  wo_b (5120, 2048) and sh w2 (5120, 2304) lose (not served). The gains come from the partial last M tile (skipped m16
  sub-tiles at M % 128 != 0) and persistence; at M = 2048 exactly full wq_b / engram wkv are flat, so those rows start
  at 2049. czie measured nothing outside M 2048..2112 (its burst-DP own-row M: 8192 / 4 + riders / 4).

In this target only engram wkv reaches a listed signature: TensorRT-LLM's prefill runs it replicated at the step's
token count (`EngramFp8Projection` [25600, 6144], native MXFP8; M 2049..2112 = one 2k prompt chunk + decode riders).
TRT-LLM's wq_b is this rank's 8192 rows, wq_a is fused with wkv (1792, 5120) and the shared expert is an FP8 128x128
block-scale GatedMLP, so the other rows are kept (same shapes as czie's) but no TRT-LLM call site reaches them.

Persistent GPU memory: 0 (tensor maps are host structs passed by value). The caller's raw scales: N*K/1024 bytes
(engram wkv: 150 KiB per Engram layer). Never under CUDA-graph capture (prefill M is never captured; checked).
"""

from __future__ import annotations

import torch

from . import mm_arms as _arms

BM = 128
# (BN, BK, STAGES, EPI) instantiations; EPI = TMA-store epilogue through a swizzled smem staging tile
CONFIGS = ((128, 128, 3, 0), (128, 64, 4, 1), (128, 128, 2, 1), (256, 128, 2, 0))
ON = True  # engine DSV41_MXFP8_WS=1 (shipped); False = every call returns None (the caller's GEMM)
WS_CFG = (128, 128, 3, 0)  # the served (BN, BK, STAGES, EPI)
# (N, K) -> ((m_lo, m_hi, cfg), ...): engine MXFP8_WS_ARMS (landing 430), each range's ends measured (S0 above)
MXFP8_WS_ARMS: dict[tuple, tuple] = {
    (32768, 1280): ((2049, 2112, WS_CFG),),  # full wq_b of a burst-DP step (2048 itself: +1.0%, CUTLASS t5 kept)
    (2304, 5120): ((2048, 2112, WS_CFG),),  # engine shared w1 / w3
    (1280, 5120): ((2048, 2112, WS_CFG),),  # wq_a
    (25600, 6144): ((2049, 2112, WS_CFG),),  # engram wkv (2048: -0.5%, inside noise: kept on the existing GEMM)
}
STATS = {"served": 0, "fallback": 0}  # engine MXFP8_WS_STATS

_OP = "czie_mxfp8_ws_mm"
_available = None
_MEMO: dict[tuple, tuple | None] = {}


def _ops():
    from ...native import native_ops

    return native_ops


def available() -> bool:
    """Whether the target library carries czie_mxfp8_ws_mm (a library built before csrc/czieMxfp8Ws* does not)."""
    global _available
    if _available is None:
        try:
            _available = hasattr(_ops(), _OP)
        except Exception:  # noqa: BLE001  (library not built / not loadable: the caller's GEMM serves)
            _available = False
    return _available


def arm(m: int, n: int, k: int):
    """The served (BN, BK, STAGES, EPI) for (M, N, K), or None (a static function of the shape: same on every rank)."""
    key = (m, n, k)
    if key not in _MEMO:
        cfg = None
        for lo, hi, c in MXFP8_WS_ARMS.get((n, k), ()):
            if lo <= m <= hi:
                cfg = c
                break
        _MEMO[key] = cfg
    # engine _ws_arm: only with DSV41_MM_TACTICS=fixed and DSV41_PREFILL_ARMS on (both shipped; mm_arms' constants)
    return _MEMO[key] if ON and _arms.MM_TACTICS_FIXED and _arms.PREFILL_ARMS_ON else None


def _u8(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def mm_multi(probs, bn: int = 128, bk: int = 128, stages: int = 3, epi: int = 0, ctas: int = 0) -> list:
    """probs: [(xq [M, K], xs_swz flat, w [N, K], s [N/32, K/32], out [M, N] BF16 or None)] -> outs, one launch."""
    xs_, ss_, ws_, sc_, os_ = [], [], [], [], []
    for xq, xs, w, s, out in probs:
        if out is None:
            out = torch.empty((xq.shape[0], w.shape[0]), device=xq.device, dtype=torch.bfloat16)
        xs_.append(_u8(xq))
        ss_.append(_u8(xs).reshape(-1))
        ws_.append(_u8(w))
        sc_.append(_u8(s))
        os_.append(out)
    _ops().czie_mxfp8_ws_mm(xs_, ss_, ws_, sc_, os_, int(bn), int(bk), int(stages), int(epi), int(ctas))
    return os_


def mm(xq, xs_swz, w, s, out=None, bn: int = 128, bk: int = 128, stages: int = 3, epi: int = 0, ctas: int = 0):
    """xq [M, K] E4M3 @ w [N, K]^T -> BF16 [M, N] (out: an [M, N] BF16 view to write, any row stride)."""
    return mm_multi([(xq, xs_swz, w, s, out)], bn, bk, stages, epi, ctas)[0]


def mm_served(xq: torch.Tensor, xs_swz: torch.Tensor, w: torch.Tensor, s_raw: torch.Tensor) -> torch.Tensor | None:
    """engine _mm_ws: mxfp8_ws at an MXFP8_WS_ARMS signature (-> BF16 [M, N]), or None (the caller's dispatch)."""
    if xq.dim() != 2 or w.dim() != 2:
        return None
    m, n, k = int(xq.shape[0]), int(w.shape[0]), int(xq.shape[1])
    cfg = arm(m, n, k)
    if cfg is None:
        return None
    if (
        not available()
        or w.shape[1] != k
        or tuple(s_raw.shape) != (n // 32, k // 32)
        or xq.stride(1) != 1
        or w.stride(1) != 1
        or torch.cuda.is_current_stream_capturing()
    ):
        STATS["fallback"] += 1
        return None
    bn, bk, st, epi = cfg
    out = mm(xq, xs_swz, w, s_raw, bn=bn, bk=bk, stages=st, epi=epi)
    STATS["served"] += 1
    return out
