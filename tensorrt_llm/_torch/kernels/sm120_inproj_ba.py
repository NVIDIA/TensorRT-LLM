# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM120 small-N BF16 projection ``y[M, N] = x[M, K] @ W[N, K].T`` (Triton, one launch, CUDA-graph safe).

cuBLAS runs this shape (M <= 64, N 24..4128, K 5120) with a 32-thread-per-CTA WMMA kernel (~60 us). Here K is split
over ``splits`` CTAs; each accumulates an FP32 partial with mma.sync (bf16 in, fp32 acc). The last CTA to finish
(per output block device-scope counter, reset by itself) sums the partials in fixed split order (deterministic) and writes BF16.
Not bit-identical to cuBLAS: only the FP32 summation order differs (error against an FP64 reference is no larger than cuBLAS's).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

MAX_ROWS = 64
_BLOCK_K = 128
_WS: dict = {}


@triton.jit
def _ba_kernel(x_ptr, w_ptr, y_ptr, ws_ptr, cnt_ptr, M, N, K, K_PER_SPLIT, SPLITS: tl.constexpr,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    s = tl.program_id(0)
    nb = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N
    k0 = s * K_PER_SPLIT
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kk in range(0, K_PER_SPLIT, BLOCK_K):
        k = k0 + kk + offs_k
        xt = tl.load(x_ptr + offs_m[:, None] * K + k[None, :], mask=m_mask[:, None], other=0.0)
        wt = tl.load(w_ptr + offs_n[None, :] * K + k[:, None], mask=n_mask[None, :], other=0.0)
        acc = tl.dot(xt, wt, acc)
    tile = nb * SPLITS * BLOCK_M * BLOCK_N
    p_ptr = ws_ptr + tile + s * BLOCK_M * BLOCK_N + offs_m[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    tl.store(p_ptr, acc)
    tl.debug_barrier()  # all threads' partial stores precede the single arrival below
    old = tl.atomic_add(cnt_ptr + nb, 1, sem="acq_rel", scope="gpu")
    if old == SPLITS - 1:
        tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        base = ws_ptr + tile + offs_m[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
        for i in tl.static_range(SPLITS):
            tot += tl.load(base + i * BLOCK_M * BLOCK_N, cache_modifier=".cg")
        tl.store(y_ptr + offs_m[:, None] * N + offs_n[None, :], tot.to(tl.bfloat16),
                 mask=m_mask[:, None] & n_mask[None, :])
        tl.store(cnt_ptr + nb, 0)


# (block_n, splits, block_k, num_warps, num_stages); tuned on RTX PRO 4500 (SM120), K = 5120
_CFG = {"small": (32, 40, 64, 4, 3), "large": (32, 2, 128, 4, 4)}


def _cfg(n: int):
    return _CFG["small"] if n <= 128 else _CFG["large"]


def check_hardware(device=None) -> None:
    """Raise unless the device is SM120 (capability is cached, not queried per call)."""
    from tensorrt_llm._torch.sm120_decode_gate import device_capability
    cap = device_capability(device)
    if cap != (12, 0):
        raise RuntimeError(f"linear_attention_config.sm120_ba_kernel needs SM120, found {cap}")


def check_weight(w: torch.Tensor) -> None:
    """Raise if a b/a projection weight cannot use the kernel at all (the row count M <= 64 is per call)."""
    _, splits, bk, _, _ = _cfg(w.shape[0])
    if w.dtype != torch.bfloat16 or w.dim() != 2 or not w.is_contiguous() or w.shape[1] % (splits * bk) != 0:
        raise RuntimeError(
            "linear_attention_config.sm120_ba_kernel needs a contiguous bf16 projection weight with "
            f"K divisible by {splits * bk}, found dtype={w.dtype} shape={tuple(w.shape)}")


def supports(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Per-call row-count fallback to cuBLAS (M > 64); hardware and weight were checked at construction."""
    if not (x.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.dim() == 2 and w.dim() == 2
            and x.shape[1] == w.shape[1] and x.is_contiguous() and w.is_contiguous()
            and 1 <= x.shape[0] <= MAX_ROWS):
        return False
    _, splits, bk, _, _ = _cfg(w.shape[0])
    return x.shape[1] % (splits * bk) == 0


def _workspace(dev, nblocks, splits, bm, bn):
    key = (dev, nblocks, splits, bm, bn)
    ws = _WS.get(key)
    if ws is None:  # counters must start at 0; the last CTA of a block resets its counter
        ws = (torch.empty(nblocks * splits * bm * bn, dtype=torch.float32, device=dev),
              torch.zeros(nblocks, dtype=torch.int32, device=dev))
        _WS[key] = ws
    return ws


def prepare(w: torch.Tensor) -> None:
    """Allocate the workspaces for every row bucket outside CUDA graph capture."""
    bn, splits = _cfg(w.shape[0])[:2]
    for bm in (16, 32, 64):
        _workspace(w.device, triton.cdiv(w.shape[0], bn), splits, bm, bn)


def proj(x: torch.Tensor, w: torch.Tensor, cfg=None) -> torch.Tensor:
    m, k = x.shape
    n = w.shape[0]
    bn, splits, bk, nw, ns = cfg or _cfg(n)
    bm = max(16, triton.next_power_of_2(m))
    nblocks = triton.cdiv(n, bn)
    ws, cnt = _workspace(x.device, nblocks, splits, bm, bn)
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _ba_kernel[(splits, nblocks)](x, w, y, ws, cnt, m, n, k, k // splits, SPLITS=splits,
                                  BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=ns)
    return y
