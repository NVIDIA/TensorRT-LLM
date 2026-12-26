# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sparse layers' QKV + index MXFP8 GEMV with the NVFP4-index-K producer in its epilogue, in one launch.

The QKV GEMV (`op.m3_mx_gemv`, split 4) produces each token's packed row [16 q, k, v, index_q, index_k] x 128 bf16,
and the producer (`ops/attention/m3_producer_nvfp4_idxk`) turns it into q / k / index norms + RoPE, FP8 q and
index-q, NVFP4 K / V and the NVFP4 index-K page in the token's cache slot. Here the GEMV's epilogue runs the producer
(`d16p_qkvfold_kernel` with `d16p_phase_producer`), so the packed row never goes to memory and there is no separate
producer launch.

Exactness: the GEMV config (split, ring, accumulators, A in TMEM, MMA width) is the one `op._resolve` gives the same
call and the MMA is the GEMV kernel's code; each token's split-K partials are summed in rank order from 0 and rounded
to bf16 as the GEMV's row owner does, and the producer phase has the C++ producer's per-(token, head) warp layout and
instruction sequence. Outputs: q FP8 [T, 16, 128], index-q FP8 [T, 1, 128] and the token's cache bytes, bit for bit as
the GEMV + producer write them (rows 1..32).

Compiled per (rows' MMA width, PDL) outside capture (`precompile`); `fold` declines (returns False, nothing
launched) for anything else.
"""

from __future__ import annotations

import threading
from typing import Dict, Optional

import torch

from . import op as _gemv

PROD_N = 20 * 128  # capacity: fixed: the TP4 packed heads (16 q, k, v, index-q, index-k)
HEADS_Q = 16  # capacity: fixed: the TP4 query heads per rank
MAX_ROWS = 32  # capacity: fixed: the fold's transpose (4 chunks per token on 128 threads) and its 8 slots per rank
PROD_NVFP4_INDEX_K = 2  # The kernel's `prod` index-K kind: the NVFP4 index-K page store.
# Option bits of the kernel's `prod`, each leaving every output bit unchanged (see d16p_qkvfold_kernel).
PROD_LOAD_HOIST = 4
PROD_SINGLE_XCHG = 8
OPTS = PROD_LOAD_HOIST | PROD_SINGLE_XCHG
# The `prod` value every fold kernel is compiled with.
PROD = PROD_NVFP4_INDEX_K | OPTS
NVFP4_INDEX_K_ROW_BYTES = 72
NVFP4_INDEX_K_DATA_TOKEN_STRIDE = 64

_lock = threading.Lock()
_compiled: Dict[tuple, object] = {}
_frozen = [False]
last_uncompiled: Optional[tuple] = None


def _resolve(m: int, n: int, k: int, use_pdl: bool, prod: int):
    """(key, GEMV key) of the fold call, or None: the GEMV's own resolution of the same plain call (no push, MXFP8
    activation, early trigger), with the producer epilogue on top."""
    if not (1 <= m <= MAX_ROWS and n == PROD_N):
        return None
    resolved = _gemv._resolve(m, n, k, False, True, None, use_pdl, None)
    if resolved is None:
        return None
    key4, _ = resolved
    (n4, k4, split, ring, trigger_early, contig, timed, nacc, a_tmem, st_async, x_bf16, ar_mode, ar_world, ar_maxt,
     mma_n, pdl) = key4  # fmt: skip
    if split != 4 or not st_async or x_bf16 or ar_mode != 0 or mma_n > 32:
        return None
    return key4 + (False, int(prod)), key4


def _compile(key: tuple, args: tuple, m: int, stream, extra: tuple, prod_args: tuple):
    import cutlass.cute as cute

    from . import d16p_qkvfold_kernel as kernel

    (n, k, split, ring, trigger_early, contig, timed, nacc, a_tmem, st_async, x_bf16, ar_mode, ar_world, ar_maxt,
     mma_n, use_pdl, x_swiglu, prod) = key  # fmt: skip
    with _lock:
        fn = _compiled.get(key)
        if fn is None:
            fn = _compiled[key] = cute.compile(
                kernel.m3_mx_gemv,
                *args,
                m,
                n,
                k,
                split,
                ring,
                trigger_early,
                contig,
                timed,
                nacc,
                a_tmem,
                st_async,
                x_bf16,
                0,
                0,
                0,
                ar_mode,
                ar_world,
                ar_maxt,
                mma_n,
                use_pdl,
                stream,
                *extra,
                False,
                False,
                x_swiglu,
                *prod_args,
                prod,
            )
    return fn


_PROD_OFF = (0,) * 21 + (0.0,)


def serves(rows: int) -> bool:
    return 1 <= rows <= MAX_ROWS


def precompile(
    weight: torch.Tensor, weight_scale: torch.Tensor, m: int, use_pdl: bool
) -> Optional[tuple]:
    """Compile, without launching, the fold kernel of an M-row call; its key, or None when declined. Outside capture."""
    import cuda.bindings.driver as cuda_driver

    n, k = weight.shape
    resolved = _resolve(m, n, k, use_pdl, PROD)
    if resolved is None:
        return None
    key, _ = resolved
    if key in _compiled:
        return key
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("d16p_qkvfold.precompile compiles: call it outside capture")
    dev = weight.device
    x = torch.zeros(m, k, dtype=torch.float8_e4m3fn, device=dev)
    xsf = torch.full((128 * (k // 32),), 127, dtype=torch.uint8, device=dev)
    y = torch.empty(0, n, dtype=torch.bfloat16, device=dev)
    args = _gemv._views(x, xsf, weight, weight_scale, y, False)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    _compile(key, args, m, stream, _gemv._extra_args(dev), _PROD_OFF)
    return key


def freeze(frozen: bool = True) -> None:
    _frozen[0] = bool(frozen)


def fold(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    q: torch.Tensor,
    index_q: torch.Tensor,
    kv_data: torch.Tensor,
    kv_scale: torch.Tensor,
    index_k: torch.Tensor,
    out_cache_loc: torch.Tensor,
    kv_quant_scale: torch.Tensor,
    eps: float,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    index_q_weight: torch.Tensor,
    index_k_weight: torch.Tensor,
    rotary_cos_sin: torch.Tensor,
    position_ids: torch.Tensor,
    use_pdl: bool,
) -> bool:
    """`m3_producer_nvfp4_idxk(m3_mx_gemv(xq, xsf, weight, weight_scale), ...)` in one launch, bit for bit: writes
    `q` FP8 [T, 16, 128], `index_q` FP8 [T, 1, 128] and the tokens' cache slots (NVFP4 K / V + scales and the
    NVFP4 index-K page [pages, 1, 128, 72] uint8). False (nothing launched) when declined, including any other
    index-K layout."""
    global last_uncompiled
    last_uncompiled = None
    import cuda.bindings.driver as cuda_driver

    m, k = xq.shape
    n = weight.shape[0]
    if (
        not serves(m)
        or n != PROD_N
        or weight.shape[1] != k
        or q.shape != (m, HEADS_Q, 128)
        or index_q.shape != (m, 1, 128)
        or not (q.is_contiguous() and index_q.is_contiguous())
        or q.dtype != torch.float8_e4m3fn
        or index_q.dtype != torch.float8_e4m3fn
        or kv_data.dim() != 5
        or kv_scale.dim() != 5
        or index_k.dim() != 4
        or index_k.dtype != torch.uint8
        or tuple(index_k.shape[1:]) != (1, 128, NVFP4_INDEX_K_ROW_BYTES)
        or index_k.stride(3) != 1
        or index_k.stride(2) != NVFP4_INDEX_K_ROW_BYTES
        # Pages addressed by stride(0) must not overlap; the singleton head dimension's stride is never read.
        or (index_k.shape[0] > 1 and index_k.stride(0) < 128 * NVFP4_INDEX_K_ROW_BYTES)
    ):
        return False
    resolved = _resolve(m, n, k, use_pdl, PROD)
    if resolved is None:
        return False
    key, _ = resolved
    fn = _compiled.get(key)
    if fn is None:
        if _frozen[0] or torch.cuda.is_current_stream_capturing():
            last_uncompiled = key
            return False
    tensors = (q, index_q, index_k, kv_data, kv_scale, out_cache_loc, kv_quant_scale, position_ids, rotary_cos_sin,
               q_weight, k_weight, index_q_weight, index_k_weight)  # fmt: skip
    prod_args = (
        *(t.data_ptr() for t in tensors),
        index_k.stride(0),
        NVFP4_INDEX_K_DATA_TOKEN_STRIDE,
        kv_data.stride(0),
        kv_data.stride(1),
        kv_data.stride(3),
        kv_scale.stride(0),
        kv_scale.stride(1),
        kv_data.shape[0],
        float(eps),
    )
    y = torch.empty(0, n, dtype=torch.bfloat16, device=xq.device)
    args = _gemv._views(xq, xsf, weight, weight_scale, y, False)
    extra = _gemv._extra_args(xq.device)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(xq.device).cuda_stream)
    if fn is None:
        fn = _compile(key, args, m, stream, extra, prod_args)
    fn(*args, m, 0, 0, 0, stream, *extra, *prod_args)
    return True


def ready(m: int, n: int, k: int, use_pdl: bool) -> bool:
    """Whether `fold` takes an M-row call of this shape without compiling (its kernel was precompiled)."""
    resolved = _resolve(m, n, k, use_pdl, PROD)
    return resolved is not None and resolved[0] in _compiled
