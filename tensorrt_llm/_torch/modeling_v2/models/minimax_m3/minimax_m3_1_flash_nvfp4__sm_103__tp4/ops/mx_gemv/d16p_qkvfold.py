# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TP4 sparse layers' QKV + index MXFP8 GEMV with the NVFP4 index-K producer in its epilogue, in one launch.

Otherwise a TP4 decode sparse layer runs the QKV GEMV (``op.m3_mx_gemv``, split 4, packed bf16 [T, 20 x 128]) and then
the producer (``ops/attention/m3_producer_nvfp4_idxk``: q / k / index norms + RoPE, FP8 q / index-q, NVFP4 K / V and
NVFP4 index-K into the token's cache slot). Here the GEMV's owner epilogue hands every token's packed head to the
producer phase (``d16p_qkvfold_kernel``: the producer fold at split 4 and up to 32 tokens), so
the producer's launch and its wait on the GEMV leave the path.

Exactness: the GEMV config (split, ring, accumulators, A in TMEM, MMA width) is the one ``op._resolve`` gives the same
call, the MMA and the split-K owner reduce are the TP4 kernel's code, and the owners stage the bf16 the packed row
would hold; the producer phase runs the same per-(token, head) warp layout and instruction sequence as the TP4
producer. Outputs: q FP8 [T, 16, 128], index-q FP8 [T, 1, 128] and the token's
cache bytes, bit for bit as the GEMV + producer write them (rows 1..32).

Compiled per (rows' MMA width, PDL) outside capture (``precompile``); ``fold`` declines (returns False, nothing
launched) for anything else.
"""

from __future__ import annotations

import threading
from typing import Dict, Optional

import torch

from . import op as _tp4

PROD_N = 20 * 128  # capacity: fixed: the TP4 packed heads (16 q, k, v, index-q, index-k)
HEADS_Q = 16  # capacity: fixed: the TP4 query heads per rank
MAX_ROWS = 32  # capacity: fixed: the fold's transpose (4 chunks per token on 128 threads) and its 8 slots per rank
PROD_NVFP4_INDEX_K = 2  # the kernel's ``prod`` value with the NVFP4 index-K page store
# Option bits of ``prod`` (each leaves every output bit unchanged): the producer's global loads issued right after
# the grid wait (4), and one cluster exchange of the fp32 partials straight to the token's rank instead of the owner
# reduce + bf16 stage + transpose (8). This target runs both (``OPTS``).
PROD_LOAD_HOIST = 4
PROD_SINGLE_XCHG = 8
# With PROD_SINGLE_XCHG at 17..32 rows: token slots 4..7 of a rank on warps 3, 1, 0, 2 instead of a second pass of
# the four epilogue warps (16).
PROD_WIDE = 16
OPTS = PROD_LOAD_HOIST | PROD_SINGLE_XCHG
NVFP4_INDEX_K_ROW_BYTES = 72
NVFP4_INDEX_K_DATA_TOKEN_STRIDE = 64

_lock = threading.Lock()
_compiled: Dict[tuple, object] = {}
_frozen = [False]
last_uncompiled: Optional[tuple] = None


def _resolve(m: int, n: int, k: int, use_pdl: bool, prod: int):
    """(key, TP4 key) of the fold call, or None: the TP4 GEMV's own resolution of the same plain call (no push, MXFP8
    activation, early trigger), with the producer epilogue on top."""
    if not (1 <= m <= MAX_ROWS and n == PROD_N):
        return None
    resolved = _tp4._resolve(m, n, k, False, True, None, use_pdl, None)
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
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    m: int,
    use_pdl: bool,
    prod: int = PROD_NVFP4_INDEX_K,
    opts: Optional[int] = None,
) -> Optional[tuple]:
    """Compile, without launching, the fold kernel of an M-row call; its key, or None when declined. Outside capture."""
    import cuda.bindings.driver as cuda_driver

    prod = int(prod) | (OPTS if opts is None else int(opts))
    n, k = weight.shape
    resolved = _resolve(m, n, k, use_pdl, prod)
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
    args = _tp4._views(x, xsf, weight, weight_scale, y, False)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    _compile(key, args, m, stream, _tp4._extra_args(dev), _PROD_OFF)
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
    opts: Optional[int] = None,
) -> bool:
    """``m3_producer_nvfp4_idxk(m3_mx_gemv(xq, xsf, weight, weight_scale), ...)`` in one launch, bit for bit: writes
    ``q`` FP8 [T, 16, 128], ``index_q`` FP8 [T, 1, 128] and the tokens' cache slots (NVFP4 K / V + scales, NVFP4
    index-K page [pages, 1, 128, 72] uint8, or FP8 index-K rows [pages, 1, 128, 128]). False (nothing launched) when
    declined."""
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
    ):
        return False
    index_nvfp4 = index_k.dtype == torch.uint8
    if index_nvfp4 and (
        tuple(index_k.shape[1:]) != (1, 128, NVFP4_INDEX_K_ROW_BYTES)
        or index_k.stride(3) != 1
        or index_k.stride(2) != NVFP4_INDEX_K_ROW_BYTES
        or index_k.stride(1) < 128 * NVFP4_INDEX_K_ROW_BYTES
    ):
        return False
    prod = (PROD_NVFP4_INDEX_K if index_nvfp4 else 1) | (OPTS if opts is None else int(opts))
    resolved = _resolve(m, n, k, use_pdl, prod)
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
        NVFP4_INDEX_K_DATA_TOKEN_STRIDE if index_nvfp4 else index_k.stride(2),
        kv_data.stride(0),
        kv_data.stride(1),
        kv_data.stride(3),
        kv_scale.stride(0),
        kv_scale.stride(1),
        kv_data.shape[0],
        float(eps),
    )
    y = torch.empty(0, n, dtype=torch.bfloat16, device=xq.device)
    args = _tp4._views(xq, xsf, weight, weight_scale, y, False)
    extra = _tp4._extra_args(xq.device)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(xq.device).cuda_stream)
    if fn is None:
        fn = _compile(key, args, m, stream, extra, prod_args)
    fn(*args, m, 0, 0, 0, stream, *extra, *prod_args)
    return True


def ready(
    m: int, n: int, k: int, use_pdl: bool, index_nvfp4: bool = True, opts: Optional[int] = None
) -> bool:
    """Whether ``fold`` takes an M-row call of this shape without compiling (its kernel was precompiled)."""
    prod = (PROD_NVFP4_INDEX_K if index_nvfp4 else 1) | (OPTS if opts is None else int(opts))
    resolved = _resolve(m, n, k, use_pdl, prod)
    return resolved is not None and resolved[0] in _compiled
