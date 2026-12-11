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
"""MXFP8 x MXFP8 decode GEMV (tcgen05, block-scaled) at the TP8 per-rank projection shapes.

Compiled on the first call per (N, K, split, ring, early trigger, PDL, push, MMA width), which must happen outside
CUDA-graph capture, or ahead of any call by ``precompile``; once ``freeze`` closes compiles, a call whose kernel is not
compiled declines instead.
"""

from __future__ import annotations

import threading
from typing import Dict, Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm.logger import logger

MAX_TOKENS = 48  # capacity: fixed: the decode kernels' row bound (decode steps)
MMA_WIDTHS = (
    8,
    16,
    32,
    48,
)  # token columns of the compiled MMA; a call uses the smallest that holds M
_SMEM_LIMIT = 220 * 1024  # capacity: fixed: the device's shared-memory limit


def _mma_n(m: int) -> int:
    return next(w for w in MMA_WIDTHS if m <= w)


def _smem_bytes(ring: int, tiles: int, split: int, mma_n: int) -> int:
    return (
        ring * (128 * 128 + 512)
        + tiles * (mma_n * 128 + 512)
        + split * (128 // split) * (mma_n + 4) * 4
        + 1024
    )


_lock = threading.Lock()
_compiled: Dict[tuple, object] = {}

# For the decode indexer's index-Q poll, the producer kernels prefer the maximum shared-memory carveout. A producer CTA
# landing on an idle SM otherwise configures it for its own ~118 KB, and the polling Q8KV4 score kernel's CTAs (~79 KB,
# launched under PDL while the producer runs) then wait on those SMs until the producer CTA exits, so the slowest
# score CTA starts its pages after the producer completes whether or not it polls.
_CARVEOUT_LOGGED: list = []


def _max_carveout(fn) -> None:
    """The maximum shared-memory carveout preference on every kernel of a compiled CuTe DSL function (a launch
    attribute: the kernel's code and results are unchanged)."""
    try:
        from cuda.bindings import driver as cu
        from cuda.bindings import runtime as rt

        lib = fn.library
        err, count = rt.cudaLibraryGetKernelCount(lib)
        if int(err) != 0:
            raise RuntimeError(f"cudaLibraryGetKernelCount: {err}")
        err, kernels = rt.cudaLibraryEnumerateKernels(count, lib)
        if int(err) != 0:
            raise RuntimeError(f"cudaLibraryEnumerateKernels: {err}")
        device = torch.cuda.current_device()
        for kernel in kernels:
            (err,) = cu.cuKernelSetAttribute(
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                100,
                cu.CUkernel(int(kernel)),
                device,
            )
            if int(err) != 0:
                raise RuntimeError(f"cuKernelSetAttribute: {err}")
    except (ImportError, AttributeError, RuntimeError) as err:
        logger.warning(
            f"[M31 mx_gemv] producer max shared-memory carveout not set ({err}); the default carveout runs"
        )
        return
    if not _CARVEOUT_LOGGED:
        _CARVEOUT_LOGGED.append(True)
        logger.info(
            "[M31 mx_gemv] producer GEMV prefers the maximum shared-memory carveout "
            f"({len(kernels)} kernel(s), device {device})"
        )


# (N, K) -> (split, ring[, contig, nacc, a_tmem, st_async]) of the TP8 per-rank projections, tuned for the time
# exposed behind a PDL predecessor. The optional fields default to _CONTIG, _NACC, _A_TMEM, _ST_ASYNC. The sparse-layer
# QKV splits K over 8 CTAs (96 CTAs at 1 token). The split count sets the fp32 association of the K partials, so splits
# 8, 4, 2 and 1 are NOT bitwise equal in general (wide-range block scales show it): an output
# row's bits depend on the split its row count selects (batch invariance holds within a split band only, see
# test_modeling_v2_m3_mx_gemv_split_bands.py).
_CONFIGS: Dict[Tuple[int, int], tuple] = {
    # sparse-layer QKV + index projection
    (1536, 6144): (8, 8),
    # dense-layer QKV
    (1280, 6144): (4, 12),
    # o_proj
    (6144, 1024): (4, 8),
    # dense-layer gate_up
    (3072, 6144): (4, 12),
    # dense-layer down
    (6144, 1536): (2, 12),
}
# Per-token-count configs (N, K, M): at 2 tokens the sparse-layer QKV splits K over 4 CTAs, A operand from shared
# memory.
_CONFIGS_BY_M: Dict[Tuple[int, int, int], tuple] = {
    (1536, 6144, 2): (4, 12, 1, 1, 0, 1),
}
# Above 8 tokens (spec-decode verify rows): the same 4-CTA split for the sparse-layer QKV.
_CONFIGS_WIDE: Dict[Tuple[int, int], tuple] = {
    (1536, 6144): (4, 12, 1, 1, 0, 1),
}

# Defaults of the optional config fields: contiguous k-tile ranges per split rank, one TMEM accumulator, the A
# operand staged in TMEM (when its columns fit), st.async split-K partial exchange.
_CONTIG = True
_NACC = 1
_A_TMEM = True
_ST_ASYNC = True
_ensured = set()


_DUMMY: Dict[torch.device, torch.Tensor] = {}


def _dummy_timers(device) -> torch.Tensor:
    """Placeholder for the kernel's timer buffer, which it only writes when compiled with timers on."""
    t = _DUMMY.get(device)
    if t is None:
        t = _DUMMY[device] = torch.zeros(8, dtype=torch.int64, device=device)
    return t


def _arg(t: torch.Tensor, align: int = 16):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(t.detach(), assumed_align=align).mark_layout_dynamic(leading_dim=t.dim() - 1)


# The owner epilogues of a plain call (m3_mx_gemv_kernel.EPI_*): the gate_up GEMV writing its swigluoai activation, and
# the drafter's q | k | v GEMV running the q / k norm + RoPE + K / V append.
EPI_SWIGLU = 1
EPI_QK_NORM_ROPE = 2
QK_HEAD_DIM = (
    128  # capacity: fixed: the head width of the q / k epilogue (one 128-row tile per head)
)
QK_ROTARY_DIM = 64  # capacity: fixed: its NeoX rotary dims (ranks 0 / 1 of the split-4 cluster)

# #117: the producer epilogue serves the sparse-layer QKV + index projection, 12 packed heads of 128 (8 q, k, v,
# index-q, index-k), one head per split-8 cluster.
PROD_N = 12 * 128  # capacity: fixed: the producer's packed heads
# The kernel's producer arguments on a call without the producer epilogue (20 addresses / strides, pages, eps, then the
# index-K prefetch's page-table row, length and row capacity).
PROD_OFF = (0,) * 21 + (0.0, 0, 0, 0)
# ``prod`` of a producer epilogue that writes the NVFP4 index-K page (m3_mx_gemv_kernel.PROD_NVFP4_INDEX_K); True keeps
# the FP8 index-K rows.
PROD_NVFP4_INDEX_K = 2
# The index-K kind bits of ``prod`` (1 or PROD_NVFP4_INDEX_K); the option bits below sit above them.
PROD_KIND_MASK = 3
# Option bits of the producer epilogue (m3_mx_gemv_kernel.PROD_LOAD_HOIST / PROD_SINGLE_XCHG), OR-ed into ``prod``; both
# leave every output bit unchanged. Read when the first producer kernel resolves.
PROD_LOAD_HOIST = 4
PROD_SINGLE_XCHG = 8
# The kernel's idle warp asks L2 to prefetch the request's index-K pages before its grid wait, so the decode index
# reader that follows reads them from L2.
PROD_IDXK_PREFETCH = 16
_PROD_OPTIONS: list = []
_PROD_OPTIONS_LOGGED: set = set()


def _prod_options() -> int:
    if not _PROD_OPTIONS:
        opts = 0
        opts |= PROD_LOAD_HOIST
        opts |= PROD_SINGLE_XCHG
        opts |= PROD_IDXK_PREFETCH
        _PROD_OPTIONS.append(opts)
    return _PROD_OPTIONS[0]


# Option bits of a GEMV that pushes into a prepushed all-reduce (mode 2: the o_proj, the dense-layer down), OR-ed into
# the push mode of the compile key; each leaves every pushed word and its address unchanged.
# AR_PUSH_EARLY_PARITY (m3_mx_gemv_kernel.AR_PUSH_EARLY_PARITY): the owner lanes load the
# all-reduce's slot parities ahead of the accumulator wait (after the same grid wait) instead of after the split-K
# reduce, one word per token and CTA, shared by shuffle.
AR_PUSH_EARLY_PARITY = 4
_AR_PUSH_OPTIONS: list = []
_AR_PUSH_OPTIONS_LOGGED: set = set()


def _ar_push_options() -> int:
    """The option bits OR-ed into a mode-2 push (0 when off)."""
    if not _AR_PUSH_OPTIONS:
        opts = 0
        opts |= AR_PUSH_EARLY_PARITY
        _AR_PUSH_OPTIONS.append(opts)
    return _AR_PUSH_OPTIONS[0]


# NVFP4 index-K page [pages, 1, 128, 72] uint8: 64 bytes of E2M1 per token row, then the 8 E4M3 scales of each token.
NVFP4_INDEX_K_ROW_BYTES = 72
NVFP4_INDEX_K_DATA_TOKEN_STRIDE = 64


def get_config(n: int, k: int, m: Optional[int] = None) -> Optional[tuple]:
    cfg = _CONFIGS_BY_M.get((n, k, m)) if m is not None else None
    if cfg is None and m is not None and m > 8:
        cfg = _CONFIGS_WIDE.get((n, k))
    cfg = cfg or _CONFIGS.get((n, k))
    # The split-K epilogue gives each of the split CTAs 128 // split rows of a 128-row output tile.
    if cfg is None or n % 128 != 0 or k % 128 != 0 or (k // 128) % cfg[0] != 0 or 128 % cfg[0] != 0:
        return None
    return cfg


def _declines(n: int, k: int, m: int, x_bf16: bool, cfg: tuple) -> bool:
    """Whether a (split, ring, ...) config declines an [M, K] x [N, K]^T call on shape grounds."""
    split = cfg[0]
    if not 0 < m <= MAX_TOKENS or 128 % split != 0 or (k // 128) % split != 0:
        return True
    tiles = k // 128 // split
    mma_n = _mma_n(m)
    # 17..32 rows at K < 1024 decline (an unsplit K below 1024 is slower than the FlashInfer GEMM there); no TP8
    # projection has K < 1024.
    # The in-kernel bf16 -> MXFP8 quantization (x_bf16) costs one 32-element block per thread and round on 128 threads;
    # beyond 8 rounds per CTA, mxfp8_quantize + this GEMV (or the fallback GEMM) is faster.
    if (16 < m <= 32 and k < 1024) or (x_bf16 and tiles * 4 * mma_n > 8 * 128):
        return True
    return _smem_bytes(min(cfg[1], tiles, 2), tiles, split, mma_n) > _SMEM_LIMIT


def serves(n: int, k: int, m: int, x_bf16: bool) -> bool:
    """Whether the GEMV with its default config takes an [M, K] activation (bf16 or MXFP8) against an [N, K] weight."""
    cfg = get_config(n, k, m)
    return cfg is not None and not _declines(n, k, m, x_bf16, cfg)


def _resolve(
    m: int,
    n: int,
    k: int,
    x_bf16: bool,
    trigger_early: bool,
    cfg: Optional[tuple],
    use_pdl: Optional[bool],
    ar: Optional[tuple],
    x_swiglu: bool = False,
    prod=False,
    epi: int = 0,
) -> Optional[tuple]:
    """The compile key of an [M, K] x [N, K]^T call and its runtime push words, or None when the call is declined.

    ``ar`` is the push tuple of ``_run``; only its (world, bucket tokens, mode) enter the key, the addresses and the
    rank are runtime arguments."""
    cfg = cfg or get_config(n, k, m)
    if cfg is None or _declines(n, k, m, x_bf16, cfg):
        return None
    split, ring = cfg[0], cfg[1]
    contig = bool(cfg[2]) if len(cfg) > 2 else True
    nacc = int(cfg[3]) if len(cfg) > 3 else _NACC
    a_tmem = bool(cfg[4]) if len(cfg) > 4 else True
    st_async = bool(cfg[5]) if len(cfg) > 5 else True
    if prod and not (
        n == PROD_N
        and split == 8
        and m <= split
        and st_async
        and not x_bf16
        and not x_swiglu
        and ar is None
    ):
        # The producer epilogue: the sparse QKV + index projection (one 128-row packed head per cluster of 8), at most
        # one token per cluster rank, the st.async exchange, MXFP8 input, no all-reduce push.
        return None
    if epi and not (
        not prod
        and not x_swiglu
        and ar is None
        and _mma_n(m) == 8
        and (split == 4 or (epi == EPI_SWIGLU and split == 2))
    ):
        # The owner epilogues (EPI_SWIGLU / EPI_QK_NORM_ROPE) need whole-warp owner blocks at 8 token columns.
        return None
    if prod and _prod_options():
        # PROD_IDXK_PREFETCH comes with the call (m3_mx_gemv_producer sets it when it has the page-table row).
        prod = int(prod) | (_prod_options() & ~PROD_IDXK_PREFETCH)
    ring = min(ring, k // 128 // split)
    tiles = k // 128 // split
    mma_n = _mma_n(m)
    while ring > 2 and _smem_bytes(ring, tiles, split, mma_n) > _SMEM_LIMIT:
        ring -= 1
    if a_tmem:
        from .m3_mx_gemv_kernel import tmem_cols

        if tmem_cols(ring, nacc, True, tiles, mma_n) > 512:
            a_tmem = False
    # ar = (multicast workspace address, flags address, rank, world, bucket tokens, mode): push the output rows into
    # the next m3_mc_allreduce call's exchange slots (mode 2 also defers the dependents' launch until after the push).
    ar_ws, ar_flags, ar_rank, ar_mode, ar_world, ar_maxt = 0, 0, 0, 0, 1, 8
    if ar is not None and split <= 4 and n % 2 == 0:
        ar_ws, ar_flags, ar_rank, ar_world, ar_maxt, ar_mode = ar
        if ar_mode == 2:
            trigger_early = False
            ar_mode |= _ar_push_options()
    if use_pdl is None:
        use_pdl = get_env_enable_pdl()
    # The kernel's ``timed`` flag (per-CTA milestone timers) is always off.
    key = (
        n,
        k,
        split,
        ring,
        trigger_early,
        contig,
        False,
        nacc,
        a_tmem,
        st_async,
        x_bf16,
        ar_mode,
        ar_world,
        ar_maxt,
        mma_n,
        use_pdl,
        x_swiglu,
        prod,
        epi,
    )
    return key, (ar_ws, ar_flags, ar_rank)


def _compile(
    key: tuple, args: tuple, m: int, runtime_ar: tuple, stream, extra: tuple, prod_args: tuple
):
    """cute.compile the kernel of ``key`` (see ``_resolve``) on these argument views; cached."""
    import cutlass.cute as cute

    from . import m3_mx_gemv_kernel as kernel

    (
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
        ar_mode,
        ar_world,
        ar_maxt,
        mma_n,
        use_pdl,
        x_swiglu,
        prod,
        epi,
    ) = key
    ar_ws, ar_flags, ar_rank = runtime_ar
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
                ar_ws,
                ar_flags,
                ar_rank,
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
                epi,
            )
            if prod:
                _max_carveout(fn)
            if (
                ar_mode & AR_PUSH_EARLY_PARITY
                and AR_PUSH_EARLY_PARITY not in _AR_PUSH_OPTIONS_LOGGED
            ):
                _AR_PUSH_OPTIONS_LOGGED.add(AR_PUSH_EARLY_PARITY)
                logger.info(
                    "[M31 mx_gemv] AR_PUSH_EARLY_PARITY: pushing GEMV compiled with the all-reduce slot parities "
                    f"loaded by the owner lanes ahead of the accumulator wait (n={n}, k={k}, split={split}, m={m})"
                )
            opts = int(prod) & (PROD_LOAD_HOIST | PROD_SINGLE_XCHG) if prod else 0
            if opts and opts not in _PROD_OPTIONS_LOGGED:
                _PROD_OPTIONS_LOGGED.add(opts)
                names = [n for b, n in ((PROD_LOAD_HOIST, "S1_LOAD_HOIST"), (PROD_SINGLE_XCHG, "S1_SINGLE_XCHG"))
                         if opts & b]  # fmt: skip
                logger.info(
                    f"[M31 mx_gemv] {' + '.join(names)}: QKV producer epilogue compiled with "
                    f"{'early producer loads' if opts & PROD_LOAD_HOIST else ''}"
                    f"{' and ' if opts == (PROD_LOAD_HOIST | PROD_SINGLE_XCHG) else ''}"
                    f"{'one partial exchange to the token rank' if opts & PROD_SINGLE_XCHG else ''} (m={m})"
                )
            if (
                prod
                and int(prod) & PROD_IDXK_PREFETCH
                and PROD_IDXK_PREFETCH not in _PROD_OPTIONS_LOGGED
            ):
                _PROD_OPTIONS_LOGGED.add(PROD_IDXK_PREFETCH)
                logger.info(
                    "[M31 mx_gemv] S1_IDXK_PREFETCH: QKV producer epilogue compiled with the index-K L2 prefetch "
                    f"(warp 3 prefetches the request's NVFP4 index-K pages before the grid wait; m={m})"
                )
    return fn


def _views(
    x: torch.Tensor,
    xsf: Optional[torch.Tensor],
    weight,
    weight_scale,
    y,
    x_bf16: bool,
    x_swiglu: bool = False,
) -> tuple:
    # x_swiglu: x is [M, 2K] (gate | up); the GEMV's K is half its width.
    k = x.shape[1] // 2 if x_swiglu else x.shape[1]
    if x_bf16:
        x_bytes = x.view(torch.uint8)
        xsf = _placeholder_scales(k, x.device)
        x_words = x.view(torch.int32)
    else:
        x_bytes = x.view(torch.uint8)
        x_words = _placeholder_words(x.device)
    return (
        _arg(weight.view(torch.uint8)),
        _arg(weight_scale.view(torch.uint8).reshape(-1)),
        _arg(x_bytes),
        _arg(xsf.view(torch.uint8).reshape(-1)),
        _arg(y.view(-1) if y.numel() else _placeholder_words(x.device).view(torch.bfloat16)),
        _arg(x_words.reshape(-1)),
        _arg(_dummy_timers(x.device)),
    )


def _run(
    x: torch.Tensor,
    xsf: Optional[torch.Tensor],
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_bf16: bool,
    trigger_early: bool,
    cfg: Optional[tuple],
    use_pdl: Optional[bool],
    ar: Optional[tuple] = None,
    x_swiglu: bool = False,
    prod_args: Optional[tuple] = None,
    prod_mode=True,
    epi: int = 0,
    epi_args: Optional[tuple] = None,
) -> Optional[torch.Tensor]:
    global last_pushed, last_uncompiled
    last_pushed = False
    last_uncompiled = None
    import cuda.bindings.driver as cuda_driver

    m, k = x.shape
    if x_swiglu:
        k //= 2
    n = weight.shape[0]
    if weight.shape[1] != k:
        return None
    prod = prod_mode if prod_args is not None else False
    resolved = _resolve(m, n, k, x_bf16, trigger_early, cfg, use_pdl, ar, x_swiglu, prod, epi)
    if resolved is None:
        return None
    key, runtime_ar = resolved
    if not prod:
        # EPI_QK_NORM_ROPE's operands ride the producer slots.
        prod_args = epi_args if epi_args is not None else PROD_OFF
    fn = _compiled.get(key)
    if fn is None:
        if _frozen[0]:
            # Compiles are closed (the model built every kernel it dispatches to before warmup): decline, the caller
            # reports the miss.
            last_uncompiled = key
            return None
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "m3_mx_gemv must run once per shape outside CUDA-graph capture first"
            )
    # prod: no packed row is stored (the producer epilogue consumes it); y is the placeholder.
    # EPI_SWIGLU: y is the activation [M, N / 2].
    y = torch.empty(
        0 if prod else m, n // 2 if epi == EPI_SWIGLU else n, dtype=torch.bfloat16, device=x.device
    )
    args = _views(x, xsf, weight, weight_scale, y, x_bf16, x_swiglu)
    extra = _extra_args(x.device)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    if fn is None:
        fn = _compile(key, args, m, runtime_ar, stream, extra, prod_args)
    ar_ws, ar_flags, ar_rank = runtime_ar
    fn(*args, m, ar_ws, ar_flags, ar_rank, stream, *extra, *prod_args)
    last_pushed = key[11] > 0
    return y


def precompile(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    m: int,
    x_bf16: bool,
    use_pdl: Optional[bool] = None,
    ar: Optional[Tuple[int, int, int]] = None,
    x_swiglu: bool = False,
    prod=False,
    trigger_early: bool = True,
    epi: int = 0,
) -> Optional[tuple]:
    """Compile, without launching, the kernel an M-row call against ``weight`` takes; returns its key, or None when
    such a call is declined. ``trigger_early`` is part of the key (the early PDL release is a compile-time choice).
    ``prod``: True for the producer epilogue, PROD_NVFP4_INDEX_K for its NVFP4 index-K variant.
    ``ar`` = (world, bucket tokens, mode) of a pushing call (its addresses and rank are
    runtime arguments, so none is needed here). Runs outside capture, even while compiles are frozen."""
    import cuda.bindings.driver as cuda_driver

    n, k = weight.shape
    push = None if ar is None else (0, 0, 0, *ar)
    # prod: the producer epilogue needs the split-8 cluster; the TP8 table's default (N, K) config is split 8 at every
    # row count. The plain GEMV takes split 4 at 2 rows, which is not bitwise split 8 (see _CONFIGS).
    resolved = _resolve(
        m,
        n,
        k,
        x_bf16,
        trigger_early,
        get_config(n, k) if prod else None,
        use_pdl,
        push,
        x_swiglu,
        prod,
        epi,
    )
    if resolved is None:
        return None
    if (
        prod
        and (int(prod) & PROD_KIND_MASK) == PROD_NVFP4_INDEX_K
        and not (int(prod) & PROD_IDXK_PREFETCH)
        and _prod_options() & PROD_IDXK_PREFETCH
    ):
        # The variant m3_mx_gemv_producer takes when it has the page-table row (compiles may be frozen by then).
        precompile(
            weight,
            weight_scale,
            m,
            x_bf16,
            use_pdl,
            ar,
            x_swiglu,
            int(prod) | PROD_IDXK_PREFETCH,
            trigger_early,
        )
    key, runtime_ar = resolved
    if key in _compiled:
        return key
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("m3_mx_gemv.precompile allocates and compiles: call it outside capture")
    dev = weight.device
    x = torch.zeros(
        m,
        2 * k if x_swiglu else k,
        dtype=torch.bfloat16 if x_bf16 else torch.float8_e4m3fn,
        device=dev,
    )
    xsf = None if x_bf16 else torch.full((128 * (k // 32),), 127, dtype=torch.uint8, device=dev)
    y = torch.empty(m, n, dtype=torch.bfloat16, device=dev)
    args = _views(x, xsf, weight, weight_scale, y, x_bf16, x_swiglu)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    _compile(key, args, m, runtime_ar, stream, _extra_args(dev), PROD_OFF)
    return key


def freeze(frozen: bool = True) -> None:
    """Close (or reopen) compiles: while frozen, a call whose kernel is not compiled yet declines (returns None and
    sets ``last_uncompiled``) instead of compiling. ``precompile`` and ``ensure_compiled`` still compile."""
    _frozen[0] = bool(frozen)


def frozen() -> bool:
    return _frozen[0]


def is_compiled(key: tuple) -> bool:
    return key in _compiled


def _extra_args(device) -> tuple:
    """Placeholder arguments of the kernel's draft-input prologue and RoPE / KV epilogue (compiled off)."""
    i32 = _placeholder_words(device)
    f32 = i32.view(torch.float32)
    u8 = i32.view(torch.uint8)
    d = (_arg(i32), _arg(i32), _arg(i32), _arg(i32), _arg(f32), 0, _arg(i32), _arg(i32), 0)
    r = (_arg(f32), _arg(i32), _arg(i32), _arg(u8), _arg(u8), _arg(f32), _arg(i32))
    return d + r


def m3_mx_gemv(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    trigger_early: bool = True,
    cfg: Optional[tuple] = None,
    use_pdl: Optional[bool] = None,
    ar: Optional[tuple] = None,
) -> Optional[torch.Tensor]:
    """``xq`` E4M3 [M <= 8, K] with ``xsf`` its 128x4-swizzled UE8M0 scales; ``weight`` E4M3 [N, K] with
    ``weight_scale`` swizzled. Returns bf16 [M, N], or None when the shape is not served."""
    return _run(xq, xsf, weight, weight_scale, False, trigger_early, cfg, use_pdl, ar)


def m3_mx_gemv_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    trigger_early: bool = True,
    cfg: Optional[tuple] = None,
    use_pdl: Optional[bool] = None,
    ar: Optional[tuple] = None,
) -> Optional[torch.Tensor]:
    """The same GEMV for a bf16 ``x`` [M <= 8, K] (contiguous), quantized to MXFP8 inside the kernel exactly as
    torch.ops.trtllm.mxfp8_quantize(x, True) does."""
    if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous() or x.data_ptr() % 16 != 0:
        return None
    return _run(x, None, weight, weight_scale, True, trigger_early, cfg, use_pdl, ar)


def m3_mx_gemv_swiglu(
    gate_up: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    trigger_early: bool = True,
    cfg: Optional[tuple] = None,
    use_pdl: Optional[bool] = None,
    ar: Optional[tuple] = None,
) -> Optional[torch.Tensor]:
    """``m3_mx_gemv_bf16(swiglu(gate_up), ...)`` in one launch: ``gate_up`` bf16 [M <= 8, 2K] (contiguous, gate then
    up) is activated in the kernel's quantize prologue with the swigluoai arithmetic of the Triton silu_and_mul kernel
    (alpha 1.702, limit 7, the (up + 1) offset; bit for bit), then quantized as the bf16 path does."""
    if (
        gate_up.dtype != torch.bfloat16
        or gate_up.dim() != 2
        or not gate_up.is_contiguous()
        or gate_up.data_ptr() % 16 != 0
        or gate_up.shape[1] % 2 != 0
    ):
        return None
    return _run(gate_up, None, weight, weight_scale, True, trigger_early, cfg, use_pdl, ar, True)


def swiglu_row_order(n: int, device=None) -> torch.Tensor:
    """The row order of a [gate (N / 2) | up (N / 2)] weight for ``m3_mx_gemv_bf16_swiglu``: row 32 b + l is gate row
    16 b + l for l < 16 and up row N / 2 + 16 b + l - 16 otherwise, so each 32-row owner block of the GEMV holds 16
    features' gate and up rows."""
    r = torch.arange(n, device=device)
    b, lane = r // 32, r % 32
    return torch.where(lane < 16, 16 * b + lane, n // 2 + 16 * b + lane - 16)


def m3_mx_gemv_bf16_swiglu(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    trigger_early: bool = True,
    cfg: Optional[tuple] = None,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    """``silu_and_mul(m3_mx_gemv_bf16(x, W), swiglu_alpha=1.702, swiglu_beta=1, swiglu_limit=7)`` in one launch, bit
    for bit: ``weight`` / ``weight_scale`` are W's E4M3 rows and their (swizzled) scales in ``swiglu_row_order``; the
    owner epilogue rounds the gate and up rows to bf16 and writes the activation [M, N / 2] (the gate_up rows are not
    stored). None when the shape is not served (M <= 8 at split 2 or 4)."""
    if (
        x.dtype != torch.bfloat16
        or x.dim() != 2
        or not x.is_contiguous()
        or x.data_ptr() % 16 != 0
        or weight.shape[0] % 64 != 0
    ):
        return None
    return _run(x, None, weight, weight_scale, True, trigger_early, cfg, use_pdl, epi=EPI_SWIGLU)


def m3_mx_gemv_bf16_qk_norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    append: Optional[tuple] = None,
    trigger_early: bool = True,
    use_pdl: Optional[bool] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """``m3_mx_gemv_bf16(x, W)`` = qkv [M, q_size + 2 kv_size] and, from its bf16 rows in the same launch, the q / k
    RMSNorm + NeoX RoPE (rotary dims 64, cos | sin rows ``cos_sin`` fp32 [P, 64]) of
    catalog/spec_decode/dspark_qk_norm_rope (bit for bit): returns (qkv, q [M, q_size], k [M, kv_size]). ``append`` =
    (paged cache bf16 [pages, 2, NKV, PS, 128], batch indices, positions, kv_indices, kv_indptr; int32) also writes
    each row's k and v where qk_norm_rope_append does. None (nothing launched) when the call is not served."""
    m = x.shape[0] if x.dim() == 2 else 0
    hd = QK_HEAD_DIM
    if (
        x.dtype != torch.bfloat16
        or x.dim() != 2
        or not x.is_contiguous()
        or x.data_ptr() % 16 != 0
        or q_size % hd != 0
        or kv_size % hd != 0
        or weight.shape[0] != q_size + 2 * kv_size
        or positions.dtype != torch.int32
        or positions.dim() != 1
        or positions.shape[0] != m
        or not positions.is_contiguous()
        or cos_sin.dtype != torch.float32
        or cos_sin.dim() != 2
        or cos_sin.shape[1] != QK_ROTARY_DIM
        or cos_sin.stride(1) != 1
        or any(
            w.dtype != torch.bfloat16 or w.shape != (hd,) or not w.is_contiguous()
            for w in (q_weight, k_weight)
        )
    ):
        return None
    if append is not None:
        cache, bidx, apos, kvi, kvp = append
        if (
            cache.dtype != torch.bfloat16
            or cache.dim() != 5
            or not cache.is_contiguous()
            or cache.shape[1] != 2
            or cache.shape[2] != kv_size // hd
            or cache.shape[4] != hd
            or any(
                t.dtype != torch.int32 or t.dim() != 1 or not t.is_contiguous()
                for t in (bidx, apos, kvi, kvp)
            )
            or bidx.shape[0] != m
            or apos.shape[0] != m
        ):
            return None
    q = torch.empty(m, q_size, dtype=torch.bfloat16, device=x.device)
    k = torch.empty(m, kv_size, dtype=torch.bfloat16, device=x.device)
    ptr = lambda t: t.data_ptr()  # noqa: E731
    # Without an append the epilogue still reads (and discards) the page tables: point them at zeros.
    # The trailing three are the producer's index-K prefetch slots (table row, length, capacity), unused here.
    zeros = ptr(_placeholder_words(x.device))
    epi_args = (
        ptr(q),
        ptr(k),
        ptr(append[0]) if append is not None else 0,
        *((ptr(t) for t in append[1:]) if append is not None else (zeros, zeros, zeros, zeros)),
        ptr(positions),
        ptr(cos_sin),
        ptr(q_weight),
        ptr(k_weight),
        0,
        0,
        cos_sin.stride(0),
        append[0].stride(0) if append is not None else 0,
        append[0].shape[3] if append is not None else 1,
        q_size // hd,
        kv_size // hd,
        1 if append is not None else 0,
        0,
        0,
        float(eps),
        0,
        0,
        0,
    )
    qkv = _run(
        x,
        None,
        weight,
        weight_scale,
        True,
        trigger_early,
        None,
        use_pdl,
        epi=EPI_QK_NORM_ROPE,
        epi_args=epi_args,
    )
    if qkv is None:
        return None
    return qkv, q, k


def m3_mx_gemv_producer(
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
    trigger_early: bool = True,
    use_pdl: Optional[bool] = None,
    idxk_prefetch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> bool:
    """#117: ``m3_producer(m3_mx_gemv(xq, xsf, weight, weight_scale), ...)`` in one launch, bit for bit: the QKV +
    index GEMV of the sparse layer (``weight`` [12 x 128, K]) whose owner epilogue hands each token's packed head to
    the producer phase (``m3_layer.phase_producer.producer_head``). Writes ``q`` FP8 [T, 8, 128] and ``index_q`` FP8
    [T, 1, 128] and the token's cache slot (NVFP4 K / V + scales, FP8 index-K) exactly as the producer does; the
    caches and tensors are those ``minimax_m3_producer_pw`` takes (kv_data [pages, 2, 1, 128, 64] u8, kv_scale [pages,
    2, 1, 128, 8] u8, index_k [pages, 1, 128, 128] e4m3). Returns False (nothing launched) when the call is declined.

    index_k may instead be the NVFP4 index-K page [pages, 1, 128, 72] uint8: the epilogue
    then writes it as ``minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert`` does (E2M1 rows at a 64-byte token stride,
    their E4M3 scales from byte 128 * 64 of the page), bit for bit; everything else is unchanged.

    ``idxk_prefetch`` = (the request's int32 page-table row [max_pages], its int32 length [1] including this step's
    tokens), for a single-request step over the NVFP4 index-K page: the kernel also asks L2 to prefetch that request's
    index-K pages before its grid wait (no output changes). Ignored otherwise.
    """
    m = xq.shape[0]
    if (
        m > 8
        or weight.shape[0] != PROD_N
        or q.shape != (m, 8, 128)
        or index_q.shape != (m, 1, 128)
        or not (q.is_contiguous() and index_q.is_contiguous())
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
    tensors = (
        q,
        index_q,
        index_k,
        kv_data,
        kv_scale,
        out_cache_loc,
        kv_quant_scale,
        position_ids,
        rotary_cos_sin,
        q_weight,
        k_weight,
        index_q_weight,
        index_k_weight,
    )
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
    prod_mode = PROD_NVFP4_INDEX_K if index_nvfp4 else True
    pf = _idxk_prefetch_args(index_k, idxk_prefetch) if index_nvfp4 else None
    if pf is None:
        prod_args = prod_args + (0, 0, 0)
    else:
        prod_args = prod_args + pf
        prod_mode = PROD_NVFP4_INDEX_K | PROD_IDXK_PREFETCH
    out = _run(
        xq,
        xsf,
        weight,
        weight_scale,
        False,
        trigger_early,
        get_config(weight.shape[0], weight.shape[1]),  # split 8 at every row count (see precompile)
        use_pdl,
        None,
        False,
        prod_args,
        prod_mode,
    )
    if out is not None and pf is not None and not _IDXK_PREFETCH_LOGGED:
        _IDXK_PREFETCH_LOGGED.append(True)
        logger.info(
            "[M31 mx_gemv] S1_IDXK_PREFETCH: the QKV producer GEMV prefetches the request's NVFP4 index-K pages into "
            f"L2 before its grid wait (rows={m}, page-table row of {pf[2]} pages)"
        )
    return out is not None


_IDXK_PREFETCH_LOGGED: list = []


def _idxk_prefetch_args(index_k: torch.Tensor, rows) -> Optional[tuple]:
    """(page-table row address, length address, row capacity) of m3_mx_gemv_producer's ``idxk_prefetch``, or None
    (no prefetch) when the switch is off, nothing was passed, or the layout is not the one the kernel prefetches."""
    if rows is None or not (_prod_options() & PROD_IDXK_PREFETCH):
        return None
    table, lens = rows
    if (
        table.dtype != torch.int32
        or lens.dtype != torch.int32
        or table.dim() != 1
        or not table.is_contiguous()
        or lens.numel() < 1
        or table.device != index_k.device
        or lens.device != index_k.device
        # cp.async.bulk.prefetch: 16-byte aligned pages.
        or index_k.data_ptr() % 16 != 0
        or index_k.stride(0) % 16 != 0
    ):
        return None
    return (table.data_ptr(), lens.data_ptr(), int(table.shape[0]))


_PLACEHOLDERS: Dict[tuple, torch.Tensor] = {}
# Whether the last call pushed its output into an all-reduce (see _run's ``ar``).
last_pushed = False
# The key of the last call declined because compiles are frozen and its kernel was not compiled (see ``freeze``).
last_uncompiled: Optional[tuple] = None
_frozen = [False]


def _placeholder_scales(k: int, device) -> torch.Tensor:
    key = ("sf", k, device)
    t = _PLACEHOLDERS.get(key)
    if t is None:
        t = _PLACEHOLDERS[key] = torch.zeros(k // 128 * 512, dtype=torch.uint8, device=device)
    return t


def _placeholder_words(device) -> torch.Tensor:
    key = ("w", device)
    t = _PLACEHOLDERS.get(key)
    if t is None:
        t = _PLACEHOLDERS[key] = torch.zeros(16, dtype=torch.int32, device=device)
    return t


def ensure_compiled(weight: torch.Tensor, weight_scale: torch.Tensor, use_pdl: bool) -> None:
    """Compiles the kernel of this weight's shape outside capture (a one-token dummy call)."""
    if (
        weight.dim() != 2
        or weight.dtype != torch.float8_e4m3fn
        or get_config(*weight.shape) is None
    ):
        return
    n, k = weight.shape
    if (n, k, use_pdl) in _ensured:
        return
    _ensured.add((n, k, use_pdl))
    xq = torch.zeros(1, k, dtype=torch.float8_e4m3fn, device=weight.device)
    xsf = torch.full((128 * (k // 32),), 127, dtype=torch.uint8, device=weight.device)
    m3_mx_gemv(xq, xsf, weight, weight_scale, use_pdl=use_pdl)
    for width in MMA_WIDTHS[1:]:
        m3_mx_gemv(
            torch.zeros(width, k, dtype=torch.float8_e4m3fn, device=weight.device),
            xsf,
            weight,
            weight_scale,
            use_pdl=use_pdl,
        )
    m3_mx_gemv_bf16(
        torch.zeros(1, k, dtype=torch.bfloat16, device=weight.device),
        weight,
        weight_scale,
        use_pdl=use_pdl,
    )
