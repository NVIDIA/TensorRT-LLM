# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host side of the DEP attention region's full-attention decode (``dep_mk_attn``).

One call (``decode``) of a DEP rank's decode step over all 16 KV heads, on the rank's own
operands: the token-order E4M3 query ``[n * rows, 128, 64]``, the 16-head FP8 pool ``[pages, 16,
32, 64]``, the block table ``[n, 2, width]``, ``seq_lens [n]`` and the BF16 output ``[n * rows,
128 * 64]`` in token order. Two launches instead of the grouped call's four (one with
``fuse_merge``, where the split kernel's last CTA per request runs the combine's arithmetic):

* ``mr_split_kv_dep`` (CuTe DSL): the TEP ``multi_request_split_kv`` split kernel over the same
  ``4 n`` pseudo-requests ``p = g * n + r``, reading the rank's operands directly (no query
  permute copy, no grouped table / length tensors);
* ``_combine_dep_kernel`` (Triton): the TEP ``_combine_kernel``'s statements, with the request's
  length read at ``seq_lens[p mod n]`` and the merged rows stored in token order (no un-group
  copy).

Numerics: class V against the grouped call. The pseudo-requests, their page split, every partial
and the merge are the grouped call's; only addresses change (tested bitwise, outputs and partials).

Builds are compiled outside any CUDA-graph capture (``precompile``) and keyed on every parameter
they take; a process holds one build per key (two builds of one CuTe kernel in one process
can invalidate captured graphs).
"""

from __future__ import annotations

import functools
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

#: Head groups (pseudo-requests per request), query heads per KV head, page, head width.
GROUPS = 4
GROUP_KV_HEADS = 4
RANK_KV_HEADS = 16
Q_PER_KV = 8
PAGE = 32
HEAD_DIM = 64
MAX_ROWS = 8
#: The TEP split kernel's request builds and its fewest pages per keyed CTA.
REQUEST_BUILDS = (64, 128)
MIN_PAGES = 4
COMBINE_MAX_SLOTS = 256
COMBINE_SHAPES = ((4, 64, 8), (64, 16, 4), (128, 16, 4))
#: Real requests one launch takes: GROUPS x this many pseudo-requests fit the largest build.
MAX_REAL_REQUESTS = REQUEST_BUILDS[-1] // GROUPS
#: The split's P path by default: ``True`` = through shared memory with QK(t + 2) issued as soon
#: as S(t) is in registers (``mr_split_kv_dep`` ``p_smem``), ``False`` = the TEP kernel's TMEM P.
P_SMEM = False
#: The merge by default: ``True`` = in the split kernel, by the last CTA to store a request's
#: partial (``mr_split_kv_dep`` ``fuse_merge``, one launch), ``False`` = ``_combine_dep_kernel``.
FUSE_MERGE = False
#: The load warp by default: ``True`` = it fills the ring with pages of keys before the step's own
#: rows ahead of the dependency wait (``mr_split_kv_dep`` ``kv_early``), ``False`` = after it.
KV_EARLY = False
#: The page rings by default: ``STAGES`` pages of K and V in one ring (``STAGES_V`` 0), or with
#: ``STAGES_V`` > 0 (shared-memory P builds only) ``STAGES`` pages of K and ``STAGES_V`` of V in
#: two rings, each with its own load warp, K released after its QK and V after its PV.
STAGES = 16
STAGES_V = 0
#: The full-attention split's P in its own TMEM columns by default (``mr_split_kv_dep``
#: ``p_tsep``: the sm_107 576-column exclusive allocation, QK(t + 2) issued as soon as S(t) is in
#: registers, P.V from TMEM), on a ``TSEP_STAGES``-page ring that feeds the early QK. The same
#: bits as the TMEM-P build; the early QK keeps the page stream busy while the softmax runs.
#: Sliding-window builds keep the TMEM-P build. A shared-memory P build never takes it.
P_TSEP = True
TSEP_STAGES = 24
#: Sliding-window builds by default with ``direct`` (``mr_split_kv_dep``; class N): CTA c takes
#: pseudo-request c's whole window and writes its rows when the batch fits the grid, otherwise the
#: page-balanced split with the fused merge's one-pass form. Implies the fused merge.
DIRECT = False


def request_build(pseudo: int) -> int:
    return next((b for b in REQUEST_BUILDS if pseudo <= b), REQUEST_BUILDS[-1])


def default_num_work(sm_count: int) -> int:
    """CTAs per pair of KV heads (the TEP 4-KV-head build's grid: SMs / 2)."""
    return sm_count // (GROUP_KV_HEADS // 2)


def build_key(device_index: int, enable_pdl: bool, window: int, pseudo: int, lean: str = "",
              stages: Optional[int] = None, p_smem: Optional[bool] = None,
              fuse_merge: Optional[bool] = None, kv_early: Optional[bool] = None,
              stages_v: Optional[int] = None, p_tsep: Optional[bool] = None,
              direct: Optional[bool] = None) -> tuple:  # fmt: skip
    direct = (DIRECT if direct is None else bool(direct)) and int(window) > 0
    if direct:
        fuse_merge = True
    p_smem = P_SMEM if p_smem is None else bool(p_smem)
    if p_tsep is None:
        p_tsep = P_TSEP and int(window) == 0 and not p_smem
    p_tsep = bool(p_tsep)
    fuse_merge = FUSE_MERGE if fuse_merge is None else bool(fuse_merge)
    kv_early = KV_EARLY if kv_early is None else bool(kv_early)
    if stages is None:
        stages = TSEP_STAGES if p_tsep else STAGES
    stages = int(stages)
    stages_v = STAGES_V if stages_v is None else int(stages_v)
    return (int(device_index), bool(enable_pdl), int(window), request_build(int(pseudo)),
            str(lean), stages, p_smem, fuse_merge, kv_early, stages_v, p_tsep,
            direct)  # fmt: skip


@functools.lru_cache(maxsize=None)
def _compiled(key: tuple):
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    from . import mr_split_kv_dep as mk

    (device_index, enable_pdl, window, max_requests, lean, stages, p_smem, fuse_merge, kv_early,
     stages_v, p_tsep, direct) = key  # fmt: skip
    kernel = mk.DepMultiRequestSplitKvKernel(
        enable_pdl=enable_pdl,
        kv_heads=GROUP_KV_HEADS,
        nq=1,
        window=window,
        stages=stages,
        stages_v=stages_v,
        rescale_cols=16,
        min_pages=MIN_PAGES,
        q_fp8=True,
        device_scale=True,
        max_requests=max_requests,
        lean=lean,
        p_smem=p_smem,
        fuse_merge=fuse_merge,
        kv_early=kv_early,
        p_tsep=p_tsep,
        direct=direct,
    )
    dtypes = (
        cutlass.Float8E4M3FN,  # q
        cutlass.Float8E4M3FN,  # pool
        cutlass.Int32,  # block table
        cutlass.Int32,  # seq_lens
        cutlass.Float16,  # partial O
        cutlass.Float32,  # partial log2-sum-exp
    )
    with torch.cuda.device(device_index):
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return cute.compile(
            kernel,
            *[make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=16) for dtype in dtypes],
            *[cutlass.Int32(1)] * 10,
            cutlass.Float32(1.0),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),  # out
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4),  # counters
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4),  # bmm2 scale
            stream,
            options="--enable-tvm-ffi",
        )


#: Builds compiled so far; a capture may only launch one of these.
_compiled_keys: set = set()
#: Per device: the fused merge's arrival counters, one per (KV-head pair, pseudo-request) of the
#: largest build. Zero between launches: the last arriver of each request resets its counter,
#: and launches on one device are stream ordered (a launch's merge runs after its dependency
#: wait, so the previous launch has finished).
_counters: dict = {}


def counters(device_index: int) -> torch.Tensor:
    if device_index not in _counters:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("dep_mk_attn: merge counters not allocated before the capture")
        pairs = GROUP_KV_HEADS // 2
        _counters[device_index] = torch.zeros(
            pairs * REQUEST_BUILDS[-1], dtype=torch.int32, device=f"cuda:{device_index}"
        )
    return _counters[device_index]


def precompile(device_index: int, enable_pdl: bool, window: int = 0, lean: str = "",
               stages: Optional[int] = None, p_smem: Optional[bool] = None,
               fuse_merge: Optional[bool] = None, kv_early: Optional[bool] = None,
               stages_v: Optional[int] = None, p_tsep: Optional[bool] = None,
               direct: Optional[bool] = None) -> None:  # fmt: skip
    """Compile both request builds of one setting and allocate the merge counters (outside any
    capture)."""
    counters(int(device_index))
    for pseudo in REQUEST_BUILDS:
        key = build_key(device_index, enable_pdl, window, pseudo, lean, stages, p_smem,
                        fuse_merge, kv_early, stages_v, p_tsep, direct)  # fmt: skip
        _compiled(key)
        _compiled_keys.add(key)


def workspace_for(device, pseudo: int, num_work: Optional[int] = None):
    """Uninitialized partial buffers (the TEP layout: FP16 O ``[slots, 8 * 32, 64]``, fp32
    log2-sum-exp ``[slots, 8 * 32]``) for up to ``request_build(pseudo)`` pseudo-requests."""
    device = torch.device(device)
    if num_work is None:
        num_work = default_num_work(torch.cuda.get_device_properties(device).multi_processor_count)
    slots = num_work + request_build(pseudo)
    hq = GROUP_KV_HEADS * Q_PER_KV
    return (
        torch.empty(slots, MAX_ROWS * hq, HEAD_DIM, dtype=torch.float16, device=device),
        torch.empty(slots, MAX_ROWS * hq, dtype=torch.float32, device=device),
    )


@triton.jit(do_not_specialize=["num_requests", "n_real", "num_work", "rows", "out_stride"])
def _combine_dep_kernel(
    part_o_ptr,
    part_lse_ptr,
    seq_lens_ptr,
    out_ptr,
    out_stride,
    out_scale_ptr,
    num_requests,
    n_real,
    num_work,
    rows,
    HQ: tl.constexpr,
    GH: tl.constexpr,
    D: tl.constexpr,
    SLOT_ROWS: tl.constexpr,
    BLOCK_B: tl.constexpr,
    P: tl.constexpr,
    WINDOW: tl.constexpr,
    MIN_P: tl.constexpr,
    CHUNK: tl.constexpr,
    MAX_SLOTS: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
):
    """The TEP ``_combine_kernel`` (device-scale build), statement for statement, on the DEP
    operands: pseudo-request ``b``'s length is ``seq_lens[b mod n_real]`` and its merged rows go
    to token row ``(b mod n_real) * rows + tok``, heads ``(b // n_real) * HQ + ..``."""
    b = tl.program_id(0)
    tok = tl.program_id(1)
    hg = tl.program_id(2)
    if LAUNCH_WITH_PDL:
        tl.extra.cuda.gdc_wait()
    ib = tl.arange(0, BLOCK_B)
    okb = ib < num_requests
    L = tl.load(seq_lens_ptr + ib % n_real, mask=okb, other=0)
    if WINDOW > 0:
        first = tl.maximum(L - rows - WINDOW + 1, 0) // P
    else:
        first = L * 0
    n = tl.where(okb, (L + P - 1) // P - first, 0)
    total = tl.sum(n, 0)
    start = tl.sum(tl.where(ib < b, n, 0), 0)
    end = start + tl.sum(tl.where(ib == b, n, 0), 0)
    weff = tl.minimum(num_work, (total + MIN_P - 1) // MIN_P)
    c_first = ((start + 1) * weff - 1) // total
    c_last = (end * weff - 1) // total
    n_slots = c_last - c_first + 1
    s0 = (c_first + b).to(tl.int64)
    hh = hg * GH + tl.arange(0, GH)
    dd = tl.arange(0, D)
    R = tok * HQ + hh
    ss = tl.arange(0, MAX_SLOTS)
    lse_all = tl.load(
        part_lse_ptr + (s0 + ss)[:, None] * SLOT_ROWS + R[None, :],
        mask=(ss < n_slots)[:, None],
        other=float("-inf"),
    )
    sc = tl.arange(0, CHUNK)
    ok = sc < n_slots
    lse = tl.load(
        part_lse_ptr + (s0 + sc)[:, None] * SLOT_ROWS + R[None, :],
        mask=ok[:, None],
        other=float("-inf"),
    )
    o = tl.load(
        part_o_ptr
        + (((s0 + sc)[:, None] * SLOT_ROWS + R[None, :]) * D)[:, :, None]
        + dd[None, None, :],
        mask=ok[:, None, None],
        other=0.0,
    ).to(tl.float32)
    m = tl.max(lse_all, 0)
    m = tl.where(m == float("-inf"), 0.0, m)
    w_all = tl.where(lse_all == float("-inf"), 0.0, tl.math.exp2(lse_all - m[None, :]))
    den = tl.sum(w_all, 0)
    w = tl.where(lse == float("-inf"), 0.0, tl.math.exp2(lse - m[None, :]))
    acc = tl.sum(o * w[:, :, None], 0)
    for c0 in range(CHUNK, n_slots, CHUNK):
        sc = c0 + tl.arange(0, CHUNK)
        ok = sc < n_slots
        slot = s0 + sc
        lse = tl.load(
            part_lse_ptr + slot[:, None] * SLOT_ROWS + R[None, :],
            mask=ok[:, None],
            other=float("-inf"),
        )
        w = tl.where(lse == float("-inf"), 0.0, tl.math.exp2(lse - m[None, :]))
        o = tl.load(
            part_o_ptr
            + ((slot[:, None] * SLOT_ROWS + R[None, :]) * D)[:, :, None]
            + dd[None, None, :],
            mask=ok[:, None, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(o * w[:, :, None], 0)
    scale = tl.load(out_scale_ptr)
    res = acc * (scale / den)[:, None]
    grp = b // n_real
    row = (b - grp * n_real) * rows + tok
    head = grp * HQ + hh
    tl.store(out_ptr + row * out_stride + head[:, None] * D + dd[None, :], res.to(tl.bfloat16))


def check(query, pool, tables, seq_lens, out, q_len) -> Optional[str]:
    """Why a decode call is not one ``decode`` takes, or None (host reads only)."""
    n = seq_lens.numel() if isinstance(seq_lens, torch.Tensor) else 0
    heads = Q_PER_KV * RANK_KV_HEADS
    for failed, why in (
        (not 2 <= n <= MAX_REAL_REQUESTS, f"{n} sequences"),
        (not isinstance(q_len, int) or not 1 <= q_len <= MAX_ROWS, f"q_len {q_len}"),
        (
            query.dtype != torch.float8_e4m3fn
            or query.dim() != 3
            or tuple(query.shape[1:]) != (heads, HEAD_DIM)
            or not query.is_contiguous()
            or query.shape[0] != n * q_len,
            "another query",
        ),
        (
            pool.dtype != torch.float8_e4m3fn
            or pool.dim() != 4
            or tuple(pool.shape[1:]) != (RANK_KV_HEADS, PAGE, HEAD_DIM)
            or not pool.is_contiguous()
            or pool.shape[0] * GROUPS > 2**31 - 1,
            "another cache view",
        ),
        (
            tables.dtype != torch.int32
            or tables.dim() != 3
            or tables.shape[0] < n
            or tables.shape[1] != 2
            or tables.stride(-1) != 1,
            "another block table",
        ),  # fmt: skip
        (seq_lens.dtype != torch.int32 or not seq_lens.is_contiguous(), "another seq_lens"),
        (
            out.dtype != torch.bfloat16 or not out.is_contiguous() or out.numel() != query.numel(),
            "another output",
        ),
    ):
        if failed:
            return why
    return None


def split(query, pool, tables, seq_lens, bmm1_scale, workspace, rows: int, window: int = 0,
          enable_pdl: bool = True, lean: str = "", stages: Optional[int] = None,
          p_smem: Optional[bool] = None, fuse_merge: Optional[bool] = None,
          bmm2_scale=None, out=None, kv_early: Optional[bool] = None,
          stages_v: Optional[int] = None, p_tsep: Optional[bool] = None,
          direct: Optional[bool] = None):  # fmt: skip
    """Launch the split kernel (``decode``'s first launch, or its only one with ``fuse_merge``,
    which then also writes ``out`` with ``bmm2_scale``; it can also be launched on its own)."""
    import cuda.bindings.driver as cuda

    n = seq_lens.numel()
    pseudo = GROUPS * n
    device_index = query.device.index
    key = build_key(device_index, enable_pdl, window, pseudo, lean, stages, p_smem, fuse_merge,
                    kv_early, stages_v, p_tsep, direct)  # fmt: skip
    if key[7] and (out is None or bmm2_scale is None):
        raise ValueError("dep_mk_attn: the fused merge needs out and bmm2_scale")
    if torch.cuda.is_current_stream_capturing() and key not in _compiled_keys:
        raise RuntimeError("dep_mk_attn: build not compiled before the CUDA-graph capture")
    compiled = _compiled(key)
    _compiled_keys.add(key)
    part_o, part_lse = workspace
    sms = torch.cuda.get_device_properties(query.device).multi_processor_count
    q2 = query.view(query.shape[0], -1)
    cnt = counters(device_index)
    out_ptr = (out if out is not None else part_o).data_ptr()
    o_scale_ptr = (bmm2_scale if bmm2_scale is not None else bmm1_scale).data_ptr()
    compiled(
        q2.data_ptr(), pool.data_ptr(), tables.data_ptr(), seq_lens.data_ptr(),
        part_o.data_ptr(), part_lse.data_ptr(),
        pseudo, n, rows, q2.stride(0), pool.shape[0] * GROUPS, tables.shape[2],
        tables.stride(0), tables.stride(1), default_num_work(sms), part_o.shape[0],
        0.0, bmm1_scale.data_ptr(), out_ptr, cnt.data_ptr(), o_scale_ptr,
        cuda.CUstream(torch.cuda.current_stream(query.device).cuda_stream),
    )  # fmt: skip


def combine(workspace, seq_lens, bmm2_scale, out, rows: int, window: int = 0,
            enable_pdl: bool = True):  # fmt: skip
    n = seq_lens.numel()
    pseudo = GROUPS * n
    sms = torch.cuda.get_device_properties(out.device).multi_processor_count
    chunk, warps = next(s[1:] for s in COMBINE_SHAPES if pseudo <= s[0])
    out2 = out.view(out.shape[0], -1)
    hq = GROUP_KV_HEADS * Q_PER_KV
    _combine_dep_kernel[(pseudo, rows, GROUP_KV_HEADS)](
        workspace[0], workspace[1], seq_lens, out2, out2.stride(0), bmm2_scale,
        pseudo, n, default_num_work(sms), rows,
        HQ=hq, GH=Q_PER_KV, D=HEAD_DIM, SLOT_ROWS=MAX_ROWS * hq, BLOCK_B=request_build(pseudo),
        P=PAGE, WINDOW=window, MIN_P=MIN_PAGES, CHUNK=chunk, MAX_SLOTS=COMBINE_MAX_SLOTS,
        LAUNCH_WITH_PDL=enable_pdl, num_warps=warps, launch_pdl=enable_pdl,
    )  # fmt: skip


def decode(query, pool, tables, seq_lens, bmm1_scale, bmm2_scale, out, rows: int,
           window: int = 0, enable_pdl: bool = True,
           workspace: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
           p_smem: Optional[bool] = None, fuse_merge: Optional[bool] = None,
           kv_early: Optional[bool] = None, stages: Optional[int] = None,
           stages_v: Optional[int] = None, p_tsep: Optional[bool] = None,
           direct: Optional[bool] = None) -> torch.Tensor:  # fmt: skip
    """The full-attention (``window`` 0) or sliding-window decode of a DEP rank's step; writes
    ``out`` (token order, BF16) and returns it. ``check`` must have returned None."""
    if workspace is None:
        workspace = workspace_for(query.device, GROUPS * seq_lens.numel())
    fuse = FUSE_MERGE if fuse_merge is None else bool(fuse_merge)
    if (DIRECT if direct is None else bool(direct)) and window > 0:
        fuse = True
    split(query, pool, tables, seq_lens, bmm1_scale, workspace, rows, window, enable_pdl,
          stages=stages, stages_v=stages_v, p_smem=p_smem, fuse_merge=fuse,
          bmm2_scale=bmm2_scale, out=out, kv_early=kv_early, p_tsep=p_tsep,
          direct=direct)  # fmt: skip
    if not fuse:
        combine(workspace, seq_lens, bmm2_scale, out, rows, window, enable_pdl)
    return out
