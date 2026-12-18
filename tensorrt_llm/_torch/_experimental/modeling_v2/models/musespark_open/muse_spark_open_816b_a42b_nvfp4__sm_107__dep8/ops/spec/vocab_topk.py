# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash 2 drafter's per-position top-k over the full vocabulary, as two launches.

Under attention DP every rank holds the drafter's full-vocabulary logits (``[8B - B, 202048]`` FP32 per
verify step: B requests x 7 drafted positions), and ``DFlashWorker._dflash2_global_top_k`` takes
``torch.topk(logits, 16, dim=-1)`` (largest, sorted). PyTorch runs that as its multi-block radix select
(four digit passes over every row, then a gather and a sort) for 16 values
per row. Here a first launch reduces each 8,192-column chunk of a row to its 16 largest keys, a second merges
a row's chunks; both pick by exact max-reductions over unique 64-bit keys. The first launch does not reduce the
whole chunk 16 times: it takes the maxima of the chunk's
512 groups of 16 consecutive columns, the 16th largest of them as a threshold ``T``, and only the (at most 16)
groups whose maximum is ``>= T`` -- every key ``>= T`` lies in one of them, and at least 16 keys are ``>= T`` --
compacted into a 256-key candidate list (per-program scratch) on which the 16 max-reductions run. The chunk's
16 largest keys, hence the merge's input, are exactly those of the full reduction.

Bit-for-bit ``torch.topk(x, k, dim=-1, largest=True, sorted=True)``:
* Selection: the key of column ``i`` is ``(radix(x_i) << 32) | (2^32 - 1 - i)`` with ``radix`` PyTorch's own
  top-k transform (``TopKTypeConfig<float>``: the sign-flipped bits, so -0.0 ranks below +0.0, every NaN mapped
  to the largest key), so the selected set is PyTorch's (its radix select ranks by the same transform and fills
  ties at the k-th key in column order).
* Order: PyTorch gathers the selection in column order (radix key above the k-th first, then the k-th's ties)
  and sorts it with its small, NOT stable, 32-slot bitonic sort (``sortKeyValueInplace`` for k <= 32,
  ``GTOp<float, true>``); the merge kernel lays the selection out in that gather order and runs the same
  network, phase for phase, so ties come out in PyTorch's order.
* Values are gathered from the input at the selected columns (the original bits, NaN payloads included);
  indices are int64.

``vocab_topk_fold`` (gen lever ``drafter_logit_fold``) is the same two launches on the drafter's BF16 head output
with its logit transform folded into the loads: the value of column ``i`` is ``table[bits(x_i)]``, ``table`` [65536]
FP32 being the drafter's own ``apply_draft_logit_transform`` of every BF16 bit pattern (built once on the device;
the transform is elementwise, so ``table[bits(x)]`` is that transform of ``x`` bit for bit). Hence its result is
bitwise ``torch.topk(apply_draft_logit_transform(x), 16, dim=-1)``, and the FP32 copy and the transform's four
passes over the logits (cast, x multiplier, x 1 / softcap, tanh, x softcap) are never run. The table idea is the
TEP target's ``draft_head`` (``logit_transform.py``); the DEP8 drafter head is full-vocabulary per rank, so no
canonical keys are needed: the keys are built from the looked-up FP32 values exactly as for FP32 input.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Columns per first-stage program and its warps.
CHUNK = 8192
CHUNK_WARPS = 8
#: Consecutive columns per group of the first stage's threshold filter (K groups x GROUP candidates per chunk).
GROUP = 16
#: The k the op serves (the DFlash 2 selector's top_k).
TOP_K = 16


@triton.jit
def _radix_keys(v, cols):
    bits = v.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000)
    ordered = ordered.to(tl.uint32)
    ordered = tl.where(v != v, ~tl.zeros_like(ordered), ordered)
    # Low word: 2^32 - 1 - column (the bitwise complement of the column as uint32).
    return (ordered.to(tl.uint64) << 32) | (~cols.to(tl.uint32)).to(tl.uint64)


@triton.jit
def _vocab_topk_chunk_kernel(
    x_ptr,
    scratch_ptr,
    cand_ptr,
    vocab,
    row_stride,
    chunks,
    table_ptr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUP: tl.constexpr,
    TABLE: tl.constexpr,
):
    """The 16 largest keys of one chunk into ``scratch`` (descending). Keys are unique and nonzero for valid
    columns (the low word holds the complemented column), invalid columns are 0 and never selected while 16
    valid ones exist (the op requires vocab >= K and every chunk but the last is full; the last holds
    ``vocab - (chunks - 1) * BLOCK >= 1`` valid keys: fewer than K valid keys leave zeros, as before)."""
    NG: tl.constexpr = BLOCK // GROUP
    row = tl.program_id(0)
    c = tl.program_id(1)
    cols = c * BLOCK + tl.arange(0, BLOCK)
    valid = cols < vocab
    if (
        TABLE
    ):  # x is the BF16 head output as int16 bits; the value is table[bits] (the folded transform)
        bits = tl.load(x_ptr + row.to(tl.int64) * row_stride + cols, mask=valid, other=0)
        v = tl.load(table_ptr + (bits.to(tl.int32) & 0xFFFF))
    else:
        v = tl.load(x_ptr + row.to(tl.int64) * row_stride + cols, mask=valid, other=0.0)
    keys = _radix_keys(v, cols)
    keys = tl.where(valid, keys, tl.zeros_like(keys))
    grouped = tl.reshape(keys, (NG, GROUP))
    gmax = tl.max(grouped, axis=1)
    # T = the K-th largest group maximum (group maxima are unique where nonzero); 0 when fewer than K groups hold
    # a valid column (then every nonzero group is taken).
    rest = gmax
    thr = tl.max(rest, axis=0)
    for j in tl.static_range(K):
        thr = tl.max(rest, axis=0)
        rest = tl.where(rest == thr, tl.zeros_like(rest), rest)
    sel = (gmax >= thr) & (gmax != 0)
    slot = tl.cumsum(sel.to(tl.int32), axis=0) - 1
    taken = tl.sum(sel.to(tl.int32), axis=0)
    base = cand_ptr + (row.to(tl.int64) * chunks + c) * (K * GROUP)
    dst = base + slot[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    tl.store(dst, grouped, mask=sel[:, None])
    tl.debug_barrier()  # the program's own stores, read back by other threads of the program
    i = tl.arange(0, K * GROUP)
    cand = tl.load(base + i, mask=i < taken * GROUP, other=0)
    out = scratch_ptr + (row.to(tl.int64) * chunks + c) * K
    for j in tl.static_range(K):
        top = tl.max(cand, axis=0)
        tl.store(out + j, top)
        cand = tl.where(cand == top, tl.zeros_like(cand), cand)


@triton.jit
def _gt_nan(a, b):
    """PyTorch's ``GTOp<float, true>``: NaN is the largest value, else ``a > b``."""
    return ((a != a) & (b == b)) | (a > b)


@triton.jit
def _bitonic_phase(k, c, ok, N: tl.constexpr, S: tl.constexpr, SIZE: tl.constexpr):
    """One compare-swap phase of PyTorch's ``bitonicSort`` on N slots: thread ``t`` owns the pair
    ``(pos, pos + S)``, ``pos = 2t - (t & (S - 1))``, direction ``(t & SIZE / 2) != 0`` (``SIZE == 0``: the
    final merge, direction false); ``bitonicSwap`` swaps when ``((a > b and valid a) or not valid b) ==
    direction`` -- invalid slots sink to the end."""
    G: tl.constexpr = N // (2 * S)
    ka, kb = tl.split(tl.permute(tl.reshape(k, (G, 2, S)), (0, 2, 1)))
    ca, cb = tl.split(tl.permute(tl.reshape(c, (G, 2, S)), (0, 2, 1)))
    va, vb = tl.split(tl.permute(tl.reshape(ok, (G, 2, S)), (0, 2, 1)))
    t = tl.arange(0, G)[:, None] * S + tl.arange(0, S)[None, :]
    if SIZE == 0:
        direction = t < 0
    else:
        direction = (t & (SIZE // 2)) != 0
    swap = (_gt_nan(ka, kb) & (va != 0)) | (vb == 0)
    do = swap == direction
    k = tl.reshape(tl.permute(tl.join(tl.where(do, kb, ka), tl.where(do, ka, kb)), (0, 2, 1)), (N,))
    c = tl.reshape(tl.permute(tl.join(tl.where(do, cb, ca), tl.where(do, ca, cb)), (0, 2, 1)), (N,))
    ok = tl.reshape(
        tl.permute(tl.join(tl.where(do, vb, va), tl.where(do, va, vb)), (0, 2, 1)), (N,)
    )
    return k, c, ok


@triton.jit
def _gather_values(xrow, cols, mask, table_ptr, TABLE: tl.constexpr):
    """The (transformed, with ``TABLE``) FP32 values of a row at ``cols``."""
    if TABLE:
        bits = tl.load(xrow + cols, mask=mask, other=0)
        v = tl.load(table_ptr + (bits.to(tl.int32) & 0xFFFF), mask=mask, other=0.0)
    else:
        v = tl.load(xrow + cols, mask=mask, other=0.0)
    return v


@triton.jit
def _vocab_topk_merge_kernel(
    x_ptr,
    scratch_ptr,
    values_ptr,
    indices_ptr,
    row_stride,
    chunks,
    table_ptr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    TABLE: tl.constexpr,
):
    """Merge a row's chunk candidates into its top K keys (selection = PyTorch's radix select), lay them out
    in PyTorch's gather order (radix key above the K-th: column order; equal to it: column order), then run
    PyTorch's 32-slot small bitonic sort (``sortKeyValueInplace``, K <= 16 valid slots) on the values."""
    tl.static_assert(K == 16)
    N: tl.constexpr = 32
    row = tl.program_id(0)
    xrow = x_ptr + row.to(tl.int64) * row_stride
    j = tl.arange(0, BLOCK)
    keys = tl.load(scratch_ptr + row.to(tl.int64) * chunks * K + j, mask=j < chunks * K, other=0)
    slot = tl.arange(0, K)
    picked = tl.zeros((K,), dtype=tl.uint64)
    for t in tl.static_range(K):
        top = tl.max(keys, axis=0)
        picked = tl.where(slot == t, top, picked)
        keys = tl.where(keys == top, tl.zeros_like(keys), keys)
    # gather order: (radix word == the K-th's, column)
    radix = (picked >> 32).to(tl.uint32)
    kth = tl.min(radix, axis=0)
    col = (~picked.to(tl.uint32)).to(tl.int64)
    tie = tl.full((K,), 1099511627776, tl.int64)  # 2^40: the k-th's ties after every larger key
    order = tl.where(radix == kth, tie, tl.zeros_like(tie)) + col
    rank = tl.sum((order[None, :] < order[:, None]).to(tl.int32), axis=1)
    onehot = rank[:, None] == slot[None, :]
    col_g = tl.sum(tl.where(onehot, col[:, None], 0), axis=0)
    # the 32 sort slots: K valid (gather order), K invalid
    n = tl.arange(0, N)
    first = n < K
    col32 = tl.sum(
        tl.where((n[:, None] == slot[None, :]) & first[:, None], col_g[None, :], 0), axis=1
    )
    k32 = _gather_values(xrow, col32, first, table_ptr, TABLE)
    ok32 = first.to(tl.int32)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 1, 2)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 2, 4)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 1, 4)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 4, 8)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 2, 8)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 1, 8)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 8, 16)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 4, 16)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 2, 16)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 1, 16)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 16, 0)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 8, 0)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 4, 0)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 2, 0)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 1, 0)
    out = row.to(tl.int64) * K + n
    tl.store(indices_ptr + out, col32, mask=first)
    tl.store(values_ptr + out, _gather_values(xrow, col32, first, table_ptr, TABLE), mask=first)


class VocabTopK(OpWrapper):
    """``torch.topk(logits, k, dim=-1)`` (largest, sorted) for FP32 ``logits [..., V]`` with unit last stride,
    ``k == TOP_K``: ``(values [..., k] FP32, indices [..., k] int64)``, fresh tensors.

    Fusion boundary: the drafter's LM head and logit transform produce ``logits``; the candidate selector
    consumes the result.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="one request's 7 drafted positions", spec=dict(rows=7)),
        Cell(why="a verify step of 6 requests", spec=dict(rows=42)),
        Cell(why="a verify step of 26 requests", spec=dict(rows=182)),
        Cell(why="a CUDA-graph batch of 32 requests", spec=dict(rows=224)),
        Cell(
            why="ties at and above the k-th value (few distinct values)",
            spec=dict(rows=42, ties=True),
        ),
        Cell(why="NaN, infinities and signed zeros in the rows", spec=dict(rows=42, special=True)),
        Cell(
            why="the softcapped range: many values saturated at +/-20",
            spec=dict(rows=42, saturated=True),
        ),
        Cell(
            why="-0.0 and +0.0 among the top 16 (every other value negative)",
            spec=dict(rows=42, zeros_top=True),
        ),
        Cell(
            why="the 16 largest values in 16 consecutive columns (one or two filter groups hold them all)",
            spec=dict(rows=42, clustered=True),
        ),
    )

    note = """
    Bitwise ``torch.topk(x, 16, dim=-1)`` (its test: every cell, values and indices, eager and CUDA graph). \
Called by the dep8 gen lever ``drafter_topk_fused`` through the hook
    ``speculative/dflash.py`` ``set_draft_topk``: ``DFlashWorker._dflash2_global_top_k`` on full-vocabulary
    drafter logits (attention DP: every rank), once per verify step with ``7 x B`` rows. Scratch: rows x chunks x
    16 uint64 (182 rows: 0.6 MB) + the candidate lists, rows x chunks x 256 uint64 (224 rows: 11.5 MB). No PDL.
    """

    def __call__(self, logits: torch.Tensor, k: int):
        return _launch(logits, k, None)

    def reference(self, logits: torch.Tensor, k: int):
        return torch.topk(logits, k, dim=-1)

    def is_valid(self, logits: torch.Tensor, k: int) -> None:
        if logits.dtype != torch.float32 or not logits.is_cuda or not logits.is_contiguous():
            raise ValueError("vocab_topk takes contiguous CUDA FP32 logits")
        if k != TOP_K:
            raise ValueError(f"vocab_topk serves k = {TOP_K}, got {k}")
        if not (k <= logits.shape[-1] < 2**31 - 1):
            raise ValueError(f"vocab_topk: vocab {logits.shape[-1]} out of range")


def _launch(logits: torch.Tensor, k: int, table):
    """Both launches; ``table`` None: FP32 ``logits``; else BF16 ``logits`` read as ``table[bits]`` (FP32 out)."""
    vocab = logits.shape[-1]
    x = logits.reshape(-1, vocab)
    if table is not None:
        x = x.view(torch.int16)
    rows = x.shape[0]
    values = torch.empty((rows, k), dtype=torch.float32, device=logits.device)
    indices = torch.empty((rows, k), dtype=torch.int64, device=logits.device)
    if rows:
        chunks = triton.cdiv(vocab, CHUNK)
        scratch = torch.empty((rows, chunks, k), dtype=torch.uint64, device=logits.device)
        cand = torch.empty((rows, chunks, k * GROUP), dtype=torch.uint64, device=logits.device)
        tab = x if table is None else table
        _vocab_topk_chunk_kernel[(rows, chunks)](
            x,
            scratch,
            cand,
            vocab,
            x.stride(0),
            chunks,
            tab,
            K=k,
            BLOCK=CHUNK,
            GROUP=GROUP,
            TABLE=table is not None,
            num_warps=CHUNK_WARPS,
        )
        _vocab_topk_merge_kernel[(rows,)](
            x,
            scratch,
            values,
            indices,
            x.stride(0),
            chunks,
            tab,
            K=k,
            BLOCK=triton.next_power_of_2(chunks * k),
            TABLE=table is not None,
            num_warps=1,
        )
    shape = (*logits.shape[:-1], k)
    return values.view(shape), indices.view(shape)


vocab_topk = VocabTopK()

#: BF16 bit patterns.
TABLE_ENTRIES = 65536


def all_bf16(device) -> torch.Tensor:
    """Every BF16 bit pattern, ``[65536]``, entry ``b`` = the BF16 whose bits are ``b`` (as uint16)."""
    return (
        torch.arange(TABLE_ENTRIES, dtype=torch.int32, device=device)
        .to(torch.int16)
        .view(torch.bfloat16)
    )


def transform_table(transform, device) -> torch.Tensor:
    """``transform`` (elementwise, BF16 in, FP32 out) of every BF16 bit pattern: the fold's table [65536] FP32."""
    table = transform(all_bf16(device).clone())
    if table.dtype != torch.float32 or table.shape != (TABLE_ENTRIES,):
        raise ValueError(
            f"vocab_topk_fold: the transform gave {table.dtype} {tuple(table.shape)}, want FP32 [65536]"
        )
    return table.contiguous()


class VocabTopKFold(OpWrapper):
    """``torch.topk(table[bits(logits)], k, dim=-1)`` (largest, sorted) for BF16 ``logits [..., V]`` with unit last
    stride, ``table`` [65536] FP32 (``transform_table`` of the drafter's logit transform), ``k == TOP_K``:
    ``(values [..., k] FP32, indices [..., k] int64)``, fresh tensors. With ``table = t(every BF16)`` for an
    elementwise ``t``, that is ``torch.topk(t(logits), k)`` bit for bit.

    Fusion boundary: the drafter's LM head produces ``logits`` (BF16); the candidate selector consumes the result.
    The drafter's logit transform is folded in (its FP32 copy of the logits is never made).
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a CUDA-graph batch of 32 requests, the drafter's transform (x multiplier, tanh softcap 20)",
            spec=dict(rows=224, transform="softcap"),
        ),
        Cell(why="a verify step of 26 requests", spec=dict(rows=182, transform="softcap")),
        Cell(why="one request's 7 drafted positions", spec=dict(rows=7, transform="softcap")),
        Cell(
            why="saturated rows: most of the top 16 transform to exactly +softcap (ties broken by column)",
            spec=dict(rows=42, transform="softcap", saturated=True),
        ),
        Cell(
            why="NaN, infinities and signed zeros in the BF16 rows",
            spec=dict(rows=42, transform="softcap", special=True),
        ),
        Cell(
            why="every BF16 bit pattern once (4096 rows of 16 columns: each transformed value is returned)",
            spec=dict(rows=4096, vocab=16, transform="softcap", exhaustive=True),
        ),
        Cell(
            why="the identity transform (a drafter without one): bitwise torch.topk(logits.float())",
            spec=dict(rows=42, transform="identity"),
        ),
    )

    note = """
    Bitwise ``torch.topk(table[bits(x)], 16, dim=-1)`` (its test: every cell, values and indices, eager and CUDA
    graph; the exhaustive cell returns every one of the 65536 transformed values). Called by the dep8 gen lever
    ``drafter_logit_fold`` through the hook ``speculative/dflash.py`` ``set_draft_logit_fold``. Same launches,
    grid and scratch as ``vocab_topk``; the chunk launch reads 2 bytes per logit (instead of 4) plus a table load
    (256 KB, L2-resident). No PDL.
    """

    def __call__(self, logits: torch.Tensor, k: int, table: torch.Tensor):
        return _launch(logits, k, table)

    def reference(self, logits: torch.Tensor, k: int, table: torch.Tensor):
        return torch.topk(table[logits.view(torch.int16).to(torch.int64) & 0xFFFF], k, dim=-1)

    def is_valid(self, logits: torch.Tensor, k: int, table: torch.Tensor) -> None:
        if logits.dtype != torch.bfloat16 or not logits.is_cuda or not logits.is_contiguous():
            raise ValueError("vocab_topk_fold takes contiguous CUDA BF16 logits")
        if (
            table.dtype != torch.float32
            or table.shape != (TABLE_ENTRIES,)
            or table.device != logits.device
        ):
            raise ValueError("vocab_topk_fold takes an FP32 [65536] table on the logits' device")
        if k != TOP_K:
            raise ValueError(f"vocab_topk_fold serves k = {TOP_K}, got {k}")
        if not (k <= logits.shape[-1] < 2**31 - 1):
            raise ValueError(f"vocab_topk_fold: vocab {logits.shape[-1]} out of range")


vocab_topk_fold = VocabTopKFold()
