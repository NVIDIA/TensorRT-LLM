# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter's step glue as single launches, installed through the in-tree `DFlashWorker` hooks.

Every launch writes exactly what the stock lines it replaces write (integer copies and compares, or the same bf16 /
fp32 values); each returns None / False, having written nothing, for operands it does not reproduce, and the stock
lines run:

* `refresh_tables` (`enable_fused_block_refresh`): `_refresh_ctx_block_tables` with block offset 0 in one launch,
  with the stock extent counts (last valid entry + 1);
* `advance_ctx` (`enable_fused_ctx_advance`): `_advance_ctx_len` and the bound pool's read view in two launches
  (the lengths, then the read-view rows);
* `drafter_inputs` (`enable_fused_drafter_inputs`): `prepare_1st_drafter_inputs`' bonus, positions and noise
  block in one launch;
* `ctx_store.fused_ctx_store` (`enable_fused_ctx_store`): the drafter's context K / V store for every drafter
  layer after the K / V GEMM in one launch;
* `qk_norm_rope.qk_norm_rope` / `qk_norm_rope_append` (`enable_fused_qk_norm_rope` / `_append`): the drafter
  layers' q / k RMSNorm + RoPE, and the K / V paged append, in one launch;
* the context store and the append write the FP8 E4M3 draft pool themselves (`enable_pool_dtype_writers`): the K / V
  converted as `dflash_kv_for_pool` converts them, then written as the stock write would;
* `forward_indices.forward_indices` (`enable_fused_forward_indices`, at 32 ranks): the drafter forward's integer
  index prelude in one launch;
* the drafter's lean glue (`enable_lean_glue`): the copies whose consumer reads strided views go;
* `decode_merge.decode_merge` (`enable_decode_merge`): the non-causal windowed layers' trtllm-gen decode and
  later-key merge, the decode's log-sum-exp computed inside the merge (no LSE kernel), on the block K / V before the
  draft pool's conversion;
* `later_key_merge.merge_later_keys` (`DFlashForCausalLM._dflash_merge_future_op`): the later-key merge in one
  launch where the stock decode runs.

The two later-key merges are the exception to "exactly": they evaluate the inductor-compiled merge's expression, not the
stock eager merge's, with one reduction layout for every shape (`later_key_merge`).

Programmatic dependent launch of the drafter forward at 32 ranks: a drafter forward of at most
`DRAFT_PDL_MAX_REQUESTS` requests launches its q / k norm + RoPE (+ append), its index prelude, its windowed decode
and its later-key merge with PDL; each of those hooks decides it per call from the call's own request count (rows /
block size, or the batch), against that bound fixed at load.
"""

import functools
from typing import Dict, Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.embedding import Embedding

from . import ctx_store, decode_merge, forward_indices, later_key_merge, qk_norm_rope

#: Requests per step the one-CTA advance and inputs kernels take.
_BB = 256
#: Entries per tile and warps of `_refresh_kernel`'s program. A row spans the draft pool's blocks per sequence
#: (32772 at max_seq_len 1M and 32-token pages), one dependent tile load at a time: 9 loads of 4096, not 33 of 1024.
_REFRESH_BLOCK = 4096
_REFRESH_WARPS = 16
#: The world sizes whose drafter forward runs the one-launch index prelude.
FORWARD_INDICES_WORLDS = (32,)
#: Per world size, the largest drafter forward (in requests) whose own launches take PDL (0: none).
DRAFT_PDL_MAX_REQUESTS = {16: 0, 32: 7}


@triton.jit(do_not_specialize=["s_row", "s_col", "t_stride", "width", "divisor"])
def _refresh_kernel(
    src, s_row, s_col, tables, t_stride, counts, width, divisor, BLOCK: tl.constexpr
):
    """DFlashWorker._refresh_ctx_block_tables (block offset 0) for row r: counts[r] = the extent (last entry >= 0,
    plus one; 0 for none), tables[r, :width] = int32(max(entry, 0) // divisor), entries widened to int64 first."""
    r = tl.program_id(0).to(tl.int64)
    ext = tl.zeros((BLOCK,), tl.int64)
    o = tl.arange(0, BLOCK)
    for c0 in range(0, width, BLOCK):
        c = c0 + o
        m = c < width
        e = tl.load(src + r * s_row + c.to(tl.int64) * s_col, mask=m, other=-1).to(tl.int64)
        ext = tl.maximum(ext, tl.where(m & (e >= 0), (c + 1).to(tl.int64), 0))
        tl.store(tables + r * t_stride + c, (tl.maximum(e, 0) // divisor).to(tl.int32), mask=m)
    tl.store(counts + r, tl.max(ext, 0))


@triton.jit(do_not_specialize=["n", "nslots", "max_ctx", "dummy", "page", "block_size"])
def _advance_kernel(
    slots,
    rows,
    nacc,
    ctx_len,
    counts,
    base_pages,
    num_ctx_out,
    rebase_out,
    n,
    nslots,
    max_ctx,
    dummy,
    page,
    block_size,
    BB: tl.constexpr,
    SB: tl.constexpr,
):
    """_advance_ctx_len + the read view's lengths (one CTA): every slot's ctx_len clamped to max_ctx, each batch
    slot's min(ctx_len + nacc, max_ctx), the dummy slot 0; per row the advertised length
    max(min(len, max(counts[row] * page - block_size, 0)) - base * page, 0) and its rebase min(base, len' // page)."""
    r = tl.arange(0, BB)
    rm = r < n
    sl = tl.load(slots + r, mask=rm, other=0)
    old = tl.load(ctx_len + sl, mask=rm, other=0)
    na = tl.load(nacc + r, mask=rm, other=0)
    adv = tl.minimum(old + na, max_ctx)
    tl.debug_barrier()  # every read of the old lengths before any store
    for s0 in range(0, nslots, SB):
        so = s0 + tl.arange(0, SB)
        sm = so < nslots
        tl.store(
            ctx_len + so, tl.minimum(tl.load(ctx_len + so, mask=sm, other=0), max_ctx), mask=sm
        )
    tl.debug_barrier()
    real = rm & (sl != dummy)
    tl.store(ctx_len + sl, adv, mask=real)
    tl.debug_barrier()
    tl.store(ctx_len + dummy, tl.zeros((), tl.int64))
    cur = tl.where(sl == dummy, 0, adv)
    row = tl.load(rows + r, mask=rm, other=0)
    alloc = tl.maximum(tl.load(counts + row, mask=rm, other=0) * page - block_size, 0)
    cur = tl.minimum(cur, alloc)
    base = tl.load(base_pages + sl, mask=rm, other=0)
    reb = tl.minimum(base, cur // page)
    tl.store(num_ctx_out + r, tl.maximum(cur - base * page, 0), mask=rm)
    tl.store(rebase_out + r, reb, mask=rm)


@triton.jit(do_not_specialize=["width", "t_stride", "r_stride"])
def _read_view_kernel(tables, t_stride, read, r_stride, rows, rebase, width, BLOCK: tl.constexpr):
    """read[row, j] = tables[row, min(j + rebase, width - 1)] (int32) for the program's request and column block."""
    i = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < width
    row = tl.load(rows + i).to(tl.int64)
    rb = tl.load(rebase + i)
    src = tl.minimum(c.to(tl.int64) + rb, width - 1)
    tl.store(read + row * r_stride + c, tl.load(tables + row * t_stride + src, mask=m), mask=m)


@triton.jit(
    do_not_specialize=[
        "a_stride",
        "max_ctx",
        "e_stride",
        "vocab_lo",
        "vocab_hi",
        "has_mask_row",
        "mask_id",
        "block_size",
        "kp1",
        "hidden",
    ]
)
def _inputs_kernel(
    acc,
    a_stride,
    nacc,
    slots,
    ctx_len,
    max_ctx,
    emb,
    e_stride,
    vocab_lo,
    vocab_hi,
    mask_row,
    has_mask_row,
    mask_id,
    bonus_out,
    qpos,
    cpos,
    noise,
    block_size,
    kp1,
    hidden,
    JB: tl.constexpr,
    HB: tl.constexpr,
):
    """prepare_1st_drafter_inputs' generation inputs for request i, block slot j: bonus = accepted[i, max(nacc-1, 0)];
    query positions min(ctx_len[slot] + nacc, max_ctx) + [0, block); context positions ctx_len[slot] + [0, K+1); noise
    row j = the embedding of the bonus (j = 0) or of the mask token / the trained mask row (j > 0), a masked lookup
    (an id outside [vocab_lo, vocab_hi) gives a zero row) as the tp-1 Embedding computes it."""
    i = tl.program_id(0)
    j = tl.program_id(1)
    na = tl.load(nacc + i)
    bonus = tl.load(acc + i.to(tl.int64) * a_stride + tl.maximum(na - 1, 0)).to(tl.int64)
    if j == 0:
        tl.store(bonus_out + i, bonus)
        cl = tl.load(ctx_len + tl.load(slots + i))
        now = tl.minimum(cl + na.to(tl.int64), max_ctx)
        jo = tl.arange(0, JB)
        tl.store(qpos + i.to(tl.int64) * block_size + jo, now + jo, mask=jo < block_size)
        tl.store(cpos + i.to(tl.int64) * kp1 + jo, cl + jo, mask=jo < kp1)
    tok = tl.where(j == 0, bonus, tl.full((), mask_id, tl.int64))
    valid = (tok >= vocab_lo) & (tok < vocab_hi)
    use_row = (j > 0) & (has_mask_row != 0)
    dst = noise + (i.to(tl.int64) * block_size + j) * hidden
    src = emb + tl.where(valid, tok - vocab_lo, 0) * e_stride
    for h0 in range(0, hidden, HB):
        h = h0 + tl.arange(0, HB)
        hm = h < hidden
        if use_row:
            v = tl.load(mask_row + h, mask=hm, other=0.0)
        else:
            v = tl.load(src + h, mask=hm & valid, other=0.0)
        tl.store(dst + h, v, mask=hm)


def refresh_tables(offsets, pool_idx, num_seqs, divisor, tables, counts) -> bool:
    """DFlashWorker._refresh_ctx_block_tables with block offset 0, in one launch (the stock extent counts); False
    (nothing written) for a layout it does not take."""
    if not (
        offsets.dim() == 4
        and offsets.dtype in (torch.int32, torch.int64)
        and tables.dtype == torch.int32
        and tables.dim() == 2
        and tables.stride(1) == 1
        and tables.shape[1] == offsets.shape[-1]
        and counts.dtype == torch.int64
        and counts.dim() == 1
        and counts.stride(0) == 1
        and isinstance(divisor, int)
        and divisor >= 1
        and offsets.device == tables.device == counts.device
        and 0 <= num_seqs <= tables.shape[0]
        and num_seqs <= counts.shape[0]
    ):
        return False
    if num_seqs == 0:
        return True
    src = offsets[pool_idx, :num_seqs, 0]
    width = int(src.shape[-1])
    _refresh_kernel[(num_seqs,)](
        src,
        src.stride(0),
        src.stride(1),
        tables,
        tables.stride(0),
        counts,
        width,
        divisor,
        BLOCK=_REFRESH_BLOCK,
        num_warps=_REFRESH_WARPS,
    )
    return True


def advance_ctx(
    slots,
    rows,
    num_accepted,
    ctx_len,
    max_ctx,
    dummy_slot,
    block_counts,
    base_pages,
    tables,
    tables_read,
    page_size,
    block_size,
):
    """DFlashWorker's fused_ctx_advance hook: _advance_ctx_len + the read view of a bound pool in two launches (the
    lengths, then the read-view rows); returns the advertised context lengths (int64), or None for operands it does
    not take (nothing written)."""
    n = int(slots.shape[0])
    if not (
        0 < n <= _BB
        and slots.dtype == torch.int64
        and rows.dtype == torch.int64
        and num_accepted.dtype == torch.int64
        and ctx_len.dtype == torch.int64
        and block_counts.dtype == torch.int64
        and base_pages.dtype == torch.int64
        and tables.dtype == torch.int32
        and tables_read.dtype == torch.int32
        and all(
            t.dim() == 1 and t.is_contiguous()
            for t in (slots, rows, num_accepted, ctx_len, block_counts, base_pages)
        )
        and rows.shape[0] == n
        and num_accepted.shape[0] == n
        and tables.dim() == 2
        and tables.stride(1) == 1
        and tables_read.stride(1) == 1
        and tables.shape == tables_read.shape
        and isinstance(max_ctx, int)
        and isinstance(dummy_slot, int)
        and 0 <= dummy_slot < ctx_len.shape[0]
        and int(page_size) >= 1
    ):
        return None
    num_ctx = torch.empty((n,), dtype=torch.int64, device=slots.device)
    rebase = torch.empty((n,), dtype=torch.int64, device=slots.device)
    _advance_kernel[(1,)](
        slots,
        rows,
        num_accepted,
        ctx_len,
        block_counts,
        base_pages,
        num_ctx,
        rebase,
        n,
        int(ctx_len.shape[0]),
        int(max_ctx),
        int(dummy_slot),
        int(page_size),
        int(block_size),
        BB=_BB,
        SB=1024,
        num_warps=8,
    )
    width = int(tables.shape[1])
    _read_view_kernel[(n, triton.cdiv(width, 1024))](
        tables,
        tables.stride(0),
        tables_read,
        tables_read.stride(0),
        rows,
        rebase,
        width,
        BLOCK=1024,
        num_warps=4,
    )
    return num_ctx


def drafter_inputs(
    embed_tokens,
    accepted,
    num_accepted,
    slots,
    ctx_len,
    max_ctx,
    mask_token_id,
    trained_mask_embedding,
    block_size,
    tokens_per_request,
):
    """DFlashWorker's fused_drafter_inputs hook: (bonus int64 [n], query positions int64 [n, block_size], context
    positions int64 [n, tokens_per_request], noise block [n, block_size, hidden]) in one launch, as the stock lines and
    dflash_noise_block_embedding compute them through a tp-1 Embedding; None for anything else."""
    n = int(slots.shape[0])
    w = getattr(embed_tokens, "weight", None)
    tp_mode = getattr(embed_tokens, "tp_mode", None)
    mode = getattr(tp_mode, "name", None)
    # pre_comm_embedding_ops' masked lookup without a collective: no parallel mode (attention DP drops it), or COLUMN
    # at tp size 1 (its vocab range is then the whole table).
    if not (
        type(embed_tokens) is Embedding
        and (tp_mode is None or (mode == "COLUMN" and getattr(embed_tokens, "tp_size", 0) == 1))
        and isinstance(w, torch.Tensor)
        and w.dim() == 2
        and w.stride(1) == 1
        and w.is_cuda
        and 0 < n <= _BB
        and accepted.dim() == 2
        and accepted.shape[0] == n
        and accepted.stride(1) == 1
        and accepted.dtype in (torch.int32, torch.int64)
        and num_accepted.dim() == 1
        and num_accepted.shape[0] == n
        and num_accepted.is_contiguous()
        and num_accepted.dtype == torch.int32
        and slots.dtype == torch.int64
        and slots.is_contiguous()
        and ctx_len.dtype == torch.int64
        and ctx_len.is_contiguous()
        and isinstance(max_ctx, int)
        and 0 < block_size <= 64
        and 0 < tokens_per_request <= 64
    ):
        return None
    if trained_mask_embedding is not None and (
        trained_mask_embedding.dtype != w.dtype
        or trained_mask_embedding.shape != (w.shape[1],)
        or not trained_mask_embedding.is_contiguous()
    ):
        return None
    if mode == "COLUMN":
        lo, hi = int(embed_tokens.vocab_start_index), int(embed_tokens.vocab_end_index)
    else:
        lo, hi = 0, int(w.shape[0])
    hidden = int(w.shape[1])
    dev = w.device
    bonus = torch.empty((n,), dtype=torch.int64, device=dev)
    qpos = torch.empty((n, block_size), dtype=torch.int64, device=dev)
    cpos = torch.empty((n, tokens_per_request), dtype=torch.int64, device=dev)
    noise = torch.empty((n, block_size, hidden), dtype=w.dtype, device=dev)
    _inputs_kernel[(n, block_size)](
        accepted,
        accepted.stride(0),
        num_accepted,
        slots,
        ctx_len,
        int(max_ctx),
        w,
        w.stride(0),
        lo,
        hi,
        trained_mask_embedding if trained_mask_embedding is not None else w,
        int(trained_mask_embedding is not None),
        int(mask_token_id),
        bonus,
        qpos,
        cpos,
        noise,
        int(block_size),
        int(tokens_per_request),
        hidden,
        JB=64,
        HB=1024,
        num_warps=4,
    )
    return bonus, qpos, cpos, noise


def install(worker, draft_model, world_size: int) -> Dict[str, bool]:
    """Install the glue on the DSpark `worker` and its `draft_model`, once, at load; returns {item: on}."""
    max_requests = DRAFT_PDL_MAX_REQUESTS[world_size]
    spec_config = worker.spec_config
    block_size: Optional[int] = (
        getattr(spec_config, "block_size", None) or spec_config.max_draft_len
    )
    worker.enable_lean_glue(draft_model, True)
    on = {
        "lean glue": True,
        "ctx store": worker.enable_fused_ctx_store(ctx_store.fused_ctx_store),
        "drafter inputs": worker.enable_fused_drafter_inputs(drafter_inputs),
        "ctx advance": worker.enable_fused_ctx_advance(advance_ctx),
        "block refresh": worker.enable_fused_block_refresh(refresh_tables),
        "qk norm rope": worker.enable_fused_qk_norm_rope(
            draft_model,
            functools.partial(qk_norm_rope.qk_norm_rope, pdl_max_rows=max_requests * block_size),
        ),
        "qk norm rope append": worker.enable_fused_qk_norm_rope_append(
            draft_model,
            functools.partial(
                qk_norm_rope.qk_norm_rope_append, pdl_max_rows=max_requests * block_size
            ),
        ),
    }
    # Both write an FP8 E4M3 draft pool (draft_kv_dtype) as the stock conversion and write would, so they keep running
    # on it.
    worker.enable_pool_dtype_writers(draft_model, ctx_store=True, qk_norm_rope_append=True)
    on["FP8 pool writers"] = True
    if world_size in FORWARD_INDICES_WORLDS:
        on["forward indices"] = worker.enable_fused_forward_indices(
            draft_model,
            functools.partial(forward_indices.forward_indices, pdl_max_requests=max_requests),
        )
    if hasattr(draft_model, "_dflash_merge_future_op"):
        draft_model._dflash_merge_future_op = functools.partial(
            later_key_merge.merge_later_keys, pdl_max_requests=max_requests
        )
        on["later-key merge"] = True
    on["decode + later-key merge"] = decode_merge.install(worker, draft_model, max_requests)
    return on
