# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""``dep_push_combine``: the decode MoE's finalize pushes each partial row to its home rank, and the
combine reduces from local memory with no all-rank barrier (off in this build: ``ENABLED``).

The built-in pair is: the sparse-slot finalize stores every received row's BF16 partial in this rank's
combine payload region; ``moeA2ACombineKernel`` then has every rank signal all ``ep`` peers, wait for all
``ep`` peers, and pull each of its tokens' partials over NVLink from the ranks it sent the token to.

Here:

* **finalize_push_kernel** runs the served finalize's statements (``finalize_pad.finalize_skip_pad_kernel``:
  gain load, slots in slot order, row load, scale, variance, normalization, weighted sum, one rounding at
  the store), so each partial has the built-in bits. Received row ``h * T + j`` (the ``j``-th token home
  rank ``h`` sent here) is stored straight into **home rank h's push region** at ``[my_rank][j]``: a posted
  NVLink write instead of a local store that ``h`` later pulls. Padding rows (no local slot) store nothing.
* **combine_local_kernel** (home side; grid tokens x column blocks): for each of the token's top-k entries
  that the dispatch recorded as sent (``topk_send_indices >= 0``), it reads ``[target_rank][send_index]``
  of its **own** push region, spinning (volatile loads) until no element holds the sentinel, then sums the
  eight FP32 accumulators in the built-in TOP_K == 8 tree order (``vectorized_combine_impl``: 0+1, 2+3,
  4+5, 6+7; then +2, +6; then +4), with absent entries as +0.0, and rounds once to BF16. The bits equal
  the built-in combine's. It writes the sentinel back over every element it read, and program (0, 0)
  advances the round counter ``flag_val`` by one, as the built-in prepare-combine kernel does, so the
  dispatch's two-values-per-round parity is unchanged.

Sentinel: BF16 0xFFFF (a negative NaN with a full payload). ``cvt.rn.bf16.f32`` never produces it (NaN
becomes the canonical 0x7FFF), so a finalized element can't equal it. Elements are 2-byte, so a word
that is half written can't pass the check.

Region and ordering. The push region is the top ``ep * t_cap * 4096`` BF16 of the dispatch area of the
layer comm's workspace (just below the combine storage region), on every rank. Between calls, every
element of it holds the sentinel:
* A source writes rows of call ``n`` into ``h``'s region only after its dispatch ``n`` completed. That
  needed ``h``'s dispatch-``n`` flag, which ``h`` raises after its combine ``n - 1`` (reads and resets
  included) completed in stream order.
* A dispatch that can reach the region (any call this path does not take: a non-NVFP4 layer, a prefill
  call, ``t_max > t_cap``) marks it dirty. The next taken push call re-fills it before its dispatch, so
  before any peer can write it.
* The dispatch payload blocks are ``[source][t_max]``. A source starts dispatch ``n + 1`` without the
  all-rank barrier. That is safe only while ``t_max`` is the one of call ``n``:
  - a source sent rows to rank ``r`` in call ``n`` only if it waited for ``r``'s partials, i.e. for ``r``'s
    finalize ``n``, which ran after ``r``'s experts read that source's block;
  - otherwise ``r`` never reads that block.
  So the path is taken only when ``t_max`` equals the previous push call's, or when a barrier call (the
  built-in combine, on any layer) ran since. The BF16 edge layers 0 and 61 run the built-in combine every
  step.

Numerics: rows past ``_SPARSE_FINALIZE_MIN_TOKENS`` (160 dispatched rows, local b >= 2 at EP16) are
bitwise the built-in path (class Q1). Below that, the built-in finalizes with its tile kernel; this path
keeps the sparse-slot order, which is order-only (Q2).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None

ENABLED = False
#: Upper bound of tokens per rank this path serves (the CFT combine's bound; decode b <= 16 at 8 rows).
T_CAP_MAX = 128
#: Spin bound per row block (volatile load rounds) before the error counter is bumped and the wait ends; the lanes
#: still holding the sentinel then contribute 0 (not the sentinel's NaN) and the count is logged as an error.
MAX_SPIN = 1 << 26
COL_BLOCK = 1024
HIDDEN = 4096
TOP_K = 8
#: Metainfo indices (moeAlltoAllMeta.h MoeA2AMetaInfoIndex).
FLAG_VAL_INDEX = 0
TOPK_TARGET_RANKS_INDEX = 8
TOPK_SEND_INDICES_INDEX = 9
PAYLOAD_DATA_INDEX = 11
#: NVFP4 dispatch bytes per token: values 2048 + block scales 256 + slots 32 + FP32 weights 32.
NVFP4_ROW_BYTES = (2048, 256, 32, 32)


def enabled() -> bool:
    return ENABLED


def _pad128(x: int) -> int:
    return (x + 127) // 128 * 128


if triton is not None:

    @triton.jit
    def finalize_push_kernel(
        dst_ptr,  # BF16 view of the whole strided workspace, base = rank 0's region start
        gemm2_ptr,
        index_ptr,
        weights_ptr,
        norm_weight_ptr,
        gemm2_row_stride,
        gemm2_num_rows,
        eps,
        T,
        MY_RANK,
        rank_stride,
        region_off,
        TOP_K: tl.constexpr,
        HIDDEN: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """``finalize_skip_pad_kernel`` statement for statement; the store goes to the home rank."""
        token = tl.program_id(0)
        k_off = tl.arange(0, TOP_K)
        slots = tl.load(index_ptr + token * TOP_K + k_off)
        local = (slots >= 0) & (slots < gemm2_num_rows)
        if tl.sum(local.to(tl.int32), axis=0) > 0:
            hoff = tl.arange(0, BLOCK_H)
            in_row = hoff < HIDDEN
            gain = tl.load(norm_weight_ptr + hoff, mask=in_row, other=0.0).to(tl.float32) + 1.0
            acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for slot in tl.static_range(TOP_K):
                index = tl.load(index_ptr + token * TOP_K + slot)
                if (index >= 0) & (index < gemm2_num_rows):
                    row = tl.load(
                        gemm2_ptr + index.to(tl.int64) * gemm2_row_stride + hoff,
                        mask=in_row,
                        other=0.0,
                    ).to(tl.float32)
                    scaled = row * gain
                    variance = tl.sum(scaled * scaled, axis=0) / HIDDEN
                    normed = scaled * tl.rsqrt(variance + eps)
                    weight = tl.load(weights_ptr + token * TOP_K + slot).to(tl.float32)
                    acc += normed * weight
            home = token // T
            j = token - home * T
            base = (
                home.to(tl.int64) * rank_stride
                + region_off
                + (MY_RANK * T + j).to(tl.int64) * HIDDEN
            )
            tl.store(dst_ptr + base + hoff, acc.to(tl.bfloat16), mask=in_row)

    @triton.jit
    def _entry(
        own_ptr,
        tr_ptr,
        di_ptr,
        err_ptr,
        t,
        k: tl.constexpr,
        T,
        cols,
        MAXSPIN,
        HIDDEN: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tr = tl.load(tr_ptr + t * 8 + k)
        di = tl.load(di_ptr + t * 8 + k)
        v = tl.zeros([BLOCK], dtype=tl.float32)
        if di >= 0:
            p = own_ptr + (tr * T + di).to(tl.int64) * HIDDEN + cols
            w = tl.load(p, volatile=True)
            n = 0
            while (tl.max((w == -1).to(tl.int32), axis=0) > 0) & (n < MAXSPIN):
                w = tl.load(p, volatile=True)
                n += 1
            if n >= MAXSPIN:
                tl.atomic_add(err_ptr, 1)
                # the -1 sentinel is a BF16 NaN: the lanes that never arrived add 0, not NaN (counted above)
                w = tl.where(w == -1, tl.zeros_like(w), w)
            v = w.to(tl.bfloat16, bitcast=True).to(tl.float32)
            tl.store(p, tl.full([BLOCK], -1, tl.int16))
        return v

    @triton.jit
    def combine_local_kernel(
        out_ptr,  # [local_tokens, HIDDEN] BF16
        own_ptr,  # int16 view of this rank's push region
        tr_ptr,  # int32 [max_tokens, 8] topk_target_ranks
        di_ptr,  # int32 [max_tokens, 8] topk_send_indices
        flag_ptr,  # int32 flag_val
        err_ptr,  # int32 [1]
        T,
        MAXSPIN,
        HIDDEN: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        t = tl.program_id(0)
        c = tl.program_id(1)
        if (t == 0) & (c == 0):
            f = tl.load(flag_ptr)
            tl.store(flag_ptr, f + 1)
        cols = c * BLOCK + tl.arange(0, BLOCK)
        a0 = _entry(own_ptr, tr_ptr, di_ptr, err_ptr, t, 0, T, cols, MAXSPIN, HIDDEN, BLOCK)
        a1 = _entry(own_ptr, tr_ptr, di_ptr, err_ptr, t, 1, T, cols, MAXSPIN, HIDDEN, BLOCK)
        a0 = a0 + a1
        a2 = _entry(own_ptr, tr_ptr, di_ptr, err_ptr, t, 2, T, cols, MAXSPIN, HIDDEN, BLOCK)
        a3 = _entry(own_ptr, tr_ptr, di_ptr, err_ptr, t, 3, T, cols, MAXSPIN, HIDDEN, BLOCK)
        a2 = a2 + a3
        a4 = _entry(own_ptr, tr_ptr, di_ptr, err_ptr, t, 4, T, cols, MAXSPIN, HIDDEN, BLOCK)
        a5 = _entry(own_ptr, tr_ptr, di_ptr, err_ptr, t, 5, T, cols, MAXSPIN, HIDDEN, BLOCK)
        a4 = a4 + a5
        a6 = _entry(own_ptr, tr_ptr, di_ptr, err_ptr, t, 6, T, cols, MAXSPIN, HIDDEN, BLOCK)
        a7 = _entry(own_ptr, tr_ptr, di_ptr, err_ptr, t, 7, T, cols, MAXSPIN, HIDDEN, BLOCK)
        a6 = a6 + a7
        a0 = a0 + a2
        a4 = a4 + a6
        a0 = a0 + a4
        tl.store(out_ptr + t.to(tl.int64) * HIDDEN + cols, a0.to(tl.bfloat16))

else:  # pragma: no cover
    finalize_push_kernel = combine_local_kernel = None


class PushRegion:
    """The push region of one NVLinkOneSided workspace (shared by every layer on that workspace)."""

    def __init__(self, comm) -> None:
        ws = comm.workspace  # uint8 [ep, bytes_per_rank], strided over the fabric VA range
        self.comm = comm
        self.ep = int(comm.ep_size)
        self.rank = int(comm.ep_rank)
        meta = comm.moe_a2a_metainfo
        self.max_tokens = int(comm.max_num_tokens_per_rank)
        aux = int(meta[PAYLOAD_DATA_INDEX])
        self.aux = aux
        # The built-in combine reserves this on its first call with the same (4096, BF16) layout.
        top = int(comm._reserve_combine_region(HIDDEN, torch.bfloat16))
        per_tok = self.ep * HIDDEN * 2
        t_cap = T_CAP_MAX
        while t_cap > 0:
            disp_end = aux
            for b in NVFP4_ROW_BYTES:
                disp_end = _pad128(disp_end + self.ep * t_cap * b)
            off = (top - per_tok * t_cap) // 128 * 128
            if off >= disp_end:
                break
            t_cap -= 8
        if t_cap <= 0:
            raise RuntimeError("[dep push_combine] no room for a push region in the workspace")
        self.t_cap = min(t_cap, self.max_tokens)
        self.off = (top - per_tok * self.t_cap) // 128 * 128
        self.nbytes = per_tok * self.t_cap
        self.ws_bf16 = ws.view(torch.bfloat16)
        if ws.stride(0) % 2 or self.off % 2:
            raise RuntimeError("[dep push_combine] odd workspace stride")
        self.rank_stride_el = self.ws_bf16.stride(0)
        own = ws[self.rank]
        self.own16 = own[self.off : self.off + self.nbytes].view(torch.int16)
        o_tr = int(meta[TOPK_TARGET_RANKS_INDEX])
        o_di = int(meta[TOPK_SEND_INDICES_INDEX])
        o_fl = int(meta[FLAG_VAL_INDEX])
        n = self.max_tokens * TOP_K * 4
        self.tr = own[o_tr : o_tr + n].view(torch.int32)
        self.di = own[o_di : o_di + n].view(torch.int32)
        self.flag = own[o_fl : o_fl + 4].view(torch.int32)
        self.err = torch.zeros(1, dtype=torch.int32, device=ws.device)
        self.dirty = True
        self.last_t = None
        self.last_epoch = -1

    def arm(self) -> None:
        """Fill the region with the sentinel (before the dispatch of the call that uses it)."""
        self.own16.fill_(-1)
        self.dirty = False

    def finalize(self, moe, gemm2_output, permuted, weights, rows: int, t_max: int) -> None:
        _launch_finalize(self, moe, gemm2_output, permuted, weights, rows, t_max)

    def combine(self, local_tokens: int, t_max: int) -> torch.Tensor:
        out = torch.empty((local_tokens, HIDDEN), dtype=torch.bfloat16, device=self.own16.device)
        combine_local_kernel[(local_tokens, HIDDEN // COL_BLOCK)](
            out,
            self.own16,
            self.tr,
            self.di,
            self.flag,
            self.err,
            t_max,
            MAX_SPIN,
            HIDDEN=HIDDEN,
            BLOCK=COL_BLOCK,
            num_warps=4,
        )
        return out


def _launch_finalize(region, moe, gemm2_output, permuted, weights, rows, t_max):
    finalize_push_kernel[(rows,)](
        region.ws_bf16,
        gemm2_output,
        permuted.reshape(-1),
        weights.reshape(-1),
        moe.post_expert_norm_weight,
        gemm2_output.stride(0),
        gemm2_output.shape[0],
        moe.post_expert_norm_eps,
        t_max,
        region.rank,
        region.rank_stride_el,
        region.off // 2,
        TOP_K=TOP_K,
        HIDDEN=HIDDEN,
        BLOCK_H=HIDDEN,
        num_warps=4,
    )


def _announce(region: "PushRegion") -> None:
    """One engagement line per region. The spin-timeout counter is read by ``_diag_tick`` on the main thread only
    (a CUDA call from a side thread during the main thread's global-mode graph capture would fail the capture)."""
    from tensorrt_llm.logger import logger

    logger.warning(
        f"[dep push_combine] engaged: ep {region.ep} rank {region.rank} t_cap {region.t_cap} "
        f"region {region.nbytes / 2**20:.1f} MiB off {region.off} max_tokens {region.max_tokens} epoch_arm {EPOCH_ARM}"
    )
    from tensorrt_llm._utils import prefer_pinned

    region.diag_host = torch.zeros(1, dtype=torch.int32, pin_memory=prefer_pinned())
    region.diag_t = 0.0
    region.diag_last = 0


DIAG = True


def _diag_tick(region: "PushRegion") -> None:
    """Every >= 60 s, on an eager (non-capturing) built-in MoE call: log the spin-timeout count copied at the previous tick
    (pinned host word, no sync), then post a non-blocking copy of the current count."""
    if not DIAG or getattr(region, "diag_host", None) is None:
        return
    import time

    now = time.time()
    if now - region.diag_t < 60.0 or torch.cuda.is_current_stream_capturing():
        return
    v = int(region.diag_host[0])
    if v != region.diag_last:
        from tensorrt_llm.logger import logger

        logger.error(
            f"[dep push_combine] rank {region.rank} spin timeouts {v}: the combine outputs of those tokens "
            "miss the timed-out expert rows"
        )
        region.diag_last = v
    region.diag_host.copy_(region.err, non_blocking=True)
    region.diag_t = now


#: Host epoch of barrier calls (any MoE call that ran the built-in combine).
_EPOCH = [0]
_REGIONS: Dict[int, PushRegion] = {}


#: Worst-case dispatch bytes per token of a call this path does not take (BF16 hidden + slots + weights).
BUILTIN_ROW_BYTES = (HIDDEN * 2, 32, 32)


def note_barrier_call(comm, t_max: Optional[int]) -> None:
    """A call ran the built-in path. Its combine was an all-rank barrier (the epoch advances), and its
    dispatch may have written over this workspace's push region (then the region is re-armed before
    the next push call's dispatch)."""
    _EPOCH[0] += 1
    region = _REGIONS.get(id(getattr(comm, "_workspace_state", None)))
    if region is None:
        return
    _diag_tick(region)
    if t_max is None:
        region.dirty = True
        return
    end = region.aux
    for b in BUILTIN_ROW_BYTES:
        end = _pad128(end + region.ep * int(t_max) * b)
    if end > region.off:
        region.dirty = True


def region_for(comm, t_max: int, hidden: int) -> Optional[PushRegion]:
    """The push region to use for a taken call, or None (the built-in finalize + combine run)."""
    if not enabled() or hidden != HIDDEN or comm.top_k != TOP_K or comm.use_low_precision_combine:
        return None
    if getattr(comm, "_rank_mask_enabled", False) or comm.can_use_cft_counted_writes:
        return None
    key = id(comm._workspace_state)
    if key in _REGIONS:
        region = _REGIONS[key]
    else:
        try:
            region = PushRegion(comm)
        except (RuntimeError, ValueError) as err:
            region = None
            from tensorrt_llm.logger import logger

            logger.warning(f"[dep push_combine] not used on this workspace: {err}")
        _REGIONS[key] = region
        if region is not None:
            _announce(region)
    if region is None:
        return None
    if t_max > region.t_cap:
        return None
    if region.last_t is not None and t_max != region.last_t and region.last_epoch == _EPOCH[0]:
        return None
    return region


#: Re-arm on the first push call after any barrier epoch (once per forward), not only on the host
#: ``dirty`` flag. Under CUDA graphs the host flag is evaluated at capture only; an eager call between replays (a prefill /
#: mixed step, an edge layer whose dispatch reaches the region) can overwrite the region, and a replay captured with a
#: clean region would read those bytes as partials. With this rule the fill is in every captured decode graph (the BF16
#: edge layer 0 runs the built-in combine every step, so every forward starts a new epoch) and in every eager step.
#: The fill is stream-ordered before this rank's dispatch; peers push only after that dispatch's flag, so it is safe.
EPOCH_ARM = True


def begin(region: PushRegion, t_max: int) -> None:
    """Before the dispatch of a push call."""
    if region.dirty or (EPOCH_ARM and region.last_epoch != _EPOCH[0]):
        region.arm()
    region.last_t = t_max
    region.last_epoch = _EPOCH[0]
